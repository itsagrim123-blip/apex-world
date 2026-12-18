import * as THREE from 'three';
import { VEHICLE_AXIS_GROUND_RULE } from '../../core/PerfAndLookSpec';
import {
  CANNON_DEMO_REFERENCE_PARAMS,
  type VehicleTelemetry,
  type WheelTransformSample,
} from '../../physics/CannonPhysicsContract';
import {
  DEFAULT_CUSTOMIZATION,
  DEFAULT_TUNING,
  type CustomizationConfig,
  type PhotoModeSettings,
  type SurfaceType,
  type TuningConfig,
  type WheelTelemetry,
} from '../../types/sim';
import type {
  SupercarVisuals,
  SupercarWheelRigHandle,
} from '../../vehicle/SupercarBuilder';
import { VfxManager } from '../../vehicle/VfxManager';
import type { CustomWheelCornerRig } from './CarMeshFixer';
import {
  clampCamberDeg,
  clampRideHeightOffset,
} from '../customization/ModularKitSystem';
import {
  updateContactShadowAndBounce,
  type ContactShadowUpdateParams,
  type VehicleContactShadowHandle,
} from '../materials/ContactShadowSystem';
import {
  SurfaceReactionFX,
  type SurfaceReactionParams,
} from '../vfx/SurfaceReactionFX';
import { TireSpraySystem } from '../../world/road/TireSpraySystem';

const WHEEL_IDS: readonly ['FL', 'FR', 'RL', 'RR'] = ['FL', 'FR', 'RL', 'RR'];
const NOMINAL_TIRE_BOTTOM_LOCAL_Y = -0.371;
const STEER_LOCK_CLAMP_RAD = 0.56;
const STEERING_WHEEL_RATIO =
  (CANNON_DEMO_REFERENCE_PARAMS.demoSteeringWheelTurns * Math.PI) /
  CANNON_DEMO_REFERENCE_PARAMS.supercarMaxSteerRad;
const WORLD_UP = new THREE.Vector3(0, 1, 0);

const RE_STEERING_NODE = /steering.?wheel|steer.?wheel|steering_?pivot|volant/i;
const RE_WHEEL_NODE =
  /\b(wheel|tire|tyre|rim)\b|wheel_?(fl|fr|rl|rr)|tire_?(fl|fr|rl|rr)|rim_?(fl|fr|rl|rr)/i;
const RE_NON_WHEEL_NODE = /steering|caliper|rotor|brake|arch|well|fender|liner|skirt/i;

export interface CannonCarVisualSyncRefs {
  supercar: SupercarVisuals;
  contactShadow?: VehicleContactShadowHandle | null;
  vfx?: VfxManager | null;
  tireSpray?: TireSpraySystem | null;
  surfaceReactionFX?: SurfaceReactionFX | null;
}

export interface CannonCarVisualSyncParams {
  dt: number;
  timeSec: number;
  telemetry: VehicleTelemetry;
  tuning?: TuningConfig;
  customization?: CustomizationConfig;
  rideHeightOffset?: number;
  camberDeg?: number;
  steerInput?: number;
  brakeInput?: number;
  headlightsOn?: boolean;
  nightFactor?: number;
  rainFactor?: number;
  wetness?: number;
  splineY?: number;
  fogColor?: THREE.ColorRepresentation;
  isPhotoMode?: boolean;
  photoSettings?: PhotoModeSettings;
  contactShadow?: VehicleContactShadowHandle | null;
  vfx?: VfxManager | null;
  tireSpray?: TireSpraySystem | null;
  surfaceReactionFX?: SurfaceReactionFX | null;
}

interface CustomSteeringNode {
  node: THREE.Object3D;
  baseQuat: THREE.Quaternion;
}

interface CustomWheelNode {
  node: THREE.Object3D;
  isFront: boolean;
  isLeft: boolean;
  baseQuat: THREE.Quaternion;
}

function smoothstep01(t: number): number {
  const x = t < 0 ? 0 : t > 1 ? 1 : t;
  return x * x * (3 - 2 * x);
}

function createEmptyWheelTelemetry(id: 'FL' | 'FR' | 'RL' | 'RR'): WheelTelemetry {
  return {
    id,
    grounded: true,
    compression: 0.35,
    slipRatio: 0,
    slipAngleDeg: 0,
    tireTempC: 75,
    brakeTempC: 65,
    tireWear: 1,
    angularVelocity: 0,
    steerAngleRad: 0,
    spinAngle: 0,
    hubOffsetY: -0.026,
    surface: 'dry_asphalt',
    loadN: 3300,
    contactX: 0,
    contactY: 0,
    contactZ: 0,
    normalX: 0,
    normalY: 1,
    normalZ: 0,
  };
}

/**
 * Zero-allocation visual synchronizer binding cannon-es RigidVehicle `VehicleTelemetry`
 * to APEX INFINITE's `SupercarVisuals`, Custom GLB rigs, `ContactShadowSystem`,
 * `VfxManager`, `TireSpraySystem`, and `SurfaceReactionFX`.
 */
export class CannonCarVisualSync {
  private readonly supercar: SupercarVisuals;
  private contactShadow: VehicleContactShadowHandle | null;
  private vfx: VfxManager | null;
  private tireSpray: TireSpraySystem | null;
  private surfaceReactionFX: SurfaceReactionFX | null;

  private readonly steeringPivot: THREE.Object3D | null;
  private cachedCustomModel: THREE.Group | null = null;
  private customModelMinY: number | null = null;
  private customCornerRigs: CustomWheelCornerRig[] = [];
  private readonly customSteeringNodes: CustomSteeringNode[] = [];
  private readonly customWheelNodes: CustomWheelNode[] = [];

  private lastRootCompY = 0;
  private hasGroundSample = false;
  private backfirePulse = 0;
  private photoWheelSpinAccum = 0;
  private readonly integratedSpin: [number, number, number, number] = [0, 0, 0, 0];
  private readonly estimatedBrakeTempC: [number, number, number, number] = [65, 65, 65, 65];
  private readonly tmpPhysBottomLocalY: [number, number, number, number] = [
    NOMINAL_TIRE_BOTTOM_LOCAL_Y,
    NOMINAL_TIRE_BOTTOM_LOCAL_Y,
    NOMINAL_TIRE_BOTTOM_LOCAL_Y,
    NOMINAL_TIRE_BOTTOM_LOCAL_Y,
  ];
  private readonly tmpWheelSteerRad: [number, number, number, number] = [0, 0, 0, 0];
  private readonly tmpWheelSpinRad: [number, number, number, number] = [0, 0, 0, 0];
  private readonly tmpCamberLiftY: [number, number, number, number] = [0, 0, 0, 0];

  // Reusable per-frame scratch math (zero allocations in update)
  private readonly tmpChassisInvQuat = new THREE.Quaternion();
  private readonly tmpWheelLocalQuat = new THREE.Quaternion();
  private readonly tmpSteerQuat = new THREE.Quaternion();
  private readonly tmpSpinQuat = new THREE.Quaternion();
  private readonly tmpCarUp = new THREE.Vector3(0, 1, 0);
  private readonly tmpCarVelLocal = new THREE.Vector3();
  private readonly tmpVecA = new THREE.Vector3();
  private readonly tmpVecB = new THREE.Vector3();
  private readonly tmpAxX = new THREE.Vector3();
  private readonly tmpAxY = new THREE.Vector3();
  private readonly tmpAxZ = new THREE.Vector3();
  private readonly tmpEuler = new THREE.Euler(0, 0, 0, 'YXZ');
  private readonly tmpBox = new THREE.Box3();
  private readonly tmpBoxItem = new THREE.Box3();
  private readonly tmpMatInv = new THREE.Matrix4();
  private readonly tmpMatRel = new THREE.Matrix4();

  private readonly wheelsTuple: [WheelTelemetry, WheelTelemetry, WheelTelemetry, WheelTelemetry] = [
    createEmptyWheelTelemetry('FL'),
    createEmptyWheelTelemetry('FR'),
    createEmptyWheelTelemetry('RL'),
    createEmptyWheelTelemetry('RR'),
  ];
  private readonly wheelWorldPositions: [THREE.Vector3, THREE.Vector3, THREE.Vector3, THREE.Vector3] = [
    new THREE.Vector3(),
    new THREE.Vector3(),
    new THREE.Vector3(),
    new THREE.Vector3(),
  ];
  private readonly wheelOffroad: [boolean, boolean, boolean, boolean] = [false, false, false, false];
  private readonly surfaceReactionParams: SurfaceReactionParams;
  private readonly contactShadowParams: ContactShadowUpdateParams;
  private readonly simUpdateParams: Parameters<SupercarVisuals['updateFromSim']>[0];

  constructor(refs: CannonCarVisualSyncRefs) {
    this.supercar = refs.supercar;
    this.contactShadow = refs.contactShadow ?? null;
    this.vfx = refs.vfx ?? null;
    this.tireSpray = refs.tireSpray ?? null;
    this.surfaceReactionFX = refs.surfaceReactionFX ?? null;

    this.steeringPivot = this.findProceduralSteeringPivot(
      this.supercar.customizationHandles.proceduralBodyGroup
    );

    this.surfaceReactionParams = {
      carPos: this.supercar.root.position,
      carVel: this.tmpVecA,
      carYaw: 0,
      speedMs: 0,
      wetness: 0,
      wheelWorldPositions: this.wheelWorldPositions,
      wheelOffroad: this.wheelOffroad,
      scrapeIntensity: 0,
      scrapeContactWorld: null,
      scrapeNormalWorld: null,
    };

    this.contactShadowParams = {
      brake: 0,
      headlightsOn: false,
      nightFactor: 0,
      wetness: 0,
      inTunnel: false,
      wheels: this.wheelsTuple,
      frontWheelRadius: VEHICLE_AXIS_GROUND_RULE.frontWheelRadiusM,
      rearWheelRadius: VEHICLE_AXIS_GROUND_RULE.rearWheelRadiusM,
    };

    this.simUpdateParams = {
      dt: 1 / 60,
      time: 0,
      wheels: this.wheelsTuple,
      pitchRad: 0,
      rollRad: 0,
      activeWingAngleRad: 0,
      steering: 0,
      brake: 0,
      gear: 1,
      rpm: 850,
      maxRpm: 8500,
      speedKmh: 0,
      turboPsi: 0,
      nitrousActive: false,
      backfirePulse: 0,
      headlightsOn: false,
      nightFactor: 0,
      tuning: DEFAULT_TUNING,
      rainFactor: 0,
      inTunnel: false,
      hazardsBlinkOn: false,
    };
  }

  public setSubsystems(refs: Partial<Omit<CannonCarVisualSyncRefs, 'supercar'>>): void {
    if (refs.contactShadow !== undefined) this.contactShadow = refs.contactShadow;
    if (refs.vfx !== undefined) this.vfx = refs.vfx;
    if (refs.tireSpray !== undefined) this.tireSpray = refs.tireSpray;
    if (refs.surfaceReactionFX !== undefined) this.surfaceReactionFX = refs.surfaceReactionFX;
  }

  public getWheelTelemetry(): [WheelTelemetry, WheelTelemetry, WheelTelemetry, WheelTelemetry] {
    return this.wheelsTuple;
  }

  public reset(): void {
    this.lastRootCompY = 0;
    this.hasGroundSample = false;
    this.backfirePulse = 0;
    this.photoWheelSpinAccum = 0;
    for (let i = 0; i < 4; i++) {
      this.integratedSpin[i] = 0;
      this.estimatedBrakeTempC[i] = 65;
      this.tmpPhysBottomLocalY[i] = NOMINAL_TIRE_BOTTOM_LOCAL_Y;
      this.tmpWheelSteerRad[i] = 0;
      this.tmpWheelSpinRad[i] = 0;
    }
  }

  private findProceduralSteeringPivot(proceduralBodyGroup: THREE.Group): THREE.Object3D | null {
    let fallback: THREE.Object3D | null = null;
    proceduralBodyGroup.traverse((obj) => {
      if (obj === proceduralBodyGroup || (obj as THREE.Mesh).isMesh) return;
      if (RE_STEERING_NODE.test(obj.name)) {
        fallback = obj;
        return;
      }
      if (obj.userData?.noBatch === true) {
        let hasTorus = false;
        for (let i = 0; i < obj.children.length; i++) {
          const child = obj.children[i] as THREE.Mesh;
          if (child.isMesh && child.geometry?.type === 'TorusGeometry') {
            hasTorus = true;
            break;
          }
        }
        if (
          hasTorus &&
          Math.abs(obj.position.x + 0.31) < 0.08 &&
          Math.abs(obj.position.y - 0.68) < 0.08
        ) {
          fallback = obj;
        }
      }
    });
    return fallback;
  }

  private refreshCustomModelCache(): void {
    const procVisible = this.supercar.customizationHandles.proceduralBodyGroup.visible;
    if (procVisible) {
      if (this.cachedCustomModel !== null) {
        this.cachedCustomModel = null;
        this.customModelMinY = null;
        this.customCornerRigs = [];
        this.customSteeringNodes.length = 0;
        this.customWheelNodes.length = 0;
      }
      return;
    }

    const children = this.supercar.chassisGroup.children;
    let found: THREE.Group | null = null;
    for (let i = 0; i < children.length; i++) {
      const child = children[i];
      if (
        child !== this.supercar.customizationHandles.proceduralBodyGroup &&
        !(child as THREE.Light).isLight &&
        (child as THREE.Group).isGroup
      ) {
        found = child as THREE.Group;
        break;
      }
    }

    if (found === this.cachedCustomModel) return;

    this.cachedCustomModel = found;
    this.customModelMinY = null;
    this.customCornerRigs = [];
    this.customSteeringNodes.length = 0;
    this.customWheelNodes.length = 0;

    if (!found) return;

    const cornerRigs = found.userData?.wheelCornerRigs as CustomWheelCornerRig[] | undefined;
    if (Array.isArray(cornerRigs) && cornerRigs.length > 0) {
      this.customCornerRigs = cornerRigs;
    }

    // Measure custom GLB bounds once in chassisGroup local space for exact road flushness
    const savedPosY = this.supercar.chassisGroup.position.y;
    const savedRotX = this.supercar.chassisGroup.rotation.x;
    const savedRotZ = this.supercar.chassisGroup.rotation.z;
    this.supercar.chassisGroup.position.y = 0;
    this.supercar.chassisGroup.rotation.set(0, 0, 0);
    this.supercar.chassisGroup.updateMatrixWorld(true);
    this.tmpMatInv.copy(this.supercar.chassisGroup.matrixWorld).invert();

    this.tmpBox.makeEmpty();
    const wheelCandidates = new Set<THREE.Object3D>();

    found.traverse((obj) => {
      if (obj !== found && RE_STEERING_NODE.test(obj.name)) {
        this.customSteeringNodes.push({
          node: obj,
          baseQuat: obj.quaternion.clone(),
        });
      } else if (
        this.customCornerRigs.length === 0 &&
        obj !== found &&
        RE_WHEEL_NODE.test(obj.name) &&
        !RE_NON_WHEEL_NODE.test(obj.name)
      ) {
        let alreadyCovered = false;
        let p = obj.parent;
        while (p && p !== found) {
          if (wheelCandidates.has(p)) {
            alreadyCovered = true;
            break;
          }
          p = p.parent;
        }
        if (!alreadyCovered) {
          wheelCandidates.add(obj);
        }
      }

      const mesh = obj as THREE.Mesh;
      if (!mesh.isMesh || !mesh.geometry) return;
      if (!mesh.geometry.boundingBox) mesh.geometry.computeBoundingBox();
      if (!mesh.geometry.boundingBox || mesh.geometry.boundingBox.isEmpty()) return;
      this.tmpMatRel.multiplyMatrices(this.tmpMatInv, mesh.matrixWorld);
      this.tmpBoxItem.copy(mesh.geometry.boundingBox).applyMatrix4(this.tmpMatRel);
      this.tmpBox.union(this.tmpBoxItem);
    });

    if (typeof found.userData?.groundMinY === 'number' && Number.isFinite(found.userData.groundMinY)) {
      this.customModelMinY = found.userData.groundMinY as number;
    } else if (!this.tmpBox.isEmpty() && Number.isFinite(this.tmpBox.min.y)) {
      this.customModelMinY = this.tmpBox.min.y;
    }

    if (this.customCornerRigs.length === 0) {
      wheelCandidates.forEach((node) => {
        this.tmpBoxItem.setFromObject(node);
        if (this.tmpBoxItem.isEmpty()) return;
        this.tmpBoxItem.getCenter(this.tmpVecA);
        this.supercar.chassisGroup.worldToLocal(this.tmpVecA);
        const nLower = node.name.toLowerCase();
        const isFront =
          /fl|fr|front/i.test(nLower) ? true : /rl|rr|rear|back/i.test(nLower) ? false : this.tmpVecA.z < 0;
        const isLeft =
          /fl|rl|left|_l\b/i.test(nLower) ? true : /fr|rr|right|_r\b/i.test(nLower) ? false : this.tmpVecA.x < 0;
        this.customWheelNodes.push({
          node,
          isFront,
          isLeft,
          baseQuat: node.quaternion.clone(),
        });
      });
    }

    this.supercar.chassisGroup.position.y = savedPosY;
    this.supercar.chassisGroup.rotation.x = savedRotX;
    this.supercar.chassisGroup.rotation.z = savedRotZ;
  }

  private extractWheelPose(
    sample: WheelTransformSample | undefined,
    rig: SupercarWheelRigHandle,
    index: number,
    dt: number,
    telemetry: VehicleTelemetry
  ): void {
    if (!sample) {
      this.tmpWheelSteerRad[index] = rig.isFront
        ? THREE.MathUtils.clamp(telemetry.steerAngle, -STEER_LOCK_CLAMP_RAD, STEER_LOCK_CLAMP_RAD)
        : 0;
      this.integratedSpin[index] -= (telemetry.forwardSpeedMs / Math.max(0.1, rig.radius)) * dt;
      this.tmpWheelSpinRad[index] = this.integratedSpin[index];
      this.tmpPhysBottomLocalY[index] = NOMINAL_TIRE_BOTTOM_LOCAL_Y;
      return;
    }

    // 1. Physical tire center & contact bottom in chassis-local coordinates
    this.tmpVecA.copy(sample.position).sub(telemetry.position).applyQuaternion(this.tmpChassisInvQuat);
    let physBottomLocalY = this.tmpVecA.y - rig.radius;

    if (sample.isGrounded && sample.contactPoint) {
      this.tmpVecB
        .copy(sample.contactPoint)
        .sub(telemetry.position)
        .applyQuaternion(this.tmpChassisInvQuat);
      if (
        Number.isFinite(this.tmpVecB.y) &&
        Math.abs(this.tmpVecB.y - physBottomLocalY) < 0.12
      ) {
        physBottomLocalY = this.tmpVecB.y;
      }
    }
    this.tmpPhysBottomLocalY[index] = physBottomLocalY;

    // 2. Transform cannon-es wheel quaternion into chassis-local space (qLocal = qChassis^-1 * qWheel)
    this.tmpWheelLocalQuat.copy(this.tmpChassisInvQuat).multiply(sample.quaternion);

    this.tmpAxX.set(1, 0, 0).applyQuaternion(this.tmpWheelLocalQuat);
    this.tmpAxY.set(0, 1, 0).applyQuaternion(this.tmpWheelLocalQuat);
    this.tmpAxZ.set(0, 0, 1).applyQuaternion(this.tmpWheelLocalQuat);

    const absX = Math.abs(this.tmpAxX.x);
    const absY = Math.abs(this.tmpAxY.x);
    const absZ = Math.abs(this.tmpAxZ.x);
    const axisIdx = absY > absX && absY > absZ ? 1 : absZ > absX && absZ > absY ? 2 : 0;
    const axleVec = axisIdx === 1 ? this.tmpAxY : axisIdx === 2 ? this.tmpAxZ : this.tmpAxX;

    // 3. Steer angle (explicit if provided, else derived from steered axle in chassis XZ plane)
    let steerRad: number;
    if (sample.steerAngleRad !== undefined && Number.isFinite(sample.steerAngleRad)) {
      steerRad = rig.isFront
        ? THREE.MathUtils.clamp(sample.steerAngleRad, -STEER_LOCK_CLAMP_RAD, STEER_LOCK_CLAMP_RAD)
        : sample.steerAngleRad;
    } else if (rig.isFront) {
      if (Math.abs(axleVec.x) > 0.25) {
        const sign = axleVec.x < 0 ? -1 : 1;
        steerRad = Math.atan2(axleVec.z * sign, axleVec.x * sign);
      } else {
        steerRad = telemetry.steerAngle;
      }
      steerRad = THREE.MathUtils.clamp(steerRad, -STEER_LOCK_CLAMP_RAD, STEER_LOCK_CLAMP_RAD);
    } else {
      steerRad = 0;
    }
    this.tmpWheelSteerRad[index] = steerRad;

    // 4. Spin angle without Euler gimbal lock (direct radial vector projection around unsteered X)
    if (sample.spinAngle !== undefined && Number.isFinite(sample.spinAngle)) {
      this.tmpWheelSpinRad[index] = sample.spinAngle;
      return;
    }

    const qIdentity =
      Math.abs(this.tmpWheelLocalQuat.x) < 1e-5 &&
      Math.abs(this.tmpWheelLocalQuat.y) < 1e-5 &&
      Math.abs(this.tmpWheelLocalQuat.z) < 1e-5;

    if (qIdentity && sample.angularSpeed !== undefined && Number.isFinite(sample.angularSpeed)) {
      this.integratedSpin[index] -= sample.angularSpeed * dt;
      this.tmpWheelSpinRad[index] = this.integratedSpin[index];
      return;
    }

    if (axisIdx === 1) {
      this.tmpVecA.set(0, 0, 1).applyQuaternion(this.tmpWheelLocalQuat);
      this.tmpVecA.applyAxisAngle(WORLD_UP, steerRad);
      this.tmpWheelSpinRad[index] = Math.atan2(-this.tmpVecA.y, this.tmpVecA.z);
    } else {
      this.tmpVecA.set(0, 1, 0).applyQuaternion(this.tmpWheelLocalQuat);
      this.tmpVecA.applyAxisAngle(WORLD_UP, steerRad);
      this.tmpWheelSpinRad[index] = Math.atan2(this.tmpVecA.z, this.tmpVecA.y);
    }
  }

  public update(params: CannonCarVisualSyncParams): void {
    const safeDt = THREE.MathUtils.clamp(params.dt, 0.0005, 0.05);
    const { telemetry } = params;
    const wheelRigs = this.supercar.customizationHandles.wheelRigs;
    const tuning = params.tuning ?? DEFAULT_TUNING;
    const customization = params.customization;

    this.refreshCustomModelCache();

    // Update decaying backfire flame pulse
    if (telemetry.backfire) {
      this.backfirePulse = 1.0;
    } else {
      this.backfirePulse = Math.max(0, this.backfirePulse - safeDt * 11.5);
    }

    const clampedRideHeight = clampRideHeightOffset(
      params.rideHeightOffset ?? tuning.rideHeightOffset
    );
    const clampedCamberDeg = clampCamberDeg(
      params.camberDeg ?? customization?.camberDeg ?? DEFAULT_CUSTOMIZATION.camberDeg
    );

    const isPhotoMode = Boolean(params.isPhotoMode);
    const photoSettings = params.photoSettings;

    let inferredBrake = params.brakeInput;
    if (inferredBrake === undefined) {
      inferredBrake = telemetry.airbrakeActive
        ? 1
        : telemetry.forwardSpeedMs > 1.0 && telemetry.gLong < -0.25
          ? THREE.MathUtils.clamp(-telemetry.gLong / 1.25, 0, 1)
          : 0;
    }
    const brake = THREE.MathUtils.clamp(inferredBrake, 0, 1);

    // 1. Extract wheel transforms relative to cannon-es chassis quaternion
    this.tmpChassisInvQuat.copy(telemetry.quaternion).invert();
    this.tmpCarUp.set(0, 1, 0).applyQuaternion(telemetry.quaternion).normalize();
    this.tmpCarVelLocal.copy(telemetry.velocity).applyQuaternion(this.tmpChassisInvQuat);

    let groundedCount = 0;
    let groundedBottomSumY = 0;

    for (let i = 0; i < 4; i++) {
      const rig = wheelRigs[i];
      const sample = telemetry.wheelWorldTransforms[i];
      this.extractWheelPose(sample, rig, i, safeDt, telemetry);

      if (sample?.isGrounded) {
        groundedCount++;
        groundedBottomSumY += this.tmpPhysBottomLocalY[i];
      }
    }

    // 2. Compute root ground-flush compensation so procedural & custom tires rest flush on asphalt
    if (groundedCount > 0) {
      const avgPhysBottomY = groundedBottomSumY / groundedCount;
      this.lastRootCompY = THREE.MathUtils.clamp(
        avgPhysBottomY - NOMINAL_TIRE_BOTTOM_LOCAL_Y,
        -0.35,
        0.35
      );
      this.hasGroundSample = true;
    } else if (!this.hasGroundSample) {
      this.lastRootCompY = 0;
    }

    this.supercar.root.position
      .copy(telemetry.position)
      .addScaledVector(this.tmpCarUp, this.lastRootCompY);
    this.supercar.root.quaternion.copy(telemetry.quaternion);

    // 3. Apply Photo Mode hero wheel pose & shutter-speed spin override if paused in Photo Mode
    if (isPhotoMode && photoSettings) {
      const heroSteerRad = THREE.MathUtils.clamp(
        THREE.MathUtils.degToRad(photoSettings.steerAngleDeg),
        -STEER_LOCK_CLAMP_RAD,
        STEER_LOCK_CLAMP_RAD
      );
      this.tmpWheelSteerRad[0] = heroSteerRad;
      this.tmpWheelSteerRad[1] = heroSteerRad;
      this.tmpWheelSteerRad[2] = 0;
      this.tmpWheelSteerRad[3] = 0;

      if (photoSettings.shutterSpeedRecip <= 160) {
        const blurT = smoothstep01((160 - photoSettings.shutterSpeedRecip) / 130);
        const rollSpeed = Math.max(12, telemetry.speedMps);
        this.photoWheelSpinAccum -= (rollSpeed / 0.35) * blurT * safeDt * 0.55;
      }
      for (let i = 0; i < 4; i++) {
        this.tmpWheelSpinRad[i] += this.photoWheelSpinAccum;
      }
    } else {
      this.photoWheelSpinAccum = 0;
    }

    // 4. Populate reusable WheelTelemetry tuple for SupercarBuilder, ContactShadow & VFX
    const camberMagRad = THREE.MathUtils.degToRad(-clampedCamberDeg);
    let minSafeChassisY = -Infinity;

    for (let i = 0; i < 4; i++) {
      const rig = wheelRigs[i];
      const sample = telemetry.wheelWorldTransforms[i];
      const wt = this.wheelsTuple[i];
      const nominalHubY = NOMINAL_TIRE_BOTTOM_LOCAL_Y + rig.radius;

      // Exact per-wheel hub height placing tire bottom flush on physical contact surface
      const desiredHubY = this.tmpPhysBottomLocalY[i] - this.lastRootCompY + rig.radius;
      const hubDelta = THREE.MathUtils.clamp(desiredHubY - nominalHubY, -0.085, 0.095);
      const finalHubY = nominalHubY + hubDelta;

      // Camber shoulder drop compensation so negative camber never sinks shoulder into asphalt
      const maxReachY = Math.max(
        rig.radius,
        rig.radius * Math.cos(camberMagRad) + rig.width * 0.36 * Math.sin(camberMagRad),
        rig.radius * 0.94 * Math.cos(camberMagRad) + rig.width * 0.49 * Math.sin(camberMagRad)
      );
      const camberLiftY = Math.max(0, maxReachY - rig.radius);
      this.tmpCamberLiftY[i] = camberLiftY;
      const tireTopY = finalHubY + camberLiftY + rig.radius;
      const linerTopBase = rig.isFront ? 0.36 : 0.39;
      minSafeChassisY = Math.max(minSafeChassisY, tireTopY - linerTopBase + 0.008);

      const steerRad = this.tmpWheelSteerRad[i];
      const spinRad = this.tmpWheelSpinRad[i];
      const grounded = sample ? sample.isGrounded : telemetry.isGrounded;
      const surface: SurfaceType = sample?.surface ?? telemetry.primarySurface;

      // Compute wheel slip angle from chassis local velocity & wheel steer heading
      let slipAngleDeg = 0;
      if (telemetry.speedMps > 1.2) {
        const sSin = Math.sin(steerRad);
        const sCos = Math.cos(steerRad);
        const vFwdW = this.tmpCarVelLocal.x * sSin - this.tmpCarVelLocal.z * sCos;
        const vLatW = this.tmpCarVelLocal.x * sCos + this.tmpCarVelLocal.z * sSin;
        if (Math.hypot(vFwdW, vLatW) > 1.0) {
          slipAngleDeg = THREE.MathUtils.radToDeg(
            Math.atan2(vLatW, Math.max(0.5, Math.abs(vFwdW)))
          );
        }
      } else if (telemetry.isDrifting) {
        slipAngleDeg = telemetry.driftAngleDeg;
      }

      // Brake rotor thermal model (uses telemetry temperature if supplied, else smooth thermal accumulation)
      let brakeTempC: number;
      if (sample?.brakeTempC !== undefined && Number.isFinite(sample.brakeTempC)) {
        brakeTempC = sample.brakeTempC;
        this.estimatedBrakeTempC[i] = brakeTempC;
      } else {
        const heatInput =
          brake * THREE.MathUtils.clamp(telemetry.speedMps / 40, 0, 1.4) * 340 * safeDt;
        const coolRate = (0.38 + THREE.MathUtils.clamp(telemetry.speedMps / 75, 0, 0.9)) * safeDt;
        this.estimatedBrakeTempC[i] = THREE.MathUtils.clamp(
          this.estimatedBrakeTempC[i] + heatInput - (this.estimatedBrakeTempC[i] - 65) * coolRate,
          55,
          920
        );
        brakeTempC = this.estimatedBrakeTempC[i];
      }

      wt.id = WHEEL_IDS[i];
      wt.grounded = grounded;
      wt.compression = THREE.MathUtils.clamp((finalHubY - nominalHubY + 0.04) / 0.12, 0, 1);
      wt.slipRatio = sample?.slipRatio ?? 0;
      wt.slipAngleDeg = slipAngleDeg;
      wt.tireTempC = sample?.tireTempC ?? 75;
      wt.brakeTempC = brakeTempC;
      wt.angularVelocity =
        sample?.angularSpeed ?? telemetry.forwardSpeedMs / Math.max(0.1, rig.radius);
      wt.steerAngleRad = steerRad;
      wt.spinAngle = spinRad;
      wt.hubOffsetY = finalHubY;
      wt.surface = surface;
      wt.loadN = grounded ? 3300 : 0;

      if (sample?.contactPoint) {
        wt.contactX = sample.contactPoint.x;
        wt.contactY = sample.contactPoint.y;
        wt.contactZ = sample.contactPoint.z;
      } else if (sample) {
        this.tmpVecA.copy(sample.position).addScaledVector(this.tmpCarUp, -rig.radius);
        wt.contactX = this.tmpVecA.x;
        wt.contactY = this.tmpVecA.y;
        wt.contactZ = this.tmpVecA.z;
      } else {
        this.tmpVecA
          .set(rig.baseX, finalHubY - rig.radius, rig.baseZ)
          .applyQuaternion(this.supercar.root.quaternion)
          .add(this.supercar.root.position);
        wt.contactX = this.tmpVecA.x;
        wt.contactY = this.tmpVecA.y;
        wt.contactZ = this.tmpVecA.z;
      }

      if (sample?.contactNormal) {
        wt.normalX = sample.contactNormal.x;
        wt.normalY = sample.contactNormal.y;
        wt.normalZ = sample.contactNormal.z;
      } else {
        wt.normalX = this.tmpCarUp.x;
        wt.normalY = this.tmpCarUp.y;
        wt.normalZ = this.tmpCarUp.z;
      }

      this.wheelWorldPositions[i].set(wt.contactX, wt.contactY, wt.contactZ);
      this.wheelOffroad[i] = grounded && surface === 'offroad';
    }

    // 5. Call SupercarVisuals.updateFromSim for lights, active airbrake/DRS wing, flames, dash & rotors
    const frontSteerAvg = (this.tmpWheelSteerRad[0] + this.tmpWheelSteerRad[1]) * 0.5;
    const normalizedSteer =
      params.steerInput !== undefined
        ? THREE.MathUtils.clamp(params.steerInput, -1, 1)
        : THREE.MathUtils.clamp(
            frontSteerAvg / CANNON_DEMO_REFERENCE_PARAMS.supercarMaxSteerRad,
            -1,
            1
          );

    const headlightsOn =
      isPhotoMode && photoSettings
        ? photoSettings.headlightsOn
        : Boolean(params.headlightsOn);
    const hazardsBlinkOn =
      isPhotoMode && photoSettings
        ? photoSettings.hazardsOn && Math.sin(params.timeSec * Math.PI * 2 * 1.45) > 0
        : false;

    const rainFactor = params.rainFactor ?? 0;
    const nightFactor = params.nightFactor ?? 0;
    const wetness = params.wetness ?? rainFactor * 0.85;

    let activeWingAngle = telemetry.activeWingAngleRad;
    if (Math.abs(activeWingAngle) < 1e-4) {
      if (telemetry.airbrakeActive) activeWingAngle = 0.42;
      else if (telemetry.drsActive) activeWingAngle = -0.1;
    }

    this.simUpdateParams.dt = safeDt;
    this.simUpdateParams.time = params.timeSec;
    this.simUpdateParams.wheels = this.wheelsTuple;
    this.simUpdateParams.pitchRad = telemetry.pitchRad;
    this.simUpdateParams.rollRad = telemetry.rollRad;
    this.simUpdateParams.activeWingAngleRad = activeWingAngle;
    this.simUpdateParams.steering =
      isPhotoMode && photoSettings
        ? THREE.MathUtils.clamp(photoSettings.steerAngleDeg / 32, -1, 1)
        : normalizedSteer;
    this.simUpdateParams.brake = brake;
    this.simUpdateParams.gear = telemetry.gear;
    this.simUpdateParams.rpm = telemetry.rpm;
    this.simUpdateParams.maxRpm = telemetry.maxRpm;
    this.simUpdateParams.speedKmh = telemetry.speedKmh;
    this.simUpdateParams.turboPsi = telemetry.turboPsi;
    this.simUpdateParams.nitrousActive = telemetry.nitrousActive;
    this.simUpdateParams.backfirePulse = this.backfirePulse;
    this.simUpdateParams.headlightsOn = headlightsOn;
    this.simUpdateParams.nightFactor = nightFactor;
    this.simUpdateParams.tuning = tuning;
    this.simUpdateParams.rainFactor = rainFactor;
    this.simUpdateParams.inTunnel = telemetry.inTunnel;
    this.simUpdateParams.hazardsBlinkOn = hazardsBlinkOn;

    this.supercar.updateFromSim(this.simUpdateParams);

    // 6. Apply exact ground-flush wheel rig poses (preserving stationary calipers on camberGroup!)
    for (let i = 0; i < 4; i++) {
      const rig = wheelRigs[i];
      const wt = this.wheelsTuple[i];
      const sideSign = rig.isLeft ? -1 : 1;

      rig.camberGroup.rotation.z = sideSign * camberMagRad;
      rig.camberGroup.position.y = this.tmpCamberLiftY[i];

      rig.steerGroup.position.y = wt.hubOffsetY;
      rig.steerGroup.rotation.y = -wt.steerAngleRad;
      rig.spinGroup.rotation.x = wt.spinAngle;
    }

    // 7. Apply chassis ride height & custom GLB ground compensation without fender clipping
    if (this.cachedCustomModel && this.customModelMinY !== null) {
      const customFlushY = NOMINAL_TIRE_BOTTOM_LOCAL_Y - this.customModelMinY;
      let chassisTargetY = customFlushY + clampedRideHeight * 0.5;
      const sinRx = Math.sin(this.supercar.chassisGroup.rotation.x);
      const sinRz = Math.sin(this.supercar.chassisGroup.rotation.z);

      if (this.customCornerRigs.length > 0) {
        const MAX_UPPER_FENDER_CLEARANCE = 0.048;
        let requiredChassisLiftY = 0;
        for (let i = 0; i < this.customCornerRigs.length; i++) {
          const cr = this.customCornerRigs[i];
          const wIdx = cr.isFront ? (cr.isLeft ? 0 : 1) : cr.isLeft ? 2 : 3;
          const wt = this.wheelsTuple[wIdx];
          const physRig = wheelRigs[wIdx];
          const targetBottomInRootY = wt.hubOffsetY - physRig.radius;
          const chassisDrivenBottomY = chassisTargetY - cr.basePos.z * sinRx + cr.basePos.x * sinRz;
          const neededDeltaY = targetBottomInRootY - chassisDrivenBottomY;
          if (neededDeltaY > MAX_UPPER_FENDER_CLEARANCE) {
            requiredChassisLiftY = Math.max(requiredChassisLiftY, neededDeltaY - MAX_UPPER_FENDER_CLEARANCE);
          }
        }
        chassisTargetY += requiredChassisLiftY;
        this.supercar.chassisGroup.position.y = chassisTargetY;

        for (let i = 0; i < this.customCornerRigs.length; i++) {
          const cr = this.customCornerRigs[i];
          const wIdx = cr.isFront ? (cr.isLeft ? 0 : 1) : cr.isLeft ? 2 : 3;
          const wt = this.wheelsTuple[wIdx];
          const physRig = wheelRigs[wIdx];
          const targetBottomInRootY = wt.hubOffsetY - physRig.radius;
          const chassisDrivenBottomY = chassisTargetY - cr.basePos.z * sinRx + cr.basePos.x * sinRz;
          const wheelOffsetY = THREE.MathUtils.clamp(
            targetBottomInRootY - chassisDrivenBottomY,
            -0.055,
            MAX_UPPER_FENDER_CLEARANCE
          );
          const sideSign = cr.isLeft ? -1 : 1;

          cr.steerPivot.position.y = cr.basePos.y + wheelOffsetY;
          cr.steerPivot.rotation.y = cr.isFront ? -this.tmpWheelSteerRad[wIdx] : 0;
          cr.camberPivot.rotation.z = sideSign * camberMagRad;
          cr.camberPivot.position.y = this.tmpCamberLiftY[wIdx];
          cr.spinPivot.rotation.x = this.tmpWheelSpinRad[wIdx];
        }
      } else {
        this.supercar.chassisGroup.position.y = chassisTargetY;
      }
    } else {
      this.supercar.chassisGroup.position.y = Math.max(clampedRideHeight, minSafeChassisY);
    }

    // 8. Rotate cockpit steering wheel proportionally (~3 lock-to-lock turns ratio)
    const steeringWheelRad = -frontSteerAvg * STEERING_WHEEL_RATIO;
    if (this.steeringPivot) {
      this.steeringPivot.rotation.z = steeringWheelRad;
    }
    for (let i = 0; i < this.customSteeringNodes.length; i++) {
      const sn = this.customSteeringNodes[i];
      this.tmpSteerQuat.setFromAxisAngle(this.tmpVecA.set(0, 0, 1), steeringWheelRad);
      sn.node.quaternion.copy(sn.baseQuat).multiply(this.tmpSteerQuat);
    }
    for (let i = 0; i < this.customWheelNodes.length; i++) {
      const wn = this.customWheelNodes[i];
      const wIdx = wn.isFront ? (wn.isLeft ? 0 : 1) : wn.isLeft ? 2 : 3;
      const steer = this.tmpWheelSteerRad[wIdx];
      const spin = this.tmpWheelSpinRad[wIdx];
      this.tmpSteerQuat.setFromAxisAngle(WORLD_UP, -steer);
      this.tmpSpinQuat.setFromAxisAngle(this.tmpVecA.set(1, 0, 0), spin);
      wn.node.quaternion
        .copy(wn.baseQuat)
        .multiply(this.tmpSteerQuat)
        .multiply(this.tmpSpinQuat);
    }

    // 9. Drive ContactShadowSystem (grounded wheel count, braking, night, wetness, tunnel, rotor glow)
    const contactShadow = params.contactShadow ?? this.contactShadow;
    if (contactShadow) {
      this.contactShadowParams.brake = brake;
      this.contactShadowParams.headlightsOn = headlightsOn;
      this.contactShadowParams.nightFactor = nightFactor;
      this.contactShadowParams.wetness = wetness;
      this.contactShadowParams.inTunnel = telemetry.inTunnel;
      this.contactShadowParams.wheels = this.wheelsTuple;
      updateContactShadowAndBounce(contactShadow, this.contactShadowParams);
    }

    // Skip world-space particle emission advancement while paused in Photo Mode
    if (isPhotoMode) return;

    // 10. Drive VfxManager (tire smoke + persistent skid-mark ribbons)
    const vfx = params.vfx ?? this.vfx;
    if (vfx) {
      vfx.update(
        safeDt,
        this.wheelsTuple,
        telemetry.velocity,
        telemetry.quaternion,
        telemetry.speedMps
      );
    }

    // 11. Drive TireSpraySystem (wet road mist trails)
    const tireSpray = params.tireSpray ?? this.tireSpray;
    if (tireSpray) {
      if (params.fogColor !== undefined) {
        tireSpray.setTint(params.fogColor, nightFactor);
      }
      const isWetRoad =
        !telemetry.inTunnel &&
        (rainFactor > 0.04 || telemetry.primarySurface === 'wet_asphalt');
      tireSpray.update(
        safeDt,
        this.wheelsTuple,
        telemetry.quaternion,
        telemetry.speedMps,
        isWetRoad,
        wetness,
        params.splineY
      );
    }

    // 12. Drive SurfaceReactionFX (offroad dust, gravel pebbles, guardrail sparks)
    const surfaceFX = params.surfaceReactionFX ?? this.surfaceReactionFX;
    if (surfaceFX) {
      this.tmpEuler.setFromQuaternion(telemetry.quaternion, 'YXZ');
      this.surfaceReactionParams.carPos = telemetry.position;
      this.surfaceReactionParams.carVel = telemetry.velocity;
      this.surfaceReactionParams.carYaw = this.tmpEuler.y;
      this.surfaceReactionParams.speedMs = telemetry.speedMps;
      this.surfaceReactionParams.wetness = wetness;
      this.surfaceReactionParams.scrapeIntensity = telemetry.scrapeIntensity;
      this.surfaceReactionParams.scrapeContactWorld = telemetry.hasScrapeContact
        ? telemetry.scrapeContactWorld
        : null;
      this.surfaceReactionParams.scrapeNormalWorld = telemetry.hasScrapeContact
        ? telemetry.scrapeNormalWorld
        : null;
      surfaceFX.update(safeDt, this.surfaceReactionParams);
    }
  }
}
