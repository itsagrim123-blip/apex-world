import * as CANNON from 'cannon-es';
import * as THREE from 'three';
import { VEHICLE_AXIS_GROUND_RULE } from '../core/PerfAndLookSpec';
import {
  DEFAULT_TUNING,
  type DrivetrainMode,
  type SurfaceType,
  type TuningConfig,
} from '../types/sim';
import {
  getRoadSampleAtZ,
  getRoadSignedDistance,
  type RoadProximity,
  type WorldRoadSample,
} from '../world/WorldQuery';
import {
  CANNON_DEMO_REFERENCE_PARAMS,
  type VehicleControlInput,
  type VehicleTelemetry,
  type WaterSprayImpulseEvent,
  type WaterWakeImpulseEvent,
  type WheelTransformSample,
} from './CannonPhysicsContract';
import { CannonWaterBridge, type WaterBridgeStepResult } from './CannonWaterBridge';
import type { CannonWorldManager } from './CannonWorldManager';
import { PowertrainTelemetry } from './PowertrainTelemetry';

const TOTAL_CHASSIS_MASS_KG = CANNON_DEMO_REFERENCE_PARAMS.supercarMassKg;
const WHEEL_MASS_KG = CANNON_DEMO_REFERENCE_PARAMS.supercarWheelMassKg;
const TOTAL_VEHICLE_MASS_KG = TOTAL_CHASSIS_MASS_KG + WHEEL_MASS_KG * 4;
const GRAVITY_MS2 = Math.abs(CANNON_DEMO_REFERENCE_PARAMS.gravityY);

const GROUP_CHASSIS = 1;
const GROUP_WHEEL = 2;
const MASK_WHEEL_ROAD_ONLY = 1;
const MASK_CHASSIS_ALL = -1;

const WHEEL_RADII: readonly [number, number, number, number] = [
  VEHICLE_AXIS_GROUND_RULE.frontWheelRadiusM,
  VEHICLE_AXIS_GROUND_RULE.frontWheelRadiusM,
  VEHICLE_AXIS_GROUND_RULE.rearWheelRadiusM,
  VEHICLE_AXIS_GROUND_RULE.rearWheelRadiusM,
];

const WHEEL_WIDTHS: readonly [number, number, number, number] = [
  CANNON_DEMO_REFERENCE_PARAMS.supercarFrontWidthM,
  CANNON_DEMO_REFERENCE_PARAMS.supercarFrontWidthM,
  CANNON_DEMO_REFERENCE_PARAMS.supercarRearWidthM,
  CANNON_DEMO_REFERENCE_PARAMS.supercarRearWidthM,
];

function clamp(v: number, min: number, max: number): number {
  return v < min ? min : v > max ? max : v;
}

function clamp01(v: number): number {
  return v < 0 ? 0 : v > 1 ? 1 : v;
}

function createEmptyRoadSample(): WorldRoadSample {
  return {
    absZ: 0,
    splineS: 0,
    pos: new THREE.Vector3(),
    tangent: new THREE.Vector3(0, 0, -1),
    right: new THREE.Vector3(1, 0, 0),
    normal: new THREE.Vector3(0, 1, 0),
    bankAngleRad: 0,
    asphaltWidth: 14.0,
    halfAsphaltWidth: 7.0,
    shoulderWidth: 2.2,
    vergeWidth: 1.8,
    isBridge: false,
    isTunnel: false,
    bridgeGorgeDepth: 0,
    tunnelBlend: 0,
  };
}

function createEmptyProximity(sample: WorldRoadSample): RoadProximity {
  return {
    signedLateral: 0,
    absLateral: 0,
    outsideAsphaltDist: 0,
    outsidePavementDist: 0,
    roadY: 0,
    bankAngleRad: 0,
    closestZ: 0,
    roadSample: sample,
  };
}

function createWheelTransformSample(): WheelTransformSample {
  return {
    position: new THREE.Vector3(),
    quaternion: new THREE.Quaternion(),
    isGrounded: false,
    slipRatio: 0,
    contactPoint: new THREE.Vector3(),
    contactNormal: new THREE.Vector3(0, 1, 0),
    surface: 'dry_asphalt',
    spinAngle: 0,
    steerAngleRad: 0,
    angularSpeed: 0,
    brakeTempC: 35,
    tireTempC: 48,
  };
}

export interface CannonCarPhysicsOptions {
  tuning?: Partial<TuningConfig>;
  enableWaterBridge?: boolean;
  startAbsZ?: number;
  originOffset?: THREE.Vector3;
}

/**
 * Supercar dynamics built on `cannon-es` `RigidVehicle` scaled from
 * `cconsta1/threejs_car_demo` using `CANNON_DEMO_REFERENCE_PARAMS`.
 *
 * Orientation & sign conventions:
 * - Forward direction: `-Z` in chassis local space
 * - Right direction: `+X` in chassis local space
 * - Wheel hinge axis: `(-1, 0, 0)` with `Cylinder` shapes rotated onto axle via `rotNeg90Z`
 *   while keeping `wheelBody.quaternion` identity-aligned on construction/reset
 * - `+throttle` (`setWheelForce(+positive)`) accelerates forward along `-Z`
 * - `steer = -1` turns LEFT (`-X`); `steer = +1` turns RIGHT (`+X`)
 */
export class CannonCarPhysics {
  public readonly worldManager: CannonWorldManager;
  public readonly chassisBody: CANNON.Body;
  public readonly vehicle: CANNON.RigidVehicle;
  public readonly wheelBodies: readonly [
    CANNON.Body,
    CANNON.Body,
    CANNON.Body,
    CANNON.Body,
  ];
  public readonly powertrain: PowertrainTelemetry;
  public readonly waterBridge: CannonWaterBridge;

  private readonly enableWaterBridge: boolean;
  private readonly tuning: TuningConfig = { ...DEFAULT_TUNING };
  private readonly originOffset = new THREE.Vector3();

  private readonly controlInput: VehicleControlInput = {
    throttle: 0,
    brake: 0,
    steer: 0,
    handbrake: false,
    nitro: false,
    reset: false,
  };

  private wetness = 0;
  private slipstreamBoost = 0;
  public mechanicalHealth = 1.0;
  private simTimeSec = 0;
  private steerAngle = 0; // signed: negative = left (-X), positive = right (+X)
  private nitroCharge = 100;
  private nitrousActive = false;
  private distanceMeters = 0;
  private activeWingAngleRad = 0.16;
  private drsActive = false;
  private airbrakeActive = false;
  private absActive = false;
  private tcsActive = false;
  private escActive = false;
  private pendingCollisionImpulse = 0;
  private resetLatch = false;
  private hasPrevLocalPos = false;
  private readonly prevLocalPos = new THREE.Vector3();

  // Per-wheel local anchor offsets relative to chassisBody COM
  private readonly wheelAnchors: readonly [
    CANNON.Vec3,
    CANNON.Vec3,
    CANNON.Vec3,
    CANNON.Vec3,
  ];

  // Zero-allocation substep & telemetry scratch state
  private readonly wheelGrounded: [boolean, boolean, boolean, boolean] = [
    false,
    false,
    false,
    false,
  ];
  private readonly wheelAngularSpeeds: [number, number, number, number] = [0, 0, 0, 0];
  private readonly wheelSlipRatios: [number, number, number, number] = [0, 0, 0, 0];
  private readonly wheelSpinAngles: [number, number, number, number] = [0, 0, 0, 0];
  private readonly wheelBrakeTemps: [number, number, number, number] = [35, 35, 35, 35];
  private readonly wheelTireTemps: [number, number, number, number] = [48, 48, 48, 48];
  private readonly wheelContactPoints: [THREE.Vector3, THREE.Vector3, THREE.Vector3, THREE.Vector3] = [
    new THREE.Vector3(),
    new THREE.Vector3(),
    new THREE.Vector3(),
    new THREE.Vector3(),
  ];
  private readonly wheelContactNormals: [THREE.Vector3, THREE.Vector3, THREE.Vector3, THREE.Vector3] = [
    new THREE.Vector3(0, 1, 0),
    new THREE.Vector3(0, 1, 0),
    new THREE.Vector3(0, 1, 0),
    new THREE.Vector3(0, 1, 0),
  ];
  private readonly wheelSurfaces: [SurfaceType, SurfaceType, SurfaceType, SurfaceType] = [
    'dry_asphalt',
    'dry_asphalt',
    'dry_asphalt',
    'dry_asphalt',
  ];

  private readonly localForward = new CANNON.Vec3(0, 0, -1);
  private readonly localRight = new CANNON.Vec3(1, 0, 0);
  private readonly localUp = new CANNON.Vec3(0, 1, 0);
  private readonly tmpWorldFwd = new CANNON.Vec3();
  private readonly tmpWorldRight = new CANNON.Vec3();
  private readonly tmpWorldUp = new CANNON.Vec3();
  private readonly tmpFrontRightLocal = new CANNON.Vec3();
  private readonly tmpFrontRightWorld = new CANNON.Vec3();
  private readonly tmpRelPt = new CANNON.Vec3();
  private readonly tmpPtVel = new CANNON.Vec3();
  private readonly tmpForce = new CANNON.Vec3();
  private readonly tmpLocalTorque = new CANNON.Vec3();
  private readonly tmpWorldTorque = new CANNON.Vec3();
  private readonly tmpCannonPos = new CANNON.Vec3();
  private readonly tmpContactWorld = new CANNON.Vec3();

  private readonly roadSampleTmp = createEmptyRoadSample();
  private readonly proxTmp = createEmptyProximity(createEmptyRoadSample());
  private readonly tmpMat4 = new THREE.Matrix4();
  private readonly tmpThreeFwd = new THREE.Vector3();
  private readonly tmpThreeNegFwd = new THREE.Vector3();
  private readonly tmpThreeRight = new THREE.Vector3();
  private readonly tmpThreeUp = new THREE.Vector3();
  private readonly tmpThreeQuat = new THREE.Quaternion();

  private waterState: WaterBridgeStepResult;
  private readonly telemetry: VehicleTelemetry;
  private readonly preStepHandler: () => void;
  private readonly collideHandler: (event: { body: CANNON.Body; contact: CANNON.ContactEquation }) => void;

  constructor(worldManager: CannonWorldManager, options: CannonCarPhysicsOptions = {}) {
    this.worldManager = worldManager;
    this.enableWaterBridge = options.enableWaterBridge ?? true;
    if (options.tuning) {
      Object.assign(this.tuning, options.tuning);
    }
    if (options.originOffset) {
      this.originOffset.copy(options.originOffset);
    }

    const [hx, hy, hz] = CANNON_DEMO_REFERENCE_PARAMS.supercarChassisHalfExtents;
    this.chassisBody = new CANNON.Body({
      mass: TOTAL_CHASSIS_MASS_KG,
      material: worldManager.chassisMaterial,
      allowSleep: false,
      linearDamping: 0.05,
      angularDamping: 0.12,
      position: new CANNON.Vec3(0, 0.65, 0),
      collisionFilterGroup: GROUP_CHASSIS,
      collisionFilterMask: MASK_CHASSIS_ALL,
    });
    const chassisShape = new CANNON.Box(new CANNON.Vec3(hx, hy, hz));
    chassisShape.collisionFilterGroup = GROUP_CHASSIS;
    chassisShape.collisionFilterMask = MASK_CHASSIS_ALL;
    this.chassisBody.addShape(
      chassisShape,
      new CANNON.Vec3(0, CANNON_DEMO_REFERENCE_PARAMS.supercarChassisOffsetY, 0)
    );

    this.vehicle = new CANNON.RigidVehicle({
      chassisBody: this.chassisBody,
    });

    const rotNeg90Z = new CANNON.Quaternion();
    rotNeg90Z.setFromAxisAngle(new CANNON.Vec3(0, 0, 1), -Math.PI / 2);
    const zeroVec = new CANNON.Vec3(0, 0, 0);

    const fTrack = CANNON_DEMO_REFERENCE_PARAMS.supercarFrontHalfTrackM;
    const rTrack = CANNON_DEMO_REFERENCE_PARAMS.supercarRearHalfTrackM;
    const fZ = CANNON_DEMO_REFERENCE_PARAMS.supercarFrontAxleZ;
    const rZ = CANNON_DEMO_REFERENCE_PARAMS.supercarRearAxleZ;
    // Slight -1.5cm front hub Y offset levels front (0.345m) and rear (0.36m) contact patches
    const fHubY = -0.015;
    const rHubY = 0;

    this.wheelAnchors = [
      new CANNON.Vec3(-fTrack, fHubY, fZ), // 0: FL
      new CANNON.Vec3(fTrack, fHubY, fZ), // 1: FR
      new CANNON.Vec3(-rTrack, rHubY, rZ), // 2: RL
      new CANNON.Vec3(rTrack, rHubY, rZ), // 3: RR
    ];

    const hingeAxis = new CANNON.Vec3(-1, 0, 0);
    const createdWheels: CANNON.Body[] = [];

    for (let i = 0; i < 4; i++) {
      const r = WHEEL_RADII[i];
      const w = WHEEL_WIDTHS[i];
      const wheelBody = new CANNON.Body({
        mass: WHEEL_MASS_KG,
        material: worldManager.wheelMaterial,
        allowSleep: false,
        angularDamping: 0.4,
      });

      // Shape 0: Cylinder rotated onto wheel axle via shape orientation (keeps body identity-aligned)
      const cylinder = new CANNON.Cylinder(r, r, w, 24);
      cylinder.collisionFilterGroup = GROUP_WHEEL;
      cylinder.collisionFilterMask = 0;
      wheelBody.addShape(cylinder, zeroVec, rotNeg90Z);

      // Shape 1: Smooth analytical rolling Sphere matching wheel radius for 331 km/h stability
      const sphere = new CANNON.Sphere(r);
      sphere.collisionFilterGroup = GROUP_WHEEL;
      sphere.collisionFilterMask = MASK_WHEEL_ROAD_ONLY;
      wheelBody.addShape(sphere);

      this.vehicle.addWheel({
        body: wheelBody,
        position: this.wheelAnchors[i],
        axis: hingeAxis,
      });
      createdWheels.push(wheelBody);
    }

    this.wheelBodies = [
      createdWheels[0],
      createdWheels[1],
      createdWheels[2],
      createdWheels[3],
    ];

    this.vehicle.addToWorld(worldManager.world);

    this.powertrain = new PowertrainTelemetry({
      frontWheelRadiusM: CANNON_DEMO_REFERENCE_PARAMS.supercarFrontRadiusM,
      rearWheelRadiusM: CANNON_DEMO_REFERENCE_PARAMS.supercarRearRadiusM,
    });
    this.waterBridge = new CannonWaterBridge({
      chassisMassKg: TOTAL_VEHICLE_MASS_KG,
      gravity: GRAVITY_MS2,
    });
    this.waterState = this.waterBridge.getState();

    this.telemetry = {
      position: new THREE.Vector3(),
      quaternion: new THREE.Quaternion(),
      velocity: new THREE.Vector3(),
      speedMps: 0,
      speedKmh: 0,
      rpm: 900,
      gear: 1,
      steerAngle: 0,
      wheelWorldTransforms: [
        createWheelTransformSample(),
        createWheelTransformSample(),
        createWheelTransformSample(),
        createWheelTransformSample(),
      ],
      driftAngleDeg: 0,
      isGrounded: true,
      nitroCharge: 100,
      gearLabel: '1',
      forwardSpeedMs: 0,
      maxRpm: this.powertrain.redlineRpm,
      turboPsi: 0,
      nitrousActive: false,
      backfire: false,
      bov: false,
      isDrifting: false,
      drsActive: false,
      airbrakeActive: false,
      activeWingAngleRad: 0.16,
      pitchRad: 0,
      rollRad: 0,
      gLat: 0,
      gLong: 0,
      splineS: 0,
      distanceMeters: 0,
      inTunnel: false,
      primarySurface: 'dry_asphalt',
      waterDepthM: 0,
      aquaplaneFactor: 0,
      isWaterSubmerged: false,
      isHydroLocked: false,
      waterAlert: null,
      collisionImpulse: 0,
      scrapeIntensity: 0,
      hasScrapeContact: false,
      scrapeContactWorld: new THREE.Vector3(),
      scrapeNormalWorld: new THREE.Vector3(0, 1, 0),
    };

    this.preStepHandler = () => {
      this.applySubstepPhysics(this.worldManager.fixedTimeStep);
    };
    this.worldManager.world.addEventListener('preStep', this.preStepHandler);

    this.collideHandler = (event) => {
      const impulse = Math.abs(event.contact.getImpactVelocityAlongNormal());
      if (impulse > this.pendingCollisionImpulse) {
        this.pendingCollisionImpulse = impulse;
      }
    };
    this.chassisBody.addEventListener('collide', this.collideHandler);

    this.resetCar(this.originOffset, options.startAbsZ ?? 0);
  }

  public setTuning(tuning: Partial<TuningConfig>): void {
    Object.assign(this.tuning, tuning);
  }

  public getTuning(): TuningConfig {
    return this.tuning;
  }

  public setWetness(wetness: number): void {
    this.wetness = clamp01(wetness);
  }

  public setSlipstreamBoost(strength: number): void {
    this.slipstreamBoost = clamp01(strength);
  }

  public addNitrous(amount: number): void {
    this.nitroCharge = clamp(this.nitroCharge + amount, 0, 100);
  }

  public resetAtSplinePose(
    localPos: THREE.Vector3,
    tangent: THREE.Vector3,
    normal: THREE.Vector3,
    originOffset: THREE.Vector3,
    speedMs = 0
  ): void {
    this.originOffset.copy(originOffset);

    this.tmpThreeFwd.copy(tangent).normalize();
    this.tmpThreeUp.copy(normal).normalize();
    this.tmpThreeRight.crossVectors(this.tmpThreeFwd, this.tmpThreeUp).normalize();
    this.tmpThreeUp.crossVectors(this.tmpThreeRight, this.tmpThreeFwd).normalize();
    this.tmpThreeNegFwd.copy(this.tmpThreeFwd).negate();

    this.tmpMat4.makeBasis(this.tmpThreeRight, this.tmpThreeUp, this.tmpThreeNegFwd);
    this.tmpThreeQuat.setFromRotationMatrix(this.tmpMat4);

    // +0.55m clearance along road normal above asphalt surface
    const px = localPos.x + this.tmpThreeUp.x * 0.55;
    const py = localPos.y + this.tmpThreeUp.y * 0.55;
    const pz = localPos.z + this.tmpThreeUp.z * 0.55;

    this.chassisBody.position.set(px, py, pz);
    this.chassisBody.previousPosition.set(px, py, pz);
    this.chassisBody.interpolatedPosition.set(px, py, pz);
    this.chassisBody.quaternion.set(
      this.tmpThreeQuat.x,
      this.tmpThreeQuat.y,
      this.tmpThreeQuat.z,
      this.tmpThreeQuat.w
    );
    this.chassisBody.previousQuaternion.copy(this.chassisBody.quaternion);
    this.chassisBody.interpolatedQuaternion.copy(this.chassisBody.quaternion);
    if (speedMs > 0.01) {
      this.chassisBody.velocity.set(
        this.tmpThreeFwd.x * speedMs,
        this.tmpThreeFwd.y * speedMs,
        this.tmpThreeFwd.z * speedMs
      );
    } else {
      this.chassisBody.velocity.setZero();
    }
    this.chassisBody.angularVelocity.setZero();
    this.chassisBody.force.setZero();
    this.chassisBody.torque.setZero();
    this.chassisBody.aabbNeedsUpdate = true;
    this.chassisBody.wakeUp();

    for (let i = 0; i < 4; i++) {
      const wb = this.wheelBodies[i];
      const r = WHEEL_RADII[i];
      this.chassisBody.pointToWorldFrame(this.wheelAnchors[i], this.tmpCannonPos);
      wb.position.copy(this.tmpCannonPos);
      wb.previousPosition.copy(this.tmpCannonPos);
      wb.interpolatedPosition.copy(this.tmpCannonPos);
      wb.quaternion.copy(this.chassisBody.quaternion);
      wb.previousQuaternion.copy(this.chassisBody.quaternion);
      wb.interpolatedQuaternion.copy(this.chassisBody.quaternion);
      wb.velocity.copy(this.chassisBody.velocity);
      wb.angularVelocity.setZero();
      wb.force.setZero();
      wb.torque.setZero();
      wb.aabbNeedsUpdate = true;
      wb.wakeUp();

      this.vehicle.setWheelForce(0, i);
      this.wheelSpinAngles[i] = 0;
      this.wheelAngularSpeeds[i] = speedMs > 0.01 ? speedMs / r : 0;
      this.wheelSlipRatios[i] = 0;
    }

    this.steerAngle = 0;
    this.vehicle.setSteeringValue(0, 0);
    this.vehicle.setSteeringValue(0, 1);

    this.mechanicalHealth = 1.0;
    this.slipstreamBoost = 0;
    this.nitroCharge = 100;
    this.nitrousActive = false;
    this.drsActive = false;
    this.airbrakeActive = false;
    this.activeWingAngleRad = 0.16;
    this.absActive = false;
    this.tcsActive = false;
    this.escActive = false;
    this.pendingCollisionImpulse = 0;
    this.hasPrevLocalPos = true;
    this.prevLocalPos.set(px, py, pz);

    this.waterBridge.reset();
    this.waterState = this.waterBridge.getState();
    this.powertrain.reset();
    this.updateTelemetry(this.worldManager.fixedTimeStep);
  }

  public setControlInput(input: VehicleControlInput): void {
    this.controlInput.throttle = clamp01(input.throttle);
    this.controlInput.brake = clamp01(input.brake);
    this.controlInput.steer = clamp(input.steer, -1, 1);
    this.controlInput.handbrake = Boolean(input.handbrake);
    this.controlInput.nitro = Boolean(input.nitro);
    this.controlInput.reset = Boolean(input.reset);
  }

  /**
   * Advances vehicle controls, steps `CannonWorldManager` (unless `stepWorld = false`),
   * and updates the pre-allocated `VehicleTelemetry` snapshot in-place.
   */
  public step(
    dt: number,
    input: VehicleControlInput,
    originOffset?: THREE.Vector3,
    tuning?: Partial<TuningConfig>,
    stepWorld = true
  ): VehicleTelemetry {
    const safeDt = Number.isFinite(dt)
      ? clamp(dt, 1e-4, 0.05)
      : this.worldManager.fixedTimeStep;
    if (originOffset) {
      this.originOffset.copy(originOffset);
    }
    if (tuning) {
      this.setTuning(tuning);
    }
    this.setControlInput(input);

    if (this.controlInput.reset && !this.resetLatch) {
      this.resetLatch = true;
      this.resetCar(this.originOffset);
    } else if (!this.controlInput.reset) {
      this.resetLatch = false;
    }

    if (stepWorld) {
      this.worldManager.step(safeDt);
    }

    this.updateTelemetry(safeDt);
    return this.telemetry;
  }

  /**
   * Drains pooled water wake & spray events produced during physics substeps into caller arrays.
   */
  public drainWaterEffects(
    outWakeImpulses: WaterWakeImpulseEvent[],
    outSprayEvents: WaterSprayImpulseEvent[]
  ): void {
    this.waterBridge.drainEffects(outWakeImpulses, outSprayEvents);
  }

  public getTelemetry(): VehicleTelemetry {
    return this.telemetry;
  }

  public getBody(): CANNON.Body {
    return this.chassisBody;
  }

  public getChassisBody(): CANNON.Body {
    return this.chassisBody;
  }

  public getRigidVehicle(): CANNON.RigidVehicle {
    return this.vehicle;
  }

  public getPowertrain(): PowertrainTelemetry {
    return this.powertrain;
  }

  public getWaterBridge(): CannonWaterBridge {
    return this.waterBridge;
  }

  /**
   * Realigns local tracking state on Floating-Origin rebase. Dynamic physics bodies are
   * shifted centrally by `CannonWorldManager.onOriginShift(shift)`.
   */
  public onOriginShift(shift: THREE.Vector3): void {
    if (!Number.isFinite(shift.x) || !Number.isFinite(shift.y) || !Number.isFinite(shift.z)) {
      return;
    }
    this.originOffset.add(shift);
    if (this.hasPrevLocalPos) {
      this.prevLocalPos.sub(shift);
    }
    this.telemetry.position.sub(shift);
    this.telemetry.scrapeContactWorld.sub(shift);
    for (let i = 0; i < 4; i++) {
      const wOut = this.telemetry.wheelWorldTransforms[i];
      wOut.position.sub(shift);
      wOut.contactPoint?.sub(shift);
    }
  }

  /**
   * Places the chassis upright `+0.65m` above the road tangent/normal surface at `absZ`
   * (defaulting to current absolute Z) and resets all velocities, wheel orientations, and
   * powertrain/hydrodynamic state cleanly.
   */
  public resetCar(originOffset: THREE.Vector3, targetAbsZ?: number): void {
    this.originOffset.copy(originOffset);
    const absZ =
      targetAbsZ !== undefined
        ? targetAbsZ
        : this.chassisBody.position.z + this.originOffset.z;

    const sp = getRoadSampleAtZ(absZ, this.roadSampleTmp);
    const ox = this.originOffset.x;
    const oy = this.originOffset.y;
    const oz = this.originOffset.z;

    this.tmpThreeFwd.copy(sp.tangent).normalize();
    this.tmpThreeUp.copy(sp.normal).normalize();
    this.tmpThreeRight.crossVectors(this.tmpThreeFwd, this.tmpThreeUp).normalize();
    this.tmpThreeUp.crossVectors(this.tmpThreeRight, this.tmpThreeFwd).normalize();
    this.tmpThreeNegFwd.copy(this.tmpThreeFwd).negate();

    this.tmpMat4.makeBasis(this.tmpThreeRight, this.tmpThreeUp, this.tmpThreeNegFwd);
    this.tmpThreeQuat.setFromRotationMatrix(this.tmpMat4);

    // +0.65m clearance along road surface normal
    const px = sp.pos.x - ox + sp.normal.x * 0.65;
    const py = sp.pos.y - oy + sp.normal.y * 0.65;
    const pz = sp.pos.z - oz + sp.normal.z * 0.65;

    this.chassisBody.position.set(px, py, pz);
    this.chassisBody.previousPosition.set(px, py, pz);
    this.chassisBody.interpolatedPosition.set(px, py, pz);
    this.chassisBody.quaternion.set(
      this.tmpThreeQuat.x,
      this.tmpThreeQuat.y,
      this.tmpThreeQuat.z,
      this.tmpThreeQuat.w
    );
    this.chassisBody.previousQuaternion.copy(this.chassisBody.quaternion);
    this.chassisBody.interpolatedQuaternion.copy(this.chassisBody.quaternion);
    this.chassisBody.velocity.setZero();
    this.chassisBody.angularVelocity.setZero();
    this.chassisBody.force.setZero();
    this.chassisBody.torque.setZero();
    this.chassisBody.aabbNeedsUpdate = true;
    this.chassisBody.wakeUp();

    for (let i = 0; i < 4; i++) {
      const wb = this.wheelBodies[i];
      this.chassisBody.pointToWorldFrame(this.wheelAnchors[i], this.tmpCannonPos);
      wb.position.copy(this.tmpCannonPos);
      wb.previousPosition.copy(this.tmpCannonPos);
      wb.interpolatedPosition.copy(this.tmpCannonPos);
      wb.quaternion.copy(this.chassisBody.quaternion);
      wb.previousQuaternion.copy(this.chassisBody.quaternion);
      wb.interpolatedQuaternion.copy(this.chassisBody.quaternion);
      wb.velocity.setZero();
      wb.angularVelocity.setZero();
      wb.force.setZero();
      wb.torque.setZero();
      wb.aabbNeedsUpdate = true;
      wb.wakeUp();

      this.vehicle.setWheelForce(0, i);
      this.wheelSpinAngles[i] = 0;
      this.wheelAngularSpeeds[i] = 0;
      this.wheelSlipRatios[i] = 0;
    }

    this.steerAngle = 0;
    this.vehicle.setSteeringValue(0, 0);
    this.vehicle.setSteeringValue(0, 1);

    this.mechanicalHealth = 1.0;
    this.slipstreamBoost = 0;
    this.nitroCharge = 100;
    this.nitrousActive = false;
    this.drsActive = false;
    this.airbrakeActive = false;
    this.activeWingAngleRad = 0.16;
    this.absActive = false;
    this.tcsActive = false;
    this.escActive = false;
    this.pendingCollisionImpulse = 0;
    this.hasPrevLocalPos = true;
    this.prevLocalPos.set(px, py, pz);

    this.waterBridge.reset();
    this.waterState = this.waterBridge.getState();
    this.powertrain.reset();
    this.updateTelemetry(this.worldManager.fixedTimeStep);
  }

  /**
   * Executes once per `1 / 90` physics substep right before leap-frog integration.
   * Zero heap allocations.
   */
  private applySubstepPhysics(subDt: number): void {
    if (!Number.isFinite(subDt) || subDt <= 0) return;
    this.simTimeSec += subDt;

    const throttle = this.controlInput.throttle;
    const brake = this.controlInput.brake;
    const steerInput = this.controlInput.steer;
    const handbrake = this.controlInput.handbrake;

    // 1. Sample hydrodynamics & puddle aquaplaning
    if (this.enableWaterBridge) {
      this.waterState = this.waterBridge.step(
        this.chassisBody,
        subDt,
        this.simTimeSec,
        this.originOffset
      );
    }

    // 2. Chassis axes and velocities in world frame
    this.chassisBody.quaternion.vmult(this.localForward, this.tmpWorldFwd);
    this.chassisBody.quaternion.vmult(this.localRight, this.tmpWorldRight);
    this.chassisBody.quaternion.vmult(this.localUp, this.tmpWorldUp);

    const speedSq = this.chassisBody.velocity.lengthSquared();
    if (!Number.isFinite(speedSq)) return;
    const speed = Math.sqrt(speedSq);
    const fwdSpeed = this.chassisBody.velocity.dot(this.tmpWorldFwd);
    const latSpeed = this.chassisBody.velocity.dot(this.tmpWorldRight);

    // 3. Speed-dependent lateral-acceleration steering clamp & smoothing
    const maxSteerRad = CANNON_DEMO_REFERENCE_PARAMS.supercarMaxSteerRad;
    const maxSideAccel = CANNON_DEMO_REFERENCE_PARAMS.supercarMaxSideAccel;
    const wheelBase = CANNON_DEMO_REFERENCE_PARAMS.supercarWheelBaseM;
    const speedClampedMaxSteer = Math.min(
      maxSteerRad,
      Math.atan((maxSideAccel * wheelBase) / Math.max(speedSq, 0.01))
    );

    let targetSteer = steerInput * speedClampedMaxSteer;
    // Gentle counter-steer assist when drifting if driftAssist is enabled
    if (this.tuning.driftAssist && speed > 10 && Math.abs(latSpeed) > 2.2) {
      const slipBias = clamp(Math.atan2(latSpeed, Math.max(4, Math.abs(fwdSpeed))), -0.45, 0.45);
      targetSteer = clamp(
        targetSteer + slipBias * 0.25 * (1 - Math.abs(steerInput) * 0.4),
        -speedClampedMaxSteer,
        speedClampedMaxSteer
      );
    }

    const steerAlpha = 1 - Math.exp(-CANNON_DEMO_REFERENCE_PARAMS.supercarSteerSpeed * subDt);
    this.steerAngle += (targetSteer - this.steerAngle) * steerAlpha;

    // With wheel hinge axis (-1, 0, 0), positive RigidVehicle steer turns LEFT (-X),
    // while steerInput < 0 (steerAngle < 0) means LEFT -> negate signed steerAngle.
    const rigidSteer = -this.steerAngle;
    this.vehicle.setSteeringValue(rigidSteer, 0);
    this.vehicle.setSteeringValue(rigidSteer, 1);

    // 4. Road & surface contact state from world.contacts
    this.sampleWheelContactsAndSurface();
    const groundedFront =
      (this.wheelGrounded[0] ? 1 : 0) + (this.wheelGrounded[1] ? 1 : 0);
    const groundedRear =
      (this.wheelGrounded[2] ? 1 : 0) + (this.wheelGrounded[3] ? 1 : 0);
    const totalGrounded = groundedFront + groundedRear;

    let surfaceGrip = 1.0;
    let offroadCount = 0;
    let wetCount = 0;
    let rumbleCount = 0;
    for (let i = 0; i < 4; i++) {
      if (!this.wheelGrounded[i]) continue;
      const s = this.wheelSurfaces[i];
      if (s === 'offroad') offroadCount++;
      else if (s === 'wet_asphalt') wetCount++;
      else if (s === 'rumble_strip') rumbleCount++;
    }
    if (totalGrounded > 0) {
      surfaceGrip =
        1.0 -
        (offroadCount * 0.42 + wetCount * 0.24 + rumbleCount * 0.1) / totalGrounded;
    }
    surfaceGrip *= 1.0 - 0.2 * this.wetness;
    const waterGripScale = this.enableWaterBridge ? this.waterState.gripScale : 1.0;
    const effectiveGrip = clamp(surfaceGrip * waterGripScale, 0.25, 1.15);

    // Modulate road ContactMaterial friction cleanly for wet/handbrake surfaces
    const handbrakeRoadScale = handbrake ? 0.72 : 1.0;
    this.worldManager.setSurfaceFrictionScale(
      effectiveGrip * handbrakeRoadScale,
      effectiveGrip * 0.85
    );

    // 5. Powertrain, Nitrous & Aero state
    this.nitrousActive =
      this.controlInput.nitro &&
      this.nitroCharge > 0.5 &&
      !(this.enableWaterBridge && this.waterState.isHydroLocked);

    if (this.nitrousActive) {
      this.nitroCharge = Math.max(0, this.nitroCharge - 17.5 * subDt);
    } else {
      const driftAngleMag =
        speed > 6
          ? Math.abs(THREE.MathUtils.radToDeg(Math.atan2(latSpeed, Math.max(2, Math.abs(fwdSpeed)))))
          : 0;
      const driftGain = driftAngleMag > 7 && totalGrounded > 0 ? 12.0 : 0;
      const cruiseGain = speed > 30 && totalGrounded > 0 ? 3.2 : 0.8;
      this.nitroCharge = Math.min(100, this.nitroCharge + (driftGain + cruiseGain) * subDt);
    }

    for (let i = 0; i < 4; i++) {
      const w = this.vehicle.getWheelSpeed(i);
      this.wheelAngularSpeeds[i] = w;
      const denom = Math.max(2.0, Math.abs(fwdSpeed));
      this.wheelSlipRatios[i] = clamp(
        (w * WHEEL_RADII[i] - fwdSpeed) / denom,
        -1.0,
        2.0
      );
    }

    const ptOut = this.powertrain.step({
      dt: subDt,
      throttle,
      brake,
      forwardSpeedMs: fwdSpeed,
      lateralSpeedMs: latSpeed,
      speedMs: speed,
      wheelAngularSpeeds: this.wheelAngularSpeeds,
      wheelSlipRatios: this.wheelSlipRatios,
      drivetrain: this.tuning.drivetrain,
      transmission: this.tuning.transmission,
      nitrousActive: this.nitrousActive,
      isHydroLocked: this.enableWaterBridge && this.waterState.isHydroLocked,
      yawRateRad: this.chassisBody.angularVelocity.y,
    });

    // 6. Aerodynamic drag & downforce
    this.drsActive =
      speed > 55 &&
      throttle > 0.8 &&
      Math.abs(steerInput) < 0.14 &&
      brake < 0.05 &&
      !handbrake;
    this.airbrakeActive = speed > 28 && brake > 0.35;
    const targetWingAngle = this.airbrakeActive ? 0.58 : this.drsActive ? 0.04 : 0.18;
    this.activeWingAngleRad +=
      (targetWingAngle - this.activeWingAngleRad) * (1 - Math.exp(-10 * subDt));

    const dfMult = this.tuning.downforceMultiplier;
    const aeroDfCoeff =
      1.65 * dfMult * (this.drsActive ? 0.82 : this.airbrakeActive ? 1.24 : 1.0);
    const downforceN = aeroDfCoeff * speedSq;

    if (downforceN > 0.1) {
      this.tmpForce.set(
        -this.tmpWorldUp.x * downforceN,
        -this.tmpWorldUp.y * downforceN,
        -this.tmpWorldUp.z * downforceN
      );
      this.chassisBody.applyForce(this.tmpForce);
    }

    const dragCoeff =
      (this.drsActive ? 0.52 : this.airbrakeActive ? 1.06 : 0.68) *
      (1 - 0.18 * this.slipstreamBoost);
    if (speed > 0.25) {
      const dragMag = dragCoeff * speedSq;
      const invSpeed = 1 / speed;
      this.tmpForce.set(
        -this.chassisBody.velocity.x * invSpeed * dragMag,
        -this.chassisBody.velocity.y * invSpeed * dragMag,
        -this.chassisBody.velocity.z * invSpeed * dragMag
      );
      this.chassisBody.applyForce(this.tmpForce);
    }

    // 7. Longitudinal Drive, Braking, Handbrake, ABS, TCS & Wheel Torques
    this.absActive = false;
    this.tcsActive = false;
    this.escActive = false;

    const drivetrain: DrivetrainMode = this.tuning.drivetrain;
    const hydroLocked = this.enableWaterBridge && this.waterState.isHydroLocked;
    const isGrounded = totalGrounded > 0;

    let longForceN = 0;
    const healthScale = this.tuning.mechanicalWear ? 0.55 + 0.45 * this.mechanicalHealth : 1.0;
    const maxPowerW = (this.nitrousActive ? 785000 : 575000) * healthScale;
    const maxLaunchForceN =
      drivetrain === 'AWD' ? 14800 : drivetrain === 'FWD' ? 11800 : 13400;
    const maxSpeedLimit = this.nitrousActive
      ? CANNON_DEMO_REFERENCE_PARAMS.supercarMaxSpeedMs * 1.08
      : CANNON_DEMO_REFERENCE_PARAMS.supercarMaxSpeedMs;

    const inReverse =
      ptOut.gear === -1 || (fwdSpeed <= 0.6 && brake > 0.08 && throttle < 0.08);

    if (isGrounded && !hydroLocked) {
      if (throttle > 0.02 && !inReverse) {
        if (speed < maxSpeedLimit) {
          const powerForce = maxPowerW / Math.max(12.0, Math.abs(fwdSpeed));
          const rawDriveN =
            Math.min(maxLaunchForceN, powerForce) *
            throttle *
            ptOut.driveTorqueScale *
            (this.nitrousActive ? 1.24 : 1.0);
          const tractionCapN =
            (TOTAL_VEHICLE_MASS_KG * GRAVITY_MS2 + downforceN) *
            effectiveGrip *
            (drivetrain === 'AWD' ? 1.35 : 1.08);
          if (this.tuning.tcs && rawDriveN > tractionCapN * 0.92) {
            this.tcsActive = true;
          }
          longForceN += this.tuning.tcs
            ? Math.min(rawDriveN, tractionCapN)
            : rawDriveN * 0.94;
        }
        if (this.nitrousActive) {
          longForceN += 5200 * throttle;
        }
      } else if (this.nitrousActive && speed < maxSpeedLimit) {
        longForceN += 4800;
      }

      if (inReverse && brake > 0.02) {
        if (fwdSpeed > -24) {
          longForceN -= 7200 * brake * effectiveGrip;
        }
      } else if (brake > 0.02 && fwdSpeed > 0.25) {
        const rawBrakeN = 19500 * brake * effectiveGrip;
        const absScale = this.tuning.abs ? 0.96 : 0.88;
        if (this.tuning.abs && brake > 0.72 && speed > 8) {
          this.absActive = true;
        }
        longForceN -= rawBrakeN * absScale;
      }

      if (handbrake && Math.abs(fwdSpeed) > 0.3) {
        longForceN -= Math.sign(fwdSpeed) * 4400 * effectiveGrip;
      }
    }

    if (Math.abs(longForceN) > 0.1) {
      this.tmpForce.set(
        this.tmpWorldFwd.x * longForceN,
        this.tmpWorldFwd.y * longForceN,
        this.tmpWorldFwd.z * longForceN
      );
      this.chassisBody.applyForce(this.tmpForce);
    }

    // Apply synchronized wheel torques on RigidVehicle for authentic physical wheel rotation & slip
    this.applyWheelDriveAndBrakeTorques(
      throttle,
      brake,
      handbrake,
      inReverse,
      fwdSpeed,
      drivetrain,
      hydroLocked
    );

    // 8. Quarter-car load-scaled lateral tire grip, handbrake drift & ESC
    if (isGrounded) {
      const totalNormalLoadN = TOTAL_VEHICLE_MASS_KG * GRAVITY_MS2 + downforceN;
      const frontAxleLoadN = totalNormalLoadN * 0.48;
      const rearAxleLoadN = totalNormalLoadN * 0.52;

      // Steered front right vector around local +Y (rigidSteer > 0 turns LEFT: right = (cos, 0, -sin))
      this.tmpFrontRightLocal.set(Math.cos(rigidSteer), 0, -Math.sin(rigidSteer));
      this.chassisBody.quaternion.vmult(this.tmpFrontRightLocal, this.tmpFrontRightWorld);

      if (groundedFront > 0) {
        const frontScale = (groundedFront === 1 ? 0.72 : 1.0) * effectiveGrip;
        const frontPeakLatN = frontAxleLoadN * 1.72 * frontScale;
        this.tmpRelPt.set(0, 0, CANNON_DEMO_REFERENCE_PARAMS.supercarFrontAxleZ);
        this.chassisBody.quaternion.vmult(this.tmpRelPt, this.tmpRelPt);
        this.chassisBody.angularVelocity.cross(this.tmpRelPt, this.tmpPtVel);
        this.tmpPtVel.vadd(this.chassisBody.velocity, this.tmpPtVel);
        const vLatF = this.tmpPtVel.dot(this.tmpFrontRightWorld);
        const fLatF = clamp(
          -vLatF * TOTAL_VEHICLE_MASS_KG * 13.5 * frontScale,
          -frontPeakLatN,
          frontPeakLatN
        );
        this.tmpForce.set(
          this.tmpFrontRightWorld.x * fLatF,
          this.tmpFrontRightWorld.y * fLatF,
          this.tmpFrontRightWorld.z * fLatF
        );
        this.chassisBody.applyForce(this.tmpForce, this.tmpRelPt);
      }

      if (groundedRear > 0) {
        const handbrakeRearGrip = handbrake ? 0.25 : 1.0;
        const throttleOversteerScale =
          !this.tuning.tcs && drivetrain === 'RWD' && throttle > 0.75 ? 0.84 : 1.0;
        const rearScale =
          (groundedRear === 1 ? 0.72 : 1.0) *
          effectiveGrip *
          handbrakeRearGrip *
          throttleOversteerScale;
        const rearPeakLatN = rearAxleLoadN * 1.76 * rearScale;
        this.tmpRelPt.set(0, 0, CANNON_DEMO_REFERENCE_PARAMS.supercarRearAxleZ);
        this.chassisBody.quaternion.vmult(this.tmpRelPt, this.tmpRelPt);
        this.chassisBody.angularVelocity.cross(this.tmpRelPt, this.tmpPtVel);
        this.tmpPtVel.vadd(this.chassisBody.velocity, this.tmpPtVel);
        const vLatR = this.tmpPtVel.dot(this.tmpWorldRight);
        const fLatR = clamp(
          -vLatR * TOTAL_VEHICLE_MASS_KG * 13.5 * rearScale,
          -rearPeakLatN,
          rearPeakLatN
        );
        this.tmpForce.set(
          this.tmpWorldRight.x * fLatR,
          this.tmpWorldRight.y * fLatR,
          this.tmpWorldRight.z * fLatR
        );
        this.chassisBody.applyForce(this.tmpForce, this.tmpRelPt);
      }

      // Active anti-roll bar stabilization prevents unnatural rigid rollover at 26 m/s^2 cornering
      const rollSin = clamp(this.tmpWorldUp.dot(this.tmpWorldRight), -1, 1);
      const rollAngle = Math.asin(rollSin);
      const rollRate = this.chassisBody.angularVelocity.dot(this.tmpWorldFwd);
      const stiffMult = clamp(this.tuning.suspensionStiffness, 0.5, 2.0);
      const antiRollTorque = rollAngle * 24000 * stiffMult + rollRate * 2600;

      // ESC yaw stability intervention
      let yawAssistTorque = 0;
      const driftDeg =
        speed > 6
          ? Math.abs(THREE.MathUtils.radToDeg(Math.atan2(latSpeed, Math.max(2, Math.abs(fwdSpeed)))))
          : 0;
      if (this.tuning.esc && !handbrake && driftDeg > 14) {
        this.escActive = true;
        const yawRate = this.chassisBody.angularVelocity.dot(this.tmpWorldUp);
        yawAssistTorque = -yawRate * 3800 - Math.sign(latSpeed) * 900;
      }

      this.tmpLocalTorque.set(0, yawAssistTorque, antiRollTorque);
      this.chassisBody.quaternion.vmult(this.tmpLocalTorque, this.tmpWorldTorque);
      this.chassisBody.applyTorque(this.tmpWorldTorque);
    }

    // 9. Update thermal brake/tire estimates & visual spin integration
    for (let i = 0; i < 4; i++) {
      this.wheelSpinAngles[i] -= this.wheelAngularSpeeds[i] * subDt;
      const slipMag = Math.abs(this.wheelSlipRatios[i]);
      const heatTarget = 52 + slipMag * 58 + (handbrake && i >= 2 ? 32 : 0);
      this.wheelTireTemps[i] +=
        (heatTarget - this.wheelTireTemps[i]) * (1 - Math.exp(-0.75 * subDt));

      const brakingLoad =
        (brake > 0.08 ? brake : 0) * speed * (i < 2 ? this.tuning.brakeBias : 1 - this.tuning.brakeBias) +
        (handbrake && i >= 2 ? 0.65 * speed : 0);
      const brakeTarget = 40 + brakingLoad * 18;
      this.wheelBrakeTemps[i] +=
        (brakeTarget - this.wheelBrakeTemps[i]) * (1 - Math.exp(-1.1 * subDt));
    }
  }

  private applyWheelDriveAndBrakeTorques(
    throttle: number,
    brake: number,
    handbrake: boolean,
    inReverse: boolean,
    fwdSpeed: number,
    drivetrain: DrivetrainMode,
    hydroLocked: boolean
  ): void {
    const frontDriven = drivetrain === 'AWD' || drivetrain === 'FWD';
    const rearDriven = drivetrain === 'AWD' || drivetrain === 'RWD';

    for (let i = 0; i < 4; i++) {
      const isFront = i < 2;
      const r = WHEEL_RADII[i];
      const w = this.wheelAngularSpeeds[i];
      const expectedW = fwdSpeed / r;
      let force = 0;

      if (handbrake && !isFront) {
        // Lock/drag rear wheels firmly for handbrake drift
        force = clamp(-w * 85, -1100, 1100);
        if (Math.abs(w) > 1.5) {
          this.wheelBodies[i].angularVelocity.scale(0.92, this.wheelBodies[i].angularVelocity);
        }
      } else if (brake > 0.04 && fwdSpeed > 0.6 && !inReverse) {
        const bias = isFront ? this.tuning.brakeBias : 1 - this.tuning.brakeBias;
        const maxBrakeTorque = 1150 * brake * (0.5 + bias);
        if (this.tuning.abs) {
          const targetMinW = Math.max(0, expectedW * 0.84);
          force = w > targetMinW ? -maxBrakeTorque : 0;
        } else {
          force = -Math.sign(w) * maxBrakeTorque;
        }
      } else if (inReverse && brake > 0.04 && !hydroLocked) {
        const isDriveWheel = (isFront && frontDriven) || (!isFront && rearDriven);
        if (isDriveWheel && expectedW > -24 / r) {
          force = -580 * brake;
        }
      } else if (throttle > 0.02 && !hydroLocked) {
        const isDriveWheel = (isFront && frontDriven) || (!isFront && rearDriven);
        if (isDriveWheel) {
          const split = drivetrain === 'AWD' ? (isFront ? 0.38 : 0.62) : 1.0;
          const slipAllowance = this.tuning.tcs ? 1.16 : 1.48;
          const maxW = Math.max(12, expectedW * slipAllowance + (this.tuning.tcs ? 4 : 18));
          if (w < maxW) {
            force = 760 * throttle * split * (this.nitrousActive ? 1.18 : 1.0);
          }
        }
      }

      // Gently synchronize free-rolling non-driven wheels with road speed against angularDamping
      if (force === 0 && this.wheelGrounded[i] && Math.abs(fwdSpeed) > 2.0) {
        force = clamp((expectedW - w) * 14, -180, 180);
      }

      this.vehicle.setWheelForce(force, i);
    }
  }

  private sampleWheelContactsAndSurface(): void {
    for (let i = 0; i < 4; i++) {
      this.wheelGrounded[i] = false;
      this.wheelSurfaces[i] = 'dry_asphalt';
    }

    const contacts = this.worldManager.world.contacts;
    const roadMat = this.worldManager.roadMaterial;
    const vergeMat = this.worldManager.vergeMaterial;

    for (let k = 0; k < contacts.length; k++) {
      const c = contacts[k];
      if (!c.enabled) continue;

      for (let wi = 0; wi < 4; wi++) {
        const wb = this.wheelBodies[wi];
        const isA = c.bi === wb;
        const isB = c.bj === wb;
        if (!isA && !isB) continue;

        const otherBody = isA ? c.bj : c.bi;
        this.wheelGrounded[wi] = true;

        // Contact point on wheel in world space
        const rLocal = isA ? c.ri : c.rj;
        wb.position.vadd(rLocal, this.tmpContactWorld);
        this.wheelContactPoints[wi].set(
          this.tmpContactWorld.x,
          this.tmpContactWorld.y,
          this.tmpContactWorld.z
        );

        // Contact normal pointing outward from ground toward wheel
        const sign = isA ? -1 : 1;
        this.wheelContactNormals[wi]
          .set(c.ni.x * sign, c.ni.y * sign, c.ni.z * sign)
          .normalize();

        if (otherBody.material === vergeMat) {
          this.wheelSurfaces[wi] = 'offroad';
        } else if (otherBody.material === roadMat) {
          const absX = this.tmpContactWorld.x + this.originOffset.x;
          const absZ = this.tmpContactWorld.z + this.originOffset.z;
          const prox = getRoadSignedDistance(absX, absZ, this.proxTmp);
          if (prox.outsideAsphaltDist > 0.15) {
            this.wheelSurfaces[wi] = 'offroad';
          } else if (prox.outsidePavementDist > 0) {
            this.wheelSurfaces[wi] = 'rumble_strip';
          } else if (
            this.wetness > 0.25 ||
            (this.enableWaterBridge && this.waterState.aquaplaneFactor > 0.08)
          ) {
            this.wheelSurfaces[wi] = 'wet_asphalt';
          } else {
            this.wheelSurfaces[wi] = 'dry_asphalt';
          }
        }
      }
    }
  }

  private updateTelemetry(dt: number): void {
    const pos = this.chassisBody.position;
    const quat = this.chassisBody.quaternion;
    const vel = this.chassisBody.velocity;

    this.telemetry.position.set(pos.x, pos.y, pos.z);
    this.telemetry.quaternion.set(quat.x, quat.y, quat.z, quat.w);
    this.telemetry.velocity.set(vel.x, vel.y, vel.z);

    if (this.hasPrevLocalPos) {
      const dx = pos.x - this.prevLocalPos.x;
      const dz = pos.z - this.prevLocalPos.z;
      const stepDist = Math.hypot(dx, dz);
      if (stepDist < 50) {
        this.distanceMeters += stepDist;
      }
    }
    this.prevLocalPos.set(pos.x, pos.y, pos.z);
    this.hasPrevLocalPos = true;

    this.chassisBody.quaternion.vmult(this.localForward, this.tmpWorldFwd);
    this.chassisBody.quaternion.vmult(this.localRight, this.tmpWorldRight);
    this.chassisBody.quaternion.vmult(this.localUp, this.tmpWorldUp);

    const speedMps = vel.length();
    const fwdSpeed = vel.dot(this.tmpWorldFwd);
    const latSpeed = vel.dot(this.tmpWorldRight);

    this.telemetry.speedMps = speedMps;
    this.telemetry.speedKmh = speedMps * 3.6;
    this.telemetry.forwardSpeedMs = fwdSpeed;
    this.telemetry.steerAngle = this.steerAngle;
    this.telemetry.nitroCharge = this.nitroCharge;
    this.telemetry.nitrousActive = this.nitrousActive;
    this.telemetry.drsActive = this.drsActive;
    this.telemetry.airbrakeActive = this.airbrakeActive;
    this.telemetry.activeWingAngleRad = this.activeWingAngleRad;
    this.telemetry.distanceMeters = this.distanceMeters;

    const driftAngleDeg =
      speedMps > 4.0
        ? THREE.MathUtils.radToDeg(
            Math.atan2(latSpeed, Math.max(2.0, Math.abs(fwdSpeed)))
          )
        : 0;
    this.telemetry.driftAngleDeg = driftAngleDeg;

    this.telemetry.pitchRad = Math.asin(clamp(this.tmpWorldFwd.y, -1, 1));
    this.telemetry.rollRad = Math.asin(clamp(this.tmpWorldUp.dot(this.tmpWorldRight), -1, 1));

    // Refresh wheel transforms & contact telemetry directly from world.contacts + wheelBodies
    this.sampleWheelContactsAndSurface();
    let groundedCount = 0;
    let primarySurface: SurfaceType = 'dry_asphalt';
    for (let i = 0; i < 4; i++) {
      const wb = this.wheelBodies[i];
      const wOut = this.telemetry.wheelWorldTransforms[i];
      wOut.position.set(wb.position.x, wb.position.y, wb.position.z);
      wOut.quaternion.set(wb.quaternion.x, wb.quaternion.y, wb.quaternion.z, wb.quaternion.w);
      const grounded = this.wheelGrounded[i];
      wOut.isGrounded = grounded;
      if (grounded) {
        groundedCount++;
        if (this.wheelSurfaces[i] !== 'dry_asphalt') {
          primarySurface = this.wheelSurfaces[i];
        }
      }
      wOut.slipRatio = this.wheelSlipRatios[i];
      wOut.contactPoint?.copy(this.wheelContactPoints[i]);
      wOut.contactNormal?.copy(this.wheelContactNormals[i]);
      wOut.surface = this.wheelSurfaces[i];
      wOut.spinAngle = this.wheelSpinAngles[i];
      wOut.steerAngleRad = i < 2 ? this.steerAngle : 0;
      wOut.angularSpeed = this.wheelAngularSpeeds[i];
      wOut.brakeTempC = this.wheelBrakeTemps[i];
      wOut.tireTempC = this.wheelTireTemps[i];
    }

    this.telemetry.isGrounded = groundedCount > 0;
    this.telemetry.primarySurface = primarySurface;
    this.telemetry.isDrifting =
      this.telemetry.isGrounded &&
      speedMps > 11.0 &&
      (Math.abs(driftAngleDeg) > 7.5 ||
        (this.controlInput.handbrake && Math.abs(driftAngleDeg) > 4.5));

    // Spline progress & tunnel flag
    const absX = pos.x + this.originOffset.x;
    const absZ = pos.z + this.originOffset.z;
    const prox = getRoadSignedDistance(absX, absZ, this.proxTmp);
    this.telemetry.splineS = prox.roadSample.splineS;
    this.telemetry.inTunnel = prox.roadSample.isTunnel;

    // Powertrain telemetry stamped cleanly in-place
    this.powertrain.applyToVehicleTelemetry(this.telemetry);

    // Water telemetry
    if (this.enableWaterBridge) {
      this.telemetry.waterDepthM = this.waterState.waterDepthM;
      this.telemetry.aquaplaneFactor = this.waterState.aquaplaneFactor;
      this.telemetry.isWaterSubmerged = this.waterState.isWaterSubmerged;
      this.telemetry.isHydroLocked = this.waterState.isHydroLocked;
      this.telemetry.waterAlert = this.waterState.waterAlert;
    }

    // Chassis scrape / barrier / traffic contact telemetry from world.contacts
    this.updateChassisContactTelemetry(dt);
  }

  private updateChassisContactTelemetry(_dt: number): void {
    let hasScrape = false;
    let maxScrape = 0;
    const contacts = this.worldManager.world.contacts;
    const chassis = this.chassisBody;

    for (let i = 0; i < contacts.length; i++) {
      const c = contacts[i];
      if (!c.enabled) continue;
      const isA = c.bi === chassis;
      const isB = c.bj === chassis;
      if (!isA && !isB) continue;

      hasScrape = true;
      const rLocal = isA ? c.ri : c.rj;
      chassis.position.vadd(rLocal, this.tmpContactWorld);
      this.telemetry.scrapeContactWorld.set(
        this.tmpContactWorld.x,
        this.tmpContactWorld.y,
        this.tmpContactWorld.z
      );

      const sign = isA ? -1 : 1;
      this.telemetry.scrapeNormalWorld
        .set(c.ni.x * sign, c.ni.y * sign, c.ni.z * sign)
        .normalize();

      const relSpeed = chassis.velocity.length();
      const intensity = clamp01(relSpeed / 45);
      if (intensity > maxScrape) maxScrape = intensity;
    }

    this.telemetry.hasScrapeContact = hasScrape;
    this.telemetry.scrapeIntensity = maxScrape;
    this.telemetry.collisionImpulse = this.pendingCollisionImpulse;
    this.pendingCollisionImpulse = 0;
  }

  public isAbsActive(): boolean {
    return this.absActive;
  }

  public isTcsActive(): boolean {
    return this.tcsActive;
  }

  public isEscActive(): boolean {
    return this.escActive;
  }

  public dispose(): void {
    this.worldManager.world.removeEventListener('preStep', this.preStepHandler);
    this.chassisBody.removeEventListener('collide', this.collideHandler);
    this.vehicle.removeFromWorld(this.worldManager.world);
  }
}
