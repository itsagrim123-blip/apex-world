import * as THREE from 'three';
import { buildWheelAssembly, type RimDesignStyle } from './AutoLoftBuilder';
import { TrafficLightsFX } from './TrafficLightsFX';
import type { TrafficMaterialBundle } from './TrafficMaterials';
import { NPC_CLASS_ORDER, type NPCVehicleClassId, type NPCVehicleModelSpec } from './TrafficTypes';

export interface TrafficVisualControllerOptions {
  maxVehiclesPerClass?: number;
  maxTotalVehicles?: number;
}

export interface TrafficVehicleRenderInput {
  vehicleId: number;
  classId: NPCVehicleClassId;
  paintColor: THREE.ColorRepresentation;
  worldPos: THREE.Vector3;
  roadQuat: THREE.Quaternion;
  wheelSpin: number;
  accelMs2: number;
  speedMs?: number;
  /** Front-wheel steering angle in radians (+ = left turn, - = right turn). Clamped to ±22 deg. */
  steerAngleRad?: number;
  /** Centripetal lateral acceleration along vehicle +X right axis (m/s^2). */
  lateralAccelMs2?: number;
  /** Lateral G load along vehicle +X right axis (used if lateralAccelMs2 is omitted). */
  lateralG?: number;
  /** Optional lane-change lateral velocity along vehicle +X right axis (m/s). */
  lateralVelMs?: number;
  /** Optional spline/path yaw rate around road normal (rad/s, + = turning right). */
  yawRateRadPerSec?: number;
  lightsOn: boolean;
  braking: boolean;
  flash: boolean;
  blinkOn: boolean;
  signalSide: -1 | 0 | 1;
  hazard: boolean;
  inTunnel: boolean;
  distSq: number;
}

interface ClassInstancedBatch {
  bodyPaintInst: THREE.InstancedMesh;
  trimInst: THREE.InstancedMesh;
  glassInst: THREE.InstancedMesh;
  chromeInst: THREE.InstancedMesh;
  lensCoverInst: THREE.InstancedMesh;
  extraInsts: THREE.InstancedMesh[];
  hasTrimGeo: boolean;
  hasGlassGeo: boolean;
  hasChromeGeo: boolean;
  hasLensGeo: boolean;
  count: number;
}

interface ChassisSuspensionState {
  initialized: boolean;
  lastFrameId: number;
  prevWorldPos: THREE.Vector3;
  prevFwd: THREE.Vector3;
  prevLatVel: number;
  estLatAccelRight: number;
  steerRad: number;
  pitchRad: number;
  pitchVel: number;
  rollRad: number;
  rollVel: number;
}

const RIM_STYLES: readonly RimDesignStyle[] = ['forged_10', 'turbine_5', 'heavy_steel'];
const MAX_STEER_RAD = THREE.MathUtils.degToRad(22);
const MAX_ROLL_RAD = THREE.MathUtils.degToRad(2.5);
const MAX_PITCH_RAD = THREE.MathUtils.degToRad(3.0);
const GRAVITY_MS2 = 9.81;
const TELEPORT_RESET_DIST_SQ = 25 * 25;

function hasRenderableGeometry(geo: THREE.BufferGeometry): boolean {
  const pos = geo.getAttribute('position');
  if (!pos || pos.count === 0) return false;
  if (geo.index && geo.index.count === 0) return false;
  return true;
}

/**
 * Orchestrates low-draw-call instanced vehicle chassis batches, shared 4-part wheel hardware
 * (tires, 3 rim styles, spinning cross-drilled rotors, stationary steered calipers),
 * 1 pooled contact shadow layer, live suspension pitch/roll + front steering, and TrafficLightsFX.
 */
export class TrafficVisualController {
  public readonly container = new THREE.Group();
  public readonly lightsFX: TrafficLightsFX;

  private readonly models: Record<NPCVehicleClassId, NPCVehicleModelSpec>;
  private readonly perClassCapacity: number;
  private readonly maxTotalVehicles: number;
  private readonly maxWheels: number;

  private readonly classBatches = new Map<NPCVehicleClassId, ClassInstancedBatch>();
  private readonly suspensionStates = new Map<number, ChassisSuspensionState>();

  // Shared hardware geometries (owned and disposed by this controller)
  private readonly sharedTireGeo: THREE.BufferGeometry;
  private readonly sharedRotorGeo: THREE.BufferGeometry;
  private readonly sharedCaliperGeo: THREE.BufferGeometry;
  private readonly rimGeos = new Map<RimDesignStyle, THREE.BufferGeometry>();
  private readonly contactShadowGeo: THREE.BufferGeometry;

  // Shared cross-fleet hardware InstancedMeshes
  private readonly tireInst: THREE.InstancedMesh;
  private readonly rimInsts = new Map<RimDesignStyle, THREE.InstancedMesh>();
  private readonly rimCounts = new Map<RimDesignStyle, number>();
  private readonly rotorInst: THREE.InstancedMesh;
  private readonly caliperInst: THREE.InstancedMesh;
  private readonly contactShadowInst: THREE.InstancedMesh;

  private frameId = 0;
  private frameDt = 1 / 60;
  private mobileSimplify = false;
  private tireCount = 0;
  private rotorCount = 0;
  private caliperCount = 0;
  private shadowCount = 0;

  public setMobileSimplify(simplify: boolean): void {
    this.mobileSimplify = simplify;
    this.lightsFX.setMobileSimplify(simplify);
  }

  // Scratch math objects (zero allocations per frame)
  private readonly unitScale = new THREE.Vector3(1, 1, 1);
  private readonly xAxis = new THREE.Vector3(1, 0, 0);
  private readonly yAxis = new THREE.Vector3(0, 1, 0);
  private readonly localFwd = new THREE.Vector3(0, 0, -1);
  private readonly localRight = new THREE.Vector3(1, 0, 0);

  private readonly tmpRoadMat = new THREE.Matrix4();
  private readonly tmpSprungLocalMat = new THREE.Matrix4();
  private readonly tmpSprungWorldMat = new THREE.Matrix4();
  private readonly tmpPartMat = new THREE.Matrix4();

  private readonly tmpPos = new THREE.Vector3();
  private readonly tmpScale = new THREE.Vector3();
  private readonly tmpPivot = new THREE.Vector3();
  private readonly tmpSprungOffset = new THREE.Vector3();
  private readonly tmpFwd = new THREE.Vector3();
  private readonly tmpRight = new THREE.Vector3();
  private readonly tmpDispVel = new THREE.Vector3();
  private readonly tmpDeltaFwd = new THREE.Vector3();

  private readonly tmpQuat = new THREE.Quaternion();
  private readonly tmpSpinQuat = new THREE.Quaternion();
  private readonly tmpYawQuat = new THREE.Quaternion();
  private readonly tmpSprungQuat = new THREE.Quaternion();
  private readonly tmpEuler = new THREE.Euler(0, 0, 0, 'ZXY');
  private readonly tmpColor = new THREE.Color();

  constructor(
    models: Record<NPCVehicleClassId, NPCVehicleModelSpec>,
    materials: TrafficMaterialBundle,
    options: TrafficVisualControllerOptions = {}
  ) {
    this.container.name = 'trafficVisualController';
    this.models = models;
    this.perClassCapacity = Math.max(12, options.maxVehiclesPerClass ?? 24);
    this.maxTotalVehicles = Math.max(32, options.maxTotalVehicles ?? 48);
    this.maxWheels = this.maxTotalVehicles * 10;

    // 1. Per-class vehicle chassis InstancedMesh pools
    for (const cid of NPC_CLASS_ORDER) {
      const spec = models[cid];
      const bodyPaintInst = this.createInstMesh(spec.bodyPaintGeo, materials.bodyPaintMat, this.perClassCapacity, {
        withColor: true,
        castShadow: true,
        receiveShadow: true,
      });
      const trimInst = this.createInstMesh(spec.trimMatGeo, materials.trimMat, this.perClassCapacity, {
        castShadow: true,
        receiveShadow: true,
      });
      const glassInst = this.createInstMesh(spec.glassGeo, materials.glassMat, this.perClassCapacity, {
        castShadow: false,
        receiveShadow: true,
      });
      const chromeInst = this.createInstMesh(spec.chromeGeo, materials.chromeMat, this.perClassCapacity, {
        castShadow: true,
        receiveShadow: true,
      });
      const lensCoverInst = this.createInstMesh(spec.lensCoverGeo, materials.lensMat, this.perClassCapacity, {
        castShadow: false,
        receiveShadow: false,
        renderOrder: 1,
      });

      this.classBatches.set(cid, {
        bodyPaintInst,
        trimInst,
        glassInst,
        chromeInst,
        lensCoverInst,
        extraInsts: [],
        hasTrimGeo: hasRenderableGeometry(spec.trimMatGeo),
        hasGlassGeo: hasRenderableGeometry(spec.glassGeo),
        hasChromeGeo: hasRenderableGeometry(spec.chromeGeo),
        hasLensGeo: hasRenderableGeometry(spec.lensCoverGeo),
        count: 0,
      });
    }

    // 2. Shared cross-fleet wheel assembly geometries (1 builder call per RimDesignStyle)
    const forgedAsm = buildWheelAssembly({ style: 'forged_10', caliperColorHex: 0xffffff });
    const turbineAsm = buildWheelAssembly({ style: 'turbine_5', caliperColorHex: 0xffffff });
    const heavyAsm = buildWheelAssembly({ style: 'heavy_steel', caliperColorHex: 0xffffff });

    this.sharedTireGeo = forgedAsm.tireGeo;
    this.sharedRotorGeo = forgedAsm.rotorGeo;
    this.sharedCaliperGeo = forgedAsm.caliperGeo;

    // Dispose duplicate shared tire/rotor/caliper geometries from the other style assemblies
    turbineAsm.tireGeo.dispose();
    turbineAsm.rotorGeo.dispose();
    turbineAsm.caliperGeo.dispose();
    heavyAsm.tireGeo.dispose();
    heavyAsm.rotorGeo.dispose();
    heavyAsm.caliperGeo.dispose();

    this.rimGeos.set('forged_10', forgedAsm.rimGeo);
    this.rimGeos.set('turbine_5', turbineAsm.rimGeo);
    this.rimGeos.set('heavy_steel', heavyAsm.rimGeo);

    this.tireInst = this.createInstMesh(this.sharedTireGeo, materials.tireMat, this.maxWheels, {
      castShadow: true,
      receiveShadow: true,
    });

    for (const style of RIM_STYLES) {
      const rimGeo = this.rimGeos.get(style)!;
      const rimIm = this.createInstMesh(rimGeo, materials.rimMat, this.maxWheels, {
        castShadow: true,
        receiveShadow: true,
      });
      this.rimInsts.set(style, rimIm);
      this.rimCounts.set(style, 0);
    }

    this.rotorInst = this.createInstMesh(this.sharedRotorGeo, materials.rotorMat, this.maxWheels, {
      castShadow: false,
      receiveShadow: true,
    });

    this.caliperInst = this.createInstMesh(this.sharedCaliperGeo, materials.caliperMat, this.maxWheels, {
      withColor: true,
      castShadow: false,
      receiveShadow: true,
    });

    // 3. Single pooled contact shadow InstancedMesh under all active vehicles
    this.contactShadowGeo = new THREE.PlaneGeometry(1, 1);
    this.contactShadowGeo.rotateX(-Math.PI / 2);
    this.contactShadowInst = this.createInstMesh(
      this.contactShadowGeo,
      materials.contactShadowMat,
      this.maxTotalVehicles,
      {
        castShadow: false,
        receiveShadow: false,
        renderOrder: 1,
      }
    );

    // 4. Pooled optics, turn signals, markers, and road light pools
    this.lightsFX = new TrafficLightsFX(materials, this.maxTotalVehicles);
    this.container.add(this.lightsFX.container);
  }

  private createInstMesh(
    geo: THREE.BufferGeometry,
    mat: THREE.Material,
    capacity: number,
    opts: {
      withColor?: boolean;
      castShadow?: boolean;
      receiveShadow?: boolean;
      renderOrder?: number;
    } = {}
  ): THREE.InstancedMesh {
    const im = new THREE.InstancedMesh(geo, mat, capacity);
    im.count = 0;
    im.visible = false;
    im.frustumCulled = false;
    im.castShadow = opts.castShadow ?? false;
    im.receiveShadow = opts.receiveShadow ?? false;
    if (opts.renderOrder !== undefined) im.renderOrder = opts.renderOrder;
    if (opts.withColor) im.setColorAt(0, new THREE.Color(1, 1, 1));
    this.container.add(im);
    return im;
  }

  public beginFrame(dt = 1 / 60, nightFactor = 0, wetness = 0): void {
    this.frameId++;
    this.frameDt = Math.min(0.05, Math.max(0.0001, dt));

    for (const batch of this.classBatches.values()) {
      batch.count = 0;
    }
    this.tireCount = 0;
    for (const style of RIM_STYLES) {
      this.rimCounts.set(style, 0);
    }
    this.rotorCount = 0;
    this.caliperCount = 0;
    this.shadowCount = 0;

    this.lightsFX.beginFrame(nightFactor, wetness);
  }

  public onOriginShift(shift: THREE.Vector3): void {
    for (const state of this.suspensionStates.values()) {
      if (state.initialized) {
        state.prevWorldPos.sub(shift);
      }
    }
  }

  private updateSuspensionAndSteer(
    input: TrafficVehicleRenderInput,
    spec: NPCVehicleModelSpec
  ): ChassisSuspensionState {
    let state = this.suspensionStates.get(input.vehicleId);
    if (!state) {
      state = {
        initialized: false,
        lastFrameId: this.frameId,
        prevWorldPos: input.worldPos.clone(),
        prevFwd: this.localFwd.clone().applyQuaternion(input.roadQuat).normalize(),
        prevLatVel: 0,
        estLatAccelRight: 0,
        steerRad: 0,
        pitchRad: 0,
        pitchVel: 0,
        rollRad: 0,
        rollVel: 0,
      };
      this.suspensionStates.set(input.vehicleId, state);
    }
    state.lastFrameId = this.frameId;

    this.tmpFwd.copy(this.localFwd).applyQuaternion(input.roadQuat).normalize();
    this.tmpRight.copy(this.localRight).applyQuaternion(input.roadQuat).normalize();

    const dt = this.frameDt;
    const isTeleport =
      !state.initialized || state.prevWorldPos.distanceToSquared(input.worldPos) > TELEPORT_RESET_DIST_SQ;

    let yawRateRight = input.yawRateRadPerSec ?? 0;
    let speedMs = input.speedMs ?? 24;
    let targetLatAccelRight = 0;

    if (isTeleport) {
      state.initialized = true;
      state.prevWorldPos.copy(input.worldPos);
      state.prevFwd.copy(this.tmpFwd);
      state.prevLatVel = input.lateralVelMs ?? 0;
      state.estLatAccelRight = 0;
      state.steerRad = THREE.MathUtils.clamp(input.steerAngleRad ?? 0, -MAX_STEER_RAD, MAX_STEER_RAD);
      state.pitchRad = 0;
      state.pitchVel = 0;
      state.rollRad = 0;
      state.rollVel = 0;
    } else {
      this.tmpDispVel.subVectors(input.worldPos, state.prevWorldPos).divideScalar(dt);
      if (input.speedMs === undefined) {
        speedMs = Math.max(4, this.tmpDispVel.length());
      }

      if (input.yawRateRadPerSec === undefined) {
        this.tmpDeltaFwd.subVectors(this.tmpFwd, state.prevFwd).divideScalar(dt);
        yawRateRight = THREE.MathUtils.clamp(this.tmpDeltaFwd.dot(this.tmpRight), -0.85, 0.85);
      }

      const latVel = input.lateralVelMs ?? this.tmpDispVel.dot(this.tmpRight);
      const latVelRate = THREE.MathUtils.clamp((latVel - state.prevLatVel) / dt, -12, 12);
      state.prevLatVel = latVel;

      if (input.lateralAccelMs2 !== undefined) {
        targetLatAccelRight = input.lateralAccelMs2;
      } else if (input.lateralG !== undefined) {
        targetLatAccelRight = input.lateralG * GRAVITY_MS2;
      } else {
        const curveAccel = speedMs * yawRateRight;
        const laneAccel = input.lateralVelMs !== undefined ? latVelRate : latVelRate * 0.45;
        targetLatAccelRight = curveAccel + laneAccel;
      }

      const latSmooth = 1 - Math.exp(-10.5 * dt);
      state.estLatAccelRight = THREE.MathUtils.lerp(state.estLatAccelRight, targetLatAccelRight, latSmooth);

      state.prevWorldPos.copy(input.worldPos);
      state.prevFwd.copy(this.tmpFwd);

      // Front-wheel steering angle (+ = left turn around +Y, clamped ±22 deg)
      let targetSteer = input.steerAngleRad;
      if (targetSteer === undefined) {
        const steerFromCurvature = -Math.atan2(spec.wheelbase * yawRateRight, Math.max(4, speedMs));
        const steerFromLaneSlip = Math.atan2(-latVel * 0.35, Math.max(6, speedMs));
        targetSteer = steerFromCurvature + steerFromLaneSlip;
      }
      targetSteer = THREE.MathUtils.clamp(targetSteer, -MAX_STEER_RAD, MAX_STEER_RAD);
      state.steerRad = THREE.MathUtils.lerp(state.steerRad, targetSteer, 1 - Math.exp(-14.0 * dt));
      state.steerRad = THREE.MathUtils.clamp(state.steerRad, -MAX_STEER_RAD, MAX_STEER_RAD);
    }

    // Suspension tuning per class
    const isCommercial = input.classId === 'box_truck' || input.classId === 'semi_trailer';
    const isSport = input.classId === 'sports_fastback';
    const pitchGain = isCommercial ? 0.0038 : isSport ? 0.0042 : 0.0056;
    const rollGainRadPerG = isCommercial ? 0.056 : isSport ? 0.055 : 0.074;
    const stiffness = isCommercial ? 34 : isSport ? 54 : 44;
    const damping = isCommercial ? 9.2 : isSport ? 11.4 : 10.2;

    // Positive accelMs2 (throttle) -> +pitchRad (nose up / rear squat); negative accelMs2 (braking) -> -pitchRad (nose dive)
    const targetPitch = THREE.MathUtils.clamp(input.accelMs2 * pitchGain, -MAX_PITCH_RAD, MAX_PITCH_RAD);

    // Opposite lateral acceleration: turning right (+latAccelRight) rolls body left (+rollRad around +Z)
    const lateralG = THREE.MathUtils.clamp(state.estLatAccelRight / GRAVITY_MS2, -1.25, 1.25);
    const targetRoll = THREE.MathUtils.clamp(lateralG * rollGainRadPerG, -MAX_ROLL_RAD, MAX_ROLL_RAD);

    // 2-step spring-damper integration for frame-rate stability
    const subDt = dt * 0.5;
    for (let s = 0; s < 2; s++) {
      const pitchAcc = stiffness * (targetPitch - state.pitchRad) - damping * state.pitchVel;
      state.pitchVel += pitchAcc * subDt;
      state.pitchRad += state.pitchVel * subDt;

      const rollAcc = stiffness * (targetRoll - state.rollRad) - damping * state.rollVel;
      state.rollVel += rollAcc * subDt;
      state.rollRad += state.rollVel * subDt;
    }
    state.pitchRad = THREE.MathUtils.clamp(state.pitchRad, -MAX_PITCH_RAD, MAX_PITCH_RAD);
    state.rollRad = THREE.MathUtils.clamp(state.rollRad, -MAX_ROLL_RAD, MAX_ROLL_RAD);

    return state;
  }

  public pushVehicle(input: TrafficVehicleRenderInput): void {
    const spec = this.models[input.classId];
    const batch = this.classBatches.get(input.classId);
    if (!spec || !batch || batch.count >= this.perClassCapacity) return;

    const susp = this.updateSuspensionAndSteer(input, spec);

    // 1. Road-grounded transform (for wheels, contact shadow, and asphalt light pools)
    this.tmpRoadMat.compose(input.worldPos, input.roadQuat, this.unitScale);

    // 2. Sprung chassis transform pivoting around suspension height (y ≈ 0.35m)
    const pivotY = THREE.MathUtils.clamp(spec.meanWheelRadius, 0.33, 0.42);
    this.tmpEuler.set(susp.pitchRad, 0, susp.rollRad, 'ZXY');
    this.tmpSprungQuat.setFromEuler(this.tmpEuler);
    this.tmpPivot.set(0, pivotY, 0);
    this.tmpSprungOffset.copy(this.tmpPivot).applyQuaternion(this.tmpSprungQuat);
    this.tmpSprungOffset.subVectors(this.tmpPivot, this.tmpSprungOffset);
    this.tmpSprungLocalMat.compose(this.tmpSprungOffset, this.tmpSprungQuat, this.unitScale);
    this.tmpSprungWorldMat.multiplyMatrices(this.tmpRoadMat, this.tmpSprungLocalMat);

    // 3. Per-class chassis InstancedMeshes
    const cIdx = batch.count;
    this.tmpColor.set(input.paintColor);
    batch.bodyPaintInst.setMatrixAt(cIdx, this.tmpSprungWorldMat);
    batch.bodyPaintInst.setColorAt(cIdx, this.tmpColor);

    if (!this.mobileSimplify && batch.hasTrimGeo) batch.trimInst.setMatrixAt(cIdx, this.tmpSprungWorldMat);
    if (batch.hasGlassGeo) batch.glassInst.setMatrixAt(cIdx, this.tmpSprungWorldMat);
    if (!this.mobileSimplify && batch.hasChromeGeo) batch.chromeInst.setMatrixAt(cIdx, this.tmpSprungWorldMat);
    if (!this.mobileSimplify && batch.hasLensGeo) batch.lensCoverInst.setMatrixAt(cIdx, this.tmpSprungWorldMat);
    for (let ei = 0; ei < batch.extraInsts.length; ei++) {
      batch.extraInsts[ei].setMatrixAt(cIdx, this.tmpSprungWorldMat);
    }

    batch.count++;

    // 4. Pooled contact shadow firmly planted on road plane (y = +0.015)
    if (this.shadowCount < this.maxTotalVehicles) {
      this.tmpPos.set(0, 0.015, 0);
      this.tmpQuat.identity();
      this.tmpScale.set(spec.shadowWidth, 1, spec.shadowLength);
      this.tmpPartMat.compose(this.tmpPos, this.tmpQuat, this.tmpScale).premultiply(this.tmpRoadMat);
      this.contactShadowInst.setMatrixAt(this.shadowCount++, this.tmpPartMat);
    }

    // 5. Shared wheel assemblies (rubber tire + style rim + spinning rotor + stationary steered caliper)
    const wheels = spec.wheels;
    for (let w = 0; w < wheels.length; w++) {
      const wm = wheels[w];
      const steerYaw = wm.isFront ? susp.steerRad : 0;
      const totalYaw = steerYaw + (wm.isLeft ? Math.PI : 0);
      const localSpin = wm.isLeft ? -input.wheelSpin : input.wheelSpin;

      this.tmpYawQuat.setFromAxisAngle(this.yAxis, totalYaw);
      this.tmpSpinQuat.setFromAxisAngle(this.xAxis, localSpin);
      this.tmpQuat.copy(this.tmpYawQuat).multiply(this.tmpSpinQuat);

      this.tmpPos.set(wm.x, wm.y, wm.z);
      this.tmpScale.set(wm.width, wm.radius, wm.radius);

      // Spinning + Steered matrix (tire, rim, cross-drilled rotor)
      this.tmpPartMat.compose(this.tmpPos, this.tmpQuat, this.tmpScale).premultiply(this.tmpRoadMat);

      if (this.tireCount < this.maxWheels) {
        this.tireInst.setMatrixAt(this.tireCount++, this.tmpPartMat);
      }

      const activeRimStyle = this.mobileSimplify ? 'forged_10' : wm.rimStyle;
      const rimIm = this.rimInsts.get(activeRimStyle);
      const rimCount = this.rimCounts.get(activeRimStyle) ?? 0;
      if (rimIm && rimCount < this.maxWheels) {
        rimIm.setMatrixAt(rimCount, this.tmpPartMat);
        this.rimCounts.set(activeRimStyle, rimCount + 1);
      }

      if (!this.mobileSimplify && this.rotorCount < this.maxWheels) {
        this.rotorInst.setMatrixAt(this.rotorCount++, this.tmpPartMat);
      }

      // Stationary Steer-Only matrix for painted brake caliper (NEVER spins with wheelSpin!)
      if (!this.mobileSimplify && this.caliperCount < this.maxWheels) {
        this.tmpPartMat.compose(this.tmpPos, this.tmpYawQuat, this.tmpScale).premultiply(this.tmpRoadMat);
        this.caliperInst.setMatrixAt(this.caliperCount, this.tmpPartMat);
        this.tmpColor.setHex(wm.caliperColorHex);
        this.caliperInst.setColorAt(this.caliperCount, this.tmpColor);
        this.caliperCount++;
      }
    }

    // 6. Vehicle optics (sprung chassis matrix) & asphalt pools (road-grounded matrix)
    this.lightsFX.appendVehicleLights(this.tmpSprungWorldMat, spec, {
      lightsOn: input.lightsOn,
      braking: input.braking,
      flash: input.flash,
      blinkOn: input.blinkOn,
      signalSide: input.signalSide,
      hazard: input.hazard,
      inTunnel: input.inTunnel,
      distSq: input.distSq,
      roadTransform: this.tmpRoadMat,
    });
  }

  public commitFrame(): void {
    for (const batch of this.classBatches.values()) {
      const cnt = batch.count;
      this.commitPool(batch.bodyPaintInst, cnt);
      this.commitPool(batch.trimInst, !this.mobileSimplify && batch.hasTrimGeo ? cnt : 0);
      this.commitPool(batch.glassInst, batch.hasGlassGeo ? cnt : 0);
      this.commitPool(batch.chromeInst, !this.mobileSimplify && batch.hasChromeGeo ? cnt : 0);
      this.commitPool(batch.lensCoverInst, !this.mobileSimplify && batch.hasLensGeo ? cnt : 0);
      for (let ei = 0; ei < batch.extraInsts.length; ei++) {
        this.commitPool(batch.extraInsts[ei], cnt);
      }
    }

    this.commitPool(this.tireInst, this.tireCount);
    for (const style of RIM_STYLES) {
      this.commitPool(this.rimInsts.get(style)!, this.rimCounts.get(style) ?? 0);
    }
    this.commitPool(this.rotorInst, this.rotorCount);
    this.commitPool(this.caliperInst, this.caliperCount);
    this.commitPool(this.contactShadowInst, this.shadowCount);

    this.lightsFX.commitFrame();

    // Prune stale suspension entries for despawned vehicle IDs
    if (this.suspensionStates.size > this.maxTotalVehicles * 2) {
      for (const [vid, state] of this.suspensionStates) {
        if (this.frameId - state.lastFrameId > 120) {
          this.suspensionStates.delete(vid);
        }
      }
    }
  }

  private commitPool(im: THREE.InstancedMesh, count: number): void {
    im.count = count;
    im.visible = count > 0;
    if (count > 0) {
      im.instanceMatrix.needsUpdate = true;
      if (im.instanceColor) im.instanceColor.needsUpdate = true;
    }
  }

  public getDrawCallCount(): number {
    let calls = 0;
    for (const batch of this.classBatches.values()) {
      if (batch.bodyPaintInst.count > 0 && batch.bodyPaintInst.visible) calls++;
      if (batch.trimInst.count > 0 && batch.trimInst.visible) calls++;
      if (batch.glassInst.count > 0 && batch.glassInst.visible) calls++;
      if (batch.chromeInst.count > 0 && batch.chromeInst.visible) calls++;
      if (batch.lensCoverInst.count > 0 && batch.lensCoverInst.visible) calls++;
      for (let ei = 0; ei < batch.extraInsts.length; ei++) {
        if (batch.extraInsts[ei].count > 0 && batch.extraInsts[ei].visible) calls++;
      }
    }
    if (this.tireInst.count > 0 && this.tireInst.visible) calls++;
    for (const rimIm of this.rimInsts.values()) {
      if (rimIm.count > 0 && rimIm.visible) calls++;
    }
    if (this.rotorInst.count > 0 && this.rotorInst.visible) calls++;
    if (this.caliperInst.count > 0 && this.caliperInst.visible) calls++;
    if (this.contactShadowInst.count > 0 && this.contactShadowInst.visible) calls++;
    calls += this.lightsFX.getDrawCallCount();
    return calls;
  }

  public refreshClassFromSpec(
    classId: NPCVehicleClassId,
    extraParts?: Array<{ geometry: THREE.BufferGeometry; material: THREE.Material }>
  ): void {
    const spec = this.models[classId];
    const batch = this.classBatches.get(classId);
    if (!spec || !batch) return;

    batch.bodyPaintInst.geometry = spec.bodyPaintGeo;
    batch.trimInst.geometry = spec.trimMatGeo;
    batch.glassInst.geometry = spec.glassGeo;
    batch.chromeInst.geometry = spec.chromeGeo;
    batch.lensCoverInst.geometry = spec.lensCoverGeo;

    batch.hasTrimGeo = hasRenderableGeometry(spec.trimMatGeo);
    batch.hasGlassGeo = hasRenderableGeometry(spec.glassGeo);
    batch.hasChromeGeo = hasRenderableGeometry(spec.chromeGeo);
    batch.hasLensGeo = hasRenderableGeometry(spec.lensCoverGeo);

    for (const oldExtra of batch.extraInsts) {
      oldExtra.removeFromParent();
      oldExtra.geometry.dispose();
    }
    batch.extraInsts = [];
    if (extraParts) {
      for (const ep of extraParts) {
        if (!hasRenderableGeometry(ep.geometry)) continue;
        const im = this.createInstMesh(ep.geometry, ep.material, this.perClassCapacity, {
          castShadow: true,
          receiveShadow: true,
        });
        batch.extraInsts.push(im);
      }
    }
  }

  public dispose(): void {
    this.container.removeFromParent();
    for (const batch of this.classBatches.values()) {
      batch.bodyPaintInst.dispose();
      batch.trimInst.dispose();
      batch.glassInst.dispose();
      batch.chromeInst.dispose();
      batch.lensCoverInst.dispose();
    }
    this.classBatches.clear();
    this.suspensionStates.clear();

    this.tireInst.dispose();
    for (const rimIm of this.rimInsts.values()) {
      rimIm.dispose();
    }
    this.rimInsts.clear();
    this.rotorInst.dispose();
    this.caliperInst.dispose();
    this.contactShadowInst.dispose();

    this.sharedTireGeo.dispose();
    this.sharedRotorGeo.dispose();
    this.sharedCaliperGeo.dispose();
    for (const geo of this.rimGeos.values()) {
      geo.dispose();
    }
    this.rimGeos.clear();
    this.contactShadowGeo.dispose();

    this.lightsFX.dispose();
  }
}
