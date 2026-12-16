import * as THREE from 'three';
import { sampleWaterSurface, type WaterSample } from '../world/AtmosphereHydroContract';
import { WorldEnvironmentState } from '../world/WorldEnvironmentState';
import type { WaveImpulse } from '../world/water/InteractiveWaveSim';

export const HYDRO_LOCK_ALERT = 'WATER HYDRO-LOCK — PRESS [R] TO RECOVER';

const DEFAULT_MASS_KG = 1420;
const WATER_DENSITY_KG_M3 = 1025;
const GRAVITY_MPS2 = 9.81;

const AQUAPLANE_SPEED_START_MPS = 30.5; // 110 km/h
const AQUAPLANE_SPEED_FULL_MPS = 52.0; // ~187 km/h
const AQUAPLANE_MIN_DEPTH_M = 0.018;
const AQUAPLANE_FULL_DEPTH_M = 0.068;
const AQUAPLANE_MIN_GRIP = 0.22;

const SHALLOW_MIN_M = 0.04;
const SHALLOW_MAX_M = 0.45;
const DEEP_WATER_ENTRY_M = 0.36;
const WATERLINE_EQUILIBRIUM_M = 0.37;
const KEEL_TO_BOTTOM_M = 0.08;
const HYDRO_LOCK_DEPTH_M = 0.44;
const ENGINE_INTAKE_LOCAL_Y = 0.16;

// Calibrated so at 0.58m equilibrium waterline, total 4-corner displaced water balances 1420 kg
const CORNER_HULL_PLANFORM_M2 =
  (DEFAULT_MASS_KG / (4 * WATER_DENSITY_KG_M3)) /
  (WATERLINE_EQUILIBRIUM_M - KEEL_TO_BOTTOM_M);

export interface WaterSprayEvent {
  pos: THREE.Vector3;
  vel: THREE.Vector3;
  intensity: number;
}

export interface WaterWheelInput {
  hardpointLocal?: THREE.Vector3;
  hubOffsetY?: number;
  radius?: number;
  omega?: number;
  grounded?: boolean;
}

export interface WaterPhysicsStepInput {
  position: THREE.Vector3;
  velocity: THREE.Vector3;
  quaternion: THREE.Quaternion;
  angularVelocity: THREE.Vector3;
  simTimeSec: number;
  dt: number;
  worldOffset?: THREE.Vector3;
  massKg?: number;
  wheels?: ReadonlyArray<WaterWheelInput>;
}

export interface WaterPhysicsStepResult {
  forceWorld: THREE.Vector3;
  torqueWorld: THREE.Vector3;
  wheelGripMults: [number, number, number, number];
  wheelWaterDepths: [number, number, number, number];
  maxSubmergenceM: number;
  aquaplaneFactor: number;
  isSubmerged: boolean;
  isHydroLocked: boolean;
  alertMessage: string | null;
  wakeImpulses: WaveImpulse[];
  sprayEvents: WaterSprayEvent[];
}

interface DefaultWheelGeom {
  x: number;
  z: number;
  radius: number;
  defaultHubY: number;
  isLeft: boolean;
  isFront: boolean;
}

const DEFAULT_WHEELS: readonly DefaultWheelGeom[] = [
  { x: -0.85, z: -1.36, radius: 0.345, defaultHubY: -0.026, isLeft: true, isFront: true },
  { x: 0.85, z: -1.36, radius: 0.345, defaultHubY: -0.026, isLeft: false, isFront: true },
  { x: -0.87, z: 1.34, radius: 0.36, defaultHubY: -0.011, isLeft: true, isFront: false },
  { x: 0.87, z: 1.34, radius: 0.36, defaultHubY: -0.011, isLeft: false, isFront: false },
];

const CHASSIS_CORNERS_LOCAL: readonly THREE.Vector3[] = [
  new THREE.Vector3(-1.02, -0.22, -2.08),
  new THREE.Vector3(1.02, -0.22, -2.08),
  new THREE.Vector3(-1.04, -0.22, 2.02),
  new THREE.Vector3(1.04, -0.22, 2.02),
];

function createEmptyWaterSample(): WaterSample {
  return {
    waterLevel: -9999,
    waveHeight: -9999,
    normal: new THREE.Vector3(0, 1, 0),
    flowVelocity: new THREE.Vector2(0, 0),
    depthOverTerrain: 0,
    isSubmerged: false,
    bodyType: 'none',
  };
}

/**
 * Deterministic 120Hz vehicle hydrodynamic solver evaluating `sampleWaterSurface`
 * at all 4 wheel hubs and 4 chassis hull corners:
 * - Puddles & shallow water (0.04m - 0.45m): velocity-squared drag, downward splash drag,
 *   asymmetric left/right steering pull torque, and aquaplaning grip collapse above 110 km/h.
 * - Deep water (> 0.48m): 4-corner Archimedes buoyancy balanced at ~0.58m waterline,
 *   Gerstner wave pitching/bobbing, seabed floor cushion, linear/quadratic drag,
 *   rotational pitch/roll/yaw damping, and engine intake hydro-lock trigger.
 */
export class WaterPhysics {
  public isHydroLocked = false;

  private readonly forceWorld = new THREE.Vector3();
  private readonly torqueWorld = new THREE.Vector3();
  private readonly dragForceTotal = new THREE.Vector3();
  private readonly wheelGripMults: [number, number, number, number] = [1, 1, 1, 1];
  private readonly wheelWaterDepths: [number, number, number, number] = [0, 0, 0, 0];
  private readonly wakeImpulses: WaveImpulse[] = [];
  private readonly sprayEvents: WaterSprayEvent[] = [];

  private readonly sampleScratch = createEmptyWaterSample();
  private readonly tmpUp = new THREE.Vector3();
  private readonly tmpRight = new THREE.Vector3();
  private readonly tmpBack = new THREE.Vector3();
  private readonly tmpLocalPt = new THREE.Vector3();
  private readonly tmpWorldPt = new THREE.Vector3();
  private readonly tmpLeverR = new THREE.Vector3();
  private readonly tmpPointVel = new THREE.Vector3();
  private readonly tmpRelVel = new THREE.Vector3();
  private readonly tmpCornerDrag = new THREE.Vector3();
  private readonly tmpCross = new THREE.Vector3();
  private readonly tmpBuoyDir = new THREE.Vector3();
  private readonly tmpInvQuat = new THREE.Quaternion();
  private readonly tmpAngLocal = new THREE.Vector3();
  private readonly tmpDampTorqueLocal = new THREE.Vector3();
  private readonly tmpDampTorqueWorld = new THREE.Vector3();
  private readonly tmpIntakeWorld = new THREE.Vector3();
  private readonly worldUp = new THREE.Vector3(0, 1, 0);

  private sprayEmitAccum = 0;
  private wakeEmitAccum = 0;

  public reset(): void {
    this.isHydroLocked = false;
    this.sprayEmitAccum = 0;
    this.wakeEmitAccum = 0;
    this.forceWorld.set(0, 0, 0);
    this.torqueWorld.set(0, 0, 0);
    this.wheelGripMults.fill(1);
    this.wheelWaterDepths.fill(0);
    this.wakeImpulses.length = 0;
    this.sprayEvents.length = 0;
  }

  public step(input: WaterPhysicsStepInput): WaterPhysicsStepResult {
    const dt = THREE.MathUtils.clamp(input.dt, 1 / 240, 0.025);
    const massKg = input.massKg ?? DEFAULT_MASS_KG;
    const worldOffset = input.worldOffset ?? WorldEnvironmentState.uniforms.uWorldOffset.value;

    this.forceWorld.set(0, 0, 0);
    this.torqueWorld.set(0, 0, 0);
    this.dragForceTotal.set(0, 0, 0);
    this.wheelGripMults[0] = 1;
    this.wheelGripMults[1] = 1;
    this.wheelGripMults[2] = 1;
    this.wheelGripMults[3] = 1;
    this.wheelWaterDepths[0] = 0;
    this.wheelWaterDepths[1] = 0;
    this.wheelWaterDepths[2] = 0;
    this.wheelWaterDepths[3] = 0;
    this.wakeImpulses.length = 0;
    this.sprayEvents.length = 0;

    this.tmpUp.set(0, 1, 0).applyQuaternion(input.quaternion).normalize();
    this.tmpRight.set(1, 0, 0).applyQuaternion(input.quaternion).normalize();
    this.tmpBack.set(0, 0, 1).applyQuaternion(input.quaternion).normalize();

    this.sprayEmitAccum += dt;
    this.wakeEmitAccum += dt;
    const emitSpray = this.sprayEmitAccum >= 1 / 60;
    if (emitSpray) this.sprayEmitAccum %= 1 / 60;
    const emitWake = this.wakeEmitAccum >= 1 / 60;
    if (emitWake) this.wakeEmitAccum %= 1 / 60;

    let maxSubmergenceM = 0;
    let maxAquaplane = 0;
    let submergedPoints = 0;

    // -------------------------------------------------------------------------
    // 1. Evaluate all 4 wheel hubs (shallow drag, puddle torque, aquaplaning)
    // -------------------------------------------------------------------------
    for (let i = 0; i < 4; i++) {
      const def = DEFAULT_WHEELS[i];
      const wIn = input.wheels?.[i];
      const localX = wIn?.hardpointLocal ? wIn.hardpointLocal.x : def.x;
      const localZ = wIn?.hardpointLocal ? wIn.hardpointLocal.z : def.z;
      const hubY = wIn?.hubOffsetY ?? def.defaultHubY;
      const radius = wIn?.radius ?? def.radius;

      // Wheel hub world position
      this.tmpLocalPt.set(localX, hubY, localZ);
      this.tmpWorldPt.copy(this.tmpLocalPt).applyQuaternion(input.quaternion).add(input.position);

      const absX = this.tmpWorldPt.x + worldOffset.x;
      const absZ = this.tmpWorldPt.z + worldOffset.z;
      const sample = sampleWaterSurface(absX, absZ, input.simTimeSec, this.sampleScratch);

      if (sample.bodyType === 'none' || !sample.isSubmerged) {
        continue;
      }

      const wheelBottomY = this.tmpWorldPt.y - radius;
      const depth = Math.max(0, sample.waveHeight - wheelBottomY);

      if (depth <= 0.002) {
        continue;
      }

      this.wheelWaterDepths[i] = depth;
      maxSubmergenceM = Math.max(maxSubmergenceM, depth);
      submergedPoints++;

      // Lever arm from vehicle CG to wheel contact patch
      this.tmpLeverR.copy(this.tmpWorldPt).addScaledVector(this.tmpUp, -radius * 0.5).sub(input.position);
      this.tmpPointVel.crossVectors(input.angularVelocity, this.tmpLeverR).add(input.velocity);
      this.tmpRelVel.set(
        this.tmpPointVel.x - sample.flowVelocity.x,
        this.tmpPointVel.y,
        this.tmpPointVel.z - sample.flowVelocity.y
      );

      const horizSpeedSq = this.tmpRelVel.x * this.tmpRelVel.x + this.tmpRelVel.z * this.tmpRelVel.z;
      const horizSpeed = Math.sqrt(horizSpeedSq);
      const wheelSurfaceSpeed = Math.abs((wIn?.omega ?? 0) * radius);
      const effectiveSpeed = Math.max(horizSpeed, wheelSurfaceSpeed * 0.85);

      // High-speed Aquaplaning above 110 km/h (30.5 m/s) when water > 0.018m
      let aqua = 0;
      if (effectiveSpeed > AQUAPLANE_SPEED_START_MPS && depth > AQUAPLANE_MIN_DEPTH_M) {
        const speedT = THREE.MathUtils.smoothstep(
          effectiveSpeed,
          AQUAPLANE_SPEED_START_MPS,
          AQUAPLANE_SPEED_FULL_MPS
        );
        const depthT = THREE.MathUtils.smoothstep(
          depth,
          AQUAPLANE_MIN_DEPTH_M,
          AQUAPLANE_FULL_DEPTH_M
        );
        aqua = speedT * depthT;
      }
      maxAquaplane = Math.max(maxAquaplane, aqua);

      const shallowGripLoss = THREE.MathUtils.smoothstep(depth, 0.005, 0.28) * 0.2;
      const baseWetGrip = 1.0 - shallowGripLoss;
      this.wheelGripMults[i] = THREE.MathUtils.clamp(
        THREE.MathUtils.lerp(baseWetGrip, AQUAPLANE_MIN_GRIP, aqua),
        AQUAPLANE_MIN_GRIP,
        1.0
      );

      // Shallow water / puddle hydrodynamic drag + downward splash drag (0.04m - 0.45m and smoothly into deep)
      if (depth >= SHALLOW_MIN_M * 0.5 && horizSpeed > 0.25) {
        const shallowWeight = THREE.MathUtils.smoothstep(depth, 0.02, SHALLOW_MIN_M);
        const submergedTireHeight = Math.min(radius * 2.0, depth);
        const frontalArea = 0.29 * submergedTireHeight;
        // Wedge displacement Cd ~ 0.30 in shallow puddles, rising slightly in deeper water
        const shallowBlend = 1 - THREE.MathUtils.smoothstep(depth, SHALLOW_MAX_M, 0.65);
        const dragCoeff = THREE.MathUtils.lerp(0.42, 0.30, shallowBlend);
        const dragMag = 0.5 * WATER_DENSITY_KG_M3 * dragCoeff * frontalArea * horizSpeedSq * shallowWeight;

        const invSpd = 1 / horizSpeed;
        const fx = -this.tmpRelVel.x * invSpd * dragMag;
        const fz = -this.tmpRelVel.z * invSpd * dragMag;
        // Downward hydrodynamic splash reaction when ploughing water at speed
        const downSplashDrag = -Math.min(1800, dragMag * 0.16) * shallowBlend;

        this.dragForceTotal.x += fx;
        this.dragForceTotal.y += downSplashDrag;
        this.dragForceTotal.z += fz;

        // Asymmetric wheel lever torque naturally pulls steering/yaw toward deeper puddle side
        this.tmpCornerDrag.set(fx, downSplashDrag, fz);
        this.tmpCross.crossVectors(this.tmpLeverR, this.tmpCornerDrag);
        this.torqueWorld.add(this.tmpCross);
      }

      // Tire wake impulse & water splash spawn event
      if (emitWake && (effectiveSpeed > 1.5 || Math.abs(this.tmpRelVel.y) > 0.6)) {
        const depthFactor = THREE.MathUtils.clamp(depth / 0.14, 0.25, 1.35);
        const impStrength = THREE.MathUtils.clamp(
          (0.08 + effectiveSpeed * 0.012 + Math.max(0, -this.tmpRelVel.y) * 0.18) * depthFactor,
          0.04,
          0.75
        );
        this.wakeImpulses.push({
          absX,
          absZ,
          radiusM: 0.44 + Math.min(0.45, depth * 0.8),
          strength: impStrength,
        });
      }

      if (emitSpray && (effectiveSpeed > 5.5 || this.tmpRelVel.y < -1.1) && depth > 0.015) {
        const sideSign = def.isLeft ? -1 : 1;
        const speedNorm = THREE.MathUtils.clamp(effectiveSpeed / 50, 0, 1);
        const splashBoost = Math.max(0, -this.tmpRelVel.y) * 0.55;
        const intensity = THREE.MathUtils.clamp(
          THREE.MathUtils.smoothstep(depth, 0.015, 0.18) * (0.28 + 0.72 * speedNorm) + splashBoost * 0.25,
          0.08,
          1.0
        );
        const pos = new THREE.Vector3(
          this.tmpWorldPt.x,
          sample.waveHeight + 0.04,
          this.tmpWorldPt.z
        );
        const vel = new THREE.Vector3()
          .addScaledVector(this.tmpBack, effectiveSpeed * (def.isFront ? 0.18 : 0.26))
          .addScaledVector(this.tmpRight, sideSign * (1.35 + effectiveSpeed * 0.13))
          .addScaledVector(this.tmpUp, 1.65 + speedNorm * 2.4 + splashBoost);
        this.sprayEvents.push({ pos, vel, intensity });
      }
    }

    // Reinforce asymmetric puddle steering pull torque from L/R puddle depth difference
    const frontDepthDiff = this.wheelWaterDepths[0] - this.wheelWaterDepths[1]; // >0 left deeper -> +yaw (left pull)
    const rearDepthDiff = this.wheelWaterDepths[2] - this.wheelWaterDepths[3];
    const weightedDiff = frontDepthDiff * 0.72 + rearDepthDiff * 0.28;
    const carForwardSpeed = Math.abs(input.velocity.dot(this.tmpBack));
    if (Math.abs(weightedDiff) > 0.008 && carForwardSpeed > 4.0) {
      const pullTorque = weightedDiff * carForwardSpeed * 95.0;
      this.torqueWorld.addScaledVector(this.tmpUp, pullTorque);
    }

    // -------------------------------------------------------------------------
    // 2. Evaluate all 4 chassis hull corners (Archimedes buoyancy, wave bobbing,
    //    seabed support, hydrodynamic damping)
    // -------------------------------------------------------------------------
    let avgHullSubRatio = 0;
    let totalVerticalBuoyancy = 0;

    for (let c = 0; c < 4; c++) {
      const cornerLocal = CHASSIS_CORNERS_LOCAL[c];
      this.tmpWorldPt.copy(cornerLocal).applyQuaternion(input.quaternion).add(input.position);

      const absX = this.tmpWorldPt.x + worldOffset.x;
      const absZ = this.tmpWorldPt.z + worldOffset.z;
      const sample = sampleWaterSurface(absX, absZ, input.simTimeSec, this.sampleScratch);

      if (sample.bodyType === 'none' || !sample.isSubmerged) {
        continue;
      }

      // Submergence relative to tire/ground baseline (-0.371m = keel - 0.151m)
      const cornerBottomY = this.tmpWorldPt.y - KEEL_TO_BOTTOM_M;
      const cornerSub = Math.max(0, sample.waveHeight - cornerBottomY);
      if (cornerSub <= 0.002) {
        continue;
      }

      maxSubmergenceM = Math.max(maxSubmergenceM, cornerSub);
      submergedPoints++;

      this.tmpLeverR.copy(this.tmpWorldPt).sub(input.position);
      this.tmpPointVel.crossVectors(input.angularVelocity, this.tmpLeverR).add(input.velocity);
      this.tmpRelVel.set(
        this.tmpPointVel.x - sample.flowVelocity.x,
        this.tmpPointVel.y,
        this.tmpPointVel.z - sample.flowVelocity.y
      );

      // Seabed non-penetration support prevents sinking through deep seabed/riverbed
      const seabedY = sample.waveHeight - sample.depthOverTerrain;
      const seabedPen = seabedY + 0.06 - this.tmpWorldPt.y;
      if (seabedPen > 0) {
        const bedForceY =
          seabedPen * 48000 + (this.tmpPointVel.y < 0 ? -this.tmpPointVel.y * 3400 : 0);
        this.forceWorld.y += bedForceY;
        this.tmpCornerDrag.set(0, bedForceY, 0);
        this.tmpCross.crossVectors(this.tmpLeverR, this.tmpCornerDrag);
        this.torqueWorld.add(this.tmpCross);
      }

      // Hull keel immersion begins above 0.151m; full Archimedes displacement past 0.48m
      const hullDraft = Math.max(0, Math.min(cornerSub - KEEL_TO_BOTTOM_M, 1.12));
      if (hullDraft <= 0.001) {
        continue;
      }

      const deepBlend = THREE.MathUtils.smoothstep(cornerSub, 0.26, DEEP_WATER_ENTRY_M);
      const buoyancyScale = 0.25 + 0.75 * deepBlend;
      const displacedVolume = CORNER_HULL_PLANFORM_M2 * hullDraft * buoyancyScale;
      const buoyMag = displacedVolume * WATER_DENSITY_KG_M3 * GRAVITY_MPS2;
      totalVerticalBuoyancy += buoyMag;

      // Tilt buoyancy subtly toward live Gerstner wave normal so car surfs/pitches with swells
      this.tmpBuoyDir.copy(this.worldUp).lerp(sample.normal, 0.24).normalize();
      this.tmpCornerDrag.copy(this.tmpBuoyDir).multiplyScalar(buoyMag);
      this.forceWorld.add(this.tmpCornerDrag);
      this.tmpCross.crossVectors(this.tmpLeverR, this.tmpCornerDrag);
      this.torqueWorld.add(this.tmpCross);

      // Hydrodynamic hull drag (linear + quadratic) & vertical heave damping
      const subRatio = THREE.MathUtils.clamp(hullDraft / 0.68, 0, 1);
      avgHullSubRatio += subRatio * 0.25;

      const horizSpeedSq = this.tmpRelVel.x * this.tmpRelVel.x + this.tmpRelVel.z * this.tmpRelVel.z;
      const horizSpeed = Math.sqrt(horizSpeedSq);
      let fx = 0;
      let fz = 0;
      if (horizSpeed > 0.05) {
        const hDragMag = (195 * horizSpeed + 265 * horizSpeedSq) * subRatio;
        const invH = 1 / horizSpeed;
        fx = -this.tmpRelVel.x * invH * hDragMag;
        fz = -this.tmpRelVel.z * invH * hDragMag;
      }

      // Vertical heave damping (critical-ratio ~0.5 for natural ocean bobbing without pogo)
      const fy = -(1720 * this.tmpRelVel.y + 420 * this.tmpRelVel.y * Math.abs(this.tmpRelVel.y)) * subRatio;

      this.dragForceTotal.x += fx;
      this.dragForceTotal.y += fy;
      this.dragForceTotal.z += fz;

      this.tmpCornerDrag.set(fx, fy, fz);
      this.tmpCross.crossVectors(this.tmpLeverR, this.tmpCornerDrag);
      this.torqueWorld.add(this.tmpCross);

      // Hull bow/stern Kelvin wake & wave-bobbing ripples + splashdown spray
      if (emitWake && (horizSpeed > 0.6 || Math.abs(this.tmpRelVel.y) > 0.14 || subRatio > 0.18)) {
        const hullStrength = THREE.MathUtils.clamp(
          (horizSpeed * 0.022 + Math.abs(this.tmpRelVel.y) * 0.28 + 0.09) * Math.max(0.25, subRatio),
          0.08,
          0.95
        );
        this.wakeImpulses.push({
          absX,
          absZ,
          radiusM: 0.96,
          strength: hullStrength,
        });
      }

      if (emitSpray && (horizSpeed > 1.8 || Math.abs(this.tmpRelVel.y) > 0.38) && this.sprayEvents.length < 8) {
        const splashVel = Math.max(0, Math.abs(this.tmpRelVel.y));
        const sideSign = cornerLocal.x < 0 ? -1 : 1;
        const pos = new THREE.Vector3(
          this.tmpWorldPt.x,
          sample.waveHeight + 0.06,
          this.tmpWorldPt.z
        );
        const vel = new THREE.Vector3()
          .addScaledVector(this.tmpBack, horizSpeed * 0.16)
          .addScaledVector(this.tmpRight, sideSign * (1.8 + horizSpeed * 0.14))
          .addScaledVector(this.tmpUp, 1.9 + splashVel * 0.72 + horizSpeed * 0.11);
        this.sprayEvents.push({
          pos,
          vel,
          intensity: THREE.MathUtils.clamp((horizSpeed * 0.058 + splashVel * 0.28) * Math.max(0.3, subRatio), 0.18, 1.0),
        });
      }
    }

    // Clamp total hydrodynamic drag impulse so high-speed plunges never reverse velocity in 1 substep
    const maxHorizDeltaF = (massKg * Math.max(1.0, Math.hypot(input.velocity.x, input.velocity.z)) * 0.55) / dt;
    const dragHorizMag = Math.hypot(this.dragForceTotal.x, this.dragForceTotal.z);
    if (dragHorizMag > maxHorizDeltaF && dragHorizMag > 1e-4) {
      const s = maxHorizDeltaF / dragHorizMag;
      this.dragForceTotal.x *= s;
      this.dragForceTotal.z *= s;
    }

    const maxVertDeltaF = (massKg * Math.max(1.5, Math.abs(input.velocity.y)) * 0.65 + totalVerticalBuoyancy) / dt;
    if (Math.abs(this.dragForceTotal.y) > maxVertDeltaF) {
      this.dragForceTotal.y = Math.sign(this.dragForceTotal.y) * maxVertDeltaF;
    }

    this.forceWorld.add(this.dragForceTotal);

    // -------------------------------------------------------------------------
    // 3. Rotational pitch/roll/yaw hydrodynamic water damping
    // -------------------------------------------------------------------------
    if (avgHullSubRatio > 0.01) {
      this.tmpInvQuat.copy(input.quaternion).invert();
      this.tmpAngLocal.copy(input.angularVelocity).applyQuaternion(this.tmpInvQuat);

      const dampPitch = -this.tmpAngLocal.x * (920 + 380 * Math.abs(this.tmpAngLocal.x)) * avgHullSubRatio;
      const dampYaw = -this.tmpAngLocal.y * (1850 + 860 * Math.abs(this.tmpAngLocal.y)) * avgHullSubRatio;
      const dampRoll = -this.tmpAngLocal.z * (490 + 240 * Math.abs(this.tmpAngLocal.z)) * avgHullSubRatio;

      this.tmpDampTorqueLocal.set(dampPitch, dampYaw, dampRoll);
      this.tmpDampTorqueWorld.copy(this.tmpDampTorqueLocal).applyQuaternion(input.quaternion);
      this.torqueWorld.add(this.tmpDampTorqueWorld);
    }

    // -------------------------------------------------------------------------
    // 4. Engine Intake Hydro-Lock Check (lower intake flooded past 0.44m ocean/river submergence)
    // -------------------------------------------------------------------------
    if (!this.isHydroLocked && maxSubmergenceM > HYDRO_LOCK_DEPTH_M) {
      this.tmpLocalPt.set(0, ENGINE_INTAKE_LOCAL_Y, 0);
      this.tmpIntakeWorld.copy(this.tmpLocalPt).applyQuaternion(input.quaternion).add(input.position);
      const intakeSample = sampleWaterSurface(
        this.tmpIntakeWorld.x + worldOffset.x,
        this.tmpIntakeWorld.z + worldOffset.z,
        input.simTimeSec,
        this.sampleScratch
      );
      if (
        intakeSample.bodyType !== 'none' &&
        intakeSample.isSubmerged &&
        (this.tmpIntakeWorld.y < intakeSample.waveHeight + 0.08 || maxSubmergenceM > 0.54)
      ) {
        this.isHydroLocked = true;
      }
    }

    return {
      forceWorld: this.forceWorld,
      torqueWorld: this.torqueWorld,
      wheelGripMults: this.wheelGripMults,
      wheelWaterDepths: this.wheelWaterDepths,
      maxSubmergenceM,
      aquaplaneFactor: maxAquaplane,
      isSubmerged: submergedPoints > 0 && maxSubmergenceM > 0.015,
      isHydroLocked: this.isHydroLocked,
      alertMessage: this.isHydroLocked ? HYDRO_LOCK_ALERT : null,
      wakeImpulses: this.wakeImpulses,
      sprayEvents: this.sprayEvents,
    };
  }
}
