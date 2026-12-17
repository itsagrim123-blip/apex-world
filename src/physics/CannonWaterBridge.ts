import * as CANNON from 'cannon-es';
import * as THREE from 'three';
import { sampleWaterSurface, type WaterSample } from '../world/AtmosphereHydroContract';
import {
  CANNON_DEMO_REFERENCE_PARAMS,
  type WaterSprayImpulseEvent,
  type WaterWakeImpulseEvent,
} from './CannonPhysicsContract';

const MAX_POOLED_EVENTS = 16;

function clamp(v: number, min: number, max: number): number {
  return v < min ? min : v > max ? max : v;
}

function clamp01(v: number): number {
  return v < 0 ? 0 : v > 1 ? 1 : v;
}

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

export interface CannonWaterBridgeOptions {
  /** Fallback chassis mass in kg when `body.mass <= 0` (default 1350). */
  chassisMassKg?: number;
  /** Gravitational acceleration magnitude in m/s^2 (default 9.82). */
  gravity?: number;
  /** Intake height above vehicle keel at which engine hydrolock triggers (default 0.75 m). */
  intakeHeightM?: number;
  /** Total buoyancy multiplier relative to vehicle weight at full hull draft (default 1.68). */
  buoyancyFactor?: number;
  /** Effective submerged hull height for linear Archimedes volume interpolation (default 0.72 m). */
  effectiveHullHeightM?: number;
  /** Local Y offset of vehicle bottom/keel below chassis body origin (default -0.34 m). */
  keelLocalY?: number;
  /** Half-track X distance for corner buoyancy/water sampling (default 0.86 m). */
  cornerHalfWidthM?: number;
  /** Forward Z offset for front corner sampling (default -1.58 m). */
  frontCornerZ?: number;
  /** Rearward Z offset for rear corner sampling (default 1.56 m). */
  rearCornerZ?: number;
  /** Quadratic water drag coefficient (N / (m/s)^2 total across submerged hull, default 360). */
  quadraticDragCoeff?: number;
  /** Linear viscous water drag coefficient (N / (m/s) total across submerged hull, default 55). */
  linearDragCoeff?: number;
  /** Vertical heave damping coefficient per submerged hull (N / (m/s), default 2400). */
  heaveDampingCoeff?: number;
  /** Rotational damping torque coefficient in deep water (default 520). */
  angularWaterDamping?: number;
  /** Quadratic puddle displacement drag coefficient across corners (default 42). */
  puddleDragCoeff?: number;
  /** Speed (m/s) at which dynamic tire aquaplaning begins in puddles (default 13.5 m/s). */
  aquaplaneStartSpeedMs?: number;
  /** Speed (m/s) at which dynamic aquaplaning saturates (default 42.0 m/s). */
  aquaplaneFullSpeedMs?: number;
  /** Whether hydrolock remains latched until `reset()` is called (default true). */
  latchHydrolock?: boolean;
}

export interface WaterBridgeStepResult {
  waterDepthM: number;
  aquaplaneFactor: number;
  isWaterSubmerged: boolean;
  isHydroLocked: boolean;
  waterAlert: string | null;
  primaryBodyType: WaterSample['bodyType'];
  submergedCornerCount: number;
  waterLevelY: number;
  waveHeightY: number;
  /** Asymmetric left/right puddle drag bias (-1 left, +1 right) */
  lateralPullFactor: number;
  /** Suggested tire grip multiplier (1.0 dry -> 0.35 full aquaplane) */
  gripScale: number;
}

export type OriginOffsetLike = {
  x: number;
  y?: number;
  z: number;
};

/**
 * Hydrodynamics & aquaplaning bridge coupling a `cannon-es` chassis `CANNON.Body`
 * to the deterministic CPU `sampleWaterSurface` wave spectrum (ocean, river, and rain puddles).
 * Evaluates all 4 corners + chassis center using Floating-Origin `originOffset` invariance,
 * applies Archimedes corner buoyancy forces, quadratic speed^2 drag, cornering puddle damping,
 * and populates preallocated `WaterWakeImpulseEvent` & `WaterSprayImpulseEvent` pools with
 * zero per-frame heap allocations.
 */
export class CannonWaterBridge {
  public readonly chassisMassKg: number;
  public readonly gravity: number;
  public readonly intakeHeightM: number;
  public readonly buoyancyFactor: number;
  public readonly effectiveHullHeightM: number;
  public readonly keelLocalY: number;
  public readonly quadraticDragCoeff: number;
  public readonly linearDragCoeff: number;
  public readonly heaveDampingCoeff: number;
  public readonly angularWaterDamping: number;
  public readonly puddleDragCoeff: number;
  public readonly aquaplaneStartSpeedMs: number;
  public readonly aquaplaneFullSpeedMs: number;
  public readonly latchHydrolock: boolean;

  private hydroLocked = false;
  private sprayCooldown = 0;

  // Preallocated sample structures (4 corners: FL, FR, RL, RR + center)
  private readonly cornerLocalPts: readonly [
    CANNON.Vec3,
    CANNON.Vec3,
    CANNON.Vec3,
    CANNON.Vec3,
  ];
  private readonly centerLocalPt: CANNON.Vec3;
  private readonly cornerSamples: readonly [
    WaterSample,
    WaterSample,
    WaterSample,
    WaterSample,
  ];
  private readonly centerSample: WaterSample = createEmptyWaterSample();

  // Preallocated local unit directions & cannon-es scratch vectors
  private readonly localRight = new CANNON.Vec3(1, 0, 0);
  private readonly localForward = new CANNON.Vec3(0, 0, -1);
  private readonly tmpWorldRight = new CANNON.Vec3();
  private readonly tmpWorldForward = new CANNON.Vec3();
  private readonly tmpCornerWorld = new CANNON.Vec3();
  private readonly tmpRelWorld = new CANNON.Vec3();
  private readonly tmpPointVel = new CANNON.Vec3();
  private readonly tmpForce = new CANNON.Vec3();
  private readonly tmpTorque = new CANNON.Vec3();

  // Zero-allocation pooled output event buffers
  private readonly wakePool: WaterWakeImpulseEvent[];
  private readonly sprayPool: WaterSprayImpulseEvent[];
  private pendingWakeCount = 0;
  private pendingSprayCount = 0;

  private readonly stateOut: WaterBridgeStepResult = {
    waterDepthM: 0,
    aquaplaneFactor: 0,
    isWaterSubmerged: false,
    isHydroLocked: false,
    waterAlert: null,
    primaryBodyType: 'none',
    submergedCornerCount: 0,
    waterLevelY: -9999,
    waveHeightY: -9999,
    lateralPullFactor: 0,
    gripScale: 1,
  };

  constructor(options: CannonWaterBridgeOptions = {}) {
    this.chassisMassKg =
      options.chassisMassKg ?? CANNON_DEMO_REFERENCE_PARAMS.supercarMassKg;
    this.gravity =
      options.gravity ?? Math.abs(CANNON_DEMO_REFERENCE_PARAMS.gravityY);
    this.intakeHeightM = options.intakeHeightM ?? 0.75;
    this.buoyancyFactor = options.buoyancyFactor ?? 1.68;
    this.effectiveHullHeightM = Math.max(0.2, options.effectiveHullHeightM ?? 0.72);
    this.keelLocalY = options.keelLocalY ?? -0.34;
    this.quadraticDragCoeff = options.quadraticDragCoeff ?? 360;
    this.linearDragCoeff = options.linearDragCoeff ?? 55;
    this.heaveDampingCoeff = options.heaveDampingCoeff ?? 2400;
    this.angularWaterDamping = options.angularWaterDamping ?? 520;
    this.puddleDragCoeff = options.puddleDragCoeff ?? 42;
    this.aquaplaneStartSpeedMs = options.aquaplaneStartSpeedMs ?? 13.5;
    this.aquaplaneFullSpeedMs = options.aquaplaneFullSpeedMs ?? 42.0;
    this.latchHydrolock = options.latchHydrolock ?? true;

    const halfW = options.cornerHalfWidthM ?? 0.86;
    const frontZ = options.frontCornerZ ?? -1.58;
    const rearZ = options.rearCornerZ ?? 1.56;

    this.cornerLocalPts = [
      new CANNON.Vec3(-halfW, this.keelLocalY, frontZ), // FL
      new CANNON.Vec3(halfW, this.keelLocalY, frontZ), // FR
      new CANNON.Vec3(-halfW, this.keelLocalY, rearZ), // RL
      new CANNON.Vec3(halfW, this.keelLocalY, rearZ), // RR
    ];
    this.centerLocalPt = new CANNON.Vec3(0, this.keelLocalY, 0);

    this.cornerSamples = [
      createEmptyWaterSample(),
      createEmptyWaterSample(),
      createEmptyWaterSample(),
      createEmptyWaterSample(),
    ];

    this.wakePool = new Array<WaterWakeImpulseEvent>(MAX_POOLED_EVENTS);
    this.sprayPool = new Array<WaterSprayImpulseEvent>(MAX_POOLED_EVENTS);
    for (let i = 0; i < MAX_POOLED_EVENTS; i++) {
      this.wakePool[i] = { absX: 0, absZ: 0, radiusM: 0.5, strength: 0 };
      this.sprayPool[i] = {
        pos: new THREE.Vector3(),
        vel: new THREE.Vector3(),
        intensity: 0,
      };
    }
  }

  public reset(): void {
    this.hydroLocked = false;
    this.sprayCooldown = 0;
    this.pendingWakeCount = 0;
    this.pendingSprayCount = 0;
    this.stateOut.waterDepthM = 0;
    this.stateOut.aquaplaneFactor = 0;
    this.stateOut.isWaterSubmerged = false;
    this.stateOut.isHydroLocked = false;
    this.stateOut.waterAlert = null;
    this.stateOut.primaryBodyType = 'none';
    this.stateOut.submergedCornerCount = 0;
    this.stateOut.waterLevelY = -9999;
    this.stateOut.waveHeightY = -9999;
    this.stateOut.lateralPullFactor = 0;
    this.stateOut.gripScale = 1;
  }

  public getState(): WaterBridgeStepResult {
    return this.stateOut;
  }

  /**
   * Drains accumulated wake and spray impulse events from physics substeps into caller-provided
   * scratch arrays with zero heap allocations.
   */
  public drainEffects(
    outWakeImpulses: WaterWakeImpulseEvent[],
    outSprayEvents: WaterSprayImpulseEvent[]
  ): void {
    for (let i = 0; i < this.pendingWakeCount; i++) {
      outWakeImpulses.push(this.wakePool[i]);
    }
    for (let i = 0; i < this.pendingSprayCount; i++) {
      outSprayEvents.push(this.sprayPool[i]);
    }
    this.pendingWakeCount = 0;
    this.pendingSprayCount = 0;
  }

  /**
   * Evaluates 4-corner + center water sampling, applies Archimedes buoyancy and hydrodynamic drag
   * directly to `chassisBody`, detects puddle aquaplaning and hydrolock intake flooding, and
   * populates scratch wake/spray impulse arrays when supplied (or buffers them for `drainEffects`).
   */
  public step(
    chassisBody: CANNON.Body,
    dt: number,
    timeSec: number,
    originOffset?: OriginOffsetLike,
    outWakeImpulses?: WaterWakeImpulseEvent[],
    outSprayEvents?: WaterSprayImpulseEvent[]
  ): WaterBridgeStepResult {
    const safeDt = clamp(dt, 1e-4, 0.05);
    const offX = originOffset ? originOffset.x : 0;
    const offZ = originOffset ? originOffset.z : 0;

    if (outWakeImpulses) {
      outWakeImpulses.length = 0;
      this.pendingWakeCount = 0;
    }
    if (outSprayEvents) {
      outSprayEvents.length = 0;
      this.pendingSprayCount = 0;
    }

    this.sprayCooldown = Math.max(0, this.sprayCooldown - safeDt);
    const canEmitSpray = this.sprayCooldown <= 0;

    const bodyMass = chassisBody.mass > 0 ? chassisBody.mass : this.chassisMassKg;
    const totalWeightN = bodyMass * this.gravity;
    const quarterMass = bodyMass * 0.25;
    const quarterMaxBuoyancyN = (totalWeightN * this.buoyancyFactor) * 0.25;
    const quarterQuadDrag = this.quadraticDragCoeff * 0.25;
    const quarterLinearDrag = this.linearDragCoeff * 0.25;
    const quarterHeaveDamp = this.heaveDampingCoeff * 0.25;
    const quarterPuddleDrag = this.puddleDragCoeff * 0.25;

    chassisBody.vectorToWorldFrame(this.localRight, this.tmpWorldRight);
    chassisBody.vectorToWorldFrame(this.localForward, this.tmpWorldForward);

    // 1. Sample chassis center for primary water column & intake height
    chassisBody.pointToWorldFrame(this.centerLocalPt, this.tmpCornerWorld);
    const centerAbsX = this.tmpCornerWorld.x + offX;
    const centerAbsZ = this.tmpCornerWorld.z + offZ;
    const centerWs = sampleWaterSurface(centerAbsX, centerAbsZ, timeSec, this.centerSample);
    const centerDraft =
      centerWs.bodyType === 'ocean' || centerWs.bodyType === 'river'
        ? Math.max(0, centerWs.waveHeight - this.tmpCornerWorld.y)
        : 0;
    const centerPuddleDepth =
      centerWs.bodyType === 'puddle' &&
      centerWs.isSubmerged &&
      this.tmpCornerWorld.y - centerWs.waveHeight <= 0.48
        ? Math.max(0, centerWs.depthOverTerrain)
        : 0;

    let deepCorners = 0;
    let puddleCorners = 0;
    let maxCornerDraft = 0;
    let maxPuddleDepth = centerPuddleDepth;
    let maxAquaplane = 0;
    let leftDragSum = 0;
    let rightDragSum = 0;
    let primaryBodyType: WaterSample['bodyType'] =
      centerWs.bodyType !== 'none' ? centerWs.bodyType : 'none';
    let primaryWaterLevel = centerWs.waterLevel;
    let primaryWaveHeight = centerWs.waveHeight;
    let emittedSprayThisStep = false;

    const yawRate = chassisBody.angularVelocity.y;

    // 2. Sample & apply forces at each of the 4 chassis corners (FL=0, FR=1, RL=2, RR=3)
    for (let i = 0; i < 4; i++) {
      const localCorner = this.cornerLocalPts[i];
      chassisBody.vectorToWorldFrame(localCorner, this.tmpRelWorld);
      chassisBody.position.vadd(this.tmpRelWorld, this.tmpCornerWorld);

      const absX = this.tmpCornerWorld.x + offX;
      const absZ = this.tmpCornerWorld.z + offZ;
      const ws = sampleWaterSurface(absX, absZ, timeSec, this.cornerSamples[i]);

      if (ws.bodyType === 'none') continue;

      // Zero-allocation point velocity: v_pt = v_body + omega x relWorld
      chassisBody.angularVelocity.cross(this.tmpRelWorld, this.tmpPointVel);
      this.tmpPointVel.vadd(chassisBody.velocity, this.tmpPointVel);

      if (ws.bodyType === 'ocean' || ws.bodyType === 'river') {
        const draft = ws.waveHeight - this.tmpCornerWorld.y;
        if (draft <= 0) continue;

        deepCorners++;
        if (draft > maxCornerDraft) maxCornerDraft = draft;
        if (primaryBodyType === 'none' || primaryBodyType === 'puddle') {
          primaryBodyType = ws.bodyType;
          primaryWaterLevel = ws.waterLevel;
          primaryWaveHeight = ws.waveHeight;
        }

        const subFrac = Math.min(1.35, draft / this.effectiveHullHeightM);

        // Archimedes upward buoyancy vector slightly tilted with Gerstner wave normal
        const bDirX = ws.normal.x * 0.14;
        const bDirY = 1.0;
        const bDirZ = ws.normal.z * 0.14;
        const bInvLen = 1 / Math.hypot(bDirX, bDirY, bDirZ);
        const buoyancyN = quarterMaxBuoyancyN * subFrac;

        let fx = bDirX * bInvLen * buoyancyN;
        let fy = bDirY * bInvLen * buoyancyN;
        let fz = bDirZ * bInvLen * buoyancyN;

        // Relative velocity against flowing river/ocean current
        const relVx = this.tmpPointVel.x - ws.flowVelocity.x;
        const relVy = this.tmpPointVel.y;
        const relVz = this.tmpPointVel.z - ws.flowVelocity.y;
        const relSpeed = Math.hypot(relVx, relVy, relVz);

        if (relSpeed > 1e-4) {
          const areaWeight = 0.25 + 0.75 * Math.min(1.0, subFrac);
          const quadDrag = quarterQuadDrag * areaWeight * relSpeed * relSpeed;
          const linDrag = quarterLinearDrag * areaWeight * relSpeed;
          const maxStableDrag = (quarterMass * 0.72 * relSpeed) / safeDt;
          const totalDragMag = Math.min(quadDrag + linDrag, maxStableDrag);
          const invRelSpeed = 1 / relSpeed;

          fx -= relVx * invRelSpeed * totalDragMag;
          fy -= relVy * invRelSpeed * totalDragMag;
          fz -= relVz * invRelSpeed * totalDragMag;

          // Extra vertical heave damping for natural settling oscillation on waves
          const maxHeaveDamp = (quarterMass * 0.65 * Math.abs(relVy)) / safeDt;
          const heaveDamp = clamp(
            quarterHeaveDamp * areaWeight * relVy,
            -maxHeaveDamp,
            maxHeaveDamp
          );
          fy -= heaveDamp;
        }

        this.tmpForce.set(fx, fy, fz);
        chassisBody.applyForce(this.tmpForce, this.tmpRelWorld);

        // Emit water wake and splash spray bursts for InteractiveWaveSim & TireSpraySystem
        const horizRel = Math.hypot(relVx, relVz);
        if (horizRel > 1.6 || Math.abs(relVy) > 1.0) {
          const wakeRadius = 0.75 + subFrac * 0.65;
          const wakeStrength = clamp(
            0.14 + horizRel * 0.024 + Math.abs(relVy) * 0.14,
            0.12,
            0.85
          );
          this.pushWakeEvent(absX, absZ, wakeRadius, wakeStrength, outWakeImpulses);

          if (canEmitSpray && (horizRel > 3.0 || Math.abs(relVy) > 1.5)) {
            const splashIntensity = clamp(
              0.22 + horizRel * 0.026 + Math.abs(relVy) * 0.16,
              0.18,
              1.0
            );
            this.pushSprayEvent(
              this.tmpCornerWorld.x,
              ws.waveHeight + 0.06,
              this.tmpCornerWorld.z,
              this.tmpPointVel.x * 0.25 + this.tmpWorldRight.x * (i % 2 === 0 ? -2.2 : 2.2),
              1.8 + Math.min(4.8, horizRel * 0.16 + Math.abs(relVy) * 0.65),
              this.tmpPointVel.z * 0.25 + this.tmpWorldRight.z * (i % 2 === 0 ? -2.2 : 2.2),
              splashIntensity,
              outSprayEvents
            );
            emittedSprayThisStep = true;
          }
        }
      } else if (ws.bodyType === 'puddle' && ws.isSubmerged) {
        const heightAboveWater = this.tmpCornerWorld.y - ws.waveHeight;
        if (heightAboveWater > 0.48 || heightAboveWater < -0.9) continue;

        puddleCorners++;
        const puddleDepth = Math.max(0, ws.depthOverTerrain);
        if (puddleDepth > maxPuddleDepth) maxPuddleDepth = puddleDepth;
        if (primaryBodyType === 'none') {
          primaryBodyType = 'puddle';
          primaryWaterLevel = ws.waterLevel;
          primaryWaveHeight = ws.waveHeight;
        }

        const vx = this.tmpPointVel.x;
        const vz = this.tmpPointVel.z;
        const horizSpeed = Math.hypot(vx, vz);

        const depthNorm = clamp01((puddleDepth - 0.012) / 0.068);
        const speedNorm = clamp01(
          (horizSpeed - this.aquaplaneStartSpeedMs) /
            Math.max(1, this.aquaplaneFullSpeedMs - this.aquaplaneStartSpeedMs)
        );

        const vLat =
          vx * this.tmpWorldRight.x +
          this.tmpPointVel.y * this.tmpWorldRight.y +
          vz * this.tmpWorldRight.z;
        const corneringActivity = clamp01(
          Math.abs(vLat) / 4.2 + Math.abs(yawRate) * 0.85
        );
        const cornerAqua = clamp01(
          depthNorm * speedNorm * (1.0 + corneringActivity * 0.45)
        );
        if (cornerAqua > maxAquaplane) maxAquaplane = cornerAqua;

        if (horizSpeed > 0.5) {
          // Hydrodynamic puddle displacement drag (speed^2) + cornering aquaplaning speed damping
          const basePuddleDrag =
            quarterPuddleDrag * (0.3 + 0.7 * depthNorm) * horizSpeed * horizSpeed;
          const cornerAquaplaneDrag =
            cornerAqua > 0.02
              ? quarterPuddleDrag *
                2.6 *
                cornerAqua *
                (0.45 + 0.55 * corneringActivity) *
                horizSpeed *
                horizSpeed
              : 0;

          const maxCornerDrag = (quarterMass * 0.48 * horizSpeed) / safeDt;
          const totalPuddleDrag = Math.min(
            basePuddleDrag + cornerAquaplaneDrag,
            maxCornerDrag
          );
          const invH = 1 / horizSpeed;

          let fx = -vx * invH * totalPuddleDrag;
          let fz = -vz * invH * totalPuddleDrag;

          // Additional lateral hydroplane viscous slip damping during hard puddle cornering
          if (cornerAqua > 0.05 && Math.abs(vLat) > 0.25) {
            const latDamp = Math.min(
              cornerAqua * 145 * Math.abs(vLat),
              (quarterMass * 0.35 * Math.abs(vLat)) / safeDt
            );
            const latSign = vLat >= 0 ? 1 : -1;
            fx -= this.tmpWorldRight.x * latSign * latDamp;
            fz -= this.tmpWorldRight.z * latSign * latDamp;
          }

          // Subtle upward dynamic wedge lift under hydroplaning tires (without launching car)
          const fy = cornerAqua * totalWeightN * 0.032;

          this.tmpForce.set(fx, fy, fz);
          chassisBody.applyForce(this.tmpForce, this.tmpRelWorld);

          if (i === 0 || i === 2) leftDragSum += totalPuddleDrag;
          else rightDragSum += totalPuddleDrag;
        }

        if (horizSpeed > 6.5) {
          const wakeStr = clamp(
            0.07 + depthNorm * 0.14 + speedNorm * 0.13,
            0.06,
            0.34
          );
          this.pushWakeEvent(absX, absZ, 0.48 + depthNorm * 0.24, wakeStr, outWakeImpulses);

          if (canEmitSpray && horizSpeed > 11.0) {
            const sprayInt = clamp(0.18 + depthNorm * 0.45 + speedNorm * 0.37, 0.15, 0.95);
            this.pushSprayEvent(
              this.tmpCornerWorld.x,
              ws.waveHeight + 0.04,
              this.tmpCornerWorld.z,
              vx * 0.22 + this.tmpWorldRight.x * (i % 2 === 0 ? -1.4 : 1.4),
              1.1 + speedNorm * 2.2,
              vz * 0.22 + this.tmpWorldRight.z * (i % 2 === 0 ? -1.4 : 1.4),
              sprayInt,
              outSprayEvents
            );
            emittedSprayThisStep = true;
          }
        }
      }
    }

    if (emittedSprayThisStep) {
      this.sprayCooldown = 0.042;
    }

    // 3. Apply rotational water damping when body is floating/submerged in deep water
    if (deepCorners > 0) {
      const subRatio = deepCorners * 0.25;
      const dampScale = this.angularWaterDamping * subRatio;
      const maxTorque = (bodyMass * 0.4) / safeDt;
      this.tmpTorque.set(
        clamp(-chassisBody.angularVelocity.x * dampScale, -maxTorque, maxTorque),
        clamp(-chassisBody.angularVelocity.y * dampScale * 1.15, -maxTorque, maxTorque),
        clamp(-chassisBody.angularVelocity.z * dampScale * 0.9, -maxTorque, maxTorque)
      );
      chassisBody.applyTorque(this.tmpTorque);

      // Center hull wake impulse for deep-water displacement
      const cSpeed = Math.hypot(chassisBody.velocity.x, chassisBody.velocity.z);
      if (cSpeed > 1.8 || Math.abs(chassisBody.velocity.y) > 1.0) {
        this.pushWakeEvent(
          centerAbsX,
          centerAbsZ,
          1.35,
          clamp(0.18 + cSpeed * 0.024, 0.15, 0.85),
          outWakeImpulses
        );
      }
    }

    // 4. Water depth, aquaplane factor, and hydrolock detection
    const deepDepth =
      deepCorners > 0
        ? Math.max(centerDraft, maxCornerDraft * 0.72)
        : 0;
    const isDeepWater =
      (primaryBodyType === 'ocean' || primaryBodyType === 'river') &&
      (deepCorners > 0 || centerDraft > 0);
    const waterDepthM = isDeepWater
      ? deepDepth
      : puddleCorners > 0 || centerPuddleDepth > 0
        ? maxPuddleDepth
        : 0;

    if (isDeepWater && waterDepthM >= this.intakeHeightM) {
      this.hydroLocked = true;
    } else if (!this.latchHydrolock) {
      this.hydroLocked = false;
    }

    let waterAlert: string | null = null;
    if (this.hydroLocked) {
      waterAlert = 'HYDROLOCK — ENGINE FLOODED';
    } else if (isDeepWater && waterDepthM >= this.intakeHeightM * 0.72) {
      waterAlert = 'DEEP WATER WARNING — INTAKE RISK';
    }

    // If deeply submerged in ocean/river, aquaplane factor also reflects lost tire road contact
    const effectiveAquaplane = isDeepWater
      ? Math.max(maxAquaplane, clamp01(waterDepthM / 0.25))
      : maxAquaplane;

    const dragSum = leftDragSum + rightDragSum;
    const lateralPullFactor =
      dragSum > 1e-3 ? clamp((rightDragSum - leftDragSum) / dragSum, -1, 1) : 0;

    this.stateOut.waterDepthM = waterDepthM;
    this.stateOut.aquaplaneFactor = effectiveAquaplane;
    this.stateOut.isWaterSubmerged = isDeepWater && waterDepthM > 0.06;
    this.stateOut.isHydroLocked = this.hydroLocked;
    this.stateOut.waterAlert = waterAlert;
    this.stateOut.primaryBodyType = primaryBodyType;
    this.stateOut.submergedCornerCount = deepCorners + puddleCorners;
    this.stateOut.waterLevelY = primaryWaterLevel;
    this.stateOut.waveHeightY = primaryWaveHeight;
    this.stateOut.lateralPullFactor = lateralPullFactor;
    this.stateOut.gripScale = 1 - 0.65 * effectiveAquaplane;

    return this.stateOut;
  }

  private pushWakeEvent(
    absX: number,
    absZ: number,
    radiusM: number,
    strength: number,
    directOut?: WaterWakeImpulseEvent[]
  ): void {
    if (this.pendingWakeCount >= MAX_POOLED_EVENTS) return;
    const slot = this.wakePool[this.pendingWakeCount++];
    slot.absX = absX;
    slot.absZ = absZ;
    slot.radiusM = radiusM;
    slot.strength = strength;
    if (directOut) {
      directOut.push(slot);
    }
  }

  private pushSprayEvent(
    x: number,
    y: number,
    z: number,
    vx: number,
    vy: number,
    vz: number,
    intensity: number,
    directOut?: WaterSprayImpulseEvent[]
  ): void {
    if (this.pendingSprayCount >= MAX_POOLED_EVENTS) return;
    const slot = this.sprayPool[this.pendingSprayCount++];
    slot.pos.set(x, y, z);
    slot.vel.set(vx, vy, vz);
    slot.intensity = intensity;
    if (directOut) {
      directOut.push(slot);
    }
  }
}
