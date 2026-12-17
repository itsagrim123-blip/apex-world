import * as THREE from 'three';
import { mergeGeometries } from 'three/examples/jsm/utils/BufferGeometryUtils.js';
import { BlenderAssetRegistry } from '../../engine/assets/BlenderAssetRegistry';
import type { MinimapTrafficDot } from '../../types/sim';
import type { RoadSample, RoadSpline } from '../RoadSpline';
import { WorldEnvironmentState } from '../WorldEnvironmentState';
import type { WaveImpulse } from '../water/InteractiveWaveSim';
import {
  COMMERCIAL_PAINT_PALETTE,
  createTrafficMaterialBundle,
  PASSENGER_PAINT_PALETTE,
  type TrafficMaterialBundle,
} from './TrafficMaterials';
import { fixTrafficFleetModels } from './TrafficMeshFixer';
import { TrafficVisualController } from './TrafficVisualController';
import { buildPassengerFleetModels } from './models/PassengerFleet';
import { buildCommercialFleetModels } from './models/CommercialFleet';
import type { TrafficObstacleInput } from '../../physics/CannonRoadColliders';
import type { NPCVehicleClassId, NPCVehicleModelSpec } from './TrafficTypes';

export interface TrafficStepResult {
  nearMissEvents: Array<{ speedKmh: number; pan: number }>;
  slipstreamStrength: number;
  collisionImpulse: number;
  collisionOffset: THREE.Vector3;
  collisionVelDelta: THREE.Vector3;
  minimapDots: MinimapTrafficDot[];
}

interface NPCCar {
  id: number;
  classId: NPCVehicleClassId;
  spec: NPCVehicleModelSpec;
  paintColor: THREE.Color;
  s: number;
  laneIndex: 0 | 1;
  laneD: number;
  targetLaneD: number;
  avoidOffset: number;
  avoidTimer: number;
  flashTimer: number;
  hazardTimer: number;
  laneChangeState: 'none' | 'signaling' | 'changing';
  pendingLaneIndex: 0 | 1;
  signalSide: -1 | 0 | 1;
  signalTimer: number;
  speedMs: number;
  cruiseSpeedMs: number;
  accelMs2: number;
  isBraking: boolean;
  direction: 1 | -1;
  wheelSpin: number;
  worldPos: THREE.Vector3;
  roadQuat: THREE.Quaternion;
  nearMissedCooldown: number;
  knockVel: THREE.Vector3;
  knockSpinY: number;
  knockTimer: number;
}

const FLEET_CLASS_MIX: readonly NPCVehicleClassId[] = [
  'sports_fastback',
  'retro_coupe',
  'family_suv',
  'compact_hatch',
  'box_truck',
  'sports_fastback',
  'retro_coupe',
  'semi_trailer',
  'family_suv',
  'compact_hatch',
  'sports_fastback',
  'retro_coupe',
  'box_truck',
  'family_suv',
  'sports_fastback',
  'semi_trailer',
  'compact_hatch',
  'retro_coupe',
  'family_suv',
  'sports_fastback',
  'box_truck',
  'retro_coupe',
  'compact_hatch',
  'family_suv',
  'semi_trailer',
  'sports_fastback',
  'retro_coupe',
  'family_suv',
];

export class NPCTrafficSystem {
  public readonly container = new THREE.Group();
  private readonly materials: TrafficMaterialBundle;
  private readonly models: Record<NPCVehicleClassId, NPCVehicleModelSpec>;
  private readonly visuals: TrafficVisualController;
  private readonly cars: NPCCar[] = [];
  private simClockSec = 0;
  private mobileMode = false;
  private mobileVisualCount = 0;

  public setMobileMode(mobile: boolean): void {
    this.mobileMode = mobile;
    this.visuals.setMobileSimplify(mobile);
  }

  private readonly sampleTmp: RoadSample = {
    s: 0,
    pos: new THREE.Vector3(),
    tangent: new THREE.Vector3(),
    right: new THREE.Vector3(),
    normal: new THREE.Vector3(),
    bank: 0,
    isBridge: false,
    isTunnel: false,
    halfWidth: 7.0,
  };

  private readonly tmpFwd = new THREE.Vector3();
  private readonly tmpRight = new THREE.Vector3();
  private readonly tmpUp = new THREE.Vector3();
  private readonly tmpNegFwd = new THREE.Vector3();
  private readonly tmpMat4 = new THREE.Matrix4();
  private readonly tmpQuat = new THREE.Quaternion();
  private readonly tmpRel = new THREE.Vector3();
  private readonly tmpPushDir = new THREE.Vector3();
  private readonly tmpCarVel = new THREE.Vector3();
  private readonly tmpRelVel = new THREE.Vector3();
  private readonly tmpYAxis = new THREE.Vector3(0, 1, 0);

  constructor(count = 28) {
    this.container.name = 'npcTrafficSystem';

    this.materials = createTrafficMaterialBundle();
    const passenger = buildPassengerFleetModels();
    const commercial = buildCommercialFleetModels();
    this.models = {
      ...passenger,
      ...commercial,
    };
    fixTrafficFleetModels(this.models);

    this.visuals = new TrafficVisualController(this.models, this.materials, {
      maxVehiclesPerClass: 16,
      maxTotalVehicles: Math.max(36, count + 8),
    });
    this.container.add(this.visuals.container);

    for (let i = 0; i < count; i++) {
      const cid = FLEET_CLASS_MIX[i % FLEET_CLASS_MIX.length];
      const spec = this.models[cid];
      const isCommercial = cid === 'box_truck' || cid === 'semi_trailer';
      const palette = isCommercial ? COMMERCIAL_PAINT_PALETTE : PASSENGER_PAINT_PALETTE;
      const paintSpec = palette[(i * 3 + cid.length) % palette.length];

      const direction: 1 | -1 = i % 2 === 0 ? 1 : -1;
      const laneIndex: 0 | 1 = isCommercial ? 1 : i % 4 < 2 ? 0 : 1;
      const baseCruise =
        cid === 'semi_trailer'
          ? 21.5 + (i % 3) * 1.4
          : cid === 'box_truck'
            ? 23.0 + (i % 3) * 1.5
            : direction === 1
              ? 25.5 + (i % 5) * 3.2
              : 24.5 + (i % 4) * 3.0;

      this.cars.push({
        id: i + 1,
        classId: cid,
        spec,
        paintColor: new THREE.Color(paintSpec.hex),
        s: 65 + i * 21,
        laneIndex,
        laneD: direction * (laneIndex === 0 ? 1.85 : 5.05),
        targetLaneD: direction * (laneIndex === 0 ? 1.85 : 5.05),
        avoidOffset: 0,
        avoidTimer: 0,
        flashTimer: 0,
        hazardTimer: 0,
        laneChangeState: 'none',
        pendingLaneIndex: laneIndex,
        signalSide: 0,
        signalTimer: 0,
        speedMs: baseCruise,
        cruiseSpeedMs: baseCruise,
        accelMs2: 0,
        isBraking: false,
        direction,
        wheelSpin: (i * 1.1) % (Math.PI * 2),
        worldPos: new THREE.Vector3(),
        roadQuat: new THREE.Quaternion(),
        nearMissedCooldown: 0,
        knockVel: new THREE.Vector3(),
        knockSpinY: 0,
        knockTimer: 0,
      });
    }
  }

  private computeLaneOffset(direction: 1 | -1, laneIndex: 0 | 1, halfWidth: number): number {
    const fourLaneFactor = THREE.MathUtils.clamp((halfWidth - 5.5) / 1.5, 0, 1);
    const twoLaneD = direction * 2.75;
    const fourLaneD = direction * (laneIndex === 0 ? 1.85 : 5.05);
    return THREE.MathUtils.lerp(twoLaneD, fourLaneD, fourLaneFactor);
  }

  public resetAround(playerS: number): void {
    for (let i = 0; i < this.cars.length; i++) {
      const car = this.cars[i];
      // Cluster first 6 vehicles within 35..140m ahead for natural pack presence on start/jump
      car.s = i < 6 ? playerS + 34 + i * 21 : playerS + 145 + (i - 6) * 20;
      const isCommercial = car.classId === 'box_truck' || car.classId === 'semi_trailer';
      car.laneIndex = isCommercial ? 1 : i % 4 < 2 ? 0 : 1;
      car.laneD = car.direction * (car.laneIndex === 0 ? 1.85 : 5.05);
      car.targetLaneD = car.laneD;
      car.avoidOffset = 0;
      car.avoidTimer = 0;
      car.flashTimer = 0;
      car.hazardTimer = 0;
      car.laneChangeState = 'none';
      car.signalSide = 0;
      car.signalTimer = 0;
      car.speedMs = car.cruiseSpeedMs;
      car.accelMs2 = 0;
      car.isBraking = false;
      car.nearMissedCooldown = 0;
      car.knockTimer = 0;
      car.knockVel.set(0, 0, 0);
      car.knockSpinY = 0;
    }
  }

  public getObstacles(): Array<{ s: number; laneD: number; speedMs: number; direction: 1 | -1 }> {
    return this.cars.map((car) => ({
      s: car.s,
      laneD: car.laneD,
      speedMs: car.speedMs,
      direction: car.direction,
    }));
  }

  /**
   * Populates preallocated kinematic collider descriptors for nearby NPC vehicles
   * centered vertically (`roadY + height * 0.5`) so cannon-es rigid collisions match visuals.
   */
  public fillColliderObstacles(
    centerLocalPos: THREE.Vector3,
    out: TrafficObstacleInput[],
    pool: TrafficObstacleInput[],
    maxDistM = 190
  ): number {
    out.length = 0;
    const maxDistSq = maxDistM * maxDistM;
    let count = 0;

    for (let i = 0; i < this.cars.length && count < pool.length; i++) {
      const car = this.cars[i];
      const dx = car.worldPos.x - centerLocalPos.x;
      const dz = car.worldPos.z - centerLocalPos.z;
      if (dx * dx + dz * dz > maxDistSq) continue;

      const slot = pool[count];
      if (!slot.position || !slot.quaternion || !slot.halfExtents || !slot.velocity) {
        continue;
      }

      // Elevate box center by half vehicle height along car's road up axis
      this.tmpUp.set(0, 1, 0).applyQuaternion(car.roadQuat);
      slot.position.copy(car.worldPos).addScaledVector(this.tmpUp, car.spec.height * 0.5);
      slot.quaternion.copy(car.roadQuat);
      // Slight 4cm horizontal/longitudinal inset lets NPCTrafficSystem knock triggers fire smoothly alongside cannon-es impulse
      slot.halfExtents.set(
        Math.max(0.55, car.spec.halfWidth - 0.04),
        Math.max(0.4, car.spec.height * 0.5),
        Math.max(1.2, car.spec.halfLength - 0.04)
      );
      this.tmpFwd.set(0, 0, -1).applyQuaternion(car.roadQuat);
      slot.velocity.copy(this.tmpFwd).multiplyScalar(car.speedMs);

      out.push(slot);
      count++;
    }

    return count;
  }

  public onOriginShift(shift: THREE.Vector3): void {
    for (let i = 0; i < this.cars.length; i++) {
      this.cars[i].worldPos.sub(shift);
    }
    this.visuals.onOriginShift(shift);
  }

  public getDrawCallCount(): number {
    return this.visuals.getDrawCallCount();
  }

  /**
   * Collects subtle puddle wake impulses from nearby NPC traffic within the 64m wave simulation window.
   */
  public collectWaveImpulses(
    playerAbsX: number,
    playerAbsZ: number,
    worldOffset: THREE.Vector3,
    outImpulses: WaveImpulse[],
    maxTotalImpulses = 24
  ): void {
    const wetness = WorldEnvironmentState.uniforms.uWetness.value;
    if (wetness <= 0.24 || outImpulses.length >= maxTotalImpulses) return;

    const wetScale = THREE.MathUtils.smoothstep(wetness, 0.24, 0.85);
    for (let i = 0; i < this.cars.length; i++) {
      if (outImpulses.length >= maxTotalImpulses) break;
      const car = this.cars[i];
      if (car.speedMs < 5.0) continue;

      const absX = car.worldPos.x + worldOffset.x;
      const absZ = car.worldPos.z + worldOffset.z;
      if (Math.abs(absX - playerAbsX) > 29.0 || Math.abs(absZ - playerAbsZ) > 29.0) {
        continue;
      }

      const strength = THREE.MathUtils.clamp((car.speedMs * 0.0085) * wetScale, 0.04, 0.26);
      outImpulses.push({
        absX,
        absZ,
        radiusM: car.spec.halfWidth * 0.92,
        strength,
      });
    }
  }

  private isLaneClearForSwitch(
    car: NPCCar,
    targetLaneIndex: 0 | 1,
    halfWidth: number,
    playerS: number
  ): boolean {
    const targetD = this.computeLaneOffset(car.direction, targetLaneIndex, halfWidth);
    const playerGap = car.s - playerS;
    if (car.direction === 1 && Math.abs(playerGap) < 34) {
      return false;
    }
    for (let j = 0; j < this.cars.length; j++) {
      const other = this.cars[j];
      if (other === car || other.direction !== car.direction) continue;
      if (Math.abs(other.laneD - targetD) > 1.75) continue;
      const minClear = car.spec.halfLength + other.spec.halfLength + 14.0;
      if (Math.abs(other.s - car.s) < minClear) {
        return false;
      }
    }
    return true;
  }

  public update(
    dt: number,
    playerS: number,
    playerPos: THREE.Vector3,
    playerVel: THREE.Vector3,
    playerForward: THREE.Vector3,
    playerRight: THREE.Vector3,
    playerSpeedMs: number,
    spline: RoadSpline
  ): TrafficStepResult {
    const safeDt = Math.min(0.05, Math.max(0.0001, dt));
    this.simClockSec += safeDt;

    const uEnv = WorldEnvironmentState.uniforms;
    const nightFactor = uEnv.uNightFactor.value;
    const wetness = uEnv.uWetness.value;
    const rainBeading = THREE.MathUtils.clamp(wetness, 0, 1);
    this.materials.updateDynamicSurfaces(this.simClockSec, rainBeading, Math.max(20, playerSpeedMs));

    const blink15HzOn = Math.floor(this.simClockSec * 3.0) % 2 === 0;
    this.visuals.beginFrame(safeDt, nightFactor, wetness);
    this.mobileVisualCount = 0;

    const nearMissEvents: Array<{ speedKmh: number; pan: number }> = [];
    let slipstreamStrength = 0;
    let collisionImpulse = 0;
    const collisionOffset = new THREE.Vector3();
    const collisionVelDelta = new THREE.Vector3();
    const minimapDots: MinimapTrafficDot[] = [];

    const minS = Math.max(spline.getMinS() + 12, playerS - 110);
    const maxS = Math.min(spline.getMaxS() - 28, playerS + 520);

    for (let i = 0; i < this.cars.length; i++) {
      const car = this.cars[i];
      car.nearMissedCooldown = Math.max(0, car.nearMissedCooldown - safeDt);
      car.avoidTimer = Math.max(0, car.avoidTimer - safeDt);
      car.flashTimer = Math.max(0, car.flashTimer - safeDt);
      car.hazardTimer = Math.max(0, car.hazardTimer - safeDt);

      // Recycle out-of-range vehicles smoothly cleanly ahead of traffic horizon
      if (car.s < minS || car.s > maxS) {
        car.s =
          car.direction === 1
            ? playerS + 230 + (i % 7) * 28
            : playerS + 290 + (i % 6) * 28;
        car.s = Math.min(maxS - 12, Math.max(minS + 24, car.s));
        car.knockTimer = 0;
        car.knockVel.set(0, 0, 0);
        car.knockSpinY = 0;
        car.hazardTimer = 0;
        car.flashTimer = 0;
        car.avoidOffset = 0;
        car.laneChangeState = 'none';
        car.signalSide = 0;
        car.speedMs = car.cruiseSpeedMs;
      }

      spline.sampleAtS(car.s, this.sampleTmp);
      const halfWidth = this.sampleTmp.halfWidth ?? 7.0;
      const fourLaneFactor = THREE.MathUtils.clamp((halfWidth - 5.5) / 1.5, 0, 1);

      // 1. Intelligent Driver Model (IDM) Following & Overtaking
      let leadCar: NPCCar | null = null;
      let minBumperGap = Infinity;

      for (let j = 0; j < this.cars.length; j++) {
        if (i === j) continue;
        const other = this.cars[j];
        if (other.direction !== car.direction) continue;
        if (Math.abs(other.laneD - car.laneD) > 1.75) continue;
        const centerDist = (other.s - car.s) * car.direction;
        if (centerDist > 0) {
          const bumperGap = centerDist - car.spec.halfLength - other.spec.halfLength;
          if (bumperGap < minBumperGap) {
            minBumperGap = bumperGap;
            leadCar = other;
          }
        }
      }

      // Initiate 1.5s pre-lane-change amber turn signal when catching a slower lead vehicle
      if (
        fourLaneFactor > 0.72 &&
        car.laneChangeState === 'none' &&
        car.knockTimer <= 0 &&
        car.hazardTimer <= 0 &&
        leadCar !== null &&
        minBumperGap < 46 &&
        car.cruiseSpeedMs - leadCar.speedMs > 2.2
      ) {
        const altLane: 0 | 1 = car.laneIndex === 0 ? 1 : 0;
        if (this.isLaneClearForSwitch(car, altLane, halfWidth, playerS)) {
          car.laneChangeState = 'signaling';
          car.pendingLaneIndex = altLane;
          car.signalSide = altLane < car.laneIndex ? -1 : 1;
          car.signalTimer = 1.5;
        }
      }

      if (car.laneChangeState === 'signaling') {
        car.signalTimer -= safeDt;
        if (fourLaneFactor < 0.55) {
          car.laneChangeState = 'none';
          car.signalSide = 0;
        } else if (car.signalTimer <= 0) {
          if (this.isLaneClearForSwitch(car, car.pendingLaneIndex, halfWidth, playerS)) {
            car.laneIndex = car.pendingLaneIndex;
            car.laneChangeState = 'changing';
          } else {
            car.laneChangeState = 'none';
            car.signalSide = 0;
          }
        }
      }

      car.targetLaneD = this.computeLaneOffset(car.direction, car.laneIndex, halfWidth);
      if (car.avoidTimer <= 0) {
        car.avoidOffset = THREE.MathUtils.lerp(car.avoidOffset, 0, 1 - Math.exp(-3.5 * safeDt));
      }
      const prevLaneD = car.laneD;
      const desiredD = car.targetLaneD + car.avoidOffset;
      car.laneD = THREE.MathUtils.lerp(car.laneD, desiredD, 1 - Math.exp(-2.8 * safeDt));
      const lateralVelRight = ((car.laneD - prevLaneD) / safeDt) * car.direction;

      if (car.laneChangeState === 'changing' && Math.abs(car.laneD - car.targetLaneD) < 0.16) {
        car.laneChangeState = 'none';
        car.signalSide = 0;
      }

      const v0 = car.hazardTimer > 0 ? car.cruiseSpeedMs * 0.52 : car.cruiseSpeedMs;
      const v = Math.max(0, car.speedMs);
      const maxAccel = 2.6;
      const comfortDecel = 3.8;
      let idmAccel = maxAccel * (1 - Math.pow(v / Math.max(4, v0), 4));

      if (leadCar !== null && minBumperGap < 68) {
        const dv = v - leadCar.speedMs;
        const s0 = 4.6;
        const T = 1.35;
        const sStar =
          s0 + Math.max(0, v * T + (v * dv) / (2 * Math.sqrt(maxAccel * comfortDecel)));
        const safeGap = Math.max(0.8, minBumperGap);
        idmAccel -= maxAccel * Math.pow(sStar / safeGap, 2);
      }

      car.accelMs2 = THREE.MathUtils.clamp(idmAccel, -7.8, 2.8);
      car.isBraking = car.accelMs2 < -1.05 || car.hazardTimer > 0;
      car.speedMs = THREE.MathUtils.clamp(car.speedMs + car.accelMs2 * safeDt, 4.0, 44.0);

      car.s += car.direction * car.speedMs * safeDt;
      car.s = Math.max(spline.getMinS() + 6, Math.min(spline.getMaxS() - 6, car.s));

      // Re-sample road position & orientation frame
      spline.sampleAtS(car.s, this.sampleTmp);
      car.worldPos
        .copy(this.sampleTmp.pos)
        .addScaledVector(this.sampleTmp.right, car.laneD);

      if (car.knockTimer > 0) {
        car.knockTimer = Math.max(0, car.knockTimer - safeDt);
        car.worldPos.addScaledVector(car.knockVel, safeDt * 1.8);
        car.knockVel.multiplyScalar(Math.exp(-3.4 * safeDt));
      }

      this.tmpFwd.copy(this.sampleTmp.tangent).multiplyScalar(car.direction).normalize();
      this.tmpUp.copy(this.sampleTmp.normal).normalize();
      this.tmpRight.crossVectors(this.tmpFwd, this.tmpUp).normalize();
      this.tmpUp.crossVectors(this.tmpRight, this.tmpFwd).normalize();

      this.tmpNegFwd.copy(this.tmpFwd).negate();
      this.tmpMat4.makeBasis(this.tmpRight, this.tmpUp, this.tmpNegFwd);
      car.roadQuat.setFromRotationMatrix(this.tmpMat4);

      if (car.knockTimer > 0) {
        this.tmpQuat.setFromAxisAngle(this.tmpYAxis, car.knockSpinY * (1.2 - car.knockTimer));
        car.roadQuat.multiply(this.tmpQuat);
      } else if (car.laneChangeState === 'changing') {
        const yawNudge = THREE.MathUtils.clamp(-lateralVelRight * 0.025, -0.1, 0.1);
        this.tmpQuat.setFromAxisAngle(this.tmpYAxis, yawNudge);
        car.roadQuat.multiply(this.tmpQuat);
      }

      car.wheelSpin -= (car.speedMs / Math.max(0.25, car.spec.meanWheelRadius)) * safeDt;

      // 2. Player Collision, Near-Miss & Slipstream Checks
      this.tmpRel.subVectors(playerPos, car.worldPos);
      const distSq = this.tmpRel.x * this.tmpRel.x + this.tmpRel.z * this.tmpRel.z;

      if (distSq < 240 * 240) {
        const localRight = -this.tmpRel.dot(playerRight);
        const localFwd = -this.tmpRel.dot(playerForward);
        minimapDots.push({
          x: THREE.MathUtils.clamp(localRight / 140, -1, 1),
          y: THREE.MathUtils.clamp(localFwd / 220, -1, 1),
          oncoming: car.direction === -1,
        });
      }

      const relAlongCarFwd = this.tmpRel.dot(this.tmpFwd);
      const relAlongCarRight = this.tmpRel.dot(this.tmpRight);
      const halfLBound = car.spec.halfLength + 2.25;
      const halfWBound = car.spec.halfWidth + 0.98;
      const penX = halfWBound - Math.abs(relAlongCarRight);
      const penZ = halfLBound - Math.abs(relAlongCarFwd);

      if (Math.abs(this.tmpRel.y) < car.spec.height + 0.6 && penX > 0 && penZ > 0) {
        if (penX < penZ) {
          this.tmpPushDir.copy(this.tmpRight).multiplyScalar(relAlongCarRight >= 0 ? 1 : -1);
        } else {
          this.tmpPushDir.copy(this.tmpFwd).multiplyScalar(relAlongCarFwd >= 0 ? 1 : -1);
        }
        const overlap = Math.min(penX, penZ);
        collisionOffset.addScaledVector(this.tmpPushDir, overlap);

        this.tmpCarVel.copy(this.tmpFwd).multiplyScalar(car.speedMs);
        this.tmpRelVel.subVectors(playerVel, this.tmpCarVel);
        const vn = this.tmpRelVel.dot(this.tmpPushDir);
        if (vn < 0) {
          const massRatio =
            car.classId === 'semi_trailer' ? 0.92 : car.classId === 'box_truck' ? 0.82 : 0.72;
          const impulse = -vn * massRatio;
          collisionImpulse = Math.max(collisionImpulse, impulse);
          collisionVelDelta.addScaledVector(this.tmpPushDir, impulse * 1.15);

          const npcKnockFactor =
            car.classId === 'semi_trailer' ? 0.25 : car.classId === 'box_truck' ? 0.6 : 1.35;
          car.knockVel.addScaledVector(this.tmpPushDir, -impulse * npcKnockFactor);
          car.knockSpinY = (Math.random() - 0.5) * (car.classId === 'semi_trailer' ? 0.8 : 4.2);
          car.knockTimer = 1.25;
          car.hazardTimer = 5.5;
          car.speedMs *= 0.58;
        }
      } else {
        const nearMissX = halfWBound + 1.85;
        const nearMissZ = halfLBound + 1.4;
        if (
          car.nearMissedCooldown <= 0 &&
          Math.abs(this.tmpRel.y) < 2.6 &&
          Math.abs(relAlongCarRight) < nearMissX &&
          Math.abs(relAlongCarFwd) < nearMissZ &&
          playerSpeedMs > 28
        ) {
          car.nearMissedCooldown = 4.0;
          const pan = THREE.MathUtils.clamp(-this.tmpRel.dot(playerRight) / 3.5, -1, 1);
          nearMissEvents.push({ speedKmh: playerSpeedMs * 3.6, pan });
          car.avoidOffset = (relAlongCarRight >= 0 ? -1 : 1) * 0.36;
          car.avoidTimer = 1.6;
          car.flashTimer = 0.55;
        } else if (
          car.direction === 1 &&
          car.flashTimer <= 0 &&
          playerSpeedMs > car.speedMs + 14 &&
          car.s - playerS > 8 &&
          car.s - playerS < 34 &&
          Math.abs(this.tmpRel.dot(this.tmpRight)) < 2.2
        ) {
          car.avoidOffset = car.laneIndex === 0 ? 0.3 : -0.3;
          car.avoidTimer = 1.2;
        }
      }

      if (car.direction === 1 && playerSpeedMs > 24) {
        const bumperAhead = car.s - playerS - car.spec.halfLength;
        if (bumperAhead > 3.5 && bumperAhead < 46) {
          const latGap = Math.abs(this.tmpRel.dot(this.tmpRight));
          if (latGap < car.spec.halfWidth + 1.05) {
            const strength =
              (1 - (bumperAhead - 3.5) / 42.5) * (1 - latGap / (car.spec.halfWidth + 1.05));
            slipstreamStrength = Math.max(slipstreamStrength, strength);
          }
        }
      }

      // 3. Submit to Instanced High-Detail TrafficVisualController
      const lightsOn = nightFactor > 0.24 || this.sampleTmp.isTunnel || wetness > 0.2;
      const isFlashing = car.flashTimer > 0 && Math.floor(car.flashTimer * 12) % 2 === 0;
      const camDistSq = playerPos.distanceToSquared(car.worldPos);

      if (this.mobileMode) {
        // Keep up to 7 closest vehicles within [-45m, +220m] on mobile for <65 total world draw calls
        const relS = car.s - playerS;
        if (
          this.mobileVisualCount >= 7 ||
          relS < -45 ||
          relS > 220 ||
          camDistSq > 230 * 230
        ) {
          continue;
        }
        this.mobileVisualCount++;
      }

      this.visuals.pushVehicle({
        vehicleId: car.id,
        classId: car.classId,
        paintColor: car.paintColor,
        worldPos: car.worldPos,
        roadQuat: car.roadQuat,
        wheelSpin: car.wheelSpin,
        accelMs2: car.accelMs2,
        speedMs: car.speedMs,
        lateralVelMs: lateralVelRight,
        lightsOn,
        braking: car.isBraking,
        flash: isFlashing,
        blinkOn: blink15HzOn,
        signalSide: car.signalSide,
        hazard: car.hazardTimer > 0,
        inTunnel: this.sampleTmp.isTunnel,
        distSq: camDistSq,
      });
    }

    this.visuals.commitFrame();

    return {
      nearMissEvents,
      slipstreamStrength,
      collisionImpulse,
      collisionOffset,
      collisionVelDelta,
      minimapDots,
    };
  }

  public upgradeWithBlenderAssets(registry: BlenderAssetRegistry): void {
    const classAssetMap: Record<Exclude<NPCVehicleClassId, 'semi_trailer'>, string> = {
      retro_coupe: 'npc-1980s-coupe',
      sports_fastback: 'npc-sports-sedan',
      compact_hatch: 'npc-hot-hatch',
      family_suv: 'npc-performance-suv',
      box_truck: 'npc-box-truck',
    };

    const rimForClass = (cid: NPCVehicleClassId) =>
      cid === 'retro_coupe'
        ? 'turbine_5'
        : cid === 'box_truck' || cid === 'semi_trailer'
          ? 'heavy_steel'
          : 'forged_10';

    const makeEmptyGeo = () => {
      const g = new THREE.BufferGeometry();
      g.setAttribute('position', new THREE.BufferAttribute(new Float32Array(0), 3));
      g.setAttribute('normal', new THREE.BufferAttribute(new Float32Array(0), 3));
      g.setAttribute('uv', new THREE.BufferAttribute(new Float32Array(0), 2));
      return g;
    };

    const mergePair = (a: THREE.BufferGeometry | null, b: THREE.BufferGeometry | null, bOff: THREE.Vector3) => {
      const list: THREE.BufferGeometry[] = [];
      if (a && a.getAttribute('position')?.count) list.push(a);
      if (b && b.getAttribute('position')?.count) {
        const bg = b.clone();
        bg.translate(bOff.x, bOff.y, bOff.z);
        list.push(bg);
      }
      if (list.length === 0) return makeEmptyGeo();
      if (list.length === 1) return list[0];
      return mergeGeometries(list, false) ?? list[0];
    };

    const applySingleVehicle = (cid: Exclude<NPCVehicleClassId, 'semi_trailer'>, assetName: string) => {
      const tpl = registry.getTrafficTemplate(assetName);
      if (!tpl) return;
      const spec = this.models[cid];
      const paint = registry.extractPart(assetName, /^Paint_Body$/i);
      const trim = registry.extractPart(assetName, /^(Trim_Dark|Wheelwell_Liners|Interior_Cabin)$/i);
      const glass = registry.extractPart(assetName, /^Glass_Windows$/i);
      const chrome = registry.extractPart(assetName, /^Trim_Chrome$/i);
      const lens = registry.extractPart(assetName, /^(Headlight_Glass|Taillight_Glass)$/i);
      const cargo = registry.extractPart(assetName, /^Cargo_Box$/i);
      const dot = registry.extractPart(assetName, /^DOT_Conspicuity$/i);

      if (paint) {
        spec.bodyPaintGeo.dispose();
        spec.bodyPaintGeo = paint.geometry;
      }
      if (trim) {
        spec.trimMatGeo.dispose();
        spec.trimMatGeo = trim.geometry;
      }
      if (glass) {
        spec.glassGeo.dispose();
        spec.glassGeo = glass.geometry;
      }
      if (chrome) {
        spec.chromeGeo.dispose();
        spec.chromeGeo = chrome.geometry;
      } else {
        spec.chromeGeo.dispose();
        spec.chromeGeo = makeEmptyGeo();
      }
      if (lens) {
        spec.lensCoverGeo.dispose();
        spec.lensCoverGeo = lens.geometry;
      }

      const { entry } = tpl;
      spec.halfWidth = entry.dimensionsMeters.width * 0.5;
      spec.halfLength = entry.dimensionsMeters.length * 0.5;
      spec.height = entry.dimensionsMeters.height;
      spec.shadowWidth = entry.dimensionsMeters.width * 1.06;
      spec.shadowLength = entry.dimensionsMeters.length * 1.05;

      const wCenters = entry.anchors.wheelCenters;
      const wr = entry.anchors.wheelRadius ?? spec.meanWheelRadius;
      spec.meanWheelRadius = wr;
      if (wCenters) {
        const wList = [];
        for (const [k, pt] of Object.entries(wCenters)) {
          const kl = k.toLowerCase();
          const isFront = kl.startsWith('f');
          const isLeft = kl.includes('l');
          wList.push({
            x: pt[0],
            y: pt[1],
            z: pt[2],
            radius: wr,
            width: cid === 'box_truck' && !isFront ? 0.40 : 0.25,
            isFront,
            isLeft,
            rimStyle: rimForClass(cid) as 'forged_10' | 'turbine_5' | 'heavy_steel',
            caliperColorHex: 0x334155,
          });
        }
        if (wList.length > 0) spec.wheels = wList;
      }
      if (entry.anchors.headlights && entry.anchors.headlights.length >= 2) {
        spec.headlightProjectors = entry.anchors.headlights.slice(0, 2).map((h) => ({
          x: h[0],
          y: h[1],
          z: h[2],
          w: 0.22,
          h: 0.08,
        }));
      }
      if (entry.anchors.taillights && entry.anchors.taillights.length >= 2) {
        spec.taillightBlades = entry.anchors.taillights.slice(0, 2).map((t) => ({
          x: t[0],
          y: t[1],
          z: t[2],
          w: 0.30,
          h: 0.08,
          d: 0.04,
        }));
      }

      const extras: Array<{ geometry: THREE.BufferGeometry; material: THREE.Material }> = [];
      if (cargo) extras.push(cargo);
      if (dot) extras.push(dot);
      this.visuals.refreshClassFromSpec(cid, extras);
    };

    for (const [cid, assetName] of Object.entries(classAssetMap) as Array<
      [Exclude<NPCVehicleClassId, 'semi_trailer'>, string]
    >) {
      applySingleVehicle(cid, assetName);
    }

    // Hitch npc-semi-tractor + npc-semi-trailer cleanly at fifthWheel -> kingpin
    const tractorTpl = registry.getTrafficTemplate('npc-semi-tractor');
    const trailerTpl = registry.getTrafficTemplate('npc-semi-trailer');
    if (tractorTpl && trailerTpl) {
      const spec = this.models.semi_trailer;
      const fw = (tractorTpl.entry.anchors.extra?.fifthWheel as [number, number, number] | undefined) ?? [0, 1.11, 2.25];
      const kp = (trailerTpl.entry.anchors.extra?.kingpin as [number, number, number] | undefined) ?? [0, 1.24, -5.75];
      // Place tractor + hitched trailer centered around combined length
      const trailerShiftRel = new THREE.Vector3(fw[0] - kp[0], 0, fw[2] - kp[2]);
      const rigOffsetZ = -trailerShiftRel.z * 0.45;
      const trOff = new THREE.Vector3(0, 0, rigOffsetZ);
      const tlOff = new THREE.Vector3(trailerShiftRel.x, 0, trailerShiftRel.z + rigOffsetZ);

      const tPaint = registry.extractPart('npc-semi-tractor', /^Paint_Body$/i);
      const lPaint = registry.extractPart('npc-semi-trailer', /^Paint_Body$/i);
      const tTrim = registry.extractPart('npc-semi-tractor', /^(Trim_Dark|Wheelwell_Liners|Interior_Cabin)$/i);
      const lTrim = registry.extractPart('npc-semi-trailer', /^Trim_Dark$/i);
      const tGlass = registry.extractPart('npc-semi-tractor', /^Glass_Windows$/i);
      const tChrome = registry.extractPart('npc-semi-tractor', /^Trim_Chrome$/i);
      const lChrome = registry.extractPart('npc-semi-trailer', /^Trim_Chrome$/i);
      const lCargo = registry.extractPart('npc-semi-trailer', /^Cargo_Box$/i);
      const lDot = registry.extractPart('npc-semi-trailer', /^DOT_Conspicuity$/i);

      const mPaint = mergePair(tPaint?.geometry ?? null, lPaint?.geometry ?? null, trailerShiftRel);
      mPaint.translate(trOff.x, trOff.y, trOff.z);
      spec.bodyPaintGeo.dispose();
      spec.bodyPaintGeo = mPaint;

      const mTrim = mergePair(tTrim?.geometry ?? null, lTrim?.geometry ?? null, trailerShiftRel);
      mTrim.translate(trOff.x, trOff.y, trOff.z);
      spec.trimMatGeo.dispose();
      spec.trimMatGeo = mTrim;

      if (tGlass) {
        tGlass.geometry.translate(trOff.x, trOff.y, trOff.z);
        spec.glassGeo.dispose();
        spec.glassGeo = tGlass.geometry;
      }

      const mChrome = mergePair(tChrome?.geometry ?? null, lChrome?.geometry ?? null, trailerShiftRel);
      mChrome.translate(trOff.x, trOff.y, trOff.z);
      spec.chromeGeo.dispose();
      spec.chromeGeo = mChrome;

      spec.halfWidth = Math.max(tractorTpl.entry.dimensionsMeters.width, trailerTpl.entry.dimensionsMeters.width) * 0.5;
      spec.halfLength = 8.4;
      spec.height = 4.05;
      spec.shadowWidth = 2.8;
      spec.shadowLength = 16.8;

      const wList: typeof spec.wheels = [];
      const wr = tractorTpl.entry.anchors.wheelRadius ?? 0.5;
      spec.meanWheelRadius = wr;
      for (const [k, pt] of Object.entries(tractorTpl.entry.anchors.wheelCenters ?? {})) {
        const kl = k.toLowerCase();
        wList.push({
          x: pt[0] + trOff.x,
          y: pt[1],
          z: pt[2] + trOff.z,
          radius: wr,
          width: kl.startsWith('f') ? 0.30 : 0.45,
          isFront: kl.startsWith('f'),
          isLeft: kl.includes('l'),
          rimStyle: 'heavy_steel',
          caliperColorHex: 0x334155,
        });
      }
      for (const [k, pt] of Object.entries(trailerTpl.entry.anchors.wheelCenters ?? {})) {
        const kl = k.toLowerCase();
        wList.push({
          x: pt[0] + tlOff.x,
          y: pt[1],
          z: pt[2] + tlOff.z,
          radius: wr,
          width: 0.45,
          isFront: false,
          isLeft: kl.includes('l'),
          rimStyle: 'heavy_steel',
          caliperColorHex: 0x334155,
        });
      }
      if (wList.length > 0) spec.wheels = wList;

      if (tractorTpl.entry.anchors.headlights && tractorTpl.entry.anchors.headlights.length >= 2) {
        spec.headlightProjectors = tractorTpl.entry.anchors.headlights.slice(0, 2).map((h) => ({
          x: h[0] + trOff.x,
          y: h[1],
          z: h[2] + trOff.z,
          w: 0.24,
          h: 0.14,
        }));
      }
      if (trailerTpl.entry.anchors.taillights && trailerTpl.entry.anchors.taillights.length >= 2) {
        spec.taillightBlades = trailerTpl.entry.anchors.taillights.slice(0, 2).map((t) => ({
          x: t[0] + tlOff.x,
          y: t[1],
          z: t[2] + tlOff.z,
          w: 0.30,
          h: 0.10,
          d: 0.04,
        }));
      }

      const extras: Array<{ geometry: THREE.BufferGeometry; material: THREE.Material }> = [];
      if (lCargo) {
        lCargo.geometry.translate(tlOff.x, tlOff.y, tlOff.z);
        extras.push(lCargo);
      }
      if (lDot) {
        lDot.geometry.translate(tlOff.x, tlOff.y, tlOff.z);
        extras.push(lDot);
      }
      this.visuals.refreshClassFromSpec('semi_trailer', extras);
    }
  }

  public dispose(): void {
    this.container.removeFromParent();
    this.visuals.dispose();
    for (const model of Object.values(this.models)) {
      model.dispose();
    }
    this.materials.dispose();
  }
}
