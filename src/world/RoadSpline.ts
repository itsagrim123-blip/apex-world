import * as THREE from 'three';
import type { SurfaceType } from '../types/sim';

export interface SurfaceHit {
  hit: boolean;
  point: THREE.Vector3;
  normal: THREE.Vector3;
  surface: SurfaceType;
  roadHalfWidth: number;
  signedLateralOffset: number;
  splineS: number;
  inTunnel: boolean;
  roadTangent: THREE.Vector3;
}

export interface WorldSurfaceSampler {
  sampleBelow(worldX: number, worldY: number, worldZ: number, hintS: number): SurfaceHit;
  sampleGuardrailContact(
    worldX: number,
    worldY: number,
    worldZ: number,
    hintS: number,
    radialMargin?: number
  ): {
    collided: boolean;
    pushNormal: THREE.Vector3;
    penetration: number;
    roadTangent: THREE.Vector3;
    splineS: number;
  };
}
import { WorldEnvironmentState } from './WorldEnvironmentState';
import {
  getRoadSampleAtZ,
  getTerrainHeight,
  type TerrainSample,
  type WorldRoadSample,
} from './WorldQuery';

export interface RoadNode {
  index: number;
  s: number;
  absZ: number;
  pos: THREE.Vector3; // in local floating-origin coordinates
  tangent: THREE.Vector3;
  right: THREE.Vector3;
  normal: THREE.Vector3;
  yaw: number;
  pitch: number;
  bank: number;
  halfWidth: number;
  isBridge: boolean;
  isTunnel: boolean;
}

export interface RoadSample {
  s: number;
  pos: THREE.Vector3;
  tangent: THREE.Vector3;
  right: THREE.Vector3;
  normal: THREE.Vector3;
  bank: number;
  isBridge: boolean;
  isTunnel: boolean;
  halfWidth?: number;
}

export const ROAD_STEP_M = 20;
export const ROAD_HALF_WIDTH = 7.0; // 14.0m standard 4-lane highway width (11.0m mountain pass via sample.halfWidth)
export const RUMBLE_WIDTH = 0.9;
export const GUARDRAIL_OFFSET = ROAD_HALF_WIDTH + 2.2;

export class RoadSpline implements WorldSurfaceSampler {
  private readonly nodes: RoadNode[] = [];
  private firstIndex = 0;

  private genAbsZ = 0;
  private readonly originOffset = new THREE.Vector3();
  private readonly scratchWQ: WorldRoadSample = {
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
  private readonly scratchTerrain: TerrainSample = {
    height: 0,
    normal: new THREE.Vector3(0, 1, 0),
    slope: 0,
    moisture: 0.5,
    onRoad: false,
    outsideAsphaltDist: 0,
    roadY: 0,
    isBridge: false,
    isTunnel: false,
  };

  constructor() {
    this.reset();
  }

  public reset(): void {
    this.nodes.length = 0;
    this.firstIndex = 0;
    this.genAbsZ = 0;
    this.originOffset.set(0, 0, 0);
    this.ensureAhead(1400);
  }

  public onOriginShift(shift: THREE.Vector3): void {
    this.originOffset.add(shift);
    for (let i = 0; i < this.nodes.length; i++) {
      this.nodes[i].pos.sub(shift);
    }
  }

  public ensureAhead(targetS: number): void {
    const neededIndex = Math.ceil(targetS / ROAD_STEP_M) + 6;
    while (this.firstIndex + this.nodes.length <= neededIndex) {
      const idx = this.firstIndex + this.nodes.length;
      const s = idx * ROAD_STEP_M;
      const wq = getRoadSampleAtZ(this.genAbsZ, this.scratchWQ);

      const nodePos = wq.pos.clone().sub(this.originOffset);
      const tangent = wq.tangent.clone();
      const right = wq.right.clone();
      const normal = wq.normal.clone();
      const yaw = Math.atan2(tangent.x, -tangent.z);
      const pitch = Math.asin(THREE.MathUtils.clamp(tangent.y, -0.99, 0.99));

      this.nodes.push({
        index: idx,
        s,
        absZ: this.genAbsZ,
        pos: nodePos,
        tangent,
        right,
        normal,
        yaw,
        pitch,
        bank: wq.bankAngleRad,
        halfWidth: wq.halfAsphaltWidth,
        isBridge: wq.isBridge,
        isTunnel: wq.isTunnel,
      });

      // Midpoint step in Z so each spline interval closely equals ROAD_STEP_M true arc-length
      const midZ = this.genAbsZ + tangent.z * (ROAD_STEP_M * 0.5);
      const midSample = getRoadSampleAtZ(midZ, this.scratchWQ);
      this.genAbsZ += midSample.tangent.z * ROAD_STEP_M;
    }
  }

  public pruneBehind(minS: number): void {
    const minIdx = Math.max(0, Math.floor(minS / ROAD_STEP_M) - 4);
    const removeCount = minIdx - this.firstIndex;
    if (removeCount > 8) {
      this.nodes.splice(0, removeCount);
      this.firstIndex += removeCount;
    }
  }

  public getMinS(): number {
    return this.firstIndex * ROAD_STEP_M;
  }

  public getMaxS(): number {
    return (this.firstIndex + this.nodes.length - 1) * ROAD_STEP_M;
  }

  private getNode(index: number): RoadNode {
    const localIdx = Math.max(0, Math.min(this.nodes.length - 1, index - this.firstIndex));
    return this.nodes[localIdx];
  }

  /**
   * Smooth Catmull-Rom interpolation along the road spline at arc-length `s`.
   */
  public sampleAtS(s: number, out?: RoadSample): RoadSample {
    const clampedS = Math.max(this.getMinS(), Math.min(this.getMaxS() - 0.01, s));
    const exactIdx = clampedS / ROAD_STEP_M;
    const i1 = Math.floor(exactIdx);
    const t = exactIdx - i1;

    const n0 = this.getNode(i1 - 1);
    const n1 = this.getNode(i1);
    const n2 = this.getNode(i1 + 1);
    const n3 = this.getNode(i1 + 2);

    // Catmull-Rom cubic interpolation for silky-smooth road surface & physics
    const t2 = t * t;
    const t3 = t2 * t;
    const interp = (a: number, b: number, c: number, d: number) =>
      0.5 *
      (2 * b +
        (-a + c) * t +
        (2 * a - 5 * b + 4 * c - d) * t2 +
        (-a + 3 * b - 3 * c + d) * t3);

    const pos = out?.pos ?? new THREE.Vector3();
    pos.set(
      interp(n0.pos.x, n1.pos.x, n2.pos.x, n3.pos.x),
      interp(n0.pos.y, n1.pos.y, n2.pos.y, n3.pos.y),
      interp(n0.pos.z, n1.pos.z, n2.pos.z, n3.pos.z)
    );

    const tangent = (out?.tangent ?? new THREE.Vector3()).copy(n1.tangent).lerp(n2.tangent, t).normalize();
    const bank = THREE.MathUtils.lerp(n1.bank, n2.bank, t);
    const flatRight = new THREE.Vector3().crossVectors(tangent, new THREE.Vector3(0, 1, 0)).normalize();
    const right = (out?.right ?? new THREE.Vector3()).copy(flatRight).applyAxisAngle(tangent, bank).normalize();
    const normal = (out?.normal ?? new THREE.Vector3()).crossVectors(right, tangent).normalize();

    const halfWidth = THREE.MathUtils.lerp(n1.halfWidth, n2.halfWidth, t);

    if (out) {
      out.s = clampedS;
      out.bank = bank;
      out.isBridge = n1.isBridge || n2.isBridge;
      out.isTunnel = n1.isTunnel || n2.isTunnel;
      out.halfWidth = halfWidth;
      return out;
    }

    return {
      s: clampedS,
      pos,
      tangent,
      right,
      normal,
      bank,
      isBridge: n1.isBridge || n2.isBridge,
      isTunnel: n1.isTunnel || n2.isTunnel,
      halfWidth,
    };
  }

  /**
   * Projects world (x, y, z) onto closest road spline arc-length `s` using `hintS`.
   */
  public findClosestS(worldX: number, worldZ: number, hintS: number): number {
    let bestS = Math.max(this.getMinS() + 1, Math.min(this.getMaxS() - 2, hintS));
    const sample = this.sampleAtS(bestS);

    // Coarse scan around hint if far away
    const dx0 = worldX - sample.pos.x;
    const dz0 = worldZ - sample.pos.z;
    if (dx0 * dx0 + dz0 * dz0 > 900) {
      let bestDistSq = Infinity;
      const step = 1;
      for (let i = 0; i < this.nodes.length; i += step) {
        const n = this.nodes[i];
        const dx = worldX - n.pos.x;
        const dz = worldZ - n.pos.z;
        const dSq = dx * dx + dz * dz;
        if (dSq < bestDistSq) {
          bestDistSq = dSq;
          bestS = n.s;
        }
      }
    }

    // 3 fast Newton-style tangent projection iterations for sub-mm convergence
    for (let iter = 0; iter < 3; iter++) {
      this.sampleAtS(bestS, sample);
      const dx = worldX - sample.pos.x;
      const dz = worldZ - sample.pos.z;
      const along = dx * sample.tangent.x + dz * sample.tangent.z;
      bestS = Math.max(this.getMinS() + 0.5, Math.min(this.getMaxS() - 1.5, bestS + along));
    }
    return bestS;
  }

  public sampleBelow(worldX: number, _worldY: number, worldZ: number, hintS: number): SurfaceHit {
    const s = this.findClosestS(worldX, worldZ, hintS);
    const sample = this.sampleAtS(s);

    const relX = worldX - sample.pos.x;
    const relZ = worldZ - sample.pos.z;
    // Project onto banked road plane (XZ aligned lateral offset)
    const d = relX * sample.right.x + relZ * sample.right.z;
    const absD = Math.abs(d);
    const halfW = sample.halfWidth ?? ROAD_HALF_WIDTH;

    let surface: SurfaceType = 'dry_asphalt';
    if (absD > halfW + RUMBLE_WIDTH) {
      surface = 'offroad';
    } else if (absD > halfW) {
      surface = 'rumble_strip';
    }

    // Outside paved road shoulder (unless on an elevated bridge), sample true terrain/beach/seabed height & normal
    if (absD > halfW + 2.4 && !sample.isBridge) {
      const worldOff = WorldEnvironmentState.uniforms.uWorldOffset.value;
      const tSample = getTerrainHeight(worldX + worldOff.x, worldZ + worldOff.z, this.scratchTerrain);
      return {
        hit: true,
        point: new THREE.Vector3(worldX, tSample.height, worldZ),
        normal: tSample.normal.clone(),
        surface: 'offroad',
        roadHalfWidth: halfW,
        signedLateralOffset: d,
        splineS: s,
        inTunnel: sample.isTunnel,
        roadTangent: sample.tangent,
      };
    }

    // Surface point directly at lateral offset d along road cross-section
    const clampedD = Math.min(absD, halfW + 3.0) * Math.sign(d);
    const point = sample.pos.clone().addScaledVector(sample.right, clampedD);

    return {
      hit: true,
      point,
      normal: sample.normal,
      surface,
      roadHalfWidth: halfW,
      signedLateralOffset: d,
      splineS: s,
      inTunnel: sample.isTunnel,
      roadTangent: sample.tangent,
    };
  }

  public sampleGuardrailContact(
    worldX: number,
    _worldY: number,
    worldZ: number,
    hintS: number,
    radialMargin = 0.98
  ): {
    collided: boolean;
    pushNormal: THREE.Vector3;
    penetration: number;
    roadTangent: THREE.Vector3;
    splineS: number;
  } {
    const s = this.findClosestS(worldX, worldZ, hintS);
    const sample = this.sampleAtS(s);
    const relX = worldX - sample.pos.x;
    const relZ = worldZ - sample.pos.z;
    const d = relX * sample.right.x + relZ * sample.right.z;
    const halfW = sample.halfWidth ?? ROAD_HALF_WIDTH;
    const effectiveLimit = (sample.isTunnel ? halfW + 0.7 : halfW + 2.2) - radialMargin;

    // Coastal beach access cove opening (+X right side, s in [865..975]) lets car roll onto beach & into ocean
    const isBeachAccessGap = d > 0 && s >= 865 && s <= 975 && !sample.isBridge && !sample.isTunnel;
    const maxOceanExploreRight = 140;

    if ((!isBeachAccessGap && Math.abs(d) > effectiveLimit) || (isBeachAccessGap && d > maxOceanExploreRight)) {
      const sign = Math.sign(d);
      const limitUsed = isBeachAccessGap ? maxOceanExploreRight : effectiveLimit;
      return {
        collided: true,
        pushNormal: sample.right.clone().multiplyScalar(-sign),
        penetration: Math.abs(d) - limitUsed,
        roadTangent: sample.tangent,
        splineS: s,
      };
    }

    return {
      collided: false,
      pushNormal: new THREE.Vector3(),
      penetration: 0,
      roadTangent: sample.tangent,
      splineS: s,
    };
  }
}
