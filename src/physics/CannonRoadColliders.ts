import * as CANNON from 'cannon-es';
import * as THREE from 'three';
import { PERF_BUDGET } from '../core/PerfAndLookSpec';
import {
  COASTAL_OCEAN_Y,
  getRoadSampleAtZ,
  getRoadSignedDistance,
  getTerrainHeight,
  type RoadProximity,
  type TerrainSample,
  type WorldRoadSample,
} from '../world/WorldQuery';
import type { CannonWorldManager } from './CannonWorldManager';

const CHORD_Z_STEP_M = 12.0;
const CHORD_OVERLAP_M = 0.5;
const DECK_THICKNESS_M = 1.2;
const DECK_HALF_THICK_M = DECK_THICKNESS_M * 0.5;

const STREAM_BEHIND_M = 60;
const STREAM_AHEAD_M = 180;
const ROAD_POOL_SIZE = 22;

const WALL_HALF_WIDTH_M = 0.35;
const WALL_HALF_HEIGHT_M = 0.85;
const TUNNEL_CEILING_HALF_THICK_M = 0.4;
const TUNNEL_CLEARANCE_M = 5.4;

const VERGE_HALF_WIDTH_M = 11.0;
const VERGE_HALF_THICK_M = 0.65;

const TERRAIN_GRID_STEP_M = 14.0;
const TERRAIN_TILE_HALF_SPAN_M = 7.05;
const TERRAIN_TILE_HALF_THICK_M = 0.75;
const TERRAIN_GRID_COUNT = 9; // 3x3 local off-road catcher tiles

const DEFAULT_TRAFFIC_POOL_SIZE = PERF_BUDGET.desktop.npcMaxTotalActive;
const TRAFFIC_PROXY_RADIUS_M = 75;
const PARKED_Y = -10000;
const INVALID_CHUNK_IDX = Number.NaN;

// Collision filter groups shared with CannonCarPhysics
const GROUP_ROAD_TERRAIN = 1;
const GROUP_BARRIER_TRAFFIC = 4;

export interface TrafficObstacleInput {
  position: THREE.Vector3;
  quaternion: THREE.Quaternion;
  halfExtents?: THREE.Vector3;
  halfWidth?: number;
  halfHeight?: number;
  halfLength?: number;
  velocity?: THREE.Vector3;
}

export interface CannonRoadCollidersOptions {
  trafficPoolSize?: number;
  enableGuardrails?: boolean;
  enableVergeCatchers?: boolean;
  enableTerrainGrid?: boolean;
}

interface RoadChunkSlot {
  chunkIdx: number;
  deckBody: CANNON.Body;
  deckBox: CANNON.Box;
  leftWallBody: CANNON.Body;
  leftWallBox: CANNON.Box;
  rightWallBody: CANNON.Body;
  rightWallBox: CANNON.Box;
  tunnelCeilingBody: CANNON.Body;
  tunnelCeilingBox: CANNON.Box;
  leftVergeBody: CANNON.Body;
  leftVergeBox: CANNON.Box;
  rightVergeBody: CANNON.Body;
  rightVergeBox: CANNON.Box;
}

interface TerrainTileSlot {
  gx: number;
  gz: number;
  active: boolean;
  body: CANNON.Body;
  box: CANNON.Box;
}

interface TrafficSlot {
  active: boolean;
  body: CANNON.Body;
  box: CANNON.Box;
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

function createEmptyTerrainSample(): TerrainSample {
  return {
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
}

/**
 * Resizes a `CANNON.Box` and its internal `ConvexPolyhedron` vertices in-place with zero
 * heap allocations, updating bounding radius and body AABB dirty state.
 */
function resizeBoxInPlace(
  body: CANNON.Body,
  box: CANNON.Box,
  sx: number,
  sy: number,
  sz: number
): void {
  const he = box.halfExtents;
  if (
    Math.abs(he.x - sx) < 1e-4 &&
    Math.abs(he.y - sy) < 1e-4 &&
    Math.abs(he.z - sz) < 1e-4
  ) {
    return;
  }

  he.set(sx, sy, sz);
  const r = Math.hypot(sx, sy, sz);
  box.boundingSphereRadius = r;
  body.boundingRadius = r;
  body.aabbNeedsUpdate = true;

  const poly = box.convexPolyhedronRepresentation;
  if (poly && poly.vertices.length === 8) {
    const v = poly.vertices;
    v[0].set(-sx, -sy, -sz);
    v[1].set(sx, -sy, -sz);
    v[2].set(sx, sy, -sz);
    v[3].set(-sx, sy, -sz);
    v[4].set(-sx, -sy, sz);
    v[5].set(sx, -sy, sz);
    v[6].set(sx, sy, sz);
    v[7].set(-sx, sy, sz);
    poly.boundingSphereRadius = r;
    poly.worldVerticesNeedsUpdate = true;
    poly.worldFaceNormalsNeedsUpdate = true;
  }
}

function setBodyActiveState(body: CANNON.Body, active: boolean, group: number): void {
  const mask = active ? (group === GROUP_ROAD_TERRAIN ? -1 : 1) : 0;
  body.collisionFilterGroup = group;
  body.collisionFilterMask = mask;
  if (body.shapes.length > 0) {
    body.shapes[0].collisionFilterGroup = group;
    body.shapes[0].collisionFilterMask = mask;
  }
  if (active) {
    if (body.sleepState === CANNON.Body.SLEEPING) {
      body.wakeUp();
    }
  } else {
    body.position.set(0, PARKED_Y, 0);
    body.previousPosition.set(0, PARKED_Y, 0);
    body.interpolatedPosition.set(0, PARKED_Y, 0);
    body.velocity.setZero();
    body.angularVelocity.setZero();
    body.sleep();
  }
  body.aabbNeedsUpdate = true;
}

function shiftBodyPosition(body: CANNON.Body, sx: number, sy: number, sz: number): void {
  if (body.position.y <= PARKED_Y + 100) return;
  body.position.x -= sx;
  body.position.y -= sy;
  body.position.z -= sz;

  body.previousPosition.x -= sx;
  body.previousPosition.y -= sy;
  body.previousPosition.z -= sz;

  body.interpolatedPosition.x -= sx;
  body.interpolatedPosition.y -= sy;
  body.interpolatedPosition.z -= sz;

  body.initPosition.x -= sx;
  body.initPosition.y -= sy;
  body.initPosition.z -= sz;

  body.aabbNeedsUpdate = true;
  body.updateAABB();
}

/**
 * Streams a sliding zero-allocation pool of `CANNON.Box` road deck chords (`60m` behind to
 * `180m` ahead, `12m` overlapped segments flush with `roadY`), flanking terrain/verge catchers,
 * guardrails/tunnel walls (preserving the Golden Cove coastal beach access gap), and a fixed pool
 * of kinematic NPC traffic collision boxes bounded to a `75m` radius around the player car.
 */
export class CannonRoadColliders {
  private readonly worldManager: CannonWorldManager;
  private readonly enableGuardrails: boolean;
  private readonly enableVergeCatchers: boolean;
  private readonly enableTerrainGrid: boolean;

  private readonly roadSlots: RoadChunkSlot[] = [];
  private readonly terrainSlots: TerrainTileSlot[] = [];
  private readonly trafficSlots: TrafficSlot[] = [];

  private readonly coveredScratch: boolean[] = new Array(ROAD_POOL_SIZE).fill(false);
  private readonly originOffset = new THREE.Vector3();
  private readonly lastPlayerLocalPos = new THREE.Vector3();

  private lastMinIdx = Number.NaN;
  private lastMaxIdx = Number.NaN;
  private lastTerrainCenterGx = Number.NaN;
  private lastTerrainCenterGz = Number.NaN;
  private activeTrafficCount = 0;

  // Preallocated scratch structures for zero-allocation updates
  private readonly sampleA = createEmptyRoadSample();
  private readonly sampleB = createEmptyRoadSample();
  private readonly sampleMid = createEmptyRoadSample();
  private readonly proxTmp = createEmptyProximity(createEmptyRoadSample());
  private readonly terrainTmp = createEmptyTerrainSample();
  private readonly terrainInnerTmp = createEmptyTerrainSample();
  private readonly terrainOuterTmp = createEmptyTerrainSample();

  private readonly tmpFwd = new THREE.Vector3();
  private readonly tmpNegFwd = new THREE.Vector3();
  private readonly tmpAvgRight = new THREE.Vector3();
  private readonly tmpUp = new THREE.Vector3();
  private readonly tmpRight = new THREE.Vector3();
  private readonly tmpMid = new THREE.Vector3();
  private readonly tmpWallPos = new THREE.Vector3();
  private readonly tmpVergeRight = new THREE.Vector3();
  private readonly tmpVergeUp = new THREE.Vector3();
  private readonly tmpVergePos = new THREE.Vector3();
  private readonly tmpTileForward = new THREE.Vector3();
  private readonly tmpTileRight = new THREE.Vector3();
  private readonly tmpTileNegFwd = new THREE.Vector3();
  private readonly tmpMat4 = new THREE.Matrix4();
  private readonly tmpQuat = new THREE.Quaternion();
  private readonly tmpWorldZ = new THREE.Vector3(0, 0, 1);
  private readonly tmpWorldX = new THREE.Vector3(1, 0, 0);

  constructor(
    worldManager: CannonWorldManager,
    options: CannonRoadCollidersOptions = {}
  ) {
    this.worldManager = worldManager;
    this.enableGuardrails = options.enableGuardrails ?? true;
    this.enableVergeCatchers = options.enableVergeCatchers ?? true;
    this.enableTerrainGrid = options.enableTerrainGrid ?? true;

    const trafficPoolSize = Math.max(
      4,
      options.trafficPoolSize ?? DEFAULT_TRAFFIC_POOL_SIZE
    );

    // 1. Preallocate 22 road chord slots (12m segments, 60m behind to 180m ahead)
    for (let i = 0; i < ROAD_POOL_SIZE; i++) {
      const deckBox = new CANNON.Box(
        new CANNON.Vec3(9.2, DECK_HALF_THICK_M, (CHORD_Z_STEP_M + CHORD_OVERLAP_M) * 0.5)
      );
      const deckBody = this.createStaticBoxBody(
        deckBox,
        worldManager.roadMaterial,
        GROUP_ROAD_TERRAIN,
        true
      );

      const leftWallBox = new CANNON.Box(
        new CANNON.Vec3(WALL_HALF_WIDTH_M, WALL_HALF_HEIGHT_M, (CHORD_Z_STEP_M + CHORD_OVERLAP_M) * 0.5)
      );
      const leftWallBody = this.createStaticBoxBody(
        leftWallBox,
        worldManager.barrierMaterial,
        GROUP_BARRIER_TRAFFIC,
        false
      );

      const rightWallBox = new CANNON.Box(
        new CANNON.Vec3(WALL_HALF_WIDTH_M, WALL_HALF_HEIGHT_M, (CHORD_Z_STEP_M + CHORD_OVERLAP_M) * 0.5)
      );
      const rightWallBody = this.createStaticBoxBody(
        rightWallBox,
        worldManager.barrierMaterial,
        GROUP_BARRIER_TRAFFIC,
        false
      );

      const tunnelCeilingBox = new CANNON.Box(
        new CANNON.Vec3(8.5, TUNNEL_CEILING_HALF_THICK_M, (CHORD_Z_STEP_M + CHORD_OVERLAP_M) * 0.5)
      );
      const tunnelCeilingBody = this.createStaticBoxBody(
        tunnelCeilingBox,
        worldManager.barrierMaterial,
        GROUP_BARRIER_TRAFFIC,
        false
      );

      const leftVergeBox = new CANNON.Box(
        new CANNON.Vec3(VERGE_HALF_WIDTH_M, VERGE_HALF_THICK_M, (CHORD_Z_STEP_M + CHORD_OVERLAP_M) * 0.5)
      );
      const leftVergeBody = this.createStaticBoxBody(
        leftVergeBox,
        worldManager.vergeMaterial,
        GROUP_ROAD_TERRAIN,
        false
      );

      const rightVergeBox = new CANNON.Box(
        new CANNON.Vec3(VERGE_HALF_WIDTH_M, VERGE_HALF_THICK_M, (CHORD_Z_STEP_M + CHORD_OVERLAP_M) * 0.5)
      );
      const rightVergeBody = this.createStaticBoxBody(
        rightVergeBox,
        worldManager.vergeMaterial,
        GROUP_ROAD_TERRAIN,
        false
      );

      this.roadSlots.push({
        chunkIdx: INVALID_CHUNK_IDX,
        deckBody,
        deckBox,
        leftWallBody,
        leftWallBox,
        rightWallBody,
        rightWallBox,
        tunnelCeilingBody,
        tunnelCeilingBox,
        leftVergeBody,
        leftVergeBox,
        rightVergeBody,
        rightVergeBox,
      });
    }

    // 2. Preallocate 3x3 off-road terrain catcher grid
    for (let i = 0; i < TERRAIN_GRID_COUNT; i++) {
      const box = new CANNON.Box(
        new CANNON.Vec3(
          TERRAIN_TILE_HALF_SPAN_M,
          TERRAIN_TILE_HALF_THICK_M,
          TERRAIN_TILE_HALF_SPAN_M
        )
      );
      const body = this.createStaticBoxBody(
        box,
        worldManager.vergeMaterial,
        GROUP_ROAD_TERRAIN,
        false
      );
      this.terrainSlots.push({
        gx: Number.NaN,
        gz: Number.NaN,
        active: false,
        body,
        box,
      });
    }

    // 3. Preallocate kinematic NPC traffic collider pool (allowSleep = true for distant/parked slots)
    for (let i = 0; i < trafficPoolSize; i++) {
      const box = new CANNON.Box(new CANNON.Vec3(0.95, 0.72, 2.25));
      const body = new CANNON.Body({
        mass: 0,
        type: CANNON.Body.KINEMATIC,
        material: worldManager.trafficMaterial,
        allowSleep: true,
        collisionResponse: true,
        collisionFilterGroup: GROUP_BARRIER_TRAFFIC,
        collisionFilterMask: 0,
        position: new CANNON.Vec3(0, PARKED_Y, 0),
      });
      box.collisionFilterGroup = GROUP_BARRIER_TRAFFIC;
      box.collisionFilterMask = 0;
      body.addShape(box);
      body.sleep();
      worldManager.addBody(body);

      this.trafficSlots.push({
        active: false,
        body,
        box,
      });
    }

    this.update(this.lastPlayerLocalPos, this.originOffset);
  }

  private createStaticBoxBody(
    box: CANNON.Box,
    material: CANNON.Material,
    group: number,
    active: boolean
  ): CANNON.Body {
    const mask = active ? (group === GROUP_ROAD_TERRAIN ? -1 : 1) : 0;
    box.collisionFilterGroup = group;
    box.collisionFilterMask = mask;
    const body = new CANNON.Body({
      mass: 0,
      type: CANNON.Body.STATIC,
      material,
      allowSleep: true,
      collisionResponse: true,
      collisionFilterGroup: group,
      collisionFilterMask: mask,
      position: new CANNON.Vec3(0, PARKED_Y, 0),
    });
    body.addShape(box);
    if (!active) {
      body.sleep();
    }
    this.worldManager.addBody(body);
    return body;
  }

  /**
   * Streams road chord decks, guardrails, tunnel walls/ceilings, roadside verges, and
   * off-road terrain catchers around the player's local position and current `originOffset`.
   */
  public update(playerLocalPos: THREE.Vector3, originOffset: THREE.Vector3): void {
    this.lastPlayerLocalPos.copy(playerLocalPos);
    this.originOffset.copy(originOffset);
    const absX = playerLocalPos.x + originOffset.x;
    const absZ = playerLocalPos.z + originOffset.z;
    if (!Number.isFinite(absX) || !Number.isFinite(absZ)) return;

    this.updateRoadWindow(absZ);
    this.updateTerrainGrid(absX, absZ);
  }

  private updateRoadWindow(absZ: number): void {
    // Car drives along -Z: 60m behind is absZ + 60, 180m ahead is absZ - 180
    const minIdx = Math.floor((absZ - STREAM_AHEAD_M) / CHORD_Z_STEP_M);
    const rawMaxIdx = Math.ceil((absZ + STREAM_BEHIND_M) / CHORD_Z_STEP_M);
    const maxIdx = Math.min(rawMaxIdx, minIdx + ROAD_POOL_SIZE - 1);

    if (minIdx === this.lastMinIdx && maxIdx === this.lastMaxIdx) {
      return;
    }
    this.lastMinIdx = minIdx;
    this.lastMaxIdx = maxIdx;

    const span = maxIdx - minIdx + 1;
    for (let i = 0; i < span; i++) {
      this.coveredScratch[i] = false;
    }

    // Mark already-resident chunks as covered; release out-of-window slots
    for (let s = 0; s < this.roadSlots.length; s++) {
      const slot = this.roadSlots[s];
      const idx = slot.chunkIdx;
      if (!Number.isNaN(idx) && idx >= minIdx && idx <= maxIdx) {
        this.coveredScratch[idx - minIdx] = true;
      } else {
        slot.chunkIdx = INVALID_CHUNK_IDX;
      }
    }

    // Populate any missing chunk indices into free slots
    let nextSearchSlot = 0;
    for (let k = 0; k < span; k++) {
      if (this.coveredScratch[k]) continue;

      while (
        nextSearchSlot < this.roadSlots.length &&
        !Number.isNaN(this.roadSlots[nextSearchSlot].chunkIdx)
      ) {
        nextSearchSlot++;
      }
      if (nextSearchSlot >= this.roadSlots.length) break;

      const slot = this.roadSlots[nextSearchSlot++];
      const chunkIdx = minIdx + k;
      this.configureRoadSlot(slot, chunkIdx);
    }

    // Park any unused trailing slots cleanly
    for (let s = 0; s < this.roadSlots.length; s++) {
      const slot = this.roadSlots[s];
      if (Number.isNaN(slot.chunkIdx)) {
        this.parkRoadSlot(slot);
      }
    }
  }

  private configureRoadSlot(slot: RoadChunkSlot, chunkIdx: number): void {
    slot.chunkIdx = chunkIdx;
    const zA = (chunkIdx + 1) * CHORD_Z_STEP_M; // rear edge (toward +Z)
    const zB = chunkIdx * CHORD_Z_STEP_M; // front edge (toward -Z)
    const zMid = 0.5 * (zA + zB);

    getRoadSampleAtZ(zA, this.sampleA);
    getRoadSampleAtZ(zB, this.sampleB);
    getRoadSampleAtZ(zMid, this.sampleMid);

    this.tmpFwd.subVectors(this.sampleB.pos, this.sampleA.pos);
    const chordLen = Math.max(1.0, this.tmpFwd.length());
    this.tmpFwd.normalize();

    this.tmpAvgRight.addVectors(this.sampleA.right, this.sampleB.right).normalize();
    this.tmpUp.crossVectors(this.tmpAvgRight, this.tmpFwd).normalize();
    this.tmpRight.crossVectors(this.tmpFwd, this.tmpUp).normalize();
    this.tmpNegFwd.copy(this.tmpFwd).negate();

    this.tmpMat4.makeBasis(this.tmpRight, this.tmpUp, this.tmpNegFwd);
    this.tmpQuat.setFromRotationMatrix(this.tmpMat4);

    const ox = this.originOffset.x;
    const oy = this.originOffset.y;
    const oz = this.originOffset.z;

    const halfRoadW =
      0.5 * (this.sampleA.halfAsphaltWidth + this.sampleB.halfAsphaltWidth) +
      this.sampleMid.shoulderWidth;
    const halfChordZ = (chordLen + CHORD_OVERLAP_M) * 0.5;

    // 1. Road Deck Box (top face strictly flush with spline roadY)
    this.tmpMid
      .addVectors(this.sampleA.pos, this.sampleB.pos)
      .multiplyScalar(0.5)
      .addScaledVector(this.tmpUp, -DECK_HALF_THICK_M);

    resizeBoxInPlace(slot.deckBody, slot.deckBox, halfRoadW, DECK_HALF_THICK_M, halfChordZ);
    setBodyActiveState(slot.deckBody, true, GROUP_ROAD_TERRAIN);
    slot.deckBody.position.set(this.tmpMid.x - ox, this.tmpMid.y - oy, this.tmpMid.z - oz);
    slot.deckBody.previousPosition.copy(slot.deckBody.position);
    slot.deckBody.interpolatedPosition.copy(slot.deckBody.position);
    slot.deckBody.quaternion.set(
      this.tmpQuat.x,
      this.tmpQuat.y,
      this.tmpQuat.z,
      this.tmpQuat.w
    );
    slot.deckBody.aabbNeedsUpdate = true;

    // Road center surface point in world coordinates
    const deckTopX = this.tmpMid.x + this.tmpUp.x * DECK_HALF_THICK_M;
    const deckTopY = this.tmpMid.y + this.tmpUp.y * DECK_HALF_THICK_M;
    const deckTopZ = this.tmpMid.z + this.tmpUp.z * DECK_HALF_THICK_M;

    // 2. Guardrails & Tunnel Walls / Ceiling
    const isTunnel = this.sampleMid.isTunnel;
    const isBridge = this.sampleMid.isBridge;
    const splineS = this.sampleMid.splineS;
    const isBeachAccessGap =
      !isBridge && !isTunnel && splineS >= 855 && splineS <= 985;

    const barrierLat = isTunnel
      ? this.sampleMid.halfAsphaltWidth + 0.7 + WALL_HALF_WIDTH_M
      : halfRoadW + WALL_HALF_WIDTH_M;

    if (this.enableGuardrails) {
      // Left barrier wall (-X)
      this.tmpWallPos
        .set(deckTopX, deckTopY, deckTopZ)
        .addScaledVector(this.tmpRight, -barrierLat)
        .addScaledVector(this.tmpUp, WALL_HALF_HEIGHT_M - 0.15);
      resizeBoxInPlace(
        slot.leftWallBody,
        slot.leftWallBox,
        WALL_HALF_WIDTH_M,
        WALL_HALF_HEIGHT_M,
        halfChordZ
      );
      setBodyActiveState(slot.leftWallBody, true, GROUP_BARRIER_TRAFFIC);
      slot.leftWallBody.position.set(
        this.tmpWallPos.x - ox,
        this.tmpWallPos.y - oy,
        this.tmpWallPos.z - oz
      );
      slot.leftWallBody.previousPosition.copy(slot.leftWallBody.position);
      slot.leftWallBody.interpolatedPosition.copy(slot.leftWallBody.position);
      slot.leftWallBody.quaternion.copy(slot.deckBody.quaternion);
      slot.leftWallBody.aabbNeedsUpdate = true;

      // Right barrier wall (+X), opened at Coastal Golden Cove beach launch gap
      if (isBeachAccessGap) {
        setBodyActiveState(slot.rightWallBody, false, GROUP_BARRIER_TRAFFIC);
      } else {
        this.tmpWallPos
          .set(deckTopX, deckTopY, deckTopZ)
          .addScaledVector(this.tmpRight, barrierLat)
          .addScaledVector(this.tmpUp, WALL_HALF_HEIGHT_M - 0.15);
        resizeBoxInPlace(
          slot.rightWallBody,
          slot.rightWallBox,
          WALL_HALF_WIDTH_M,
          WALL_HALF_HEIGHT_M,
          halfChordZ
        );
        setBodyActiveState(slot.rightWallBody, true, GROUP_BARRIER_TRAFFIC);
        slot.rightWallBody.position.set(
          this.tmpWallPos.x - ox,
          this.tmpWallPos.y - oy,
          this.tmpWallPos.z - oz
        );
        slot.rightWallBody.previousPosition.copy(slot.rightWallBody.position);
        slot.rightWallBody.interpolatedPosition.copy(slot.rightWallBody.position);
        slot.rightWallBody.quaternion.copy(slot.deckBody.quaternion);
        slot.rightWallBody.aabbNeedsUpdate = true;
      }

      // Tunnel overhead ceiling slab
      if (isTunnel) {
        this.tmpWallPos
          .set(deckTopX, deckTopY, deckTopZ)
          .addScaledVector(this.tmpUp, TUNNEL_CLEARANCE_M + TUNNEL_CEILING_HALF_THICK_M);
        resizeBoxInPlace(
          slot.tunnelCeilingBody,
          slot.tunnelCeilingBox,
          this.sampleMid.halfAsphaltWidth + 1.2,
          TUNNEL_CEILING_HALF_THICK_M,
          halfChordZ
        );
        setBodyActiveState(slot.tunnelCeilingBody, true, GROUP_BARRIER_TRAFFIC);
        slot.tunnelCeilingBody.position.set(
          this.tmpWallPos.x - ox,
          this.tmpWallPos.y - oy,
          this.tmpWallPos.z - oz
        );
        slot.tunnelCeilingBody.previousPosition.copy(slot.tunnelCeilingBody.position);
        slot.tunnelCeilingBody.interpolatedPosition.copy(slot.tunnelCeilingBody.position);
        slot.tunnelCeilingBody.quaternion.copy(slot.deckBody.quaternion);
        slot.tunnelCeilingBody.aabbNeedsUpdate = true;
      } else {
        setBodyActiveState(slot.tunnelCeilingBody, false, GROUP_BARRIER_TRAFFIC);
      }
    } else {
      setBodyActiveState(slot.leftWallBody, false, GROUP_BARRIER_TRAFFIC);
      setBodyActiveState(slot.rightWallBody, false, GROUP_BARRIER_TRAFFIC);
      setBodyActiveState(slot.tunnelCeilingBody, false, GROUP_BARRIER_TRAFFIC);
    }

    // 3. Flanking Roadside Verge / Beach Catchers
    if (this.enableVergeCatchers && !isBridge && !isTunnel) {
      this.configureVergeWing(
        slot.leftVergeBody,
        slot.leftVergeBox,
        deckTopX,
        deckTopZ,
        halfRoadW,
        halfChordZ,
        -1,
        ox,
        oy,
        oz
      );
      this.configureVergeWing(
        slot.rightVergeBody,
        slot.rightVergeBox,
        deckTopX,
        deckTopZ,
        halfRoadW,
        halfChordZ,
        1,
        ox,
        oy,
        oz
      );
    } else {
      setBodyActiveState(slot.leftVergeBody, false, GROUP_ROAD_TERRAIN);
      setBodyActiveState(slot.rightVergeBody, false, GROUP_ROAD_TERRAIN);
    }
  }

  private configureVergeWing(
    body: CANNON.Body,
    box: CANNON.Box,
    deckTopX: number,
    deckTopZ: number,
    halfRoadW: number,
    halfChordZ: number,
    side: -1 | 1,
    ox: number,
    oy: number,
    oz: number
  ): void {
    const innerLat = halfRoadW + 0.1;
    const outerLat = halfRoadW + VERGE_HALF_WIDTH_M * 2;
    const midLat = 0.5 * (innerLat + outerLat);

    const innerX = deckTopX + this.tmpRight.x * (side * innerLat);
    const innerZ = deckTopZ + this.tmpRight.z * (side * innerLat);
    const outerX = deckTopX + this.tmpRight.x * (side * outerLat);
    const outerZ = deckTopZ + this.tmpRight.z * (side * outerLat);

    getTerrainHeight(innerX, innerZ, this.terrainInnerTmp);
    getTerrainHeight(outerX, outerZ, this.terrainOuterTmp);

    const yInner = Math.max(COASTAL_OCEAN_Y - 6.0, this.terrainInnerTmp.height);
    const yOuter = Math.max(COASTAL_OCEAN_Y - 6.0, this.terrainOuterTmp.height);

    const dx = outerX - innerX;
    const dy = yOuter - yInner;
    const dz = outerZ - innerZ;
    const wingSpan = Math.max(4.0, Math.hypot(dx, dy, dz));

    // Lateral axis points strictly toward +X right
    this.tmpVergeRight
      .set(dx * side, dy * side, dz * side)
      .normalize();
    this.tmpVergeUp.crossVectors(this.tmpVergeRight, this.tmpFwd).normalize();
    this.tmpNegFwd.copy(this.tmpFwd).negate();
    this.tmpMat4.makeBasis(this.tmpVergeRight, this.tmpVergeUp, this.tmpNegFwd);
    this.tmpQuat.setFromRotationMatrix(this.tmpMat4);

    const midX = deckTopX + this.tmpRight.x * (side * midLat);
    const midZ = deckTopZ + this.tmpRight.z * (side * midLat);
    const midY = 0.5 * (yInner + yOuter);

    this.tmpVergePos
      .set(midX, midY, midZ)
      .addScaledVector(this.tmpVergeUp, -VERGE_HALF_THICK_M);

    resizeBoxInPlace(body, box, wingSpan * 0.5, VERGE_HALF_THICK_M, halfChordZ);
    setBodyActiveState(body, true, GROUP_ROAD_TERRAIN);
    body.position.set(
      this.tmpVergePos.x - ox,
      this.tmpVergePos.y - oy,
      this.tmpVergePos.z - oz
    );
    body.previousPosition.copy(body.position);
    body.interpolatedPosition.copy(body.position);
    body.quaternion.set(this.tmpQuat.x, this.tmpQuat.y, this.tmpQuat.z, this.tmpQuat.w);
    body.aabbNeedsUpdate = true;
  }

  private parkRoadSlot(slot: RoadChunkSlot): void {
    setBodyActiveState(slot.deckBody, false, GROUP_ROAD_TERRAIN);
    setBodyActiveState(slot.leftWallBody, false, GROUP_BARRIER_TRAFFIC);
    setBodyActiveState(slot.rightWallBody, false, GROUP_BARRIER_TRAFFIC);
    setBodyActiveState(slot.tunnelCeilingBody, false, GROUP_BARRIER_TRAFFIC);
    setBodyActiveState(slot.leftVergeBody, false, GROUP_ROAD_TERRAIN);
    setBodyActiveState(slot.rightVergeBody, false, GROUP_ROAD_TERRAIN);
  }

  /**
   * Keeps a 3x3 grid of terrain-height catcher boxes underneath the player whenever the car
   * ventures beyond the road shoulder (e.g. Golden Cove beach, desert washes, bridge canyon floor).
   */
  private updateTerrainGrid(absX: number, absZ: number): void {
    if (!this.enableTerrainGrid) return;

    const centerGx = Math.round(absX / TERRAIN_GRID_STEP_M);
    const centerGz = Math.round(absZ / TERRAIN_GRID_STEP_M);
    if (
      centerGx === this.lastTerrainCenterGx &&
      centerGz === this.lastTerrainCenterGz
    ) {
      return;
    }
    this.lastTerrainCenterGx = centerGx;
    this.lastTerrainCenterGz = centerGz;

    const ox = this.originOffset.x;
    const oy = this.originOffset.y;
    const oz = this.originOffset.z;

    let slotIdx = 0;
    for (let ix = -1; ix <= 1; ix++) {
      for (let iz = -1; iz <= 1; iz++) {
        const slot = this.terrainSlots[slotIdx++];
        const gx = centerGx + ix;
        const gz = centerGz + iz;
        if (slot.active && slot.gx === gx && slot.gz === gz) {
          continue;
        }
        slot.gx = gx;
        slot.gz = gz;

        const tileAbsX = gx * TERRAIN_GRID_STEP_M;
        const tileAbsZ = gz * TERRAIN_GRID_STEP_M;
        const prox = getRoadSignedDistance(tileAbsX, tileAbsZ, this.proxTmp);
        const allowCatcher =
          prox.outsideAsphaltDist > 2.0 || prox.roadSample.isBridge;

        if (!allowCatcher) {
          slot.active = false;
          setBodyActiveState(slot.body, false, GROUP_ROAD_TERRAIN);
          continue;
        }

        const tSample = getTerrainHeight(tileAbsX, tileAbsZ, this.terrainTmp);
        const groundY = Math.max(COASTAL_OCEAN_Y - 6.0, tSample.height);

        // Build orthonormal basis aligned to terrain normal
        this.tmpUp.copy(tSample.normal).normalize();
        if (Math.abs(this.tmpUp.dot(this.tmpWorldZ)) > 0.92) {
          this.tmpTileForward.crossVectors(this.tmpWorldX, this.tmpUp).normalize();
        } else {
          this.tmpTileRight.crossVectors(this.tmpUp, this.tmpWorldZ).normalize();
          this.tmpTileForward.crossVectors(this.tmpTileRight, this.tmpUp).normalize();
        }
        this.tmpTileRight.crossVectors(this.tmpTileForward, this.tmpUp).normalize();
        this.tmpTileNegFwd.copy(this.tmpTileForward).negate();

        this.tmpMat4.makeBasis(this.tmpTileRight, this.tmpUp, this.tmpTileNegFwd);
        this.tmpQuat.setFromRotationMatrix(this.tmpMat4);

        this.tmpVergePos
          .set(tileAbsX, groundY, tileAbsZ)
          .addScaledVector(this.tmpUp, -TERRAIN_TILE_HALF_THICK_M);

        slot.active = true;
        setBodyActiveState(slot.body, true, GROUP_ROAD_TERRAIN);
        slot.body.position.set(
          this.tmpVergePos.x - ox,
          this.tmpVergePos.y - oy,
          this.tmpVergePos.z - oz
        );
        slot.body.previousPosition.copy(slot.body.position);
        slot.body.interpolatedPosition.copy(slot.body.position);
        slot.body.quaternion.set(
          this.tmpQuat.x,
          this.tmpQuat.y,
          this.tmpQuat.z,
          this.tmpQuat.w
        );
        slot.body.aabbNeedsUpdate = true;
      }
    }
  }

  /**
   * Syncs the preallocated pool of kinematic `CANNON.Box` traffic obstacle bodies ONLY for
   * NPC vehicles within `75m` of the player car (local floating-origin coordinates). Distant and
   * excess pool slots are slept and parked out of bounds so broadphase skips them.
   */
  public syncTrafficObstacles(
    obstacles: ReadonlyArray<TrafficObstacleInput>,
    playerLocalPos: THREE.Vector3 = this.lastPlayerLocalPos,
    maxRadiusM = TRAFFIC_PROXY_RADIUS_M
  ): void {
    const px = playerLocalPos.x;
    const py = playerLocalPos.y;
    const pz = playerLocalPos.z;
    const maxRadiusSq = maxRadiusM * maxRadiusM;
    const maxSlots = this.trafficSlots.length;
    let activeIdx = 0;

    for (let i = 0; i < obstacles.length && activeIdx < maxSlots; i++) {
      const obs = obstacles[i];
      const ox = obs.position.x;
      const oy = obs.position.y;
      const oz = obs.position.z;
      if (!Number.isFinite(ox) || !Number.isFinite(oy) || !Number.isFinite(oz)) {
        continue;
      }

      const dx = ox - px;
      const dy = oy - py;
      const dz = oz - pz;
      if (dx * dx + dy * dy + dz * dz > maxRadiusSq) {
        continue;
      }

      const slot = this.trafficSlots[activeIdx++];
      const body = slot.body;

      const hx = obs.halfExtents ? obs.halfExtents.x : (obs.halfWidth ?? 0.95);
      const hy = obs.halfExtents ? obs.halfExtents.y : (obs.halfHeight ?? 0.72);
      const hz = obs.halfExtents ? obs.halfExtents.z : (obs.halfLength ?? 2.25);
      if (!Number.isFinite(hx) || !Number.isFinite(hy) || !Number.isFinite(hz)) {
        activeIdx--;
        continue;
      }

      resizeBoxInPlace(body, slot.box, hx, hy, hz);
      if (!slot.active) {
        slot.active = true;
        setBodyActiveState(body, true, GROUP_BARRIER_TRAFFIC);
      } else if (body.sleepState === CANNON.Body.SLEEPING) {
        body.wakeUp();
      }

      body.position.set(ox, oy, oz);
      body.previousPosition.copy(body.position);
      body.interpolatedPosition.copy(body.position);
      if (
        Number.isFinite(obs.quaternion.x) &&
        Number.isFinite(obs.quaternion.y) &&
        Number.isFinite(obs.quaternion.z) &&
        Number.isFinite(obs.quaternion.w)
      ) {
        body.quaternion.set(
          obs.quaternion.x,
          obs.quaternion.y,
          obs.quaternion.z,
          obs.quaternion.w
        );
      }
      body.previousQuaternion.copy(body.quaternion);
      body.interpolatedQuaternion.copy(body.quaternion);

      if (
        obs.velocity &&
        Number.isFinite(obs.velocity.x) &&
        Number.isFinite(obs.velocity.y) &&
        Number.isFinite(obs.velocity.z)
      ) {
        body.velocity.set(obs.velocity.x, obs.velocity.y, obs.velocity.z);
      } else {
        body.velocity.setZero();
      }
      body.aabbNeedsUpdate = true;
    }

    this.activeTrafficCount = activeIdx;

    for (let i = activeIdx; i < maxSlots; i++) {
      const slot = this.trafficSlots[i];
      if (slot.active) {
        slot.active = false;
        setBodyActiveState(slot.body, false, GROUP_BARRIER_TRAFFIC);
      }
    }
  }

  public getActiveRoadChunkCount(): number {
    let n = 0;
    for (let i = 0; i < this.roadSlots.length; i++) {
      if (!Number.isNaN(this.roadSlots[i].chunkIdx)) n++;
    }
    return n;
  }

  public getActiveTrafficObstacleCount(): number {
    return this.activeTrafficCount;
  }

  /**
   * Translates all active streamed road, verge, guardrail, tunnel, terrain-grid, and
   * kinematic traffic obstacle bodies by `-shift` without regenerating geometries.
   */
  public onOriginShift(shift: THREE.Vector3): void {
    const sx = shift.x;
    const sy = shift.y;
    const sz = shift.z;
    if (!Number.isFinite(sx) || !Number.isFinite(sy) || !Number.isFinite(sz)) return;
    if (sx === 0 && sy === 0 && sz === 0) return;

    this.originOffset.add(shift);
    this.lastPlayerLocalPos.sub(shift);

    for (let i = 0; i < this.roadSlots.length; i++) {
      const slot = this.roadSlots[i];
      shiftBodyPosition(slot.deckBody, sx, sy, sz);
      shiftBodyPosition(slot.leftWallBody, sx, sy, sz);
      shiftBodyPosition(slot.rightWallBody, sx, sy, sz);
      shiftBodyPosition(slot.tunnelCeilingBody, sx, sy, sz);
      shiftBodyPosition(slot.leftVergeBody, sx, sy, sz);
      shiftBodyPosition(slot.rightVergeBody, sx, sy, sz);
    }

    for (let i = 0; i < this.terrainSlots.length; i++) {
      if (this.terrainSlots[i].active) {
        shiftBodyPosition(this.terrainSlots[i].body, sx, sy, sz);
      }
    }

    for (let i = 0; i < this.trafficSlots.length; i++) {
      if (this.trafficSlots[i].active) {
        shiftBodyPosition(this.trafficSlots[i].body, sx, sy, sz);
      }
    }

    this.worldManager.broadphase.dirty = true;
  }

  public dispose(): void {
    for (let i = 0; i < this.roadSlots.length; i++) {
      const s = this.roadSlots[i];
      this.worldManager.removeBody(s.deckBody);
      this.worldManager.removeBody(s.leftWallBody);
      this.worldManager.removeBody(s.rightWallBody);
      this.worldManager.removeBody(s.tunnelCeilingBody);
      this.worldManager.removeBody(s.leftVergeBody);
      this.worldManager.removeBody(s.rightVergeBody);
    }
    for (let i = 0; i < this.terrainSlots.length; i++) {
      this.worldManager.removeBody(this.terrainSlots[i].body);
    }
    for (let i = 0; i < this.trafficSlots.length; i++) {
      this.worldManager.removeBody(this.trafficSlots[i].body);
    }
  }
}
