import * as THREE from 'three';
import { LOOK_SPEC, normalizeMaterialTextureSpaces } from '../../core/PerfAndLookSpec';
import { WorldEnvironmentState } from '../WorldEnvironmentState';
import {
  COASTAL_OCEAN_Y,
  getBiomeBlend,
  getRoadSampleAtZ,
  getRoadSignedDistance,
  getTerrainHeight,
  type BiomeWeights,
  type RoadProximity,
  type TerrainSample,
  type WorldRoadSample,
} from '../WorldQuery';
import { createWaterTextures, type WaterTextureBundle } from './WaterTextures';
import {
  PHYSICAL_WATER_FRAGMENT_SHADER,
  PHYSICAL_WATER_VERTEX_SHADER,
} from './waterShader.glsl';

// Coastal Ocean adaptive 160x160 radial mesh constants (51.2K tris, dense near-shore & fast CPU rebuilds)
const OCEAN_GRID_SEGMENTS = 160;
const OCEAN_GRID_DIM = OCEAN_GRID_SEGMENTS + 1;
const OCEAN_VERTEX_COUNT = OCEAN_GRID_DIM * OCEAN_GRID_DIM;
const OCEAN_INDEX_COUNT = OCEAN_GRID_SEGMENTS * OCEAN_GRID_SEGMENTS * 6;
const OCEAN_MAX_RADIUS_M = 2400.0;
const OCEAN_SNAP_M = 32.0;

// Two-tier world-space shoreline height/slope cache (fine 32m tiles near camera, coarse 96m horizon tiles)
const FINE_TILE_M = 32.0;
const FINE_TILE_STEP_M = 2.0;
const FINE_TILE_DIM = Math.round(FINE_TILE_M / FINE_TILE_STEP_M) + 1; // 17x17
const FINE_CACHE_CAP = 200;

const FAR_TILE_M = 96.0;
const FAR_TILE_STEP_M = 12.0;
const FAR_TILE_DIM = Math.round(FAR_TILE_M / FAR_TILE_STEP_M) + 1; // 9x9
const FAR_CACHE_CAP = 320;

// Canyon / Alpine Bridge Gorge River streaming constants
const MAX_POOLED_RIVERS = 3;
const RIVER_SCAN_AHEAD_M = 1150;
const RIVER_SCAN_BEHIND_M = 320;
const RIVER_SCAN_STEP_M = 20;
const RIVER_SEGS_W = 72;
const RIVER_SEGS_L = 48;
const RIVER_HALF_SPAN_W = 155;
const RIVER_HALF_SPAN_L = 78;

// Highway Rain Puddle Sheet streaming constants (subdivided cleanly along HighwayRoadSystem 5m stations)
const PUDDLE_STATION_STEP_M = 5.0;
const PUDDLE_SUBDIVISIONS = 5; // 1.0m longitudinal spacing
const PUDDLE_TOTAL_STATIONS = 28; // 140m ribbon
const PUDDLE_ROWS = PUDDLE_TOTAL_STATIONS * PUDDLE_SUBDIVISIONS + 1; // 141
const PUDDLE_COLS = 29; // ~0.5m lateral spacing across road width
const PUDDLE_AHEAD_M = 95.0;
const PUDDLE_BEHIND_M = 45.0;

function clamp01(x: number): number {
  return x < 0 ? 0 : x > 1 ? 1 : x;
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

interface ActiveBridgeZone {
  centerAbsZ: number;
  centerAbsX: number;
  riverY: number;
  flowDirX: number;
  flowDirZ: number;
}

class TerrainGridCache {
  private readonly tiles = new Map<number, Float32Array>();
  private readonly tmpSample: TerrainSample = {
    height: 0,
    normal: new THREE.Vector3(0, 1, 0),
    slope: 0,
    moisture: 0.5,
    onRoad: false,
    outsideAsphaltDist: 100,
    roadY: 0,
    isBridge: false,
    isTunnel: false,
  };

  private lastKey = Number.NaN;
  private lastData: Float32Array | null = null;

  constructor(
    private readonly tileSizeM: number,
    private readonly stepM: number,
    private readonly dim: number,
    private readonly maxTiles: number
  ) {}

  private packKey(ix: number, iz: number): number {
    return (iz + 1048576) * 2097152 + (ix + 1048576);
  }

  private getOrBuildTile(ix: number, iz: number): Float32Array {
    const key = this.packKey(ix, iz);
    if (key === this.lastKey && this.lastData) {
      return this.lastData;
    }

    let data = this.tiles.get(key);
    if (!data) {
      if (this.tiles.size >= this.maxTiles) {
        const pruneCount = Math.max(1, Math.floor(this.maxTiles * 0.25));
        let removed = 0;
        for (const oldKey of this.tiles.keys()) {
          this.tiles.delete(oldKey);
          removed++;
          if (removed >= pruneCount) break;
        }
      }

      data = new Float32Array(this.dim * this.dim * 2);
      const baseX = ix * this.tileSizeM;
      const baseZ = iz * this.tileSizeM;

      for (let gz = 0; gz < this.dim; gz++) {
        const absZ = baseZ + gz * this.stepM;
        for (let gx = 0; gx < this.dim; gx++) {
          const absX = baseX + gx * this.stepM;
          const ts = getTerrainHeight(absX, absZ, this.tmpSample);
          const idx = (gz * this.dim + gx) * 2;
          data[idx] = ts.height;
          data[idx + 1] = ts.slope;
        }
      }

      this.tiles.set(key, data);
    }

    this.lastKey = key;
    this.lastData = data;
    return data;
  }

  public sampleBilinear(absX: number, absZ: number, outHeightSlope: [number, number]): void {
    const ix = Math.floor(absX / this.tileSizeM);
    const iz = Math.floor(absZ / this.tileSizeM);
    const tile = this.getOrBuildTile(ix, iz);

    const lx = (absX - ix * this.tileSizeM) / this.stepM;
    const lz = (absZ - iz * this.tileSizeM) / this.stepM;

    const maxCell = this.dim - 2;
    const gx = Math.max(0, Math.min(maxCell, Math.floor(lx)));
    const gz = Math.max(0, Math.min(maxCell, Math.floor(lz)));
    const fx = clamp01(lx - gx);
    const fz = clamp01(lz - gz);

    const i00 = (gz * this.dim + gx) * 2;
    const i10 = i00 + 2;
    const i01 = i00 + this.dim * 2;
    const i11 = i01 + 2;

    const h0 = tile[i00] + (tile[i10] - tile[i00]) * fx;
    const h1 = tile[i01] + (tile[i11] - tile[i01]) * fx;
    outHeightSlope[0] = h0 + (h1 - h0) * fz;

    const s0 = tile[i00 + 1] + (tile[i10 + 1] - tile[i00 + 1]) * fx;
    const s1 = tile[i01 + 1] + (tile[i11 + 1] - tile[i01 + 1]) * fx;
    outHeightSlope[1] = s0 + (s1 - s0) * fz;
  }

  public clear(): void {
    this.tiles.clear();
    this.lastKey = Number.NaN;
    this.lastData = null;
  }
}

export interface PhysicalWaterStats {
  oceanActive: boolean;
  riverCount: number;
  puddleActive: boolean;
  drawCalls: number;
}

/**
 * Physical Water Engine managing:
 * 1) An adaptive 256x256 radial-warped Coastal Ocean mesh out to 2400m (`COASTAL_OCEAN_Y = -14.0`)
 *    with 8-octave Gerstner displacement, Beer-Lambert depth absorption, refraction/caustics,
 *    cloud reflection/shadowing, interactive wakes, and receding wet-sand swash.
 * 2) High-density Canyon & Alpine Bridge Gorge Rivers underneath WorldQuery bridges.
 * 3) Interactive Highway Rain Puddle Sheets with tire V-wake ripples above damp asphalt.
 */
export class PhysicalWaterSystem {
  public readonly container = new THREE.Group();

  private readonly textures: WaterTextureBundle;

  // Coastal Ocean resources
  private readonly oceanGeo: THREE.BufferGeometry;
  private readonly oceanMat: THREE.ShaderMaterial;
  private readonly oceanMesh: THREE.Mesh;
  private readonly oceanLocalOffsetsXZ = new Float32Array(OCEAN_VERTEX_COUNT * 2);
  private readonly oceanRadialNorm = new Float32Array(OCEAN_VERTEX_COUNT);
  private readonly oceanTerrainDeltas = new Float32Array(OCEAN_VERTEX_COUNT);
  private readonly oceanWaterMeta = new Float32Array(OCEAN_VERTEX_COUNT * 4);
  private readonly oceanDeltaAttr: THREE.BufferAttribute;
  private readonly oceanMetaAttr: THREE.BufferAttribute;
  private oceanAnchorAbsX = Number.NaN;
  private oceanAnchorAbsZ = Number.NaN;

  // Two-tier cached WorldQuery terrain evaluator
  private readonly fineTerrainCache = new TerrainGridCache(
    FINE_TILE_M,
    FINE_TILE_STEP_M,
    FINE_TILE_DIM,
    FINE_CACHE_CAP
  );
  private readonly farTerrainCache = new TerrainGridCache(
    FAR_TILE_M,
    FAR_TILE_STEP_M,
    FAR_TILE_DIM,
    FAR_CACHE_CAP
  );

  // Pooled Gorge River resources
  private readonly riverGeos: THREE.BufferGeometry[] = [];
  private readonly riverMats: THREE.ShaderMaterial[] = [];
  private readonly riverMeshes: THREE.Mesh[] = [];
  private readonly riverAnchors: Array<{ absX: number; absZ: number }> = [];
  private lastRiverKey = '';
  private activeRiverCount = 0;

  // Highway Rain Puddle Sheet resources
  private readonly puddleGeo: THREE.BufferGeometry;
  private readonly puddleMat: THREE.ShaderMaterial;
  private readonly puddleMesh: THREE.Mesh;
  private readonly puddlePositions = new Float32Array(PUDDLE_ROWS * PUDDLE_COLS * 3);
  private readonly puddleFadeAttrData = new Float32Array(PUDDLE_ROWS * PUDDLE_COLS);
  private readonly puddleMetaData = new Float32Array(PUDDLE_ROWS * PUDDLE_COLS * 4);
  private readonly puddlePosAttr: THREE.BufferAttribute;
  private readonly puddleFadeAttr: THREE.BufferAttribute;
  private readonly puddleMetaAttr: THREE.BufferAttribute;
  private readonly puddleStationSamples: WorldRoadSample[] = Array.from(
    { length: PUDDLE_TOTAL_STATIONS + 1 },
    () => createEmptyRoadSample()
  );
  private puddleAnchorAbsX = 0;
  private puddleAnchorAbsY = 0;
  private puddleAnchorAbsZ = 0;
  private lastPuddleStartU = Number.NaN;

  // Zero-allocation scratch objects
  private readonly tmpBiome: BiomeWeights = {
    coastal: 1,
    alpine: 0,
    metropolis: 0,
    desert: 0,
    primaryId: 'coastal',
    secondaryId: 'alpine',
    primaryName: '',
    blendT: 0,
    biomeProgress: 0,
    oceanFactor: 1,
    neonFactor: 0,
    curveIntensity: 0.78,
    elevationIntensity: 0.72,
  };
  private readonly tmpScanBiome: BiomeWeights = { ...this.tmpBiome };
  private readonly tmpRoad = createEmptyRoadSample();
  private readonly tmpProx: RoadProximity = {
    signedLateral: 0,
    absLateral: 0,
    outsideAsphaltDist: 0,
    outsidePavementDist: 0,
    roadY: 0,
    bankAngleRad: 0,
    closestZ: 0,
    roadSample: createEmptyRoadSample(),
  };
  private readonly tmpTerrain: TerrainSample = {
    height: 0,
    normal: new THREE.Vector3(0, 1, 0),
    slope: 0,
    moisture: 0.5,
    onRoad: false,
    outsideAsphaltDist: 100,
    roadY: 0,
    isBridge: false,
    isTunnel: false,
  };
  private readonly tmpHeightSlope: [number, number] = [0, 0];
  private readonly tmpBridgeZones: ActiveBridgeZone[] = [];

  constructor(maxAnisotropy = 8) {
    this.container.name = 'PhysicalWaterSystem';
    this.textures = createWaterTextures(maxAnisotropy);

    // 1. Adaptive 256x256 Radial-Warped Coastal Ocean Mesh
    this.oceanGeo = new THREE.BufferGeometry();
    const oceanPositions = new Float32Array(OCEAN_VERTEX_COUNT * 3);
    const oceanIndices = new Uint32Array(OCEAN_INDEX_COUNT);

    for (let gz = 0; gz < OCEAN_GRID_DIM; gz++) {
      const nz = (gz / (OCEAN_GRID_SEGMENTS * 0.5)) - 1.0;
      for (let gx = 0; gx < OCEAN_GRID_DIM; gx++) {
        const nx = (gx / (OCEAN_GRID_SEGMENTS * 0.5)) - 1.0;
        const vi = gz * OCEAN_GRID_DIM + gx;

        // Smooth elliptical square-to-disc mapping (zero polar pinch, isotropic quads)
        const dx = nx * Math.sqrt(Math.max(0.0, 1.0 - 0.5 * nz * nz));
        const dz = nz * Math.sqrt(Math.max(0.0, 1.0 - 0.5 * nx * nx));
        const r = Math.min(1.0, Math.hypot(dx, dz));

        let localX = 0;
        let localZ = 0;
        if (r > 1e-6) {
          const worldR =
            OCEAN_MAX_RADIUS_M * (0.032 * r + 0.28 * r * r + 0.688 * Math.pow(r, 3.2));
          localX = (dx / r) * worldR;
          localZ = (dz / r) * worldR;
        }

        this.oceanLocalOffsetsXZ[vi * 2] = localX;
        this.oceanLocalOffsetsXZ[vi * 2 + 1] = localZ;
        this.oceanRadialNorm[vi] = r;

        oceanPositions[vi * 3] = localX;
        oceanPositions[vi * 3 + 1] = COASTAL_OCEAN_Y;
        oceanPositions[vi * 3 + 2] = localZ;
      }
    }

    let iPtr = 0;
    for (let gz = 0; gz < OCEAN_GRID_SEGMENTS; gz++) {
      for (let gx = 0; gx < OCEAN_GRID_SEGMENTS; gx++) {
        const a = gz * OCEAN_GRID_DIM + gx;
        const b = a + 1;
        const c = a + OCEAN_GRID_DIM;
        const d = c + 1;
        oceanIndices[iPtr++] = a;
        oceanIndices[iPtr++] = c;
        oceanIndices[iPtr++] = b;
        oceanIndices[iPtr++] = b;
        oceanIndices[iPtr++] = c;
        oceanIndices[iPtr++] = d;
      }
    }

    this.oceanDeltaAttr = new THREE.BufferAttribute(this.oceanTerrainDeltas, 1);
    this.oceanDeltaAttr.setUsage(THREE.DynamicDrawUsage);
    this.oceanMetaAttr = new THREE.BufferAttribute(this.oceanWaterMeta, 4);
    this.oceanMetaAttr.setUsage(THREE.DynamicDrawUsage);

    this.oceanGeo.setAttribute('position', new THREE.BufferAttribute(oceanPositions, 3));
    this.oceanGeo.setAttribute('aTerrainDelta', this.oceanDeltaAttr);
    this.oceanGeo.setAttribute('aWaterMeta', this.oceanMetaAttr);
    this.oceanGeo.setIndex(new THREE.BufferAttribute(oceanIndices, 1));
    this.oceanGeo.boundingSphere = new THREE.Sphere(
      new THREE.Vector3(0, COASTAL_OCEAN_Y, 0),
      OCEAN_MAX_RADIUS_M + 32
    );

    this.oceanMat = this.createWaterMaterial({
      waveScale: 1.0,
      waterOpacity: 1.0,
      isRiver: 0.0,
      isPuddle: 0.0,
      depthWrite: true,
      polygonOffset: false,
    });

    this.oceanMesh = new THREE.Mesh(this.oceanGeo, this.oceanMat);
    this.oceanMesh.name = 'PhysicalCoastalOcean';
    this.oceanMesh.frustumCulled = false;
    this.oceanMesh.renderOrder = 2;
    this.oceanMesh.visible = false;
    this.container.add(this.oceanMesh);

    // 2. Pooled High-Density Canyon & Alpine Bridge Gorge River Meshes
    const riverCols = RIVER_SEGS_W + 1;
    const riverRows = RIVER_SEGS_L + 1;
    const riverVerts = riverCols * riverRows;
    const sharedRiverIndices = new Uint32Array(RIVER_SEGS_W * RIVER_SEGS_L * 6);
    let rPtr = 0;
    for (let r = 0; r < RIVER_SEGS_L; r++) {
      for (let c = 0; c < RIVER_SEGS_W; c++) {
        const a = r * riverCols + c;
        const b = a + 1;
        const d = (r + 1) * riverCols + c;
        const e = d + 1;
        sharedRiverIndices[rPtr++] = a;
        sharedRiverIndices[rPtr++] = d;
        sharedRiverIndices[rPtr++] = b;
        sharedRiverIndices[rPtr++] = b;
        sharedRiverIndices[rPtr++] = d;
        sharedRiverIndices[rPtr++] = e;
      }
    }
    const sharedRiverIndexAttr = new THREE.BufferAttribute(sharedRiverIndices, 1);

    for (let i = 0; i < MAX_POOLED_RIVERS; i++) {
      const geo = new THREE.BufferGeometry();
      geo.setAttribute('position', new THREE.BufferAttribute(new Float32Array(riverVerts * 3), 3));
      geo.setAttribute('aTerrainDelta', new THREE.BufferAttribute(new Float32Array(riverVerts), 1));
      geo.setAttribute('aWaterMeta', new THREE.BufferAttribute(new Float32Array(riverVerts * 4), 4));
      geo.setIndex(sharedRiverIndexAttr);

      const mat = this.createWaterMaterial({
        waveScale: 0.24,
        waterOpacity: 1.0,
        isRiver: 1.0,
        isPuddle: 0.0,
        depthWrite: true,
        polygonOffset: false,
      });

      const mesh = new THREE.Mesh(geo, mat);
      mesh.name = `PhysicalBridgeRiver_${i}`;
      mesh.visible = false;
      mesh.frustumCulled = false;
      mesh.renderOrder = 2;
      this.container.add(mesh);

      this.riverGeos.push(geo);
      this.riverMats.push(mat);
      this.riverMeshes.push(mesh);
      this.riverAnchors.push({ absX: 0, absZ: 0 });
    }

    // 3. Streamed Interactive Highway Rain Puddle Sheet
    this.puddleGeo = new THREE.BufferGeometry();
    const puddleIndices = new Uint32Array((PUDDLE_ROWS - 1) * (PUDDLE_COLS - 1) * 6);
    let pPtr = 0;
    for (let r = 0; r < PUDDLE_ROWS - 1; r++) {
      for (let c = 0; c < PUDDLE_COLS - 1; c++) {
        const a = r * PUDDLE_COLS + c;
        const b = a + 1;
        const d = (r + 1) * PUDDLE_COLS + c;
        const e = d + 1;
        puddleIndices[pPtr++] = a;
        puddleIndices[pPtr++] = b;
        puddleIndices[pPtr++] = d;
        puddleIndices[pPtr++] = b;
        puddleIndices[pPtr++] = e;
        puddleIndices[pPtr++] = d;
      }
    }

    this.puddlePosAttr = new THREE.BufferAttribute(this.puddlePositions, 3);
    this.puddlePosAttr.setUsage(THREE.DynamicDrawUsage);
    this.puddleFadeAttr = new THREE.BufferAttribute(this.puddleFadeAttrData, 1);
    this.puddleFadeAttr.setUsage(THREE.DynamicDrawUsage);
    this.puddleMetaAttr = new THREE.BufferAttribute(this.puddleMetaData, 4);
    this.puddleMetaAttr.setUsage(THREE.DynamicDrawUsage);

    this.puddleGeo.setAttribute('position', this.puddlePosAttr);
    this.puddleGeo.setAttribute('aTerrainDelta', this.puddleFadeAttr);
    this.puddleGeo.setAttribute('aWaterMeta', this.puddleMetaAttr);
    this.puddleGeo.setIndex(new THREE.BufferAttribute(puddleIndices, 1));

    this.puddleMat = this.createWaterMaterial({
      waveScale: 0.0,
      waterOpacity: 0.0,
      isRiver: 0.0,
      isPuddle: 1.0,
      depthWrite: false,
      polygonOffset: true,
    });

    this.puddleMesh = new THREE.Mesh(this.puddleGeo, this.puddleMat);
    this.puddleMesh.name = 'PhysicalHighwayPuddles';
    this.puddleMesh.visible = false;
    this.puddleMesh.frustumCulled = false;
    this.puddleMesh.renderOrder = 1;
    this.container.add(this.puddleMesh);
  }

  private createWaterMaterial(opts: {
    waveScale: number;
    waterOpacity: number;
    isRiver: number;
    isPuddle: number;
    depthWrite: boolean;
    polygonOffset: boolean;
  }): THREE.ShaderMaterial {
    const uniforms: Record<string, THREE.IUniform<unknown>> = {};
    WorldEnvironmentState.bindUniforms(uniforms);

    uniforms.uCapillaryNormalA = { value: this.textures.capillaryNormalA };
    uniforms.uCapillaryNormalB = { value: this.textures.capillaryNormalB };
    uniforms.uSurfFoamMap = { value: this.textures.surfFoamMap };
    uniforms.uCausticsMap = { value: this.textures.causticsMap };
    uniforms.uWaveScale = { value: opts.waveScale };
    uniforms.uWaterOpacity = { value: opts.waterOpacity };
    uniforms.uIsRiver = { value: opts.isRiver };
    uniforms.uIsPuddle = { value: opts.isPuddle };
    uniforms.uFlowDir = { value: new THREE.Vector2(1, 0) };
    uniforms.uCloudUnderColor = { value: new THREE.Color(LOOK_SPEC.goldenHour.cloudUnderColorHex) };
    uniforms.uCloudSilverColor = { value: new THREE.Color(LOOK_SPEC.goldenHour.cloudSilverColorHex) };

    const mat = new THREE.ShaderMaterial({
      transparent: true,
      depthWrite: opts.depthWrite,
      side: THREE.FrontSide,
      fog: false,
      polygonOffset: opts.polygonOffset,
      polygonOffsetFactor: opts.polygonOffset ? -2 : 0,
      polygonOffsetUnits: opts.polygonOffset ? -2 : 0,
      uniforms,
      vertexShader: PHYSICAL_WATER_VERTEX_SHADER,
      fragmentShader: PHYSICAL_WATER_FRAGMENT_SHADER,
    });
    normalizeMaterialTextureSpaces(mat);
    return mat;
  }

  public update(cameraPos: THREE.Vector3, _dt = 0.016): void {
    const worldOffset = WorldEnvironmentState.uniforms.uWorldOffset.value;
    const camAbsX = cameraPos.x + worldOffset.x;
    const camAbsZ = cameraPos.z + worldOffset.z;

    this.updateCoastalOcean(camAbsX, camAbsZ, worldOffset);
    this.updateBridgeRivers(camAbsZ, worldOffset);
    this.updateRainPuddles(camAbsZ, worldOffset);
  }

  private updateCoastalOcean(
    camAbsX: number,
    camAbsZ: number,
    worldOffset: THREE.Vector3
  ): void {
    // Check ocean presence across the 2400m coastal horizon window
    let maxOceanFactor = getBiomeBlend(camAbsZ, this.tmpBiome).oceanFactor;
    const probeOffsets = [-1800, -1100, -550, 600, 1300];
    for (let i = 0; i < probeOffsets.length; i++) {
      const f = getBiomeBlend(camAbsZ + probeOffsets[i], this.tmpScanBiome).oceanFactor;
      if (f > maxOceanFactor) maxOceanFactor = f;
    }

    if (maxOceanFactor < 0.02) {
      this.oceanMesh.visible = false;
      return;
    }

    this.oceanMesh.visible = true;
    this.oceanMat.uniforms.uWaterOpacity.value = 1.0;

    const anchorAbsX = Math.round(camAbsX / OCEAN_SNAP_M) * OCEAN_SNAP_M;
    const anchorAbsZ = Math.round(camAbsZ / OCEAN_SNAP_M) * OCEAN_SNAP_M;

    if (anchorAbsX !== this.oceanAnchorAbsX || anchorAbsZ !== this.oceanAnchorAbsZ) {
      this.oceanAnchorAbsX = anchorAbsX;
      this.oceanAnchorAbsZ = anchorAbsZ;
      this.rebuildOceanTerrainAttributes(anchorAbsX, anchorAbsZ);
    }

    this.oceanMesh.position.set(
      this.oceanAnchorAbsX - worldOffset.x,
      0,
      this.oceanAnchorAbsZ - worldOffset.z
    );
  }

  private rebuildOceanTerrainAttributes(anchorAbsX: number, anchorAbsZ: number): void {
    const offsets = this.oceanLocalOffsetsXZ;
    const radials = this.oceanRadialNorm;
    const deltas = this.oceanTerrainDeltas;
    const meta = this.oceanWaterMeta;
    const hs = this.tmpHeightSlope;

    for (let vi = 0; vi < OCEAN_VERTEX_COUNT; vi++) {
      const absX = anchorAbsX + offsets[vi * 2];
      const absZ = anchorAbsZ + offsets[vi * 2 + 1];
      const rNorm = radials[vi];
      const m4 = vi * 4;

      const biome = getBiomeBlend(absZ, this.tmpBiome);
      const oceanPresence = biome.oceanFactor;

      if (oceanPresence < 0.02) {
        deltas[vi] = 24.0;
        meta[m4] = 0.0;
        meta[m4 + 1] = 0.0;
        meta[m4 + 2] = 0.0;
        meta[m4 + 3] = rNorm;
        continue;
      }

      const prox = getRoadSignedDistance(absX, absZ, this.tmpProx);
      const sp = prox.roadSample;

      // Clip cleanly underneath non-bridge paved highway deck
      if (prox.outsideAsphaltDist <= 0.5 && !sp.isBridge) {
        deltas[vi] = Math.max(1.5, prox.roadY - COASTAL_OCEAN_Y);
        meta[m4] = 0.0;
        meta[m4 + 1] = oceanPresence;
        meta[m4 + 2] = 1.0;
        meta[m4 + 3] = rNorm;
        continue;
      }

      // Fast analytic bounds in pure coastal biome far offshore / far inland
      if (biome.coastal > 0.92 && sp.bridgeGorgeDepth < 0.05) {
        if (prox.signedLateral > 210.0) {
          deltas[vi] = -24.0;
          meta[m4] = 0.04;
          meta[m4 + 1] = oceanPresence;
          meta[m4 + 2] = 0.0;
          meta[m4 + 3] = rNorm;
          continue;
        }
        if (prox.signedLateral < -115.0) {
          deltas[vi] = 24.0;
          meta[m4] = 0.35;
          meta[m4 + 1] = oceanPresence;
          meta[m4 + 2] = 0.0;
          meta[m4 + 3] = rNorm;
          continue;
        }
      }

      // Sample WorldQuery.getTerrainHeight through fine (2m) near-camera or coarse (12m) horizon cache
      if (rNorm < 0.42) {
        this.fineTerrainCache.sampleBilinear(absX, absZ, hs);
      } else {
        this.farTerrainCache.sampleBilinear(absX, absZ, hs);
      }

      deltas[vi] = hs[0] - COASTAL_OCEAN_Y;
      meta[m4] = hs[1];
      meta[m4 + 1] = oceanPresence;
      meta[m4 + 2] = 0.0;
      meta[m4 + 3] = rNorm;
    }

    this.oceanDeltaAttr.needsUpdate = true;
    this.oceanMetaAttr.needsUpdate = true;
  }

  private updateBridgeRivers(camAbsZ: number, worldOffset: THREE.Vector3): void {
    const minAbsZ = camAbsZ - RIVER_SCAN_AHEAD_M;
    const maxAbsZ = camAbsZ + RIVER_SCAN_BEHIND_M;
    const zones = this.tmpBridgeZones;
    zones.length = 0;

    const scanStart = Math.floor(minAbsZ / RIVER_SCAN_STEP_M) * RIVER_SCAN_STEP_M;
    let inZone = false;
    let bestDepth = 0;
    let bestZ = 0;

    const flushZone = (coarseBestZ: number): void => {
      // Refine peak bridge center to 4m precision
      let peakZ = coarseBestZ;
      let peakDepth = 0;
      for (let rz = coarseBestZ - 16; rz <= coarseBestZ + 16; rz += 4) {
        const sp = getRoadSampleAtZ(rz, this.tmpRoad);
        if (sp.bridgeGorgeDepth > peakDepth) {
          peakDepth = sp.bridgeGorgeDepth;
          peakZ = rz;
        }
      }
      const peak = getRoadSampleAtZ(peakZ, this.tmpRoad);
      if (peak.bridgeGorgeDepth > 0.35) {
        zones.push({
          centerAbsZ: peakZ,
          centerAbsX: peak.pos.x,
          riverY: peak.pos.y - 16.8 * peak.bridgeGorgeDepth,
          flowDirX: peak.right.x,
          flowDirZ: peak.right.z,
        });
      }
    };

    for (let z = scanStart; z <= maxAbsZ; z += RIVER_SCAN_STEP_M) {
      const sp = getRoadSampleAtZ(z, this.tmpRoad);
      if (sp.isBridge && sp.bridgeGorgeDepth > 0.42) {
        if (!inZone || sp.bridgeGorgeDepth > bestDepth) {
          inZone = true;
          bestDepth = sp.bridgeGorgeDepth;
          bestZ = z;
        }
      } else if (inZone) {
        flushZone(bestZ);
        inZone = false;
        bestDepth = 0;
      }
    }
    if (inZone) {
      flushZone(bestZ);
    }

    let riverKey = '';
    const activeCount = Math.min(zones.length, MAX_POOLED_RIVERS);
    for (let i = 0; i < activeCount; i++) {
      riverKey += `${Math.round(zones[i].centerAbsZ / 20)},`;
    }
    this.activeRiverCount = activeCount;

    if (riverKey !== this.lastRiverKey) {
      this.lastRiverKey = riverKey;
      this.rebuildBridgeRiverMeshes(zones, activeCount);
    }

    for (let i = 0; i < MAX_POOLED_RIVERS; i++) {
      const mesh = this.riverMeshes[i];
      if (i < activeCount) {
        const anchor = this.riverAnchors[i];
        mesh.position.set(anchor.absX - worldOffset.x, 0, anchor.absZ - worldOffset.z);
        mesh.visible = true;
      } else {
        mesh.visible = false;
      }
    }
  }

  private rebuildBridgeRiverMeshes(zones: ActiveBridgeZone[], activeCount: number): void {
    const cols = RIVER_SEGS_W + 1;
    const rows = RIVER_SEGS_L + 1;

    for (let i = 0; i < MAX_POOLED_RIVERS; i++) {
      if (i >= activeCount) continue;

      const z = zones[i];
      const geo = this.riverGeos[i];
      const posAttr = geo.getAttribute('position') as THREE.BufferAttribute;
      const deltaAttr = geo.getAttribute('aTerrainDelta') as THREE.BufferAttribute;
      const metaAttr = geo.getAttribute('aWaterMeta') as THREE.BufferAttribute;

      const posArr = posAttr.array as Float32Array;
      const deltaArr = deltaAttr.array as Float32Array;
      const metaArr = metaAttr.array as Float32Array;

      const fLen = Math.hypot(z.flowDirX, z.flowDirZ) || 1.0;
      const fxDir = z.flowDirX / fLen;
      const fzDir = z.flowDirZ / fLen;

      for (let r = 0; r < rows; r++) {
        const dz = ((r / RIVER_SEGS_L) * 2 - 1) * RIVER_HALF_SPAN_L;
        for (let c = 0; c < cols; c++) {
          const dx = ((c / RIVER_SEGS_W) * 2 - 1) * RIVER_HALF_SPAN_W;
          const vi = r * cols + c;
          const absX = z.centerAbsX + fxDir * dx - fzDir * dz;
          const absZ = z.centerAbsZ + fzDir * dx + fxDir * dz;
          const ts = getTerrainHeight(absX, absZ, this.tmpTerrain);

          posArr[vi * 3] = absX - z.centerAbsX;
          posArr[vi * 3 + 1] = z.riverY;
          posArr[vi * 3 + 2] = absZ - z.centerAbsZ;

          deltaArr[vi] = ts.height - z.riverY;

          const m4 = vi * 4;
          metaArr[m4] = ts.slope;
          metaArr[m4 + 1] = 1.0;
          metaArr[m4 + 2] = 0.0;
          metaArr[m4 + 3] = 0.0;
        }
      }

      posAttr.needsUpdate = true;
      deltaAttr.needsUpdate = true;
      metaAttr.needsUpdate = true;
      geo.computeBoundingSphere();

      (this.riverMats[i].uniforms.uFlowDir.value as THREE.Vector2).set(fxDir, fzDir);
      this.riverAnchors[i].absX = z.centerAbsX;
      this.riverAnchors[i].absZ = z.centerAbsZ;
    }
  }

  private updateRainPuddles(camAbsZ: number, worldOffset: THREE.Vector3): void {
    const wetness = WorldEnvironmentState.uniforms.uWetness.value;
    if (wetness <= 0.22) {
      this.puddleMesh.visible = false;
      return;
    }

    const camU = -camAbsZ;
    const startU = Math.floor((camU - PUDDLE_BEHIND_M) / PUDDLE_STATION_STEP_M) * PUDDLE_STATION_STEP_M;
    const endU = startU + PUDDLE_AHEAD_M + PUDDLE_BEHIND_M;

    // Hide cleanly when entire local corridor is deep inside a dry tunnel
    const midSample = getRoadSampleAtZ(-(startU + (endU - startU) * 0.5), this.tmpRoad);
    if (
      midSample.tunnelBlend > 0.96 &&
      getRoadSampleAtZ(-startU, this.tmpRoad).tunnelBlend > 0.96 &&
      getRoadSampleAtZ(-endU, this.tmpRoad).tunnelBlend > 0.96
    ) {
      this.puddleMesh.visible = false;
      return;
    }

    if (startU !== this.lastPuddleStartU) {
      this.lastPuddleStartU = startU;
      this.rebuildRainPuddleMesh(startU);
    }

    this.puddleMat.uniforms.uWaterOpacity.value = THREE.MathUtils.smoothstep(wetness, 0.22, 0.42);
    this.puddleMesh.position.set(
      this.puddleAnchorAbsX - worldOffset.x,
      this.puddleAnchorAbsY - worldOffset.y,
      this.puddleAnchorAbsZ - worldOffset.z
    );
    this.puddleMesh.visible = true;
  }

  private rebuildRainPuddleMesh(startU: number): void {
    for (let s = 0; s <= PUDDLE_TOTAL_STATIONS; s++) {
      const u = startU + s * PUDDLE_STATION_STEP_M;
      getRoadSampleAtZ(-u, this.puddleStationSamples[s]);
    }

    const anchor = this.puddleStationSamples[0].pos;
    this.puddleAnchorAbsX = anchor.x;
    this.puddleAnchorAbsY = anchor.y;
    this.puddleAnchorAbsZ = anchor.z;

    const posArr = this.puddlePositions;
    const fadeArr = this.puddleFadeAttrData;
    const metaArr = this.puddleMetaData;

    const totalLenM = PUDDLE_TOTAL_STATIONS * PUDDLE_STATION_STEP_M;
    const endFadeLen = 16.0;
    const normalClearance = 0.005;

    for (let r = 0; r < PUDDLE_ROWS; r++) {
      const stationIdx = Math.min(
        PUDDLE_TOTAL_STATIONS - 1,
        Math.floor(r / PUDDLE_SUBDIVISIONS)
      );
      const subFrac = (r - stationIdx * PUDDLE_SUBDIVISIONS) / PUDDLE_SUBDIVISIONS;
      const s0 = this.puddleStationSamples[stationIdx];
      const s1 = this.puddleStationSamples[stationIdx + 1];

      // Piecewise-linear match to HighwayRoadSystem's 5m road stations eliminates Z-fighting on crests & sags
      const cx = s0.pos.x + (s1.pos.x - s0.pos.x) * subFrac;
      const cy = s0.pos.y + (s1.pos.y - s0.pos.y) * subFrac;
      const cz = s0.pos.z + (s1.pos.z - s0.pos.z) * subFrac;

      let rx = s0.right.x + (s1.right.x - s0.right.x) * subFrac;
      let ry = s0.right.y + (s1.right.y - s0.right.y) * subFrac;
      let rz = s0.right.z + (s1.right.z - s0.right.z) * subFrac;
      const rLen = Math.hypot(rx, ry, rz) || 1.0;
      rx /= rLen;
      ry /= rLen;
      rz /= rLen;

      let nx = s0.normal.x + (s1.normal.x - s0.normal.x) * subFrac;
      let ny = s0.normal.y + (s1.normal.y - s0.normal.y) * subFrac;
      let nz = s0.normal.z + (s1.normal.z - s0.normal.z) * subFrac;
      const nLen = Math.hypot(nx, ny, nz) || 1.0;
      nx /= nLen;
      ny /= nLen;
      nz /= nLen;

      const halfW = s0.halfAsphaltWidth + (s1.halfAsphaltWidth - s0.halfAsphaltWidth) * subFrac;
      const usableHalfW = Math.max(2.0, halfW - 0.18);
      const tunnelBlend = s0.tunnelBlend + (s1.tunnelBlend - s0.tunnelBlend) * subFrac;
      const tunnelVis = clamp01(1.0 - tunnelBlend * 1.15);

      const distAlong = (r / (PUDDLE_ROWS - 1)) * totalLenM;
      const longFade =
        THREE.MathUtils.smoothstep(distAlong, 0.0, endFadeLen) *
        THREE.MathUtils.smoothstep(totalLenM - distAlong, 0.0, endFadeLen);

      const slopeNx = nx / Math.max(0.25, ny);
      const slopeNz = nz / Math.max(0.25, ny);

      for (let c = 0; c < PUDDLE_COLS; c++) {
        const uLat = (c / (PUDDLE_COLS - 1)) * 2.0 - 1.0;
        const signedLat = uLat * usableHalfW;
        const edgeDist = usableHalfW - Math.abs(signedLat);
        const latFade = THREE.MathUtils.smoothstep(edgeDist, 0.0, 0.85);

        const vi = r * PUDDLE_COLS + c;
        posArr[vi * 3] = cx + rx * signedLat + nx * normalClearance - anchor.x;
        posArr[vi * 3 + 1] = cy + ry * signedLat + ny * normalClearance - anchor.y;
        posArr[vi * 3 + 2] = cz + rz * signedLat + nz * normalClearance - anchor.z;

        fadeArr[vi] = longFade * latFade;

        const m4 = vi * 4;
        metaArr[m4] = slopeNx;
        metaArr[m4 + 1] = tunnelVis;
        metaArr[m4 + 2] = signedLat;
        metaArr[m4 + 3] = slopeNz;
      }
    }

    this.puddlePosAttr.needsUpdate = true;
    this.puddleFadeAttr.needsUpdate = true;
    this.puddleMetaAttr.needsUpdate = true;
    this.puddleGeo.computeBoundingSphere();
  }

  public onOriginShift(shift: THREE.Vector3): void {
    if (this.oceanMesh.visible) {
      this.oceanMesh.position.sub(shift);
    }
    for (let i = 0; i < this.riverMeshes.length; i++) {
      if (this.riverMeshes[i].visible) {
        this.riverMeshes[i].position.sub(shift);
      }
    }
    if (this.puddleMesh.visible) {
      this.puddleMesh.position.sub(shift);
    }
  }

  public reset(): void {
    this.oceanAnchorAbsX = Number.NaN;
    this.oceanAnchorAbsZ = Number.NaN;
    this.lastRiverKey = '';
    this.lastPuddleStartU = Number.NaN;
    this.activeRiverCount = 0;

    this.oceanMesh.visible = false;
    for (let i = 0; i < this.riverMeshes.length; i++) {
      this.riverMeshes[i].visible = false;
    }
    this.puddleMesh.visible = false;

    this.fineTerrainCache.clear();
    this.farTerrainCache.clear();
  }

  public getStats(): PhysicalWaterStats {
    const oceanActive = this.oceanMesh.visible;
    const puddleActive = this.puddleMesh.visible;
    const drawCalls = (oceanActive ? 1 : 0) + this.activeRiverCount + (puddleActive ? 1 : 0);
    return {
      oceanActive,
      riverCount: this.activeRiverCount,
      puddleActive,
      drawCalls,
    };
  }

  public dispose(): void {
    this.reset();
    this.container.removeFromParent();

    this.oceanGeo.dispose();
    this.oceanMat.dispose();

    for (let i = 0; i < this.riverGeos.length; i++) {
      this.riverGeos[i].dispose();
      this.riverMats[i].dispose();
    }

    this.puddleGeo.dispose();
    this.puddleMat.dispose();

    this.textures.dispose();
  }
}
