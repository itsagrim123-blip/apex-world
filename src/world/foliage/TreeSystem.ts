import * as THREE from 'three';
import { LOOK_SPEC, PERF_BUDGET, normalizeMaterialTextureSpaces } from '../../core/PerfAndLookSpec';
import type { GraphicsPreset } from '../../types/sim';
import { BlenderAssetRegistry } from '../../engine/assets/BlenderAssetRegistry';
import { WorldEnvironmentState } from '../WorldEnvironmentState';
import {
  COASTAL_OCEAN_Y,
  getBiomeBlend,
  getRoadSampleAtZ,
  getTerrainHeight,
  type BiomeWeights,
  type TerrainSample,
  type WorldRoadSample,
} from '../WorldQuery';
import {
  applyTreeWindMaterialShader,
  createTreeLibrary,
  smoothSphericalCanopyNormals,
  type TreeLibrarySet,
  type TreeSpeciesId,
} from './TreeLibrary';

const BAND_LENGTH_M = 160;
const DISPOSE_BEHIND_M = 280;
const LOD_PROXY_DIST_M = 95;
const FRUSTUM_DOT_MIN = 0.34;
const MAX_INSTANCES_PER_SPECIES = 400;
const MAX_SHADOW_PROXIES_PER_SPECIES = 128;

const SPECIES_IDS: readonly TreeSpeciesId[] = [
  'alpine_fir',
  'coastal_cypress',
  'valley_oak',
  'fan_palm',
  'desert_saguaro',
  'desert_juniper',
  'urban_maple',
  'coastal_shrub',
];

interface PlacedTreeRecord {
  species: TreeSpeciesId;
  absX: number;
  y: number;
  absZ: number;
  rx: number;
  ry: number;
  rz: number;
  scale: number;
  tintR: number;
  tintG: number;
  tintB: number;
}

interface TreeBandCache {
  bandIdx: number;
  minAbsZ: number;
  trees: PlacedTreeRecord[];
}

interface SpeciesPool {
  boundingRadius: number;
  trunkMesh: THREE.InstancedMesh;
  canopyMesh: THREE.InstancedMesh | null;
  proxyTrunkMesh: THREE.InstancedMesh;
  proxyCanopyMesh: THREE.InstancedMesh | null;
  shadowTrunkMesh: THREE.InstancedMesh;
  lodCount: number;
  proxyCount: number;
  shadowCount: number;
}

function hash2(ix: number, iz: number, seed: number): number {
  let h = (Math.imul(ix, 374761393) + Math.imul(iz, 668265263) + Math.imul(seed, 1442695041)) | 0;
  h = Math.imul(h ^ (h >>> 13), 1274126177);
  return ((h ^ (h >>> 16)) >>> 0) / 4294967295;
}

function noise2D(x: number, z: number, seed: number): number {
  const ix = Math.floor(x);
  const iz = Math.floor(z);
  const fx = x - ix;
  const fz = z - iz;
  const ux = fx * fx * (3 - 2 * fx);
  const uz = fz * fz * (3 - 2 * fz);
  const a = hash2(ix, iz, seed);
  const b = hash2(ix + 1, iz, seed);
  const c = hash2(ix, iz + 1, seed);
  const d = hash2(ix + 1, iz + 1, seed);
  return a + (b - a) * ux + (c - a) * uz + (a - b - c + d) * ux * uz;
}

function groveFbm(x: number, z: number): number {
  return (
    noise2D(x * 0.018, z * 0.018, 29) * 0.62 +
    noise2D(x * 0.052, z * 0.052, 71) * 0.38
  );
}

const tmpBiome: BiomeWeights = {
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

const tmpTerrain: TerrainSample = {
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

const tmpRoad: WorldRoadSample = {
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

const tmpRoadPortalCheck: WorldRoadSample = {
  ...tmpRoad,
  pos: new THREE.Vector3(),
  tangent: new THREE.Vector3(0, 0, -1),
  right: new THREE.Vector3(1, 0, 0),
  normal: new THREE.Vector3(0, 1, 0),
};

export class TreeSystem {
  public readonly container = new THREE.Group();
  private readonly library: TreeLibrarySet;
  private readonly pools = new Map<TreeSpeciesId, SpeciesPool>();
  private readonly bands = new Map<number, TreeBandCache>();
  private readonly shadowProxyMat: THREE.MeshBasicMaterial;

  private lastMinBand = Number.NaN;
  private lastMaxBand = Number.NaN;
  private lastQuality: GraphicsPreset | null = null;
  private lastMobileMode = false;
  private lastCamX = Number.NaN;
  private lastCamY = Number.NaN;
  private lastCamZ = Number.NaN;
  private lastFwdX = 0;
  private lastFwdZ = -1;
  private forceRebuild = true;
  private totalActiveTrees = 0;

  private readonly tmpMat4 = new THREE.Matrix4();
  private readonly tmpQuat = new THREE.Quaternion();
  private readonly tmpEuler = new THREE.Euler();
  private readonly tmpPos = new THREE.Vector3();
  private readonly tmpScale = new THREE.Vector3();
  private readonly tmpColor = new THREE.Color();
  private readonly renderCamFwd = new THREE.Vector3(0, 0, -1);
  private hasRenderCamFwd = false;
  private capturedCamThisFrame = false;
  private mobileMode = false;

  private readonly captureCamCallback = (
    _renderer: THREE.WebGLRenderer,
    _scene: THREE.Scene,
    camera: THREE.Camera
  ): void => {
    if (this.capturedCamThisFrame) return;
    camera.getWorldDirection(this.renderCamFwd);
    this.hasRenderCamFwd = true;
    this.capturedCamThisFrame = true;
  };

  public setMobileMode(mobile: boolean): void {
    if (this.mobileMode === mobile) return;
    this.mobileMode = mobile;
    this.forceRebuild = true;
    for (const pool of this.pools.values()) {
      if (pool.canopyMesh) pool.canopyMesh.castShadow = false;
      if (pool.proxyCanopyMesh) pool.proxyCanopyMesh.castShadow = false;
      pool.trunkMesh.castShadow = false;
      pool.proxyTrunkMesh.castShadow = false;
      pool.shadowTrunkMesh.castShadow = !mobile;
      if (mobile) {
        pool.shadowCount = 0;
        pool.shadowTrunkMesh.count = 0;
        pool.shadowTrunkMesh.visible = false;
      }
    }
  }

  constructor() {
    this.container.name = 'TreeSystem';
    this.library = createTreeLibrary();
    this.shadowProxyMat = new THREE.MeshBasicMaterial({
      colorWrite: false,
      depthWrite: false,
    });

    const initTint = new THREE.Color(1, 1, 1);
    for (const id of SPECIES_IDS) {
      const arch = this.library.archetypes[id];

      const trunkMesh = new THREE.InstancedMesh(
        arch.trunkGeometry,
        arch.trunkMaterial,
        MAX_INSTANCES_PER_SPECIES
      );
      trunkMesh.count = 0;
      trunkMesh.visible = false;
      trunkMesh.castShadow = false;
      trunkMesh.receiveShadow = true;
      trunkMesh.frustumCulled = false;
      trunkMesh.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
      trunkMesh.onBeforeRender = this.captureCamCallback;

      let canopyMesh: THREE.InstancedMesh | null = null;
      if (arch.canopyGeometry && arch.canopyMaterial) {
        canopyMesh = new THREE.InstancedMesh(
          arch.canopyGeometry,
          arch.canopyMaterial,
          MAX_INSTANCES_PER_SPECIES
        );
        canopyMesh.count = 0;
        canopyMesh.visible = false;
        canopyMesh.castShadow = false;
        canopyMesh.receiveShadow = true;
        canopyMesh.frustumCulled = false;
        canopyMesh.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
        canopyMesh.setColorAt(0, initTint);
        if (canopyMesh.instanceColor) canopyMesh.instanceColor.setUsage(THREE.DynamicDrawUsage);
        canopyMesh.onBeforeRender = this.captureCamCallback;
        this.container.add(canopyMesh);
      }

      const proxyTrunkMesh = new THREE.InstancedMesh(
        arch.proxyTrunkGeometry,
        arch.trunkMaterial,
        MAX_INSTANCES_PER_SPECIES
      );
      proxyTrunkMesh.count = 0;
      proxyTrunkMesh.visible = false;
      proxyTrunkMesh.castShadow = false;
      proxyTrunkMesh.receiveShadow = false;
      proxyTrunkMesh.frustumCulled = false;
      proxyTrunkMesh.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
      proxyTrunkMesh.onBeforeRender = this.captureCamCallback;

      let proxyCanopyMesh: THREE.InstancedMesh | null = null;
      if (arch.proxyCanopyGeometry && arch.canopyMaterial) {
        proxyCanopyMesh = new THREE.InstancedMesh(
          arch.proxyCanopyGeometry,
          arch.canopyMaterial,
          MAX_INSTANCES_PER_SPECIES
        );
        proxyCanopyMesh.count = 0;
        proxyCanopyMesh.visible = false;
        proxyCanopyMesh.castShadow = false;
        proxyCanopyMesh.receiveShadow = false;
        proxyCanopyMesh.frustumCulled = false;
        proxyCanopyMesh.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
        proxyCanopyMesh.setColorAt(0, initTint);
        if (proxyCanopyMesh.instanceColor) proxyCanopyMesh.instanceColor.setUsage(THREE.DynamicDrawUsage);
        proxyCanopyMesh.onBeforeRender = this.captureCamCallback;
        this.container.add(proxyCanopyMesh);
      }

      const shadowTrunkMesh = new THREE.InstancedMesh(
        arch.proxyTrunkGeometry,
        this.shadowProxyMat,
        MAX_SHADOW_PROXIES_PER_SPECIES
      );
      shadowTrunkMesh.count = 0;
      shadowTrunkMesh.visible = false;
      shadowTrunkMesh.castShadow = true;
      shadowTrunkMesh.receiveShadow = false;
      shadowTrunkMesh.frustumCulled = false;
      shadowTrunkMesh.instanceMatrix.setUsage(THREE.DynamicDrawUsage);

      this.container.add(trunkMesh, proxyTrunkMesh, shadowTrunkMesh);
      this.pools.set(id, {
        boundingRadius: arch.boundingRadius,
        trunkMesh,
        canopyMesh,
        proxyTrunkMesh,
        proxyCanopyMesh,
        shadowTrunkMesh,
        lodCount: 0,
        proxyCount: 0,
        shadowCount: 0,
      });
    }
  }

  public update(cameraPos: THREE.Vector3, quality: GraphicsPreset = 'high'): void {
    this.capturedCamThisFrame = false;
    const worldOffset = WorldEnvironmentState.uniforms.uWorldOffset.value;
    const camAbsZ = cameraPos.z + worldOffset.z;

    const budget = this.mobileMode ? PERF_BUDGET.mobile : PERF_BUDGET.desktop;
    const maxDistM = budget.treeMaxDistanceM;
    const shadowMaxDistM = budget.treeShadowMaxDistanceM;
    const nearSafetyM = Math.max(32, shadowMaxDistM);

    const minBand = Math.floor((camAbsZ - maxDistM - 20) / BAND_LENGTH_M);
    const maxBand = Math.floor((camAbsZ + maxDistM + 20) / BAND_LENGTH_M);

    const bandsShifted = minBand !== this.lastMinBand || maxBand !== this.lastMaxBand;
    if (bandsShifted) {
      for (const idx of this.bands.keys()) {
        const distBehind = idx * BAND_LENGTH_M - camAbsZ;
        if (distBehind > DISPOSE_BEHIND_M || idx < minBand - 2) {
          this.bands.delete(idx);
        }
      }
    }

    let fwdX = 0;
    let fwdZ = -1;
    if (this.hasRenderCamFwd) {
      fwdX = this.renderCamFwd.x;
      fwdZ = this.renderCamFwd.z;
    } else {
      const spFwd = getRoadSampleAtZ(camAbsZ, tmpRoad);
      fwdX = spFwd.tangent.x;
      fwdZ = spFwd.tangent.z;
    }
    const fwdLen = Math.hypot(fwdX, fwdZ);
    if (fwdLen > 1e-4) {
      fwdX /= fwdLen;
      fwdZ /= fwdLen;
    } else {
      fwdX = 0;
      fwdZ = -1;
    }

    const camDx = cameraPos.x - this.lastCamX;
    const camDy = cameraPos.y - this.lastCamY;
    const camDz = cameraPos.z - this.lastCamZ;
    const camMovedSq = camDx * camDx + camDy * camDy + camDz * camDz;
    const camDirDot = fwdX * this.lastFwdX + fwdZ * this.lastFwdZ;

    if (
      !this.forceRebuild &&
      !bandsShifted &&
      quality === this.lastQuality &&
      this.mobileMode === this.lastMobileMode &&
      camMovedSq < 0.64 &&
      camDirDot > 0.9994
    ) {
      return;
    }

    this.forceRebuild = false;
    this.lastMinBand = minBand;
    this.lastMaxBand = maxBand;
    this.lastQuality = quality;
    this.lastMobileMode = this.mobileMode;
    this.lastCamX = cameraPos.x;
    this.lastCamY = cameraPos.y;
    this.lastCamZ = cameraPos.z;
    this.lastFwdX = fwdX;
    this.lastFwdZ = fwdZ;

    for (let s = 0; s < SPECIES_IDS.length; s++) {
      const pool = this.pools.get(SPECIES_IDS[s])!;
      pool.lodCount = 0;
      pool.proxyCount = 0;
      pool.shadowCount = 0;
    }

    const densityKeep = this.mobileMode
      ? 0.72
      : quality === 'ultra'
        ? 1.0
        : quality === 'high'
          ? 0.9
          : quality === 'balanced'
            ? 0.72
            : 0.48;

    for (let b = minBand; b <= maxBand; b++) {
      let cache = this.bands.get(b);
      if (!cache) {
        cache = this.generateBand(b);
        this.bands.set(b, cache);
      }

      const trees = cache.trees;
      for (let i = 0; i < trees.length; i++) {
        if (densityKeep < 1.0 && ((i * 2654435761) >>> 0) / 4294967295 > densityKeep) continue;

        const rec = trees[i];
        const pool = this.pools.get(rec.species)!;

        const localX = rec.absX - worldOffset.x;
        const localZ = rec.absZ - worldOffset.z;
        const dx = localX - cameraPos.x;
        const dz = localZ - cameraPos.z;
        const distSq = dx * dx + dz * dz;
        const effMaxDist = maxDistM + pool.boundingRadius;
        if (distSq > effMaxDist * effMaxDist) continue;

        const dist = Math.sqrt(distSq);
        if (dist > nearSafetyM) {
          const projFwd = dx * fwdX + dz * fwdZ;
          if (projFwd < dist * FRUSTUM_DOT_MIN - (pool.boundingRadius + 6.0)) continue;
        }

        this.tmpPos.set(localX, rec.y, localZ);
        this.tmpEuler.set(rec.rx, rec.ry, rec.rz);
        this.tmpQuat.setFromEuler(this.tmpEuler);
        this.tmpScale.set(rec.scale, rec.scale, rec.scale);
        this.tmpMat4.compose(this.tmpPos, this.tmpQuat, this.tmpScale);

        const useProxy = this.mobileMode || dist > LOD_PROXY_DIST_M;
        if (useProxy) {
          if (pool.proxyCount < MAX_INSTANCES_PER_SPECIES) {
            const idx = pool.proxyCount;
            pool.proxyTrunkMesh.setMatrixAt(idx, this.tmpMat4);
            if (pool.proxyCanopyMesh) {
              pool.proxyCanopyMesh.setMatrixAt(idx, this.tmpMat4);
              this.tmpColor.setRGB(rec.tintR, rec.tintG, rec.tintB);
              pool.proxyCanopyMesh.setColorAt(idx, this.tmpColor);
            }
            pool.proxyCount++;
          }
        } else if (pool.lodCount < MAX_INSTANCES_PER_SPECIES) {
          const idx = pool.lodCount;
          pool.trunkMesh.setMatrixAt(idx, this.tmpMat4);
          if (pool.canopyMesh) {
            pool.canopyMesh.setMatrixAt(idx, this.tmpMat4);
            this.tmpColor.setRGB(rec.tintR, rec.tintG, rec.tintB);
            pool.canopyMesh.setColorAt(idx, this.tmpColor);
          }
          pool.lodCount++;
        }

        if (!this.mobileMode && shadowMaxDistM > 0 && dist <= shadowMaxDistM) {
          if (pool.shadowCount < MAX_SHADOW_PROXIES_PER_SPECIES) {
            pool.shadowTrunkMesh.setMatrixAt(pool.shadowCount, this.tmpMat4);
            pool.shadowCount++;
          }
        }
      }
    }

    let total = 0;
    for (let s = 0; s < SPECIES_IDS.length; s++) {
      const pool = this.pools.get(SPECIES_IDS[s])!;

      pool.trunkMesh.count = pool.lodCount;
      pool.trunkMesh.visible = pool.lodCount > 0;
      if (pool.lodCount > 0) pool.trunkMesh.instanceMatrix.needsUpdate = true;
      if (pool.canopyMesh) {
        pool.canopyMesh.count = pool.lodCount;
        pool.canopyMesh.visible = pool.lodCount > 0;
        if (pool.lodCount > 0) {
          pool.canopyMesh.instanceMatrix.needsUpdate = true;
          if (pool.canopyMesh.instanceColor) pool.canopyMesh.instanceColor.needsUpdate = true;
        }
      }

      pool.proxyTrunkMesh.count = pool.proxyCount;
      pool.proxyTrunkMesh.visible = pool.proxyCount > 0;
      if (pool.proxyCount > 0) pool.proxyTrunkMesh.instanceMatrix.needsUpdate = true;
      if (pool.proxyCanopyMesh) {
        pool.proxyCanopyMesh.count = pool.proxyCount;
        pool.proxyCanopyMesh.visible = pool.proxyCount > 0;
        if (pool.proxyCount > 0) {
          pool.proxyCanopyMesh.instanceMatrix.needsUpdate = true;
          if (pool.proxyCanopyMesh.instanceColor) pool.proxyCanopyMesh.instanceColor.needsUpdate = true;
        }
      }

      pool.shadowTrunkMesh.count = pool.shadowCount;
      pool.shadowTrunkMesh.visible = !this.mobileMode && pool.shadowCount > 0;
      if (pool.shadowTrunkMesh.visible) pool.shadowTrunkMesh.instanceMatrix.needsUpdate = true;

      total += pool.lodCount + pool.proxyCount;
    }
    this.totalActiveTrees = total;
  }

  private generateBand(bandIdx: number): TreeBandCache {
    const minAbsZ = bandIdx * BAND_LENGTH_M;
    const trees: PlacedTreeRecord[] = [];
    const maxTreesPerBand = 165;

    // 1. Urban Boulevard Maple rows in Metropolis (clean architectural spacing along verges)
    for (let dz = 10; dz < BAND_LENGTH_M; dz += 26) {
      const absZ = minAbsZ + dz;
      const w = getBiomeBlend(absZ, tmpBiome);
      if (w.metropolis < 0.35) continue;

      const sp = getRoadSampleAtZ(absZ, tmpRoad);
      if (sp.isTunnel || sp.isBridge) continue;
      if (
        getRoadSampleAtZ(absZ + 40, tmpRoadPortalCheck).isTunnel ||
        getRoadSampleAtZ(absZ - 40, tmpRoadPortalCheck).isTunnel
      ) {
        continue;
      }

      for (const side of [-1, 1]) {
        const lat = side * (sp.halfAsphaltWidth + sp.shoulderWidth + 4.4);
        const absX = sp.pos.x + sp.right.x * lat;
        const ts = getTerrainHeight(absX, absZ, tmpTerrain);
        if (
          ts.onRoad ||
          ts.outsideAsphaltDist < 3.6 ||
          ts.slope > 0.35 ||
          ts.height < COASTAL_OCEAN_Y + 1.8
        ) {
          continue;
        }
        const r = hash2(bandIdx * 31 + Math.round(dz), side + 5, 811);
        trees.push({
          species: 'urban_maple',
          absX,
          y: ts.height - 0.15,
          absZ,
          rx: (r - 0.5) * 0.05,
          ry: r * Math.PI * 2,
          rz: (r - 0.5) * 0.05,
          scale: 0.85 + r * 0.3,
          tintR: 0.86 + r * 0.12,
          tintG: 0.88 + r * 0.11,
          tintB: 0.84 + r * 0.1,
        });
      }
    }

    // 2. Organic Noise-Clustered Natural Groves (Coastal, Alpine, Desert, Metropolis parks)
    const candidateCount = 280;
    for (let c = 0; c < candidateCount; c++) {
      if (trees.length >= maxTreesPerBand) break;

      const r1 = hash2(bandIdx, c, 103);
      const r2 = hash2(bandIdx, c, 211);
      const r3 = hash2(bandIdx, c, 307);
      const r4 = hash2(bandIdx, c, 409);
      const r5 = hash2(bandIdx, c, 503);

      const absZ = minAbsZ + r1 * BAND_LENGTH_M;
      const sp = getRoadSampleAtZ(absZ, tmpRoad);
      if (sp.isTunnel) continue;
      if (
        getRoadSampleAtZ(absZ + 42, tmpRoadPortalCheck).isTunnel ||
        getRoadSampleAtZ(absZ - 42, tmpRoadPortalCheck).isTunnel
      ) {
        continue;
      }

      const side = (c & 1) === 0 ? -1 : 1;
      const outDist = 5.5 + Math.pow(r2, 1.35) * 185.0;
      const lat = side * (sp.halfAsphaltWidth + sp.shoulderWidth + outDist);
      const absX = sp.pos.x + sp.right.x * lat;

      // Grove cluster mask (prevents uniform scattering)
      const cluster = groveFbm(absX, absZ);
      const w = getBiomeBlend(absZ, tmpBiome);

      // Metropolis has sparse background trees beyond boulevard; Desert is open scrubland
      const biomeTreeProb =
        w.alpine * 0.86 + w.coastal * 0.62 + w.desert * 0.34 + w.metropolis * 0.14;
      if (r3 > cluster * biomeTreeProb * 1.35) continue;

      const ts = getTerrainHeight(absX, absZ, tmpTerrain);
      if (
        ts.onRoad ||
        ts.outsideAsphaltDist < 4.4 ||
        ts.slope > 0.52 ||
        ts.isTunnel ||
        ts.height < COASTAL_OCEAN_Y + 1.8
      ) {
        continue;
      }
      if (ts.isBridge && Math.abs(lat) < 28.0) continue;
      if (ts.isBridge && ts.height < sp.pos.y - 14.5) continue;

      // Pick authentic biome species
      let species: TreeSpeciesId;
      if (w.alpine >= w.coastal && w.alpine >= w.desert && w.alpine >= w.metropolis) {
        species = r4 < 0.84 || ts.height > 24 ? 'alpine_fir' : 'valley_oak';
      } else if (w.coastal >= w.desert && w.coastal >= w.metropolis) {
        if (side === 1 && outDist < 28 && r4 < 0.72) {
          species = 'fan_palm';
        } else if (outDist < 26 && r4 < 0.52) {
          species = 'fan_palm';
        } else if (r4 < 0.72) {
          species = 'coastal_cypress';
        } else if (r4 < 0.88) {
          species = 'coastal_shrub';
        } else {
          species = 'valley_oak';
        }
      } else if (w.desert >= w.metropolis) {
        species = r4 < 0.58 ? 'desert_saguaro' : 'desert_juniper';
      } else {
        species = r4 < 0.65 ? 'urban_maple' : 'valley_oak';
      }

      // Coastal palms only on gentler bluffs; cypress loves coastal cliffs
      if (species === 'fan_palm' && ts.slope > 0.36) species = 'coastal_cypress';

      // Randomized scale (0.75..1.45), yaw, ±5 deg natural lean
      const maxLeanRad = THREE.MathUtils.degToRad(5.0);
      const scale = 0.75 + r5 * 0.7;
      const rx = (r2 - 0.5) * 2 * maxLeanRad;
      const rz = (r4 - 0.5) * 2 * maxLeanRad;
      const ry = r3 * Math.PI * 2;

      const tintVar = 0.82 + r5 * 0.18;
      trees.push({
        species,
        absX,
        y: ts.height - 0.15,
        absZ,
        rx,
        ry,
        rz,
        scale,
        tintR: tintVar * (0.94 + r1 * 0.06),
        tintG: tintVar * (0.95 + r2 * 0.05),
        tintB: tintVar * (0.9 + r4 * 0.06),
      });
    }

    return { bandIdx, minAbsZ, trees };
  }

  private shiftMatrixPool(mesh: THREE.InstancedMesh, count: number, shift: THREE.Vector3): void {
    if (count <= 0) return;
    const arr = mesh.instanceMatrix.array as Float32Array;
    for (let i = 0; i < count; i++) {
      const off = i * 16;
      arr[off + 12] -= shift.x;
      arr[off + 13] -= shift.y;
      arr[off + 14] -= shift.z;
    }
    mesh.instanceMatrix.needsUpdate = true;
  }

  public onOriginShift(shift: THREE.Vector3): void {
    if (!Number.isNaN(this.lastCamX)) {
      this.lastCamX -= shift.x;
      this.lastCamY -= shift.y;
      this.lastCamZ -= shift.z;
    }
    for (const id of SPECIES_IDS) {
      const pool = this.pools.get(id)!;
      this.shiftMatrixPool(pool.trunkMesh, pool.lodCount, shift);
      if (pool.canopyMesh) this.shiftMatrixPool(pool.canopyMesh, pool.lodCount, shift);
      this.shiftMatrixPool(pool.proxyTrunkMesh, pool.proxyCount, shift);
      if (pool.proxyCanopyMesh) this.shiftMatrixPool(pool.proxyCanopyMesh, pool.proxyCount, shift);
      this.shiftMatrixPool(pool.shadowTrunkMesh, pool.shadowCount, shift);
    }
  }

  public reset(): void {
    this.bands.clear();
    this.forceRebuild = true;
    this.lastMinBand = Number.NaN;
    this.lastMaxBand = Number.NaN;
    this.lastCamX = Number.NaN;
    for (const id of SPECIES_IDS) {
      const pool = this.pools.get(id)!;
      pool.lodCount = 0;
      pool.proxyCount = 0;
      pool.shadowCount = 0;
      pool.trunkMesh.count = 0;
      pool.trunkMesh.visible = false;
      if (pool.canopyMesh) {
        pool.canopyMesh.count = 0;
        pool.canopyMesh.visible = false;
      }
      pool.proxyTrunkMesh.count = 0;
      pool.proxyTrunkMesh.visible = false;
      if (pool.proxyCanopyMesh) {
        pool.proxyCanopyMesh.count = 0;
        pool.proxyCanopyMesh.visible = false;
      }
      pool.shadowTrunkMesh.count = 0;
      pool.shadowTrunkMesh.visible = false;
    }
    this.totalActiveTrees = 0;
  }

  public getStats(): {
    treeInstances: number;
    drawCalls: number;
    cachedBands: number;
  } {
    let dc = 0;
    for (const id of SPECIES_IDS) {
      const pool = this.pools.get(id)!;
      if (pool.lodCount > 0) {
        dc += pool.canopyMesh ? 2 : 1;
      }
      if (pool.proxyCount > 0) {
        dc += pool.proxyCanopyMesh ? 2 : 1;
      }
      if (pool.shadowTrunkMesh.visible && pool.shadowCount > 0) {
        dc += 1;
      }
    }
    return {
      treeInstances: this.totalActiveTrees,
      drawCalls: dc,
      cachedBands: this.bands.size,
    };
  }

  public upgradeWithBlenderAssets(registry: BlenderAssetRegistry): void {
    const map: Record<TreeSpeciesId, string> = {
      alpine_fir: 'tree-alpine-pine',
      coastal_cypress: 'tree-coastal-cypress',
      valley_oak: 'tree-valley-oak',
      fan_palm: 'tree-coastal-palm',
      desert_saguaro: 'tree-desert-saguaro',
      urban_maple: 'tree-urban-maple',
      desert_juniper: 'flora-desert-juniper',
      coastal_shrub: 'flora-coastal-shrub',
    };

    const addWindAttributes = (geo: THREE.BufferGeometry, heightM: number, isCanopy: boolean) => {
      const pos = geo.getAttribute('position');
      if (!pos) return;
      const mask = new Float32Array(pos.count);
      const phase = new Float32Array(pos.count);
      const invH = 1 / Math.max(0.5, heightM);
      for (let i = 0; i < pos.count; i++) {
        const y = pos.getY(i);
        const t = THREE.MathUtils.clamp(y * invH, 0, 1);
        mask[i] = isCanopy ? 0.35 + 0.65 * t : t * t * 0.65;
        phase[i] = ((pos.getX(i) * 1.7 + pos.getZ(i) * 2.3) % 1 + 1) % 1;
      }
      geo.setAttribute('aCanopyMask', new THREE.BufferAttribute(mask, 1));
      geo.setAttribute('aLeafPhase', new THREE.BufferAttribute(phase, 1));
    };

    for (const species of SPECIES_IDS) {
      const assetName = map[species];
      const pool = this.pools.get(species);
      const entry = registry.getEntry(assetName);
      if (!pool || !entry) continue;

      const h = entry.dimensionsMeters.height || 8.0;
      const sway = species === 'fan_palm' ? 0.45 : species === 'desert_saguaro' ? 0.04 : 0.28;
      const flutter = species === 'fan_palm' ? 0.22 : 0.14;

      if (species === 'urban_maple') {
        const trunkMulti = registry.extractMultiMaterialMerged(assetName, /Canopy_Foliage/i);
        if (trunkMulti) {
          addWindAttributes(trunkMulti.geometry, h, false);
          let barkMat: THREE.Material | null = null;
          for (const m of trunkMulti.materials) {
            normalizeMaterialTextureSpaces(m);
            if ((m as THREE.MeshStandardMaterial).isMeshStandardMaterial) {
              applyTreeWindMaterialShader(m as THREE.MeshStandardMaterial, sway, 0.0, false);
            }
            if (!barkMat && /bark/i.test(m.name)) barkMat = m;
          }
          pool.trunkMesh.geometry.dispose();
          pool.trunkMesh.geometry = trunkMulti.geometry;
          pool.trunkMesh.material = trunkMulti.materials;
          pool.proxyTrunkMesh.material = barkMat ?? trunkMulti.materials[0];
        }
      } else {
        const trunkPart = registry.extractPart(assetName, /^(Trunk_Bark|Cactus_Body)$/i);
        if (trunkPart) {
          addWindAttributes(trunkPart.geometry, h, false);
          normalizeMaterialTextureSpaces(trunkPart.material);
          if ((trunkPart.material as THREE.MeshStandardMaterial).isMeshStandardMaterial) {
            applyTreeWindMaterialShader(trunkPart.material as THREE.MeshStandardMaterial, sway, 0.0, false);
          }
          pool.trunkMesh.geometry.dispose();
          pool.trunkMesh.geometry = trunkPart.geometry;
          pool.trunkMesh.material = trunkPart.material;
          pool.proxyTrunkMesh.material = trunkPart.material;
        }
      }

      if (pool.canopyMesh) {
        const canopyPart = registry.extractPart(assetName, /^Canopy_Foliage$/i);
        if (canopyPart) {
          smoothSphericalCanopyNormals(canopyPart.geometry);
          addWindAttributes(canopyPart.geometry, h, true);
          normalizeMaterialTextureSpaces(canopyPart.material);
          const mat = canopyPart.material as THREE.MeshStandardMaterial;
          if (mat.isMeshStandardMaterial) {
            mat.alphaTest = LOOK_SPEC.foliage.canopyAlphaTest;
            mat.transparent = false;
            mat.depthWrite = true;
            mat.side = THREE.DoubleSide;
            mat.color.setHex(0xedf2e6);
            applyTreeWindMaterialShader(mat, sway, flutter, true);
          }
          pool.canopyMesh.castShadow = false;
          pool.canopyMesh.geometry.dispose();
          pool.canopyMesh.geometry = canopyPart.geometry;
          pool.canopyMesh.material = canopyPart.material;
          if (pool.proxyCanopyMesh) {
            pool.proxyCanopyMesh.castShadow = false;
            pool.proxyCanopyMesh.material = canopyPart.material;
          }
        }
      }
    }

    this.forceRebuild = true;
  }

  public dispose(): void {
    this.reset();
    this.container.removeFromParent();
    for (const id of SPECIES_IDS) {
      const pool = this.pools.get(id)!;
      pool.trunkMesh.dispose();
      pool.canopyMesh?.dispose();
      pool.proxyTrunkMesh.dispose();
      pool.proxyCanopyMesh?.dispose();
      pool.shadowTrunkMesh.dispose();
    }
    this.pools.clear();
    this.shadowProxyMat.dispose();
    this.library.dispose();
  }
}
