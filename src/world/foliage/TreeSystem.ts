import * as THREE from 'three';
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
  type TreeLibrarySet,
  type TreeSpeciesId,
} from './TreeLibrary';

const BAND_LENGTH_M = 160;
const AHEAD_M = 640;
const BEHIND_M = 200;
const DISPOSE_BEHIND_M = 250;
const MAX_INSTANCES_PER_SPECIES = 650;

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
  trunkMesh: THREE.InstancedMesh;
  canopyMesh: THREE.InstancedMesh | null;
  activeCount: number;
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

  private lastBandRangeKey = '';
  private totalActiveTrees = 0;

  private readonly tmpMat4 = new THREE.Matrix4();
  private readonly tmpQuat = new THREE.Quaternion();
  private readonly tmpEuler = new THREE.Euler();
  private readonly tmpPos = new THREE.Vector3();
  private readonly tmpScale = new THREE.Vector3();
  private readonly tmpColor = new THREE.Color();
  private mobileMode = false;

  public setMobileMode(mobile: boolean): void {
    if (this.mobileMode === mobile) return;
    this.mobileMode = mobile;
    this.lastBandRangeKey = '';
    for (const pool of this.pools.values()) {
      if (pool.canopyMesh) {
        pool.canopyMesh.castShadow = !mobile;
      }
    }
  }

  constructor() {
    this.container.name = 'TreeSystem';
    this.library = createTreeLibrary();

    const initTint = new THREE.Color(1, 1, 1);
    for (const id of SPECIES_IDS) {
      const arch = this.library.archetypes[id];
      const trunkMesh = new THREE.InstancedMesh(
        arch.trunkGeometry,
        arch.trunkMaterial,
        MAX_INSTANCES_PER_SPECIES
      );
      trunkMesh.count = 0;
      trunkMesh.castShadow = true;
      trunkMesh.receiveShadow = true;
      trunkMesh.frustumCulled = false;

      let canopyMesh: THREE.InstancedMesh | null = null;
      if (arch.canopyGeometry && arch.canopyMaterial) {
        canopyMesh = new THREE.InstancedMesh(
          arch.canopyGeometry,
          arch.canopyMaterial,
          MAX_INSTANCES_PER_SPECIES
        );
        canopyMesh.count = 0;
        canopyMesh.castShadow = true;
        canopyMesh.receiveShadow = true;
        canopyMesh.frustumCulled = false;
        canopyMesh.setColorAt(0, initTint);
        if (canopyMesh.instanceColor) canopyMesh.instanceColor.setUsage(THREE.DynamicDrawUsage);
        this.container.add(canopyMesh);
      }

      this.container.add(trunkMesh);
      this.pools.set(id, { trunkMesh, canopyMesh, activeCount: 0 });
    }
  }

  public update(cameraPos: THREE.Vector3, quality: GraphicsPreset = 'high'): void {
    const worldOffset = WorldEnvironmentState.uniforms.uWorldOffset.value;
    const camAbsZ = cameraPos.z + worldOffset.z;

    const aheadScale = this.mobileMode
      ? 0.56
      : quality === 'ultra'
        ? 1.0
        : quality === 'high'
          ? 0.92
          : quality === 'balanced'
            ? 0.78
            : 0.62;
    const minBand = Math.floor((camAbsZ - AHEAD_M * aheadScale) / BAND_LENGTH_M);
    const maxBand = Math.floor((camAbsZ + (this.mobileMode ? 120 : BEHIND_M)) / BAND_LENGTH_M);

    // Dispose bands > 250m behind camera
    for (const [idx, band] of this.bands.entries()) {
      const distBehind = band.minAbsZ - camAbsZ;
      if (distBehind > DISPOSE_BEHIND_M || idx < minBand - 2) {
        this.bands.delete(idx);
      }
    }

    const rangeKey = `${minBand}|${maxBand}|${quality}`;
    if (rangeKey === this.lastBandRangeKey) return;
    this.lastBandRangeKey = rangeKey;

    for (const id of SPECIES_IDS) {
      const pool = this.pools.get(id)!;
      pool.activeCount = 0;
    }

    const densityKeep =
      quality === 'ultra' ? 1.0 : quality === 'high' ? 0.88 : quality === 'balanced' ? 0.7 : 0.45;

    for (let b = minBand; b <= maxBand; b++) {
      let cache = this.bands.get(b);
      if (!cache) {
        cache = this.generateBand(b);
        this.bands.set(b, cache);
      }

      for (let i = 0; i < cache.trees.length; i++) {
        if (densityKeep < 1.0 && ((i * 2654435761) >>> 0) / 4294967295 > densityKeep) continue;

        const rec = cache.trees[i];
        const pool = this.pools.get(rec.species)!;
        if (pool.activeCount >= MAX_INSTANCES_PER_SPECIES) continue;

        const idx = pool.activeCount;
        this.tmpPos.set(rec.absX - worldOffset.x, rec.y, rec.absZ - worldOffset.z);
        this.tmpEuler.set(rec.rx, rec.ry, rec.rz);
        this.tmpQuat.setFromEuler(this.tmpEuler);
        this.tmpScale.set(rec.scale, rec.scale, rec.scale);
        this.tmpMat4.compose(this.tmpPos, this.tmpQuat, this.tmpScale);

        pool.trunkMesh.setMatrixAt(idx, this.tmpMat4);
        if (pool.canopyMesh) {
          pool.canopyMesh.setMatrixAt(idx, this.tmpMat4);
          this.tmpColor.setRGB(rec.tintR, rec.tintG, rec.tintB);
          pool.canopyMesh.setColorAt(idx, this.tmpColor);
        }
        pool.activeCount++;
      }
    }

    let total = 0;
    for (const id of SPECIES_IDS) {
      const pool = this.pools.get(id)!;
      pool.trunkMesh.count = pool.activeCount;
      pool.trunkMesh.instanceMatrix.needsUpdate = true;
      if (pool.canopyMesh) {
        pool.canopyMesh.count = pool.activeCount;
        pool.canopyMesh.instanceMatrix.needsUpdate = true;
        if (pool.canopyMesh.instanceColor) pool.canopyMesh.instanceColor.needsUpdate = true;
      }
      total += pool.activeCount;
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
          y: ts.height - 0.08,
          absZ,
          rx: (r - 0.5) * 0.05,
          ry: r * Math.PI * 2,
          rz: (r - 0.5) * 0.05,
          scale: 0.85 + r * 0.3,
          tintR: 0.92 + r * 0.14,
          tintG: 0.94 + r * 0.12,
          tintB: 0.9 + r * 0.1,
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

      const tintVar = 0.86 + r5 * 0.24;
      trees.push({
        species,
        absX,
        y: ts.height - 0.14,
        absZ,
        rx,
        ry,
        rz,
        scale,
        tintR: tintVar * (0.96 + r1 * 0.08),
        tintG: tintVar * (0.98 + r2 * 0.06),
        tintB: tintVar * (0.92 + r4 * 0.08),
      });
    }

    return { bandIdx, minAbsZ, trees };
  }

  public onOriginShift(shift: THREE.Vector3): void {
    for (const id of SPECIES_IDS) {
      const pool = this.pools.get(id)!;
      if (pool.activeCount === 0) continue;

      const tArr = pool.trunkMesh.instanceMatrix.array as Float32Array;
      for (let i = 0; i < pool.activeCount; i++) {
        const off = i * 16;
        tArr[off + 12] -= shift.x;
        tArr[off + 13] -= shift.y;
        tArr[off + 14] -= shift.z;
      }
      pool.trunkMesh.instanceMatrix.needsUpdate = true;

      if (pool.canopyMesh) {
        const cArr = pool.canopyMesh.instanceMatrix.array as Float32Array;
        for (let i = 0; i < pool.activeCount; i++) {
          const off = i * 16;
          cArr[off + 12] -= shift.x;
          cArr[off + 13] -= shift.y;
          cArr[off + 14] -= shift.z;
        }
        pool.canopyMesh.instanceMatrix.needsUpdate = true;
      }
    }
  }

  public reset(): void {
    this.bands.clear();
    this.lastBandRangeKey = '';
    for (const id of SPECIES_IDS) {
      const pool = this.pools.get(id)!;
      pool.activeCount = 0;
      pool.trunkMesh.count = 0;
      if (pool.canopyMesh) pool.canopyMesh.count = 0;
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
      if (pool.activeCount > 0) {
        dc += pool.canopyMesh ? 2 : 1;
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
          for (const m of trunkMulti.materials) {
            if ((m as THREE.MeshStandardMaterial).isMeshStandardMaterial) {
              applyTreeWindMaterialShader(m as THREE.MeshStandardMaterial, sway, 0.0, false);
            }
          }
          pool.trunkMesh.geometry.dispose();
          pool.trunkMesh.geometry = trunkMulti.geometry;
          pool.trunkMesh.material = trunkMulti.materials;
        }
      } else {
        const trunkPart = registry.extractPart(assetName, /^(Trunk_Bark|Cactus_Body)$/i);
        if (trunkPart) {
          addWindAttributes(trunkPart.geometry, h, false);
          if ((trunkPart.material as THREE.MeshStandardMaterial).isMeshStandardMaterial) {
            applyTreeWindMaterialShader(trunkPart.material as THREE.MeshStandardMaterial, sway, 0.0, false);
          }
          pool.trunkMesh.geometry.dispose();
          pool.trunkMesh.geometry = trunkPart.geometry;
          pool.trunkMesh.material = trunkPart.material;
        }
      }

      if (pool.canopyMesh) {
        const canopyPart = registry.extractPart(assetName, /^Canopy_Foliage$/i);
        if (canopyPart) {
          addWindAttributes(canopyPart.geometry, h, true);
          const mat = canopyPart.material as THREE.MeshStandardMaterial;
          if (mat.isMeshStandardMaterial) {
            // Keep alphaTest low so downsampled mipmaps of thin pine needles / palm fronds stay lush at distance
            mat.alphaTest = 0.08;
            mat.transparent = false;
            mat.side = THREE.DoubleSide;
            mat.color.multiplyScalar(1.35);
            applyTreeWindMaterialShader(mat, sway, flutter, true);
          }
          pool.canopyMesh.geometry.dispose();
          pool.canopyMesh.geometry = canopyPart.geometry;
          pool.canopyMesh.material = canopyPart.material;
        }
      }
    }

    this.lastBandRangeKey = '';
  }

  public dispose(): void {
    this.reset();
    this.container.removeFromParent();
    for (const id of SPECIES_IDS) {
      const pool = this.pools.get(id)!;
      pool.trunkMesh.dispose();
      pool.canopyMesh?.dispose();
    }
    this.pools.clear();
    this.library.dispose();
  }
}
