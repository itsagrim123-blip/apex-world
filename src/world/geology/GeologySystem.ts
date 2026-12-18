import * as THREE from 'three';
import type { GraphicsPreset } from '../../types/sim';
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
import type { TerrainTextureSet } from '../terrain/TerrainTextures';
import type { BlenderAssetRegistry } from '../../engine/assets/BlenderAssetRegistry';
import { PERF_BUDGET, normalizeMaterialTextureSpaces } from '../../core/PerfAndLookSpec';

const BAND_LENGTH_M = 120;
const AHEAD_M = 200;
const BEHIND_M = 70;
const DISPOSE_BEHIND_M = 160;
const MAX_INSTANCES_PER_ARCHETYPE = 140;
const FAR_LOD_DIST_M = 58;
const SHADOW_CUTOFF_M = PERF_BUDGET.desktop.treeShadowMaxDistanceM;
const FRUSTUM_MIN_COS = 0.34;

type GeologyArchetypeId =
  | 'sandstone_slab'
  | 'granite_coastal'
  | 'alpine_talus'
  | 'river_cobble'
  | 'coastal_sea_stack'
  | 'mossy_log';

const ARCHETYPE_IDS: readonly GeologyArchetypeId[] = [
  'sandstone_slab',
  'granite_coastal',
  'alpine_talus',
  'river_cobble',
  'coastal_sea_stack',
  'mossy_log',
];

interface PlacedGeologyRecord {
  archetype: GeologyArchetypeId;
  absX: number;
  y: number;
  absZ: number;
  rx: number;
  ry: number;
  rz: number;
  sx: number;
  sy: number;
  sz: number;
  tintR: number;
  tintG: number;
  tintB: number;
}

interface GeologyBandCache {
  bandIdx: number;
  minAbsZ: number;
  records: PlacedGeologyRecord[];
}

function hash2(ix: number, iz: number, seed: number): number {
  let h = (Math.imul(ix, 374761393) + Math.imul(iz, 668265263) + Math.imul(seed, 1442695041)) | 0;
  h = Math.imul(h ^ (h >>> 13), 1274126177);
  return ((h ^ (h >>> 16)) >>> 0) / 4294967295;
}

function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/**
 * Generates an organic multi-octave displaced boulder geometry from a subdivided
 * `IcosahedronGeometry(1, 3)` (`detail >= 3`) with welded smooth normals and rock strata
 * so boulders have crisp geological relief with zero faceted low-poly crystal blocks.
 */
function createBoulderGeometry(
  style: 'sandstone' | 'coastal' | 'alpine' | 'river',
  seed: number,
  detail = 2
): THREE.BufferGeometry {
  const rand = mulberry32(seed);
  const raw = new THREE.IcosahedronGeometry(1, detail);
  const rawPos = raw.getAttribute('position') as THREE.BufferAttribute;

  // Weld coincident subdivided icosahedron vertices so normals smooth across every seam
  const dirs: THREE.Vector3[] = [];
  const vertMap = new Map<string, number>();
  const remapped: number[] = [];
  const tmpV = new THREE.Vector3();

  for (let i = 0; i < rawPos.count; i++) {
    tmpV.fromBufferAttribute(rawPos, i).normalize();
    const key = `${Math.round(tmpV.x * 10000)},${Math.round(tmpV.y * 10000)},${Math.round(tmpV.z * 10000)}`;
    let idx = vertMap.get(key);
    if (idx === undefined) {
      idx = dirs.length;
      dirs.push(tmpV.clone());
      vertMap.set(key, idx);
    }
    remapped.push(idx);
  }
  raw.dispose();

  const planeCount = style === 'alpine' ? 7 : style === 'sandstone' ? 6 : 5;
  const planes: Array<{ n: THREE.Vector3; d: number }> = [];
  for (let p = 0; p < planeCount; p++) {
    const n = new THREE.Vector3(rand() - 0.5, (rand() - 0.35) * 0.95, rand() - 0.5).normalize();
    const d = 0.42 + rand() * 0.28;
    planes.push({ n, d });
  }

  const pos = new Float32Array(dirs.length * 3);
  const uv = new Float32Array(dirs.length * 2);

  // Temporary array so we can normalize Y cleanly into [-1, +1] for exact embedding math
  const displaced: THREE.Vector3[] = new Array(dirs.length);
  let minY = Infinity;
  let maxY = -Infinity;

  for (let i = 0; i < dirs.length; i++) {
    const p = dirs[i].clone();

    // Broad angular cleavage cuts so silhouettes read as natural craggy outcrops, NEVER spheres
    for (const pl of planes) {
      const proj = p.dot(pl.n);
      if (proj > pl.d) {
        const excess = proj - pl.d;
        const soften = (excess * excess) / (excess + 0.08);
        const flatten = style === 'coastal' || style === 'river' ? 0.58 : 0.84;
        p.addScaledVector(pl.n, -soften * flatten);
      }
    }

    // Ridged non-periodic multi-octave rock fracture relief (zero artificial horizontal sin stripes)
    const n1 = Math.sin(p.x * 2.4 + p.z * 1.9 + seed * 0.37) * Math.cos(p.z * 2.7 - p.y * 1.8 - seed * 0.19);
    const n2 = Math.sin(p.y * 3.9 - p.x * 3.3 + seed * 0.91) * Math.cos(p.z * 3.7 + p.x * 1.5);
    const ridge = (1.0 - Math.abs(n1)) * 0.22 + (1.0 - Math.abs(n2)) * 0.12 - 0.16;

    // Asymmetric natural rock proportions + broader flat-bottom grounding skirt
    const baseFlair = p.y < -0.1 ? 1.0 + Math.min(0.32, (-p.y - 0.1) * 0.45) : 1.0;

    if (style === 'sandstone') {
      p.x *= (1.48 + n1 * 0.28) * baseFlair;
      p.z *= (1.16 + n2 * 0.24) * baseFlair;
      p.y *= 0.64;
      if (p.y > 0.32) p.y = 0.32 + (p.y - 0.32) * 0.22;
      p.x += ridge * 0.28;
      p.z -= ridge * 0.18;
    } else if (style === 'alpine') {
      p.multiplyScalar(0.95 + ridge * 0.85);
      p.x *= 1.24 * baseFlair;
      p.z *= 0.86 * baseFlair;
      p.y *= 0.92;
      p.x += Math.max(0, p.y) * 0.18;
    } else if (style === 'river') {
      p.multiplyScalar(1.0 + n1 * 0.22);
      p.x *= 1.38 * baseFlair;
      p.y *= 0.52;
      p.z *= 0.96 * baseFlair;
    } else {
      p.multiplyScalar(0.96 + ridge * 0.72);
      p.x *= 1.32 * baseFlair;
      p.z *= 1.04 * baseFlair;
      p.y *= 0.68;
    }

    if (p.y < -0.58) p.y = -0.58 + (p.y + 0.58) * 0.2;

    displaced[i] = p;
    if (p.y < minY) minY = p.y;
    if (p.y > maxY) maxY = p.y;
  }

  const midY = (minY + maxY) * 0.5;
  const halfH = Math.max(0.1, (maxY - minY) * 0.5);
  for (let i = 0; i < displaced.length; i++) {
    const v = displaced[i];
    v.y = (v.y - midY) / halfH;
    pos[i * 3] = v.x;
    pos[i * 3 + 1] = v.y;
    pos[i * 3 + 2] = v.z;
    uv[i * 2] = v.x * 0.45 + v.z * 0.45;
    uv[i * 2 + 1] = v.y * 0.6 + v.z * 0.2;
  }

  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.BufferAttribute(pos, 3));
  geo.setAttribute('uv', new THREE.BufferAttribute(uv, 2));
  geo.setIndex(remapped);
  geo.computeVertexNormals();
  geo.computeBoundingSphere();
  return geo;
}

/**
 * Generates a fallen mossy log archetype with broken jagged ends, sheared stub,
 * and vertex-colored lush moss along the upper bark surface.
 */
function createFallenMossyLogGeometry(): THREE.BufferGeometry {
  const segs = 14;
  const radial = 12;
  const length = 4.6;
  const rStart = 0.34;
  const rEnd = 0.24;

  const cols = radial + 1;
  const rows = segs + 1;
  const totalVerts = rows * cols;
  const pos = new Float32Array(totalVerts * 3);
  const norm = new Float32Array(totalVerts * 3);
  const uv = new Float32Array(totalVerts * 2);
  const color = new Float32Array(totalVerts * 3);
  const idx: number[] = [];

  for (let i = 0; i <= segs; i++) {
    const t = i / segs;
    const x = (t - 0.5) * length;
    const bowY = Math.sin(t * Math.PI) * 0.08;
    const bowZ = Math.sin(t * Math.PI * 1.3) * 0.14;
    const r = THREE.MathUtils.lerp(rStart, rEnd, t);

    for (let j = 0; j <= radial; j++) {
      const u = j / radial;
      const theta = u * Math.PI * 2;
      const cosT = Math.cos(theta);
      const sinT = Math.sin(theta);

      // Jagged broken end tips
      const endJag =
        i === 0 || i === segs ? Math.sin(theta * 3 + i) * 0.16 : 0;

      const vi = i * cols + j;
      pos[vi * 3] = x + endJag;
      pos[vi * 3 + 1] = bowY + sinT * r;
      pos[vi * 3 + 2] = bowZ + cosT * r;

      norm[vi * 3] = 0;
      norm[vi * 3 + 1] = sinT;
      norm[vi * 3 + 2] = cosT;

      uv[vi * 2] = t * 2.5;
      uv[vi * 2 + 1] = u;

      // Upper surface mossy green (#4A5D36), sides/underside dark damp bark (#4A3A2B)
      const mossMask = THREE.MathUtils.smoothstep(sinT + Math.sin(t * 9.0) * 0.18, 0.15, 0.58);
      color[vi * 3] = THREE.MathUtils.lerp(0.32, 0.28, mossMask);
      color[vi * 3 + 1] = THREE.MathUtils.lerp(0.24, 0.39, mossMask);
      color[vi * 3 + 2] = THREE.MathUtils.lerp(0.18, 0.21, mossMask);
    }
  }

  for (let i = 0; i < segs; i++) {
    for (let j = 0; j < radial; j++) {
      const a = i * cols + j;
      const b = a + 1;
      const d = (i + 1) * cols + j;
      const e = d + 1;
      idx.push(a, d, b, b, d, e);
    }
  }

  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.BufferAttribute(pos, 3));
  geo.setAttribute('normal', new THREE.BufferAttribute(norm, 3));
  geo.setAttribute('uv', new THREE.BufferAttribute(uv, 2));
  geo.setAttribute('color', new THREE.BufferAttribute(color, 3));
  geo.setIndex(idx);
  geo.computeVertexNormals();
  geo.computeBoundingSphere();
  return geo;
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

const tmpRoadCheck: WorldRoadSample = {
  ...tmpRoad,
  pos: new THREE.Vector3(),
  tangent: new THREE.Vector3(0, 0, -1),
  right: new THREE.Vector3(1, 0, 0),
  normal: new THREE.Vector3(0, 1, 0),
};

export class GeologySystem {
  public readonly container = new THREE.Group();

  private readonly geometries: Record<GeologyArchetypeId, THREE.BufferGeometry>;
  private readonly lodGeometries: Record<GeologyArchetypeId, THREE.BufferGeometry>;
  private readonly materials: Record<GeologyArchetypeId, THREE.MeshStandardMaterial>;
  private readonly meshes: Record<GeologyArchetypeId, THREE.InstancedMesh>;
  private readonly lodMeshes: Record<GeologyArchetypeId, THREE.InstancedMesh>;
  private readonly bands = new Map<number, GeologyBandCache>();

  private lastCullKey = '';
  private activeBoulders = 0;
  private activeLogs = 0;

  private readonly tmpMat4 = new THREE.Matrix4();
  private readonly tmpQuat = new THREE.Quaternion();
  private readonly tmpEuler = new THREE.Euler();
  private readonly tmpPos = new THREE.Vector3();
  private readonly tmpScale = new THREE.Vector3();
  private readonly tmpColor = new THREE.Color();
  private readonly tmpCamDir = new THREE.Vector3(0, 0, -1);
  private readonly tmpCamRoad: WorldRoadSample = {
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

  constructor(textures: TerrainTextureSet) {
    this.container.name = 'GeologySystem';

    this.geometries = {
      sandstone_slab: createBoulderGeometry('sandstone', 107, 2),
      granite_coastal: createBoulderGeometry('coastal', 223, 2),
      alpine_talus: createBoulderGeometry('alpine', 337, 2),
      river_cobble: createBoulderGeometry('river', 449, 2),
      coastal_sea_stack: createBoulderGeometry('coastal', 557, 2),
      mossy_log: createFallenMossyLogGeometry(),
    };

    const mossyLogLod = createFallenMossyLogGeometry();
    this.lodGeometries = {
      sandstone_slab: createBoulderGeometry('sandstone', 107, 1),
      granite_coastal: createBoulderGeometry('coastal', 223, 1),
      alpine_talus: createBoulderGeometry('alpine', 337, 1),
      river_cobble: createBoulderGeometry('river', 449, 1),
      coastal_sea_stack: createBoulderGeometry('coastal', 557, 1),
      mossy_log: mossyLogLod,
    };

    this.materials = {
      sandstone_slab: new THREE.MeshStandardMaterial({
        map: textures.desertSandstone.albedo,
        normalMap: textures.desertSandstone.normal,
        normalScale: new THREE.Vector2(1.45, 1.45),
        roughnessMap: textures.desertSandstone.roughness,
        roughness: 0.92,
        metalness: 0.02,
      }),
      granite_coastal: new THREE.MeshStandardMaterial({
        map: textures.cliff.albedo,
        normalMap: textures.cliff.normal,
        normalScale: new THREE.Vector2(1.45, 1.45),
        roughnessMap: textures.cliff.roughness,
        roughness: 0.88,
        metalness: 0.04,
      }),
      alpine_talus: new THREE.MeshStandardMaterial({
        map: textures.alpineGranite.albedo,
        normalMap: textures.alpineGranite.normal,
        normalScale: new THREE.Vector2(1.45, 1.45),
        roughnessMap: textures.alpineGranite.roughness,
        roughness: 0.85,
        metalness: 0.04,
      }),
      river_cobble: new THREE.MeshStandardMaterial({
        map: textures.cliff.albedo,
        normalMap: textures.cliff.normal,
        normalScale: new THREE.Vector2(1.1, 1.1),
        roughnessMap: textures.cliff.roughness,
        roughness: 0.58,
        metalness: 0.06,
      }),
      coastal_sea_stack: new THREE.MeshStandardMaterial({
        map: textures.cliff.albedo,
        normalMap: textures.cliff.normal,
        normalScale: new THREE.Vector2(1.5, 1.5),
        roughnessMap: textures.cliff.roughness,
        roughness: 0.82,
        metalness: 0.05,
      }),
      mossy_log: new THREE.MeshStandardMaterial({
        map: textures.gravel.albedo,
        normalMap: textures.cliff.normal,
        vertexColors: true,
        roughness: 0.94,
        metalness: 0.0,
      }),
    };

    const initTint = new THREE.Color(1, 1, 1);
    const meshes = {} as Record<GeologyArchetypeId, THREE.InstancedMesh>;
    const lodMeshes = {} as Record<GeologyArchetypeId, THREE.InstancedMesh>;
    for (const id of ARCHETYPE_IDS) {
      normalizeMaterialTextureSpaces(this.materials[id]);
      const im = new THREE.InstancedMesh(
        this.geometries[id],
        this.materials[id],
        MAX_INSTANCES_PER_ARCHETYPE
      );
      im.count = 0;
      im.castShadow = id !== 'mossy_log';
      im.receiveShadow = true;
      im.frustumCulled = false;
      im.setColorAt(0, initTint);
      if (im.instanceColor) im.instanceColor.setUsage(THREE.DynamicDrawUsage);
      this.container.add(im);
      meshes[id] = im;

      const lodIm = new THREE.InstancedMesh(
        this.lodGeometries[id],
        this.materials[id],
        MAX_INSTANCES_PER_ARCHETYPE
      );
      lodIm.count = 0;
      lodIm.castShadow = false;
      lodIm.receiveShadow = true;
      lodIm.frustumCulled = false;
      lodIm.setColorAt(0, initTint);
      if (lodIm.instanceColor) lodIm.instanceColor.setUsage(THREE.DynamicDrawUsage);
      this.container.add(lodIm);
      lodMeshes[id] = lodIm;
    }
    this.meshes = meshes;
    this.lodMeshes = lodMeshes;
  }

  public update(cameraPos: THREE.Vector3, quality: GraphicsPreset = 'high'): void {
    const worldOffset = WorldEnvironmentState.uniforms.uWorldOffset.value;
    const camAbsX = cameraPos.x + worldOffset.x;
    const camAbsZ = cameraPos.z + worldOffset.z;
    const isMobile = quality === 'performance' || quality === 'balanced';
    const maxDistM = isMobile ? 115 : 185;
    const aheadDist = isMobile ? 120 : AHEAD_M;
    const behindDist = isMobile ? 55 : BEHIND_M;

    const minBand = Math.floor((camAbsZ - aheadDist) / BAND_LENGTH_M);
    const maxBand = Math.floor((camAbsZ + behindDist) / BAND_LENGTH_M);

    // Dispose cached bands > 160m behind camera
    for (const [idx, band] of this.bands.entries()) {
      const distBehind = band.minAbsZ - camAbsZ;
      if (distBehind > DISPOSE_BEHIND_M || idx < minBand - 2) {
        this.bands.delete(idx);
      }
    }

    const qZ = Math.round(camAbsZ / 6);
    const cullKey = `${minBand}|${maxBand}|${qZ}|${quality}`;
    if (cullKey === this.lastCullKey) return;
    this.lastCullKey = cullKey;

    const camRoad = getRoadSampleAtZ(camAbsZ, this.tmpCamRoad);
    this.tmpCamDir.copy(camRoad.tangent).normalize();

    const nearCounts: Record<GeologyArchetypeId, number> = {
      sandstone_slab: 0,
      granite_coastal: 0,
      alpine_talus: 0,
      river_cobble: 0,
      coastal_sea_stack: 0,
      mossy_log: 0,
    };
    const lodCounts: Record<GeologyArchetypeId, number> = {
      sandstone_slab: 0,
      granite_coastal: 0,
      alpine_talus: 0,
      river_cobble: 0,
      coastal_sea_stack: 0,
      mossy_log: 0,
    };

    const keepFactor =
      quality === 'ultra' ? 0.88 : quality === 'high' ? 0.72 : quality === 'balanced' ? 0.52 : 0.34;
    const maxDistSq = maxDistM * maxDistM;

    for (let b = minBand; b <= maxBand; b++) {
      let cache = this.bands.get(b);
      if (!cache) {
        cache = this.generateBand(b);
        this.bands.set(b, cache);
      }

      for (let i = 0; i < cache.records.length; i++) {
        if (keepFactor < 1.0 && ((i * 2654435761) >>> 0) / 4294967295 > keepFactor) continue;
        const rec = cache.records[i];
        const dx = rec.absX - camAbsX;
        const dz = rec.absZ - camAbsZ;
        const distSq = dx * dx + dz * dz;
        if (distSq > maxDistSq) continue;

        const dist = Math.sqrt(distSq);
        if (dist > 28) {
          const fwdDot = dx * this.tmpCamDir.x + dz * this.tmpCamDir.z;
          if (fwdDot < dist * FRUSTUM_MIN_COS - 8) continue;
        }

        const useNearHero = !isMobile && dist <= FAR_LOD_DIST_M;
        const targetMap = useNearHero ? nearCounts : lodCounts;
        const idx = targetMap[rec.archetype];
        if (idx >= MAX_INSTANCES_PER_ARCHETYPE) continue;

        const im = useNearHero ? this.meshes[rec.archetype] : this.lodMeshes[rec.archetype];
        this.tmpPos.set(rec.absX - worldOffset.x, rec.y, rec.absZ - worldOffset.z);
        this.tmpEuler.set(rec.rx, rec.ry, rec.rz);
        this.tmpQuat.setFromEuler(this.tmpEuler);
        this.tmpScale.set(rec.sx, rec.sy, rec.sz);
        this.tmpMat4.compose(this.tmpPos, this.tmpQuat, this.tmpScale);
        im.setMatrixAt(idx, this.tmpMat4);

        this.tmpColor.setRGB(rec.tintR, rec.tintG, rec.tintB);
        im.setColorAt(idx, this.tmpColor);
        targetMap[rec.archetype]++;
      }
    }

    let totalBoulders = 0;
    for (const id of ARCHETYPE_IDS) {
      const im = this.meshes[id];
      im.count = nearCounts[id];
      im.visible = im.count > 0;
      im.castShadow = !isMobile && SHADOW_CUTOFF_M > 0 && id !== 'mossy_log' && im.count > 0;
      if (im.count > 0) {
        im.instanceMatrix.needsUpdate = true;
        if (im.instanceColor) im.instanceColor.needsUpdate = true;
      }

      const lodIm = this.lodMeshes[id];
      lodIm.count = lodCounts[id];
      lodIm.visible = lodIm.count > 0;
      if (lodIm.count > 0) {
        lodIm.instanceMatrix.needsUpdate = true;
        if (lodIm.instanceColor) lodIm.instanceColor.needsUpdate = true;
      }

      if (id !== 'mossy_log') totalBoulders += nearCounts[id] + lodCounts[id];
    }

    this.activeBoulders = totalBoulders;
    this.activeLogs = nearCounts.mossy_log + lodCounts.mossy_log;
  }

  private generateBand(bandIdx: number): GeologyBandCache {
    const minAbsZ = bandIdx * BAND_LENGTH_M;
    const records: PlacedGeologyRecord[] = [];
    const candidates = 190;

    for (let c = 0; c < candidates; c++) {
      const r1 = hash2(bandIdx, c, 19);
      const r2 = hash2(bandIdx, c, 53);
      const r3 = hash2(bandIdx, c, 97);
      const r4 = hash2(bandIdx, c, 151);
      const r5 = hash2(bandIdx, c, 239);

      const absZ = minAbsZ + r1 * BAND_LENGTH_M;
      const sp = getRoadSampleAtZ(absZ, tmpRoad);
      if (sp.isTunnel) continue;
      if (
        getRoadSampleAtZ(absZ + 38, tmpRoadCheck).isTunnel ||
        getRoadSampleAtZ(absZ - 38, tmpRoadCheck).isTunnel
      ) {
        continue;
      }

      const w = getBiomeBlend(absZ, tmpBiome);
      const side = (c & 1) === 0 ? -1 : 1;
      const outDist = 3.2 + Math.pow(r2, 1.38) * 115.0;
      const lat = side * (sp.halfAsphaltWidth + sp.shoulderWidth + outDist);
      const absX = sp.pos.x + sp.right.x * lat;

      const ts = getTerrainHeight(absX, absZ, tmpTerrain);
      if (ts.onRoad || ts.outsideAsphaltDist < 3.0 || ts.isTunnel) continue;
      if (ts.isBridge && Math.abs(lat) < 16.0) continue;

      const isCoastalBeach = w.coastal > 0.3 && ts.height >= COASTAL_OCEAN_Y - 0.6 && ts.height <= -5.0;
      const isRiverbank = ts.isBridge && Math.abs(ts.height - (sp.pos.y - 16.8)) < 3.4;
      const isRockCut = ts.slope >= 0.24 && ts.slope <= 0.66;
      const isForestFloor = (w.coastal + w.alpine) > 0.45 && ts.moisture > 0.48 && ts.slope < 0.28 && outDist > 6.5;

      // Skip bare open plains unless rock-cut, beach, riverbank, or forest floor
      if (!isCoastalBeach && !isRiverbank && !isRockCut && !isForestFloor && r3 > 0.14) continue;
      if (ts.height < COASTAL_OCEAN_Y - 0.8) continue;

      // Fallen mossy logs in forest groves
      if (isForestFloor && r4 < 0.16 && !isCoastalBeach && !isRiverbank) {
        const logScale = 0.78 + r5 * 0.62;
        const slopePitch = Math.atan2(ts.normal.z, ts.normal.y) * 0.45;
        records.push({
          archetype: 'mossy_log',
          absX,
          // Embedded 30% into terrain
          y: ts.height + 0.14 * logScale,
          absZ,
          rx: slopePitch,
          ry: r3 * Math.PI * 2,
          rz: (r2 - 0.5) * 0.12,
          sx: logScale,
          sy: logScale,
          sz: logScale,
          tintR: 0.92 + r5 * 0.16,
          tintG: 0.95 + r4 * 0.14,
          tintB: 0.9 + r1 * 0.1,
        });
        continue;
      }

      // Skip metropolis flats outside rock cuts
      if (w.metropolis > 0.65 && !isRockCut && !isRiverbank) continue;

      let archetype: GeologyArchetypeId;
      if (isRiverbank) {
        archetype = 'river_cobble';
      } else if (w.desert > 0.42) {
        archetype = 'sandstone_slab';
      } else if (isCoastalBeach && r4 < 0.24 && outDist > 12.0) {
        archetype = 'coastal_sea_stack';
      } else if (isCoastalBeach || w.coastal > 0.48) {
        archetype = 'granite_coastal';
      } else {
        archetype = 'alpine_talus';
      }

      if (archetype === 'coastal_sea_stack') {
        const stackScale = 0.72 + r5 * 0.55;
        records.push({
          archetype,
          absX,
          y: ts.height - 0.15 * stackScale,
          absZ,
          rx: (r2 - 0.5) * 0.06,
          ry: r3 * Math.PI * 2,
          rz: (r4 - 0.5) * 0.06,
          sx: stackScale,
          sy: stackScale,
          sz: stackScale,
          tintR: 0.9 + r4 * 0.14,
          tintG: 0.9 + r1 * 0.14,
          tintB: 0.92 + r2 * 0.12,
        });
        continue;
      }

      // Broad angular outcrops (low profile, ~42% sunk below surface so hillsides never expose undersides)
      const baseR =
        archetype === 'river_cobble'
          ? 0.38 + r5 * 0.48
          : archetype === 'sandstone_slab'
            ? 0.72 + r5 * 1.12
            : 0.46 + r5 * 0.88;

      const sx = baseR * (1.14 + r2 * 0.46);
      const sy = baseR * (0.48 + r4 * 0.28);
      const sz = baseR * (0.94 + r1 * 0.44);

      const embedCenterY = ts.height + 0.04 * sy;
      const shade = 0.84 + r4 * 0.28;

      records.push({
        archetype,
        absX,
        y: embedCenterY,
        absZ,
        rx: (r2 - 0.5) * 0.28,
        ry: r3 * Math.PI * 2,
        rz: (r4 - 0.5) * 0.28,
        sx,
        sy,
        sz,
        tintR: shade,
        tintG: shade * (0.98 + r1 * 0.04),
        tintB: shade * (0.96 + r2 * 0.06),
      });
    }

    return { bandIdx, minAbsZ, records };
  }

  public onOriginShift(shift: THREE.Vector3): void {
    for (const id of ARCHETYPE_IDS) {
      for (const im of [this.meshes[id], this.lodMeshes[id]]) {
        if (im.count === 0) continue;
        const arr = im.instanceMatrix.array as Float32Array;
        for (let i = 0; i < im.count; i++) {
          const off = i * 16;
          arr[off + 12] -= shift.x;
          arr[off + 13] -= shift.y;
          arr[off + 14] -= shift.z;
        }
        im.instanceMatrix.needsUpdate = true;
      }
    }
  }

  public reset(): void {
    this.bands.clear();
    this.lastCullKey = '';
    for (const id of ARCHETYPE_IDS) {
      this.meshes[id].count = 0;
      this.lodMeshes[id].count = 0;
    }
    this.activeBoulders = 0;
    this.activeLogs = 0;
  }

  public getStats(): {
    boulderInstances: number;
    logInstances: number;
    drawCalls: number;
    cachedBands: number;
  } {
    let dc = 0;
    for (const id of ARCHETYPE_IDS) {
      if (this.meshes[id].count > 0) dc++;
      if (this.lodMeshes[id].count > 0) dc++;
    }
    return {
      boulderInstances: this.activeBoulders,
      logInstances: this.activeLogs,
      drawCalls: dc,
      cachedBands: this.bands.size,
    };
  }

  public upgradeWithBlenderAssets(registry: BlenderAssetRegistry): void {
    const normalizeRock = (
      geo: THREE.BufferGeometry,
      assetName: string,
      targetDiam: number | null
    ) => {
      geo.computeBoundingBox();
      const bb = geo.boundingBox;
      if (!bb) return;
      const entry = registry.getEntry(assetName);
      const size = new THREE.Vector3();
      const center = new THREE.Vector3();
      bb.getSize(size);
      bb.getCenter(center);

      // Preserve ground-hugging pivot: anchor bottom around -0.45*height (or originGroundOffset ratio)
      const groundEmbedRatio = entry && entry.originGroundOffset > 0.1 ? 0.35 : 0.48;
      const yShift = entry && entry.originGroundOffset > 0.1
        ? -(bb.min.y + size.y * groundEmbedRatio)
        : -center.y;

      geo.translate(-center.x, yShift, -center.z);
      if (targetDiam !== null) {
        const maxAxis = Math.max(size.x, size.y, size.z, 0.001);
        const s = targetDiam / maxAxis;
        geo.scale(s, s, s);
      }
      geo.computeBoundingBox();
      geo.computeBoundingSphere();
    };

    const mapping: Array<{ id: GeologyArchetypeId; asset: string; targetDiam: number | null }> = [
      { id: 'alpine_talus', asset: 'rock-granite-boulder-a', targetDiam: 2.0 },
      { id: 'river_cobble', asset: 'rock-granite-boulder-a', targetDiam: 1.8 },
      { id: 'granite_coastal', asset: 'rock-granite-boulder-b', targetDiam: 2.1 },
      { id: 'sandstone_slab', asset: 'rock-red-sandstone-mesa', targetDiam: 2.4 },
      { id: 'coastal_sea_stack', asset: 'rock-coastal-sea-stack', targetDiam: null },
    ];

    for (const item of mapping) {
      const merged = registry.extractMultiMaterialMerged(item.asset);
      if (!merged) continue;
      normalizeRock(merged.geometry, item.asset, item.targetDiam);
      for (const m of merged.materials) {
        normalizeMaterialTextureSpaces(m);
      }
      const im = this.meshes[item.id];
      const oldGeo = this.geometries[item.id];
      this.geometries[item.id] = merged.geometry;
      im.geometry = merged.geometry;
      im.material =
        merged.materials.length === 1 ? merged.materials[0] : merged.materials;
      this.lodMeshes[item.id].material = im.material;
      oldGeo.dispose();
    }
  }

  public dispose(): void {
    this.reset();
    this.container.removeFromParent();
    for (const id of ARCHETYPE_IDS) {
      this.geometries[id].dispose();
      this.lodGeometries[id].dispose();
      const m = this.meshes[id].material;
      if (Array.isArray(m)) {
        for (const mat of m) mat.dispose();
      } else {
        m.dispose();
      }
      if (this.materials[id] !== m) {
        this.materials[id].dispose();
      }
      this.meshes[id].dispose();
      this.lodMeshes[id].dispose();
    }
  }
}
