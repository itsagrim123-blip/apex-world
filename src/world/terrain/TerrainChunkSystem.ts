import * as THREE from 'three';
import { PERF_BUDGET, normalizeMaterialTextureSpaces } from '../../core/PerfAndLookSpec';
import { injectCloudShadowShader } from '../clouds/CloudWorldCoupling';
import { WorldEnvironmentState } from '../WorldEnvironmentState';
import {
  getBiomeBlend,
  getRoadSampleAtZ,
  getRoadSignedDistance,
  getTerrainHeight,
  type BiomeWeights,
  type RoadProximity,
  type TerrainSample,
} from '../WorldQuery';
import type { TerrainTextureSet } from './TerrainTextures';

export const TERRAIN_TILE_SIZE = 140;
export const TERRAIN_LATERAL_TILES = 10; // ±700m around highway centerline
export const TERRAIN_AHEAD_M = PERF_BUDGET.desktop.terrainAheadM;
export const TERRAIN_BEHIND_M = PERF_BUDGET.desktop.terrainBehindM;
const SKIRT_DEPTH_M = 15.0;
const MAX_TILES_PER_SIDE = TERRAIN_LATERAL_TILES / 2;
const MAX_DENSE_TILES_PER_SIDE = 3;

const DENSE_MAX_SEGS = Math.max(
  4,
  Math.round(
    TERRAIN_TILE_SIZE /
      Math.min(PERF_BUDGET.desktop.terrainDenseStepM, PERF_BUDGET.mobile.terrainDenseStepM)
  )
);
const OUTER_MAX_SEGS = Math.max(
  4,
  Math.round(
    TERRAIN_TILE_SIZE /
      Math.min(PERF_BUDGET.desktop.terrainOuterStepM, PERF_BUDGET.mobile.terrainOuterStepM)
  )
);
const VERTS_PER_TILE_DENSE_MAX = (DENSE_MAX_SEGS + 1) * (DENSE_MAX_SEGS + 1) + (DENSE_MAX_SEGS + 1) * 4;
const VERTS_PER_TILE_OUTER_MAX = (OUTER_MAX_SEGS + 1) * (OUTER_MAX_SEGS + 1) + (OUTER_MAX_SEGS + 1) * 4;
const INDICES_PER_TILE_DENSE_MAX = DENSE_MAX_SEGS * DENSE_MAX_SEGS * 6 + DENSE_MAX_SEGS * 4 * 6;
const INDICES_PER_TILE_OUTER_MAX = OUTER_MAX_SEGS * OUTER_MAX_SEGS * 6 + OUTER_MAX_SEGS * 4 * 6;

const MAX_VERTS_PER_SIDE =
  MAX_DENSE_TILES_PER_SIDE * VERTS_PER_TILE_DENSE_MAX +
  (MAX_TILES_PER_SIDE - MAX_DENSE_TILES_PER_SIDE) * VERTS_PER_TILE_OUTER_MAX;
const MAX_INDICES_PER_SIDE =
  MAX_DENSE_TILES_PER_SIDE * INDICES_PER_TILE_DENSE_MAX +
  (MAX_TILES_PER_SIDE - MAX_DENSE_TILES_PER_SIDE) * INDICES_PER_TILE_OUTER_MAX;

interface PooledSideMesh {
  mesh: THREE.Mesh;
  geo: THREE.BufferGeometry;
  pos: Float32Array;
  norm: Float32Array;
  uv: Float32Array;
  meta: Float32Array;
  biomes: Float32Array;
  indices: Uint16Array;
  posAttr: THREE.BufferAttribute;
  normAttr: THREE.BufferAttribute;
  uvAttr: THREE.BufferAttribute;
  metaAttr: THREE.BufferAttribute;
  biomeAttr: THREE.BufferAttribute;
  indexAttr: THREE.BufferAttribute;
}

interface TerrainRowBatch {
  iz: number;
  minAbsZ: number;
  maxAbsZ: number;
  anchorAbsX: number;
  anchorAbsZ: number;
  group: THREE.Group;
  west: PooledSideMesh;
  east: PooledSideMesh;
  highDensityTiles: number;
  tileCount: number;
}

function clamp01(x: number): number {
  return x < 0 ? 0 : x > 1 ? 1 : x;
}

function smoothstep(edge0: number, edge1: number, x: number): number {
  const t = clamp01((x - edge0) / (edge1 - edge0));
  return t * t * (3 - 2 * t);
}

const tmpProx: RoadProximity = {
  signedLateral: 0,
  absLateral: 0,
  outsideAsphaltDist: 0,
  outsidePavementDist: 0,
  roadY: 0,
  bankAngleRad: 0,
  closestZ: 0,
  roadSample: {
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
  },
};

const tmpSample: TerrainSample = {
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

function isTileNearRoad(tileMinX: number, tileMinZ: number, denseRadiusM: number): boolean {
  const half = TERRAIN_TILE_SIZE * 0.5;
  const maxX = tileMinX + TERRAIN_TILE_SIZE;
  const maxZ = tileMinZ + TERRAIN_TILE_SIZE;
  const threshold = denseRadiusM + 18.0;
  // Check center, 4 corners, and 4 edge midpoints against road corridor
  const pts: ReadonlyArray<[number, number]> = [
    [tileMinX + half, tileMinZ + half],
    [tileMinX, tileMinZ],
    [maxX, tileMinZ],
    [tileMinX, maxZ],
    [maxX, maxZ],
    [tileMinX + half, tileMinZ],
    [tileMinX + half, maxZ],
    [tileMinX, tileMinZ + half],
    [maxX, tileMinZ + half],
  ];
  for (let i = 0; i < pts.length; i++) {
    const p = getRoadSignedDistance(pts[i][0], pts[i][1], tmpProx);
    if (p.outsideAsphaltDist <= threshold) return true;
  }
  return false;
}

function createPooledSideMesh(material: THREE.Material): PooledSideMesh {
  const pos = new Float32Array(MAX_VERTS_PER_SIDE * 3);
  const norm = new Float32Array(MAX_VERTS_PER_SIDE * 3);
  const uv = new Float32Array(MAX_VERTS_PER_SIDE * 2);
  const meta = new Float32Array(MAX_VERTS_PER_SIDE * 4);
  const biomes = new Float32Array(MAX_VERTS_PER_SIDE * 4);
  const indices = new Uint16Array(MAX_INDICES_PER_SIDE);

  const posAttr = new THREE.BufferAttribute(pos, 3).setUsage(THREE.DynamicDrawUsage);
  const normAttr = new THREE.BufferAttribute(norm, 3).setUsage(THREE.DynamicDrawUsage);
  const uvAttr = new THREE.BufferAttribute(uv, 2).setUsage(THREE.DynamicDrawUsage);
  const metaAttr = new THREE.BufferAttribute(meta, 4).setUsage(THREE.DynamicDrawUsage);
  const biomeAttr = new THREE.BufferAttribute(biomes, 4).setUsage(THREE.DynamicDrawUsage);
  const indexAttr = new THREE.BufferAttribute(indices, 1).setUsage(THREE.DynamicDrawUsage);

  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', posAttr);
  geo.setAttribute('normal', normAttr);
  geo.setAttribute('uv', uvAttr);
  geo.setAttribute('aTerrainMeta', metaAttr);
  geo.setAttribute('aBiomeWeights', biomeAttr);
  geo.setIndex(indexAttr);
  geo.setDrawRange(0, 0);
  geo.boundingBox = new THREE.Box3();
  geo.boundingSphere = new THREE.Sphere();

  const mesh = new THREE.Mesh(geo, material);
  mesh.receiveShadow = true;
  mesh.castShadow = false;

  return {
    mesh,
    geo,
    pos,
    norm,
    uv,
    meta,
    biomes,
    indices,
    posAttr,
    normAttr,
    uvAttr,
    metaAttr,
    biomeAttr,
    indexAttr,
  };
}

function writeTileIntoSideBuffer(
  side: PooledSideMesh,
  tileMinAbsX: number,
  tileMinAbsZ: number,
  anchorAbsX: number,
  anchorAbsZ: number,
  segs: number,
  vBase: number,
  iBase: number,
  bounds: { minX: number; minY: number; minZ: number; maxX: number; maxY: number; maxZ: number }
): { nextVBase: number; nextIBase: number } {
  const step = TERRAIN_TILE_SIZE / segs;
  const cols = segs + 1;
  const surfaceVertCount = cols * cols;
  const perimeterRingCount = cols * 4;
  const totalTileVerts = surfaceVertCount + perimeterRingCount;

  const { pos, norm, uv, meta, biomes, indices } = side;

  // 1. Sample deterministic WorldQuery heights (sink slightly under road deck to eliminate Z-fighting)
  for (let gz = 0; gz < cols; gz++) {
    const absZ = tileMinAbsZ + gz * step;
    const w = getBiomeBlend(absZ, tmpBiome);
    for (let gx = 0; gx < cols; gx++) {
      const absX = tileMinAbsX + gx * step;
      const vi = vBase + gz * cols + gx;
      const ts = getTerrainHeight(absX, absZ, tmpSample);
      let y = ts.height;
      if (ts.onRoad) {
        const underSink = smoothstep(0.0, -0.45, ts.outsideAsphaltDist) * 0.4;
        y = ts.roadY - 0.04 - underSink;
      }

      const lx = absX - anchorAbsX;
      const lz = absZ - anchorAbsZ;
      if (lx < bounds.minX) bounds.minX = lx;
      if (lx > bounds.maxX) bounds.maxX = lx;
      if (y - SKIRT_DEPTH_M < bounds.minY) bounds.minY = y - SKIRT_DEPTH_M;
      if (y > bounds.maxY) bounds.maxY = y;
      if (lz < bounds.minZ) bounds.minZ = lz;
      if (lz > bounds.maxZ) bounds.maxZ = lz;

      norm[vi * 3] = ts.normal.x;
      norm[vi * 3 + 1] = ts.normal.y;
      norm[vi * 3 + 2] = ts.normal.z;

      pos[vi * 3] = lx;
      pos[vi * 3 + 1] = y;
      pos[vi * 3 + 2] = lz;

      uv[vi * 2] = lx * 0.125;
      uv[vi * 2 + 1] = lz * 0.125;

      meta[vi * 4] = ts.outsideAsphaltDist;
      meta[vi * 4 + 1] = ts.moisture;
      meta[vi * 4 + 2] = ts.slope;
      meta[vi * 4 + 3] = y;

      biomes[vi * 4] = w.coastal;
      biomes[vi * 4 + 1] = w.alpine;
      biomes[vi * 4 + 2] = w.metropolis;
      biomes[vi * 4 + 3] = w.desert;
    }
  }

  // 2. Surface quad indices (CCW upward-facing +Y)
  let ptr = iBase;
  for (let gz = 0; gz < segs; gz++) {
    for (let gx = 0; gx < segs; gx++) {
      const a = vBase + gz * cols + gx;
      const b = a + 1;
      const c = a + cols;
      const d = c + 1;
      indices[ptr++] = a;
      indices[ptr++] = c;
      indices[ptr++] = b;
      indices[ptr++] = b;
      indices[ptr++] = c;
      indices[ptr++] = d;
    }
  }

  // 3. 15m downward perimeter vertical skirts on all 4 edges to eliminate cracks
  let skirtVertPtr = vBase + surfaceVertCount;
  const copySkirtVert = (srcIdx: number): number => {
    const dst = skirtVertPtr++;
    pos[dst * 3] = pos[srcIdx * 3];
    pos[dst * 3 + 1] = pos[srcIdx * 3 + 1] - SKIRT_DEPTH_M;
    pos[dst * 3 + 2] = pos[srcIdx * 3 + 2];

    norm[dst * 3] = norm[srcIdx * 3];
    norm[dst * 3 + 1] = norm[srcIdx * 3 + 1];
    norm[dst * 3 + 2] = norm[srcIdx * 3 + 2];

    uv[dst * 2] = uv[srcIdx * 2];
    uv[dst * 2 + 1] = uv[srcIdx * 2 + 1];

    meta[dst * 4] = meta[srcIdx * 4];
    meta[dst * 4 + 1] = meta[srcIdx * 4 + 1];
    meta[dst * 4 + 2] = meta[srcIdx * 4 + 2];
    meta[dst * 4 + 3] = meta[srcIdx * 4 + 3] - SKIRT_DEPTH_M;

    biomes[dst * 4] = biomes[srcIdx * 4];
    biomes[dst * 4 + 1] = biomes[srcIdx * 4 + 1];
    biomes[dst * 4 + 2] = biomes[srcIdx * 4 + 2];
    biomes[dst * 4 + 3] = biomes[srcIdx * 4 + 3];
    return dst;
  };

  // Edge 0: North (gz = 0, gx = 0..segs) facing -Z
  const northStart = skirtVertPtr;
  for (let gx = 0; gx < cols; gx++) copySkirtVert(vBase + gx);
  for (let gx = 0; gx < segs; gx++) {
    const t0 = vBase + gx;
    const t1 = t0 + 1;
    const b0 = northStart + gx;
    const b1 = b0 + 1;
    indices[ptr++] = t0;
    indices[ptr++] = t1;
    indices[ptr++] = b0;
    indices[ptr++] = t1;
    indices[ptr++] = b1;
    indices[ptr++] = b0;
  }

  // Edge 1: South (gz = segs, gx = 0..segs) facing +Z
  const southStart = skirtVertPtr;
  for (let gx = 0; gx < cols; gx++) copySkirtVert(vBase + segs * cols + gx);
  for (let gx = 0; gx < segs; gx++) {
    const t0 = vBase + segs * cols + gx;
    const t1 = t0 + 1;
    const b0 = southStart + gx;
    const b1 = b0 + 1;
    indices[ptr++] = t0;
    indices[ptr++] = b0;
    indices[ptr++] = t1;
    indices[ptr++] = t1;
    indices[ptr++] = b0;
    indices[ptr++] = b1;
  }

  // Edge 2: West (gx = 0, gz = 0..segs) facing -X
  const westStart = skirtVertPtr;
  for (let gz = 0; gz < cols; gz++) copySkirtVert(vBase + gz * cols);
  for (let gz = 0; gz < segs; gz++) {
    const t0 = vBase + gz * cols;
    const t1 = vBase + (gz + 1) * cols;
    const b0 = westStart + gz;
    const b1 = b0 + 1;
    indices[ptr++] = t0;
    indices[ptr++] = b0;
    indices[ptr++] = t1;
    indices[ptr++] = t1;
    indices[ptr++] = b0;
    indices[ptr++] = b1;
  }

  // Edge 3: East (gx = segs, gz = 0..segs) facing +X
  const eastStart = skirtVertPtr;
  for (let gz = 0; gz < cols; gz++) copySkirtVert(vBase + gz * cols + segs);
  for (let gz = 0; gz < segs; gz++) {
    const t0 = vBase + gz * cols + segs;
    const t1 = vBase + (gz + 1) * cols + segs;
    const b0 = eastStart + gz;
    const b1 = b0 + 1;
    indices[ptr++] = t0;
    indices[ptr++] = t1;
    indices[ptr++] = b0;
    indices[ptr++] = t1;
    indices[ptr++] = b1;
    indices[ptr++] = b0;
  }

  return {
    nextVBase: vBase + totalTileVerts,
    nextIBase: ptr,
  };
}

function finalizeSideUpload(
  side: PooledSideMesh,
  usedVerts: number,
  usedIndices: number,
  bounds: { minX: number; minY: number; minZ: number; maxX: number; maxY: number; maxZ: number }
): void {
  side.posAttr.clearUpdateRanges();
  side.posAttr.addUpdateRange(0, usedVerts * 3);
  side.posAttr.needsUpdate = true;

  side.normAttr.clearUpdateRanges();
  side.normAttr.addUpdateRange(0, usedVerts * 3);
  side.normAttr.needsUpdate = true;

  side.uvAttr.clearUpdateRanges();
  side.uvAttr.addUpdateRange(0, usedVerts * 2);
  side.uvAttr.needsUpdate = true;

  side.metaAttr.clearUpdateRanges();
  side.metaAttr.addUpdateRange(0, usedVerts * 4);
  side.metaAttr.needsUpdate = true;

  side.biomeAttr.clearUpdateRanges();
  side.biomeAttr.addUpdateRange(0, usedVerts * 4);
  side.biomeAttr.needsUpdate = true;

  side.indexAttr.clearUpdateRanges();
  side.indexAttr.addUpdateRange(0, usedIndices);
  side.indexAttr.needsUpdate = true;

  side.geo.setDrawRange(0, usedIndices);
  if (side.geo.boundingBox) {
    side.geo.boundingBox.min.set(bounds.minX, bounds.minY, bounds.minZ);
    side.geo.boundingBox.max.set(bounds.maxX, bounds.maxY, bounds.maxZ);
    if (side.geo.boundingSphere) {
      side.geo.boundingBox.getBoundingSphere(side.geo.boundingSphere);
    }
  }
}

function createTerrainMaterial(textures: TerrainTextureSet): THREE.MeshStandardMaterial {
  const mat = new THREE.MeshStandardMaterial({
    roughness: 0.9,
    metalness: 0.02,
    envMapIntensity: 0.85,
  });

  mat.customProgramCacheKey = () => 'apex_natural_terrain_pbr_v1';

  mat.onBeforeCompile = (shader) => {
    WorldEnvironmentState.bindUniforms(shader.uniforms);
    shader.uniforms.uGravelAlb = { value: textures.gravel.albedo };
    shader.uniforms.uGravelNR = { value: textures.gravel.normalRoughPacked };
    shader.uniforms.uMeadowAlb = { value: textures.meadow.albedo };
    shader.uniforms.uMeadowNR = { value: textures.meadow.normalRoughPacked };
    shader.uniforms.uCliffAlb = { value: textures.cliff.albedo };
    shader.uniforms.uCliffNR = { value: textures.cliff.normalRoughPacked };
    shader.uniforms.uBiomeAlbArr = { value: textures.biomeSpecialtyAlbedoArray };
    shader.uniforms.uBiomeNRArr = { value: textures.biomeSpecialtyNormalRoughArray };

    shader.vertexShader = shader.vertexShader
      .replace(
        '#include <common>',
        /* glsl */ `
        #include <common>
        attribute vec4 aTerrainMeta;
        attribute vec4 aBiomeWeights;
        varying vec3 vTerrainLocalPos;
        varying vec3 vTerrainWorldNormal;
        varying vec4 vTerrainMeta;
        varying vec4 vBiomeWeights;
        `
      )
      .replace(
        '#include <begin_vertex>',
        /* glsl */ `
        #include <begin_vertex>
        vec4 worldPos4 = modelMatrix * vec4(transformed, 1.0);
        vTerrainLocalPos = worldPos4.xyz;
        vTerrainWorldNormal = normalize(mat3(modelMatrix) * objectNormal);
        vTerrainMeta = aTerrainMeta;
        vBiomeWeights = aBiomeWeights;
        `
      );

    shader.fragmentShader = shader.fragmentShader
      .replace(
        '#include <common>',
        /* glsl */ `
        #include <common>
        uniform vec3 uWorldOffset;
        uniform float uWetness;
        uniform sampler2D uGravelAlb;
        uniform sampler2D uGravelNR;
        uniform sampler2D uMeadowAlb;
        uniform sampler2D uMeadowNR;
        uniform sampler2D uCliffAlb;
        uniform sampler2D uCliffNR;
        uniform sampler2DArray uBiomeAlbArr;
        uniform sampler2DArray uBiomeNRArr;

        varying vec3 vTerrainLocalPos;
        varying vec3 vTerrainWorldNormal;
        varying vec4 vTerrainMeta;
        varying vec4 vBiomeWeights;

        float tHash12(vec2 p) {
          vec3 p3 = fract(vec3(p.xyx) * 0.1031);
          p3 += dot(p3, p3.yzx + 33.33);
          return fract((p3.x + p3.y) * p3.z);
        }

        float tNoise2D(vec2 p) {
          vec2 i = floor(p);
          vec2 f = fract(p);
          vec2 u = f * f * (3.0 - 2.0 * f);
          return mix(
            mix(tHash12(i), tHash12(i + vec2(1.0, 0.0)), u.x),
            mix(tHash12(i + vec2(0.0, 1.0)), tHash12(i + vec2(1.0, 1.0)), u.x),
            u.y
          );
        }

        float tFbm3(vec2 p) {
          float v = 0.0;
          float a = 0.5;
          for (int i = 0; i < 3; i++) {
            v += a * tNoise2D(p);
            p = p * 2.03 + vec2(13.1, 7.7);
            a *= 0.5;
          }
          return v;
        }

        vec3 tSrgbToLinear(vec3 c) {
          return pow(max(c, vec3(0.0)), vec3(2.2));
        }

        vec3 tDecodeNormal(vec2 xy) {
          vec2 n = xy * 2.0 - 1.0;
          float nz = sqrt(max(0.001, 1.0 - dot(n, n)));
          return vec3(n.x, n.y, nz);
        }

        // Triplanar sample for cliff strata & desert sandstone walls (zero UV stretching)
        void sampleTriplanarCliff(
          vec3 wpMod,
          vec3 triW,
          float scale,
          out vec3 outAlb,
          out vec3 outNR
        ) {
          vec2 uvX = wpMod.zy * scale;
          vec2 uvY = wpMod.xz * scale;
          vec2 uvZ = wpMod.xy * scale;

          vec3 albX = texture2D(uCliffAlb, uvX).rgb;
          vec3 albY = texture2D(uCliffAlb, uvY).rgb;
          vec3 albZ = texture2D(uCliffAlb, uvZ).rgb;
          outAlb = albX * triW.x + albY * triW.y + albZ * triW.z;

          vec3 nrX = texture2D(uCliffNR, uvX).rgb;
          vec3 nrY = texture2D(uCliffNR, uvY).rgb;
          vec3 nrZ = texture2D(uCliffNR, uvZ).rgb;
          outNR = nrX * triW.x + nrY * triW.y + nrZ * triW.z;
        }

        void sampleTriplanarBiomeArray(
          vec3 wpMod,
          vec3 triW,
          float scale,
          float layerIdx,
          out vec3 outAlb,
          out vec3 outNR
        ) {
          vec2 uvX = wpMod.zy * scale;
          vec2 uvY = wpMod.xz * scale;
          vec2 uvZ = wpMod.xy * scale;

          vec3 albX = tSrgbToLinear(texture(uBiomeAlbArr, vec3(uvX, layerIdx)).rgb);
          vec3 albY = tSrgbToLinear(texture(uBiomeAlbArr, vec3(uvY, layerIdx)).rgb);
          vec3 albZ = tSrgbToLinear(texture(uBiomeAlbArr, vec3(uvZ, layerIdx)).rgb);
          outAlb = albX * triW.x + albY * triW.y + albZ * triW.z;

          vec3 nrX = texture(uBiomeNRArr, vec3(uvX, layerIdx)).rgb;
          vec3 nrY = texture(uBiomeNRArr, vec3(uvY, layerIdx)).rgb;
          vec3 nrZ = texture(uBiomeNRArr, vec3(uvZ, layerIdx)).rgb;
          outNR = nrX * triW.x + nrY * triW.y + nrZ * triW.z;
        }
        `
      )
      .replace(
        '#include <map_fragment>',
        /* glsl */ `
        vec3 Ngeom = normalize(vTerrainWorldNormal);
        vec3 wpMod = vec3(
          vTerrainLocalPos.x + mod(uWorldOffset.x, 1024.0),
          vTerrainMeta.w,
          vTerrainLocalPos.z + mod(uWorldOffset.z, 1024.0)
        );
        vec2 absXZ = vTerrainLocalPos.xz + uWorldOffset.xz;

        float outsideDist = vTerrainMeta.x;
        float moisture = vTerrainMeta.y;
        float worldSlope = clamp(1.0 - Ngeom.y, 0.0, 1.0);
        float worldY = vTerrainMeta.w;

        // Macro 40m world-space FBM variation to eliminate tiling
        float macro40 = tFbm3(absXZ / 40.0);
        float detail12 = tFbm3(absXZ / 12.0);

        // Triplanar blending weights
        vec3 triW = pow(abs(Ngeom), vec3(4.0));
        triW /= max(0.0001, triW.x + triW.y + triW.z);

        // 1. Roadside Gravel & Compacted Earth (#7A7267)
        vec2 gravelUV = wpMod.xz * 0.25;
        vec3 gravelAlb = texture2D(uGravelAlb, gravelUV).rgb;
        vec4 gravelNR = texture2D(uGravelNR, gravelUV);

        // 2. Variegated Meadow Grass & Moss (#4A5D36, #6B7042, #8C7A4B) modulated by 40m macro FBM
        vec2 meadowUV = wpMod.xz * 0.125;
        vec3 meadowTex = texture2D(uMeadowAlb, meadowUV).rgb;
        vec4 meadowNR = texture2D(uMeadowNR, meadowUV);
        vec3 lushMoss = tSrgbToLinear(vec3(0.290, 0.365, 0.212)); // #4A5D36
        vec3 oliveTurf = tSrgbToLinear(vec3(0.420, 0.439, 0.259)); // #6B7042
        vec3 dryGrass = tSrgbToLinear(vec3(0.549, 0.478, 0.294));  // #8C7A4B
        vec3 macroGrassTint = mix(lushMoss, oliveTurf, smoothstep(0.25, 0.6, macro40));
        macroGrassTint = mix(macroGrassTint, dryGrass, smoothstep(0.55, 0.85, macro40 + (1.0 - moisture) * 0.25));
        vec3 meadowAlb = meadowTex * mix(vec3(1.0), macroGrassTint * 2.15, 0.62);

        // 3. Stratified Sedimentary Cliff Rock (Triplanar Projection when slope > 0.42)
        vec3 cliffAlb;
        vec3 cliffNR;
        sampleTriplanarCliff(wpMod, triW, 0.0625, cliffAlb, cliffNR);

        // 4. Biome Specialty Layers (0: Coastal Sand, 1: Alpine Granite, 2: Desert Sandstone, 3: Metropolis Concrete)
        vec2 specUV = wpMod.xz * 0.125;
        vec3 coastAlb = tSrgbToLinear(texture(uBiomeAlbArr, vec3(specUV, 0.0)).rgb);
        vec3 coastNR = texture(uBiomeNRArr, vec3(specUV, 0.0)).rgb;

        vec3 alpineAlb = tSrgbToLinear(texture(uBiomeAlbArr, vec3(specUV, 1.0)).rgb);
        vec3 alpineNR = texture(uBiomeNRArr, vec3(specUV, 1.0)).rgb;

        vec3 desertAlb;
        vec3 desertNR;
        sampleTriplanarBiomeArray(wpMod, triW, 0.0625, 2.0, desertAlb, desertNR);

        vec3 metroAlb = tSrgbToLinear(texture(uBiomeAlbArr, vec3(specUV * 1.5, 3.0)).rgb);
        vec3 metroNR = texture(uBiomeNRArr, vec3(specUV * 1.5, 3.0)).rgb;

        // Combine flat ground biome specialty over Meadow base
        vec3 baseAlb = meadowAlb;
        vec3 baseNR = meadowNR.rgb;

        // Coastal wet sand near sea level (-14m.. -4m)
        float beachMask = vBiomeWeights.x * (1.0 - smoothstep(-6.5, -2.0, worldY));
        float wetShoreMask = vBiomeWeights.x * (1.0 - smoothstep(-13.6, -11.2, worldY));
        coastAlb *= mix(1.0, 0.56, wetShoreMask);
        coastNR.z = mix(coastNR.z, 0.22, wetShoreMask);
        baseAlb = mix(baseAlb, coastAlb, beachMask);
        baseNR = mix(baseNR, coastNR, beachMask);

        // Alpine scree & snow-dusted granite on high slopes / elevation
        float alpineHighMask = vBiomeWeights.y * smoothstep(14.0, 28.0, worldY + detail12 * 6.0);
        float snowCapMask = vBiomeWeights.y * smoothstep(32.0, 48.0, worldY + macro40 * 8.0) * (1.0 - smoothstep(0.24, 0.46, worldSlope));
        vec3 alpineSnowCol = tSrgbToLinear(vec3(0.84, 0.88, 0.93));
        baseAlb = mix(baseAlb, alpineAlb, alpineHighMask);
        baseAlb = mix(baseAlb, alpineSnowCol, snowCapMask * 0.85);
        baseNR = mix(baseNR, alpineNR, alpineHighMask);

        // Desert Navajo sandstone & sandy washes
        float desertMask = vBiomeWeights.w;
        vec3 desertWashSand = tSrgbToLinear(vec3(0.74, 0.46, 0.30));
        vec3 desertFloor = mix(desertWashSand, desertAlb, 0.55 + 0.45 * smoothstep(0.15, 0.42, worldSlope));
        baseAlb = mix(baseAlb, desertFloor, desertMask);
        baseNR = mix(baseNR, desertNR, desertMask);

        // Metropolis manicured concrete verge & urban grass
        float metroConcreteMask = vBiomeWeights.z * (1.0 - smoothstep(8.0, 24.0, outsideDist));
        vec3 metroTurf = tSrgbToLinear(vec3(0.24, 0.33, 0.21)) * mix(0.85, 1.15, macro40);
        baseAlb = mix(baseAlb, mix(metroTurf, metroAlb, metroConcreteMask), vBiomeWeights.z * 0.88);
        baseNR = mix(baseNR, mix(meadowNR.rgb, metroNR, metroConcreteMask), vBiomeWeights.z * 0.85);

        // Roadside gravel strip & drainage ditch (#7A7267)
        float gravelBand = (1.0 - smoothstep(1.2, 5.2, outsideDist)) * (1.0 - vBiomeWeights.z * 0.55);
        baseAlb = mix(baseAlb, gravelAlb, gravelBand);
        baseNR = mix(baseNR, gravelNR.rgb, gravelBand);

        // Steep cliff triplanar rock blend when worldSlope > 0.42 (Desert uses Navajo sandstone cliffs!)
        float cliffSlopeMask = smoothstep(0.32, 0.52, worldSlope);
        vec3 activeCliffAlb = mix(cliffAlb, desertAlb, vBiomeWeights.w * 0.88);
        vec3 activeCliffNR = mix(cliffNR, desertNR, vBiomeWeights.w * 0.88);
        // Subtle alpine granite tint on alpine cliffs
        activeCliffAlb = mix(activeCliffAlb, alpineAlb * 0.88, vBiomeWeights.y * 0.45);

        vec3 finalAlb = mix(baseAlb, activeCliffAlb, cliffSlopeMask);
        vec3 finalNR = mix(baseNR, activeCliffNR, cliffSlopeMask);

        // Subtle macro light-dark organic ground variation + rain wetness darkening
        finalAlb *= mix(0.86, 1.14, detail12);
        float wetFlat = uWetness * (1.0 - cliffSlopeMask * 0.65);
        finalAlb *= mix(1.0, 0.68, wetFlat);

        diffuseColor.rgb *= finalAlb;
        float terrainRoughness = clamp(finalNR.z * mix(1.0, 0.38, wetFlat), 0.16, 0.98);
        vec3 terrainTangentNormal = tDecodeNormal(finalNR.xy);
        `
      )
      .replace(
        '#include <roughnessmap_fragment>',
        /* glsl */ `
        float roughnessFactor = roughness * terrainRoughness;
        `
      )
      .replace(
        '#include <normal_fragment_maps>',
        /* glsl */ `
        #include <normal_fragment_maps>
        vec3 upRef = abs(Ngeom.y) < 0.99 ? vec3(0.0, 1.0, 0.0) : vec3(0.0, 0.0, 1.0);
        vec3 T = normalize(cross(upRef, Ngeom));
        vec3 B = cross(Ngeom, T);
        vec3 perturbedWorldN = normalize(Ngeom + T * (terrainTangentNormal.x * 0.72) + B * (terrainTangentNormal.y * 0.72));
        normal = normalize((viewMatrix * vec4(perturbedWorldN, 0.0)).xyz);
        `
      );
  };

  injectCloudShadowShader(mat, 0.92);
  normalizeMaterialTextureSpaces(mat);
  return mat;
}

export class TerrainChunkSystem {
  public readonly container = new THREE.Group();
  private readonly material: THREE.MeshStandardMaterial;
  private readonly rows = new Map<number, TerrainRowBatch>();
  private readonly rowPool: TerrainRowBatch[] = [];

  private disposedTilesCount = 0;
  private mobileMode = false;

  public setMobileMode(mobile: boolean): void {
    if (this.mobileMode === mobile) return;
    this.mobileMode = mobile;
    // Rebuild active rows cleanly when switching between desktop/mobile PERF_BUDGET steps
    for (const row of this.rows.values()) {
      this.recycleRow(row);
    }
    this.rows.clear();
  }

  constructor(private readonly textures: TerrainTextureSet) {
    this.container.name = 'TerrainChunkSystem';
    this.material = createTerrainMaterial(this.textures);
  }

  public update(cameraPos: THREE.Vector3, maxRowsPerFrame = 3): void {
    const worldOffset = WorldEnvironmentState.uniforms.uWorldOffset.value;
    const camAbsZ = cameraPos.z + worldOffset.z;
    const budget = this.mobileMode ? PERF_BUDGET.mobile : PERF_BUDGET.desktop;

    // Forward is -Z: ahead (640m desktop / 420m mobile), behind (140m / 100m)
    const aheadM = budget.terrainAheadM;
    const behindM = budget.terrainBehindM;
    const minIz = Math.floor((camAbsZ - aheadM) / TERRAIN_TILE_SIZE);
    const maxIz = Math.floor((camAbsZ + behindM) / TERRAIN_TILE_SIZE);

    // Recycle any row whose nearest edge is > behindM behind camera or far out of ahead window
    for (const [iz, row] of this.rows.entries()) {
      const distBehind = row.minAbsZ - camAbsZ;
      if (distBehind > behindM || iz < minIz - 1) {
        this.recycleRow(row);
        this.rows.delete(iz);
      }
    }

    // Stream missing rows closest to camera first (cap per-frame rebuilds after startup)
    const missingIz: number[] = [];
    for (let iz = maxIz; iz >= minIz; iz--) {
      if (!this.rows.has(iz)) {
        missingIz.push(iz);
      }
    }
    missingIz.sort((a, b) => {
      const da = Math.abs((a + 0.5) * TERRAIN_TILE_SIZE - camAbsZ);
      const db = Math.abs((b + 0.5) * TERRAIN_TILE_SIZE - camAbsZ);
      return da - db;
    });

    const limit = Math.min(missingIz.length, Math.max(1, maxRowsPerFrame));
    for (let i = 0; i < limit; i++) {
      const iz = missingIz[i];
      const row = this.acquireAndPopulateRow(iz, worldOffset, budget);
      this.rows.set(iz, row);
      this.container.add(row.group);
    }
  }

  private createPooledRow(): TerrainRowBatch {
    const west = createPooledSideMesh(this.material);
    const east = createPooledSideMesh(this.material);
    const group = new THREE.Group();
    group.add(west.mesh);
    group.add(east.mesh);
    return {
      iz: 0,
      minAbsZ: 0,
      maxAbsZ: 0,
      anchorAbsX: 0,
      anchorAbsZ: 0,
      group,
      west,
      east,
      highDensityTiles: 0,
      tileCount: TERRAIN_LATERAL_TILES,
    };
  }

  private populateSide(
    side: PooledSideMesh,
    offsets: readonly number[],
    centerIx: number,
    minAbsZ: number,
    anchorAbsX: number,
    anchorAbsZ: number,
    denseRadiusM: number,
    denseSegs: number,
    outerSegs: number
  ): number {
    let vBase = 0;
    let iBase = 0;
    let denseCount = 0;
    const bounds = {
      minX: Infinity,
      minY: Infinity,
      minZ: Infinity,
      maxX: -Infinity,
      maxY: -Infinity,
      maxZ: -Infinity,
    };

    for (let k = 0; k < offsets.length; k++) {
      const ix = centerIx + offsets[k];
      const tileMinAbsX = ix * TERRAIN_TILE_SIZE;
      let highDensity = isTileNearRoad(tileMinAbsX, minAbsZ, denseRadiusM);
      if (highDensity) {
        if (denseCount < MAX_DENSE_TILES_PER_SIDE) {
          denseCount++;
        } else {
          highDensity = false;
        }
      }
      const segs = highDensity ? denseSegs : outerSegs;
      const res = writeTileIntoSideBuffer(
        side,
        tileMinAbsX,
        minAbsZ,
        anchorAbsX,
        anchorAbsZ,
        segs,
        vBase,
        iBase,
        bounds
      );
      vBase = res.nextVBase;
      iBase = res.nextIBase;
    }

    finalizeSideUpload(side, vBase, iBase, bounds);
    return denseCount;
  }

  private acquireAndPopulateRow(
    iz: number,
    worldOffset: THREE.Vector3,
    budget: (typeof PERF_BUDGET)['desktop'] | (typeof PERF_BUDGET)['mobile']
  ): TerrainRowBatch {
    const row = this.rowPool.pop() ?? this.createPooledRow();

    const minAbsZ = iz * TERRAIN_TILE_SIZE;
    const maxAbsZ = minAbsZ + TERRAIN_TILE_SIZE;
    const midAbsZ = minAbsZ + TERRAIN_TILE_SIZE * 0.5;

    const roadAtRow = getRoadSampleAtZ(midAbsZ);
    const centerIx = Math.round(roadAtRow.pos.x / TERRAIN_TILE_SIZE);
    const anchorAbsX = centerIx * TERRAIN_TILE_SIZE;
    const anchorAbsZ = minAbsZ;

    const denseSegs = Math.max(4, Math.round(TERRAIN_TILE_SIZE / budget.terrainDenseStepM));
    const outerSegs = Math.max(4, Math.round(TERRAIN_TILE_SIZE / budget.terrainOuterStepM));

    // Populate innermost road-adjacent tiles first so dense budget prioritizes road corridor
    const westDense = this.populateSide(
      row.west,
      [-1, -2, -3, -4, -5],
      centerIx,
      minAbsZ,
      anchorAbsX,
      anchorAbsZ,
      budget.terrainDenseRadiusM,
      denseSegs,
      outerSegs
    );
    const eastDense = this.populateSide(
      row.east,
      [0, 1, 2, 3, 4],
      centerIx,
      minAbsZ,
      anchorAbsX,
      anchorAbsZ,
      budget.terrainDenseRadiusM,
      denseSegs,
      outerSegs
    );

    row.iz = iz;
    row.minAbsZ = minAbsZ;
    row.maxAbsZ = maxAbsZ;
    row.anchorAbsX = anchorAbsX;
    row.anchorAbsZ = anchorAbsZ;
    row.highDensityTiles = westDense + eastDense;
    row.tileCount = TERRAIN_LATERAL_TILES;
    row.group.visible = true;
    row.group.position.set(anchorAbsX - worldOffset.x, 0, anchorAbsZ - worldOffset.z);

    return row;
  }

  private recycleRow(row: TerrainRowBatch): void {
    this.container.remove(row.group);
    row.group.visible = false;
    this.rowPool.push(row);
    this.disposedTilesCount += row.tileCount;
  }

  private destroyRow(row: TerrainRowBatch): void {
    this.container.remove(row.group);
    row.west.geo.dispose();
    row.east.geo.dispose();
  }

  public onOriginShift(shift: THREE.Vector3): void {
    for (const row of this.rows.values()) {
      row.group.position.sub(shift);
    }
  }

  public reset(): void {
    for (const row of this.rows.values()) {
      this.recycleRow(row);
    }
    this.rows.clear();
  }

  public getStats(): {
    activeRows: number;
    activeTiles: number;
    highDensityTiles: number;
    drawCalls: number;
    disposedTiles: number;
  } {
    let activeTiles = 0;
    let highDensityTiles = 0;
    let visibleRows = 0;
    for (const row of this.rows.values()) {
      activeTiles += row.tileCount;
      highDensityTiles += row.highDensityTiles;
      if (row.group.visible) visibleRows++;
    }
    return {
      activeRows: this.rows.size,
      activeTiles,
      highDensityTiles,
      drawCalls: visibleRows * 2,
      disposedTiles: this.disposedTilesCount,
    };
  }

  public dispose(): void {
    for (const row of this.rows.values()) {
      this.destroyRow(row);
    }
    this.rows.clear();
    for (let i = 0; i < this.rowPool.length; i++) {
      this.destroyRow(this.rowPool[i]);
    }
    this.rowPool.length = 0;
    this.container.removeFromParent();
    this.material.dispose();
  }
}
