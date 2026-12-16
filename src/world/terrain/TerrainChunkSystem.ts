import * as THREE from 'three';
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

export const TERRAIN_TILE_SIZE = 162;
export const TERRAIN_LATERAL_TILES = 10; // ±810m around highway centerline
export const TERRAIN_AHEAD_M = 1100;
export const TERRAIN_BEHIND_M = 250;
const SKIRT_DEPTH_M = 15.0;
const HIGH_DENSITY_STEP_M = 1.5; // within 60m of road
const LOW_DENSITY_STEP_M = 6.0; // beyond 60m of road

interface TileGridBuildResult {
  positions: Float32Array;
  normals: Float32Array;
  uvs: Float32Array;
  meta: Float32Array;
  biomes: Float32Array;
  indices: Uint32Array;
  vertexCount: number;
  indexCount: number;
  highDensity: boolean;
}

interface TerrainRowBatch {
  iz: number;
  minAbsZ: number;
  maxAbsZ: number;
  anchorAbsX: number;
  anchorAbsZ: number;
  group: THREE.Group;
  westMesh: THREE.Mesh;
  eastMesh: THREE.Mesh;
  westGeo: THREE.BufferGeometry;
  eastGeo: THREE.BufferGeometry;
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

function isTileNearRoad(tileMinX: number, tileMinZ: number): boolean {
  const half = TERRAIN_TILE_SIZE * 0.5;
  const maxX = tileMinX + TERRAIN_TILE_SIZE;
  const maxZ = tileMinZ + TERRAIN_TILE_SIZE;
  // Check center, 4 corners, and 4 edge midpoints against road corridor (threshold 72m covers 60m + curvature margin)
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
    if (p.outsideAsphaltDist <= 74.0) return true;
  }
  return false;
}

function buildSingleTileBuffers(
  tileMinAbsX: number,
  tileMinAbsZ: number,
  anchorAbsX: number,
  anchorAbsZ: number,
  highDensity: boolean
): TileGridBuildResult {
  const step = highDensity ? HIGH_DENSITY_STEP_M : LOW_DENSITY_STEP_M;
  const segs = Math.round(TERRAIN_TILE_SIZE / step); // 80 or 20
  const cols = segs + 1;
  const surfaceVertCount = cols * cols;
  const perimeterRingCount = cols * 4;
  const totalVerts = surfaceVertCount + perimeterRingCount;

  const surfaceIndexCount = segs * segs * 6;
  const skirtIndexCount = segs * 4 * 6;
  const totalIndices = surfaceIndexCount + skirtIndexCount;

  const positions = new Float32Array(totalVerts * 3);
  const normals = new Float32Array(totalVerts * 3);
  const uvs = new Float32Array(totalVerts * 2);
  const meta = new Float32Array(totalVerts * 4);
  const biomes = new Float32Array(totalVerts * 4);
  const indices = new Uint32Array(totalIndices);

  const rawHeights = new Float32Array(surfaceVertCount);
  const rawOutside = new Float32Array(surfaceVertCount);
  const rawMoisture = new Float32Array(surfaceVertCount);

  // 1. Sample deterministic WorldQuery heights (sink slightly under road deck to eliminate Z-fighting)
  for (let gz = 0; gz < cols; gz++) {
    const absZ = tileMinAbsZ + gz * step;
    const w = getBiomeBlend(absZ, tmpBiome);
    for (let gx = 0; gx < cols; gx++) {
      const absX = tileMinAbsX + gx * step;
      const vi = gz * cols + gx;
      const ts = getTerrainHeight(absX, absZ, tmpSample);
      let y = ts.height;
      if (ts.onRoad) {
        const underSink = smoothstep(0.0, -0.45, ts.outsideAsphaltDist) * 0.4;
        y = ts.roadY - 0.04 - underSink;
      }
      rawHeights[vi] = y;
      rawOutside[vi] = ts.outsideAsphaltDist;
      rawMoisture[vi] = ts.moisture;

      normals[vi * 3] = ts.normal.x;
      normals[vi * 3 + 1] = ts.normal.y;
      normals[vi * 3 + 2] = ts.normal.z;
      meta[vi * 4 + 2] = ts.slope;

      positions[vi * 3] = absX - anchorAbsX;
      positions[vi * 3 + 1] = rawHeights[vi];
      positions[vi * 3 + 2] = absZ - anchorAbsZ;

      uvs[vi * 2] = (absX % 1024) * 0.125;
      uvs[vi * 2 + 1] = (absZ % 1024) * 0.125;

      meta[vi * 4] = rawOutside[vi];
      meta[vi * 4 + 1] = rawMoisture[vi];
      meta[vi * 4 + 3] = rawHeights[vi];

      biomes[vi * 4] = w.coastal;
      biomes[vi * 4 + 1] = w.alpine;
      biomes[vi * 4 + 2] = w.metropolis;
      biomes[vi * 4 + 3] = w.desert;
    }
  }

  // 2. Surface quad indices (CCW upward-facing +Y)
  let ptr = 0;
  for (let gz = 0; gz < segs; gz++) {
    for (let gx = 0; gx < segs; gx++) {
      const a = gz * cols + gx;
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
  let skirtVertPtr = surfaceVertCount;
  const copySkirtVert = (srcIdx: number): number => {
    const dst = skirtVertPtr++;
    positions[dst * 3] = positions[srcIdx * 3];
    positions[dst * 3 + 1] = positions[srcIdx * 3 + 1] - SKIRT_DEPTH_M;
    positions[dst * 3 + 2] = positions[srcIdx * 3 + 2];

    normals[dst * 3] = normals[srcIdx * 3];
    normals[dst * 3 + 1] = normals[srcIdx * 3 + 1];
    normals[dst * 3 + 2] = normals[srcIdx * 3 + 2];

    uvs[dst * 2] = uvs[srcIdx * 2];
    uvs[dst * 2 + 1] = uvs[srcIdx * 2 + 1];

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
  for (let gx = 0; gx < cols; gx++) copySkirtVert(gx);
  for (let gx = 0; gx < segs; gx++) {
    const t0 = gx;
    const t1 = gx + 1;
    const b0 = northStart + gx;
    const b1 = northStart + gx + 1;
    indices[ptr++] = t0;
    indices[ptr++] = t1;
    indices[ptr++] = b0;
    indices[ptr++] = t1;
    indices[ptr++] = b1;
    indices[ptr++] = b0;
  }

  // Edge 1: South (gz = segs, gx = 0..segs) facing +Z
  const southStart = skirtVertPtr;
  for (let gx = 0; gx < cols; gx++) copySkirtVert(segs * cols + gx);
  for (let gx = 0; gx < segs; gx++) {
    const t0 = segs * cols + gx;
    const t1 = t0 + 1;
    const b0 = southStart + gx;
    const b1 = southStart + gx + 1;
    indices[ptr++] = t0;
    indices[ptr++] = b0;
    indices[ptr++] = t1;
    indices[ptr++] = t1;
    indices[ptr++] = b0;
    indices[ptr++] = b1;
  }

  // Edge 2: West (gx = 0, gz = 0..segs) facing -X
  const westStart = skirtVertPtr;
  for (let gz = 0; gz < cols; gz++) copySkirtVert(gz * cols);
  for (let gz = 0; gz < segs; gz++) {
    const t0 = gz * cols;
    const t1 = (gz + 1) * cols;
    const b0 = westStart + gz;
    const b1 = westStart + gz + 1;
    indices[ptr++] = t0;
    indices[ptr++] = b0;
    indices[ptr++] = t1;
    indices[ptr++] = t1;
    indices[ptr++] = b0;
    indices[ptr++] = b1;
  }

  // Edge 3: East (gx = segs, gz = 0..segs) facing +X
  const eastStart = skirtVertPtr;
  for (let gz = 0; gz < cols; gz++) copySkirtVert(gz * cols + segs);
  for (let gz = 0; gz < segs; gz++) {
    const t0 = gz * cols + segs;
    const t1 = (gz + 1) * cols + segs;
    const b0 = eastStart + gz;
    const b1 = eastStart + gz + 1;
    indices[ptr++] = t0;
    indices[ptr++] = t1;
    indices[ptr++] = b0;
    indices[ptr++] = t1;
    indices[ptr++] = b1;
    indices[ptr++] = b0;
  }

  return {
    positions,
    normals,
    uvs,
    meta,
    biomes,
    indices,
    vertexCount: totalVerts,
    indexCount: ptr,
    highDensity,
  };
}

function mergeTilesIntoGeometry(tiles: TileGridBuildResult[]): THREE.BufferGeometry {
  let totalVerts = 0;
  let totalIndices = 0;
  for (let i = 0; i < tiles.length; i++) {
    totalVerts += tiles[i].vertexCount;
    totalIndices += tiles[i].indexCount;
  }

  const pos = new Float32Array(totalVerts * 3);
  const norm = new Float32Array(totalVerts * 3);
  const uv = new Float32Array(totalVerts * 2);
  const meta = new Float32Array(totalVerts * 4);
  const biomes = new Float32Array(totalVerts * 4);
  const indices = new Uint32Array(totalIndices);

  let vOffset = 0;
  let iOffset = 0;
  for (let t = 0; t < tiles.length; t++) {
    const tile = tiles[t];
    pos.set(tile.positions, vOffset * 3);
    norm.set(tile.normals, vOffset * 3);
    uv.set(tile.uvs, vOffset * 2);
    meta.set(tile.meta, vOffset * 4);
    biomes.set(tile.biomes, vOffset * 4);

    const srcIdx = tile.indices;
    for (let j = 0; j < tile.indexCount; j++) {
      indices[iOffset + j] = srcIdx[j] + vOffset;
    }

    vOffset += tile.vertexCount;
    iOffset += tile.indexCount;
  }

  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.BufferAttribute(pos, 3));
  geo.setAttribute('normal', new THREE.BufferAttribute(norm, 3));
  geo.setAttribute('uv', new THREE.BufferAttribute(uv, 2));
  geo.setAttribute('aTerrainMeta', new THREE.BufferAttribute(meta, 4));
  geo.setAttribute('aBiomeWeights', new THREE.BufferAttribute(biomes, 4));
  geo.setIndex(new THREE.BufferAttribute(indices, 1));
  geo.computeBoundingBox();
  geo.computeBoundingSphere();
  return geo;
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
  return mat;
}

export class TerrainChunkSystem {
  public readonly container = new THREE.Group();
  private readonly material: THREE.MeshStandardMaterial;
  private readonly rows = new Map<number, TerrainRowBatch>();

  private disposedTilesCount = 0;
  private mobileMode = false;

  public setMobileMode(mobile: boolean): void {
    this.mobileMode = mobile;
  }

  constructor(private readonly textures: TerrainTextureSet) {
    this.container.name = 'TerrainChunkSystem';
    this.material = createTerrainMaterial(this.textures);
  }

  public update(cameraPos: THREE.Vector3, maxRowsPerFrame = 3): void {
    const worldOffset = WorldEnvironmentState.uniforms.uWorldOffset.value;
    const camAbsZ = cameraPos.z + worldOffset.z;

    // Forward is -Z: ahead (+1100m desktop, +520m mobile) is camAbsZ - aheadM, behind (-250m) is camAbsZ + 250
    const aheadM = this.mobileMode ? 520 : TERRAIN_AHEAD_M;
    const minIz = Math.floor((camAbsZ - aheadM) / TERRAIN_TILE_SIZE);
    const maxIz = Math.floor((camAbsZ + TERRAIN_BEHIND_M) / TERRAIN_TILE_SIZE);

    // Dispose any row whose nearest edge is > 250m behind camera (distZ > 250) or far out of ahead window
    for (const [iz, row] of this.rows.entries()) {
      const distBehind = row.minAbsZ - camAbsZ;
      if (distBehind > TERRAIN_BEHIND_M || iz < minIz - 1) {
        this.disposeRow(row);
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
      const row = this.buildRow(iz, worldOffset);
      this.rows.set(iz, row);
      this.container.add(row.group);
    }
  }

  private buildRow(iz: number, worldOffset: THREE.Vector3): TerrainRowBatch {
    const minAbsZ = iz * TERRAIN_TILE_SIZE;
    const maxAbsZ = minAbsZ + TERRAIN_TILE_SIZE;
    const midAbsZ = minAbsZ + TERRAIN_TILE_SIZE * 0.5;

    const roadAtRow = getRoadSampleAtZ(midAbsZ);
    const centerIx = Math.round(roadAtRow.pos.x / TERRAIN_TILE_SIZE);
    const anchorAbsX = centerIx * TERRAIN_TILE_SIZE;
    const anchorAbsZ = minAbsZ;

    const westTiles: TileGridBuildResult[] = [];
    const eastTiles: TileGridBuildResult[] = [];
    let highDensityCount = 0;

    for (let offset = -5; offset < 5; offset++) {
      const ix = centerIx + offset;
      const tileMinAbsX = ix * TERRAIN_TILE_SIZE;
      const highDensity = isTileNearRoad(tileMinAbsX, minAbsZ);
      if (highDensity) highDensityCount++;

      const tile = buildSingleTileBuffers(
        tileMinAbsX,
        minAbsZ,
        anchorAbsX,
        anchorAbsZ,
        highDensity
      );
      if (offset < 0) westTiles.push(tile);
      else eastTiles.push(tile);
    }

    const westGeo = mergeTilesIntoGeometry(westTiles);
    const eastGeo = mergeTilesIntoGeometry(eastTiles);

    const westMesh = new THREE.Mesh(westGeo, this.material);
    westMesh.receiveShadow = true;
    westMesh.castShadow = false;

    const eastMesh = new THREE.Mesh(eastGeo, this.material);
    eastMesh.receiveShadow = true;
    eastMesh.castShadow = false;

    const group = new THREE.Group();
    group.position.set(anchorAbsX - worldOffset.x, 0, anchorAbsZ - worldOffset.z);
    group.add(westMesh);
    group.add(eastMesh);

    return {
      iz,
      minAbsZ,
      maxAbsZ,
      anchorAbsX,
      anchorAbsZ,
      group,
      westMesh,
      eastMesh,
      westGeo,
      eastGeo,
      highDensityTiles: highDensityCount,
      tileCount: TERRAIN_LATERAL_TILES,
    };
  }

  private disposeRow(row: TerrainRowBatch): void {
    this.container.remove(row.group);
    row.westGeo.dispose();
    row.eastGeo.dispose();
    this.disposedTilesCount += row.tileCount;
  }

  public onOriginShift(shift: THREE.Vector3): void {
    for (const row of this.rows.values()) {
      row.group.position.sub(shift);
    }
  }

  public reset(): void {
    for (const row of this.rows.values()) {
      this.disposeRow(row);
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
    this.reset();
    this.container.removeFromParent();
    this.material.dispose();
  }
}
