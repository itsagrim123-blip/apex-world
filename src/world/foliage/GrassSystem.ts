import * as THREE from 'three';
import { LOOK_SPEC, PERF_BUDGET, normalizeMaterialTextureSpaces } from '../../core/PerfAndLookSpec';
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

const SLICE_LENGTH_M = 28;
const ACTIVE_SLOTS = 6; // Max 6 * 28m = 168m window around camera
const MAX_TUFTS_PER_SLOT = 10000; // Covers PERF_BUDGET.desktop.grassMaxInstances (38,000) across 4-5 active slices
const MAX_FLORA_PER_TYPE = 1500;
const BEHIND_DISPOSE_M = 250;
const Z_BANDS = 56;
const LAT_SAMPLES_PER_ROW = 260;

const QUALITY_SCALE: Record<GraphicsPreset, number> = {
  ultra: 1.0,
  high: 0.85,
  balanced: 0.65,
  performance: 0.42,
};

function copyFloat32Range(
  dst: Float32Array,
  dstOffset: number,
  src: Float32Array,
  srcOffset: number,
  length: number
): void {
  for (let i = 0; i < length; i++) {
    dst[dstOffset + i] = src[srcOffset + i];
  }
}

interface GrassSliceData {
  sliceIdx: number;
  minAbsZ: number;
  anchorAbsX: number;
  tuftCount: number;
  tuftMatrices: Float32Array;
  tuftColors: Float32Array;
  tuftSeeds: Float32Array;
  floraCounts: [number, number, number, number]; // wildflower, fern, beachGrass, sagebrush
  floraMatrices: [Float32Array, Float32Array, Float32Array, Float32Array];
  floraColors: [Float32Array, Float32Array, Float32Array, Float32Array];
  floraSeeds: [Float32Array, Float32Array, Float32Array, Float32Array];
}

interface GrassSlot {
  sliceIdx: number | null;
  mesh: THREE.InstancedMesh;
  seedAttr: THREE.InstancedBufferAttribute;
  seedArray: Float32Array;
}

function clamp01(x: number): number {
  return x < 0 ? 0 : x > 1 ? 1 : x;
}

function hash2f(ix: number, iz: number, seed = 0): number {
  let h = (Math.imul(ix, 374761393) + Math.imul(iz, 668265263) + Math.imul(seed, 1442695041)) | 0;
  h = Math.imul(h ^ (h >>> 13), 1274126177);
  return ((h ^ (h >>> 16)) >>> 0) / 4294967295;
}

function smoothNoise2D(x: number, z: number, seed = 0): number {
  const ix = Math.floor(x);
  const iz = Math.floor(z);
  const fx = x - ix;
  const fz = z - iz;
  const ux = fx * fx * (3 - 2 * fx);
  const uz = fz * fz * (3 - 2 * fz);
  const a = hash2f(ix, iz, seed);
  const b = hash2f(ix + 1, iz, seed);
  const c = hash2f(ix, iz + 1, seed);
  const d = hash2f(ix + 1, iz + 1, seed);
  return a + (b - a) * ux + (c - a) * uz + (a - b - c + d) * ux * uz;
}

function clusterFbm(x: number, z: number): number {
  return (
    smoothNoise2D(x * 0.08, z * 0.08, 17) * 0.55 +
    smoothNoise2D(x * 0.21, z * 0.21, 53) * 0.3 +
    smoothNoise2D(x * 0.48, z * 0.48, 89) * 0.15
  );
}

/**
 * Custom tapered 5-blade curved 3-segment grass tuft BufferGeometry
 * with attributes `aBladeHeight` (0..1) and `aSeed` (0..1).
 */
function createGrassTuftGeometry(): THREE.BufferGeometry {
  const blades = 5;
  const segs = 3;
  const vertsPerBlade = segs * 2 + 1; // 7
  const trisPerBlade = (segs - 1) * 2 + 1; // 5
  const totalVerts = blades * vertsPerBlade;
  const totalIndices = blades * trisPerBlade * 3;

  const positions = new Float32Array(totalVerts * 3);
  const normals = new Float32Array(totalVerts * 3);
  const bladeH = new Float32Array(totalVerts);
  const seeds = new Float32Array(totalVerts);
  const indices = new Uint16Array(totalIndices);

  let vPtr = 0;
  let iPtr = 0;

  for (let b = 0; b < blades; b++) {
    const baseAngle = (b / blades) * Math.PI * 2 + (b % 2 === 0 ? 0.18 : -0.14);
    const radialOff = 0.025 + (b % 3) * 0.022;
    const ox = Math.cos(baseAngle) * radialOff;
    const oz = Math.sin(baseAngle) * radialOff;
    const yaw = baseAngle + 0.65;
    const cosY = Math.cos(yaw);
    const sinY = Math.sin(yaw);

    const bladeHeight = 0.38 + ((b * 37) % 10) * 0.024;
    const baseHalfW = 0.024 + ((b * 19) % 5) * 0.003;
    const archLean = 0.09 + ((b * 23) % 7) * 0.018;
    const bladeSeed = ((b * 0.217 + 0.13) % 1.0);

    const baseV = vPtr;
    const nx = -sinY * 0.35;
    const nz = cosY * 0.35;

    for (let s = 0; s < segs; s++) {
      const t = s / segs;
      const y = t * bladeHeight;
      const w = baseHalfW * (1.0 - t * 0.72);
      const lean = t * t * archLean;
      const cx = ox + cosY * lean;
      const cz = oz + sinY * lean;

      // Left & right blade edge
      positions[vPtr * 3] = cx - sinY * w;
      positions[vPtr * 3 + 1] = y;
      positions[vPtr * 3 + 2] = cz + cosY * w;
      normals[vPtr * 3] = nx;
      normals[vPtr * 3 + 1] = 0.92;
      normals[vPtr * 3 + 2] = nz;
      bladeH[vPtr] = t;
      seeds[vPtr] = bladeSeed;
      vPtr++;

      positions[vPtr * 3] = cx + sinY * w;
      positions[vPtr * 3 + 1] = y;
      positions[vPtr * 3 + 2] = cz - cosY * w;
      normals[vPtr * 3] = nx;
      normals[vPtr * 3 + 1] = 0.92;
      normals[vPtr * 3 + 2] = nz;
      bladeH[vPtr] = t;
      seeds[vPtr] = bladeSeed;
      vPtr++;
    }

    // Sharp tapered tip vertex
    positions[vPtr * 3] = ox + cosY * archLean * 1.15;
    positions[vPtr * 3 + 1] = bladeHeight;
    positions[vPtr * 3 + 2] = oz + sinY * archLean * 1.15;
    normals[vPtr * 3] = nx;
    normals[vPtr * 3 + 1] = 0.98;
    normals[vPtr * 3 + 2] = nz;
    bladeH[vPtr] = 1.0;
    seeds[vPtr] = bladeSeed;
    vPtr++;

    // Lower 2 quads
    for (let s = 0; s < segs - 1; s++) {
      const a = baseV + s * 2;
      const c = a + 2;
      indices[iPtr++] = a;
      indices[iPtr++] = a + 1;
      indices[iPtr++] = c;
      indices[iPtr++] = a + 1;
      indices[iPtr++] = c + 1;
      indices[iPtr++] = c;
    }
    // Tip triangle
    const topBase = baseV + (segs - 1) * 2;
    const tip = baseV + segs * 2;
    indices[iPtr++] = topBase;
    indices[iPtr++] = topBase + 1;
    indices[iPtr++] = tip;
  }

  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.BufferAttribute(positions, 3));
  geo.setAttribute('normal', new THREE.BufferAttribute(normals, 3));
  geo.setAttribute('aBladeHeight', new THREE.BufferAttribute(bladeH, 1));
  geo.setAttribute('aSeed', new THREE.BufferAttribute(seeds, 1));
  geo.setIndex(new THREE.BufferAttribute(indices, 1));
  geo.computeBoundingSphere();
  return geo;
}

/**
 * 1. Wildflower cluster: 3 slender stems + 5-petal blossom crowns
 */
function createWildflowerGeometry(): THREE.BufferGeometry {
  const pos: number[] = [];
  const norm: number[] = [];
  const hAttr: number[] = [];
  const sAttr: number[] = [];
  const idx: number[] = [];

  const stems = 3;
  for (let st = 0; st < stems; st++) {
    const angle = (st / stems) * Math.PI * 2 + 0.4;
    const tx = Math.cos(angle) * 0.08;
    const tz = Math.sin(angle) * 0.08;
    const topY = 0.36 + st * 0.06;
    const seed = (st * 0.31 + 0.17) % 1;

    // Slender stem quad
    const base = pos.length / 3;
    const w = 0.012;
    pos.push(-w, 0, 0, w, 0, 0, tx - w * 0.6, topY, tz, tx + w * 0.6, topY, tz);
    for (let k = 0; k < 4; k++) {
      norm.push(0, 0.9, 0.3);
      hAttr.push(k < 2 ? 0 : 0.9);
      sAttr.push(seed);
    }
    idx.push(base, base + 1, base + 2, base + 1, base + 3, base + 2);

    // 5-petal star blossom at stem apex
    const petals = 5;
    const cIdx = pos.length / 3;
    pos.push(tx, topY + 0.01, tz);
    norm.push(0, 1, 0);
    hAttr.push(1.0);
    sAttr.push(seed);

    for (let p = 0; p < petals; p++) {
      const a0 = (p / petals) * Math.PI * 2;
      const a1 = a0 + 0.52;
      const r = 0.065;
      const pIdx = pos.length / 3;
      pos.push(
        tx + Math.cos(a0) * r, topY + 0.028, tz + Math.sin(a0) * r,
        tx + Math.cos(a1) * r, topY + 0.028, tz + Math.sin(a1) * r
      );
      norm.push(0, 1, 0, 0, 1, 0);
      hAttr.push(1.0, 1.0);
      sAttr.push(seed, seed);
      idx.push(cIdx, pIdx, pIdx + 1);
    }
  }

  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3));
  geo.setAttribute('normal', new THREE.Float32BufferAttribute(norm, 3));
  geo.setAttribute('aBladeHeight', new THREE.Float32BufferAttribute(hAttr, 1));
  geo.setAttribute('aSeed', new THREE.Float32BufferAttribute(sAttr, 1));
  geo.setIndex(idx);
  geo.computeBoundingSphere();
  return geo;
}

/**
 * 2. Valley Fern: 6 arched pinnate fronds radiating outward
 */
function createFernGeometry(): THREE.BufferGeometry {
  const pos: number[] = [];
  const norm: number[] = [];
  const hAttr: number[] = [];
  const sAttr: number[] = [];
  const idx: number[] = [];

  const fronds = 6;
  const segs = 3;
  for (let f = 0; f < fronds; f++) {
    const angle = (f / fronds) * Math.PI * 2 + (f % 2) * 0.22;
    const cosA = Math.cos(angle);
    const sinA = Math.sin(angle);
    const px = -sinA;
    const pz = cosA;
    const len = 0.55 + (f % 2) * 0.14;
    const seed = (f * 0.19) % 1;
    const base = pos.length / 3;

    for (let s = 0; s <= segs; s++) {
      const t = s / segs;
      const r = t * len;
      const y = 0.06 + Math.sin(t * Math.PI * 0.72) * 0.34 - t * t * 0.14;
      const w = Math.sin(Math.max(0.12, t) * Math.PI * 0.9) * 0.13;
      const cx = cosA * r;
      const cz = sinA * r;
      pos.push(cx - px * w, y, cz - pz * w, cx + px * w, y, cz + pz * w);
      norm.push(0, 1, 0, 0, 1, 0);
      hAttr.push(t, t);
      sAttr.push(seed, seed);
    }
    for (let s = 0; s < segs; s++) {
      const a = base + s * 2;
      const b = a + 2;
      idx.push(a, a + 1, b, a + 1, b + 1, b);
    }
  }

  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3));
  geo.setAttribute('normal', new THREE.Float32BufferAttribute(norm, 3));
  geo.setAttribute('aBladeHeight', new THREE.Float32BufferAttribute(hAttr, 1));
  geo.setAttribute('aSeed', new THREE.Float32BufferAttribute(sAttr, 1));
  geo.setIndex(idx);
  geo.computeBoundingSphere();
  return geo;
}

/**
 * 3. Coastal Beach Grass: tall arching sea-oat plumes
 */
function createBeachGrassGeometry(): THREE.BufferGeometry {
  const pos: number[] = [];
  const norm: number[] = [];
  const hAttr: number[] = [];
  const sAttr: number[] = [];
  const idx: number[] = [];

  const blades = 6;
  const segs = 3;
  for (let b = 0; b < blades; b++) {
    const angle = (b / blades) * Math.PI * 2 + 0.3;
    const cosA = Math.cos(angle);
    const sinA = Math.sin(angle);
    const px = -sinA;
    const pz = cosA;
    const height = 0.72 + (b % 3) * 0.14;
    const arch = 0.24 + (b % 2) * 0.12;
    const seed = (b * 0.27) % 1;
    const base = pos.length / 3;

    for (let s = 0; s < segs; s++) {
      const t = s / segs;
      const r = t * t * arch;
      const y = t * height;
      const w = 0.022 * (1 - t * 0.65);
      const cx = cosA * r;
      const cz = sinA * r;
      pos.push(cx - px * w, y, cz - pz * w, cx + px * w, y, cz + pz * w);
      norm.push(cosA * 0.3, 0.94, sinA * 0.3, cosA * 0.3, 0.94, sinA * 0.3);
      hAttr.push(t, t);
      sAttr.push(seed, seed);
    }
    pos.push(cosA * arch * 1.35, height * 0.94, sinA * arch * 1.35);
    norm.push(cosA * 0.4, 0.9, sinA * 0.4);
    hAttr.push(1.0);
    sAttr.push(seed);

    for (let s = 0; s < segs - 1; s++) {
      const a = base + s * 2;
      const c = a + 2;
      idx.push(a, a + 1, c, a + 1, c + 1, c);
    }
    const tb = base + (segs - 1) * 2;
    const tip = base + segs * 2;
    idx.push(tb, tb + 1, tip);
  }

  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3));
  geo.setAttribute('normal', new THREE.Float32BufferAttribute(norm, 3));
  geo.setAttribute('aBladeHeight', new THREE.Float32BufferAttribute(hAttr, 1));
  geo.setAttribute('aSeed', new THREE.Float32BufferAttribute(sAttr, 1));
  geo.setIndex(idx);
  geo.computeBoundingSphere();
  return geo;
}

/**
 * 4. Desert Sagebrush: gnarled multi-tuft woody scrub cluster
 */
function createSagebrushGeometry(): THREE.BufferGeometry {
  const pos: number[] = [];
  const norm: number[] = [];
  const hAttr: number[] = [];
  const sAttr: number[] = [];
  const idx: number[] = [];

  const sprigs = 7;
  for (let sp = 0; sp < sprigs; sp++) {
    const angle = (sp / sprigs) * Math.PI * 2 + 0.15;
    const cosA = Math.cos(angle);
    const sinA = Math.sin(angle);
    const px = -sinA;
    const pz = cosA;
    const rOut = 0.18 + (sp % 3) * 0.08;
    const h = 0.34 + (sp % 3) * 0.12;
    const seed = (sp * 0.23) % 1;

    // Crossed leafy sprig cards at branch tips
    for (let card = 0; card < 2; card++) {
      const base = pos.length / 3;
      const w = card === 0 ? 0.15 : 0.11;
      const cx = cosA * rOut * 0.55;
      const cz = sinA * rOut * 0.55;
      const ux = card === 0 ? px : cosA;
      const uz = card === 0 ? pz : sinA;

      pos.push(
        0, 0.02, 0,
        cx + ux * w, h * 0.55, cz + uz * w,
        cx - ux * w, h * 0.55, cz - uz * w,
        cosA * rOut, h, sinA * rOut
      );
      for (let k = 0; k < 4; k++) {
        norm.push(cosA * 0.4, 0.9, sinA * 0.4);
        hAttr.push(k === 0 ? 0 : k < 3 ? 0.55 : 1.0);
        sAttr.push(seed);
      }
      idx.push(base, base + 1, base + 3, base, base + 3, base + 2);
    }
  }

  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3));
  geo.setAttribute('normal', new THREE.Float32BufferAttribute(norm, 3));
  geo.setAttribute('aBladeHeight', new THREE.Float32BufferAttribute(hAttr, 1));
  geo.setAttribute('aSeed', new THREE.Float32BufferAttribute(sAttr, 1));
  geo.setIndex(idx);
  geo.computeBoundingSphere();
  return geo;
}

function createFoliageWindMaterial(fadeStartM: number, fadeEndM: number): THREE.MeshStandardMaterial {
  const mat = new THREE.MeshStandardMaterial({
    color: '#ffffff',
    roughness: 0.78,
    metalness: 0.0,
    side: THREE.DoubleSide,
    envMapIntensity: 0.55,
  });
  normalizeMaterialTextureSpaces(mat);

  mat.customProgramCacheKey = () => `apex_foliage_wind_${fadeStartM}_${fadeEndM}`;

  const fadeStartUniform = { value: fadeStartM };
  const fadeEndUniform = { value: fadeEndM };
  mat.userData.uFadeStart = fadeStartUniform;
  mat.userData.uFadeEnd = fadeEndUniform;

  mat.onBeforeCompile = (shader) => {
    WorldEnvironmentState.bindUniforms(shader.uniforms);
    shader.uniforms.uFadeStart = fadeStartUniform;
    shader.uniforms.uFadeEnd = fadeEndUniform;
    shader.uniforms.uBacklitStrength = { value: LOOK_SPEC.foliage.foliageBacklitStrength };

    shader.vertexShader = shader.vertexShader
      .replace(
        '#include <common>',
        /* glsl */ `
        #include <common>
        attribute float aBladeHeight;
        attribute float aSeed;
        attribute float aInstanceSeed;
        uniform float uTime;
        uniform vec3 uWorldOffset;
        uniform vec2 uWindDirection;
        uniform float uWindSpeed;
        uniform vec3 uPlayerPosition;
        uniform vec3 uPlayerVelocity;
        uniform float uPlayerSpeedMps;
        uniform float uFadeStart;
        uniform float uFadeEnd;

        varying float vBladeHeight;
        varying float vSeed;
        `
      )
      .replace(
        '#include <begin_vertex>',
        /* glsl */ `
        #include <begin_vertex>
        vBladeHeight = aBladeHeight;
        vSeed = fract(aSeed + aInstanceSeed);

        vec4 instLocalOrigin = vec4(0.0, 0.0, 0.0, 1.0);
        mat3 instBasis = mat3(modelMatrix);
        #ifdef USE_INSTANCING
          instLocalOrigin = instanceMatrix * instLocalOrigin;
          instBasis = instBasis * mat3(instanceMatrix);
        #endif
        vec3 localBase = (modelMatrix * instLocalOrigin).xyz;

        // Distance fade-down between 50m and 65m so grass melts smoothly into terrain
        float camDistXZ = length(localBase.xz - cameraPosition.xz);
        float distFade = 1.0 - smoothstep(uFadeStart, uFadeEnd, camDistXZ);
        transformed *= distFade;

        if (distFade > 0.002 && aBladeHeight > 0.001) {
          float bend = aBladeHeight * aBladeHeight;
          vec2 absXZ = localBase.xz + uWorldOffset.xz;

          // Traveling macro wind waves + micro flutter scaled by uWindSpeed
          float wavePhase = dot(absXZ * 0.06, uWindDirection) - uTime * 2.2;
          float gustWave = sin(wavePhase) * 0.65 + cos(wavePhase * 1.7 + absXZ.x * 0.03) * 0.35;
          float microFlutter = sin(uTime * (4.8 + vSeed * 3.4) + vSeed * 6.283) * 0.25;

          float windAmp = (0.14 + uWindSpeed * 0.34) * bend * distFade;
          vec2 windDispXZ = uWindDirection * ((gustWave * 0.65 + 0.35 + microFlutter) * windAmp);
          windDispXZ.x += cos(uTime * 3.1 + vSeed * 12.0) * 0.05 * uWindSpeed * bend * distFade;

          // Aerodynamic Player Car Wake within 5.5m of uPlayerPosition
          vec2 toGrass = localBase.xz - uPlayerPosition.xz;
          float carDist = length(toGrass);
          float wakeStrength = 0.0;
          vec2 wakeDispXZ = vec2(0.0);
          if (carDist < 5.5 && uPlayerSpeedMps > 2.5) {
            float speedNorm = clamp((uPlayerSpeedMps - 2.0) / 36.0, 0.0, 1.0);
            float radialFade = smoothstep(5.5, 0.9, carDist);
            wakeStrength = radialFade * speedNorm * bend * distFade;

            vec2 outDir = carDist > 0.02 ? toGrass / carDist : vec2(1.0, 0.0);
            float velLen = length(uPlayerVelocity.xz);
            vec2 slipDir = velLen > 0.5 ? (uPlayerVelocity.xz / velLen) : vec2(0.0, -1.0);
            // Push outward radially and backward along slipstream
            wakeDispXZ = (outDir * 0.85 - slipDir * 0.55) * wakeStrength * 0.72;
          }

          vec3 worldDisp = vec3(
            windDispXZ.x + wakeDispXZ.x,
            -(abs(windDispXZ.x) + abs(windDispXZ.y)) * 0.24 - wakeStrength * 0.34,
            windDispXZ.y + wakeDispXZ.y
          );
          transformed += inverse(instBasis) * worldDisp;
        }
        `
      );

    shader.fragmentShader = shader.fragmentShader
      .replace(
        '#include <common>',
        /* glsl */ `
        #include <common>
        uniform vec3 uSunDirection;
        uniform vec3 uSunColor;
        uniform float uNightFactor;
        uniform float uBacklitStrength;
        varying float vBladeHeight;
        varying float vSeed;
        `
      )
      .replace(
        '#include <color_fragment>',
        /* glsl */ `
        #include <color_fragment>
        // Root AO darkening (0.35x at base -> 1.0x at sunlit tips)
        float rootAO = mix(0.35, 1.0, smoothstep(0.0, 0.72, vBladeHeight));
        diffuseColor.rgb *= rootAO;
        // Subtle sunlit tip warmth
        diffuseColor.rgb *= mix(vec3(0.92, 0.95, 0.9), vec3(1.12, 1.08, 0.92), vBladeHeight * 0.55);
        `
      )
      .replace(
        '#include <emissivemap_fragment>',
        /* glsl */ `
        #include <emissivemap_fragment>
        // Sun-facing subsurface backlit translucency
        vec3 viewDirW = normalize((vec4(normalize(vViewPosition), 0.0) * viewMatrix).xyz);
        float backScatter = pow(max(0.0, dot(viewDirW, -normalize(uSunDirection))), 3.0);
        float tipTranslucency = (0.25 + 0.75 * vBladeHeight) * (1.0 - uNightFactor * 0.85);
        totalEmissiveRadiance += diffuseColor.rgb * uSunColor * (backScatter * tipTranslucency * uBacklitStrength);
        `
      );
  };

  return mat;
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

const tmpRoadSample: WorldRoadSample = {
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

const tmpRoadMin: WorldRoadSample = {
  ...tmpRoadSample,
  pos: new THREE.Vector3(),
  tangent: new THREE.Vector3(0, 0, -1),
  right: new THREE.Vector3(1, 0, 0),
  normal: new THREE.Vector3(0, 1, 0),
};
const tmpRoadMax: WorldRoadSample = {
  ...tmpRoadSample,
  pos: new THREE.Vector3(),
  tangent: new THREE.Vector3(0, 0, -1),
  right: new THREE.Vector3(1, 0, 0),
  normal: new THREE.Vector3(0, 1, 0),
};

export class GrassSystem {
  public readonly container = new THREE.Group();

  private readonly grassGeo: THREE.BufferGeometry;
  private readonly floraGeos: [
    THREE.BufferGeometry,
    THREE.BufferGeometry,
    THREE.BufferGeometry,
    THREE.BufferGeometry
  ];
  private readonly grassMat: THREE.MeshStandardMaterial;
  private readonly floraMat: THREE.MeshStandardMaterial;

  private readonly grassSlots: GrassSlot[] = [];
  private readonly floraMeshes: THREE.InstancedMesh[] = [];
  private readonly floraSeedAttrs: THREE.InstancedBufferAttribute[] = [];
  private readonly floraSeedArrays: Float32Array[] = [];
  private readonly sliceCache = new Map<number, GrassSliceData>();

  private activeTuftsTotal = 0;
  private activeFloraTotal = 0;
  private lastMinSlice = Number.NaN;
  private lastMaxSlice = Number.NaN;
  private lastScaleBucket = -1;
  private lastQuality: GraphicsPreset = 'high';
  private lastIsMobile = false;
  private mobileMode = false;

  private readonly floraCountsAgg = new Int32Array(4);
  private readonly zBandBaseZ = new Float32Array(Z_BANDS);
  private readonly zBandRoadX = new Float32Array(Z_BANDS);
  private readonly zBandRightX = new Float32Array(Z_BANDS);
  private readonly zBandHalfDrivable = new Float32Array(Z_BANDS);
  private readonly zBandIsTunnel = new Uint8Array(Z_BANDS);
  private readonly zBandBiomeDensity = new Float32Array(Z_BANDS);
  private readonly zBandMetroW = new Float32Array(Z_BANDS);
  private readonly zBandAlpineW = new Float32Array(Z_BANDS);
  private readonly zBandDesertW = new Float32Array(Z_BANDS);
  private readonly zBandCoastalW = new Float32Array(Z_BANDS);

  private readonly tmpMat4 = new THREE.Matrix4();
  private readonly tmpQuat = new THREE.Quaternion();
  private readonly tmpEuler = new THREE.Euler();
  private readonly tmpPos = new THREE.Vector3();
  private readonly tmpScale = new THREE.Vector3();
  private readonly tmpColor = new THREE.Color();
  private readonly tmpAltColor = new THREE.Color();

  // Muted naturalistic palette (zero neon greens)
  private readonly colLushMeadow = new THREE.Color('#4A5D36');
  private readonly colOliveGrass = new THREE.Color('#6B7042');
  private readonly colDryStraw = new THREE.Color('#8C7A4B');
  private readonly colAlpineSedge = new THREE.Color('#415636');
  private readonly colMetroTurf = new THREE.Color('#3F5432');
  private readonly colDesertScrub = new THREE.Color('#7C764D');

  private readonly colFlowerPoppy = new THREE.Color('#D98026');
  private readonly colFlowerLupine = new THREE.Color('#6F63B8');
  private readonly colFlowerDaisy = new THREE.Color('#E3DEC6');
  private readonly colFern = new THREE.Color('#365229');
  private readonly colBeachGrass = new THREE.Color('#9E905E');
  private readonly colSagebrush = new THREE.Color('#6F7E6A');

  public setMobileMode(mobile: boolean): void {
    if (this.mobileMode === mobile) return;
    this.mobileMode = mobile;
    this.lastMinSlice = Number.NaN;
  }

  constructor() {
    this.container.name = 'GrassSystem';

    this.grassGeo = createGrassTuftGeometry();
    this.floraGeos = [
      createWildflowerGeometry(),
      createFernGeometry(),
      createBeachGrassGeometry(),
      createSagebrushGeometry(),
    ];

    this.grassMat = createFoliageWindMaterial(
      PERF_BUDGET.desktop.grassFadeStartM,
      PERF_BUDGET.desktop.grassFadeEndM
    );
    this.floraMat = createFoliageWindMaterial(
      PERF_BUDGET.desktop.grassFadeStartM + 2,
      PERF_BUDGET.desktop.grassFadeEndM + 4
    );

    // Pooled 6 chunked InstancedMesh slots
    const initColor = new THREE.Color(1, 1, 1);
    for (let s = 0; s < ACTIVE_SLOTS; s++) {
      const seedArray = new Float32Array(MAX_TUFTS_PER_SLOT);
      const seedAttr = new THREE.InstancedBufferAttribute(seedArray, 1);
      seedAttr.setUsage(THREE.DynamicDrawUsage);

      const geo = this.grassGeo.clone();
      geo.setAttribute('aInstanceSeed', seedAttr);

      const im = new THREE.InstancedMesh(geo, this.grassMat, MAX_TUFTS_PER_SLOT);
      im.count = 0;
      im.visible = false;
      im.receiveShadow = true;
      im.castShadow = false;
      im.frustumCulled = true;
      im.boundingSphere = new THREE.Sphere(new THREE.Vector3(0, 4, SLICE_LENGTH_M * 0.5), 95);
      im.setColorAt(0, initColor);
      if (im.instanceColor) im.instanceColor.setUsage(THREE.DynamicDrawUsage);
      im.instanceMatrix.setUsage(THREE.DynamicDrawUsage);

      this.container.add(im);
      this.grassSlots.push({ sliceIdx: null, mesh: im, seedAttr, seedArray });
    }

    // Pooled 4 InstancedMeshes for wildflowers, valley ferns, beach grass, and sagebrush
    const maxFloraPool = MAX_FLORA_PER_TYPE;
    for (let t = 0; t < 4; t++) {
      const seedArray = new Float32Array(maxFloraPool);
      const seedAttr = new THREE.InstancedBufferAttribute(seedArray, 1);
      seedAttr.setUsage(THREE.DynamicDrawUsage);

      const geo = this.floraGeos[t].clone();
      geo.setAttribute('aInstanceSeed', seedAttr);

      const im = new THREE.InstancedMesh(geo, this.floraMat, maxFloraPool);
      im.count = 0;
      im.visible = false;
      im.receiveShadow = true;
      im.castShadow = false;
      im.frustumCulled = false;
      im.setColorAt(0, initColor);
      if (im.instanceColor) im.instanceColor.setUsage(THREE.DynamicDrawUsage);
      im.instanceMatrix.setUsage(THREE.DynamicDrawUsage);

      this.container.add(im);
      this.floraMeshes.push(im);
      this.floraSeedAttrs.push(seedAttr);
      this.floraSeedArrays.push(seedArray);
    }
  }

  public update(
    cameraPos: THREE.Vector3,
    quality: GraphicsPreset = 'high',
    densityScale = 1.0,
    radiusM = PERF_BUDGET.desktop.grassFadeEndM
  ): void {
    const worldOffset = WorldEnvironmentState.uniforms.uWorldOffset.value;
    const camAbsZ = cameraPos.z + worldOffset.z;

    const scaleClamped = THREE.MathUtils.clamp(densityScale, 0.15, 1.0);
    const isMobileBudget = this.mobileMode || scaleClamped <= 0.55;
    const platformBudget = isMobileBudget ? PERF_BUDGET.mobile : PERF_BUDGET.desktop;

    const fadeEnd = isMobileBudget
      ? THREE.MathUtils.clamp(radiusM, 20, platformBudget.grassFadeEndM)
      : THREE.MathUtils.clamp(radiusM, 28, platformBudget.grassFadeEndM);
    const fadeStart = isMobileBudget
      ? Math.min(platformBudget.grassFadeStartM, Math.max(12, fadeEnd - 12))
      : Math.min(platformBudget.grassFadeStartM, Math.max(16, fadeEnd - 16));

    if (this.grassMat.userData.uFadeStart) this.grassMat.userData.uFadeStart.value = fadeStart;
    if (this.grassMat.userData.uFadeEnd) this.grassMat.userData.uFadeEnd.value = fadeEnd;
    if (this.floraMat.userData.uFadeStart) this.floraMat.userData.uFadeStart.value = fadeStart;
    if (this.floraMat.userData.uFadeEnd) this.floraMat.userData.uFadeEnd.value = fadeEnd;

    const minSlice = Math.floor((camAbsZ - fadeEnd) / SLICE_LENGTH_M);
    const maxSlice = Math.floor((camAbsZ + fadeEnd) / SLICE_LENGTH_M);
    const activeSlotCount = Math.min(ACTIVE_SLOTS, Math.max(1, maxSlice - minSlice + 1));
    const activeFloraTypes = scaleClamped <= 0.25 ? 1 : isMobileBudget ? 2 : 4;

    const scaleBucket = Math.round(scaleClamped * 100);
    const slicesChanged = minSlice !== this.lastMinSlice || maxSlice !== this.lastMaxSlice;
    if (slicesChanged) {
      for (const idx of this.sliceCache.keys()) {
        const distBehind = idx * SLICE_LENGTH_M - camAbsZ;
        if (distBehind > BEHIND_DISPOSE_M || idx < minSlice - 8) {
          this.sliceCache.delete(idx);
        }
      }
    }

    if (
      !slicesChanged &&
      quality === this.lastQuality &&
      scaleBucket === this.lastScaleBucket &&
      isMobileBudget === this.lastIsMobile
    ) {
      return;
    }

    this.lastMinSlice = minSlice;
    this.lastMaxSlice = maxSlice;
    this.lastQuality = quality;
    this.lastScaleBucket = scaleBucket;
    this.lastIsMobile = isMobileBudget;

    const effectiveScale = isMobileBudget
      ? clamp01(scaleClamped / 0.37)
      : Math.min(scaleClamped, QUALITY_SCALE[quality]);
    const totalInstanceBudget = Math.min(
      platformBudget.grassMaxInstances,
      Math.max(1500, Math.round(platformBudget.grassMaxInstances * effectiveScale))
    );
    const floraBudgetTotal = Math.min(
      MAX_FLORA_PER_TYPE * activeFloraTypes,
      Math.round(totalInstanceBudget * 0.11)
    );
    const tuftBudgetTotal = totalInstanceBudget - floraBudgetTotal;
    const perSliceTuftCap = Math.min(
      MAX_TUFTS_PER_SLOT,
      Math.floor(tuftBudgetTotal / activeSlotCount)
    );
    const perTypeFloraCap = Math.min(
      MAX_FLORA_PER_TYPE,
      Math.floor(floraBudgetTotal / activeFloraTypes)
    );

    let totalTufts = 0;
    this.floraCountsAgg[0] = 0;
    this.floraCountsAgg[1] = 0;
    this.floraCountsAgg[2] = 0;
    this.floraCountsAgg[3] = 0;

    for (let slotIdx = 0; slotIdx < ACTIVE_SLOTS; slotIdx++) {
      const slot = this.grassSlots[slotIdx];
      if (slotIdx >= activeSlotCount) {
        slot.sliceIdx = null;
        slot.mesh.count = 0;
        slot.mesh.visible = false;
        continue;
      }

      const targetSliceIdx = minSlice + slotIdx;
      let slice = this.sliceCache.get(targetSliceIdx);
      if (!slice) {
        slice = this.generateSlice(targetSliceIdx);
        this.sliceCache.set(targetSliceIdx, slice);
      }

      const count = Math.min(slice.tuftCount, perSliceTuftCap);
      slot.sliceIdx = targetSliceIdx;
      slot.mesh.position.set(
        slice.anchorAbsX - worldOffset.x,
        0,
        slice.minAbsZ - worldOffset.z
      );

      if (count > 0) {
        copyFloat32Range(
          slot.mesh.instanceMatrix.array as Float32Array,
          0,
          slice.tuftMatrices,
          0,
          count * 16
        );
        slot.mesh.instanceMatrix.needsUpdate = true;
        if (slot.mesh.instanceColor) {
          copyFloat32Range(
            slot.mesh.instanceColor.array as Float32Array,
            0,
            slice.tuftColors,
            0,
            count * 3
          );
          slot.mesh.instanceColor.needsUpdate = true;
        }
        copyFloat32Range(slot.seedArray, 0, slice.tuftSeeds, 0, count);
        slot.seedAttr.needsUpdate = true;
      }

      slot.mesh.count = count;
      slot.mesh.visible = count > 0;
      slot.mesh.boundingSphere!.center.set(0, 4, SLICE_LENGTH_M * 0.5);
      slot.mesh.boundingSphere!.radius = 95;
      totalTufts += count;

      // Aggregate understory flora into the 4 pooled InstancedMeshes
      const offsetLocalX = slice.anchorAbsX - worldOffset.x;
      const offsetLocalZ = slice.minAbsZ - worldOffset.z;
      const perSliceFloraCap = Math.max(1, Math.floor(perTypeFloraCap / activeSlotCount) + 40);
      for (let f = 0; f < activeFloraTypes; f++) {
        const fCount = Math.min(slice.floraCounts[f], perSliceFloraCap);
        const dstBase = this.floraCountsAgg[f];
        const addCount = Math.min(fCount, perTypeFloraCap - dstBase);
        if (addCount <= 0) continue;

        const dstMatArr = this.floraMeshes[f].instanceMatrix.array as Float32Array;
        const srcMatArr = slice.floraMatrices[f];
        for (let i = 0; i < addCount; i++) {
          const sOff = i * 16;
          const dOff = (dstBase + i) * 16;
          for (let k = 0; k < 16; k++) dstMatArr[dOff + k] = srcMatArr[sOff + k];
          dstMatArr[dOff + 12] += offsetLocalX;
          dstMatArr[dOff + 14] += offsetLocalZ;
        }

        if (this.floraMeshes[f].instanceColor) {
          copyFloat32Range(
            this.floraMeshes[f].instanceColor!.array as Float32Array,
            dstBase * 3,
            slice.floraColors[f],
            0,
            addCount * 3
          );
        }
        copyFloat32Range(this.floraSeedArrays[f], dstBase, slice.floraSeeds[f], 0, addCount);
        this.floraCountsAgg[f] += addCount;
      }
    }

    let totalFlora = 0;
    for (let f = 0; f < 4; f++) {
      const im = this.floraMeshes[f];
      im.count = f < activeFloraTypes ? this.floraCountsAgg[f] : 0;
      im.visible = im.count > 0;
      if (im.count > 0) {
        im.instanceMatrix.needsUpdate = true;
        if (im.instanceColor) im.instanceColor.needsUpdate = true;
        this.floraSeedAttrs[f].needsUpdate = true;
      }
      totalFlora += im.count;
    }

    this.activeTuftsTotal = totalTufts;
    this.activeFloraTotal = totalFlora;
  }

  private generateSlice(sliceIdx: number): GrassSliceData {
    const minAbsZ = sliceIdx * SLICE_LENGTH_M;
    const midAbsZ = minAbsZ + SLICE_LENGTH_M * 0.5;
    const midRoad = getRoadSampleAtZ(midAbsZ, tmpRoadSample);
    const anchorAbsX = midRoad.pos.x;

    // Evaluate exact 2.0m terrain quad lattice across the road corridor for 100% surface-snapped placement
    const minRoad = getRoadSampleAtZ(minAbsZ, tmpRoadMin);
    const maxRoad = getRoadSampleAtZ(minAbsZ + SLICE_LENGTH_M, tmpRoadMax);

    const minRoadX = Math.min(minRoad.pos.x, midRoad.pos.x, maxRoad.pos.x);
    const maxRoadX = Math.max(minRoad.pos.x, midRoad.pos.x, maxRoad.pos.x);

    const gridStep = 2.0;
    const gridMinX = Math.floor((minRoadX - 66) / gridStep) * gridStep;
    const gridMaxX = Math.ceil((maxRoadX + 66) / gridStep) * gridStep;
    const gridMinZ = Math.floor(minAbsZ / gridStep) * gridStep;
    const gridMaxZ = Math.ceil((minAbsZ + SLICE_LENGTH_M) / gridStep) * gridStep;

    const cols = Math.round((gridMaxX - gridMinX) / gridStep) + 1;
    const rows = Math.round((gridMaxZ - gridMinZ) / gridStep) + 1;
    const cellCount = cols * rows;

    const gHeight = new Float32Array(cellCount);
    const gSlope = new Float32Array(cellCount);
    const gMoist = new Float32Array(cellCount);
    const gOutDist = new Float32Array(cellCount);
    const gBlocked = new Uint8Array(cellCount);

    for (let rz = 0; rz < rows; rz++) {
      const az = gridMinZ + rz * gridStep;
      for (let rx = 0; rx < cols; rx++) {
        const ax = gridMinX + rx * gridStep;
        const idx = rz * cols + rx;
        const ts = getTerrainHeight(ax, az, tmpSample);
        gHeight[idx] = ts.height;
        gSlope[idx] = ts.slope;
        gMoist[idx] = ts.moisture;
        gOutDist[idx] = ts.outsideAsphaltDist;
        const underwater = ts.height < COASTAL_OCEAN_Y + 0.45;
        const underBridgeRiver = ts.isBridge && ts.height < ts.roadY - 15.5;
        const inTunnelZone = ts.isTunnel && ts.outsideAsphaltDist < 6.0;
        if (ts.onRoad || ts.outsideAsphaltDist <= 0.35 || underwater || underBridgeRiver || inTunnelZone) {
          gBlocked[idx] = 1;
        }
      }
    }

    const tuftMatrices = new Float32Array(MAX_TUFTS_PER_SLOT * 16);
    const tuftColors = new Float32Array(MAX_TUFTS_PER_SLOT * 3);
    const tuftSeeds = new Float32Array(MAX_TUFTS_PER_SLOT);

    const floraPerSliceCap = Math.floor(MAX_FLORA_PER_TYPE / 2);
    const floraMatrices: [Float32Array, Float32Array, Float32Array, Float32Array] = [
      new Float32Array(floraPerSliceCap * 16),
      new Float32Array(floraPerSliceCap * 16),
      new Float32Array(floraPerSliceCap * 16),
      new Float32Array(floraPerSliceCap * 16),
    ];
    const floraColors: [Float32Array, Float32Array, Float32Array, Float32Array] = [
      new Float32Array(floraPerSliceCap * 3),
      new Float32Array(floraPerSliceCap * 3),
      new Float32Array(floraPerSliceCap * 3),
      new Float32Array(floraPerSliceCap * 3),
    ];
    const floraSeeds: [Float32Array, Float32Array, Float32Array, Float32Array] = [
      new Float32Array(floraPerSliceCap),
      new Float32Array(floraPerSliceCap),
      new Float32Array(floraPerSliceCap),
      new Float32Array(floraPerSliceCap),
    ];
    const floraCounts: [number, number, number, number] = [0, 0, 0, 0];

    let tuftCount = 0;

    // Precompute 56 Z-band road & biome samples so outer lateral pass yields stripe-free density truncation
    const bandStepZ = SLICE_LENGTH_M / Z_BANDS;
    for (let zb = 0; zb < Z_BANDS; zb++) {
      const baseZ = minAbsZ + (zb + 0.5) * bandStepZ;
      this.zBandBaseZ[zb] = baseZ;
      const sp = getRoadSampleAtZ(baseZ, tmpRoadSample);
      this.zBandIsTunnel[zb] = sp.isTunnel ? 1 : 0;
      this.zBandRoadX[zb] = sp.pos.x;
      this.zBandRightX[zb] = sp.right.x;
      this.zBandHalfDrivable[zb] = sp.halfAsphaltWidth + sp.shoulderWidth;

      const w = getBiomeBlend(baseZ, tmpBiome);
      this.zBandMetroW[zb] = w.metropolis;
      this.zBandAlpineW[zb] = w.alpine;
      this.zBandDesertW[zb] = w.desert;
      this.zBandCoastalW[zb] = w.coastal;
      this.zBandBiomeDensity[zb] =
        w.coastal * 0.92 + w.alpine * 1.0 + w.metropolis * 0.42 + w.desert * 0.16;
    }

    // Stratified jittered placement along road corridor (0.5m..55m off asphalt)
    for (let ls = 0; ls < LAT_SAMPLES_PER_ROW; ls++) {
      if (tuftCount >= MAX_TUFTS_PER_SLOT) break;
      const side = (ls & 1) === 0 ? -1 : 1;

      for (let zb = 0; zb < Z_BANDS; zb++) {
        if (tuftCount >= MAX_TUFTS_PER_SLOT) break;
        if (this.zBandIsTunnel[zb]) continue;

        const r1 = hash2f(sliceIdx * 733 + zb, ls, 101);
        const r2 = hash2f(sliceIdx * 733 + zb, ls, 203);
        const r3 = hash2f(sliceIdx * 733 + zb, ls, 307);
        const r4 = hash2f(sliceIdx * 733 + zb, ls, 409);

        const wMetro = this.zBandMetroW[zb];
        const dOut = 0.5 + Math.pow(r1, 1.48) * 54.5;
        if (wMetro > 0.65 && dOut > 16.0) continue;

        const lat = side * (this.zBandHalfDrivable[zb] + dOut);
        const absZ = this.zBandBaseZ[zb] + (r2 - 0.5) * bandStepZ;
        const absX = this.zBandRoadX[zb] + this.zBandRightX[zb] * lat;

        // Fast grid lookup & exact triangle height interpolation matching TerrainChunkSystem
        const gxF = (absX - gridMinX) / gridStep;
        const gzF = (absZ - gridMinZ) / gridStep;
        const gx0 = Math.floor(gxF);
        const gz0 = Math.floor(gzF);
        if (gx0 < 0 || gx0 >= cols - 1 || gz0 < 0 || gz0 >= rows - 1) continue;

        const i00 = gz0 * cols + gx0;
        const i10 = i00 + 1;
        const i01 = i00 + cols;
        const i11 = i01 + 1;

        if (gBlocked[i00] || gBlocked[i10] || gBlocked[i01] || gBlocked[i11]) continue;

        const fx = gxF - gx0;
        const fz = gzF - gz0;

        const slope =
          (gSlope[i00] * (1 - fx) + gSlope[i10] * fx) * (1 - fz) +
          (gSlope[i01] * (1 - fx) + gSlope[i11] * fx) * fz;
        if (slope > 0.48) continue;

        const outDist =
          (gOutDist[i00] * (1 - fx) + gOutDist[i10] * fx) * (1 - fz) +
          (gOutDist[i01] * (1 - fx) + gOutDist[i11] * fx) * fz;
        if (outDist <= 0.35 || outDist > 56.0) continue;

        const moisture =
          (gMoist[i00] * (1 - fx) + gMoist[i10] * fx) * (1 - fz) +
          (gMoist[i01] * (1 - fx) + gMoist[i11] * fx) * fz;

        const cNoise = clusterFbm(absX, absZ);
        const ditchBoost = outDist < 6.0 ? 0.25 : 0.0;
        const prob = clamp01(
          (cNoise * 0.85 + moisture * 0.45 + ditchBoost - slope * 0.65) * this.zBandBiomeDensity[zb]
        );
        if (r3 > prob) continue;

        // Exact triangle plane interpolation matching TerrainChunkSystem diagonal (i10-i01)
        const y =
          fx + fz <= 1.0
            ? gHeight[i00] * (1 - fx - fz) + gHeight[i10] * fx + gHeight[i01] * fz
            : gHeight[i11] * (fx + fz - 1) + gHeight[i10] * (1 - fz) + gHeight[i01] * (1 - fx);

        if (y < COASTAL_OCEAN_Y + 0.4) continue;

        const wAlpine = this.zBandAlpineW[zb];
        const wDesert = this.zBandDesertW[zb];
        const wCoastal = this.zBandCoastalW[zb];

        const heightScale = (0.72 + r4 * 0.78) * (0.78 + moisture * 0.42) * (1.0 - slope * 0.35);
        const widthScale = 0.82 + r2 * 0.56;

        this.tmpPos.set(absX - anchorAbsX, y - 0.03, absZ - minAbsZ);
        this.tmpEuler.set((r2 - 0.5) * 0.14, r3 * Math.PI * 2, (r4 - 0.5) * 0.14);
        this.tmpQuat.setFromEuler(this.tmpEuler);
        this.tmpScale.set(widthScale, heightScale, widthScale);
        this.tmpMat4.compose(this.tmpPos, this.tmpQuat, this.tmpScale);
        tuftMatrices.set(this.tmpMat4.elements, tuftCount * 16);

        this.tmpColor.copy(this.colLushMeadow).lerp(this.colOliveGrass, clamp01(cNoise * 1.25));
        this.tmpColor.lerp(this.colDryStraw, clamp01((1.0 - moisture) * 0.72));
        if (wAlpine > 0.2) this.tmpColor.lerp(this.colAlpineSedge, wAlpine * 0.48);
        if (wMetro > 0.2) this.tmpColor.lerp(this.colMetroTurf, wMetro * 0.55);
        if (wDesert > 0.2) this.tmpColor.lerp(this.colDesertScrub, wDesert * 0.78);
        const shadeVar = 0.84 + r4 * 0.32;
        tuftColors[tuftCount * 3] = this.tmpColor.r * shadeVar;
        tuftColors[tuftCount * 3 + 1] = this.tmpColor.g * shadeVar;
        tuftColors[tuftCount * 3 + 2] = this.tmpColor.b * shadeVar;
        tuftSeeds[tuftCount] = r4;
        tuftCount++;

        // Understory Specialty Flora (wildflowers, valley ferns, coastal beach grass, desert sagebrush)
        const floraRoll = hash2f(sliceIdx * 991 + zb, ls, 577);
        if (floraRoll < 0.095) {
          let fType = -1;
          if (wDesert > 0.35 || (wCoastal > 0.3 && moisture < 0.38)) {
            if (floraCounts[3] < floraPerSliceCap) fType = 3; // Desert sagebrush
          } else if (wCoastal > 0.4 && (y < -4.0 || outDist > 14.0) && floraRoll < 0.055) {
            if (floraCounts[2] < floraPerSliceCap) fType = 2; // Coastal beach grass
          } else if ((wAlpine > 0.35 || wCoastal > 0.35) && moisture > 0.54 && outDist > 3.5) {
            if (floraCounts[1] < floraPerSliceCap) fType = 1; // Valley fern
          } else if (wDesert < 0.6 && floraCounts[0] < floraPerSliceCap) {
            fType = 0; // Wildflowers along meadows & roadside ditches
          }

          if (fType >= 0) {
            const idxF = floraCounts[fType];
            const fScale = 0.8 + r1 * 0.65;
            this.tmpScale.set(fScale, fScale, fScale);
            this.tmpMat4.compose(this.tmpPos, this.tmpQuat, this.tmpScale);
            floraMatrices[fType].set(this.tmpMat4.elements, idxF * 16);

            if (fType === 0) {
              this.tmpAltColor
                .copy(wAlpine > 0.4 ? this.colFlowerLupine : this.colFlowerPoppy)
                .lerp(this.colFlowerDaisy, r2 > 0.65 ? 0.85 : 0.12);
            } else if (fType === 1) {
              this.tmpAltColor.copy(this.colFern).multiplyScalar(0.85 + r2 * 0.35);
            } else if (fType === 2) {
              this.tmpAltColor.copy(this.colBeachGrass).multiplyScalar(0.86 + r2 * 0.28);
            } else {
              this.tmpAltColor.copy(this.colSagebrush).multiplyScalar(0.84 + r2 * 0.32);
            }

            floraColors[fType][idxF * 3] = this.tmpAltColor.r;
            floraColors[fType][idxF * 3 + 1] = this.tmpAltColor.g;
            floraColors[fType][idxF * 3 + 2] = this.tmpAltColor.b;
            floraSeeds[fType][idxF] = r3;
            floraCounts[fType]++;
          }
        }
      }
    }

    return {
      sliceIdx,
      minAbsZ,
      anchorAbsX,
      tuftCount,
      tuftMatrices,
      tuftColors,
      tuftSeeds,
      floraCounts,
      floraMatrices,
      floraColors,
      floraSeeds,
    };
  }

  public onOriginShift(shift: THREE.Vector3): void {
    for (let i = 0; i < this.grassSlots.length; i++) {
      this.grassSlots[i].mesh.position.sub(shift);
    }
    // Note: floraMeshes store matrices in world-local coordinates; shift each active matrix position
    for (let f = 0; f < this.floraMeshes.length; f++) {
      const im = this.floraMeshes[f];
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

  public reset(): void {
    this.sliceCache.clear();
    this.lastMinSlice = Number.NaN;
    this.lastMaxSlice = Number.NaN;
    this.lastScaleBucket = -1;
    for (let i = 0; i < this.grassSlots.length; i++) {
      this.grassSlots[i].sliceIdx = null;
      this.grassSlots[i].mesh.count = 0;
      this.grassSlots[i].mesh.visible = false;
    }
    for (let f = 0; f < this.floraMeshes.length; f++) {
      this.floraMeshes[f].count = 0;
      this.floraMeshes[f].visible = false;
    }
    this.activeTuftsTotal = 0;
    this.activeFloraTotal = 0;
  }

  public getStats(): {
    grassInstances: number;
    floraInstances: number;
    drawCalls: number;
    cachedSlices: number;
  } {
    let dc = 0;
    for (let i = 0; i < this.grassSlots.length; i++) {
      if (this.grassSlots[i].mesh.count > 0) dc++;
    }
    for (let f = 0; f < this.floraMeshes.length; f++) {
      if (this.floraMeshes[f].count > 0) dc++;
    }
    return {
      grassInstances: this.activeTuftsTotal,
      floraInstances: this.activeFloraTotal,
      drawCalls: dc,
      cachedSlices: this.sliceCache.size,
    };
  }

  public dispose(): void {
    this.reset();
    this.container.removeFromParent();
    for (let i = 0; i < this.grassSlots.length; i++) {
      this.grassSlots[i].mesh.geometry.dispose();
      this.grassSlots[i].mesh.dispose();
    }
    for (let f = 0; f < this.floraMeshes.length; f++) {
      this.floraMeshes[f].geometry.dispose();
      this.floraMeshes[f].dispose();
      this.floraGeos[f].dispose();
    }
    this.grassGeo.dispose();
    this.grassMat.dispose();
    this.floraMat.dispose();
  }
}
