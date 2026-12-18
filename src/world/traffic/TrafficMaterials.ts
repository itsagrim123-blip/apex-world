import * as THREE from 'three';
import { LOOK_SPEC, normalizeMaterialTextureSpaces } from '../../core/PerfAndLookSpec';

export interface AutomotiveColorSpec {
  name: string;
  hex: number;
}

export const PASSENGER_PAINT_PALETTE: readonly AutomotiveColorSpec[] = [
  { name: 'Metallic Silver', hex: 0xa8b0b8 },
  { name: 'Charcoal Graphite', hex: 0x363b42 },
  { name: 'Pearl White', hex: 0xebe9e3 },
  { name: 'Midnight Navy', hex: 0x17263f },
  { name: 'British Racing Green', hex: 0x153626 },
  { name: 'Deep Burgundy', hex: 0x581922 },
  { name: 'Champagne Gold', hex: 0xb7a07d },
  { name: 'Slate Steel', hex: 0x5b6774 },
];

export const COMMERCIAL_PAINT_PALETTE: readonly AutomotiveColorSpec[] = [
  { name: 'Commercial Fleet White', hex: 0xe6e7e3 },
  { name: 'Freight Navy', hex: 0x1f3048 },
  { name: 'Charcoal Tractor', hex: 0x343a42 },
  { name: 'Deep Burgundy Freight', hex: 0x561b23 },
  { name: 'Brushed Alloy', hex: 0x9aa2ab },
];

export interface TrafficMaterialBundle {
  bodyPaintMat: THREE.MeshPhysicalMaterial;
  glassMat: THREE.MeshPhysicalMaterial;
  trimMat: THREE.MeshStandardMaterial;
  chromeMat: THREE.MeshStandardMaterial;
  tireMat: THREE.MeshStandardMaterial;
  rimMat: THREE.MeshStandardMaterial;
  rotorMat: THREE.MeshStandardMaterial;
  caliperMat: THREE.MeshStandardMaterial;
  lensMat: THREE.MeshPhysicalMaterial;
  headlightCoreMat: THREE.MeshBasicMaterial;
  taillightCoreMat: THREE.MeshBasicMaterial;
  turnSignalCoreMat: THREE.MeshBasicMaterial;
  markerCoreMat: THREE.MeshBasicMaterial;
  contactShadowMat: THREE.MeshBasicMaterial;
  headlightPoolMat: THREE.MeshBasicMaterial;
  taillightPoolMat: THREE.MeshBasicMaterial;
  updateDynamicSurfaces: (timeSec: number, rainBeading: number, speedMs?: number) => void;
  dispose: () => void;
}

function hash2Periodic(ix: number, iy: number, periodX: number, periodY: number, seed: number): number {
  const wx = ((ix % periodX) + periodX) % periodX;
  const wy = ((iy % periodY) + periodY) % periodY;
  let h = (Math.imul(wx, 374761393) + Math.imul(wy, 668265263) + Math.imul(seed, 1442695041)) | 0;
  h = Math.imul(h ^ (h >>> 13), 1274126177);
  return ((h ^ (h >>> 16)) >>> 0) / 4294967295;
}

function buildNormalFromHeight(height: Float32Array, w: number, h: number, strength: number): THREE.CanvasTexture {
  const c = document.createElement('canvas');
  c.width = w;
  c.height = h;
  const ctx = c.getContext('2d')!;
  const img = ctx.createImageData(w, h);
  const d = img.data;

  for (let y = 0; y < h; y++) {
    const ym = (y - 1 + h) % h;
    const yp = (y + 1) % h;
    for (let x = 0; x < w; x++) {
      const xm = (x - 1 + w) % w;
      const xp = (x + 1) % w;
      const dx = (height[y * w + xm] - height[y * w + xp]) * strength;
      const dy = (height[ym * w + x] - height[yp * w + x]) * strength;
      const inv = 1 / Math.sqrt(dx * dx + dy * dy + 1);
      const p = (y * w + x) * 4;
      d[p] = Math.max(0, Math.min(255, Math.round((dx * inv * 0.5 + 0.5) * 255)));
      d[p + 1] = Math.max(0, Math.min(255, Math.round((dy * inv * 0.5 + 0.5) * 255)));
      d[p + 2] = Math.max(0, Math.min(255, Math.round((inv * 0.5 + 0.5) * 255)));
      d[p + 3] = 255;
    }
  }
  ctx.putImageData(img, 0, 0);
  const tex = new THREE.CanvasTexture(c);
  tex.wrapS = THREE.RepeatWrapping;
  tex.wrapT = THREE.RepeatWrapping;
  tex.colorSpace = THREE.NoColorSpace;
  tex.anisotropy = 4;
  tex.needsUpdate = true;
  return tex;
}

function buildTireTreadNormalTexture(): THREE.CanvasTexture {
  const w = 256;
  const h = 256;
  const height = new Float32Array(w * h);

  // Lathe UV: u runs circumferentially, v runs across profile from inner sidewall -> tread crown -> outer sidewall
  for (let y = 0; y < h; y++) {
    const v = y / h;
    const distFromCenter = Math.abs(v - 0.5) * 2.0; // 0 = center tread, 1 = rim bead
    const isTreadBand = distFromCenter < 0.62;
    for (let x = 0; x < w; x++) {
      const u = x / w;
      let val = 0.55;
      if (isTreadBand) {
        // 4 Circumferential rain channels + angled chevron tread blocks
        const ch1 = Math.exp(-Math.pow((distFromCenter - 0.14) / 0.032, 2));
        const ch2 = Math.exp(-Math.pow((distFromCenter - 0.36) / 0.032, 2));
        const chevAngle = u * 34.0 + distFromCenter * 5.2;
        const blockGap = Math.max(0, Math.sin(chevAngle * Math.PI * 2) - 0.68) * 1.4;
        val -= (ch1 + ch2) * 0.38 + blockGap * 0.22;
      } else {
        // Sidewall concentric mold ring + fine radial mold ticks
        const ring = Math.exp(-Math.pow((distFromCenter - 0.78) / 0.04, 2)) * 0.14;
        const microRib = Math.sin(u * 96 * Math.PI * 2) * 0.025;
        val += ring + microRib;
      }
      val += (hash2Periodic(x, y, w, h, 31) - 0.5) * 0.03;
      height[y * w + x] = val;
    }
  }
  return buildNormalFromHeight(height, w, h, 2.2);
}

function buildRotorCrossDrilledNormalTexture(): THREE.CanvasTexture {
  const size = 256;
  const height = new Float32Array(size * size);
  for (let y = 0; y < size; y++) {
    const ny = (y / size) * 2 - 1;
    for (let x = 0; x < size; x++) {
      const nx = (x / size) * 2 - 1;
      const r = Math.sqrt(nx * nx + ny * ny);
      const ang = Math.atan2(ny, nx);
      // Brushed radial lathe lines on steel disc face
      let val = 0.5 + Math.sin(r * 130.0) * 0.05;
      if (r > 0.44 && r < 0.92) {
        // Cross-drilled ventilation hole spirals
        const holeRing = Math.abs(Math.sin((r * 18.0 + ang * 2.546) * Math.PI));
        const holeAz = Math.abs(Math.sin(ang * 14.0));
        if (holeRing < 0.16 && holeAz < 0.22) {
          val -= 0.38;
        }
      }
      height[y * size + x] = val;
    }
  }
  return buildNormalFromHeight(height, size, size, 1.85);
}

function buildContactShadowTexture(): THREE.CanvasTexture {
  const size = 256;
  const c = document.createElement('canvas');
  c.width = size;
  c.height = size;
  const ctx = c.getContext('2d')!;
  const img = ctx.createImageData(size, size);
  const d = img.data;

  // Soft chassis ambient-occlusion shadow + darkened corner patches for tires
  const tirePatches: ReadonlyArray<[number, number, number, number]> = [
    [0.255, 0.23, 0.072, 0.095],
    [0.745, 0.23, 0.072, 0.095],
    [0.255, 0.77, 0.072, 0.095],
    [0.745, 0.77, 0.072, 0.095],
  ];

  const smoothstep = (e0: number, e1: number, x: number) => {
    const t = THREE.MathUtils.clamp((x - e0) / (e1 - e0), 0, 1);
    return t * t * (3 - 2 * t);
  };

  for (let y = 0; y < size; y++) {
    const cy = (y + 0.5) / size;
    const fy = smoothstep(0.035, 0.16, cy) * smoothstep(0.965, 0.84, cy);
    for (let x = 0; x < size; x++) {
      const cx = (x + 0.5) / size;
      const fx = smoothstep(0.04, 0.18, cx) * smoothstep(0.96, 0.82, cx);

      const coreDx = Math.abs(cx - 0.5) / 0.31;
      const coreDy = Math.abs(cy - 0.5) / 0.41;
      const coreDist = Math.sqrt(coreDx * coreDx + coreDy * coreDy);
      const bellyAO = Math.pow(Math.max(0, 1 - coreDist * 0.85), 1.55) * 0.88;

      let tireDark = 0;
      for (let t = 0; t < tirePatches.length; t++) {
        const [px, py, rx, ry] = tirePatches[t];
        const dx = (cx - px) / rx;
        const dy = (cy - py) / ry;
        tireDark = Math.max(tireDark, Math.exp(-(dx * dx + dy * dy) * 1.85));
      }

      const alpha = THREE.MathUtils.clamp(Math.max(bellyAO, tireDark * 0.98) * fx * fy, 0, 1);
      const p = (y * size + x) * 4;
      d[p] = 6;
      d[p + 1] = 8;
      d[p + 2] = 12;
      d[p + 3] = Math.round(alpha * 255);
    }
  }
  ctx.putImageData(img, 0, 0);
  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.wrapS = THREE.ClampToEdgeWrapping;
  tex.wrapT = THREE.ClampToEdgeWrapping;
  tex.needsUpdate = true;
  return tex;
}

function buildHeadlightPoolTexture(): THREE.CanvasTexture {
  const size = 128;
  const c = document.createElement('canvas');
  c.width = size;
  c.height = size;
  const ctx = c.getContext('2d')!;
  const img = ctx.createImageData(size, size);
  const d = img.data;

  for (let y = 0; y < size; y++) {
    const fwd = 1 - y / size; // bottom = bumper, top = ahead (-Z)
    const fadeY = THREE.MathUtils.smoothstep(fwd, 0.02, 0.14) * (1 - THREE.MathUtils.smoothstep(fwd, 0.25, 1.0));
    const spread = 0.08 + fwd * 0.21;
    const center = 0.13 + fwd * 0.08;
    for (let x = 0; x < size; x++) {
      const cx = x / size;
      const fadeX = THREE.MathUtils.smoothstep(cx, 0.03, 0.16) * (1 - THREE.MathUtils.smoothstep(cx, 0.84, 0.97));
      const l = Math.exp(-Math.pow((cx - (0.5 - center)) / spread, 2) * 2.2);
      const r = Math.exp(-Math.pow((cx - (0.5 + center)) / spread, 2) * 2.2);
      const nearHot = Math.exp(-Math.pow((cx - 0.5) / 0.24, 2) * 1.7) * Math.exp(-Math.pow((fwd - 0.2) / 0.2, 2));
      const a = THREE.MathUtils.clamp(((l + r) * 0.78 * Math.pow(1 - fwd * 0.78, 1.35) + nearHot * 0.4) * fadeY * fadeX, 0, 1);
      const p = (y * size + x) * 4;
      d[p] = 236;
      d[p + 1] = 243;
      d[p + 2] = 255;
      d[p + 3] = Math.round(a * 255);
    }
  }
  ctx.putImageData(img, 0, 0);
  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.needsUpdate = true;
  return tex;
}

function buildTaillightPoolTexture(): THREE.CanvasTexture {
  const size = 128;
  const c = document.createElement('canvas');
  c.width = size;
  c.height = size;
  const ctx = c.getContext('2d')!;
  const img = ctx.createImageData(size, size);
  const d = img.data;

  for (let y = 0; y < size; y++) {
    const cy = y / size; // top = diffuser edge, bottom = behind car
    const fadeY = THREE.MathUtils.smoothstep(cy, 0.03, 0.18) * (1 - THREE.MathUtils.smoothstep(cy, 0.42, 0.98));
    for (let x = 0; x < size; x++) {
      const cx = x / size;
      const fadeX = THREE.MathUtils.smoothstep(cx, 0.04, 0.18) * (1 - THREE.MathUtils.smoothstep(cx, 0.82, 0.96));
      const l = Math.exp(-(Math.pow((cx - 0.28) / 0.18, 2) + Math.pow((cy - 0.34) / 0.26, 2)) * 2.0);
      const r = Math.exp(-(Math.pow((cx - 0.72) / 0.18, 2) + Math.pow((cy - 0.34) / 0.26, 2)) * 2.0);
      const a = THREE.MathUtils.clamp((l + r) * 0.85 * fadeY * fadeX, 0, 1);
      const p = (y * size + x) * 4;
      d[p] = 255;
      d[p + 1] = 28;
      d[p + 2] = 24;
      d[p + 3] = Math.round(a * 255);
    }
  }
  ctx.putImageData(img, 0, 0);
  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.needsUpdate = true;
  return tex;
}

/**
 * Instancing-safe micro-flake sparkle + dynamic raindrop-beading clearcoat hook
 * (handles USE_INSTANCING transforms properly so wind-sheared rain beads work across rotated cars).
 */
function hookInstancedPaintFlakeAndRain(mat: THREE.MeshPhysicalMaterial): {
  uTime: { value: number };
  uRainBeading: { value: number };
  uSpeedMs: { value: number };
} {
  const uniforms = {
    uTime: { value: 0 },
    uRainBeading: { value: 0 },
    uSpeedMs: { value: 26 },
  };

  mat.customProgramCacheKey = () => 'npc-clearcoat-flake-rain-instanced-v1';
  mat.onBeforeCompile = (shader) => {
    shader.uniforms.uTime = uniforms.uTime;
    shader.uniforms.uRainBeading = uniforms.uRainBeading;
    shader.uniforms.uSpeedMs = uniforms.uSpeedMs;

    shader.vertexShader = shader.vertexShader
      .replace(
        '#include <common>',
        `#include <common>
varying vec3 vNpcLocalPos;
varying vec3 vNpcLocalNormal;`
      )
      .replace(
        '#include <beginnormal_vertex>',
        `#include <beginnormal_vertex>
vNpcLocalNormal = normalize(objectNormal);`
      )
      .replace(
        '#include <begin_vertex>',
        `#include <begin_vertex>
vNpcLocalPos = transformed;`
      );

    shader.fragmentShader = shader.fragmentShader
      .replace(
        '#include <common>',
        `#include <common>
uniform float uTime;
uniform float uRainBeading;
uniform float uSpeedMs;
varying vec3 vNpcLocalPos;
varying vec3 vNpcLocalNormal;

vec3 npcHash3(vec3 p) {
  p = vec3(dot(p, vec3(127.1, 311.7, 74.7)), dot(p, vec3(269.5, 183.3, 246.1)), dot(p, vec3(113.5, 271.9, 124.6)));
  return fract(sin(p) * 43758.5453);
}

vec3 npcRainBead2D(vec2 uv, float scale, float shear, float t, out float mask) {
  vec2 st = uv * scale;
  st.y -= shear * t * 0.72;
  vec2 cell = floor(st);
  vec2 gv = fract(st) - 0.5;
  vec3 r = npcHash3(vec3(cell, 7.1));
  if (r.x > 0.65) { mask = 0.0; return vec3(0.0); }
  vec2 center = (r.yz - 0.5) * 0.42;
  vec2 d = gv - center;
  float rad = 0.14 + r.x * 0.12;
  float dist = length(d);
  mask = smoothstep(rad, rad * 0.25, dist);
  vec2 grad = dist > 0.0001 ? (d / max(rad, 0.001)) * mask : vec2(0.0);
  return vec3(grad, mask);
}`
      )
      .replace(
        '#include <roughnessmap_fragment>',
        `#include <roughnessmap_fragment>
// Subtle metallic flake sparkle + raindrop roughness tightening
vec3 cellF = floor(vNpcLocalPos * 240.0);
vec3 rndF = npcHash3(cellF);
float flakeHighlight = step(0.62, rndF.x);
float spanAA = 1.0 - smoothstep(0.004, 0.032, length(fwidth(vNpcLocalPos)));
roughnessFactor = clamp(roughnessFactor - flakeHighlight * 0.04 * spanAA, 0.04, 1.0);

float npcBeadMask = 0.0;
if (uRainBeading > 0.01) {
  vec3 w = pow(abs(normalize(vNpcLocalNormal)), vec3(4.0));
  w /= max(w.x + w.y + w.z, 0.0001);
  float shear = clamp(uSpeedMs / 35.0, 0.05, 1.0);
  float mTop = 0.0;
  float mSide = 0.0;
  npcRainBead2D(vNpcLocalPos.xz, 15.0, shear, uTime, mTop);
  npcRainBead2D(vNpcLocalPos.zy, 15.0, shear, uTime, mSide);
  npcBeadMask = clamp((mTop * w.y + mSide * (w.x + w.z)) * uRainBeading, 0.0, 1.0);
  roughnessFactor = mix(roughnessFactor, 0.045, npcBeadMask * 0.82);
}`
      )
      .replace(
        '#include <clearcoat_normal_fragment_maps>',
        `#include <clearcoat_normal_fragment_maps>
if (npcBeadMask > 0.005) {
  clearcoatNormal = normalize(clearcoatNormal + vec3(0.0, npcBeadMask * 0.22, 0.0));
}`
      );
  };

  return uniforms;
}

export function createTrafficMaterialBundle(): TrafficMaterialBundle {
  const tireNormal = buildTireTreadNormalTexture();
  const rotorNormal = buildRotorCrossDrilledNormalTexture();
  const shadowTex = buildContactShadowTexture();
  const hlPoolTex = buildHeadlightPoolTexture();
  const tlPoolTex = buildTaillightPoolTexture();

  const vm = LOOK_SPEC.vehicleMaterials;

  const bodyPaintMat = new THREE.MeshPhysicalMaterial({
    color: 0xffffff,
    metalness: vm.paintMetalness,
    roughness: vm.paintRoughness,
    clearcoat: vm.paintClearcoat,
    clearcoatRoughness: vm.paintClearcoatRoughness,
    reflectivity: 0.96,
    envMapIntensity: vm.paintEnvMapIntensity,
  });
  const paintUniforms = hookInstancedPaintFlakeAndRain(bodyPaintMat);

  const glassMat = new THREE.MeshPhysicalMaterial({
    color: new THREE.Color(vm.glassColorHex),
    metalness: vm.glassMetalness,
    roughness: vm.glassRoughness,
    clearcoat: 1.0,
    clearcoatRoughness: 0.03,
    transmission: 0,
    transparent: true,
    opacity: vm.glassOpacity,
    envMapIntensity: vm.glassEnvMapIntensity,
    depthWrite: false,
  });

  // Combined satin-black ABS bumpers, inner wheelhouse tubs, cabin interior, rubber trim & commercial panels
  const trimMat = new THREE.MeshStandardMaterial({
    color: 0xffffff,
    vertexColors: true,
    roughness: 0.58,
    metalness: vm.carbonMetalness,
    envMapIntensity: 0.6,
  });

  const chromeMat = new THREE.MeshStandardMaterial({
    color: 0xffffff,
    vertexColors: true,
    metalness: 0.92,
    roughness: 0.16,
    envMapIntensity: 1.25,
  });

  const tireMat = new THREE.MeshStandardMaterial({
    color: new THREE.Color(vm.tireRubberHex),
    normalMap: tireNormal,
    normalScale: new THREE.Vector2(0.85, 0.85),
    roughness: vm.tireRoughness,
    metalness: 0.04,
    envMapIntensity: 0.65,
  });

  const rimMat = new THREE.MeshStandardMaterial({
    color: 0xffffff,
    vertexColors: true,
    metalness: 0.86,
    roughness: 0.2,
    envMapIntensity: 1.2,
  });

  const rotorMat = new THREE.MeshStandardMaterial({
    color: 0xa4acb8,
    normalMap: rotorNormal,
    normalScale: new THREE.Vector2(0.9, 0.9),
    metalness: 0.88,
    roughness: 0.28,
    side: THREE.DoubleSide,
  });

  const caliperMat = new THREE.MeshStandardMaterial({
    vertexColors: true,
    metalness: 0.32,
    roughness: 0.34,
  });

  const lensMat = new THREE.MeshPhysicalMaterial({
    color: 0xeef5ff,
    roughness: 0.05,
    metalness: 0.05,
    clearcoat: 1.0,
    clearcoatRoughness: 0.04,
    transparent: true,
    opacity: 0.34,
    depthWrite: false,
    envMapIntensity: 1.5,
  });

  const headlightCoreMat = new THREE.MeshBasicMaterial({
    color: 0xffffff,
    toneMapped: false,
  });

  const taillightCoreMat = new THREE.MeshBasicMaterial({
    color: 0xffffff,
    toneMapped: false,
  });

  const turnSignalCoreMat = new THREE.MeshBasicMaterial({
    color: new THREE.Color(2.4, 1.35, 0.08),
    toneMapped: false,
  });

  const markerCoreMat = new THREE.MeshBasicMaterial({
    color: 0xffffff,
    toneMapped: false,
  });

  const contactShadowMat = new THREE.MeshBasicMaterial({
    map: shadowTex,
    transparent: true,
    opacity: 0.88,
    depthWrite: false,
    polygonOffset: true,
    polygonOffsetFactor: -3,
    polygonOffsetUnits: -3,
  });

  const headlightPoolMat = new THREE.MeshBasicMaterial({
    map: hlPoolTex,
    color: new THREE.Color(0.92, 0.96, 1.0),
    transparent: true,
    opacity: 0.28,
    blending: THREE.AdditiveBlending,
    depthWrite: false,
    polygonOffset: true,
    polygonOffsetFactor: -4,
    polygonOffsetUnits: -4,
    toneMapped: false,
  });

  const taillightPoolMat = new THREE.MeshBasicMaterial({
    map: tlPoolTex,
    color: new THREE.Color(1.0, 0.14, 0.1),
    transparent: true,
    opacity: 0.24,
    blending: THREE.AdditiveBlending,
    depthWrite: false,
    polygonOffset: true,
    polygonOffsetFactor: -4,
    polygonOffsetUnits: -4,
    toneMapped: false,
  });

  const allMats: THREE.Material[] = [
    bodyPaintMat,
    glassMat,
    trimMat,
    chromeMat,
    tireMat,
    rimMat,
    rotorMat,
    caliperMat,
    lensMat,
    headlightCoreMat,
    taillightCoreMat,
    turnSignalCoreMat,
    markerCoreMat,
    contactShadowMat,
    headlightPoolMat,
    taillightPoolMat,
  ];
  for (let i = 0; i < allMats.length; i++) {
    normalizeMaterialTextureSpaces(allMats[i]);
  }

  return {
    bodyPaintMat,
    glassMat,
    trimMat,
    chromeMat,
    tireMat,
    rimMat,
    rotorMat,
    caliperMat,
    lensMat,
    headlightCoreMat,
    taillightCoreMat,
    turnSignalCoreMat,
    markerCoreMat,
    contactShadowMat,
    headlightPoolMat,
    taillightPoolMat,
    updateDynamicSurfaces: (timeSec, rainBeading, speedMs = 26) => {
      paintUniforms.uTime.value = timeSec;
      paintUniforms.uRainBeading.value = rainBeading;
      paintUniforms.uSpeedMs.value = speedMs;
    },
    dispose: () => {
      tireNormal.dispose();
      rotorNormal.dispose();
      shadowTex.dispose();
      hlPoolTex.dispose();
      tlPoolTex.dispose();

      bodyPaintMat.dispose();
      glassMat.dispose();
      trimMat.dispose();
      chromeMat.dispose();
      tireMat.dispose();
      rimMat.dispose();
      rotorMat.dispose();
      caliperMat.dispose();
      lensMat.dispose();
      headlightCoreMat.dispose();
      taillightCoreMat.dispose();
      turnSignalCoreMat.dispose();
      markerCoreMat.dispose();
      contactShadowMat.dispose();
      headlightPoolMat.dispose();
      taillightPoolMat.dispose();
    },
  };
}
