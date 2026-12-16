import * as THREE from 'three';
import { createRoadTextureBundle, type RoadTextureBundle } from './road/AsphaltTextures';
import { createTerrainTextureSet, type TerrainTextureSet } from './terrain/TerrainTextures';

export interface SimplePbrMapSet {
  albedo: THREE.CanvasTexture;
  normal: THREE.CanvasTexture;
  roughness: THREE.CanvasTexture;
}

export interface SharedWorldAssetBundle {
  terrain: TerrainTextureSet;
  road: RoadTextureBundle;
  galvanizedSteel: SimplePbrMapSet;
  boulderMicroNormal: THREE.CanvasTexture;
  retain: () => void;
  release: () => void;
}

function hashPeriodic(ix: number, iy: number, period: number, seed: number): number {
  const wx = ((ix % period) + period) % period;
  const wy = ((iy % period) + period) % period;
  let h = (Math.imul(wx, 374761393) + Math.imul(wy, 668265263) + Math.imul(seed, 1442695041)) | 0;
  h = Math.imul(h ^ (h >>> 13), 1274126177);
  return ((h ^ (h >>> 16)) >>> 0) / 4294967295;
}

function periodicNoise(u: number, v: number, period: number, seed: number): number {
  const gx = u * period;
  const gy = v * period;
  const ix = Math.floor(gx);
  const iy = Math.floor(gy);
  const fx = gx - ix;
  const fy = gy - iy;
  const ux = fx * fx * (3 - 2 * fx);
  const uy = fy * fy * (3 - 2 * fy);
  const a = hashPeriodic(ix, iy, period, seed);
  const b = hashPeriodic(ix + 1, iy, period, seed);
  const c = hashPeriodic(ix, iy + 1, period, seed);
  const d = hashPeriodic(ix + 1, iy + 1, period, seed);
  return a + (b - a) * ux + (c - a) * uy + (a - b - c + d) * ux * uy;
}

function periodicFbm(u: number, v: number, period: number, octaves: number, seed: number): number {
  let sum = 0;
  let amp = 0.5;
  let norm = 0;
  let p = period;
  for (let i = 0; i < octaves; i++) {
    sum += periodicNoise(u, v, p, seed + i * 71) * amp;
    norm += amp;
    amp *= 0.5;
    p *= 2;
  }
  return sum / norm;
}

function buildNormalCanvas(height: Float32Array, size: number, strength: number): HTMLCanvasElement {
  const c = document.createElement('canvas');
  c.width = size;
  c.height = size;
  const ctx = c.getContext('2d')!;
  const img = ctx.createImageData(size, size);
  const d = img.data;
  for (let y = 0; y < size; y++) {
    const ym = (y - 1 + size) % size;
    const yp = (y + 1) % size;
    for (let x = 0; x < size; x++) {
      const xm = (x - 1 + size) % size;
      const xp = (x + 1) % size;
      const dx = (height[y * size + xm] - height[y * size + xp]) * strength;
      const dy = (height[ym * size + x] - height[yp * size + x]) * strength;
      const inv = 1 / Math.sqrt(dx * dx + dy * dy + 1);
      const p = (y * size + x) * 4;
      d[p] = Math.max(0, Math.min(255, Math.round((dx * inv * 0.5 + 0.5) * 255)));
      d[p + 1] = Math.max(0, Math.min(255, Math.round((dy * inv * 0.5 + 0.5) * 255)));
      d[p + 2] = Math.max(0, Math.min(255, Math.round((inv * 0.5 + 0.5) * 255)));
      d[p + 3] = 255;
    }
  }
  ctx.putImageData(img, 0, 0);
  return c;
}

function createGalvanizedSteelSet(maxAnisotropy: number): SimplePbrMapSet {
  const size = 256;
  const albC = document.createElement('canvas');
  albC.width = size;
  albC.height = size;
  const albCtx = albC.getContext('2d')!;
  const rghC = document.createElement('canvas');
  rghC.width = size;
  rghC.height = size;
  const rghCtx = rghC.getContext('2d')!;

  const albImg = albCtx.createImageData(size, size);
  const rghImg = rghCtx.createImageData(size, size);
  const height = new Float32Array(size * size);

  for (let y = 0; y < size; y++) {
    const v = y / size;
    for (let x = 0; x < size; x++) {
      const u = x / size;
      const spangle = periodicFbm(u, v, 18, 3, 501);
      const streak = periodicNoise(u * 0.35, v * 3.0, 24, 613);
      const grime = periodicFbm(u, v, 6, 3, 709);
      const hVal = spangle * 0.55 + streak * 0.3 + grime * 0.15;
      height[y * size + x] = hVal;

      const shade = 0.62 + spangle * 0.16 + streak * 0.08 - grime * 0.16;
      const p = (y * size + x) * 4;
      albImg.data[p] = Math.round(THREE.MathUtils.clamp(shade * 198, 45, 232));
      albImg.data[p + 1] = Math.round(THREE.MathUtils.clamp(shade * 205, 45, 238));
      albImg.data[p + 2] = Math.round(THREE.MathUtils.clamp(shade * 214, 48, 242));
      albImg.data[p + 3] = 255;

      const rByte = Math.round(THREE.MathUtils.clamp((0.34 + grime * 0.28 + (1 - spangle) * 0.12) * 255, 60, 225));
      rghImg.data[p] = rByte;
      rghImg.data[p + 1] = rByte;
      rghImg.data[p + 2] = rByte;
      rghImg.data[p + 3] = 255;
    }
  }
  albCtx.putImageData(albImg, 0, 0);
  rghCtx.putImageData(rghImg, 0, 0);
  const normC = buildNormalCanvas(height, size, 1.85);

  const finalize = (c: HTMLCanvasElement, srgb: boolean): THREE.CanvasTexture => {
    const tex = new THREE.CanvasTexture(c);
    tex.wrapS = THREE.RepeatWrapping;
    tex.wrapT = THREE.RepeatWrapping;
    tex.colorSpace = srgb ? THREE.SRGBColorSpace : THREE.NoColorSpace;
    tex.anisotropy = maxAnisotropy;
    tex.needsUpdate = true;
    return tex;
  };

  return {
    albedo: finalize(albC, true),
    normal: finalize(normC, false),
    roughness: finalize(rghC, false),
  };
}

function createBoulderMicroNormal(maxAnisotropy: number): THREE.CanvasTexture {
  const size = 256;
  const height = new Float32Array(size * size);
  for (let y = 0; y < size; y++) {
    const v = y / size;
    for (let x = 0; x < size; x++) {
      const u = x / size;
      const coarse = periodicFbm(u, v, 8, 4, 881);
      const grain = periodicNoise(u, v, 40, 919);
      const strata = Math.sin((v * 14 + coarse * 2.2) * Math.PI * 2) * 0.5 + 0.5;
      height[y * size + x] = coarse * 0.55 + strata * 0.25 + grain * 0.2;
    }
  }
  const c = buildNormalCanvas(height, size, 3.2);
  const tex = new THREE.CanvasTexture(c);
  tex.wrapS = THREE.RepeatWrapping;
  tex.wrapT = THREE.RepeatWrapping;
  tex.colorSpace = THREE.NoColorSpace;
  tex.repeat.set(3, 3);
  tex.anisotropy = maxAnisotropy;
  tex.needsUpdate = true;
  return tex;
}

let cachedBundle: SharedWorldAssetBundle | null = null;
let refCount = 0;

/**
 * Acquires the singleton cached procedural PBR world asset bundle (gravel, grass,
 * stratified rock, biome specialty soils, weathered asphalt, galvanized steel, boulder micro-normal).
 * Pair every acquireSharedWorldAssets() call with release() on disposal.
 */
export function acquireSharedWorldAssets(maxAnisotropy = 8): SharedWorldAssetBundle {
  if (!cachedBundle) {
    const terrain = createTerrainTextureSet(maxAnisotropy);
    const road = createRoadTextureBundle(maxAnisotropy);
    const galvanizedSteel = createGalvanizedSteelSet(maxAnisotropy);
    const boulderMicroNormal = createBoulderMicroNormal(maxAnisotropy);

    cachedBundle = {
      terrain,
      road,
      galvanizedSteel,
      boulderMicroNormal,
      retain: () => {
        refCount++;
      },
      release: () => {
        refCount = Math.max(0, refCount - 1);
        if (refCount === 0 && cachedBundle) {
          cachedBundle.terrain.dispose();
          cachedBundle.road.dispose();
          cachedBundle.galvanizedSteel.albedo.dispose();
          cachedBundle.galvanizedSteel.normal.dispose();
          cachedBundle.galvanizedSteel.roughness.dispose();
          cachedBundle.boulderMicroNormal.dispose();
          cachedBundle = null;
        }
      },
    };
  }
  refCount++;
  return cachedBundle;
}
