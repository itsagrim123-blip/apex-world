import * as THREE from 'three';
import { enforceTextureColorSpace } from '../../core/PerfAndLookSpec';

const TEX_SIZE = 512;
const TEX_MASK = TEX_SIZE - 1;
const TWO_PI = Math.PI * 2;

export interface WaterTextureBundle {
  /** Primary oblique capillary micro-ripple tangent-space normal map (512x512 tileable). */
  capillaryNormalA: THREE.DataTexture;
  /** Secondary cross-wind capillary micro-ripple tangent-space normal map (512x512 tileable). */
  capillaryNormalB: THREE.DataTexture;
  /** Multi-scale surf foam texture: R = high-freq bubbles, G = lacey cellular web, B = soft milky froth. */
  surfFoamMap: THREE.DataTexture;
  /** Dual-layer periodic Voronoi solar caustics tile (512x512): R = Layer A, G = Layer B, B = interference peak. */
  causticsMap: THREE.DataTexture;
  dispose: () => void;
}

function clamp01(x: number): number {
  return x < 0 ? 0 : x > 1 ? 1 : x;
}

function clampByte(v: number): number {
  const n = Math.round(v);
  return n < 0 ? 0 : n > 255 ? 255 : n;
}

function smoothstep(edge0: number, edge1: number, x: number): number {
  const t = clamp01((x - edge0) / (edge1 - edge0));
  return t * t * (3 - 2 * t);
}

function hash2Periodic(ix: number, iy: number, period: number, seed: number): number {
  let wx = ix % period;
  if (wx < 0) wx += period;
  let wy = iy % period;
  if (wy < 0) wy += period;
  let h = (Math.imul(wx, 374761393) + Math.imul(wy, 668265263) + Math.imul(seed, 1442695041)) | 0;
  h = Math.imul(h ^ (h >>> 13), 1274126177);
  return ((h ^ (h >>> 16)) >>> 0) / 4294967295;
}

function periodicNoise(u: number, v: number, period: number, seed: number): number {
  const x = u * period;
  const y = v * period;
  const ix = Math.floor(x);
  const iy = Math.floor(y);
  const fx = x - ix;
  const fy = y - iy;
  const ux = fx * fx * (3 - 2 * fx);
  const uy = fy * fy * (3 - 2 * fy);

  const ix1 = ix + 1;
  const iy1 = iy + 1;
  const a = hash2Periodic(ix, iy, period, seed);
  const b = hash2Periodic(ix1, iy, period, seed);
  const c = hash2Periodic(ix, iy1, period, seed);
  const d = hash2Periodic(ix1, iy1, period, seed);
  return a + (b - a) * ux + (c - a) * uy + (a - b - c + d) * ux * uy;
}

function periodicFbm(
  u: number,
  v: number,
  basePeriod: number,
  octaves: number,
  seed: number
): number {
  let sum = 0;
  let amp = 0.5;
  let norm = 0;
  let p = basePeriod;
  for (let i = 0; i < octaves; i++) {
    sum += periodicNoise(u, v, p, seed + i * 97) * amp;
    norm += amp;
    amp *= 0.5;
    p *= 2;
  }
  return sum / norm;
}

/**
 * Evaluates periodic 2D Worley cellular distances into `out[0] = f1`, `out[1] = f2`, `out[2] = f2 - f1`.
 * Zero heap allocations inside pixel loops.
 */
function evalPeriodicWorley(
  u: number,
  v: number,
  cells: number,
  seed: number,
  out: Float64Array
): void {
  const x = u * cells;
  const y = v * cells;
  const ix = Math.floor(x);
  const iy = Math.floor(y);

  let f1Sq = 9.0;
  let f2Sq = 9.0;

  for (let dy = -1; dy <= 1; dy++) {
    const cy = iy + dy;
    let wy = cy;
    if (wy < 0) wy += cells;
    else if (wy >= cells) wy -= cells;

    for (let dx = -1; dx <= 1; dx++) {
      const cx = ix + dx;
      let wx = cx;
      if (wx < 0) wx += cells;
      else if (wx >= cells) wx -= cells;

      let h1 = (Math.imul(wx, 374761393) + Math.imul(wy, 668265263) + Math.imul(seed, 1442695041)) | 0;
      h1 = Math.imul(h1 ^ (h1 >>> 13), 1274126177);
      const jx = ((h1 ^ (h1 >>> 16)) >>> 0) / 4294967295;

      let h2 = (Math.imul(wx, 374761393) + Math.imul(wy, 668265263) + Math.imul(seed + 53, 1442695041)) | 0;
      h2 = Math.imul(h2 ^ (h2 >>> 13), 1274126177);
      const jy = ((h2 ^ (h2 >>> 16)) >>> 0) / 4294967295;

      const px = cx + 0.14 + jx * 0.72 - x;
      const py = cy + 0.14 + jy * 0.72 - y;
      const dSq = px * px + py * py;
      if (dSq < f1Sq) {
        f2Sq = f1Sq;
        f1Sq = dSq;
      } else if (dSq < f2Sq) {
        f2Sq = dSq;
      }
    }
  }

  const f1 = Math.sqrt(f1Sq);
  const f2 = Math.sqrt(f2Sq);
  out[0] = f1;
  out[1] = f2;
  out[2] = f2 - f1;
}

function finalizeDataTexture(
  data: Uint8Array,
  maxAnisotropy: number,
  name: string
): THREE.DataTexture {
  const tex = new THREE.DataTexture(
    data,
    TEX_SIZE,
    TEX_SIZE,
    THREE.RGBAFormat,
    THREE.UnsignedByteType
  );
  tex.name = name;
  tex.wrapS = THREE.RepeatWrapping;
  tex.wrapT = THREE.RepeatWrapping;
  tex.magFilter = THREE.LinearFilter;
  tex.minFilter = THREE.LinearMipmapLinearFilter;
  tex.generateMipmaps = true;
  tex.anisotropy = Math.max(1, maxAnisotropy);
  enforceTextureColorSpace(tex, 'data');
  tex.needsUpdate = true;
  return tex;
}

interface SpectralWavelet {
  fx: number;
  fy: number;
  amp: number;
  phase: number;
  crestSharp: number;
}

function buildCapillaryNormalTexture(
  wavelets: readonly SpectralWavelet[],
  noiseSeed: number,
  normalStrength: number,
  maxAnisotropy: number,
  name: string
): THREE.DataTexture {
  const heights = new Float32Array(TEX_SIZE * TEX_SIZE);

  for (let y = 0; y < TEX_SIZE; y++) {
    const v = y / TEX_SIZE;
    const vRad = v * TWO_PI;
    for (let x = 0; x < TEX_SIZE; x++) {
      const u = x / TEX_SIZE;
      const uRad = u * TWO_PI;

      let h = 0;
      for (let i = 0; i < wavelets.length; i++) {
        const w = wavelets[i];
        const arg = w.fx * uRad + w.fy * vRad + w.phase;
        // Slight trochoidal asymmetry for realistic capillary ripples
        h += (Math.sin(arg) + w.crestSharp * Math.sin(arg * 2.0 + 0.35)) * w.amp;
      }

      const micro = periodicFbm(u, v, 12, 3, noiseSeed) - 0.5;
      heights[y * TEX_SIZE + x] = h + micro * 0.42;
    }
  }

  const data = new Uint8Array(TEX_SIZE * TEX_SIZE * 4);
  for (let y = 0; y < TEX_SIZE; y++) {
    const ym = (y - 1) & TEX_MASK;
    const yp = (y + 1) & TEX_MASK;
    const rowOff = y * TEX_SIZE;
    const rowM = ym * TEX_SIZE;
    const rowP = yp * TEX_SIZE;

    for (let x = 0; x < TEX_SIZE; x++) {
      const xm = (x - 1) & TEX_MASK;
      const xp = (x + 1) & TEX_MASK;

      const dx = (heights[rowOff + xm] - heights[rowOff + xp]) * normalStrength;
      const dy = (heights[rowM + x] - heights[rowP + x]) * normalStrength;
      const invLen = 1.0 / Math.sqrt(dx * dx + dy * dy + 1.0);

      const p = (rowOff + x) * 4;
      data[p] = clampByte((dx * invLen * 0.5 + 0.5) * 255);
      data[p + 1] = clampByte((dy * invLen * 0.5 + 0.5) * 255);
      data[p + 2] = clampByte((invLen * 0.5 + 0.5) * 255);
      data[p + 3] = 255;
    }
  }

  return finalizeDataTexture(data, maxAnisotropy, name);
}

function buildSurfFoamTexture(maxAnisotropy: number): THREE.DataTexture {
  const data = new Uint8Array(TEX_SIZE * TEX_SIZE * 4);
  const wOut = new Float64Array(3);

  for (let y = 0; y < TEX_SIZE; y++) {
    const v = y / TEX_SIZE;
    for (let x = 0; x < TEX_SIZE; x++) {
      const u = x / TEX_SIZE;

      // Periodic organic domain warp preserves exact 1-tile periodicity
      const warpX = (periodicFbm(u, v, 6, 2, 311) - 0.5) * 0.045;
      const warpY = (periodicFbm(u + 0.31, v + 0.17, 6, 2, 419) - 0.5) * 0.045;
      const wu = u + warpX - Math.floor(u + warpX);
      const wv = v + warpY - Math.floor(v + warpY);

      // G: Multi-scale lacey cellular surf web (Voronoi cell border filaments)
      evalPeriodicWorley(wu, wv, 10, 101, wOut);
      const laceCoarse = Math.exp(-Math.pow(wOut[2] / 0.085, 2.0));
      evalPeriodicWorley(wu, wv, 22, 203, wOut);
      const laceFine = Math.exp(-Math.pow(wOut[2] / 0.11, 2.0));
      const laceMask = clamp01(laceCoarse * 0.78 + laceFine * 0.52);

      // R: High-frequency aerated surf bubbles & micro-froth pockets
      evalPeriodicWorley(u, v, 32, 509, wOut);
      const bubMed = 1.0 - smoothstep(0.08, 0.36, wOut[0]);
      evalPeriodicWorley(u, v, 58, 617, wOut);
      const bubFine = 1.0 - smoothstep(0.05, 0.32, wOut[0]);
      const frothNoise = periodicFbm(u, v, 24, 3, 733);
      const bubbles = clamp01(
        bubMed * 0.45 + bubFine * 0.5 + smoothstep(0.44, 0.78, frothNoise) * 0.42
      );

      // B: Soft diffused subsurface milky foam bed
      const softFroth = clamp01(
        periodicFbm(wu, wv, 8, 3, 857) * 0.7 + laceMask * 0.35 + bubbles * 0.2
      );

      const p = (y * TEX_SIZE + x) * 4;
      data[p] = clampByte(bubbles * 255);
      data[p + 1] = clampByte(laceMask * 255);
      data[p + 2] = clampByte(softFroth * 255);
      data[p + 3] = 255;
    }
  }

  return finalizeDataTexture(data, maxAnisotropy, 'waterSurfFoam512');
}

function buildCausticsTexture(maxAnisotropy: number): THREE.DataTexture {
  const data = new Uint8Array(TEX_SIZE * TEX_SIZE * 4);
  const wOut = new Float64Array(3);

  for (let y = 0; y < TEX_SIZE; y++) {
    const v = y / TEX_SIZE;
    for (let x = 0; x < TEX_SIZE; x++) {
      const u = x / TEX_SIZE;

      const warpAX = (periodicFbm(u, v, 5, 2, 911) - 0.5) * 0.052;
      const warpAY = (periodicFbm(u + 0.41, v + 0.23, 5, 2, 977) - 0.5) * 0.052;
      const au = u + warpAX - Math.floor(u + warpAX);
      const av = v + warpAY - Math.floor(v + warpAY);

      // Layer A: primary refractive light network
      evalPeriodicWorley(au, av, 9, 1013, wOut);
      const ridgeA1 = Math.exp(-Math.pow(wOut[2] / 0.09, 2.0));
      const focalA1 = Math.pow(clamp01(wOut[0] * 1.32), 2.8);
      evalPeriodicWorley(au, av, 16, 1109, wOut);
      const ridgeA2 = Math.exp(-Math.pow(wOut[2] / 0.11, 2.0));
      const layerA = clamp01(ridgeA1 * 0.65 + focalA1 * 0.42 + ridgeA2 * 0.34);

      const warpBX = (periodicFbm(u + 0.19, v + 0.63, 6, 2, 1213) - 0.5) * 0.048;
      const warpBY = (periodicFbm(u + 0.71, v + 0.11, 6, 2, 1301) - 0.5) * 0.048;
      const bu = u + warpBX - Math.floor(u + warpBX);
      const bv = v + warpBY - Math.floor(v + warpBY);

      // Layer B: counter-phase refractive solar caustics layer
      evalPeriodicWorley(bu, bv, 12, 1429, wOut);
      const ridgeB1 = Math.exp(-Math.pow(wOut[2] / 0.095, 2.0));
      const focalB1 = Math.pow(clamp01(wOut[0] * 1.34), 2.7);
      evalPeriodicWorley(bu, bv, 21, 1543, wOut);
      const ridgeB2 = Math.exp(-Math.pow(wOut[2] / 0.12, 2.0));
      const layerB = clamp01(ridgeB1 * 0.62 + focalB1 * 0.4 + ridgeB2 * 0.32);

      const interference = clamp01(Math.pow(layerA * layerB, 0.75) * 1.45 + Math.max(layerA, layerB) * 0.35);

      const p = (y * TEX_SIZE + x) * 4;
      data[p] = clampByte(layerA * 255);
      data[p + 1] = clampByte(layerB * 255);
      data[p + 2] = clampByte(interference * 255);
      data[p + 3] = 255;
    }
  }

  return finalizeDataTexture(data, maxAnisotropy, 'waterCaustics512');
}

const CAPILLARY_WAVELETS_A: readonly SpectralWavelet[] = [
  { fx: 3, fy: 2, amp: 0.24, phase: 0.4, crestSharp: 0.18 },
  { fx: 5, fy: -4, amp: 0.19, phase: 1.7, crestSharp: 0.2 },
  { fx: -7, fy: 6, amp: 0.14, phase: 2.9, crestSharp: 0.16 },
  { fx: 11, fy: 8, amp: 0.09, phase: 0.8, crestSharp: 0.14 },
  { fx: -14, fy: -11, amp: 0.065, phase: 4.1, crestSharp: 0.12 },
  { fx: 19, fy: -15, amp: 0.04, phase: 2.2, crestSharp: 0.1 },
];

const CAPILLARY_WAVELETS_B: readonly SpectralWavelet[] = [
  { fx: -2, fy: 4, amp: 0.22, phase: 1.2, crestSharp: 0.18 },
  { fx: 6, fy: 5, amp: 0.17, phase: 3.5, crestSharp: 0.2 },
  { fx: -9, fy: -7, amp: 0.13, phase: 0.6, crestSharp: 0.16 },
  { fx: 13, fy: -10, amp: 0.085, phase: 2.7, crestSharp: 0.14 },
  { fx: -17, fy: 14, amp: 0.055, phase: 4.9, crestSharp: 0.12 },
  { fx: 23, fy: 18, amp: 0.036, phase: 1.9, crestSharp: 0.1 },
];

/**
 * Synthesizes all tileable 512x512 procedural hydrodynamic textures:
 * dual oblique capillary normal maps, multi-scale cellular surf foam, and dual-layer solar caustics.
 */
export function createWaterTextures(maxAnisotropy = 8): WaterTextureBundle {
  const capillaryNormalA = buildCapillaryNormalTexture(
    CAPILLARY_WAVELETS_A,
    173,
    2.45,
    maxAnisotropy,
    'waterCapillaryNormalA512'
  );
  const capillaryNormalB = buildCapillaryNormalTexture(
    CAPILLARY_WAVELETS_B,
    293,
    2.65,
    maxAnisotropy,
    'waterCapillaryNormalB512'
  );
  const surfFoamMap = buildSurfFoamTexture(maxAnisotropy);
  const causticsMap = buildCausticsTexture(maxAnisotropy);

  return {
    capillaryNormalA,
    capillaryNormalB,
    surfFoamMap,
    causticsMap,
    dispose: () => {
      capillaryNormalA.dispose();
      capillaryNormalB.dispose();
      surfFoamMap.dispose();
      causticsMap.dispose();
    },
  };
}
