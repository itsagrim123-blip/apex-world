import * as THREE from 'three';

const SHAPE_SIZE = 128;
const WEATHER_SIZE = 256;
const BLUE_NOISE_SIZE = 64;

// Standard 12 Perlin 3D unit-diagonal gradient vectors
const GRAD3: ReadonlyArray<readonly [number, number, number]> = [
  [1, 1, 0], [-1, 1, 0], [1, -1, 0], [-1, -1, 0],
  [1, 0, 1], [-1, 0, 1], [1, 0, -1], [-1, 0, -1],
  [0, 1, 1], [0, -1, 1], [0, 1, -1], [0, -1, -1],
];

// 8 2D gradient vectors for tileable 2D weather Perlin noise
const GRAD2: ReadonlyArray<readonly [number, number]> = [
  [1, 0], [-1, 0], [0, 1], [0, -1],
  [Math.SQRT1_2, Math.SQRT1_2], [-Math.SQRT1_2, Math.SQRT1_2],
  [Math.SQRT1_2, -Math.SQRT1_2], [-Math.SQRT1_2, -Math.SQRT1_2],
];

// Sorted 27 neighbor offsets (center cell first, then faces, edges, corners) for fast Worley pruning
const WORLEY_OFF_X = new Int8Array(27);
const WORLEY_OFF_Y = new Int8Array(27);
const WORLEY_OFF_Z = new Int8Array(27);
(() => {
  const list: Array<{ ox: number; oy: number; oz: number; d2: number }> = [];
  for (let oz = -1; oz <= 1; oz++) {
    for (let oy = -1; oy <= 1; oy++) {
      for (let ox = -1; ox <= 1; ox++) {
        list.push({ ox, oy, oz, d2: ox * ox + oy * oy + oz * oz });
      }
    }
  }
  list.sort((a, b) => a.d2 - b.d2);
  for (let i = 0; i < 27; i++) {
    WORLEY_OFF_X[i] = list[i].ox;
    WORLEY_OFF_Y[i] = list[i].oy;
    WORLEY_OFF_Z[i] = list[i].oz;
  }
})();

function clamp01(v: number): number {
  return v < 0 ? 0 : v > 1 ? 1 : v;
}

function clampByte(v: number): number {
  const n = Math.round(v * 255);
  return n < 0 ? 0 : n > 255 ? 255 : n;
}

function remap01(v: number, inMin: number, inMax: number, outMin = 0, outMax = 1): number {
  const t = clamp01((v - inMin) / Math.max(1e-6, inMax - inMin));
  return outMin + t * (outMax - outMin);
}

function fade5(t: number): number {
  return t * t * t * (t * (t * 6 - 15) + 10);
}

function mulberry32(seed: number): () => number {
  let a = seed | 0;
  return () => {
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function hashInt3(x: number, y: number, z: number, seed: number): number {
  let h = Math.imul(x, 374761393) + Math.imul(y, 668265263) + Math.imul(z, 2147483647) + Math.imul(seed, 1597334677);
  h = (h ^ (h >>> 13)) | 0;
  h = Math.imul(h, 1274126177);
  return (h ^ (h >>> 16)) >>> 0;
}

function hashInt2(x: number, y: number, seed: number): number {
  let h = Math.imul(x, 374761393) + Math.imul(y, 668265263) + Math.imul(seed, 1597334677);
  h = (h ^ (h >>> 13)) | 0;
  h = Math.imul(h, 1274126177);
  return (h ^ (h >>> 16)) >>> 0;
}

/**
 * Evaluates a single tileable 3D Perlin gradient octave at period `P` over `N x N x N`
 * and accumulates `weight * value01` directly into `out`.
 */
function accumulateTileablePerlin3D(
  N: number,
  P: number,
  seed: number,
  weight: number,
  out: Float32Array
): void {
  const cs = N / P;
  const p2 = P * P;
  const gradIdx = new Uint8Array(P * p2);
  for (let z = 0; z < P; z++) {
    for (let y = 0; y < P; y++) {
      for (let x = 0; x < P; x++) {
        gradIdx[z * p2 + y * P + x] = hashInt3(x, y, z, seed) % 12;
      }
    }
  }

  for (let cz = 0; cz < P; cz++) {
    const cz1 = (cz + 1) % P;
    const z0 = cz * cs;
    for (let cy = 0; cy < P; cy++) {
      const cy1 = (cy + 1) % P;
      const y0 = cy * cs;
      for (let cx = 0; cx < P; cx++) {
        const cx1 = (cx + 1) % P;
        const x0 = cx * cs;

        const g000 = GRAD3[gradIdx[cz * p2 + cy * P + cx]];
        const g100 = GRAD3[gradIdx[cz * p2 + cy * P + cx1]];
        const g010 = GRAD3[gradIdx[cz * p2 + cy1 * P + cx]];
        const g110 = GRAD3[gradIdx[cz * p2 + cy1 * P + cx1]];
        const g001 = GRAD3[gradIdx[cz1 * p2 + cy * P + cx]];
        const g101 = GRAD3[gradIdx[cz1 * p2 + cy * P + cx1]];
        const g011 = GRAD3[gradIdx[cz1 * p2 + cy1 * P + cx]];
        const g111 = GRAD3[gradIdx[cz1 * p2 + cy1 * P + cx1]];

        for (let dz = 0; dz < cs; dz++) {
          const fz = (dz + 0.5) / cs;
          const uz = fade5(fz);
          const fzm1 = fz - 1.0;
          const zOff = (z0 + dz) * N * N;

          for (let dy = 0; dy < cs; dy++) {
            const fy = (dy + 0.5) / cs;
            const uy = fade5(fy);
            const fym1 = fy - 1.0;
            const yOff = zOff + (y0 + dy) * N;

            for (let dx = 0; dx < cs; dx++) {
              const fx = (dx + 0.5) / cs;
              const ux = fade5(fx);
              const fxm1 = fx - 1.0;

              const n000 = g000[0] * fx + g000[1] * fy + g000[2] * fz;
              const n100 = g100[0] * fxm1 + g100[1] * fy + g100[2] * fz;
              const n010 = g010[0] * fx + g010[1] * fym1 + g010[2] * fz;
              const n110 = g110[0] * fxm1 + g110[1] * fym1 + g110[2] * fz;
              const n001 = g001[0] * fx + g001[1] * fy + g001[2] * fzm1;
              const n101 = g101[0] * fxm1 + g101[1] * fy + g101[2] * fzm1;
              const n011 = g011[0] * fx + g011[1] * fym1 + g011[2] * fzm1;
              const n111 = g111[0] * fxm1 + g111[1] * fym1 + g111[2] * fzm1;

              const nx00 = n000 + (n100 - n000) * ux;
              const nx10 = n010 + (n110 - n010) * ux;
              const nx01 = n001 + (n101 - n001) * ux;
              const nx11 = n011 + (n111 - n011) * ux;

              const nxy0 = nx00 + (nx10 - nx00) * uy;
              const nxy1 = nx01 + (nx11 - nx01) * uy;
              const nxyz = nxy0 + (nxy1 - nxy0) * uz;

              // Scale [-0.85, 0.85] -> [0, 1]
              out[yOff + x0 + dx] += clamp01(nxyz * 0.62 + 0.5) * weight;
            }
          }
        }
      }
    }
  }
}

/**
 * Generates a tileable 3D billow Worley octave (`1.0 - dist`) at period `P` over `gridN^3`
 * and optionally trilinearly upsamples to `outN^3`.
 */
function computeTileableWorley3D(
  gridN: number,
  P: number,
  seed: number,
  outN = gridN
): Float32Array {
  const totalGrid = gridN * gridN * gridN;
  const grid = new Float32Array(totalGrid);
  const rand = mulberry32(seed);

  const pts = new Float32Array(P * P * P * 3);
  for (let i = 0; i < pts.length; i++) {
    pts[i] = 0.08 + rand() * 0.84;
  }

  const cs = gridN / P;
  const nx = new Float32Array(27);
  const ny = new Float32Array(27);
  const nz = new Float32Array(27);
  const ayz = new Float32Array(27);

  for (let cz = 0; cz < P; cz++) {
    const z0 = cz * cs;
    for (let cy = 0; cy < P; cy++) {
      const y0 = cy * cs;
      for (let cx = 0; cx < P; cx++) {
        const x0 = cx * cs;

        for (let k = 0; k < 27; k++) {
          const ox = WORLEY_OFF_X[k];
          const oy = WORLEY_OFF_Y[k];
          const oz = WORLEY_OFF_Z[k];
          const wz = (cz + oz + P) % P;
          const wy = (cy + oy + P) % P;
          const wx = (cx + ox + P) % P;
          const idx = (wz * P * P + wy * P + wx) * 3;
          nx[k] = ox + pts[idx];
          ny[k] = oy + pts[idx + 1];
          nz[k] = oz + pts[idx + 2];
        }

        for (let dz = 0; dz < cs; dz++) {
          const fz = (dz + 0.5) / cs;
          const zOff = (z0 + dz) * gridN * gridN;
          for (let dy = 0; dy < cs; dy++) {
            const fy = (dy + 0.5) / cs;
            const yOff = zOff + (y0 + dy) * gridN;

            for (let n = 0; n < 27; n++) {
              const ay = fy - ny[n];
              const az = fz - nz[n];
              ayz[n] = ay * ay + az * az;
            }

            for (let dx = 0; dx < cs; dx++) {
              const fx = (dx + 0.5) / cs;
              const ax0 = fx - nx[0];
              let md = ax0 * ax0 + ayz[0];
              for (let n = 1; n < 27; n++) {
                const yz = ayz[n];
                if (yz < md) {
                  const ax = fx - nx[n];
                  const d = ax * ax + yz;
                  if (d < md) md = d;
                }
              }
              grid[yOff + x0 + dx] = clamp01(1.0 - Math.sqrt(md) * 1.05);
            }
          }
        }
      }
    }
  }

  if (outN === gridN) {
    return grid;
  }

  // Periodic trilinear upsample from `gridN` to `outN` (used only for smooth macro octave P=4)
  const upsampled = new Float32Array(outN * outN * outN);
  const scale = gridN / outN;
  const g2 = gridN * gridN;
  const o2 = outN * outN;

  for (let z = 0; z < outN; z++) {
    const gz = (z + 0.5) * scale - 0.5;
    const z0i = Math.floor(gz);
    const fz = gz - z0i;
    const za = ((z0i % gridN) + gridN) % gridN;
    const zb = (za + 1) % gridN;
    const zaOff = za * g2;
    const zbOff = zb * g2;
    const zOutOff = z * o2;

    for (let y = 0; y < outN; y++) {
      const gy = (y + 0.5) * scale - 0.5;
      const y0i = Math.floor(gy);
      const fy = gy - y0i;
      const ya = ((y0i % gridN) + gridN) % gridN;
      const yb = (ya + 1) % gridN;
      const yOutOff = zOutOff + y * outN;

      for (let x = 0; x < outN; x++) {
        const gx = (x + 0.5) * scale - 0.5;
        const x0i = Math.floor(gx);
        const fx = gx - x0i;
        const xa = ((x0i % gridN) + gridN) % gridN;
        const xb = (xa + 1) % gridN;

        const c000 = grid[zaOff + ya * gridN + xa];
        const c100 = grid[zaOff + ya * gridN + xb];
        const c010 = grid[zaOff + yb * gridN + xa];
        const c110 = grid[zaOff + yb * gridN + xb];
        const c001 = grid[zbOff + ya * gridN + xa];
        const c101 = grid[zbOff + ya * gridN + xb];
        const c011 = grid[zbOff + yb * gridN + xa];
        const c111 = grid[zbOff + yb * gridN + xb];

        const c00 = c000 + (c100 - c000) * fx;
        const c10 = c010 + (c110 - c010) * fx;
        const c01 = c001 + (c101 - c001) * fx;
        const c11 = c011 + (c111 - c011) * fx;

        const c0 = c00 + (c10 - c00) * fy;
        const c1 = c01 + (c11 - c01) * fy;
        upsampled[yOutOff + x] = c0 + (c1 - c0) * fz;
      }
    }
  }

  return upsampled;
}

/**
 * Tileable 2D Perlin noise evaluated at arbitrary periodic `(u, v) in [0, 1)^2` with period `P`.
 */
function sampleTileablePerlin2D(u: number, v: number, P: number, seed: number): number {
  const px = (((u % 1) + 1) % 1) * P;
  const py = (((v % 1) + 1) % 1) * P;
  const ix0 = Math.floor(px);
  const iy0 = Math.floor(py);
  const fx = px - ix0;
  const fy = py - iy0;
  const ux = fade5(fx);
  const uy = fade5(fy);

  const ix1 = (ix0 + 1) % P;
  const iy1 = (iy0 + 1) % P;

  const g00 = GRAD2[hashInt2(ix0, iy0, seed) % 8];
  const g10 = GRAD2[hashInt2(ix1, iy0, seed) % 8];
  const g01 = GRAD2[hashInt2(ix0, iy1, seed) % 8];
  const g11 = GRAD2[hashInt2(ix1, iy1, seed) % 8];

  const n00 = g00[0] * fx + g00[1] * fy;
  const n10 = g10[0] * (fx - 1) + g10[1] * fy;
  const n01 = g01[0] * fx + g01[1] * (fy - 1);
  const n11 = g11[0] * (fx - 1) + g11[1] * (fy - 1);

  const nx0 = n00 + (n10 - n00) * ux;
  const nx1 = n01 + (n11 - n01) * ux;
  return clamp01((nx0 + (nx1 - nx0) * uy) * 0.72 + 0.5);
}

function fbmTileable2D(u: number, v: number, basePeriod: number, octaves: number, seed: number): number {
  let sum = 0;
  let amp = 0.5;
  let norm = 0;
  let p = basePeriod;
  for (let i = 0; i < octaves; i++) {
    sum += sampleTileablePerlin2D(u, v, p, seed + i * 97) * amp;
    norm += amp;
    amp *= 0.5;
    p *= 2;
  }
  return sum / Math.max(1e-6, norm);
}

function worleyTileable2D(u: number, v: number, P: number, seed: number): number {
  const px = (((u % 1) + 1) % 1) * P;
  const py = (((v % 1) + 1) % 1) * P;
  const cx = Math.floor(px);
  const cy = Math.floor(py);
  const fx = px - cx;
  const fy = py - cy;

  let minD2 = 9.0;
  for (let oy = -1; oy <= 1; oy++) {
    const wy = (cy + oy + P) % P;
    for (let ox = -1; ox <= 1; ox++) {
      const wx = (cx + ox + P) % P;
      const h1 = (hashInt2(wx, wy, seed) % 10000) / 10000;
      const h2 = (hashInt2(wx, wy, seed + 4099) % 10000) / 10000;
      const dx = fx - (ox + 0.1 + 0.8 * h1);
      const dy = fy - (oy + 0.1 + 0.8 * h2);
      const d2 = dx * dx + dy * dy;
      if (d2 < minD2) minD2 = d2;
    }
  }
  return clamp01(1.0 - Math.sqrt(minD2) * 1.12);
}

/**
 * Generates a seamless 64x64 toroidal Void-and-Cluster blue-noise rank field.
 */
function buildBlueNoiseRankField(size: number, seed: number): Float32Array {
  const total = size * size;
  const pattern = new Uint8Array(total);
  const energy = new Float32Array(total);
  const ranks = new Int32Array(total);
  const out = new Float32Array(total);
  const rand = mulberry32(seed);

  const radius = 4;
  const kSize = radius * 2 + 1;
  const kernel = new Float32Array(kSize * kSize);
  const twoSigma2 = 2 * 1.5 * 1.5;
  for (let dy = -radius; dy <= radius; dy++) {
    for (let dx = -radius; dx <= radius; dx++) {
      kernel[(dy + radius) * kSize + (dx + radius)] = Math.exp(-(dx * dx + dy * dy) / twoSigma2);
    }
  }

  const addKernel = (idx: number, sign: number) => {
    const x0 = idx % size;
    const y0 = (idx / size) | 0;
    for (let dy = -radius; dy <= radius; dy++) {
      const wy = ((y0 + dy + size) % size) * size;
      const ky = (dy + radius) * kSize;
      for (let dx = -radius; dx <= radius; dx++) {
        const wx = (x0 + dx + size) % size;
        energy[wy + wx] += sign * kernel[ky + dx + radius];
      }
    }
  };

  // Seed initial ~10% sparse blue points via stochastic dart throwing
  const initCount = Math.floor(total * 0.1);
  for (let i = 0; i < initCount; i++) {
    let idx = Math.floor(rand() * total);
    while (pattern[idx] !== 0) {
      idx = (idx + 1) % total;
    }
    pattern[idx] = 1;
    addKernel(idx, 1);
  }

  // Relax initial cluster/void distribution with toroidal swaps
  for (let iter = 0; iter < 64; iter++) {
    let maxIdx = -1;
    let maxE = -1e9;
    for (let i = 0; i < total; i++) {
      if (pattern[i] === 1 && energy[i] > maxE) {
        maxE = energy[i];
        maxIdx = i;
      }
    }
    if (maxIdx < 0) break;
    pattern[maxIdx] = 0;
    addKernel(maxIdx, -1);

    let minIdx = -1;
    let minE = 1e9;
    for (let i = 0; i < total; i++) {
      if (pattern[i] === 0 && energy[i] < minE) {
        minE = energy[i];
        minIdx = i;
      }
    }
    if (minIdx === maxIdx || minIdx < 0) {
      pattern[maxIdx] = 1;
      addKernel(maxIdx, 1);
      break;
    }
    pattern[minIdx] = 1;
    addKernel(minIdx, 1);
  }

  // Phase 1: remove tightest cluster down to 0
  const phasePattern = new Uint8Array(pattern);
  const phaseEnergy = new Float32Array(energy);
  const updatePhaseEnergy = (idx: number, sign: number) => {
    const x0 = idx % size;
    const y0 = (idx / size) | 0;
    for (let dy = -radius; dy <= radius; dy++) {
      const wy = ((y0 + dy + size) % size) * size;
      const ky = (dy + radius) * kSize;
      for (let dx = -radius; dx <= radius; dx++) {
        const wx = (x0 + dx + size) % size;
        phaseEnergy[wy + wx] += sign * kernel[ky + dx + radius];
      }
    }
  };

  for (let rank = initCount - 1; rank >= 0; rank--) {
    let maxIdx = 0;
    let maxE = -1e9;
    for (let i = 0; i < total; i++) {
      if (phasePattern[i] === 1 && phaseEnergy[i] > maxE) {
        maxE = phaseEnergy[i];
        maxIdx = i;
      }
    }
    phasePattern[maxIdx] = 0;
    updatePhaseEnergy(maxIdx, -1);
    ranks[maxIdx] = rank;
  }

  // Phase 2 & 3: fill remaining voids up to total - 1
  for (let rank = initCount; rank < total; rank++) {
    let minIdx = 0;
    let minE = 1e9;
    for (let i = 0; i < total; i++) {
      if (pattern[i] === 0 && energy[i] < minE) {
        minE = energy[i];
        minIdx = i;
      }
    }
    pattern[minIdx] = 1;
    addKernel(minIdx, 1);
    ranks[minIdx] = rank;
  }

  const denom = Math.max(1, total - 1);
  for (let i = 0; i < total; i++) {
    out[i] = ranks[i] / denom;
  }
  return out;
}

/**
 * Procedural zero-asset GPU texture synthesizer for the Volumetric Cloud Engine:
 * - 128x128x128 tileable 3D Perlin-Worley + multi-octave Worley erosion texture
 * - 256x256 tileable 2D Weather Coverage / Cloud-Type / Moisture / Cirrus map
 * - 64x64 toroidal Void-and-Cluster screen-space blue-noise jitter texture
 */
export class CloudNoiseGenerator {
  public readonly shapeTexture: THREE.Data3DTexture;
  public readonly weatherTexture: THREE.DataTexture;
  public readonly blueNoiseTexture: THREE.DataTexture;
  public readonly generationTimeMs: number;

  constructor() {
    const t0 = typeof performance !== 'undefined' ? performance.now() : Date.now();

    this.shapeTexture = this.createShapeNoise3DTexture();
    this.weatherTexture = this.createWeatherMapTexture();
    this.blueNoiseTexture = this.createBlueNoiseTexture();

    const t1 = typeof performance !== 'undefined' ? performance.now() : Date.now();
    this.generationTimeMs = Math.max(0, t1 - t0);
  }

  private createShapeNoise3DTexture(): THREE.Data3DTexture {
    const N = SHAPE_SIZE;
    const total = N * N * N;

    // 1. Tileable 3D Perlin FBM across 4 octaves
    const perlin = new Float32Array(total);
    accumulateTileablePerlin3D(N, 4, 101, 0.50, perlin);
    accumulateTileablePerlin3D(N, 8, 203, 0.26, perlin);
    accumulateTileablePerlin3D(N, 16, 307, 0.15, perlin);
    accumulateTileablePerlin3D(N, 32, 409, 0.09, perlin);

    // 2. Five tileable 3D Worley billow octaves
    // Macro octave P=4 computed at 64^3 and trilinearly upsampled cleanly for rapid init
    const w4 = computeTileableWorley3D(64, 4, 1103, N);
    const w8 = computeTileableWorley3D(N, 8, 2207, N);
    const w16 = computeTileableWorley3D(N, 16, 3313, N);
    const w32 = computeTileableWorley3D(N, 32, 4421, N);
    const w64 = computeTileableWorley3D(N, 64, 5531, N);

    const data = new Uint8Array(total * 4);
    for (let i = 0; i < total; i++) {
      const pFbm = perlin[i];
      const worleyLow = 0.625 * w4[i] + 0.25 * w8[i] + 0.125 * w16[i];
      const perlinWorley = worleyLow + pFbm * (1.0 - worleyLow);
      const rVal = remap01(0.45 * perlinWorley + 0.55 * worleyLow, 0.16, 0.94);

      const gVal = remap01(0.625 * w8[i] + 0.25 * w16[i] + 0.125 * w32[i], 0.12, 0.88);
      const bVal = remap01(0.625 * w16[i] + 0.25 * w32[i] + 0.125 * w64[i], 0.10, 0.86);
      const aVal = remap01(0.55 * w32[i] + 0.45 * w64[i], 0.10, 0.84);

      const o = i * 4;
      data[o] = clampByte(rVal);
      data[o + 1] = clampByte(gVal);
      data[o + 2] = clampByte(bVal);
      data[o + 3] = clampByte(aVal);
    }

    const tex = new THREE.Data3DTexture(data, N, N, N);
    tex.name = 'cloudPerlinWorleyShape3D';
    tex.format = THREE.RGBAFormat;
    tex.type = THREE.UnsignedByteType;
    tex.wrapS = THREE.RepeatWrapping;
    tex.wrapT = THREE.RepeatWrapping;
    tex.wrapR = THREE.RepeatWrapping;
    tex.minFilter = THREE.LinearFilter;
    tex.magFilter = THREE.LinearFilter;
    tex.generateMipmaps = false;
    tex.unpackAlignment = 1;
    tex.colorSpace = THREE.NoColorSpace;
    tex.needsUpdate = true;
    return tex;
  }

  private createWeatherMapTexture(): THREE.DataTexture {
    const S = WEATHER_SIZE;
    const data = new Uint8Array(S * S * 4);

    for (let y = 0; y < S; y++) {
      const v = y / S;
      for (let x = 0; x < S; x++) {
        const u = x / S;

        // Smooth domain warp for organic synoptic cloud fronts
        const warpU = (fbmTileable2D(u, v, 2, 3, 701) - 0.5) * 0.22;
        const warpV = (fbmTileable2D(u + 0.37, v + 0.61, 2, 3, 809) - 0.5) * 0.22;
        const wu = u + warpU;
        const wv = v + warpV;

        // R: Macro coverage (Perlin FBM + Worley fronts)
        const macroPerlin = fbmTileable2D(wu, wv, 3, 4, 911);
        const macroWorley = worleyTileable2D(wu, wv, 4, 1021);
        const coverage = remap01(macroPerlin * 0.65 + macroWorley * 0.35, 0.22, 0.78);

        // G: Cloud stratification / anvil type (0 = shallow cumulus, 0.5 = congestus, 1 = anvil)
        const typeNoise = fbmTileable2D(wu * 1.0 + 0.19, wv * 1.0 + 0.73, 4, 3, 1151);
        const cellType = worleyTileable2D(u, v, 3, 1277);
        const cloudType = remap01(typeNoise * 0.58 + cellType * 0.42, 0.24, 0.80);

        // B: Convective moisture & optical density factor
        const moistureRaw = fbmTileable2D(u + warpU * 0.5, v + warpV * 0.5, 4, 4, 1399);
        const moisture = remap01(moistureRaw, 0.20, 0.82, 0.18, 1.0);

        // A: High-altitude anisotropic cirrus wisp field
        const cirrusWarp = (fbmTileable2D(u, v, 3, 3, 1511) - 0.5) * 0.18;
        const cirrusStreak = fbmTileable2D(u + cirrusWarp, v * 2.0 - cirrusWarp, 4, 4, 1619);
        const cirrus = remap01(cirrusStreak, 0.36, 0.78);

        const o = (y * S + x) * 4;
        data[o] = clampByte(coverage);
        data[o + 1] = clampByte(cloudType);
        data[o + 2] = clampByte(moisture);
        data[o + 3] = clampByte(cirrus);
      }
    }

    const tex = new THREE.DataTexture(data, S, S, THREE.RGBAFormat, THREE.UnsignedByteType);
    tex.name = 'cloudWeatherMap2D';
    tex.wrapS = THREE.RepeatWrapping;
    tex.wrapT = THREE.RepeatWrapping;
    tex.minFilter = THREE.LinearMipmapLinearFilter;
    tex.magFilter = THREE.LinearFilter;
    tex.generateMipmaps = true;
    tex.unpackAlignment = 1;
    tex.colorSpace = THREE.NoColorSpace;
    tex.needsUpdate = true;
    return tex;
  }

  private createBlueNoiseTexture(): THREE.DataTexture {
    const S = BLUE_NOISE_SIZE;
    const ranks = buildBlueNoiseRankField(S, 424242);
    const data = new Uint8Array(S * S * 4);

    for (let y = 0; y < S; y++) {
      for (let x = 0; x < S; x++) {
        const idx = y * S + x;
        const r0 = ranks[idx];
        // Toroidally shifted independent blue noise sample in G
        const gx = (x + 29) % S;
        const gy = (y + 41) % S;
        const r1 = ranks[gy * S + gx];
        // Interleaved Gradient Noise (Jimenez) in B
        const ign = (52.9829189 * (((0.06711056 * x + 0.00583715 * y) % 1 + 1) % 1)) % 1;

        const o = idx * 4;
        data[o] = clampByte(r0);
        data[o + 1] = clampByte(r1);
        data[o + 2] = clampByte(ign);
        data[o + 3] = 255;
      }
    }

    const tex = new THREE.DataTexture(data, S, S, THREE.RGBAFormat, THREE.UnsignedByteType);
    tex.name = 'cloudBlueNoise64';
    tex.wrapS = THREE.RepeatWrapping;
    tex.wrapT = THREE.RepeatWrapping;
    tex.minFilter = THREE.NearestFilter;
    tex.magFilter = THREE.NearestFilter;
    tex.generateMipmaps = false;
    tex.unpackAlignment = 1;
    tex.colorSpace = THREE.NoColorSpace;
    tex.needsUpdate = true;
    return tex;
  }

  public dispose(): void {
    this.shapeTexture.dispose();
    this.weatherTexture.dispose();
    this.blueNoiseTexture.dispose();
  }
}
