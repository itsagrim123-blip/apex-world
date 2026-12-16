import * as THREE from 'three';

export interface TerrainPbrMaps {
  albedo: THREE.CanvasTexture;
  normal: THREE.CanvasTexture;
  roughness: THREE.CanvasTexture;
  normalRoughPacked: THREE.DataTexture;
}

export interface TerrainTextureSet {
  gravel: TerrainPbrMaps;
  meadow: TerrainPbrMaps;
  cliff: TerrainPbrMaps;
  coastalSand: TerrainPbrMaps;
  alpineGranite: TerrainPbrMaps;
  desertSandstone: TerrainPbrMaps;
  metroConcrete: TerrainPbrMaps;
  /** Depth=4 array texture (0: coastal, 1: alpine, 2: desert, 3: metropolis) */
  biomeSpecialtyAlbedoArray: THREE.DataArrayTexture;
  /** Depth=4 array texture storing packed (nx, ny, roughness, ao) */
  biomeSpecialtyNormalRoughArray: THREE.DataArrayTexture;
  dispose: () => void;
}

const TEX_SIZE = 512;

function clamp01(x: number): number {
  return x < 0 ? 0 : x > 1 ? 1 : x;
}

function clampByte(v: number): number {
  const n = Math.round(v);
  return n < 0 ? 0 : n > 255 ? 255 : n;
}

function hash2Periodic(ix: number, iy: number, period: number, seed: number): number {
  const wx = ((ix % period) + period) % period;
  const wy = ((iy % period) + period) % period;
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

  const a = hash2Periodic(ix, iy, period, seed);
  const b = hash2Periodic(ix + 1, iy, period, seed);
  const c = hash2Periodic(ix, iy + 1, period, seed);
  const d = hash2Periodic(ix + 1, iy + 1, period, seed);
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

function periodicWorley(
  u: number,
  v: number,
  cells: number,
  seed: number
): { f1: number; f2: number; cellId: number } {
  const x = u * cells;
  const y = v * cells;
  const ix = Math.floor(x);
  const iy = Math.floor(y);

  let f1 = 9.0;
  let f2 = 9.0;
  let cellId = 0;

  for (let dy = -1; dy <= 1; dy++) {
    for (let dx = -1; dx <= 1; dx++) {
      const cx = ix + dx;
      const cy = iy + dy;
      const jx = hash2Periodic(cx, cy, cells, seed);
      const jy = hash2Periodic(cx, cy, cells, seed + 53);
      const px = cx + 0.15 + jx * 0.7 - x;
      const py = cy + 0.15 + jy * 0.7 - y;
      const d = Math.sqrt(px * px + py * py);
      if (d < f1) {
        f2 = f1;
        f1 = d;
        cellId = hash2Periodic(cx, cy, cells, seed + 131);
      } else if (d < f2) {
        f2 = d;
      }
    }
  }
  return { f1, f2, cellId };
}

function makeCanvas(w: number, h: number): [HTMLCanvasElement, CanvasRenderingContext2D] {
  const canvas = document.createElement('canvas');
  canvas.width = w;
  canvas.height = h;
  const ctx = canvas.getContext('2d')!;
  return [canvas, ctx];
}

function setupCanvasTexture(
  canvas: HTMLCanvasElement,
  isColor: boolean,
  maxAnisotropy: number
): THREE.CanvasTexture {
  const tex = new THREE.CanvasTexture(canvas);
  tex.wrapS = THREE.RepeatWrapping;
  tex.wrapT = THREE.RepeatWrapping;
  tex.anisotropy = maxAnisotropy;
  tex.colorSpace = isColor ? THREE.SRGBColorSpace : THREE.NoColorSpace;
  tex.needsUpdate = true;
  return tex;
}

function buildPbrMapsFromBuffers(
  albedoRGBA: Uint8ClampedArray,
  heightBuf: Float32Array,
  roughBuf: Float32Array,
  aoBuf: Float32Array,
  normalStrength: number,
  maxAnisotropy: number
): { maps: TerrainPbrMaps; albedoBytes: Uint8Array; normalRoughBytes: Uint8Array } {
  const w = TEX_SIZE;
  const h = TEX_SIZE;

  const [albC, albCtx] = makeCanvas(w, h);
  const albImg = albCtx.createImageData(w, h);
  albImg.data.set(albedoRGBA);
  albCtx.putImageData(albImg, 0, 0);

  const [normC, normCtx] = makeCanvas(w, h);
  const normImg = normCtx.createImageData(w, h);
  const normData = normImg.data;

  const [roughC, roughCtx] = makeCanvas(w, h);
  const roughImg = roughCtx.createImageData(w, h);
  const roughData = roughImg.data;

  const normalRoughBytes = new Uint8Array(w * h * 4);
  const albedoBytes = new Uint8Array(albedoRGBA);

  for (let y = 0; y < h; y++) {
    const ym = (y - 1 + h) % h;
    const yp = (y + 1) % h;
    for (let x = 0; x < w; x++) {
      const xm = (x - 1 + w) % w;
      const xp = (x + 1) % w;

      const hL = heightBuf[y * w + xm];
      const hR = heightBuf[y * w + xp];
      const hD = heightBuf[ym * w + x];
      const hU = heightBuf[yp * w + x];

      const dx = (hL - hR) * normalStrength;
      const dy = (hD - hU) * normalStrength;
      const invLen = 1 / Math.sqrt(dx * dx + dy * dy + 1.0);

      const nx = clampByte((dx * invLen * 0.5 + 0.5) * 255);
      const ny = clampByte((dy * invLen * 0.5 + 0.5) * 255);
      const nz = clampByte((invLen * 0.5 + 0.5) * 255);
      const rByte = clampByte(clamp01(roughBuf[y * w + x]) * 255);
      const aoByte = clampByte(clamp01(aoBuf[y * w + x]) * 255);

      const idx = (y * w + x) * 4;
      normData[idx] = nx;
      normData[idx + 1] = ny;
      normData[idx + 2] = nz;
      normData[idx + 3] = 255;

      roughData[idx] = rByte;
      roughData[idx + 1] = rByte;
      roughData[idx + 2] = rByte;
      roughData[idx + 3] = 255;

      normalRoughBytes[idx] = nx;
      normalRoughBytes[idx + 1] = ny;
      normalRoughBytes[idx + 2] = rByte;
      normalRoughBytes[idx + 3] = aoByte;
    }
  }

  normCtx.putImageData(normImg, 0, 0);
  roughCtx.putImageData(roughImg, 0, 0);

  const normalRoughPacked = new THREE.DataTexture(
    normalRoughBytes,
    w,
    h,
    THREE.RGBAFormat,
    THREE.UnsignedByteType
  );
  normalRoughPacked.wrapS = THREE.RepeatWrapping;
  normalRoughPacked.wrapT = THREE.RepeatWrapping;
  normalRoughPacked.magFilter = THREE.LinearFilter;
  normalRoughPacked.minFilter = THREE.LinearMipmapLinearFilter;
  normalRoughPacked.generateMipmaps = true;
  normalRoughPacked.anisotropy = maxAnisotropy;
  normalRoughPacked.colorSpace = THREE.NoColorSpace;
  normalRoughPacked.needsUpdate = true;

  return {
    maps: {
      albedo: setupCanvasTexture(albC, true, maxAnisotropy),
      normal: setupCanvasTexture(normC, false, maxAnisotropy),
      roughness: setupCanvasTexture(roughC, false, maxAnisotropy),
      normalRoughPacked,
    },
    albedoBytes,
    normalRoughBytes,
  };
}

function generateGravelBuffers() {
  const n = TEX_SIZE * TEX_SIZE;
  const alb = new Uint8ClampedArray(n * 4);
  const h = new Float32Array(n);
  const r = new Float32Array(n);
  const ao = new Float32Array(n);

  // Target palette: #7A7267 (122, 114, 103)
  for (let y = 0; y < TEX_SIZE; y++) {
    const v = y / TEX_SIZE;
    for (let x = 0; x < TEX_SIZE; x++) {
      const u = x / TEX_SIZE;
      const baseNoise = periodicFbm(u, v, 8, 4, 101);
      const fineNoise = periodicFbm(u, v, 32, 3, 211);
      const stonesA = periodicWorley(u, v, 24, 307);
      const stonesB = periodicWorley(u + 0.13, v + 0.29, 44, 419);

      const pebbleA = clamp01((0.36 - stonesA.f1) * 4.2) * (0.55 + 0.45 * stonesA.cellId);
      const pebbleB = clamp01((0.34 - stonesB.f1) * 4.5) * 0.55;
      const stoneMask = Math.max(pebbleA, pebbleB);

      const heightVal = clamp01(baseNoise * 0.35 + fineNoise * 0.25 + stoneMask * 0.55);
      const idx = y * TEX_SIZE + x;
      h[idx] = heightVal;
      r[idx] = clamp01(0.95 - stoneMask * 0.18 + (fineNoise - 0.5) * 0.08);
      ao[idx] = clamp01(0.74 + heightVal * 0.28);

      const tone = 0.8 + baseNoise * 0.3 + (stonesA.cellId - 0.5) * 0.18 * stoneMask;
      const cr = 122 * tone + fineNoise * 14;
      const cg = 114 * tone + fineNoise * 12;
      const cb = 103 * tone + fineNoise * 10;

      const p = idx * 4;
      alb[p] = clampByte(cr);
      alb[p + 1] = clampByte(cg);
      alb[p + 2] = clampByte(cb);
      alb[p + 3] = 255;
    }
  }
  return { alb, h, r, ao };
}

function generateMeadowBuffers() {
  const n = TEX_SIZE * TEX_SIZE;
  const alb = new Uint8ClampedArray(n * 4);
  const h = new Float32Array(n);
  const r = new Float32Array(n);
  const ao = new Float32Array(n);

  // Target palette: #4A5D36 (74,93,54), #6B7042 (107,112,66), #8C7A4B (140,122,75)
  for (let y = 0; y < TEX_SIZE; y++) {
    const v = y / TEX_SIZE;
    for (let x = 0; x < TEX_SIZE; x++) {
      const u = x / TEX_SIZE;
      const macro = periodicFbm(u, v, 6, 4, 503);
      const streaks = periodicFbm(u * 1.0, (v * 0.5 + macro * 0.2) % 1, 32, 3, 607);
      const micro = periodicFbm(u, v, 48, 2, 709);

      const dryMix = clamp01((macro - 0.42) * 2.1);
      const lushMix = clamp01((0.55 - macro) * 2.2);

      let cr = 107 + (140 - 107) * dryMix + (74 - 107) * lushMix;
      let cg = 112 + (122 - 112) * dryMix + (93 - 112) * lushMix;
      let cb = 66 + (75 - 66) * dryMix + (54 - 66) * lushMix;

      const bladeShade = 0.82 + streaks * 0.34 + (micro - 0.5) * 0.14;
      cr *= bladeShade;
      cg *= bladeShade;
      cb *= bladeShade;

      const idx = y * TEX_SIZE + x;
      h[idx] = clamp01(streaks * 0.65 + micro * 0.35);
      r[idx] = clamp01(0.88 - streaks * 0.1 + dryMix * 0.06);
      ao[idx] = clamp01(0.68 + streaks * 0.34);

      const p = idx * 4;
      alb[p] = clampByte(cr);
      alb[p + 1] = clampByte(cg);
      alb[p + 2] = clampByte(cb);
      alb[p + 3] = 255;
    }
  }
  return { alb, h, r, ao };
}

function generateCliffBuffers() {
  const n = TEX_SIZE * TEX_SIZE;
  const alb = new Uint8ClampedArray(n * 4);
  const h = new Float32Array(n);
  const r = new Float32Array(n);
  const ao = new Float32Array(n);

  // Target palette: #52565E (82,86,94) and #6E685F (110,104,95)
  for (let y = 0; y < TEX_SIZE; y++) {
    const v = y / TEX_SIZE;
    for (let x = 0; x < TEX_SIZE; x++) {
      const u = x / TEX_SIZE;
      const warp = periodicFbm(u, v, 4, 3, 809) * 0.12;
      const strataWave = Math.sin((v + warp) * Math.PI * 2 * 10);
      const strataBand = clamp01(0.5 + 0.5 * strataWave + (periodicNoise(u, v, 16, 821) - 0.5) * 0.35);

      const cracks = periodicWorley(u, v, 10, 907);
      const edgeDist = cracks.f2 - cracks.f1;
      const crevice = 1.0 - clamp01(edgeDist * 7.5);

      const grain = periodicFbm(u, v, 24, 3, 941);
      const heightVal = clamp01(0.62 + strataBand * 0.28 + grain * 0.18 - crevice * 0.58);

      const warmMix = strataBand;
      let cr = 82 + (110 - 82) * warmMix;
      let cg = 86 + (104 - 86) * warmMix;
      let cb = 94 + (95 - 94) * warmMix;

      const shade = (0.85 + grain * 0.3) * (1.0 - crevice * 0.36);
      cr *= shade;
      cg *= shade;
      cb *= shade;

      const idx = y * TEX_SIZE + x;
      h[idx] = heightVal;
      r[idx] = clamp01(0.84 + crevice * 0.14 - grain * 0.08);
      ao[idx] = clamp01(1.0 - crevice * 0.55);

      const p = idx * 4;
      alb[p] = clampByte(cr);
      alb[p + 1] = clampByte(cg);
      alb[p + 2] = clampByte(cb);
      alb[p + 3] = 255;
    }
  }
  return { alb, h, r, ao };
}

function generateCoastalSandBuffers() {
  const n = TEX_SIZE * TEX_SIZE;
  const alb = new Uint8ClampedArray(n * 4);
  const h = new Float32Array(n);
  const r = new Float32Array(n);
  const ao = new Float32Array(n);

  // Target palette: #B89F7D (184,159,125)
  for (let y = 0; y < TEX_SIZE; y++) {
    const v = y / TEX_SIZE;
    for (let x = 0; x < TEX_SIZE; x++) {
      const u = x / TEX_SIZE;
      const macro = periodicFbm(u, v, 6, 3, 1103);
      const ripple = 0.5 + 0.5 * Math.sin((u * 14 + v * 4 + macro * 1.4) * Math.PI * 2);
      const grain = periodicFbm(u, v, 48, 2, 1151);

      const idx = y * TEX_SIZE + x;
      h[idx] = clamp01(ripple * 0.55 + grain * 0.25 + macro * 0.2);
      r[idx] = clamp01(0.76 - (1 - ripple) * 0.14 + (grain - 0.5) * 0.08);
      ao[idx] = clamp01(0.84 + ripple * 0.16);

      const shade = 0.88 + ripple * 0.15 + (grain - 0.5) * 0.12;
      const p = idx * 4;
      alb[p] = clampByte(184 * shade);
      alb[p + 1] = clampByte(159 * shade);
      alb[p + 2] = clampByte(125 * shade);
      alb[p + 3] = 255;
    }
  }
  return { alb, h, r, ao };
}

function generateAlpineGraniteBuffers() {
  const n = TEX_SIZE * TEX_SIZE;
  const alb = new Uint8ClampedArray(n * 4);
  const h = new Float32Array(n);
  const r = new Float32Array(n);
  const ao = new Float32Array(n);

  // Target palette: #9AA5B1 (154,165,177) with snow dust pockets
  for (let y = 0; y < TEX_SIZE; y++) {
    const v = y / TEX_SIZE;
    for (let x = 0; x < TEX_SIZE; x++) {
      const u = x / TEX_SIZE;
      const scree = periodicWorley(u, v, 20, 1217);
      const macro = periodicFbm(u, v, 8, 4, 1259);
      const speckle = periodicFbm(u, v, 48, 2, 1301);

      const angular = clamp01((scree.f2 - scree.f1) * 4.5);
      const snowPocket = clamp01((macro * 0.7 + (1 - angular) * 0.3 - 0.56) * 4.0);

      let cr = 132 + 24 * scree.cellId + (speckle - 0.5) * 26;
      let cg = 142 + 24 * scree.cellId + (speckle - 0.5) * 26;
      let cb = 154 + 24 * scree.cellId + (speckle - 0.5) * 26;

      cr = cr + (226 - cr) * snowPocket * 0.78;
      cg = cg + (234 - cg) * snowPocket * 0.78;
      cb = cb + (244 - cb) * snowPocket * 0.78;

      const idx = y * TEX_SIZE + x;
      h[idx] = clamp01(angular * 0.55 + macro * 0.3 + speckle * 0.15);
      r[idx] = clamp01(0.84 - snowPocket * 0.25 + (1 - angular) * 0.1);
      ao[idx] = clamp01(0.66 + angular * 0.34);

      const p = idx * 4;
      alb[p] = clampByte(cr);
      alb[p + 1] = clampByte(cg);
      alb[p + 2] = clampByte(cb);
      alb[p + 3] = 255;
    }
  }
  return { alb, h, r, ao };
}

function generateDesertSandstoneBuffers() {
  const n = TEX_SIZE * TEX_SIZE;
  const alb = new Uint8ClampedArray(n * 4);
  const h = new Float32Array(n);
  const r = new Float32Array(n);
  const ao = new Float32Array(n);

  // Target palette: Navajo sandstone strata #9E472A (158,71,42) and #C26B43 (194,107,67)
  for (let y = 0; y < TEX_SIZE; y++) {
    const v = y / TEX_SIZE;
    for (let x = 0; x < TEX_SIZE; x++) {
      const u = x / TEX_SIZE;
      const warp = periodicFbm(u, v, 4, 3, 1409) * 0.08;
      const strataA = 0.5 + 0.5 * Math.sin((v + warp) * Math.PI * 2 * 14);
      const strataB = 0.5 + 0.5 * Math.cos((v + warp * 0.5) * Math.PI * 2 * 6 + 0.8);
      const bandMix = clamp01(strataA * 0.65 + strataB * 0.35);

      const grain = periodicFbm(u, v, 32, 3, 1453);
      const varnish = clamp01((periodicFbm(u * 2, v * 0.5, 8, 2, 1487) - 0.55) * 2.5);

      let cr = 158 + (194 - 158) * bandMix + (grain - 0.5) * 22;
      let cg = 71 + (107 - 71) * bandMix + (grain - 0.5) * 16;
      let cb = 42 + (67 - 42) * bandMix + (grain - 0.5) * 12;

      // Dark manganese desert varnish streaks
      cr *= 1.0 - varnish * 0.24;
      cg *= 1.0 - varnish * 0.26;
      cb *= 1.0 - varnish * 0.22;

      const idx = y * TEX_SIZE + x;
      h[idx] = clamp01(0.45 + bandMix * 0.38 + grain * 0.17);
      r[idx] = clamp01(0.88 - varnish * 0.16 + (grain - 0.5) * 0.08);
      ao[idx] = clamp01(0.75 + bandMix * 0.25);

      const p = idx * 4;
      alb[p] = clampByte(cr);
      alb[p + 1] = clampByte(cg);
      alb[p + 2] = clampByte(cb);
      alb[p + 3] = 255;
    }
  }
  return { alb, h, r, ao };
}

function generateMetroConcreteBuffers() {
  const n = TEX_SIZE * TEX_SIZE;
  const alb = new Uint8ClampedArray(n * 4);
  const h = new Float32Array(n);
  const r = new Float32Array(n);
  const ao = new Float32Array(n);

  // Architectural brushed concrete slabs with subtle turf expansion seams
  for (let y = 0; y < TEX_SIZE; y++) {
    const v = y / TEX_SIZE;
    for (let x = 0; x < TEX_SIZE; x++) {
      const u = x / TEX_SIZE;
      const gx = (u * 4) % 1;
      const gy = (v * 4) % 1;
      const seam = gx < 0.024 || gy < 0.024 ? 1 : 0;
      const grain = periodicFbm(u, v, 32, 3, 1601);
      const slabHash = hash2Periodic(Math.floor(u * 4), Math.floor(v * 4), 4, 1627);

      const idx = y * TEX_SIZE + x;
      h[idx] = clamp01((seam ? 0.2 : 0.72) + (grain - 0.5) * 0.16);
      r[idx] = clamp01(0.76 + (grain - 0.5) * 0.14 + seam * 0.15);
      ao[idx] = seam ? 0.52 : 0.94;

      const tone = (0.88 + slabHash * 0.16 + (grain - 0.5) * 0.12) * (seam ? 0.65 : 1.0);
      const p = idx * 4;
      alb[p] = clampByte(86 * tone);
      alb[p + 1] = clampByte(92 * tone);
      alb[p + 2] = clampByte(101 * tone);
      alb[p + 3] = 255;
    }
  }
  return { alb, h, r, ao };
}

export function createTerrainTextureSet(maxAnisotropy = 8): TerrainTextureSet {
  const gravelRaw = generateGravelBuffers();
  const meadowRaw = generateMeadowBuffers();
  const cliffRaw = generateCliffBuffers();
  const coastalRaw = generateCoastalSandBuffers();
  const alpineRaw = generateAlpineGraniteBuffers();
  const desertRaw = generateDesertSandstoneBuffers();
  const metroRaw = generateMetroConcreteBuffers();

  const gravelBuilt = buildPbrMapsFromBuffers(gravelRaw.alb, gravelRaw.h, gravelRaw.r, gravelRaw.ao, 2.2, maxAnisotropy);
  const meadowBuilt = buildPbrMapsFromBuffers(meadowRaw.alb, meadowRaw.h, meadowRaw.r, meadowRaw.ao, 1.8, maxAnisotropy);
  const cliffBuilt = buildPbrMapsFromBuffers(cliffRaw.alb, cliffRaw.h, cliffRaw.r, cliffRaw.ao, 2.9, maxAnisotropy);
  const coastalBuilt = buildPbrMapsFromBuffers(coastalRaw.alb, coastalRaw.h, coastalRaw.r, coastalRaw.ao, 1.4, maxAnisotropy);
  const alpineBuilt = buildPbrMapsFromBuffers(alpineRaw.alb, alpineRaw.h, alpineRaw.r, alpineRaw.ao, 2.4, maxAnisotropy);
  const desertBuilt = buildPbrMapsFromBuffers(desertRaw.alb, desertRaw.h, desertRaw.r, desertRaw.ao, 2.6, maxAnisotropy);
  const metroBuilt = buildPbrMapsFromBuffers(metroRaw.alb, metroRaw.h, metroRaw.r, metroRaw.ao, 1.3, maxAnisotropy);

  // Pack 4 biome specialty layers into WebGL2 DataArrayTextures (depth = 4)
  const layerBytes = TEX_SIZE * TEX_SIZE * 4;
  const specAlbArrData = new Uint8Array(layerBytes * 4);
  const specNormArrData = new Uint8Array(layerBytes * 4);

  const layers = [coastalBuilt, alpineBuilt, desertBuilt, metroBuilt];
  for (let i = 0; i < 4; i++) {
    specAlbArrData.set(layers[i].albedoBytes, i * layerBytes);
    specNormArrData.set(layers[i].normalRoughBytes, i * layerBytes);
  }

  const biomeSpecialtyAlbedoArray = new THREE.DataArrayTexture(
    specAlbArrData,
    TEX_SIZE,
    TEX_SIZE,
    4
  );
  biomeSpecialtyAlbedoArray.format = THREE.RGBAFormat;
  biomeSpecialtyAlbedoArray.type = THREE.UnsignedByteType;
  biomeSpecialtyAlbedoArray.wrapS = THREE.RepeatWrapping;
  biomeSpecialtyAlbedoArray.wrapT = THREE.RepeatWrapping;
  biomeSpecialtyAlbedoArray.magFilter = THREE.LinearFilter;
  biomeSpecialtyAlbedoArray.minFilter = THREE.LinearMipmapLinearFilter;
  biomeSpecialtyAlbedoArray.generateMipmaps = true;
  biomeSpecialtyAlbedoArray.anisotropy = maxAnisotropy;
  biomeSpecialtyAlbedoArray.colorSpace = THREE.NoColorSpace;
  biomeSpecialtyAlbedoArray.needsUpdate = true;

  const biomeSpecialtyNormalRoughArray = new THREE.DataArrayTexture(
    specNormArrData,
    TEX_SIZE,
    TEX_SIZE,
    4
  );
  biomeSpecialtyNormalRoughArray.format = THREE.RGBAFormat;
  biomeSpecialtyNormalRoughArray.type = THREE.UnsignedByteType;
  biomeSpecialtyNormalRoughArray.wrapS = THREE.RepeatWrapping;
  biomeSpecialtyNormalRoughArray.wrapT = THREE.RepeatWrapping;
  biomeSpecialtyNormalRoughArray.magFilter = THREE.LinearFilter;
  biomeSpecialtyNormalRoughArray.minFilter = THREE.LinearMipmapLinearFilter;
  biomeSpecialtyNormalRoughArray.generateMipmaps = true;
  biomeSpecialtyNormalRoughArray.anisotropy = maxAnisotropy;
  biomeSpecialtyNormalRoughArray.colorSpace = THREE.NoColorSpace;
  biomeSpecialtyNormalRoughArray.needsUpdate = true;

  const allSets: TerrainPbrMaps[] = [
    gravelBuilt.maps,
    meadowBuilt.maps,
    cliffBuilt.maps,
    coastalBuilt.maps,
    alpineBuilt.maps,
    desertBuilt.maps,
    metroBuilt.maps,
  ];

  return {
    gravel: gravelBuilt.maps,
    meadow: meadowBuilt.maps,
    cliff: cliffBuilt.maps,
    coastalSand: coastalBuilt.maps,
    alpineGranite: alpineBuilt.maps,
    desertSandstone: desertBuilt.maps,
    metroConcrete: metroBuilt.maps,
    biomeSpecialtyAlbedoArray,
    biomeSpecialtyNormalRoughArray,
    dispose: () => {
      for (const s of allSets) {
        s.albedo.dispose();
        s.normal.dispose();
        s.roughness.dispose();
        s.normalRoughPacked.dispose();
      }
      biomeSpecialtyAlbedoArray.dispose();
      biomeSpecialtyNormalRoughArray.dispose();
    },
  };
}
