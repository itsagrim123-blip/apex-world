import * as THREE from 'three';
import { LOOK_SPEC, normalizeMaterialTextureSpaces } from '../../core/PerfAndLookSpec';
import { WorldEnvironmentState } from '../WorldEnvironmentState';

export type TreeSpeciesId =
  | 'alpine_fir'
  | 'coastal_cypress'
  | 'valley_oak'
  | 'fan_palm'
  | 'desert_saguaro'
  | 'desert_juniper'
  | 'urban_maple'
  | 'coastal_shrub';

export interface TreeArchetype {
  id: TreeSpeciesId;
  trunkGeometry: THREE.BufferGeometry;
  trunkMaterial: THREE.MeshStandardMaterial;
  canopyGeometry: THREE.BufferGeometry | null;
  canopyMaterial: THREE.MeshStandardMaterial | null;
  proxyTrunkGeometry: THREE.BufferGeometry;
  proxyCanopyGeometry: THREE.BufferGeometry | null;
  boundingRadius: number;
  baseHeightM: number;
}

export interface TreeLibrarySet {
  archetypes: Record<TreeSpeciesId, TreeArchetype>;
  dispose: () => void;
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

function makeCanvas(w: number, h: number): [HTMLCanvasElement, CanvasRenderingContext2D] {
  const c = document.createElement('canvas');
  c.width = w;
  c.height = h;
  return [c, c.getContext('2d')!];
}

function clampByte(v: number): number {
  const n = Math.round(v);
  return n < 0 ? 0 : n > 255 ? 255 : n;
}

function buildNormalCanvasFromHeight(
  height: Float32Array,
  w: number,
  h: number,
  strength: number
): HTMLCanvasElement {
  const [canvas, ctx] = makeCanvas(w, h);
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
      d[p] = clampByte((dx * inv * 0.5 + 0.5) * 255);
      d[p + 1] = clampByte((dy * inv * 0.5 + 0.5) * 255);
      d[p + 2] = clampByte((inv * 0.5 + 0.5) * 255);
      d[p + 3] = 255;
    }
  }
  ctx.putImageData(img, 0, 0);
  return canvas;
}

function toTex(canvas: HTMLCanvasElement, isColor: boolean, wrapRepeat = true): THREE.CanvasTexture {
  const tex = new THREE.CanvasTexture(canvas);
  tex.wrapS = wrapRepeat ? THREE.RepeatWrapping : THREE.ClampToEdgeWrapping;
  tex.wrapT = wrapRepeat ? THREE.RepeatWrapping : THREE.ClampToEdgeWrapping;
  tex.colorSpace = isColor ? THREE.SRGBColorSpace : THREE.NoColorSpace;
  tex.anisotropy = 4;
  tex.needsUpdate = true;
  return tex;
}

/**
 * Generates 256x512 procedural fissured bark PBR sets (Albedo + Normal + Roughness).
 */
function createBarkPbrSet(
  variant: 'conifer' | 'cypress' | 'palm' | 'saguaro'
): { albedo: THREE.CanvasTexture; normal: THREE.CanvasTexture; roughness: THREE.CanvasTexture } {
  const w = 256;
  const h = 512;
  const [albC, albCtx] = makeCanvas(w, h);
  const [roughC, roughCtx] = makeCanvas(w, h);
  const albImg = albCtx.createImageData(w, h);
  const roughImg = roughCtx.createImageData(w, h);
  const hBuf = new Float32Array(w * h);

  for (let y = 0; y < h; y++) {
    const v = y / h;
    for (let x = 0; x < w; x++) {
      const u = x / w;
      const idx = y * w + x;
      const p = idx * 4;

      if (variant === 'palm') {
        const ring = Math.sin(v * Math.PI * 2 * 26 + Math.sin(u * Math.PI * 2 * 4) * 0.45);
        const fiber = Math.sin(u * Math.PI * 2 * 18 + v * 12) * 0.5 + 0.5;
        const elev = 0.5 + ring * 0.35 + (fiber - 0.5) * 0.18;
        hBuf[idx] = elev;
        const shade = 0.72 + elev * 0.48;
        albImg.data[p] = clampByte(96 * shade);
        albImg.data[p + 1] = clampByte(78 * shade);
        albImg.data[p + 2] = clampByte(62 * shade);
        albImg.data[p + 3] = 255;
        const rb = clampByte((0.88 - elev * 0.14) * 255);
        roughImg.data[p] = rb;
        roughImg.data[p + 1] = rb;
        roughImg.data[p + 2] = rb;
        roughImg.data[p + 3] = 255;
      } else if (variant === 'saguaro') {
        const rib = 0.5 + 0.5 * Math.cos(u * Math.PI * 2 * 14);
        const crease = Math.pow(rib, 0.7);
        const micro = Math.sin(u * 90 + v * 140) * 0.05;
        const elev = crease * 0.85 + micro;
        hBuf[idx] = elev;
        const tone = 0.75 + crease * 0.35;
        albImg.data[p] = clampByte(74 * tone);
        albImg.data[p + 1] = clampByte(102 * tone);
        albImg.data[p + 2] = clampByte(60 * tone);
        albImg.data[p + 3] = 255;
        const rb = clampByte((0.62 + (1 - crease) * 0.22) * 255);
        roughImg.data[p] = rb;
        roughImg.data[p + 1] = rb;
        roughImg.data[p + 2] = rb;
        roughImg.data[p + 3] = 255;
      } else {
        const freqX = variant === 'conifer' ? 14 : 11;
        const furrow =
          Math.sin(u * Math.PI * 2 * freqX + Math.sin(v * Math.PI * 2 * 6) * 1.4) * 0.5 + 0.5;
        const plate =
          Math.sin(v * Math.PI * 2 * 12 + Math.cos(u * Math.PI * 2 * 5) * 1.8) * 0.5 + 0.5;
        const fine = Math.sin(u * 110 + v * 48) * 0.1 + 0.5;
        const elev = furrow * 0.62 + plate * 0.26 + fine * 0.12;
        hBuf[idx] = elev;

        const baseR = variant === 'conifer' ? 84 : 108;
        const baseG = variant === 'conifer' ? 63 : 103;
        const baseB = variant === 'conifer' ? 50 : 94;
        const fissureShade = 0.52 + elev * 0.68;

        albImg.data[p] = clampByte(baseR * fissureShade);
        albImg.data[p + 1] = clampByte(baseG * fissureShade);
        albImg.data[p + 2] = clampByte(baseB * fissureShade);
        albImg.data[p + 3] = 255;

        const rb = clampByte((0.94 - elev * 0.18) * 255);
        roughImg.data[p] = rb;
        roughImg.data[p + 1] = rb;
        roughImg.data[p + 2] = rb;
        roughImg.data[p + 3] = 255;
      }
    }
  }

  albCtx.putImageData(albImg, 0, 0);
  roughCtx.putImageData(roughImg, 0, 0);
  const normC = buildNormalCanvasFromHeight(hBuf, w, h, variant === 'saguaro' ? 1.8 : 2.8);

  return {
    albedo: toTex(albC, true, true),
    normal: toTex(normC, false, true),
    roughness: toTex(roughC, false, true),
  };
}

/**
 * Generates crisp 512x512 alpha-cutout branch/leaf spray cards.
 */
function createPineNeedleCardTexture(): THREE.CanvasTexture {
  const [c, ctx] = makeCanvas(512, 512);
  const rand = mulberry32(4102);
  ctx.clearRect(0, 0, 512, 512);

  // Main woody shoot spine
  ctx.strokeStyle = '#4B3A2C';
  ctx.lineWidth = 8;
  ctx.lineCap = 'round';
  ctx.beginPath();
  ctx.moveTo(256, 498);
  ctx.quadraticCurveTo(252, 260, 256, 44);
  ctx.stroke();

  const shoots: Array<[number, number, number, number]> = [
    [256, 430, 118, 300],
    [256, 420, 392, 290],
    [255, 340, 86, 200],
    [255, 330, 422, 190],
    [255, 250, 108, 120],
    [255, 240, 404, 112],
    [256, 160, 165, 62],
    [256, 155, 348, 56],
  ];

  // Draw dense crisp pine needles along main spine & lateral shoots
  const drawNeedlesAlong = (x0: number, y0: number, x1: number, y1: number, count: number) => {
    const dx = x1 - x0;
    const dy = y1 - y0;
    const baseAngle = Math.atan2(dy, dx);
    ctx.strokeStyle = '#534131';
    ctx.lineWidth = 4;
    ctx.beginPath();
    ctx.moveTo(x0, y0);
    ctx.lineTo(x1, y1);
    ctx.stroke();

    for (let i = 0; i < count; i++) {
      const t = i / count;
      const sx = x0 + dx * t;
      const sy = y0 + dy * t;
      for (const side of [-1, 1]) {
        const ang = baseAngle + side * (0.45 + rand() * 0.42);
        const len = (24 + rand() * 22) * (1 - t * 0.3);
        const shade = rand();
        ctx.strokeStyle =
          shade < 0.33 ? '#263B23' : shade < 0.72 ? '#344F2E' : '#466238';
        ctx.lineWidth = 2.2;
        ctx.beginPath();
        ctx.moveTo(sx, sy);
        ctx.lineTo(sx + Math.cos(ang) * len, sy + Math.sin(ang) * len);
        ctx.stroke();
      }
    }
  };

  for (const [x0, y0, x1, y1] of shoots) {
    drawNeedlesAlong(x0, y0, x1, y1, 46);
  }
  drawNeedlesAlong(256, 480, 256, 36, 62);

  return toTex(c, true, false);
}

function createCypressPadCardTexture(): THREE.CanvasTexture {
  const [c, ctx] = makeCanvas(512, 512);
  const rand = mulberry32(5209);
  ctx.clearRect(0, 0, 512, 512);

  // Branching woody twigs
  ctx.strokeStyle = '#554B41';
  ctx.lineCap = 'round';
  ctx.lineWidth = 7;
  ctx.beginPath();
  ctx.moveTo(256, 495);
  ctx.lineTo(256, 180);
  ctx.stroke();

  const twigs = 14;
  for (let i = 0; i < twigs; i++) {
    const startY = 420 - i * 20;
    const dir = i % 2 === 0 ? -1 : 1;
    const endX = 256 + dir * (65 + rand() * 145);
    const endY = startY - (40 + rand() * 90);
    ctx.lineWidth = 3.5;
    ctx.beginPath();
    ctx.moveTo(256, startY);
    ctx.lineTo(endX, endY);
    ctx.stroke();

    // Tight scale-foliage spray rosettes along twig
    const tufts = 18;
    for (let j = 0; j < tufts; j++) {
      const t = 0.25 + (j / tufts) * 0.85;
      const cx = 256 + (endX - 256) * t + (rand() - 0.5) * 32;
      const cy = startY + (endY - startY) * t + (rand() - 0.5) * 28;
      const shade = rand();
      ctx.fillStyle = shade < 0.35 ? '#2D4530' : shade < 0.72 ? '#3B563B' : '#4E6946';
      for (let f = 0; f < 5; f++) {
        const ang = rand() * Math.PI * 2;
        const r = 8 + rand() * 12;
        ctx.beginPath();
        ctx.ellipse(
          cx + Math.cos(ang) * r * 0.45,
          cy + Math.sin(ang) * r * 0.45,
          r,
          r * 0.55,
          ang,
          0,
          Math.PI * 2
        );
        ctx.fill();
      }
    }
  }

  return toTex(c, true, false);
}

function createBroadleafCardTexture(style: 'oak' | 'maple'): THREE.CanvasTexture {
  const [c, ctx] = makeCanvas(512, 512);
  const rand = mulberry32(style === 'oak' ? 6301 : 7403);
  ctx.clearRect(0, 0, 512, 512);

  // Branch skeleton
  ctx.strokeStyle = '#4B3E31';
  ctx.lineCap = 'round';
  ctx.lineWidth = 7;
  ctx.beginPath();
  ctx.moveTo(256, 496);
  ctx.quadraticCurveTo(248, 280, 256, 95);
  ctx.stroke();

  const drawOakLeaf = (cx: number, cy: number, ang: number, sz: number, col: string) => {
    ctx.save();
    ctx.translate(cx, cy);
    ctx.rotate(ang);
    ctx.fillStyle = col;
    ctx.beginPath();
    ctx.moveTo(0, sz * 0.55);
    const lobes = 4;
    for (let i = 0; i <= lobes; i++) {
      const t = i / lobes;
      const y = sz * (0.45 - t * 1.1);
      const w = Math.sin(t * Math.PI * 0.92) * sz * (i % 2 === 0 ? 0.48 : 0.24);
      ctx.lineTo(-w, y);
    }
    ctx.lineTo(0, -sz * 0.72);
    for (let i = lobes; i >= 0; i--) {
      const t = i / lobes;
      const y = sz * (0.45 - t * 1.1);
      const w = Math.sin(t * Math.PI * 0.92) * sz * (i % 2 === 0 ? 0.48 : 0.24);
      ctx.lineTo(w, y);
    }
    ctx.closePath();
    ctx.fill();
    ctx.restore();
  };

  const drawMapleLeaf = (cx: number, cy: number, ang: number, sz: number, col: string) => {
    ctx.save();
    ctx.translate(cx, cy);
    ctx.rotate(ang);
    ctx.fillStyle = col;
    ctx.beginPath();
    ctx.moveTo(0, sz * 0.4);
    const pts: Array<[number, number]> = [
      [-sz * 0.58, sz * 0.16],
      [-sz * 0.26, sz * 0.04],
      [-sz * 0.64, -sz * 0.28],
      [-sz * 0.2, -sz * 0.24],
      [0, -sz * 0.75],
      [sz * 0.2, -sz * 0.24],
      [sz * 0.64, -sz * 0.28],
      [sz * 0.26, sz * 0.04],
      [sz * 0.58, sz * 0.16],
    ];
    for (const [px, py] of pts) ctx.lineTo(px, py);
    ctx.closePath();
    ctx.fill();
    ctx.restore();
  };

  const branches = 9;
  for (let b = 0; b < branches; b++) {
    const sy = 445 - b * 40;
    const dir = b % 2 === 0 ? -1 : 1;
    const ex = 256 + dir * (70 + rand() * 135);
    const ey = sy - (45 + rand() * 85);

    ctx.strokeStyle = '#4B3E31';
    ctx.lineWidth = 3.5;
    ctx.beginPath();
    ctx.moveTo(256, sy);
    ctx.lineTo(ex, ey);
    ctx.stroke();

    for (let k = 0; k < 11; k++) {
      const t = 0.2 + (k / 11) * 0.85;
      const lx = 256 + (ex - 256) * t + (rand() - 0.5) * 44;
      const ly = sy + (ey - sy) * t + (rand() - 0.5) * 40;
      const r = rand();
      const col =
        style === 'oak'
          ? r < 0.34
            ? '#3F542E'
            : r < 0.72
              ? '#516739'
              : '#6B7641'
          : r < 0.34
            ? '#425E34'
            : r < 0.72
              ? '#56723E'
              : '#6E8247';
      const ang = rand() * Math.PI * 2;
      const sz = 24 + rand() * 18;
      if (style === 'oak') drawOakLeaf(lx, ly, ang, sz, col);
      else drawMapleLeaf(lx, ly, ang, sz, col);
    }
  }

  return toTex(c, true, false);
}

function createPalmFrondTexture(): THREE.CanvasTexture {
  const [c, ctx] = makeCanvas(512, 512);
  const rand = mulberry32(8511);
  ctx.clearRect(0, 0, 512, 512);

  // Central rachis rib running vertically (V = 0..1)
  ctx.strokeStyle = '#5F6B3B';
  ctx.lineWidth = 10;
  ctx.lineCap = 'round';
  ctx.beginPath();
  ctx.moveTo(256, 505);
  ctx.lineTo(256, 18);
  ctx.stroke();

  const pairs = 38;
  for (let i = 0; i < pairs; i++) {
    const t = i / (pairs - 1);
    const y = 475 - t * 445;
    const span = Math.sin(Math.pow(t, 0.75) * Math.PI * 0.92) * 215 + 16;

    for (const side of [-1, 1]) {
      const tipX = 256 + side * span;
      const tipY = y - 28 - t * 24 + (rand() - 0.5) * 8;
      const r = rand();
      ctx.fillStyle =
        t < 0.14
          ? '#696A3A'
          : r < 0.35
            ? '#35532E'
            : r < 0.72
              ? '#456538'
              : '#5A7542';

      ctx.beginPath();
      ctx.moveTo(256, y + 6);
      ctx.quadraticCurveTo(256 + side * span * 0.52, y - 16, tipX, tipY);
      ctx.quadraticCurveTo(256 + side * span * 0.52, y - 4, 256, y - 4);
      ctx.closePath();
      ctx.fill();
    }
  }

  return toTex(c, true, false);
}

/**
 * Helper to merge multiple BufferGeometries with matching attributes into one clean BufferGeometry.
 */
function mergeGeometries(geos: THREE.BufferGeometry[]): THREE.BufferGeometry {
  let totalVerts = 0;
  let totalIdx = 0;
  const hasCanopyAttr = geos.every((g) => g.getAttribute('aCanopyMask') !== undefined);

  for (const g of geos) {
    totalVerts += g.getAttribute('position').count;
    totalIdx += g.getIndex() ? g.getIndex()!.count : g.getAttribute('position').count;
  }

  const pos = new Float32Array(totalVerts * 3);
  const norm = new Float32Array(totalVerts * 3);
  const uv = new Float32Array(totalVerts * 2);
  const mask = new Float32Array(totalVerts);
  const phase = new Float32Array(totalVerts);
  const indices = new Uint32Array(totalIdx);

  let vOff = 0;
  let iOff = 0;
  for (const g of geos) {
    const pAttr = g.getAttribute('position');
    const nAttr = g.getAttribute('normal');
    const uAttr = g.getAttribute('uv');
    const mAttr = hasCanopyAttr ? g.getAttribute('aCanopyMask') : null;
    const phAttr = hasCanopyAttr ? g.getAttribute('aLeafPhase') : null;

    pos.set(pAttr.array as Float32Array, vOff * 3);
    norm.set(nAttr.array as Float32Array, vOff * 3);
    uv.set(uAttr.array as Float32Array, vOff * 2);
    if (mAttr) mask.set(mAttr.array as Float32Array, vOff);
    if (phAttr) phase.set(phAttr.array as Float32Array, vOff);

    const idx = g.getIndex();
    if (idx) {
      for (let j = 0; j < idx.count; j++) {
        indices[iOff + j] = idx.getX(j) + vOff;
      }
      iOff += idx.count;
    } else {
      for (let j = 0; j < pAttr.count; j++) {
        indices[iOff + j] = j + vOff;
      }
      iOff += pAttr.count;
    }

    vOff += pAttr.count;
    g.dispose();
  }

  const out = new THREE.BufferGeometry();
  out.setAttribute('position', new THREE.BufferAttribute(pos, 3));
  out.setAttribute('normal', new THREE.BufferAttribute(norm, 3));
  out.setAttribute('uv', new THREE.BufferAttribute(uv, 2));
  out.setAttribute('aCanopyMask', new THREE.BufferAttribute(mask, 1));
  out.setAttribute('aLeafPhase', new THREE.BufferAttribute(phase, 1));
  out.setIndex(new THREE.BufferAttribute(indices, 1));
  out.computeBoundingSphere();
  return out;
}

/**
 * Custom tapered lofted spline tube with optional root flare and radial rib fluting.
 */
function buildTaperedSplineTube(params: {
  points: THREE.Vector3[];
  radiusStart: number;
  radiusEnd: number;
  tubularSegments: number;
  radialSegments: number;
  rootFlare?: number;
  ribAmplitude?: number;
  ribCount?: number;
  capEnd?: boolean;
}): THREE.BufferGeometry {
  const {
    points,
    radiusStart,
    radiusEnd,
    tubularSegments,
    radialSegments,
    rootFlare = 1.0,
    ribAmplitude = 0.0,
    ribCount = 10,
    capEnd = false,
  } = params;

  const curve = new THREE.CatmullRomCurve3(points);
  const frames = curve.computeFrenetFrames(tubularSegments, false);

  const ringCols = radialSegments + 1;
  const ringCount = tubularSegments + 1;
  const capVerts = capEnd ? ringCols + 1 : 0;
  const totalVerts = ringCount * ringCols + capVerts;

  const pos = new Float32Array(totalVerts * 3);
  const norm = new Float32Array(totalVerts * 3);
  const uv = new Float32Array(totalVerts * 2);
  const mask = new Float32Array(totalVerts);
  const phase = new Float32Array(totalVerts);
  const idx: number[] = [];

  const pt = new THREE.Vector3();
  const nVec = new THREE.Vector3();

  for (let i = 0; i <= tubularSegments; i++) {
    const t = i / tubularSegments;
    curve.getPointAt(t, pt);
    const N = frames.normals[i];
    const B = frames.binormals[i];

    const flare = rootFlare > 1.0 ? 1.0 + (rootFlare - 1.0) * Math.pow(Math.max(0, 1 - t * 4.5), 2.0) : 1.0;
    const baseR = THREE.MathUtils.lerp(radiusStart, radiusEnd, t) * flare;

    for (let j = 0; j <= radialSegments; j++) {
      const u = j / radialSegments;
      const theta = u * Math.PI * 2;
      const ribMod =
        ribAmplitude > 0
          ? 1.0 + ribAmplitude * Math.cos(theta * ribCount) * Math.sin(Math.min(1, t * 5) * Math.PI * 0.5)
          : 1.0;
      const r = baseR * ribMod;

      const cosT = Math.cos(theta);
      const sinT = Math.sin(theta);

      nVec.set(0, 0, 0).addScaledVector(N, cosT).addScaledVector(B, sinT).normalize();
      const vi = i * ringCols + j;
      pos[vi * 3] = pt.x + nVec.x * r;
      pos[vi * 3 + 1] = pt.y + nVec.y * r;
      pos[vi * 3 + 2] = pt.z + nVec.z * r;

      norm[vi * 3] = nVec.x;
      norm[vi * 3 + 1] = nVec.y;
      norm[vi * 3 + 2] = nVec.z;

      uv[vi * 2] = u;
      uv[vi * 2 + 1] = t * 4.0;
      mask[vi] = Math.max(0, Math.min(1, t));
      phase[vi] = (pt.x * 0.17 + pt.z * 0.23) % 1;
    }
  }

  for (let i = 0; i < tubularSegments; i++) {
    for (let j = 0; j < radialSegments; j++) {
      const a = i * ringCols + j;
      const b = (i + 1) * ringCols + j;
      const c = (i + 1) * ringCols + (j + 1);
      const d = i * ringCols + (j + 1);
      idx.push(a, b, d, b, c, d);
    }
  }

  if (capEnd) {
    curve.getPointAt(1, pt);
    const tipCenterIdx = ringCount * ringCols;
    pos[tipCenterIdx * 3] = pt.x;
    pos[tipCenterIdx * 3 + 1] = pt.y + radiusEnd * 0.35;
    pos[tipCenterIdx * 3 + 2] = pt.z;
    norm[tipCenterIdx * 3] = frames.tangents[tubularSegments].x;
    norm[tipCenterIdx * 3 + 1] = frames.tangents[tubularSegments].y;
    norm[tipCenterIdx * 3 + 2] = frames.tangents[tubularSegments].z;
    uv[tipCenterIdx * 2] = 0.5;
    uv[tipCenterIdx * 2 + 1] = 1.0;
    mask[tipCenterIdx] = 1.0;

    const lastRing = tubularSegments * ringCols;
    for (let j = 0; j < radialSegments; j++) {
      idx.push(lastRing + j, tipCenterIdx, lastRing + j + 1);
    }
  }

  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.BufferAttribute(pos, 3));
  geo.setAttribute('normal', new THREE.BufferAttribute(norm, 3));
  geo.setAttribute('uv', new THREE.BufferAttribute(uv, 2));
  geo.setAttribute('aCanopyMask', new THREE.BufferAttribute(mask, 1));
  geo.setAttribute('aLeafPhase', new THREE.BufferAttribute(phase, 1));
  geo.setIndex(idx);
  return geo;
}

/**
 * Builds a single crossed/bent leaf card with spherical outward canopy normals for volumetric lighting.
 */
function buildLeafCard(params: {
  center: THREE.Vector3;
  dir: THREE.Vector3;
  width: number;
  length: number;
  droop: number;
  crownCenter: THREE.Vector3;
  canopyMask: number;
  phase: number;
  crossCard?: boolean;
}): THREE.BufferGeometry {
  const {
    center,
    dir,
    width,
    length,
    droop,
    crownCenter,
    canopyMask,
    phase,
    crossCard = true,
  } = params;

  const fwd = dir.clone().normalize();
  const up = new THREE.Vector3(0, 1, 0);
  const right = new THREE.Vector3().crossVectors(fwd, up);
  if (right.lengthSq() < 1e-4) right.set(1, 0, 0);
  else right.normalize();
  const cardUp = new THREE.Vector3().crossVectors(right, fwd).normalize();

  const pos: number[] = [];
  const norm: number[] = [];
  const uv: number[] = [];
  const mask: number[] = [];
  const ph: number[] = [];
  const idx: number[] = [];

  const cards = crossCard ? 2 : 1;
  const segs = 2;

  for (let c = 0; c < cards; c++) {
    const base = pos.length / 3;
    const axis = c === 0 ? right : cardUp;
    const altAxis = c === 0 ? cardUp : right;

    for (let s = 0; s <= segs; s++) {
      const t = s / segs;
      const along = (t - 0.15) * length;
      const dropY = -t * t * droop;
      const cx = center.x + fwd.x * along;
      const cy = center.y + fwd.y * along + dropY;
      const cz = center.z + fwd.z * along;
      const hw = width * 0.5;
      const cup = Math.sin(t * Math.PI) * width * 0.1;

      for (const side of [-1, 1]) {
        const vx = cx + axis.x * hw * side + altAxis.x * cup;
        const vy = cy + axis.y * hw * side + altAxis.y * cup;
        const vz = cz + axis.z * hw * side + altAxis.z * cup;
        pos.push(vx, vy, vz);

        // Spherical outward canopy vertex normal (soft volumetric shading, zero planar seams!)
        const sn = new THREE.Vector3(
          vx - crownCenter.x,
          (vy - crownCenter.y) * 1.15 + 0.65,
          vz - crownCenter.z
        ).normalize();
        norm.push(sn.x, sn.y, sn.z);
        uv.push(side < 0 ? 0 : 1, t);
        mask.push(canopyMask * (0.55 + 0.45 * t));
        ph.push(phase);
      }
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
  geo.setAttribute('uv', new THREE.Float32BufferAttribute(uv, 2));
  geo.setAttribute('aCanopyMask', new THREE.Float32BufferAttribute(mask, 1));
  geo.setAttribute('aLeafPhase', new THREE.Float32BufferAttribute(ph, 1));
  geo.setIndex(idx);
  return geo;
}

export function smoothSphericalCanopyNormals(
  geo: THREE.BufferGeometry,
  crownCenter?: THREE.Vector3
): void {
  const posAttr = geo.getAttribute('position');
  if (!posAttr || posAttr.count === 0) return;

  let cx = 0;
  let cy = 0;
  let cz = 0;
  if (crownCenter) {
    cx = crownCenter.x;
    cy = crownCenter.y;
    cz = crownCenter.z;
  } else {
    if (!geo.boundingBox) geo.computeBoundingBox();
    const bb = geo.boundingBox!;
    cx = (bb.min.x + bb.max.x) * 0.5;
    cy = bb.min.y + (bb.max.y - bb.min.y) * 0.42;
    cz = (bb.min.z + bb.max.z) * 0.5;
  }

  let normAttr = geo.getAttribute('normal') as THREE.BufferAttribute | undefined;
  if (!normAttr || normAttr.count !== posAttr.count) {
    normAttr = new THREE.BufferAttribute(new Float32Array(posAttr.count * 3), 3);
    geo.setAttribute('normal', normAttr);
  }

  for (let i = 0; i < posAttr.count; i++) {
    const dx = posAttr.getX(i) - cx;
    const dy = (posAttr.getY(i) - cy) * 1.12 + 0.58;
    const dz = posAttr.getZ(i) - cz;
    const len = Math.hypot(dx, dy, dz);
    if (len > 1e-5) {
      const inv = 1 / len;
      normAttr.setXYZ(i, dx * inv, dy * inv, dz * inv);
    } else {
      normAttr.setXYZ(i, 0, 1, 0);
    }
  }
  normAttr.needsUpdate = true;
}

/**
 * Builds a low-poly (<30 tri) cross-card / tiered proxy canopy LOD for distant trees & mobile.
 */
function buildProxyCrownCards(params: {
  baseY: number;
  topY: number;
  bottomWidth: number;
  topWidth: number;
  crownCenter: THREE.Vector3;
  verticalCards?: number;
  horizontalSkirts?: number;
  offsetX?: number;
  offsetZ?: number;
}): THREE.BufferGeometry {
  const {
    baseY,
    topY,
    bottomWidth,
    topWidth,
    crownCenter,
    verticalCards = 3,
    horizontalSkirts = 1,
    offsetX = 0,
    offsetZ = 0,
  } = params;

  const pos: number[] = [];
  const norm: number[] = [];
  const uv: number[] = [];
  const mask: number[] = [];
  const phase: number[] = [];
  const idx: number[] = [];

  for (let c = 0; c < verticalCards; c++) {
    const yaw = (c / verticalCards) * Math.PI;
    const cosY = Math.cos(yaw);
    const sinY = Math.sin(yaw);
    const baseV = pos.length / 3;
    const hbw = bottomWidth * 0.5;
    const htw = topWidth * 0.5;
    const ph = (c * 0.31) % 1.0;

    pos.push(
      offsetX - cosY * hbw, baseY, offsetZ - sinY * hbw,
      offsetX + cosY * hbw, baseY, offsetZ + sinY * hbw,
      offsetX - cosY * htw, topY, offsetZ - sinY * htw,
      offsetX + cosY * htw, topY, offsetZ + sinY * htw
    );
    uv.push(0, 0, 1, 0, 0, 1, 1, 1);
    mask.push(0.35, 0.35, 1.0, 1.0);
    phase.push(ph, ph, ph, ph);
    norm.push(0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1, 0);
    idx.push(baseV, baseV + 1, baseV + 2, baseV + 1, baseV + 3, baseV + 2);
  }

  for (let s = 0; s < horizontalSkirts; s++) {
    const t = horizontalSkirts === 1 ? 0.45 : 0.25 + (s / (horizontalSkirts - 1)) * 0.45;
    const y = THREE.MathUtils.lerp(baseY, topY, t);
    const hw = THREE.MathUtils.lerp(bottomWidth, topWidth, t) * 0.46;
    const drop = hw * 0.18;
    const ang = s * 0.785;
    const cosA = Math.cos(ang);
    const sinA = Math.sin(ang);
    const baseV = pos.length / 3;
    const ph = (0.5 + s * 0.27) % 1.0;

    const corners: Array<[number, number]> = [
      [-hw, -hw],
      [hw, -hw],
      [-hw, hw],
      [hw, hw],
    ];
    for (let k = 0; k < 4; k++) {
      const lx = corners[k][0];
      const lz = corners[k][1];
      const rx = lx * cosA - lz * sinA;
      const rz = lx * sinA + lz * cosA;
      pos.push(offsetX + rx, y - drop, offsetZ + rz);
      norm.push(0, 1, 0);
      mask.push(0.45 + t * 0.55);
      phase.push(ph);
    }
    uv.push(0, 0, 1, 0, 0, 1, 1, 1);
    idx.push(baseV, baseV + 1, baseV + 2, baseV + 1, baseV + 3, baseV + 2);
  }

  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3));
  geo.setAttribute('normal', new THREE.Float32BufferAttribute(norm, 3));
  geo.setAttribute('uv', new THREE.Float32BufferAttribute(uv, 2));
  geo.setAttribute('aCanopyMask', new THREE.Float32BufferAttribute(mask, 1));
  geo.setAttribute('aLeafPhase', new THREE.Float32BufferAttribute(phase, 1));
  geo.setIndex(idx);
  smoothSphericalCanopyNormals(geo, crownCenter);
  geo.computeBoundingSphere();
  return geo;
}

function buildProxyPalmCanopy(topPos: THREE.Vector3): THREE.BufferGeometry {
  const pos: number[] = [];
  const norm: number[] = [];
  const uv: number[] = [];
  const mask: number[] = [];
  const phase: number[] = [];
  const idx: number[] = [];

  const frondCount = 6;
  for (let f = 0; f < frondCount; f++) {
    const ang = (f / frondCount) * Math.PI * 2 + 0.2;
    const cosA = Math.cos(ang);
    const sinA = Math.sin(ang);
    const px = -sinA;
    const pz = cosA;
    const len = 3.5;
    const hw = 0.85;
    const tipY = topPos.y - 0.65 + (f % 2) * 0.9;
    const baseV = pos.length / 3;
    const ph = (f * 0.17) % 1.0;

    pos.push(
      topPos.x - px * hw * 0.4, topPos.y + 0.1, topPos.z - pz * hw * 0.4,
      topPos.x + px * hw * 0.4, topPos.y + 0.1, topPos.z + pz * hw * 0.4,
      topPos.x + cosA * len - px * hw, tipY, topPos.z + sinA * len - pz * hw,
      topPos.x + cosA * len + px * hw, tipY, topPos.z + sinA * len + pz * hw
    );
    uv.push(0, 0, 1, 0, 0, 1, 1, 1);
    mask.push(0.75, 0.75, 1.0, 1.0);
    phase.push(ph, ph, ph, ph);
    norm.push(0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1, 0);
    idx.push(baseV, baseV + 1, baseV + 2, baseV + 1, baseV + 3, baseV + 2);
  }

  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3));
  geo.setAttribute('normal', new THREE.Float32BufferAttribute(norm, 3));
  geo.setAttribute('uv', new THREE.Float32BufferAttribute(uv, 2));
  geo.setAttribute('aCanopyMask', new THREE.Float32BufferAttribute(mask, 1));
  geo.setAttribute('aLeafPhase', new THREE.Float32BufferAttribute(phase, 1));
  geo.setIndex(idx);
  smoothSphericalCanopyNormals(geo, new THREE.Vector3(topPos.x, topPos.y + 0.3, topPos.z));
  geo.computeBoundingSphere();
  return geo;
}

export function applyTreeWindMaterialShader(
  mat: THREE.MeshStandardMaterial,
  swayScale: number,
  flutterScale: number,
  isLeafCard: boolean
): void {
  mat.customProgramCacheKey = () =>
    `apex_tree_wind_${swayScale.toFixed(2)}_${flutterScale.toFixed(2)}_${isLeafCard ? 1 : 0}`;

  mat.onBeforeCompile = (shader) => {
    WorldEnvironmentState.bindUniforms(shader.uniforms);
    shader.uniforms.uSwayScale = { value: swayScale };
    shader.uniforms.uFlutterScale = { value: flutterScale };
    shader.uniforms.uBacklitStrength = { value: LOOK_SPEC.foliage.foliageBacklitStrength };

    shader.vertexShader = shader.vertexShader
      .replace(
        '#include <common>',
        /* glsl */ `
        #include <common>
        attribute float aCanopyMask;
        attribute float aLeafPhase;
        uniform float uTime;
        uniform vec3 uWorldOffset;
        uniform vec2 uWindDirection;
        uniform float uWindSpeed;
        uniform float uSwayScale;
        uniform float uFlutterScale;
        `
      )
      .replace(
        '#include <begin_vertex>',
        /* glsl */ `
        #include <begin_vertex>
        if (aCanopyMask > 0.001) {
          vec4 instOrigin = vec4(0.0, 0.0, 0.0, 1.0);
          mat3 instBasis = mat3(modelMatrix);
          #ifdef USE_INSTANCING
            instOrigin = instanceMatrix * instOrigin;
            instBasis = instBasis * mat3(instanceMatrix);
          #endif
          vec3 localOrigin = (modelMatrix * instOrigin).xyz;
          vec2 absXZ = localOrigin.xz + uWorldOffset.xz;

          float wave = sin(dot(absXZ * 0.04, uWindDirection) - uTime * 1.15 + aLeafPhase * 6.283);
          float gust = 0.55 + 0.45 * wave;
          float leanAmt = aCanopyMask * aCanopyMask * uSwayScale * (0.28 + uWindSpeed * 0.65) * gust;

          float flutter = sin(uTime * (3.6 + aLeafPhase * 2.5) + transformed.x * 1.9 + transformed.z * 1.7) * uFlutterScale * aCanopyMask * (0.25 + uWindSpeed * 0.75);

          vec3 worldDisp = vec3(
            uWindDirection.x * leanAmt + flutter * 0.6,
            -abs(leanAmt) * 0.15 + flutter * 0.45,
            uWindDirection.y * leanAmt + flutter * 0.6
          );
          transformed += inverse(instBasis) * worldDisp;
        }
        `
      );

    if (isLeafCard) {
      shader.fragmentShader = shader.fragmentShader
        .replace(
          '#include <common>',
          /* glsl */ `
          #include <common>
          uniform vec3 uSunDirection;
          uniform vec3 uSunColor;
          uniform float uNightFactor;
          uniform float uBacklitStrength;
          `
        )
        .replace(
          '#include <emissivemap_fragment>',
          /* glsl */ `
          #include <emissivemap_fragment>
          vec3 viewDirW = normalize((vec4(normalize(vViewPosition), 0.0) * viewMatrix).xyz);
          vec3 sunDirW = normalize(uSunDirection);
          float backlit = pow(max(0.0, dot(viewDirW, -sunDirW)), 2.4);
          vec3 worldNormEst = normalize((vec4(normal, 0.0) * viewMatrix).xyz);
          float sunWrap = max(0.0, dot(worldNormEst, sunDirW) * 0.5 + 0.5);
          float sss = (backlit * 0.82 + sunWrap * 0.18) * uBacklitStrength * (1.0 - uNightFactor * 0.85);
          totalEmissiveRadiance += diffuseColor.rgb * uSunColor * sss;
          `
        );
    }
  };
}

function buildAlpineFir(
  barkMat: THREE.MeshStandardMaterial,
  canopyMat: THREE.MeshStandardMaterial
): TreeArchetype {
  const rand = mulberry32(1011);
  const trunkParts: THREE.BufferGeometry[] = [];
  const leafParts: THREE.BufferGeometry[] = [];

  const totalH = 15.5;
  trunkParts.push(
    buildTaperedSplineTube({
      points: [
        new THREE.Vector3(0, -0.45, 0),
        new THREE.Vector3(0.06, 4.2, -0.04),
        new THREE.Vector3(-0.04, 9.8, 0.05),
        new THREE.Vector3(0.02, totalH, 0),
      ],
      radiusStart: 0.42,
      radiusEnd: 0.05,
      tubularSegments: 14,
      radialSegments: 12,
      rootFlare: 1.65,
    })
  );

  const crownCenter = new THREE.Vector3(0, 9.8, 0);
  const tiers = 6;
  for (let t = 0; t < tiers; t++) {
    const frac = t / (tiers - 1);
    const tierY = 4.2 + frac * 9.8;
    const boughs = t < 3 ? 5 : 4;
    const reach = THREE.MathUtils.lerp(3.9, 1.35, frac);
    const droop = THREE.MathUtils.lerp(1.25, 0.25, frac);

    for (let b = 0; b < boughs; b++) {
      const yaw = (b / boughs) * Math.PI * 2 + t * 0.72 + (rand() - 0.5) * 0.25;
      const dx = Math.cos(yaw);
      const dz = Math.sin(yaw);

      // Primary angled drooping bough limb
      if (t < 4) {
        trunkParts.push(
          buildTaperedSplineTube({
            points: [
              new THREE.Vector3(0, tierY, 0),
              new THREE.Vector3(dx * reach * 0.45, tierY - droop * 0.35, dz * reach * 0.45),
              new THREE.Vector3(dx * reach * 0.85, tierY - droop * 0.75, dz * reach * 0.85),
            ],
            radiusStart: 0.11 * (1 - frac * 0.55),
            radiusEnd: 0.025,
            tubularSegments: 5,
            radialSegments: 8,
          })
        );
      }

      // Layered pine needle bough cards along branch
      const cardsOnBranch = t < 3 ? 2 : 1;
      for (let c = 0; c < cardsOnBranch; c++) {
        const dist = reach * (0.28 + c * 0.36);
        const dir = new THREE.Vector3(dx, -droop / reach + 0.08, dz).normalize();
        leafParts.push(
          buildLeafCard({
            center: new THREE.Vector3(dx * dist, tierY - droop * (0.25 + c * 0.35), dz * dist),
            dir,
            width: 2.35 * (1 - frac * 0.42),
            length: 2.85 * (1 - frac * 0.42),
            droop: 0.48 * (1 - frac * 0.5),
            crownCenter,
            canopyMask: 0.35 + frac * 0.65,
            phase: rand(),
            crossCard: true,
          })
        );
      }
    }
  }

  // Crown apex needle sprays
  for (let a = 0; a < 3; a++) {
    const ang = (a / 3) * Math.PI * 2;
    leafParts.push(
      buildLeafCard({
        center: new THREE.Vector3(Math.cos(ang) * 0.2, 13.8, Math.sin(ang) * 0.2),
        dir: new THREE.Vector3(Math.cos(ang) * 0.3, 0.95, Math.sin(ang) * 0.3),
        width: 1.35,
        length: 2.1,
        droop: 0.1,
        crownCenter,
        canopyMask: 1.0,
        phase: rand(),
        crossCard: true,
      })
    );
  }

  const proxyTrunk = buildTaperedSplineTube({
    points: [
      new THREE.Vector3(0, -0.45, 0),
      new THREE.Vector3(0, totalH * 0.82, 0),
    ],
    radiusStart: 0.45,
    radiusEnd: 0.08,
    tubularSegments: 1,
    radialSegments: 5,
  });
  const proxyCanopy = buildProxyCrownCards({
    baseY: 3.4,
    topY: 16.2,
    bottomWidth: 8.4,
    topWidth: 1.4,
    crownCenter,
    verticalCards: 3,
    horizontalSkirts: 2,
  });

  return {
    id: 'alpine_fir',
    trunkGeometry: mergeGeometries(trunkParts),
    trunkMaterial: barkMat,
    canopyGeometry: mergeGeometries(leafParts),
    canopyMaterial: canopyMat,
    proxyTrunkGeometry: proxyTrunk,
    proxyCanopyGeometry: proxyCanopy,
    boundingRadius: 5.5,
    baseHeightM: totalH,
  };
}

function buildCoastalCypress(
  barkMat: THREE.MeshStandardMaterial,
  canopyMat: THREE.MeshStandardMaterial
): TreeArchetype {
  const rand = mulberry32(2022);
  const trunkParts: THREE.BufferGeometry[] = [];
  const leafParts: THREE.BufferGeometry[] = [];

  // Wind-sculpted crooked Monterey Cypress trunk leaning slightly inland (-X)
  trunkParts.push(
    buildTaperedSplineTube({
      points: [
        new THREE.Vector3(0, -0.45, 0),
        new THREE.Vector3(-0.28, 2.2, 0.14),
        new THREE.Vector3(-0.75, 4.6, -0.18),
        new THREE.Vector3(-1.1, 6.9, 0.08),
      ],
      radiusStart: 0.46,
      radiusEnd: 0.14,
      tubularSegments: 12,
      radialSegments: 12,
      rootFlare: 1.72,
    })
  );

  const crownCenter = new THREE.Vector3(-0.9, 7.6, 0);
  const limbs: Array<[THREE.Vector3, THREE.Vector3, number]> = [
    [new THREE.Vector3(-0.55, 4.2, 0), new THREE.Vector3(-3.4, 6.8, 1.3), 2.7],
    [new THREE.Vector3(-0.75, 4.8, -0.1), new THREE.Vector3(2.4, 7.1, 1.8), 2.5],
    [new THREE.Vector3(-0.9, 5.5, 0.05), new THREE.Vector3(-2.6, 7.9, -2.5), 2.8],
    [new THREE.Vector3(-1.0, 6.2, 0.05), new THREE.Vector3(1.8, 8.2, -2.2), 2.4],
    [new THREE.Vector3(-1.1, 6.8, 0.08), new THREE.Vector3(-0.8, 8.8, 0.2), 3.1],
  ];

  for (const [start, end, padWidth] of limbs) {
    const mid = start.clone().lerp(end, 0.52);
    mid.y += 0.45;
    trunkParts.push(
      buildTaperedSplineTube({
        points: [start, mid, end],
        radiusStart: 0.16,
        radiusEnd: 0.04,
        tubularSegments: 6,
        radialSegments: 8,
      })
    );

    // Wind-sheared flat-topped emerald foliage pads
    for (let p = 0; p < 3; p++) {
      const ang = (p / 3) * Math.PI * 2 + rand() * 0.6;
      const off = new THREE.Vector3(Math.cos(ang) * 0.9, (p - 1) * 0.28, Math.sin(ang) * 0.9);
      const padPos = end.clone().add(off);
      leafParts.push(
        buildLeafCard({
          center: padPos,
          dir: new THREE.Vector3(Math.cos(ang), 0.18, Math.sin(ang)).normalize(),
          width: padWidth * (0.9 + rand() * 0.25),
          length: padWidth * 1.05,
          droop: 0.15,
          crownCenter,
          canopyMask: 0.72 + rand() * 0.28,
          phase: rand(),
          crossCard: true,
        })
      );
    }
  }

  const proxyTrunk = buildTaperedSplineTube({
    points: [
      new THREE.Vector3(0, -0.45, 0),
      new THREE.Vector3(-0.6, 3.6, 0.05),
      new THREE.Vector3(-1.1, 7.2, 0.05),
    ],
    radiusStart: 0.48,
    radiusEnd: 0.14,
    tubularSegments: 2,
    radialSegments: 5,
  });
  const proxyCanopy = buildProxyCrownCards({
    baseY: 5.5,
    topY: 11.4,
    bottomWidth: 9.2,
    topWidth: 7.4,
    crownCenter,
    verticalCards: 3,
    horizontalSkirts: 1,
    offsetX: -0.8,
  });

  return {
    id: 'coastal_cypress',
    trunkGeometry: mergeGeometries(trunkParts),
    trunkMaterial: barkMat,
    canopyGeometry: mergeGeometries(leafParts),
    canopyMaterial: canopyMat,
    proxyTrunkGeometry: proxyTrunk,
    proxyCanopyGeometry: proxyCanopy,
    boundingRadius: 6.2,
    baseHeightM: 9.5,
  };
}

function buildValleyOak(
  barkMat: THREE.MeshStandardMaterial,
  canopyMat: THREE.MeshStandardMaterial
): TreeArchetype {
  const rand = mulberry32(3033);
  const trunkParts: THREE.BufferGeometry[] = [];
  const leafParts: THREE.BufferGeometry[] = [];

  trunkParts.push(
    buildTaperedSplineTube({
      points: [
        new THREE.Vector3(0, -0.45, 0),
        new THREE.Vector3(0.08, 1.6, -0.05),
        new THREE.Vector3(-0.05, 3.4, 0.04),
      ],
      radiusStart: 0.54,
      radiusEnd: 0.28,
      tubularSegments: 10,
      radialSegments: 12,
      rootFlare: 1.75,
    })
  );

  const crownCenter = new THREE.Vector3(0, 7.2, 0);
  const mainLimbs = 5;
  for (let b = 0; b < mainLimbs; b++) {
    const yaw = (b / mainLimbs) * Math.PI * 2 + (rand() - 0.5) * 0.32;
    const span = 3.8 + rand() * 1.4;
    const endY = 7.4 + rand() * 2.2;
    const dx = Math.cos(yaw);
    const dz = Math.sin(yaw);

    const p0 = new THREE.Vector3(0, 3.1, 0);
    const p1 = new THREE.Vector3(dx * span * 0.45, 5.2, dz * span * 0.45);
    const p2 = new THREE.Vector3(dx * span, endY, dz * span);
    trunkParts.push(
      buildTaperedSplineTube({
        points: [p0, p1, p2],
        radiusStart: 0.21,
        radiusEnd: 0.05,
        tubularSegments: 6,
        radialSegments: 8,
      })
    );

    // Clustered irregular serrated leaf clusters around limb tip & mid-crown
    for (let c = 0; c < 4; c++) {
      const basePt = c === 0 ? p1 : p2;
      const clusterPos = basePt.clone().add(
        new THREE.Vector3((rand() - 0.5) * 2.1, (rand() - 0.35) * 1.6, (rand() - 0.5) * 2.1)
      );
      const dir = clusterPos.clone().sub(crownCenter).normalize();
      leafParts.push(
        buildLeafCard({
          center: clusterPos,
          dir,
          width: 2.8 + rand() * 0.8,
          length: 2.9 + rand() * 0.7,
          droop: 0.32,
          crownCenter,
          canopyMask: 0.65 + rand() * 0.35,
          phase: rand(),
          crossCard: true,
        })
      );
    }
  }

  const proxyTrunk = buildTaperedSplineTube({
    points: [
      new THREE.Vector3(0, -0.45, 0),
      new THREE.Vector3(0, 5.2, 0),
    ],
    radiusStart: 0.56,
    radiusEnd: 0.24,
    tubularSegments: 1,
    radialSegments: 5,
  });
  const proxyCanopy = buildProxyCrownCards({
    baseY: 3.8,
    topY: 11.4,
    bottomWidth: 11.0,
    topWidth: 8.6,
    crownCenter,
    verticalCards: 3,
    horizontalSkirts: 1,
  });

  return {
    id: 'valley_oak',
    trunkGeometry: mergeGeometries(trunkParts),
    trunkMaterial: barkMat,
    canopyGeometry: mergeGeometries(leafParts),
    canopyMaterial: canopyMat,
    proxyTrunkGeometry: proxyTrunk,
    proxyCanopyGeometry: proxyCanopy,
    boundingRadius: 6.8,
    baseHeightM: 10.8,
  };
}

function buildFanPalm(
  barkMat: THREE.MeshStandardMaterial,
  frondMat: THREE.MeshStandardMaterial
): TreeArchetype {
  const rand = mulberry32(4044);
  const trunkParts: THREE.BufferGeometry[] = [];
  const frondParts: THREE.BufferGeometry[] = [];

  const topPos = new THREE.Vector3(0.85, 10.6, 0.25);
  trunkParts.push(
    buildTaperedSplineTube({
      points: [
        new THREE.Vector3(0, -0.45, 0),
        new THREE.Vector3(0.18, 3.6, 0.06),
        new THREE.Vector3(0.62, 7.2, 0.18),
        topPos,
      ],
      radiusStart: 0.34,
      radiusEnd: 0.17,
      tubularSegments: 14,
      radialSegments: 12,
      rootFlare: 1.48,
    })
  );

  // Subtle fibrous petiole skirt right beneath palm crown
  trunkParts.push(
    buildTaperedSplineTube({
      points: [
        topPos.clone().add(new THREE.Vector3(-0.04, -0.85, -0.02)),
        topPos.clone().add(new THREE.Vector3(0, 0.15, 0)),
      ],
      radiusStart: 0.34,
      radiusEnd: 0.24,
      tubularSegments: 3,
      radialSegments: 12,
    })
  );

  const crownCenter = topPos.clone().add(new THREE.Vector3(0, 0.5, 0));
  // 14 arched feathered fronds in 2 phyllotaxis tiers (8 outer drooping + 6 inner ascending)
  const fronds = 14;
  for (let f = 0; f < fronds; f++) {
    const isUpper = f >= 8;
    const angle = (f * 2.39996) % (Math.PI * 2); // golden angle phyllotaxis
    const cosA = Math.cos(angle);
    const sinA = Math.sin(angle);
    const len = isUpper ? 3.2 : 3.9;
    const dir = new THREE.Vector3(cosA, isUpper ? 0.58 : 0.18, sinA).normalize();

    frondParts.push(
      buildLeafCard({
        center: topPos.clone().add(new THREE.Vector3(cosA * 0.18, isUpper ? 0.22 : -0.04, sinA * 0.18)),
        dir,
        width: isUpper ? 1.55 : 1.78,
        length: len,
        droop: isUpper ? 0.85 : 1.65,
        crownCenter,
        canopyMask: 0.8 + rand() * 0.2,
        phase: rand(),
        crossCard: false,
      })
    );
  }

  const proxyTrunk = buildTaperedSplineTube({
    points: [
      new THREE.Vector3(0, -0.45, 0),
      new THREE.Vector3(0.28, 4.6, 0.08),
      new THREE.Vector3(0.68, 9.2, 0.2),
      topPos,
    ],
    radiusStart: 0.36,
    radiusEnd: 0.17,
    tubularSegments: 3,
    radialSegments: 5,
  });
  const proxyCanopy = buildProxyPalmCanopy(topPos);

  return {
    id: 'fan_palm',
    trunkGeometry: mergeGeometries(trunkParts),
    trunkMaterial: barkMat,
    canopyGeometry: mergeGeometries(frondParts),
    canopyMaterial: frondMat,
    proxyTrunkGeometry: proxyTrunk,
    proxyCanopyGeometry: proxyCanopy,
    boundingRadius: 4.8,
    baseHeightM: 12.2,
  };
}

function buildDesertSaguaro(saguaroMat: THREE.MeshStandardMaterial): TreeArchetype {
  const parts: THREE.BufferGeometry[] = [];

  // Ribbed main columnar trunk (fluted 12-rib star cross section)
  parts.push(
    buildTaperedSplineTube({
      points: [
        new THREE.Vector3(0, -0.35, 0),
        new THREE.Vector3(0.03, 2.8, -0.02),
        new THREE.Vector3(0, 6.2, 0),
      ],
      radiusStart: 0.26,
      radiusEnd: 0.22,
      tubularSegments: 8,
      radialSegments: 14,
      rootFlare: 1.18,
      ribAmplitude: 0.14,
      ribCount: 12,
      capEnd: true,
    })
  );

  // Asymmetric curved upward arms
  parts.push(
    buildTaperedSplineTube({
      points: [
        new THREE.Vector3(0.12, 2.4, 0),
        new THREE.Vector3(0.75, 2.5, 0.12),
        new THREE.Vector3(0.95, 3.2, 0.16),
        new THREE.Vector3(0.92, 4.9, 0.14),
      ],
      radiusStart: 0.16,
      radiusEnd: 0.17,
      tubularSegments: 7,
      radialSegments: 12,
      ribAmplitude: 0.14,
      ribCount: 10,
      capEnd: true,
    })
  );

  parts.push(
    buildTaperedSplineTube({
      points: [
        new THREE.Vector3(-0.1, 3.1, -0.05),
        new THREE.Vector3(-0.62, 3.25, -0.18),
        new THREE.Vector3(-0.78, 3.9, -0.22),
        new THREE.Vector3(-0.74, 5.1, -0.2),
      ],
      radiusStart: 0.15,
      radiusEnd: 0.15,
      tubularSegments: 6,
      radialSegments: 12,
      ribAmplitude: 0.14,
      ribCount: 10,
      capEnd: true,
    })
  );

  const proxyParts: THREE.BufferGeometry[] = [
    buildTaperedSplineTube({
      points: [
        new THREE.Vector3(0, -0.35, 0),
        new THREE.Vector3(0, 6.4, 0),
      ],
      radiusStart: 0.28,
      radiusEnd: 0.22,
      tubularSegments: 1,
      radialSegments: 5,
    }),
    buildTaperedSplineTube({
      points: [
        new THREE.Vector3(0.15, 2.5, 0),
        new THREE.Vector3(0.92, 3.0, 0.14),
        new THREE.Vector3(0.92, 4.9, 0.14),
      ],
      radiusStart: 0.16,
      radiusEnd: 0.16,
      tubularSegments: 2,
      radialSegments: 4,
    }),
    buildTaperedSplineTube({
      points: [
        new THREE.Vector3(-0.1, 3.2, -0.05),
        new THREE.Vector3(-0.76, 3.8, -0.2),
        new THREE.Vector3(-0.74, 5.1, -0.2),
      ],
      radiusStart: 0.15,
      radiusEnd: 0.15,
      tubularSegments: 2,
      radialSegments: 4,
    }),
  ];

  return {
    id: 'desert_saguaro',
    trunkGeometry: mergeGeometries(parts),
    trunkMaterial: saguaroMat,
    canopyGeometry: null,
    canopyMaterial: null,
    proxyTrunkGeometry: mergeGeometries(proxyParts),
    proxyCanopyGeometry: null,
    boundingRadius: 2.2,
    baseHeightM: 6.4,
  };
}

function buildDesertJuniper(
  barkMat: THREE.MeshStandardMaterial,
  canopyMat: THREE.MeshStandardMaterial
): TreeArchetype {
  const rand = mulberry32(5055);
  const trunkParts: THREE.BufferGeometry[] = [];
  const leafParts: THREE.BufferGeometry[] = [];

  trunkParts.push(
    buildTaperedSplineTube({
      points: [
        new THREE.Vector3(0, -0.35, 0),
        new THREE.Vector3(-0.22, 1.3, 0.18),
        new THREE.Vector3(0.15, 2.7, -0.1),
      ],
      radiusStart: 0.28,
      radiusEnd: 0.11,
      tubularSegments: 10,
      radialSegments: 12,
      rootFlare: 1.5,
    })
  );

  const crownCenter = new THREE.Vector3(0, 3.3, 0);
  for (let b = 0; b < 4; b++) {
    const yaw = (b / 4) * Math.PI * 2 + 0.5;
    const dx = Math.cos(yaw);
    const dz = Math.sin(yaw);
    const end = new THREE.Vector3(dx * 1.65, 3.2 + (b % 2) * 0.75, dz * 1.65);

    trunkParts.push(
      buildTaperedSplineTube({
        points: [
          new THREE.Vector3(0, 1.8 + b * 0.22, 0),
          new THREE.Vector3(dx * 0.85, 2.5 + b * 0.18, dz * 0.85),
          end,
        ],
        radiusStart: 0.11,
        radiusEnd: 0.035,
        tubularSegments: 5,
        radialSegments: 8,
      })
    );

    leafParts.push(
      buildLeafCard({
        center: end.clone().add(new THREE.Vector3(0, 0.25, 0)),
        dir: new THREE.Vector3(dx, 0.25, dz).normalize(),
        width: 1.85,
        length: 2.0,
        droop: 0.18,
        crownCenter,
        canopyMask: 0.65 + rand() * 0.35,
        phase: rand(),
        crossCard: true,
      })
    );
  }

  const proxyTrunk = buildTaperedSplineTube({
    points: [
      new THREE.Vector3(0, -0.35, 0),
      new THREE.Vector3(0, 1.8, 0),
    ],
    radiusStart: 0.28,
    radiusEnd: 0.11,
    tubularSegments: 1,
    radialSegments: 4,
  });
  const proxyCanopy = buildProxyCrownCards({
    baseY: 0.6,
    topY: 3.4,
    bottomWidth: 4.1,
    topWidth: 3.2,
    crownCenter,
    verticalCards: 3,
    horizontalSkirts: 0,
  });

  return {
    id: 'desert_juniper',
    trunkGeometry: mergeGeometries(trunkParts),
    trunkMaterial: barkMat,
    canopyGeometry: mergeGeometries(leafParts),
    canopyMaterial: canopyMat,
    proxyTrunkGeometry: proxyTrunk,
    proxyCanopyGeometry: proxyCanopy,
    boundingRadius: 3.1,
    baseHeightM: 4.5,
  };
}

function buildUrbanMaple(
  barkMat: THREE.MeshStandardMaterial,
  canopyMat: THREE.MeshStandardMaterial
): TreeArchetype {
  const rand = mulberry32(6066);
  const trunkParts: THREE.BufferGeometry[] = [];
  const leafParts: THREE.BufferGeometry[] = [];

  // Straight architectural trunk + concrete/iron street tree grate base collar
  trunkParts.push(
    buildTaperedSplineTube({
      points: [
        new THREE.Vector3(0, -0.35, 0),
        new THREE.Vector3(0, 1.8, 0),
        new THREE.Vector3(0.04, 3.8, -0.02),
      ],
      radiusStart: 0.25,
      radiusEnd: 0.16,
      tubularSegments: 10,
      radialSegments: 12,
      rootFlare: 1.35,
    })
  );

  // Low-profile urban tree grate collar at ground level
  const grateCollar = new THREE.CylinderGeometry(1.05, 1.08, 0.08, 16);
  grateCollar.translate(0, 0.02, 0);
  const posCount = grateCollar.getAttribute('position').count;
  grateCollar.setAttribute('aCanopyMask', new THREE.BufferAttribute(new Float32Array(posCount), 1));
  grateCollar.setAttribute('aLeafPhase', new THREE.BufferAttribute(new Float32Array(posCount), 1));
  trunkParts.push(grateCollar);

  const crownCenter = new THREE.Vector3(0, 6.8, 0);
  const limbs = 4;
  for (let b = 0; b < limbs; b++) {
    const yaw = (b / limbs) * Math.PI * 2 + 0.35;
    const dx = Math.cos(yaw);
    const dz = Math.sin(yaw);
    const tip = new THREE.Vector3(dx * 2.2, 7.6, dz * 2.2);

    trunkParts.push(
      buildTaperedSplineTube({
        points: [
          new THREE.Vector3(0, 3.4, 0),
          new THREE.Vector3(dx * 1.0, 5.4, dz * 1.0),
          tip,
        ],
        radiusStart: 0.12,
        radiusEnd: 0.04,
        tubularSegments: 5,
        radialSegments: 8,
      })
    );

    for (let k = 0; k < 3; k++) {
      const off = new THREE.Vector3((rand() - 0.5) * 1.4, (rand() - 0.3) * 1.3, (rand() - 0.5) * 1.4);
      const pos = tip.clone().add(off);
      leafParts.push(
        buildLeafCard({
          center: pos,
          dir: pos.clone().sub(crownCenter).normalize(),
          width: 2.35,
          length: 2.45,
          droop: 0.24,
          crownCenter,
          canopyMask: 0.72 + rand() * 0.28,
          phase: rand(),
          crossCard: true,
        })
      );
    }
  }

  const proxyTrunk = buildTaperedSplineTube({
    points: [
      new THREE.Vector3(0, -0.35, 0),
      new THREE.Vector3(0, 4.4, 0),
    ],
    radiusStart: 0.26,
    radiusEnd: 0.14,
    tubularSegments: 1,
    radialSegments: 5,
  });
  const proxyCanopy = buildProxyCrownCards({
    baseY: 3.4,
    topY: 9.4,
    bottomWidth: 8.0,
    topWidth: 6.4,
    crownCenter,
    verticalCards: 3,
    horizontalSkirts: 1,
  });

  return {
    id: 'urban_maple',
    trunkGeometry: mergeGeometries(trunkParts),
    trunkMaterial: barkMat,
    canopyGeometry: mergeGeometries(leafParts),
    canopyMaterial: canopyMat,
    proxyTrunkGeometry: proxyTrunk,
    proxyCanopyGeometry: proxyCanopy,
    boundingRadius: 4.2,
    baseHeightM: 9.2,
  };
}

export function createTreeLibrary(): TreeLibrarySet {
  const coniferBark = createBarkPbrSet('conifer');
  const cypressBark = createBarkPbrSet('cypress');
  const palmBark = createBarkPbrSet('palm');
  const saguaroSkin = createBarkPbrSet('saguaro');

  const pineTex = createPineNeedleCardTexture();
  const cypressTex = createCypressPadCardTexture();
  const oakTex = createBroadleafCardTexture('oak');
  const mapleTex = createBroadleafCardTexture('maple');
  const palmTex = createPalmFrondTexture();

  const makeBarkMat = (pbr: { albedo: THREE.CanvasTexture; normal: THREE.CanvasTexture; roughness: THREE.CanvasTexture }, sway: number) => {
    const m = new THREE.MeshStandardMaterial({
      map: pbr.albedo,
      normalMap: pbr.normal,
      roughnessMap: pbr.roughness,
      roughness: 0.92,
      metalness: 0.0,
    });
    normalizeMaterialTextureSpaces(m);
    applyTreeWindMaterialShader(m, sway, 0.0, false);
    return m;
  };

  const makeCanopyMat = (tex: THREE.CanvasTexture, tintHex: string, sway: number, flutter: number) => {
    const m = new THREE.MeshStandardMaterial({
      map: tex,
      color: tintHex,
      alphaTest: LOOK_SPEC.foliage.canopyAlphaTest,
      transparent: false,
      depthWrite: true,
      side: THREE.DoubleSide,
      roughness: 0.84,
      metalness: 0.0,
      envMapIntensity: 0.52,
    });
    normalizeMaterialTextureSpaces(m);
    applyTreeWindMaterialShader(m, sway, flutter, true);
    return m;
  };

  const firBarkMat = makeBarkMat(coniferBark, 0.35);
  const oakBarkMat = makeBarkMat(coniferBark, 0.24);
  const cypressBarkMat = makeBarkMat(cypressBark, 0.28);
  const urbanBarkMat = makeBarkMat(cypressBark, 0.22);
  const palmBarkMat = makeBarkMat(palmBark, 0.48);
  const saguaroMat = makeBarkMat(saguaroSkin, 0.04);

  const firLeafMat = makeCanopyMat(pineTex, '#D4DEC8', 0.35, 0.14);
  const cypressLeafMat = makeCanopyMat(cypressTex, '#C8D6BE', 0.28, 0.12);
  const oakLeafMat = makeCanopyMat(oakTex, '#D6DFC2', 0.24, 0.18);
  const palmLeafMat = makeCanopyMat(palmTex, '#DCE2C4', 0.48, 0.24);
  const juniperLeafMat = makeCanopyMat(cypressTex, '#B4BF9D', 0.18, 0.1);
  const mapleLeafMat = makeCanopyMat(mapleTex, '#D5E0C4', 0.22, 0.16);

  const archetypes: Record<TreeSpeciesId, TreeArchetype> = {
    alpine_fir: buildAlpineFir(firBarkMat, firLeafMat),
    coastal_cypress: buildCoastalCypress(cypressBarkMat, cypressLeafMat),
    valley_oak: buildValleyOak(oakBarkMat, oakLeafMat),
    fan_palm: buildFanPalm(palmBarkMat, palmLeafMat),
    desert_saguaro: buildDesertSaguaro(saguaroMat),
    desert_juniper: buildDesertJuniper(cypressBarkMat, juniperLeafMat),
    urban_maple: buildUrbanMaple(urbanBarkMat, mapleLeafMat),
    coastal_shrub: buildDesertJuniper(cypressBarkMat, juniperLeafMat),
  };

  const allTex = [
    coniferBark.albedo,
    coniferBark.normal,
    coniferBark.roughness,
    cypressBark.albedo,
    cypressBark.normal,
    cypressBark.roughness,
    palmBark.albedo,
    palmBark.normal,
    palmBark.roughness,
    saguaroSkin.albedo,
    saguaroSkin.normal,
    saguaroSkin.roughness,
    pineTex,
    cypressTex,
    oakTex,
    mapleTex,
    palmTex,
  ];
  const allMats = [
    firBarkMat,
    oakBarkMat,
    cypressBarkMat,
    urbanBarkMat,
    palmBarkMat,
    saguaroMat,
    firLeafMat,
    cypressLeafMat,
    oakLeafMat,
    palmLeafMat,
    juniperLeafMat,
    mapleLeafMat,
  ];

  return {
    archetypes,
    dispose: () => {
      for (const key of Object.keys(archetypes) as TreeSpeciesId[]) {
        archetypes[key].trunkGeometry.dispose();
        archetypes[key].canopyGeometry?.dispose();
        archetypes[key].proxyTrunkGeometry.dispose();
        archetypes[key].proxyCanopyGeometry?.dispose();
      }
      for (const m of allMats) m.dispose();
      for (const t of allTex) t.dispose();
    },
  };
}
