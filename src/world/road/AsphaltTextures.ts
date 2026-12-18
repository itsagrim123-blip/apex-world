import * as THREE from 'three';
import { LOOK_SPEC } from '../../core/PerfAndLookSpec';

export interface RoadTextureBundle {
  asphaltAlbedo: THREE.CanvasTexture;
  asphaltNormal: THREE.CanvasTexture;
  asphaltRoughness: THREE.CanvasTexture;
  asphaltPuddleMask: THREE.CanvasTexture;
  gravelAlbedo: THREE.CanvasTexture;
  gravelNormal: THREE.CanvasTexture;
  concreteAlbedo: THREE.CanvasTexture;
  concreteNormal: THREE.CanvasTexture;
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

function hashFast(x: number, y: number): number {
  let n = Math.imul(x, 374761393) + Math.imul(y, 668265263);
  n = (n ^ (n >>> 13)) | 0;
  n = Math.imul(n, 1274126177);
  return ((n ^ (n >>> 16)) >>> 0) / 4294967295;
}

function periodicNoise2D(u: number, v: number, freqX: number, freqY: number): number {
  const gx = u * freqX;
  const gy = v * freqY;
  const ix = Math.floor(gx);
  const iy = Math.floor(gy);
  const fx = gx - ix;
  const fy = gy - iy;
  const ux = fx * fx * (3 - 2 * fx);
  const uy = fy * fy * (3 - 2 * fy);

  const x0 = ((ix % freqX) + freqX) % freqX;
  const x1 = (x0 + 1) % freqX;
  const y0 = ((iy % freqY) + freqY) % freqY;
  const y1 = (y0 + 1) % freqY;

  const a = hashFast(x0, y0);
  const b = hashFast(x1, y0);
  const c = hashFast(x0, y1);
  const d = hashFast(x1, y1);

  return a + (b - a) * ux + (c - a) * uy + (a - b - c + d) * ux * uy;
}

function makeCanvas(w: number, h: number): [HTMLCanvasElement, CanvasRenderingContext2D] {
  const canvas = document.createElement('canvas');
  canvas.width = w;
  canvas.height = h;
  const ctx = canvas.getContext('2d')!;
  return [canvas, ctx];
}

function buildNormalCanvas(
  height: Float32Array,
  w: number,
  h: number,
  strength: number,
  wrapX = true,
  wrapY = true
): HTMLCanvasElement {
  const [canvas, ctx] = makeCanvas(w, h);
  const img = ctx.createImageData(w, h);
  const data = img.data;

  for (let y = 0; y < h; y++) {
    const ym = wrapY ? (y - 1 + h) % h : Math.max(0, y - 1);
    const yp = wrapY ? (y + 1) % h : Math.min(h - 1, y + 1);
    const row = y * w;
    const rowM = ym * w;
    const rowP = yp * w;

    for (let x = 0; x < w; x++) {
      const xm = wrapX ? (x - 1 + w) % w : Math.max(0, x - 1);
      const xp = wrapX ? (x + 1) % w : Math.min(w - 1, x + 1);

      const dx = (height[row + xm] - height[row + xp]) * strength;
      const dy = (height[rowM + x] - height[rowP + x]) * strength;
      const dz = 1.0;
      const invLen = 1.0 / Math.sqrt(dx * dx + dy * dy + dz * dz);

      const p = (row + x) * 4;
      data[p] = ((dx * invLen * 0.5 + 0.5) * 255 + 0.5) | 0;
      data[p + 1] = ((dy * invLen * 0.5 + 0.5) * 255 + 0.5) | 0;
      data[p + 2] = ((dz * invLen * 0.5 + 0.5) * 255 + 0.5) | 0;
      data[p + 3] = 255;
    }
  }

  ctx.putImageData(img, 0, 0);
  return canvas;
}

function finalizeTexture(
  canvas: HTMLCanvasElement,
  isColor: boolean,
  wrapS: THREE.Wrapping,
  wrapT: THREE.Wrapping,
  anisotropy: number
): THREE.CanvasTexture {
  const tex = new THREE.CanvasTexture(canvas);
  tex.wrapS = wrapS;
  tex.wrapT = wrapT;
  tex.anisotropy = anisotropy;
  tex.colorSpace = isColor ? THREE.SRGBColorSpace : THREE.NoColorSpace;
  tex.minFilter = THREE.LinearMipmapLinearFilter;
  tex.magFilter = THREE.LinearFilter;
  tex.needsUpdate = true;
  return tex;
}

/**
 * Generates high-resolution 1024x1024 weathered asphalt PBR maps (Albedo, Normal, Roughness, PuddleMask),
 * 512x512 alpha-feathered gravel shoulder maps, and 512x512 concrete formwork maps.
 */
export function createRoadTextureBundle(maxAnisotropy = 8): RoadTextureBundle {
  const rand = mulberry32(9021042);

  // =========================================================================
  // 1. 1024x1024 PROCEDURAL WEATHERED ASPHALT PBR SET (1 V-tile = 24m)
  // =========================================================================
  const S = 1024;
  const [albC, albCtx] = makeCanvas(S, S);
  const [roughC, roughCtx] = makeCanvas(S, S);
  const [puddleC, puddleCtx] = makeCanvas(S, S);

  const albImg = albCtx.createImageData(S, S);
  const roughImg = roughCtx.createImageData(S, S);
  const puddleImg = puddleCtx.createImageData(S, S);
  const height = new Float32Array(S * S);

  // Build tar crack-sealing mask in a tileable buffer before compositing
  const tarMask = new Float32Array(S * S);
  const drawTarCrack = (
    startX: number,
    startY: number,
    steps: number,
    dirAngle: number,
    widthPx: number
  ) => {
    let cx = startX;
    let cy = startY;
    let ang = dirAngle;
    for (let i = 0; i < steps; i++) {
      ang += (rand() - 0.5) * 0.55;
      const stepLen = 2.0 + rand() * 2.5;
      const nx = cx + Math.cos(ang) * stepLen;
      const ny = cy + Math.sin(ang) * stepLen;

      const subSteps = 4;
      for (let k = 0; k < subSteps; k++) {
        const t = k / subSteps;
        const px = Math.round(cx + (nx - cx) * t);
        const py = Math.round(cy + (ny - cy) * t);
        const rad = Math.ceil(widthPx);
        for (let oy = -rad; oy <= rad; oy++) {
          const wy = ((py + oy) % S + S) % S;
          for (let ox = -rad; ox <= rad; ox++) {
            const wx = px + ox;
            if (wx < 44 || wx > S - 44) continue;
            const d = Math.hypot(ox, oy);
            if (d <= widthPx) {
              const w = 1.0 - d / (widthPx + 0.35);
              const idx = wy * S + wx;
              if (w > tarMask[idx]) tarMask[idx] = w;
            }
          }
        }
      }
      cx = nx;
      cy = ny;
      if (cx < 44 || cx > S - 44) break;
    }
  };

  // 18 winding longitudinal & transverse thermal stress crack-sealing tar veins
  for (let c = 0; c < 18; c++) {
    const sx = 80 + rand() * (S - 160);
    const sy = rand() * S;
    const isLongitudinal = rand() > 0.35;
    const angle = isLongitudinal
      ? (rand() > 0.5 ? Math.PI * 0.5 : -Math.PI * 0.5) + (rand() - 0.5) * 0.5
      : (rand() > 0.5 ? 0 : Math.PI) + (rand() - 0.5) * 0.45;
    drawTarCrack(sx, sy, 35 + Math.floor(rand() * 75), angle, 1.4 + rand() * 1.1);
    if (rand() > 0.45) {
      drawTarCrack(sx, sy, 18 + Math.floor(rand() * 28), angle + (rand() > 0.5 ? 0.8 : -0.8), 1.1);
    }
  }

  // Base & tire-track sRGB bytes calibrated directly from LOOK_SPEC.roadSurface
  const tmpColor = new THREE.Color();
  const baseSrgb = new THREE.Color();
  const trackSrgb = new THREE.Color();
  tmpColor.set(LOOK_SPEC.roadSurface.asphaltBaseHex).getRGB(baseSrgb, THREE.SRGBColorSpace);
  tmpColor.set(LOOK_SPEC.roadSurface.asphaltTrackHex).getRGB(trackSrgb, THREE.SRGBColorSpace);
  const baseR = baseSrgb.r * 255;
  const baseG = baseSrgb.g * 255;
  const baseB = baseSrgb.b * 255;
  const trackR = trackSrgb.r * 255;
  const trackG = trackSrgb.g * 255;
  const trackB = trackSrgb.b * 255;
  const dryRough = LOOK_SPEC.roadSurface.asphaltDryRoughness;
  const trackRough = LOOK_SPEC.roadSurface.asphaltTireTrackRoughness;

  for (let y = 0; y < S; y++) {
    const v = y / S; // 0..1 across 24m longitudinal tile
    const vRad = v * Math.PI * 2;
    // 80 milled rumble grooves along 24m (0.30m pitch)
    const rumblePhase = (v * 80) % 1;
    const rumbleGroove = Math.sin(rumblePhase * Math.PI);
    const isRumbleBand = rumblePhase < 0.56;

    // 3m dash / 9m gap on 24m tile -> [0..0.125) and [0.5..0.625)
    const dashActive = (v >= 0.0 && v < 0.125) || (v >= 0.5 && v < 0.625);

    for (let x = 0; x < S; x++) {
      const u = x / S; // 0..1 across asphalt width
      const uRad = u * Math.PI * 2;
      const idx = y * S + x;
      const p = idx * 4;

      // Multi-scale aggregate & weathering
      const gritFine = hashFast(x, y);
      const gritMed = periodicNoise2D(u, v, 128, 128);
      const macroPatch = periodicNoise2D(u, v, 12, 16);
      const stoneSparkle = gritFine > 0.87 ? (gritFine - 0.87) * 5.2 : 0;

      // 4 tire-wear wheel tracks (2 lanes per direction)
      const track1 = Math.exp(-Math.pow((u - 0.185) / 0.048, 2));
      const track2 = Math.exp(-Math.pow((u - 0.355) / 0.048, 2));
      const track3 = Math.exp(-Math.pow((u - 0.645) / 0.048, 2));
      const track4 = Math.exp(-Math.pow((u - 0.815) / 0.048, 2));
      const tireWear = Math.min(1, track1 + track2 + track3 + track4);

      // Milled shoulder rumble strip depression
      const inRumbleZone =
        (u > 0.014 && u < 0.036) || (u > 0.964 && u < 0.986);
      const rumbleDepth = inRumbleZone && isRumbleBand ? rumbleGroove * 0.85 : 0;

      // Height for Normal Map
      const tar = tarMask[idx];
      const aggH =
        gritFine * 0.42 +
        gritMed * 0.36 +
        macroPatch * 0.12 -
        tireWear * 0.18 -
        rumbleDepth * 0.95 +
        tar * 0.24;
      height[idx] = aggH;

      // Base bitumen color (#22252A) with neutral mineral aggregate flecks (zero brown/tan wash)
      // transitioning smoothly into polished #191C21 worn tire wheel tracks
      const aggregateDelta =
        (gritMed - 0.5) * 9.0 +
        (macroPatch - 0.5) * 5.0 +
        stoneSparkle * 10.0 -
        rumbleDepth * 10.0;
      let r = THREE.MathUtils.lerp(baseR + aggregateDelta, trackR + aggregateDelta * 0.45, tireWear);
      let g = THREE.MathUtils.lerp(baseG + aggregateDelta, trackG + aggregateDelta * 0.45, tireWear);
      let b = THREE.MathUtils.lerp(baseB + aggregateDelta + 0.5, trackB + aggregateDelta * 0.45, tireWear);

      // Glossy dark tar crack-sealing veins
      if (tar > 0.05) {
        const tarBlend = THREE.MathUtils.clamp(tar * 1.15, 0, 0.92);
        r = THREE.MathUtils.lerp(r, 14, tarBlend);
        g = THREE.MathUtils.lerp(g, 15, tarBlend);
        b = THREE.MathUtils.lerp(b, 18, tarBlend);
      }

      // Crisp highway lane markings with subtle edge micro-wear
      const chipNoise = periodicNoise2D(u, v, 96, 192);
      const fineChip = gritFine * 0.4 + chipNoise * 0.6;

      // Yellow double center lines
      const distYL = Math.abs(u - 0.4905);
      const distYR = Math.abs(u - 0.5095);
      const onYellow = distYL < 0.0052 || distYR < 0.0052;
      const yellowEdge = Math.min(distYL, distYR) / 0.0052;

      // White fog edge lines
      const distFL = Math.abs(u - 0.048);
      const distFR = Math.abs(u - 0.952);
      const onFog = distFL < 0.0055 || distFR < 0.0055;
      const fogEdge = Math.min(distFL, distFR) / 0.0055;

      // White 3m-dash / 9m-gap lane dividers
      const distDL = Math.abs(u - 0.272);
      const distDR = Math.abs(u - 0.728);
      const onDash = dashActive && (distDL < 0.0052 || distDR < 0.0052);
      const dashEdge = Math.min(distDL, distDR) / 0.0052;

      let paintMask = 0;
      if (onYellow) {
        const edgeAlpha = 1.0 - THREE.MathUtils.smoothstep(yellowEdge, 0.78, 1.0);
        const wearMask = edgeAlpha * (0.84 + 0.16 * THREE.MathUtils.smoothstep(fineChip, 0.18, 0.48));
        if (wearMask > 0.05) {
          const lum = 0.9 + gritFine * 0.1;
          r = THREE.MathUtils.lerp(r, 232 * lum, wearMask);
          g = THREE.MathUtils.lerp(g, 174 * lum, wearMask);
          b = THREE.MathUtils.lerp(b, 36 * lum, wearMask);
          paintMask = wearMask;
        }
      } else if (onFog || onDash) {
        const edgeRatio = onFog ? fogEdge : dashEdge;
        const edgeAlpha = 1.0 - THREE.MathUtils.smoothstep(edgeRatio, 0.78, 1.0);
        const wearMask = edgeAlpha * (0.85 + 0.15 * THREE.MathUtils.smoothstep(fineChip, 0.18, 0.48));
        if (wearMask > 0.05) {
          const lum = 0.9 + gritFine * 0.1;
          r = THREE.MathUtils.lerp(r, 235 * lum, wearMask);
          g = THREE.MathUtils.lerp(g, 237 * lum, wearMask);
          b = THREE.MathUtils.lerp(b, 234 * lum, wearMask);
          paintMask = wearMask;
        }
      }

      albImg.data[p] = THREE.MathUtils.clamp(Math.round(r), 0, 255);
      albImg.data[p + 1] = THREE.MathUtils.clamp(Math.round(g), 0, 255);
      albImg.data[p + 2] = THREE.MathUtils.clamp(Math.round(b), 0, 255);
      albImg.data[p + 3] = 255;

      // Roughness map: dry aggregate 0.76, glossy tire-wear tracks 0.52, tar seams 0.30, paint 0.42
      let rough = THREE.MathUtils.lerp(
        dryRough + (0.5 - gritMed) * 0.07 + rumbleDepth * 0.05,
        trackRough + (0.5 - gritMed) * 0.04,
        tireWear
      );
      if (tar > 0.05) {
        rough = THREE.MathUtils.lerp(rough, 0.3, THREE.MathUtils.clamp(tar, 0, 1));
      }
      if (paintMask > 0.05) {
        rough = THREE.MathUtils.lerp(rough, 0.42 + gritFine * 0.08, paintMask);
      }
      const rByte = THREE.MathUtils.clamp(Math.round(rough * 255), 0, 255);
      roughImg.data[p] = rByte;
      roughImg.data[p + 1] = rByte;
      roughImg.data[p + 2] = rByte;
      roughImg.data[p + 3] = 255;

      // Puddle Mask: seamless periodic organic depressions biased toward wheel tracks
      const harmonic =
        Math.sin(uRad * 2 + 0.5) * Math.cos(vRad * 3 - 0.7) * 0.45 +
        Math.sin(uRad * 5 - vRad * 2 + 1.4) * 0.28 +
        Math.cos(uRad * 7 + vRad * 5 - 0.3) * 0.17 +
        (macroPatch - 0.5) * 0.35;
      const puddleVal = THREE.MathUtils.clamp(0.46 + harmonic * 0.44 + tireWear * 0.28, 0, 1);
      const pByte = THREE.MathUtils.clamp(Math.round(puddleVal * 255), 0, 255);
      puddleImg.data[p] = pByte;
      puddleImg.data[p + 1] = pByte;
      puddleImg.data[p + 2] = pByte;
      puddleImg.data[p + 3] = 255;
    }
  }

  albCtx.putImageData(albImg, 0, 0);
  roughCtx.putImageData(roughImg, 0, 0);
  puddleCtx.putImageData(puddleImg, 0, 0);
  const aspNormC = buildNormalCanvas(height, S, S, 2.5, true, true);

  // =========================================================================
  // 2. 512x512 ALPHA-FEATHERED GRAVEL SHOULDER MAPS (RGBA + Normal)
  // =========================================================================
  const GS = 512;
  const [gravAlbC, gravAlbCtx] = makeCanvas(GS, GS);
  const gravImg = gravAlbCtx.createImageData(GS, GS);
  const gravH = new Float32Array(GS * GS);

  for (let y = 0; y < GS; y++) {
    const v = y / GS;
    for (let x = 0; x < GS; x++) {
      const u = x / GS; // 0 = asphalt edge -> 1 = outer verge dirt fade
      const idx = y * GS + x;
      const p = idx * 4;

      const stoneFine = hashFast(x, y);
      const pebbles = periodicNoise2D(u, v, 64, 64);
      const stonesCoarse = periodicNoise2D(u, v, 24, 24);
      const dirtPatch = periodicNoise2D(u, v, 8, 8);

      const h = pebbles * 0.55 + stonesCoarse * 0.3 + stoneFine * 0.15;
      gravH[idx] = h;

      // Crushed grey-tan gravel blending smoothly toward earthy soil outward
      const soilMix = THREE.MathUtils.smoothstep(u, 0.32, 0.92);
      const stoneBright = 84 + pebbles * 42 + (stoneFine > 0.82 ? 22 : 0) - stonesCoarse * 16;
      const r = THREE.MathUtils.lerp(stoneBright + 6, 118 + dirtPatch * 22, soilMix);
      const g = THREE.MathUtils.lerp(stoneBright + 2, 102 + dirtPatch * 18, soilMix);
      const b = THREE.MathUtils.lerp(stoneBright - 4, 80 + dirtPatch * 12, soilMix);

      // Ragged organic stone-edge alpha feather at both inner asphalt interface (u~0) & outer verge (u~1)
      const innerFeather = THREE.MathUtils.smoothstep(u + (pebbles - 0.5) * 0.08, 0.015, 0.11);
      const outerFeather = THREE.MathUtils.smoothstep(1.0 - u + (stonesCoarse - 0.5) * 0.24, 0.03, 0.44);
      const alpha = THREE.MathUtils.clamp(innerFeather * outerFeather, 0, 1);

      gravImg.data[p] = THREE.MathUtils.clamp(Math.round(r), 0, 255);
      gravImg.data[p + 1] = THREE.MathUtils.clamp(Math.round(g), 0, 255);
      gravImg.data[p + 2] = THREE.MathUtils.clamp(Math.round(b), 0, 255);
      gravImg.data[p + 3] = Math.round(alpha * 255);
    }
  }
  gravAlbCtx.putImageData(gravImg, 0, 0);
  const gravNormC = buildNormalCanvas(gravH, GS, GS, 3.0, false, true);

  // =========================================================================
  // 3. 512x512 WEATHERED CONCRETE & FORMWORK TEXTURES (Bridges/Barriers/Tunnels)
  // =========================================================================
  const CS = 512;
  const [concAlbC, concAlbCtx] = makeCanvas(CS, CS);
  const concImg = concAlbCtx.createImageData(CS, CS);
  const concH = new Float32Array(CS * CS);

  for (let y = 0; y < CS; y++) {
    const v = y / CS;
    const panelSeamY = (y % 128) < 2;
    for (let x = 0; x < CS; x++) {
      const u = x / CS;
      const idx = y * CS + x;
      const p = idx * 4;
      const panelSeamX = (x % 256) < 2;

      const grain = hashFast(x, y);
      const blotch = periodicNoise2D(u, v, 10, 10);
      const streak = periodicNoise2D(u, v, 32, 4);
      const seam = panelSeamX || panelSeamY ? 1 : 0;

      concH[idx] = grain * 0.35 + blotch * 0.45 - seam * 0.6;

      const shade = 136 + blotch * 26 - streak * 18 + grain * 10 - seam * 38;
      concImg.data[p] = THREE.MathUtils.clamp(Math.round(shade + 2), 0, 255);
      concImg.data[p + 1] = THREE.MathUtils.clamp(Math.round(shade + 1), 0, 255);
      concImg.data[p + 2] = THREE.MathUtils.clamp(Math.round(shade - 2), 0, 255);
      concImg.data[p + 3] = 255;
    }
  }
  concAlbCtx.putImageData(concImg, 0, 0);
  const concNormC = buildNormalCanvas(concH, CS, CS, 1.8, true, true);

  const asphaltAlbedo = finalizeTexture(
    albC,
    true,
    THREE.ClampToEdgeWrapping,
    THREE.RepeatWrapping,
    maxAnisotropy
  );
  const asphaltNormal = finalizeTexture(
    aspNormC,
    false,
    THREE.ClampToEdgeWrapping,
    THREE.RepeatWrapping,
    maxAnisotropy
  );
  const asphaltRoughness = finalizeTexture(
    roughC,
    false,
    THREE.ClampToEdgeWrapping,
    THREE.RepeatWrapping,
    maxAnisotropy
  );
  const asphaltPuddleMask = finalizeTexture(
    puddleC,
    false,
    THREE.ClampToEdgeWrapping,
    THREE.RepeatWrapping,
    maxAnisotropy
  );

  const gravelAlbedo = finalizeTexture(
    gravAlbC,
    true,
    THREE.ClampToEdgeWrapping,
    THREE.RepeatWrapping,
    maxAnisotropy
  );
  const gravelNormal = finalizeTexture(
    gravNormC,
    false,
    THREE.ClampToEdgeWrapping,
    THREE.RepeatWrapping,
    maxAnisotropy
  );

  const concreteAlbedo = finalizeTexture(
    concAlbC,
    true,
    THREE.RepeatWrapping,
    THREE.RepeatWrapping,
    maxAnisotropy
  );
  const concreteNormal = finalizeTexture(
    concNormC,
    false,
    THREE.RepeatWrapping,
    THREE.RepeatWrapping,
    maxAnisotropy
  );

  const all = [
    asphaltAlbedo,
    asphaltNormal,
    asphaltRoughness,
    asphaltPuddleMask,
    gravelAlbedo,
    gravelNormal,
    concreteAlbedo,
    concreteNormal,
  ];

  return {
    asphaltAlbedo,
    asphaltNormal,
    asphaltRoughness,
    asphaltPuddleMask,
    gravelAlbedo,
    gravelNormal,
    concreteAlbedo,
    concreteNormal,
    dispose: () => {
      for (const tex of all) {
        tex.dispose();
      }
    },
  };
}
