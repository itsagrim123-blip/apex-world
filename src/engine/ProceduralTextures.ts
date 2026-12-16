import * as THREE from 'three';

export interface ProceduralTextureSet {
  asphaltAlbedo: THREE.CanvasTexture;
  asphaltNormal: THREE.CanvasTexture;
  asphaltRoughness: THREE.CanvasTexture;
  wetAsphaltRoughness: THREE.CanvasTexture;
  asphaltPuddleMask: THREE.CanvasTexture;
  rumbleAlbedo: THREE.CanvasTexture;
  rumbleNormal: THREE.CanvasTexture;
  carbonAlbedo: THREE.CanvasTexture;
  carbonNormal: THREE.CanvasTexture;
  carbonRoughness: THREE.CanvasTexture;
  rotorAlbedo: THREE.CanvasTexture;
  rotorNormal: THREE.CanvasTexture;
  tireNormal: THREE.CanvasTexture;
  smokeSprite: THREE.CanvasTexture;
  headlightFlare: THREE.CanvasTexture;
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
  const canvas = document.createElement('canvas');
  canvas.width = w;
  canvas.height = h;
  const ctx = canvas.getContext('2d')!;
  return [canvas, ctx];
}

function heightBufferToNormalCanvas(
  height: Float32Array,
  width: number,
  heightPx: number,
  strength: number
): HTMLCanvasElement {
  const [canvas, ctx] = makeCanvas(width, heightPx);
  const img = ctx.createImageData(width, heightPx);
  const data = img.data;

  for (let y = 0; y < heightPx; y++) {
    const ym = (y - 1 + heightPx) % heightPx;
    const yp = (y + 1) % heightPx;
    for (let x = 0; x < width; x++) {
      const xm = (x - 1 + width) % width;
      const xp = (x + 1) % width;

      const hL = height[y * width + xm];
      const hR = height[y * width + xp];
      const hD = height[ym * width + x];
      const hU = height[yp * width + x];

      const dx = (hL - hR) * strength;
      const dy = (hD - hU) * strength;
      const dz = 1.0;
      const invLen = 1 / Math.sqrt(dx * dx + dy * dy + dz * dz);

      const idx = (y * width + x) * 4;
      data[idx] = Math.round((dx * invLen * 0.5 + 0.5) * 255);
      data[idx + 1] = Math.round((dy * invLen * 0.5 + 0.5) * 255);
      data[idx + 2] = Math.round((dz * invLen * 0.5 + 0.5) * 255);
      data[idx + 3] = 255;
    }
  }
  ctx.putImageData(img, 0, 0);
  return canvas;
}

function setupTexture(
  canvas: HTMLCanvasElement,
  isColor: boolean,
  repeatX = 1,
  repeatY = 1,
  maxAnisotropy = 8
): THREE.CanvasTexture {
  const tex = new THREE.CanvasTexture(canvas);
  tex.wrapS = THREE.RepeatWrapping;
  tex.wrapT = THREE.RepeatWrapping;
  tex.repeat.set(repeatX, repeatY);
  tex.anisotropy = maxAnisotropy;
  tex.colorSpace = isColor ? THREE.SRGBColorSpace : THREE.NoColorSpace;
  tex.needsUpdate = true;
  return tex;
}

export function createProceduralTextures(maxAnisotropy = 8): ProceduralTextureSet {
  const rand = mulberry32(133742);

  // 1. ASPHALT PBR SET (512x512)
  // U runs across road width (0..1), V runs along road length (0..1)
  const aw = 512;
  const ah = 512;
  const [albC, albCtx] = makeCanvas(aw, ah);
  const [dryRoughC, dryRoughCtx] = makeCanvas(aw, ah);
  const [wetRoughC, wetRoughCtx] = makeCanvas(aw, ah);
  const [puddleC, puddleCtx] = makeCanvas(aw, ah);

  const albImg = albCtx.createImageData(aw, ah);
  const dryImg = dryRoughCtx.createImageData(aw, ah);
  const wetImg = wetRoughCtx.createImageData(aw, ah);
  const puddleImg = puddleCtx.createImageData(aw, ah);
  const aspHeight = new Float32Array(aw * ah);

  // Seamless tileable organic puddle mask combining multi-octave harmonic waves + edge breakup
  const puddleMask = new Float32Array(aw * ah);
  for (let y = 0; y < ah; y++) {
    const v = (y / ah) * Math.PI * 2;
    for (let x = 0; x < aw; x++) {
      const u = (x / aw) * Math.PI * 2;
      const n1 =
        Math.sin(u * 2 + 0.4) * Math.cos(v * 3 - 0.8) +
        0.55 * Math.sin(u * 5 - v * 2 + 1.3) +
        0.35 * Math.cos(u * 7 + v * 5 - 0.5) +
        0.18 * Math.sin(u * 11 - v * 9 + 2.1);
      puddleMask[y * aw + x] = THREE.MathUtils.clamp((n1 + 0.72) * 0.48, 0, 1);
    }
  }

  for (let y = 0; y < ah; y++) {
    for (let x = 0; x < aw; x++) {
      const u = x / aw;
      const v = y / ah;
      const idx = y * aw + x;
      const p = idx * 4;

      // Tire wear tracks around 4 wheel paths (2 lanes: ~0.25 and ~0.75)
      const track1 = Math.exp(-Math.pow((u - 0.21) / 0.045, 2));
      const track2 = Math.exp(-Math.pow((u - 0.34) / 0.045, 2));
      const track3 = Math.exp(-Math.pow((u - 0.66) / 0.045, 2));
      const track4 = Math.exp(-Math.pow((u - 0.79) / 0.045, 2));
      const wear = Math.min(1, track1 + track2 + track3 + track4);

      const fineNoise = rand();
      const coarse =
        Math.sin(u * Math.PI * 16 + v * Math.PI * 6) * 0.5 +
        Math.cos(u * Math.PI * 30 - v * Math.PI * 18) * 0.5;

      const h = fineNoise * 0.72 + coarse * 0.16 - wear * 0.25;
      aspHeight[idx] = h;

      // Dark realistic bitumen base (#1f2329 to #2d323b)
      let baseLum = 40 + fineNoise * 16 + coarse * 4 - wear * 10;
      let r = baseLum;
      let g = baseLum + 1;
      let b = baseLum + 3;

      // Subtle painted highway lines
      // Outer solid edge lines (white)
      const isLeftEdge = Math.abs(u - 0.038) < 0.008;
      const isRightEdge = Math.abs(u - 0.962) < 0.008;
      // Double yellow center line with slight intermittent distress
      const isCenterLeft = Math.abs(u - 0.491) < 0.0055;
      const isCenterRight = Math.abs(u - 0.509) < 0.0055;
      // Lane dashes at 0.275 and 0.725
      const dashOn = (v * 2) % 1 < 0.44;
      const isLaneDash =
        dashOn && (Math.abs(u - 0.275) < 0.006 || Math.abs(u - 0.725) < 0.006);

      let paintMask = 0;
      if (isLeftEdge || isRightEdge || isLaneDash) {
        const paintWear = 0.88 + fineNoise * 0.12;
        r = 228 * paintWear;
        g = 230 * paintWear;
        b = 226 * paintWear;
        paintMask = 1;
      } else if (isCenterLeft || isCenterRight) {
        const paintWear = 0.88 + fineNoise * 0.12;
        r = 232 * paintWear;
        g = 178 * paintWear;
        b = 44 * paintWear;
        paintMask = 1;
      }

      albImg.data[p] = THREE.MathUtils.clamp(Math.round(r), 0, 255);
      albImg.data[p + 1] = THREE.MathUtils.clamp(Math.round(g), 0, 255);
      albImg.data[p + 2] = THREE.MathUtils.clamp(Math.round(b), 0, 255);
      albImg.data[p + 3] = 255;

      // Dry roughness: aggregate ~0.82, polished tire tracks ~0.58, paint ~0.48
      const dryR = paintMask
        ? 0.48 + fineNoise * 0.12
        : 0.84 - wear * 0.22 - fineNoise * 0.12;
      const dryByte = THREE.MathUtils.clamp(Math.round(dryR * 255), 0, 255);
      dryImg.data[p] = dryByte;
      dryImg.data[p + 1] = dryByte;
      dryImg.data[p + 2] = dryByte;
      dryImg.data[p + 3] = 255;

      // Wet roughness: smooth silky puddles (~0.06) vs damp aggregate (~0.48)
      const wetFactor = THREE.MathUtils.clamp(puddleMask[idx] * 0.82 + wear * 0.42 - fineNoise * 0.08, 0, 1);
      const wetR = THREE.MathUtils.lerp(0.46, 0.06, THREE.MathUtils.smoothstep(wetFactor, 0.35, 0.78));
      const wetByte = THREE.MathUtils.clamp(Math.round(wetR * 255), 0, 255);
      wetImg.data[p] = wetByte;
      wetImg.data[p + 1] = wetByte;
      wetImg.data[p + 2] = wetByte;
      wetImg.data[p + 3] = 255;

      // Dedicated puddle mask texture (R channel = local standing-water propensity)
      const pVal = THREE.MathUtils.clamp(
        puddleMask[idx] * 0.78 + wear * 0.32 + (0.5 - fineNoise) * 0.14,
        0,
        1
      );
      const pByte = THREE.MathUtils.clamp(Math.round(pVal * 255), 0, 255);
      puddleImg.data[p] = pByte;
      puddleImg.data[p + 1] = pByte;
      puddleImg.data[p + 2] = pByte;
      puddleImg.data[p + 3] = 255;
    }
  }

  albCtx.putImageData(albImg, 0, 0);
  dryRoughCtx.putImageData(dryImg, 0, 0);
  wetRoughCtx.putImageData(wetImg, 0, 0);
  puddleCtx.putImageData(puddleImg, 0, 0);
  const aspNormC = heightBufferToNormalCanvas(aspHeight, aw, ah, 2.2);

  // 2. RUMBLE STRIP (256x256)
  const [rumbleAlbC, rumbleAlbCtx] = makeCanvas(256, 256);
  const rumbleH = new Float32Array(256 * 256);
  for (let y = 0; y < 256; y++) {
    const stripe = Math.floor((y / 256) * 4) % 2 === 0;
    const rib = Math.sin((y / 256) * Math.PI * 16);
    for (let x = 0; x < 256; x++) {
      rumbleH[y * 256 + x] = rib * 0.35 + (rand() - 0.5) * 0.08;
      rumbleAlbCtx.fillStyle = stripe ? '#d82b2b' : '#e6e8ec';
      rumbleAlbCtx.fillRect(x, y, 1, 1);
    }
  }
  const rumbleNormC = heightBufferToNormalCanvas(rumbleH, 256, 256, 2.8);

  // 3. WOVEN CARBON FIBER (128x128 2x2 Twill)
  const cw = 128;
  const [carbAlbC, carbAlbCtx] = makeCanvas(cw, cw);
  const [carbRoughC, carbRoughCtx] = makeCanvas(cw, cw);
  const carbAlbImg = carbAlbCtx.createImageData(cw, cw);
  const carbRoughImg = carbRoughCtx.createImageData(cw, cw);
  const carbH = new Float32Array(cw * cw);

  for (let y = 0; y < cw; y++) {
    for (let x = 0; x < cw; x++) {
      const idx = y * cw + x;
      const p = idx * 4;
      const cellX = Math.floor(x / 8);
      const cellY = Math.floor(y / 8);
      const twill = ((cellX + cellY) % 4) < 2; // 2x2 diagonal twill
      const lx = (x % 8) / 8;
      const ly = (y % 8) / 8;
      const strandCurve = twill
        ? Math.sin(lx * Math.PI) * (0.85 + 0.15 * Math.sin(ly * Math.PI * 6))
        : Math.sin(ly * Math.PI) * (0.85 + 0.15 * Math.sin(lx * Math.PI * 6));

      carbH[idx] = strandCurve;
      const shade = twill ? 20 + strandCurve * 26 : 12 + strandCurve * 18;
      carbAlbImg.data[p] = Math.round(shade);
      carbAlbImg.data[p + 1] = Math.round(shade + 1);
      carbAlbImg.data[p + 2] = Math.round(shade + 3);
      carbAlbImg.data[p + 3] = 255;

      const rByte = Math.round((twill ? 0.22 : 0.36) * 255);
      carbRoughImg.data[p] = rByte;
      carbRoughImg.data[p + 1] = rByte;
      carbRoughImg.data[p + 2] = rByte;
      carbRoughImg.data[p + 3] = 255;
    }
  }
  carbAlbCtx.putImageData(carbAlbImg, 0, 0);
  carbRoughCtx.putImageData(carbRoughImg, 0, 0);
  const carbNormC = heightBufferToNormalCanvas(carbH, cw, cw, 2.4);

  // 4. CROSS-DRILLED BRAKE ROTOR (256x256)
  const rw = 256;
  const [rotAlbC, rotAlbCtx] = makeCanvas(rw, rw);
  const rotH = new Float32Array(rw * rw);
  const rotImg = rotAlbCtx.createImageData(rw, rw);
  for (let y = 0; y < rw; y++) {
    for (let x = 0; x < rw; x++) {
      const dx = (x - rw * 0.5) / (rw * 0.5);
      const dy = (y - rw * 0.5) / (rw * 0.5);
      const r = Math.sqrt(dx * dx + dy * dy);
      const angle = Math.atan2(dy, dx);

      let shade = 148 + Math.sin(r * 160) * 18 + Math.cos(r * 320) * 8;
      let h = 0.6 + Math.sin(r * 160) * 0.08;

      // Cross-drilled curved vents between r=0.48 and r=0.88
      if (r > 0.48 && r < 0.88) {
        const spokeCount = 12;
        const spiralAngle = angle + r * 1.1;
        const modA = (((spiralAngle / (Math.PI * 2)) * spokeCount) % 1 + 1) % 1;
        const ringPos = ((r - 0.48) / 0.4) * 3;
        const ringIdx = Math.floor(ringPos);
        const modR = ringPos - ringIdx;
        const holeDist = Math.hypot((modA - 0.5) * 1.0, (modR - 0.5) * 1.0);
        if (holeDist < 0.16) {
          shade = 28;
          h = 0.05;
        }
      } else if (r <= 0.48) {
        shade = 58;
        h = 0.3;
      }

      const idx = y * rw + x;
      const p = idx * 4;
      rotH[idx] = h;
      rotImg.data[p] = shade;
      rotImg.data[p + 1] = shade;
      rotImg.data[p + 2] = Math.min(255, shade + 4);
      rotImg.data[p + 3] = 255;
    }
  }
  rotAlbCtx.putImageData(rotImg, 0, 0);
  const rotNormC = heightBufferToNormalCanvas(rotH, rw, rw, 3.0);

  // 5. TIRE TREAD NORMAL (128x128)
  const tw = 128;
  const tireH = new Float32Array(tw * tw);
  for (let y = 0; y < tw; y++) {
    const v = y / tw;
    for (let x = 0; x < tw; x++) {
      const u = Math.abs(x / tw - 0.5) * 2; // symmetric around center
      const chevron = (((v * 6 + u * 0.85) % 1) + 1) % 1;
      const groove = chevron < 0.18 || Math.abs(u - 0.22) < 0.06 || Math.abs(u - 0.56) < 0.05;
      tireH[y * tw + x] = groove ? 0.15 : 0.85;
    }
  }
  const tireNormC = heightBufferToNormalCanvas(tireH, tw, tw, 2.5);

  // 6. SOFT SMOKE SPRITE (128x128)
  const [smokeC, smokeCtx] = makeCanvas(128, 128);
  const smokeGrad = smokeCtx.createRadialGradient(64, 64, 4, 64, 64, 62);
  smokeGrad.addColorStop(0, 'rgba(255,255,255,0.92)');
  smokeGrad.addColorStop(0.35, 'rgba(235,240,248,0.55)');
  smokeGrad.addColorStop(0.7, 'rgba(210,220,235,0.18)');
  smokeGrad.addColorStop(1, 'rgba(200,210,225,0)');
  smokeCtx.fillStyle = smokeGrad;
  smokeCtx.fillRect(0, 0, 128, 128);

  // 7. HEADLIGHT FLARE SPRITE (128x128)
  const [flareC, flareCtx] = makeCanvas(128, 128);
  const flareGrad = flareCtx.createRadialGradient(64, 64, 2, 64, 64, 62);
  flareGrad.addColorStop(0, 'rgba(255,255,255,1)');
  flareGrad.addColorStop(0.25, 'rgba(225,240,255,0.72)');
  flareGrad.addColorStop(0.65, 'rgba(160,205,255,0.16)');
  flareGrad.addColorStop(1, 'rgba(120,180,255,0)');
  flareCtx.fillStyle = flareGrad;
  flareCtx.fillRect(0, 0, 128, 128);

  const asphaltAlbedo = setupTexture(albC, true, 1, 1, maxAnisotropy);
  const asphaltNormal = setupTexture(aspNormC, false, 1, 1, maxAnisotropy);
  const asphaltRoughness = setupTexture(dryRoughC, false, 1, 1, maxAnisotropy);
  const wetAsphaltRoughness = setupTexture(wetRoughC, false, 1, 1, maxAnisotropy);
  const asphaltPuddleMask = setupTexture(puddleC, false, 1, 1, maxAnisotropy);

  const rumbleAlbedo = setupTexture(rumbleAlbC, true, 1, 4, maxAnisotropy);
  const rumbleNormal = setupTexture(rumbleNormC, false, 1, 4, maxAnisotropy);

  const carbonAlbedo = setupTexture(carbAlbC, true, 6, 6, maxAnisotropy);
  const carbonNormal = setupTexture(carbNormC, false, 6, 6, maxAnisotropy);
  const carbonRoughness = setupTexture(carbRoughC, false, 6, 6, maxAnisotropy);

  const rotorAlbedo = setupTexture(rotAlbC, true, 1, 1, maxAnisotropy);
  const rotorNormal = setupTexture(rotNormC, false, 1, 1, maxAnisotropy);

  const tireNormal = setupTexture(tireNormC, false, 2, 6, maxAnisotropy);

  const smokeSprite = setupTexture(smokeC, true, 1, 1, 1);
  smokeSprite.wrapS = THREE.ClampToEdgeWrapping;
  smokeSprite.wrapT = THREE.ClampToEdgeWrapping;

  const headlightFlare = setupTexture(flareC, true, 1, 1, 1);
  headlightFlare.wrapS = THREE.ClampToEdgeWrapping;
  headlightFlare.wrapT = THREE.ClampToEdgeWrapping;

  const allTextures = [
    asphaltAlbedo,
    asphaltNormal,
    asphaltRoughness,
    wetAsphaltRoughness,
    asphaltPuddleMask,
    rumbleAlbedo,
    rumbleNormal,
    carbonAlbedo,
    carbonNormal,
    carbonRoughness,
    rotorAlbedo,
    rotorNormal,
    tireNormal,
    smokeSprite,
    headlightFlare,
  ];

  return {
    asphaltAlbedo,
    asphaltNormal,
    asphaltRoughness,
    wetAsphaltRoughness,
    asphaltPuddleMask,
    rumbleAlbedo,
    rumbleNormal,
    carbonAlbedo,
    carbonNormal,
    carbonRoughness,
    rotorAlbedo,
    rotorNormal,
    tireNormal,
    smokeSprite,
    headlightFlare,
    dispose: () => {
      for (const tex of allTextures) {
        tex.dispose();
      }
    },
  };
}
