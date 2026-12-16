import * as THREE from 'three';

export interface UVRect {
  u0: number;
  v0: number;
  uSize: number;
  vSize: number;
}

export interface PropsTextureAtlasBundle {
  signAtlas: THREE.CanvasTexture;
  skylineMap: THREE.CanvasTexture;
  skylineWindowMask: THREE.CanvasTexture;
  neonBillboardTex: THREE.CanvasTexture;
  haloSprite: THREE.CanvasTexture;
  groundPoolSprite: THREE.CanvasTexture;
  tunnelTileAlbedo: THREE.CanvasTexture;
  dispose: () => void;
}

// 1024x1024 Sign Atlas UV rects (note: CanvasTexture flipY = true, so canvas y=0 -> v=1, y=H -> v=0)
export const SIGN_UV = {
  OVERHEAD_PACIFIC: { u0: 0.0, v0: 0.75, uSize: 0.5, vSize: 0.25 } as UVRect,
  OVERHEAD_SUMMIT: { u0: 0.5, v0: 0.75, uSize: 0.5, vSize: 0.25 } as UVRect,
  OVERHEAD_DOWNTOWN: { u0: 0.0, v0: 0.5, uSize: 0.5, vSize: 0.25 } as UVRect,
  OVERHEAD_CANYON: { u0: 0.5, v0: 0.5, uSize: 0.5, vSize: 0.25 } as UVRect,
  CHEVRON_LEFT: { u0: 0.0, v0: 0.25, uSize: 0.25, vSize: 0.25 } as UVRect,
  CHEVRON_RIGHT: { u0: 0.25, v0: 0.25, uSize: 0.25, vSize: 0.25 } as UVRect,
  SPEED_65: { u0: 0.5, v0: 0.25, uSize: 0.25, vSize: 0.25 } as UVRect,
  SPEED_45: { u0: 0.75, v0: 0.25, uSize: 0.25, vSize: 0.25 } as UVRect,
  MILEPOST: { u0: 0.0, v0: 0.0, uSize: 0.125, vSize: 0.25 } as UVRect,
  CLEARANCE: { u0: 0.125, v0: 0.0, uSize: 0.375, vSize: 0.25 } as UVRect,
  TUNNEL_EXIT: { u0: 0.5, v0: 0.0, uSize: 0.25, vSize: 0.25 } as UVRect,
  COASTAL_INFO: { u0: 0.75, v0: 0.0, uSize: 0.25, vSize: 0.25 } as UVRect,
} as const;

function drawRoundRect(
  ctx: CanvasRenderingContext2D,
  x: number,
  y: number,
  w: number,
  h: number,
  r: number
): void {
  ctx.beginPath();
  ctx.moveTo(x + r, y);
  ctx.lineTo(x + w - r, y);
  ctx.quadraticCurveTo(x + w, y, x + w, y + r);
  ctx.lineTo(x + w, y + h - r);
  ctx.quadraticCurveTo(x + w, y + h, x + w - r, y + h);
  ctx.lineTo(x + r, y + h);
  ctx.quadraticCurveTo(x, y + h, x, y + h - r);
  ctx.lineTo(x, y + r);
  ctx.quadraticCurveTo(x, y, x + r, y);
  ctx.closePath();
}

function drawGreenGuideSign(
  ctx: CanvasRenderingContext2D,
  x: number,
  y: number,
  w: number,
  h: number,
  routeNum: string,
  line1: string,
  line2: string,
  showArrow: 'down' | 'right'
): void {
  ctx.save();
  ctx.translate(x, y);

  // Classic MUTCD Highway Reflective Green (#0F5132)
  ctx.fillStyle = '#0F5132';
  ctx.fillRect(0, 0, w, h);

  ctx.strokeStyle = '#f8fafc';
  ctx.lineWidth = 7;
  drawRoundRect(ctx, 10, 10, w - 20, h - 20, 14);
  ctx.stroke();

  // Interstate / Route shield
  ctx.fillStyle = '#1e3a8a';
  drawRoundRect(ctx, 28, 30, 74, 68, 12);
  ctx.fill();
  ctx.fillStyle = '#b91c1c';
  ctx.fillRect(28, 30, 74, 20);
  ctx.strokeStyle = '#ffffff';
  ctx.lineWidth = 3;
  drawRoundRect(ctx, 28, 30, 74, 68, 12);
  ctx.stroke();

  ctx.fillStyle = '#ffffff';
  ctx.font = 'bold 13px sans-serif';
  ctx.textAlign = 'center';
  ctx.fillText('HWY', 65, 45);
  ctx.font = 'bold 30px sans-serif';
  ctx.fillText(routeNum, 65, 84);

  // Main legend typography
  ctx.textAlign = 'left';
  ctx.fillStyle = '#ffffff';
  ctx.font = 'bold 34px sans-serif';
  ctx.fillText(line1, 122, 82);

  ctx.fillStyle = '#e2e8f0';
  ctx.font = 'bold 26px sans-serif';
  ctx.fillText(line2, 122, 134);

  // Downward or exit arrow
  ctx.fillStyle = '#ffffff';
  const ax = w - 68;
  const ay = h - 54;
  ctx.beginPath();
  if (showArrow === 'down') {
    ctx.fillRect(ax - 7, ay - 36, 14, 24);
    ctx.moveTo(ax - 20, ay - 12);
    ctx.lineTo(ax + 20, ay - 12);
    ctx.lineTo(ax, ay + 12);
  } else {
    ctx.moveTo(ax - 18, ay + 10);
    ctx.lineTo(ax + 4, ay - 14);
    ctx.lineTo(ax - 8, ay - 26);
    ctx.lineTo(ax + 22, ay - 26);
    ctx.lineTo(ax + 22, ay + 4);
    ctx.lineTo(ax + 12, ay - 6);
    ctx.lineTo(ax - 10, ay + 18);
  }
  ctx.closePath();
  ctx.fill();

  ctx.restore();
}

function drawChevronSign(
  ctx: CanvasRenderingContext2D,
  x: number,
  y: number,
  w: number,
  h: number,
  dir: 'left' | 'right'
): void {
  ctx.save();
  ctx.translate(x, y);
  ctx.fillStyle = '#f5b800';
  ctx.fillRect(0, 0, w, h);
  ctx.strokeStyle = '#111827';
  ctx.lineWidth = 10;
  ctx.strokeRect(8, 8, w - 16, h - 16);

  ctx.fillStyle = '#111827';
  const s = dir === 'right' ? 1 : -1;
  ctx.translate(w * 0.5, h * 0.5);
  ctx.scale(s, 1);
  ctx.beginPath();
  ctx.moveTo(-45, -88);
  ctx.lineTo(15, -88);
  ctx.lineTo(80, 0);
  ctx.lineTo(15, 88);
  ctx.lineTo(-45, 88);
  ctx.lineTo(20, 0);
  ctx.closePath();
  ctx.fill();
  ctx.restore();
}

function drawSpeedSign(
  ctx: CanvasRenderingContext2D,
  x: number,
  y: number,
  w: number,
  h: number,
  limit: string,
  subLabel: string
): void {
  ctx.save();
  ctx.translate(x, y);
  ctx.fillStyle = '#f1f5f9';
  ctx.fillRect(0, 0, w, h);
  ctx.strokeStyle = '#0f172a';
  ctx.lineWidth = 10;
  drawRoundRect(ctx, 10, 10, w - 20, h - 20, 14);
  ctx.stroke();

  ctx.fillStyle = '#0f172a';
  ctx.textAlign = 'center';
  ctx.font = 'bold 28px sans-serif';
  ctx.fillText(subLabel, w * 0.5, 60);
  ctx.fillText('LIMIT', w * 0.5, 92);
  ctx.font = 'bold 104px sans-serif';
  ctx.fillText(limit, w * 0.5, 198);
  ctx.font = 'bold 24px sans-serif';
  ctx.fillText('MPH', w * 0.5, 232);
  ctx.restore();
}

export function createPropsTextureAtlas(maxAnisotropy = 8): PropsTextureAtlasBundle {
  // 1. 1024x1024 Highway Sign Atlas
  const sc = document.createElement('canvas');
  sc.width = 1024;
  sc.height = 1024;
  const sCtx = sc.getContext('2d')!;
  sCtx.fillStyle = '#1e293b';
  sCtx.fillRect(0, 0, 1024, 1024);

  // Top row (canvas y=0..256 -> UV v=0.75..1.0)
  drawGreenGuideSign(sCtx, 0, 0, 512, 256, '1', 'PACIFIC VISTA', 'SCENIC COAST  2 MI', 'down');
  drawGreenGuideSign(sCtx, 512, 0, 512, 256, '89', 'SUMMIT PASS', 'ELEV 6,400 FT  NEXT EXIT', 'right');
  // Second row (canvas y=256..512 -> UV v=0.5..0.75)
  drawGreenGuideSign(sCtx, 0, 256, 512, 256, '101', 'DOWNTOWN', 'EXPRESSWAY & HARBOR', 'down');
  drawGreenGuideSign(sCtx, 512, 256, 512, 256, '15', 'RED ROCK CANYON', 'DESERT VISTA  3 MI', 'right');

  // Third row (canvas y=512..768 -> UV v=0.25..0.5)
  drawChevronSign(sCtx, 0, 512, 256, 256, 'left');
  drawChevronSign(sCtx, 256, 512, 256, 256, 'right');
  drawSpeedSign(sCtx, 512, 512, 256, 256, '65', 'SPEED');
  drawSpeedSign(sCtx, 768, 512, 256, 256, '45', 'CURVE');

  // Bottom row (canvas y=768..1024 -> UV v=0..0.25)
  // Milepost (0..128)
  sCtx.fillStyle = '#0F5132';
  sCtx.fillRect(0, 768, 128, 256);
  sCtx.strokeStyle = '#ffffff';
  sCtx.lineWidth = 6;
  sCtx.strokeRect(8, 776, 112, 240);
  sCtx.fillStyle = '#ffffff';
  sCtx.textAlign = 'center';
  sCtx.font = 'bold 26px sans-serif';
  sCtx.fillText('MILE', 64, 830);
  sCtx.font = 'bold 54px sans-serif';
  sCtx.fillText('42', 64, 910);
  sCtx.fillText('N', 64, 980);

  // Tunnel Clearance (128..512)
  sCtx.fillStyle = '#f5b800';
  sCtx.fillRect(128, 768, 384, 256);
  sCtx.strokeStyle = '#111827';
  sCtx.lineWidth = 10;
  sCtx.strokeRect(138, 778, 364, 236);
  sCtx.fillStyle = '#111827';
  sCtx.font = 'bold 34px sans-serif';
  sCtx.fillText('LOW CLEARANCE', 320, 845);
  sCtx.font = 'bold 82px sans-serif';
  sCtx.fillText('5.2 M', 320, 945);

  // Tunnel Emergency Exit (512..768)
  sCtx.fillStyle = '#ea580c';
  sCtx.fillRect(512, 768, 256, 256);
  sCtx.strokeStyle = '#fff7ed';
  sCtx.lineWidth = 8;
  sCtx.strokeRect(522, 778, 236, 236);
  sCtx.fillStyle = '#ffffff';
  sCtx.font = 'bold 34px sans-serif';
  sCtx.fillText('EMERGENCY', 640, 868);
  sCtx.font = 'bold 52px sans-serif';
  sCtx.fillText('EXIT', 640, 938);

  // Coastal Vista Marker (768..1024)
  sCtx.fillStyle = '#5c3d28';
  sCtx.fillRect(768, 768, 256, 256);
  sCtx.strokeStyle = '#fde68a';
  sCtx.lineWidth = 6;
  sCtx.strokeRect(778, 778, 236, 236);
  sCtx.fillStyle = '#fef3c7';
  sCtx.font = 'bold 28px sans-serif';
  sCtx.fillText('SCENIC', 896, 865);
  sCtx.fillText('OVERLOOK', 896, 912);
  sCtx.font = 'bold 22px sans-serif';
  sCtx.fillText('1/4 MILE', 896, 962);

  const signAtlas = new THREE.CanvasTexture(sc);
  signAtlas.colorSpace = THREE.SRGBColorSpace;
  signAtlas.anisotropy = maxAnisotropy;
  signAtlas.needsUpdate = true;

  // 2. 256x512 Metropolis Skyscraper Facade & Night-Window Mask
  const skC = document.createElement('canvas');
  skC.width = 256;
  skC.height = 512;
  const skCtx = skC.getContext('2d')!;

  const wmC = document.createElement('canvas');
  wmC.width = 256;
  wmC.height = 512;
  const wmCtx = wmC.getContext('2d')!;

  skCtx.fillStyle = '#1e242d';
  skCtx.fillRect(0, 0, 256, 512);
  wmCtx.fillStyle = '#000000';
  wmCtx.fillRect(0, 0, 256, 512);

  const cols = 12;
  const rows = 32;
  const cellW = 256 / cols;
  const cellH = 512 / rows;

  for (let r = 0; r < rows; r++) {
    // Spandrel concrete band between floors
    skCtx.fillStyle = '#2a313c';
    skCtx.fillRect(0, r * cellH, 256, 4);

    for (let c = 0; c < cols; c++) {
      const x0 = c * cellW + 3;
      const y0 = r * cellH + 5;
      const ww = cellW - 6;
      const wh = cellH - 7;

      const hVal = Math.abs(Math.sin(c * 17.3 + r * 43.1) * 43758.5453) % 1;
      const floorHash = Math.abs(Math.sin(r * 19.7) * 9143.2) % 1;

      // Daytime reflective architectural glass tint
      const dayShade = Math.round(36 + hVal * 28);
      skCtx.fillStyle = `rgb(${dayShade}, ${dayShade + 10}, ${dayShade + 22})`;
      skCtx.fillRect(x0, y0, ww, wh);

      // Night window illumination mask (warm office tungsten vs crisp cool LED vs dim blind)
      if (hVal > 0.34 && floorHash > 0.14) {
        const isWarm = hVal < 0.72;
        const bright = 0.55 + ((hVal * 13.7) % 1) * 0.45;
        if (isWarm) {
          wmCtx.fillStyle = `rgb(${Math.round(255 * bright)}, ${Math.round(205 * bright)}, ${Math.round(130 * bright)})`;
        } else {
          wmCtx.fillStyle = `rgb(${Math.round(205 * bright)}, ${Math.round(228 * bright)}, ${Math.round(255 * bright)})`;
        }
        wmCtx.fillRect(x0, y0, ww, wh);
      }
    }
  }

  const skylineMap = new THREE.CanvasTexture(skC);
  skylineMap.wrapS = THREE.RepeatWrapping;
  skylineMap.wrapT = THREE.RepeatWrapping;
  skylineMap.colorSpace = THREE.SRGBColorSpace;
  skylineMap.anisotropy = maxAnisotropy;
  skylineMap.needsUpdate = true;

  const skylineWindowMask = new THREE.CanvasTexture(wmC);
  skylineWindowMask.wrapS = THREE.RepeatWrapping;
  skylineWindowMask.wrapT = THREE.RepeatWrapping;
  skylineWindowMask.colorSpace = THREE.SRGBColorSpace;
  skylineWindowMask.anisotropy = maxAnisotropy;
  skylineWindowMask.needsUpdate = true;

  // 3. 512x256 Neon Urban Billboards
  const nbC = document.createElement('canvas');
  nbC.width = 512;
  nbC.height = 256;
  const nbCtx = nbC.getContext('2d')!;
  const boards = [
    { x: 0, y: 0, bg: '#0c162b', accent: '#38bdf8', title: 'APEX MOTORSPORT', sub: 'GRAND TOURER SERIES' },
    { x: 256, y: 0, bg: '#1b1124', accent: '#f472b6', title: 'PACIFIC HARBOR', sub: 'TERMINAL 04  •  24H CARGO' },
    { x: 0, y: 128, bg: '#1e160c', accent: '#fb923c', title: 'STARLIGHT MOTEL', sub: 'VACANCY  •  NEXT EXIT' },
    { x: 256, y: 128, bg: '#081d18', accent: '#34d399', title: 'KINETIC ENERGY', sub: 'METROPOLITAN GRID' },
  ];
  for (const b of boards) {
    nbCtx.fillStyle = b.bg;
    nbCtx.fillRect(b.x, b.y, 256, 128);
    nbCtx.strokeStyle = b.accent;
    nbCtx.lineWidth = 4;
    nbCtx.strokeRect(b.x + 8, b.y + 8, 240, 112);
    nbCtx.fillStyle = b.accent;
    nbCtx.textAlign = 'center';
    nbCtx.font = 'bold 22px sans-serif';
    nbCtx.fillText(b.title, b.x + 128, b.y + 58);
    nbCtx.fillStyle = '#e2e8f0';
    nbCtx.font = 'bold 13px sans-serif';
    nbCtx.fillText(b.sub, b.x + 128, b.y + 92);
  }
  const neonBillboardTex = new THREE.CanvasTexture(nbC);
  neonBillboardTex.colorSpace = THREE.SRGBColorSpace;
  neonBillboardTex.anisotropy = maxAnisotropy;
  neonBillboardTex.needsUpdate = true;

  // 4. Soft Volumetric Lamp Halo Sprite (128x128)
  const hC = document.createElement('canvas');
  hC.width = 128;
  hC.height = 128;
  const hCtx = hC.getContext('2d')!;
  const hGrad = hCtx.createRadialGradient(64, 64, 2, 64, 64, 62);
  hGrad.addColorStop(0.0, 'rgba(255,255,255,1.0)');
  hGrad.addColorStop(0.18, 'rgba(255,244,225,0.72)');
  hGrad.addColorStop(0.45, 'rgba(255,220,175,0.22)');
  hGrad.addColorStop(0.8, 'rgba(255,200,140,0.04)');
  hGrad.addColorStop(1.0, 'rgba(255,200,140,0.0)');
  hCtx.fillStyle = hGrad;
  hCtx.fillRect(0, 0, 128, 128);
  const haloSprite = new THREE.CanvasTexture(hC);
  haloSprite.colorSpace = THREE.SRGBColorSpace;
  haloSprite.needsUpdate = true;

  // 5. Soft Ground Light Pool Sprite (128x128)
  const pC = document.createElement('canvas');
  pC.width = 128;
  pC.height = 128;
  const pCtx = pC.getContext('2d')!;
  const pGrad = pCtx.createRadialGradient(64, 64, 4, 64, 64, 62);
  pGrad.addColorStop(0.0, 'rgba(255,255,255,0.92)');
  pGrad.addColorStop(0.32, 'rgba(255,248,236,0.52)');
  pGrad.addColorStop(0.68, 'rgba(255,235,210,0.14)');
  pGrad.addColorStop(1.0, 'rgba(255,235,210,0.0)');
  pCtx.fillStyle = pGrad;
  pCtx.fillRect(0, 0, 128, 128);
  const groundPoolSprite = new THREE.CanvasTexture(pC);
  groundPoolSprite.colorSpace = THREE.SRGBColorSpace;
  groundPoolSprite.needsUpdate = true;

  // 6. Tunnel Ceramic Wainscot Tile Albedo (256x256)
  const ttC = document.createElement('canvas');
  ttC.width = 256;
  ttC.height = 256;
  const ttCtx = ttC.getContext('2d')!;
  ttCtx.fillStyle = '#c8ccd2';
  ttCtx.fillRect(0, 0, 256, 256);
  for (let ty = 0; ty < 256; ty += 32) {
    ttCtx.fillStyle = '#646b75';
    ttCtx.fillRect(0, ty, 256, 2);
    const offset = (ty / 32) % 2 === 0 ? 0 : 32;
    for (let tx = offset; tx < 256; tx += 64) {
      ttCtx.fillRect(tx, ty, 2, 32);
    }
  }
  const tunnelTileAlbedo = new THREE.CanvasTexture(ttC);
  tunnelTileAlbedo.wrapS = THREE.RepeatWrapping;
  tunnelTileAlbedo.wrapT = THREE.RepeatWrapping;
  tunnelTileAlbedo.colorSpace = THREE.SRGBColorSpace;
  tunnelTileAlbedo.anisotropy = maxAnisotropy;
  tunnelTileAlbedo.needsUpdate = true;

  const all = [
    signAtlas,
    skylineMap,
    skylineWindowMask,
    neonBillboardTex,
    haloSprite,
    groundPoolSprite,
    tunnelTileAlbedo,
  ];

  return {
    signAtlas,
    skylineMap,
    skylineWindowMask,
    neonBillboardTex,
    haloSprite,
    groundPoolSprite,
    tunnelTileAlbedo,
    dispose: () => {
      for (const t of all) t.dispose();
    },
  };
}
