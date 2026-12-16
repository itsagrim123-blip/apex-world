import * as THREE from 'three';
import type { BiomeId } from '../types/sim';

export const WORLD_BIOME_LENGTH_M = 3500;
export const WORLD_BIOME_BLEND_M = 600;
export const COASTAL_OCEAN_Y = -14.0;

export const BIOME_SEQUENCE: readonly BiomeId[] = [
  'coastal',
  'alpine',
  'metropolis',
  'desert',
];

export interface BiomeWeights {
  coastal: number;
  alpine: number;
  metropolis: number;
  desert: number;
  primaryId: BiomeId;
  secondaryId: BiomeId;
  primaryName: string;
  blendT: number;
  biomeProgress: number;
  oceanFactor: number;
  neonFactor: number;
  curveIntensity: number;
  elevationIntensity: number;
}

export interface WorldRoadSample {
  absZ: number;
  splineS: number;
  pos: THREE.Vector3;
  tangent: THREE.Vector3;
  right: THREE.Vector3;
  normal: THREE.Vector3;
  bankAngleRad: number;
  asphaltWidth: number;
  halfAsphaltWidth: number;
  shoulderWidth: number;
  vergeWidth: number;
  isBridge: boolean;
  isTunnel: boolean;
  bridgeGorgeDepth: number;
  tunnelBlend: number;
}

export interface RoadProximity {
  signedLateral: number;
  absLateral: number;
  outsideAsphaltDist: number;
  outsidePavementDist: number;
  roadY: number;
  bankAngleRad: number;
  closestZ: number;
  roadSample: WorldRoadSample;
}

export interface TerrainSample {
  height: number;
  normal: THREE.Vector3;
  slope: number;
  moisture: number;
  onRoad: boolean;
  outsideAsphaltDist: number;
  roadY: number;
  isBridge: boolean;
  isTunnel: boolean;
}

const BIOME_META: Record<
  BiomeId,
  {
    name: string;
    curveIntensity: number;
    elevationIntensity: number;
    ocean: number;
    neon: number;
  }
> = {
  coastal: {
    name: 'Pacific Coastal Cliffs & Golden Cove',
    curveIntensity: 0.78,
    elevationIntensity: 0.72,
    ocean: 1,
    neon: 0.08,
  },
  alpine: {
    name: 'High Alpine Timberline & Granite Pass',
    curveIntensity: 1.26,
    elevationIntensity: 1.32,
    ocean: 0,
    neon: 0.12,
  },
  metropolis: {
    name: 'Metropolitan Expressway & Harbor',
    curveIntensity: 0.62,
    elevationIntensity: 0.48,
    ocean: 0.2,
    neon: 1.0,
  },
  desert: {
    name: 'Red Rock Canyon & Desert Highway',
    curveIntensity: 0.94,
    elevationIntensity: 0.86,
    ocean: 0,
    neon: 0.15,
  },
};

function clamp01(x: number): number {
  return x < 0 ? 0 : x > 1 ? 1 : x;
}

function cubicHermite(edge0: number, edge1: number, x: number): number {
  const t = clamp01((x - edge0) / (edge1 - edge0));
  return t * t * (3 - 2 * t);
}

// Fast deterministic quintic-interpolated 2D noise (zero allocations, float64 precision)
function hash2i(ix: number, iz: number): number {
  let n = Math.imul(ix, 374761393) + Math.imul(iz, 668265263);
  n = (n ^ (n >>> 13)) | 0;
  n = Math.imul(n, 1274126177);
  return ((n ^ (n >>> 16)) >>> 0) / 4294967295;
}

function valueNoise2D(x: number, z: number): number {
  const ix = Math.floor(x);
  const iz = Math.floor(z);
  const fx = x - ix;
  const fz = z - iz;
  const ux = fx * fx * fx * (fx * (fx * 6 - 15) + 10);
  const uz = fz * fz * fz * (fz * (fz * 6 - 15) + 10);

  const a = hash2i(ix, iz);
  const b = hash2i(ix + 1, iz);
  const c = hash2i(ix, iz + 1);
  const d = hash2i(ix + 1, iz + 1);

  const ab = a + (b - a) * ux;
  const cd = c + (d - c) * ux;
  return ab + (cd - ab) * uz;
}

function fbm4(x: number, z: number): number {
  let sum = 0;
  let amp = 0.52;
  let freq = 1;
  let norm = 0;
  for (let i = 0; i < 4; i++) {
    sum += (valueNoise2D(x * freq, z * freq) * 2 - 1) * amp;
    norm += amp;
    amp *= 0.5;
    freq *= 2.03;
  }
  return sum / norm;
}

function ridgedFbm3(x: number, z: number): number {
  let sum = 0;
  let amp = 0.56;
  let freq = 1;
  let norm = 0;
  for (let i = 0; i < 3; i++) {
    const n = 1 - Math.abs(valueNoise2D(x * freq, z * freq) * 2 - 1);
    sum += n * n * amp;
    norm += amp;
    amp *= 0.5;
    freq *= 2.11;
  }
  return sum / norm;
}

// Module-level zero-allocation scratch objects
const scratchBiomeWeights: BiomeWeights = {
  coastal: 1,
  alpine: 0,
  metropolis: 0,
  desert: 0,
  primaryId: 'coastal',
  secondaryId: 'alpine',
  primaryName: BIOME_META.coastal.name,
  blendT: 0,
  biomeProgress: 0,
  oceanFactor: 1,
  neonFactor: 0.08,
  curveIntensity: BIOME_META.coastal.curveIntensity,
  elevationIntensity: BIOME_META.coastal.elevationIntensity,
};

function createEmptyRoadSample(): WorldRoadSample {
  return {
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
}

const scratchSampleMain = createEmptyRoadSample();
const scratchSampleLeft = createEmptyRoadSample();
const scratchSampleRight = createEmptyRoadSample();
const scratchSampleProx = createEmptyRoadSample();

const scratchProximity: RoadProximity = {
  signedLateral: 0,
  absLateral: 0,
  outsideAsphaltDist: 0,
  outsidePavementDist: 0,
  roadY: 0,
  bankAngleRad: 0,
  closestZ: 0,
  roadSample: scratchSampleProx,
};

const scratchTerrain: TerrainSample = {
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

const tmpWorldUp = new THREE.Vector3(0, 1, 0);
const tmpFlatRight = new THREE.Vector3();

/**
 * Smoothly blends across Coastal -> Alpine -> Metropolis -> Desert every 3,500m
 * over a 600m cubic Hermite transition window.
 */
export function getBiomeBlend(absZ: number, out: BiomeWeights = scratchBiomeWeights): BiomeWeights {
  const dist = Math.max(0, -absZ);
  const idx = Math.floor(dist / WORLD_BIOME_LENGTH_M);
  const localDist = dist - idx * WORLD_BIOME_LENGTH_M;

  const primaryId = BIOME_SEQUENCE[idx % BIOME_SEQUENCE.length];
  const secondaryId = BIOME_SEQUENCE[(idx + 1) % BIOME_SEQUENCE.length];
  const primary = BIOME_META[primaryId];
  const secondary = BIOME_META[secondaryId];

  const blendStart = WORLD_BIOME_LENGTH_M - WORLD_BIOME_BLEND_M;
  const blendT =
    localDist > blendStart ? cubicHermite(blendStart, WORLD_BIOME_LENGTH_M, localDist) : 0;

  out.coastal = 0;
  out.alpine = 0;
  out.metropolis = 0;
  out.desert = 0;
  out[primaryId] += 1 - blendT;
  out[secondaryId] += blendT;

  out.primaryId = blendT > 0.5 ? secondaryId : primaryId;
  out.secondaryId = blendT > 0.5 ? primaryId : secondaryId;
  out.primaryName = BIOME_META[out.primaryId].name;
  out.blendT = blendT;
  out.biomeProgress = localDist / WORLD_BIOME_LENGTH_M;
  out.oceanFactor = primary.ocean * (1 - blendT) + secondary.ocean * blendT;
  out.neonFactor = primary.neon * (1 - blendT) + secondary.neon * blendT;
  out.curveIntensity = primary.curveIntensity * (1 - blendT) + secondary.curveIntensity * blendT;
  out.elevationIntensity =
    primary.elevationIntensity * (1 - blendT) + secondary.elevationIntensity * blendT;

  return out;
}

const featureWeightsTmp: BiomeWeights = { ...scratchBiomeWeights };

function evaluateStructuresAtDist(u: number): {
  isBridge: boolean;
  isTunnel: boolean;
  bridgeGorgeDepth: number;
  tunnelBlend: number;
} {
  if (u < 380) {
    return { isBridge: false, isTunnel: false, bridgeGorgeDepth: 0, tunnelBlend: 0 };
  }

  const w = getBiomeBlend(u > 0 ? -u : 0, featureWeightsTmp);
  const modBridge = u % 1450;
  const modTunnel = (u + 680) % 1750;

  // Canyon/river viaduct bridges every ~1,450m
  const bridgeEligible = w.coastal + w.alpine + w.desert > 0.35;
  const bridgeGorgeDepth = bridgeEligible
    ? cubicHermite(1040, 1110, modBridge) * (1 - cubicHermite(1250, 1320, modBridge))
    : 0;
  const isBridge = bridgeGorgeDepth > 0.35;

  // 340m concrete-lined tunnels inside Alpine Mountain Pass and Metropolis Expressway
  const tunnelAllowed = w.alpine + w.metropolis > 0.45 && !isBridge;
  const tunnelRaw = cubicHermite(1220, 1290, modTunnel) * (1 - cubicHermite(1560, 1630, modTunnel));
  const tunnelBlend = tunnelAllowed ? tunnelRaw : 0;
  const isTunnel = tunnelBlend > 0.35;

  return { isBridge, isTunnel, bridgeGorgeDepth, tunnelBlend };
}

function evalCenterRaw(absZ: number): { x: number; y: number } {
  // Forward coordinate u increases monotonically as player drives toward -Z
  const u = -absZ;
  if (u <= 0) {
    // Seamless flat straight behind origin so spawn camera lookback stays clean
    return { x: 0, y: 0 };
  }

  const w = getBiomeBlend(absZ, scratchBiomeWeights);
  const startRamp = cubicHermite(90, 320, u);
  const curveScale = THREE.MathUtils.lerp(0.84, 1.32, cubicHermite(0.62, 1.28, w.curveIntensity));

  // Analytical C-infinity curve around -Z (max slope |dx/du| ~ 0.72 -> never folds back)
  const x =
    (Math.sin(u * 0.0026) * 84 +
      Math.sin(u * 0.0062 + 1.1) * 32 +
      Math.cos(u * 0.0124 - 0.7) * 9.0) *
    startRamp *
    curveScale;

  // Highway elevation wave lifted across bridges and calmed gently inside tunnels
  const feat = evaluateStructuresAtDist(u);
  const elevScale = 0.56 + 0.64 * cubicHermite(0.45, 1.32, w.elevationIntensity);
  const rawElev =
    (Math.sin(u * 0.0038) * 12.5 +
      Math.cos(u * 0.0089 + 0.8) * 4.8 +
      Math.sin(u * 0.0172) * 1.4) *
    startRamp *
    elevScale;

  const baseCoastalLift = w.coastal * 6.5 * startRamp;
  const bridgeLift = feat.bridgeGorgeDepth * 6.0;
  const tunnelCalm = 1 - feat.tunnelBlend * 0.45;
  const y = rawElev * tunnelCalm + baseCoastalLift + bridgeLift;

  return { x, y };
}

/**
 * Exact O(1) deterministic road centerline sample at absolute Z (`absZ`).
 * Safe across Floating-Origin shifts and zero-allocation when `out` is supplied.
 */
export function getRoadSampleAtZ(absZ: number, out: WorldRoadSample = scratchSampleMain): WorldRoadSample {
  const h = 0.5;
  const c0 = evalCenterRaw(absZ);
  const cPrev = evalCenterRaw(absZ + h); // smaller u (behind)
  const cNext = evalCenterRaw(absZ - h); // larger u (ahead)

  // Tangent points along decreasing absZ (-Z forward)
  const tx = cNext.x - cPrev.x;
  const ty = cNext.y - cPrev.y;
  const tz = -2 * h;
  out.pos.set(c0.x, c0.y, absZ);
  out.tangent.set(tx, ty, tz).normalize();

  // Horizontal curvature approximation from second derivative d^2x/du^2 for realistic banking
  const d2x = cNext.x - 2 * c0.x + cPrev.x;
  const dsStep = Math.hypot(tx * 0.5, tz * 0.5);
  const curvature = d2x / Math.max(0.05, dsStep * dsStep);
  const bankAngleRad = THREE.MathUtils.clamp(-curvature * 5.8, -0.14, 0.14);

  tmpFlatRight.crossVectors(out.tangent, tmpWorldUp);
  if (tmpFlatRight.lengthSq() < 1e-6) tmpFlatRight.set(1, 0, 0);
  else tmpFlatRight.normalize();

  out.right.copy(tmpFlatRight).applyAxisAngle(out.tangent, bankAngleRad).normalize();
  out.normal.crossVectors(out.right, out.tangent).normalize();

  const u = Math.max(0, -absZ);
  const feat = evaluateStructuresAtDist(u);
  const w = getBiomeBlend(absZ, featureWeightsTmp);

  // Smooth transition: 14.0m 4-lane highway (Coastal/Metropolis/Desert) vs 11.0m 2-lane Alpine Pass
  const asphaltWidth = 14.0 - w.alpine * 3.0;
  out.absZ = absZ;
  out.splineS = u;
  out.bankAngleRad = bankAngleRad;
  out.asphaltWidth = asphaltWidth;
  out.halfAsphaltWidth = asphaltWidth * 0.5;
  out.shoulderWidth = 2.2;
  out.vergeWidth = 1.8;
  out.isBridge = feat.isBridge;
  out.isTunnel = feat.isTunnel;
  out.bridgeGorgeDepth = feat.bridgeGorgeDepth;
  out.tunnelBlend = feat.tunnelBlend;

  return out;
}

/**
 * Computes perpendicular signed distance from the nearest point on the curved highway
 * to `(absX, absZ)` in 2 Newton projection iterations (~15 ops, sub-mm accurate).
 */
export function getRoadSignedDistance(
  absX: number,
  absZ: number,
  out: RoadProximity = scratchProximity
): RoadProximity {
  let zGuess = absZ;

  // 2 rapid horizontal Newton projections onto road centerline tangent
  for (let iter = 0; iter < 2; iter++) {
    const sp = getRoadSampleAtZ(zGuess, scratchSampleProx);
    const rx = absX - sp.pos.x;
    const rz = absZ - sp.pos.z;
    const along = rx * sp.tangent.x + rz * sp.tangent.z;
    // Project horizontally along -Z road direction
    const dz = along * sp.tangent.z;
    zGuess += THREE.MathUtils.clamp(dz, -45, 45);
  }

  const sp = getRoadSampleAtZ(zGuess, out.roadSample);
  const rx = absX - sp.pos.x;
  const rz = absZ - sp.pos.z;
  const signedLateral = rx * sp.right.x + rz * sp.right.z;
  const absLateral = Math.abs(signedLateral);

  const halfDrivable = sp.halfAsphaltWidth + sp.shoulderWidth;
  out.signedLateral = signedLateral;
  out.absLateral = absLateral;
  out.outsidePavementDist = absLateral - sp.halfAsphaltWidth;
  out.outsideAsphaltDist = absLateral - halfDrivable;
  out.bankAngleRad = sp.bankAngleRad;
  out.closestZ = zGuess;
  out.roadY = sp.pos.y + signedLateral * sp.right.y;

  return out;
}

function evaluateRawTerrainHeight(absX: number, absZ: number, prox: RoadProximity): number {
  const sp = prox.roadSample;
  const w = getBiomeBlend(absZ, scratchBiomeWeights);

  // Under bridge gorges: carve dramatic canyon valley completely beneath the viaduct deck
  if (sp.bridgeGorgeDepth > 0.02 && prox.absLateral < 95) {
    const bridgeCarveMask = 1 - cubicHermite(18, 92, prox.absLateral);
    const gorgeBottom = sp.pos.y - 18.5 * sp.bridgeGorgeDepth;
    if (prox.outsideAsphaltDist <= 0.5) {
      return gorgeBottom + fbm4(absX * 0.02, absZ * 0.02) * 1.4;
    }
    const sideSlopeY =
      gorgeBottom + cubicHermite(2, 68, prox.absLateral) * (24 * sp.bridgeGorgeDepth);
    if (bridgeCarveMask > 0.99) return sideSlopeY;
  }

  // Inside drivable asphalt + paved shoulder: lock cleanly below pavement to eliminate Z-fighting
  if (prox.outsideAsphaltDist <= 0) {
    return prox.roadY - 0.02;
  }

  const dOut = prox.outsideAsphaltDist;
  // Verge & 0.35m roadside drainage ditch swale (0m..6m off asphalt edge)
  const swaleDip = -0.35 * Math.exp(-Math.pow((dOut - 2.6) / 1.45, 2));
  const swaleMask = 1 - cubicHermite(4.0, 9.0, dOut);

  // Smooth transition ramp from highway corridor out into natural geology
  const nearRamp = cubicHermite(3.5, 42.0, dOut);
  const midRamp = cubicHermite(24.0, 120.0, dOut);
  const farRamp = cubicHermite(85.0, 460.0, dOut);

  // Multi-octave domain-warped FBM & ridged peaks
  const warpX = fbm4(absX * 0.0022 + 4.1, absZ * 0.0022 - 1.7) * 42;
  const warpZ = fbm4(absX * 0.0022 - 2.3, absZ * 0.0022 + 5.8) * 42;
  const wx = absX + warpX;
  const wz = absZ + warpZ;

  const hillNoise = fbm4(wx * 0.0055, wz * 0.0055);
  const detailNoise = fbm4(absX * 0.026, absZ * 0.026);
  const ridge = ridgedFbm3(wx * 0.0038 + 1.9, wz * 0.0038 - 3.1);

  // Biome-weighted macro relief
  // 1. Pacific Coastal: ocean cliff plunge on right side (+X), with an open sandy boat-launch cove at u in [840..1000], sculpted coastal hills left (-X)
  let coastalRel = 0;
  if (w.coastal > 0.001) {
    const coveAccess =
      cubicHermite(840, 880, sp.splineS) * (1 - cubicHermite(960, 1000, sp.splineS));
    const oceanEndLat = 26.0 + coveAccess * 34.0;
    const isRightOcean = cubicHermite(6.5 + coveAccess * 2.5, oceanEndLat, prox.signedLateral);
    const cliffDrop = (COASTAL_OCEAN_Y - 3.5 - prox.roadY) * isRightOcean;
    const beachCove =
      fbm4(absX * 0.011, absZ * 0.011) *
      4.2 *
      (1 - cubicHermite(18, 95, dOut)) *
      (1 - coveAccess * 0.78);
    const inlandHills =
      (1 - isRightOcean) * (nearRamp * (8 + hillNoise * 14) + farRamp * ridge * 58);
    coastalRel = (cliffDrop + beachCove + inlandHills) * w.coastal;
  }

  // 2. Alpine Pass: deep timberline valleys & dramatic ridged alpine granite peaks
  let alpineRel = 0;
  if (w.alpine > 0.001) {
    const roadCutCliff =
      cubicHermite(4.5, 22.0, dOut) *
      (prox.signedLateral < 0 ? 16 : 9) *
      (0.45 + 0.55 * ridge);
    const peaks = midRamp * (hillNoise * 22 + ridge * 64) + farRamp * ridge * 92;
    alpineRel = (roadCutCliff + peaks) * w.alpine;
  }

  // 3. Metropolis Harbor: clean engineered urban embankments & leveled city block pads
  let metroRel = 0;
  if (w.metropolis > 0.001) {
    const urbanBerm = (1 - cubicHermite(18, 55, dOut)) * nearRamp * 4.5;
    const flatBasin = midRamp * (hillNoise * 3.5 - 3.2) + farRamp * ridge * 14;
    metroRel = (urbanBerm + flatBasin) * w.metropolis;
  }

  // 4. Red Rock Desert Canyon: terraced sandstone strata mesas & wide sandy washes
  let desertRel = 0;
  if (w.desert > 0.001) {
    const rawMesa = nearRamp * 12 + midRamp * ridge * 58 + farRamp * ridge * 44;
    // Stratified horizontal mesa steps
    const stepH = 7.5;
    const stepIdx = Math.floor(rawMesa / stepH);
    const stepFrac = rawMesa / stepH - stepIdx;
    const terracedMesa = (stepIdx + cubicHermite(0.18, 0.55, stepFrac)) * stepH;
    const washDip = -3.8 * cubicHermite(12, 48, dOut) * (1 - cubicHermite(52, 110, dOut));
    desertRel = (terracedMesa * (0.45 + 0.55 * cubicHermite(28, 88, dOut)) + washDip) * w.desert;
  }

  // Sculpt tunnel mountain rock flanks cleanly outside tunnel walls
  let tunnelFlankWall = 0;
  if (sp.tunnelBlend > 0.01) {
    const sideWallRamp = cubicHermite(2.2, 16.0, dOut);
    tunnelFlankWall = sp.tunnelBlend * sideWallRamp * (18.0 + ridge * 16.0);
  }

  // Bridge deep gorge side blend
  let bridgeGorgeBias = 0;
  if (sp.bridgeGorgeDepth > 0.01 && prox.absLateral < 105) {
    const gorgeFactor = (1 - cubicHermite(18, 95, prox.absLateral)) * sp.bridgeGorgeDepth;
    bridgeGorgeBias = gorgeFactor * (-18.5 + cubicHermite(14, 65, prox.absLateral) * 20);
  }

  const macroRelief = coastalRel + alpineRel + metroRel + desertRel + detailNoise * nearRamp * 2.2;
  const h =
    prox.roadY +
    swaleDip * swaleMask +
    macroRelief +
    tunnelFlankWall +
    bridgeGorgeBias;

  return h;
}

const proxLeftTmp: RoadProximity = { ...scratchProximity, roadSample: scratchSampleLeft };
const proxRightTmp: RoadProximity = { ...scratchProximity, roadSample: scratchSampleRight };
const proxFwdTmp: RoadProximity = { ...scratchProximity, roadSample: createEmptyRoadSample() };
const proxBackTmp: RoadProximity = { ...scratchProximity, roadSample: createEmptyRoadSample() };

/**
 * Deterministic multi-octave terrain height, surface normal, slope, and moisture query
 * at absolute world coordinates `(absX, absZ)`. Zero allocations when `out` is passed.
 */
export function getTerrainHeight(
  absX: number,
  absZ: number,
  out: TerrainSample = scratchTerrain
): TerrainSample {
  const prox = getRoadSignedDistance(absX, absZ, scratchProximity);
  const w = getBiomeBlend(absZ, featureWeightsTmp);
  const h = evaluateRawTerrainHeight(absX, absZ, prox);

  out.height = h;
  out.onRoad = prox.outsideAsphaltDist <= 0 && !prox.roadSample.isBridge;
  out.outsideAsphaltDist = prox.outsideAsphaltDist;
  out.roadY = prox.roadY;
  out.isBridge = prox.roadSample.isBridge;
  out.isTunnel = prox.roadSample.isTunnel;

  if (out.onRoad) {
    out.normal.copy(prox.roadSample.normal);
    out.slope = 0;
    out.moisture = 0.05;
    return out;
  }

  // Finite-difference surface normal (1.5m step)
  const eps = 1.5;
  const hL = evaluateRawTerrainHeight(absX - eps, absZ, getRoadSignedDistance(absX - eps, absZ, proxLeftTmp));
  const hR = evaluateRawTerrainHeight(absX + eps, absZ, getRoadSignedDistance(absX + eps, absZ, proxRightTmp));
  const hB = evaluateRawTerrainHeight(absX, absZ + eps, getRoadSignedDistance(absX, absZ + eps, proxBackTmp));
  const hF = evaluateRawTerrainHeight(absX, absZ - eps, getRoadSignedDistance(absX, absZ - eps, proxFwdTmp));

  out.normal.set(hL - hR, 2 * eps, hB - hF).normalize();
  out.slope = clamp01(1 - clamp01(out.normal.y));

  // Ecological soil moisture: higher in drainage swales & alpine/coastal valleys, dry on cliffs/desert
  const ditchWet = Math.exp(-Math.pow((prox.outsideAsphaltDist - 2.6) / 3.2, 2)) * 0.42;
  const macroNoise = 0.5 + 0.5 * fbm4(absX * 0.009 + 7.2, absZ * 0.009 - 4.1);
  const baseBioMoist =
    w.coastal * 0.62 + w.alpine * 0.72 + w.metropolis * 0.46 + w.desert * 0.14;
  out.moisture = clamp01(baseBioMoist * 0.75 + macroNoise * 0.35 + ditchWet - out.slope * 0.45);

  return out;
}
