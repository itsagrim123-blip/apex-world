import * as THREE from 'three';
import { WorldEnvironmentState } from './WorldEnvironmentState';
import {
  COASTAL_OCEAN_Y,
  getBiomeBlend,
  getRoadSignedDistance,
  getTerrainHeight,
  type BiomeWeights,
  type RoadProximity,
  type TerrainSample,
  type WorldRoadSample,
} from './WorldQuery';

/**
 * Shared 8-octave directional Gerstner wave spectrum evaluated identically on both
 * CPU (`sampleWaterSurface`) and GPU (`waterShader.glsl.ts`).
 */
export interface GerstnerWaveOctave {
  dirX: number;
  dirZ: number;
  wavelength: number;
  amplitude: number;
  steepness: number;
  speedScale: number;
}

export const GERSTNER_WAVE_OCTAVES: readonly GerstnerWaveOctave[] = [
  // Primary deep Pacific swells
  { dirX: -0.92, dirZ: 0.39, wavelength: 68.0, amplitude: 0.42, steepness: 0.44, speedScale: 1.0 },
  { dirX: -0.76, dirZ: -0.65, wavelength: 44.0, amplitude: 0.28, steepness: 0.42, speedScale: 1.05 },
  // Medium wind-driven chop & cross-swells
  { dirX: -0.98, dirZ: -0.18, wavelength: 26.0, amplitude: 0.16, steepness: 0.4, speedScale: 1.12 },
  { dirX: -0.54, dirZ: 0.84, wavelength: 19.0, amplitude: 0.12, steepness: 0.36, speedScale: 1.15 },
  { dirX: -0.84, dirZ: 0.54, wavelength: 12.5, amplitude: 0.08, steepness: 0.34, speedScale: 1.2 },
  { dirX: 0.32, dirZ: 0.95, wavelength: 8.8, amplitude: 0.055, steepness: 0.3, speedScale: 1.24 },
  // Fine surface chop octaves
  { dirX: -0.68, dirZ: -0.73, wavelength: 5.4, amplitude: 0.032, steepness: 0.26, speedScale: 1.28 },
  { dirX: 0.72, dirZ: -0.69, wavelength: 3.3, amplitude: 0.02, steepness: 0.22, speedScale: 1.32 },
];

export interface WaterSample {
  waterLevel: number;
  waveHeight: number;
  normal: THREE.Vector3;
  flowVelocity: THREE.Vector2;
  depthOverTerrain: number;
  isSubmerged: boolean;
  bodyType: 'none' | 'ocean' | 'river' | 'puddle';
}

function createEmptyWaterSample(): WaterSample {
  return {
    waterLevel: -9999,
    waveHeight: -9999,
    normal: new THREE.Vector3(0, 1, 0),
    flowVelocity: new THREE.Vector2(0, 0),
    depthOverTerrain: 0,
    isSubmerged: false,
    bodyType: 'none',
  };
}

const scratchWaterOut = createEmptyWaterSample();
const scratchRoad: WorldRoadSample = {
  absZ: 0,
  splineS: 0,
  pos: new THREE.Vector3(),
  tangent: new THREE.Vector3(0, 0, -1),
  right: new THREE.Vector3(1, 0, 0),
  normal: new THREE.Vector3(0, 1, 0),
  bankAngleRad: 0,
  asphaltWidth: 14,
  halfAsphaltWidth: 7,
  shoulderWidth: 2.2,
  vergeWidth: 1.8,
  isBridge: false,
  isTunnel: false,
  bridgeGorgeDepth: 0,
  tunnelBlend: 0,
};
const scratchProx: RoadProximity = {
  signedLateral: 0,
  absLateral: 0,
  outsideAsphaltDist: 0,
  outsidePavementDist: 0,
  roadY: 0,
  bankAngleRad: 0,
  closestZ: 0,
  roadSample: scratchRoad,
};
const scratchTerrain: TerrainSample = {
  height: 0,
  normal: new THREE.Vector3(0, 1, 0),
  slope: 0,
  moisture: 0.5,
  onRoad: false,
  outsideAsphaltDist: 0,
  roadY: 0,
  isBridge: false,
  isTunnel: false,
};
const scratchBiome: BiomeWeights = {
  coastal: 1,
  alpine: 0,
  metropolis: 0,
  desert: 0,
  primaryId: 'coastal',
  secondaryId: 'alpine',
  primaryName: 'Golden Coastal Highway',
  blendT: 0,
  biomeProgress: 0,
  oceanFactor: 1,
  neonFactor: 0,
  curveIntensity: 1,
  elevationIntensity: 1,
};

function hash2D(ix: number, iz: number): number {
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
  const ux = fx * fx * (3 - 2 * fx);
  const uz = fz * fz * (3 - 2 * fz);
  const a = hash2D(ix, iz);
  const b = hash2D(ix + 1, iz);
  const c = hash2D(ix, iz + 1);
  const d = hash2D(ix + 1, iz + 1);
  return a + (b - a) * ux + (c - a) * uz + (a - b - c + d) * ux * uz;
}

function fbm3(x: number, z: number): number {
  return (
    valueNoise2D(x, z) * 0.57 +
    valueNoise2D(x * 2.03 + 13.7, z * 2.03 - 9.2) * 0.29 +
    valueNoise2D(x * 4.11 - 5.1, z * 4.11 + 17.3) * 0.14
  );
}

/**
 * Deterministic CPU-side water surface evaluation matching the GPU Gerstner wave
 * spectrum, Coastal Ocean depth, canyon bridge rivers, and rain asphalt puddles.
 * Zero allocations when `out` is supplied.
 */
export function sampleWaterSurface(
  absX: number,
  absZ: number,
  time: number,
  out: WaterSample = scratchWaterOut
): WaterSample {
  const biome = getBiomeBlend(absZ, scratchBiome);
  const prox = getRoadSignedDistance(absX, absZ, scratchProx);
  const sp = prox.roadSample;
  const terrain = getTerrainHeight(absX, absZ, scratchTerrain);
  const env = WorldEnvironmentState.uniforms;
  const wetness = env.uWetness.value;
  const choppiness = env.uWaterChoppiness.value;

  let bodyType: WaterSample['bodyType'] = 'none';
  let waterLevel = -9999;
  let waveScale = 0;
  let flowX = env.uWindDirection.value.x * env.uWindSpeed.value * 0.65;
  let flowZ = env.uWindDirection.value.y * env.uWindSpeed.value * 0.65;

  // 1. Gorge River below highway bridges
  if ((sp.isBridge || sp.bridgeGorgeDepth > 0.25) && prox.absLateral < 145) {
    waterLevel = sp.pos.y - 16.8 * sp.bridgeGorgeDepth;
    if (waterLevel > terrain.height - 0.15) {
      bodyType = 'river';
      waveScale = 0.24 * choppiness;
      flowX = sp.right.x * 2.4;
      flowZ = sp.right.z * 2.4;
    }
  }

  // 2. Coastal Ocean (y = -14.0m along right coastline & seaward basin)
  if (bodyType === 'none' && biome.oceanFactor > 0.04) {
    const seawardOrLow = prox.signedLateral > 4.0 || terrain.height < COASTAL_OCEAN_Y + 3.0;
    if (seawardOrLow) {
      waterLevel = COASTAL_OCEAN_Y;
      bodyType = 'ocean';
      waveScale = choppiness;
    }
  }

  // 3. Standing Highway Rain Puddles & Wet Drainage Ditches
  if (
    bodyType === 'none' &&
    wetness > 0.2 &&
    !sp.isTunnel &&
    (terrain.onRoad || prox.outsideAsphaltDist < 3.6)
  ) {
    const puddlePatch = fbm3(absX * 0.085, absZ * 0.085);
    // Curbside puddles and wheel ruts deepen naturally with rain intensity
    const inWheelRut = Math.exp(-Math.pow((Math.abs(prox.signedLateral) - 2.1) / 0.85, 2));
    const puddleDepth = Math.max(0, (puddlePatch - 0.5 + inWheelRut * 0.14) * wetness * 0.14);
    if (puddleDepth > 0.012) {
      const groundBase = terrain.onRoad ? prox.roadY : terrain.height;
      waterLevel = groundBase + puddleDepth;
      bodyType = 'puddle';
      waveScale = 0.02 * choppiness;
    }
  }

  if (bodyType === 'none') {
    out.waterLevel = -9999;
    out.waveHeight = -9999;
    out.normal.set(0, 1, 0);
    out.flowVelocity.set(0, 0);
    out.depthOverTerrain = 0;
    out.isSubmerged = false;
    out.bodyType = 'none';
    return out;
  }

  // Evaluate 8-octave directional Gerstner surface elevation + analytic normal
  const rawDepth = waterLevel - terrain.height;
  const shoreDamp =
    bodyType === 'puddle'
      ? 0.05
      : THREE.MathUtils.clamp(Math.max(0.08, rawDepth) / 3.2, 0.08, 1.0);

  let dY = 0;
  let gradX = 0;
  let gradZ = 0;
  const TWO_PI = Math.PI * 2;
  const gravity = 9.81;

  for (let i = 0; i < GERSTNER_WAVE_OCTAVES.length; i++) {
    const w = GERSTNER_WAVE_OCTAVES[i];
    const k = TWO_PI / w.wavelength;
    const c = Math.sqrt(gravity / k) * w.speedScale;
    const amp = w.amplitude * waveScale * shoreDamp;
    const q = Math.min(0.65, w.steepness) / Math.max(0.001, k * amp * 4.5);

    const phase = k * (w.dirX * absX + w.dirZ * absZ - c * time);
    const sinP = Math.sin(phase);
    const cosP = Math.cos(phase);

    dY += amp * sinP;
    const wa = k * amp;
    const slopeFac = wa * cosP;
    const horizStretch = 1.0 - Math.min(0.45, q * wa * Math.abs(sinP));
    gradX += (w.dirX * slopeFac) / Math.max(0.4, horizStretch);
    gradZ += (w.dirZ * slopeFac) / Math.max(0.4, horizStretch);
  }

  const waveHeight = waterLevel + dY;
  const depthOverTerrain = waveHeight - terrain.height;

  out.waterLevel = waterLevel;
  out.waveHeight = waveHeight;
  out.normal.set(-gradX, 1.0, -gradZ).normalize();
  out.flowVelocity.set(flowX, flowZ);
  out.depthOverTerrain = depthOverTerrain;
  out.isSubmerged = depthOverTerrain > 0.015;
  out.bodyType = bodyType;
  return out;
}

/**
 * Deterministic overhead volumetric cloud optical shadow density (`0..1`) projected along `uSunDirection`.
 * Evaluates in O(1) microsecond time so terrain, road, water, and directional sun intensity receive
 * coherent wind-advected moving cloud shadows synchronized with Floating-Origin `uWorldOffset`.
 */
export function sampleCloudCoverage(
  absX: number,
  absZ: number,
  time: number,
  sunDir?: THREE.Vector3
): number {
  const env = WorldEnvironmentState.uniforms;
  const coverage = env.uCloudCoverage.value;
  if (coverage <= 0.03) return 0;

  const sDir = sunDir ?? env.uSunDirection.value;
  const midAlt = 0.5 * (env.uCloudAltitudeMin.value + env.uCloudAltitudeMax.value);
  const windX = env.uWindDirection.value.x;
  const windZ = env.uWindDirection.value.y;
  const windSpeed = env.uWindSpeed.value;

  // Ray-project from ground position along sun direction up to average cloud deck altitude
  const invSunY = 1.0 / Math.max(0.18, Math.abs(sDir.y));
  const hitX = absX + sDir.x * invSunY * midAlt;
  const hitZ = absZ + sDir.z * invSunY * midAlt;

  // Advect by wind velocity + slow convective boil modulation
  const advect = time * (22.0 + windSpeed * 42.0);
  const sampleX = (hitX - windX * advect) * 0.00052;
  const sampleZ = (hitZ - windZ * advect) * 0.00052;

  const weatherMap = fbm3(sampleX, sampleZ);
  const anvilCell = fbm3(sampleX * 2.15 + time * 0.012, sampleZ * 2.15 - time * 0.009);
  const rawCloud = weatherMap * 0.72 + anvilCell * 0.28;

  const threshold = 1.0 - THREE.MathUtils.clamp(coverage, 0.05, 0.96) * 0.88;
  const density = THREE.MathUtils.smoothstep(rawCloud, threshold - 0.14, threshold + 0.22);
  return THREE.MathUtils.clamp(density * env.uCloudDensity.value, 0, 1);
}
