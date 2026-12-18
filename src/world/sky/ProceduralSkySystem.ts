import * as THREE from 'three';
import { LOOK_SPEC, normalizeMaterialTextureSpaces } from '../../core/PerfAndLookSpec';
import { tuneCarShadowLight } from '../../engine/car/CarMeshFixer';
import type { TimeOfDayPreset } from '../../types/sim';
import { WorldEnvironmentState } from '../WorldEnvironmentState';
import type { BiomeWeights } from '../WorldQuery';

export interface AtmosphereState {
  preset: TimeOfDayPreset;
  sunDir: THREE.Vector3;
  sunColor: THREE.Color;
  sunIntensity: number;
  skyZenithColor: THREE.Color;
  skyHorizonColor: THREE.Color;
  fogColor: THREE.Color;
  fogDensity: number;
  nightFactor: number;
  hemiSky: THREE.Color;
  hemiGround: THREE.Color;
  hemiIntensity: number;
  exposureTarget: number;
  cloudCoverage: number;
  starOpacity: number;
}

interface SkyPresetSpec {
  elevationDeg: number;
  azimuthDeg: number;
  sunColor: string;
  sunIntensity: number;
  skyZenithColor: string;
  skyHorizonColor: string;
  fogColor: string;
  fogDensity: number;
  nightFactor: number;
  hemiSky: string;
  hemiGround: string;
  hemiIntensity: number;
  exposureTarget: number;
  cloudCoverage: number;
  mieStrength: number;
  starOpacity: number;
}

const SKY_PRESETS: Record<TimeOfDayPreset, SkyPresetSpec> = {
  golden_hour: {
    elevationDeg: LOOK_SPEC.goldenHour.sunElevationDeg,
    azimuthDeg: 146,
    sunColor: LOOK_SPEC.goldenHour.sunColorHex,
    sunIntensity: LOOK_SPEC.goldenHour.sunIntensity,
    skyZenithColor: LOOK_SPEC.goldenHour.skyZenithHex,
    skyHorizonColor: LOOK_SPEC.goldenHour.skyHorizonHex,
    fogColor: LOOK_SPEC.goldenHour.fogColorHex,
    fogDensity: LOOK_SPEC.goldenHour.fogDensity,
    nightFactor: 0.05,
    hemiSky: LOOK_SPEC.goldenHour.hemiSkyHex,
    hemiGround: LOOK_SPEC.goldenHour.hemiGroundHex,
    hemiIntensity: LOOK_SPEC.goldenHour.hemiIntensity,
    exposureTarget: LOOK_SPEC.postProcessing.toneMappingExposure,
    cloudCoverage: 0.44,
    mieStrength: 0.86,
    starOpacity: 0.0,
  },
  high_noon: {
    elevationDeg: 62.0,
    azimuthDeg: 162,
    sunColor: '#FFFDF8',
    sunIntensity: 2.85,
    skyZenithColor: '#1A4B8C',
    skyHorizonColor: '#A8D0F0',
    fogColor: '#B9D6EE',
    fogDensity: 0.00088,
    nightFactor: 0.0,
    hemiSky: '#A3CEF1',
    hemiGround: '#4A453F',
    hemiIntensity: 0.72,
    exposureTarget: 0.49,
    cloudCoverage: 0.36,
    mieStrength: 0.68,
    starOpacity: 0.0,
  },
  retro_sunset: {
    elevationDeg: 3.0,
    azimuthDeg: 154,
    sunColor: '#F2A65A',
    sunIntensity: 2.25,
    skyZenithColor: '#2B1F4A',
    skyHorizonColor: '#E05A47',
    fogColor: '#E07951',
    fogDensity: 0.00155,
    nightFactor: 0.42,
    hemiSky: '#6F5092',
    hemiGround: '#201829',
    hemiIntensity: 0.64,
    exposureTarget: 0.62,
    cloudCoverage: 0.5,
    mieStrength: 1.35,
    starOpacity: 0.45,
  },
  overcast_mist: {
    elevationDeg: 32.0,
    azimuthDeg: 158,
    sunColor: '#CFD8E3',
    sunIntensity: 1.4,
    skyZenithColor: '#5D6C7A',
    skyHorizonColor: '#7C8B99',
    fogColor: '#7C8B99',
    fogDensity: 0.00235,
    nightFactor: 0.15,
    hemiSky: '#7C8B99',
    hemiGround: '#323842',
    hemiIntensity: 0.86,
    exposureTarget: 0.58,
    cloudCoverage: 0.84,
    mieStrength: 0.42,
    starOpacity: 0.0,
  },
  deep_dusk: {
    elevationDeg: 1.4,
    azimuthDeg: 152,
    sunColor: '#FF6F42',
    sunIntensity: 1.85,
    skyZenithColor: '#111834',
    skyHorizonColor: '#694769',
    fogColor: '#5D4768',
    fogDensity: 0.00178,
    nightFactor: 0.54,
    hemiSky: '#6B5E96',
    hemiGround: '#1D1A26',
    hemiIntensity: 0.65,
    exposureTarget: 0.69,
    cloudCoverage: 0.42,
    mieStrength: 1.15,
    starOpacity: 0.62,
  },
  midnight_neon: {
    elevationDeg: -6.0,
    azimuthDeg: 170,
    sunColor: '#7CA7FF',
    sunIntensity: 0.82,
    skyZenithColor: '#050914',
    skyHorizonColor: '#13203E',
    fogColor: '#0B1120',
    fogDensity: 0.00205,
    nightFactor: 1.0,
    hemiSky: '#23345F',
    hemiGround: '#0D111A',
    hemiIntensity: 0.56,
    exposureTarget: 0.86,
    cloudCoverage: 0.32,
    mieStrength: 0.25,
    starOpacity: 1.0,
  },
};

const tmpBiomeHorizonTint = new THREE.Color();
const tmpRainSkyZenith = new THREE.Color('#475569');
const tmpRainSkyHorizon = new THREE.Color('#64748B');
const tmpRainSun = new THREE.Color('#9AB0C9');
const tmpRainFog = new THREE.Color('#647488');
const tmpNightRainFog = new THREE.Color('#0D1424');
const tmpDesertDust = new THREE.Color('#D68A5C');
const tmpAlpineMist = new THREE.Color('#8BA4BC');
const tmpCoastalMist = new THREE.Color('#DFB08A');
const tmpMetroGlow = new THREE.Color('#1B2A4E');
const tmpRetroSecondary = new THREE.Color('#F2A65A');
const tmpDesertGround = new THREE.Color('#9E472A');

function createEmptyAtmosphereState(): AtmosphereState {
  return {
    preset: 'golden_hour',
    sunDir: new THREE.Vector3(0.4, 0.24, -0.88).normalize(),
    sunColor: new THREE.Color(LOOK_SPEC.goldenHour.sunColorHex),
    sunIntensity: LOOK_SPEC.goldenHour.sunIntensity,
    skyZenithColor: new THREE.Color(LOOK_SPEC.goldenHour.skyZenithHex),
    skyHorizonColor: new THREE.Color(LOOK_SPEC.goldenHour.skyHorizonHex),
    fogColor: new THREE.Color(LOOK_SPEC.goldenHour.fogColorHex),
    fogDensity: LOOK_SPEC.goldenHour.fogDensity,
    nightFactor: 0.05,
    hemiSky: new THREE.Color(LOOK_SPEC.goldenHour.hemiSkyHex),
    hemiGround: new THREE.Color(LOOK_SPEC.goldenHour.hemiGroundHex),
    hemiIntensity: LOOK_SPEC.goldenHour.hemiIntensity,
    exposureTarget: LOOK_SPEC.postProcessing.toneMappingExposure,
    cloudCoverage: 0.44,
    starOpacity: 0.0,
  };
}

const sharedAtmosphereOut = createEmptyAtmosphereState();

/**
 * Computes physically grounded solar vector, sky gradients, exponential fog, hemisphere fill,
 * and target exposure across TimeOfDayPreset, rain factor, and active BiomeWeights.
 */
export function computeAtmosphereState(
  preset: TimeOfDayPreset,
  rainFactor: number,
  biomeWeights: BiomeWeights,
  out: AtmosphereState = sharedAtmosphereOut
): AtmosphereState {
  const spec = SKY_PRESETS[preset];
  const rain = THREE.MathUtils.clamp(rainFactor, 0, 1);

  out.preset = preset;
  const phi = THREE.MathUtils.degToRad(90 - spec.elevationDeg);
  const theta = THREE.MathUtils.degToRad(spec.azimuthDeg);
  out.sunDir.setFromSphericalCoords(1, phi, theta).normalize();

  out.sunColor.set(spec.sunColor);
  out.skyZenithColor.set(spec.skyZenithColor);
  out.skyHorizonColor.set(spec.skyHorizonColor);
  out.fogColor.set(spec.fogColor);
  out.hemiSky.set(spec.hemiSky);
  out.hemiGround.set(spec.hemiGround);

  // Subtle biome atmospheric influence while keeping time-of-day identity dominant
  const dayWeight = 1.0 - THREE.MathUtils.clamp(spec.nightFactor, 0, 1);
  if (preset === 'retro_sunset') {
    out.skyHorizonColor.lerp(tmpRetroSecondary, 0.28);
  }

  tmpBiomeHorizonTint.copy(out.skyHorizonColor);
  if (biomeWeights.desert > 0.01) {
    tmpBiomeHorizonTint.lerp(tmpDesertDust, biomeWeights.desert * 0.3 * dayWeight);
  }
  if (biomeWeights.alpine > 0.01) {
    tmpBiomeHorizonTint.lerp(tmpAlpineMist, biomeWeights.alpine * 0.25 * dayWeight);
  }
  if (biomeWeights.coastal > 0.01) {
    tmpBiomeHorizonTint.lerp(tmpCoastalMist, biomeWeights.coastal * 0.18 * dayWeight);
  }
  if (biomeWeights.metropolis > 0.01) {
    tmpBiomeHorizonTint.lerp(tmpMetroGlow, biomeWeights.metropolis * 0.35 * spec.nightFactor);
  }

  out.skyHorizonColor.lerp(tmpBiomeHorizonTint, 0.65);
  out.fogColor.lerp(out.skyHorizonColor, 0.14);

  // Rain attenuation & storm overcast shift
  if (rain > 0.001) {
    out.sunColor.lerp(tmpRainSun, rain * 0.55);
    out.skyZenithColor.lerp(tmpRainSkyZenith, rain * 0.68 * (1 - spec.nightFactor * 0.75));
    out.skyHorizonColor.lerp(tmpRainSkyHorizon, rain * 0.7 * (1 - spec.nightFactor * 0.75));
    out.hemiSky.lerp(tmpRainSkyHorizon, rain * 0.5);
    const stormFog = spec.nightFactor > 0.65 ? tmpNightRainFog : tmpRainFog;
    out.fogColor.lerp(stormFog, rain * 0.58);
  }

  out.sunIntensity = spec.sunIntensity * (1 - rain * 0.62);
  out.hemiIntensity = spec.hemiIntensity * (1 - rain * 0.22);
  out.fogDensity = spec.fogDensity * (1 + rain * 0.92);
  out.nightFactor = THREE.MathUtils.clamp(spec.nightFactor + rain * 0.18, 0, 1);
  out.exposureTarget = spec.exposureTarget + rain * 0.06;
  out.cloudCoverage = THREE.MathUtils.clamp(spec.cloudCoverage + rain * 0.44, 0, 0.96);
  out.starOpacity = spec.starOpacity * (1 - rain * 0.92);

  return out;
}

const SKY_VERTEX_SHADER = /* glsl */ `
  varying vec3 vRayDir;

  void main() {
    vRayDir = normalize(position);
    vec4 mvPos = modelViewMatrix * vec4(position, 1.0);
    gl_Position = projectionMatrix * mvPos;
  }
`;

const SKY_FRAGMENT_SHADER = /* glsl */ `
  uniform float uTime;
  uniform vec3 uWorldOffset;
  uniform vec2 uWindDirection;
  uniform float uWindSpeed;
  uniform vec3 uSunDirection;
  uniform vec3 uSunColor;
  uniform vec3 uSkyZenithColor;
  uniform vec3 uSkyHorizonColor;
  uniform vec3 uFogColor;
  uniform float uNightFactor;

  uniform vec3 uMoonDirection;
  uniform vec3 uMoonCoronaColor;
  uniform vec3 uCloudShadowDay;
  uniform vec3 uCloudShadowDusk;
  uniform vec3 uCloudSilverColor;
  uniform float uCloudCoverage;
  uniform float uMieStrength;
  uniform float uRainFactor;
  uniform float uStarOpacity;
  uniform float uDisableFlatClouds;

  varying vec3 vRayDir;

  const float PI = 3.14159265359;

  float hash12(vec2 p) {
    vec3 p3 = fract(vec3(p.xyx) * 0.1031);
    p3 += dot(p3, p3.yzx + 33.33);
    return fract((p3.x + p3.y) * p3.z);
  }

  vec3 hash33(vec3 p) {
    p = fract(p * vec3(0.1031, 0.1030, 0.0973));
    p += dot(p, p.yxz + 33.33);
    return fract((p.xxy + p.yxx) * p.zyx);
  }

  float noise2D(vec2 p) {
    vec2 i = floor(p);
    vec2 f = fract(p);
    vec2 u = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);
    float a = hash12(i);
    float b = hash12(i + vec2(1.0, 0.0));
    float c = hash12(i + vec2(0.0, 1.0));
    float d = hash12(i + vec2(1.0, 1.0));
    return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
  }

  float fbm5(vec2 p) {
    float v = 0.0;
    float a = 0.5;
    mat2 rot = mat2(0.8, 0.6, -0.6, 0.8);
    for (int i = 0; i < 5; i++) {
      v += a * noise2D(p);
      p = rot * p * 2.04 + vec2(17.1, 31.7);
      a *= 0.5;
    }
    return v;
  }

  float fbm3(vec2 p) {
    float v = 0.0;
    float a = 0.52;
    mat2 rot = mat2(0.8, -0.6, 0.6, 0.8);
    for (int i = 0; i < 3; i++) {
      v += a * noise2D(p);
      p = rot * p * 2.1 + vec2(9.3, 13.7);
      a *= 0.5;
    }
    return v;
  }

  float henyeyGreenstein(float cosTheta, float g) {
    float g2 = g * g;
    return (1.0 - g2) / (4.0 * PI * pow(max(0.001, 1.0 + g2 - 2.0 * g * cosTheta), 1.5));
  }

  // Curved atmospheric shell intersection for smooth horizon perspective
  vec2 projectCloudShell(vec3 dir, float shellHeightM) {
    float R = 520000.0;
    float sinY = max(dir.y, 0.0);
    float dist = sqrt(R * R * sinY * sinY + 2.0 * R * shellHeightM + shellHeightM * shellHeightM) - R * sinY;
    return dir.xz * dist;
  }

  // Procedural 3D spherical twinkling starfield
  vec3 evalStarfield(vec3 dir, float starVis) {
    if (starVis <= 0.002 || dir.y < 0.01) return vec3(0.0);

    vec3 totalStars = vec3(0.0);
    float horizonMask = smoothstep(0.01, 0.24, dir.y);

    // Layer 1: Bright 1st & 2nd magnitude stars
    vec3 grid1 = dir * 185.0;
    vec3 cell1 = floor(grid1);
    vec3 f1 = fract(grid1) - 0.5;
    vec3 rnd1 = hash33(cell1);
    if (rnd1.x > 0.942) {
      vec3 off = (rnd1 - 0.5) * 0.45;
      float d = length(f1 - off);
      float spark = smoothstep(0.14, 0.012, d);
      float twinkle = 0.72 + 0.28 * sin(uTime * (2.1 + rnd1.y * 4.5) + rnd1.z * 62.83);
      float mag = mix(0.65, 2.8, pow((rnd1.x - 0.942) / 0.058, 1.6));
      vec3 starHue = mix(vec3(1.0, 0.84, 0.68), vec3(0.72, 0.86, 1.0), rnd1.y);
      totalStars += starHue * spark * twinkle * mag;
    }

    // Layer 2: Dense faint Milky-Way field stars
    vec3 grid2 = dir * 390.0;
    vec3 cell2 = floor(grid2);
    vec3 f2 = fract(grid2) - 0.5;
    vec3 rnd2 = hash33(cell2 + 41.7);
    if (rnd2.x > 0.915) {
      vec3 off = (rnd2 - 0.5) * 0.4;
      float d = length(f2 - off);
      float spark = smoothstep(0.16, 0.015, d);
      float twinkle = 0.8 + 0.2 * sin(uTime * (1.7 + rnd2.z * 3.8) + rnd2.y * 45.0);
      totalStars += vec3(0.84, 0.9, 1.0) * spark * twinkle * 0.72;
    }

    return totalStars * starVis * horizonMask;
  }

  void main() {
    vec3 dir = normalize(vRayDir);
    vec3 sunDir = normalize(uSunDirection);
    float cosTheta = dot(dir, sunDir);

    // 1. Rayleigh + Atmospheric Vertical Sky Gradient
    float up = clamp(dir.y, 0.0, 1.0);
    float opticalDepth = 1.0 / (up + 0.13);
    float horizonMix = clamp(1.0 - exp(-opticalDepth * 0.28), 0.0, 1.0);
    float rayleighPhase = 0.75 * (1.0 + cosTheta * cosTheta);

    vec3 skyCol = mix(uSkyZenithColor, uSkyHorizonColor, pow(horizonMix, 1.35));
    skyCol *= mix(0.92, 1.08, clamp(rayleighPhase * 0.65, 0.0, 1.0));

    // Subtle below-horizon ground bounce transition
    float subHorizon = smoothstep(0.02, -0.18, dir.y);
    skyCol = mix(skyCol, uFogColor * 0.72, subHorizon * 0.85);

    // 2. Mie Forward Scattering Glow & Dual-Falloff Solar Corona + Limb-Darkened Sun Disc
    float sunAboveHorizon = smoothstep(-0.06, 0.05, sunDir.y);
    float dayVis = (1.0 - uNightFactor * 0.85) * sunAboveHorizon;
    float clearSunVis = (1.0 - uRainFactor * 0.72) * smoothstep(-0.04, 0.03, dir.y);

    float hgBroad = henyeyGreenstein(cosTheta, 0.64);
    float hgTight = henyeyGreenstein(cosTheta, 0.92);
    vec3 mieGlow = uSunColor * (hgBroad * 0.34 + hgTight * 0.11) * uMieStrength * dayVis;
    skyCol += mieGlow * (1.0 - uRainFactor * 0.55);

    float sunDist = length(dir - sunDir);
    float sunRadius = 0.021;
    if (sunDist < sunRadius && dayVis > 0.01) {
      float rNorm = sunDist / sunRadius;
      float mu = sqrt(max(0.0, 1.0 - rNorm * rNorm));
      float limbDarkening = mix(0.38, 1.0, pow(mu, 0.45));
      float edgeAA = smoothstep(sunRadius, sunRadius * 0.86, sunDist);
      skyCol += uSunColor * (16.5 * limbDarkening * edgeAA * clearSunVis * sunAboveHorizon);
    }
    // Dual-falloff Mie solar corona
    float corona = exp(-sunDist * 32.0) * 1.45 + exp(-sunDist * 7.2) * 0.28;
    skyCol += uSunColor * corona * clearSunVis * dayVis;

    // 3. Stars & Procedural Moon (visible at uNightFactor > 0.3)
    float nightThreshold = smoothstep(0.28, 0.58, uNightFactor);
    float starMask = max(uStarOpacity, nightThreshold) * smoothstep(0.28, 0.42, uNightFactor);

    vec3 starsCol = evalStarfield(dir, starMask * (1.0 - uRainFactor * 0.85));

    vec3 moonDir = normalize(uMoonDirection);
    float moonDist = length(dir - moonDir);
    float moonRadius = 0.024;
    vec3 moonContrib = vec3(0.0);
    if (nightThreshold > 0.005 && dir.y > -0.04) {
      float moonHorizonFade = smoothstep(-0.02, 0.08, dir.y) * nightThreshold * (1.0 - uRainFactor * 0.75);
      // Cool silver corona (#B8D4F5)
      float moonCorona = exp(-moonDist * 22.0) * 0.52 + exp(-moonDist * 4.8) * 0.14;
      moonContrib += uMoonCoronaColor * moonCorona * moonHorizonFade;

      if (moonDist < moonRadius) {
        vec3 moonRight = normalize(cross(vec3(0.0, 1.0, 0.0), moonDir));
        vec3 moonUp = normalize(cross(moonDir, moonRight));
        vec3 delta = dir - moonDir;
        vec2 mUV = vec2(dot(delta, moonRight), dot(delta, moonUp)) / moonRadius;
        float r2 = dot(mUV, mUV);
        if (r2 <= 1.0) {
          float nz = sqrt(max(0.0, 1.0 - r2));
          vec3 mNormal = normalize(moonRight * mUV.x + moonUp * mUV.y + moonDir * nz);

          // Procedural lunar mare & bright highlands
          float mareNoise = fbm3(mUV * 2.6 + vec2(3.1, 1.7));
          float detailCraters = fbm3(mUV * 8.5 - vec2(1.4, 5.2));
          float mareMask = smoothstep(0.42, 0.62, mareNoise);
          vec3 highlands = mix(vec3(0.76, 0.82, 0.90), vec3(0.92, 0.95, 1.0), detailCraters);
          vec3 maria = vec3(0.36, 0.41, 0.49);
          vec3 lunarAlbedo = mix(highlands, maria, mareMask * 0.72);

          // Subtle waxing gibbous phase lighting
          vec3 moonLightDir = normalize(vec3(0.58, 0.35, -0.73));
          float nDotL = smoothstep(-0.18, 0.72, dot(mNormal, moonLightDir));
          float edgeSoft = smoothstep(1.0, 0.88, sqrt(r2));
          moonContrib = mix(
            moonContrib,
            lunarAlbedo * uMoonCoronaColor * (0.18 + 1.85 * nDotL),
            edgeSoft * moonHorizonFade
          );
        }
      }
    }

    // 4. Two-Strata Domain-Warped FBM Clouds (High Cirrus + Lower Billowy Cumulus)
    float totalCloudAlpha = 0.0;
    vec3 cloudAccumColor = vec3(0.0);

    if (uDisableFlatClouds < 0.5 && dir.y > 0.004) {
      vec2 worldCamXZ = cameraPosition.xz + uWorldOffset.xz;
      vec2 windScroll = uWindDirection * uTime * (0.016 + uWindSpeed * 0.028);
      float horizonFade = smoothstep(0.004, 0.14, dir.y);

      // Stratum A: High Cirrus (~4,200m)
      vec2 cirrusHit = projectCloudShell(dir, 4200.0);
      vec2 cirrusUV = (cirrusHit + worldCamXZ * 0.35) * 0.00018 + windScroll * 0.45;
      vec2 cWarp = vec2(fbm3(cirrusUV * 1.4), fbm3(cirrusUV * 1.4 + vec2(5.2, 1.3)));
      float cirrusRaw = fbm3(vec2(cirrusUV.x * 2.1, cirrusUV.y * 0.85) + cWarp * 0.9);
      float cirrusDensity = smoothstep(0.56 - uCloudCoverage * 0.16, 0.86, cirrusRaw) * 0.46 * horizonFade;

      vec3 cirrusLit = mix(uSkyHorizonColor, uSunColor, 0.48) * (1.0 - uNightFactor * 0.75);
      cirrusLit += uMoonCoronaColor * 0.16 * nightThreshold;
      cloudAccumColor += cirrusLit * cirrusDensity;
      totalCloudAlpha = cirrusDensity;

      // Stratum B: Lower Billowy Cumulus (~1,350m) with domain warping & directional self-shadowing
      vec2 cumHit = projectCloudShell(dir, 1350.0);
      vec2 cumUV = (cumHit + worldCamXZ * 0.85) * 0.00052 + windScroll;
      vec2 qWarp = vec2(fbm3(cumUV * 0.85), fbm3(cumUV * 0.85 + vec2(4.7, 8.9)));
      float cumBase = fbm5(cumUV + qWarp * 1.15);

      float coverThresh = mix(0.68, 0.28, clamp(uCloudCoverage, 0.0, 1.0));
      float cumDensity = smoothstep(coverThresh, coverThresh + 0.32, cumBase);
      float cumAlpha = clamp(cumDensity * 0.94 * horizonFade, 0.0, 0.96);

      if (cumAlpha > 0.003) {
        // Directional Cloud Self-Shadowing toward uSunDirection
        vec2 sunStepUV = cumUV + normalize(sunDir.xz + vec2(0.0001)) * 0.11;
        float sunSampleBase = fbm5(sunStepUV + qWarp * 1.15);
        float sunOcc = smoothstep(coverThresh, coverThresh + 0.34, sunSampleBase);
        float lightTrans = clamp(1.0 - sunOcc * 0.82, 0.12, 1.0);
        // Brighter tops vs darker undersides
        float topBias = clamp(cumBase * 1.15 - sunOcc * 0.5, 0.0, 1.0);

        // Henyey-Greenstein silver/gold lining on sun-facing thin edges
        float hgCloud = henyeyGreenstein(cosTheta, 0.74);
        float thinEdge = (1.0 - cumDensity * 0.65) * smoothstep(0.05, 0.5, cumDensity);
        vec3 silverGoldLining = mix(uCloudSilverColor, uSunColor, 0.35) * hgCloud * (0.45 + 1.45 * thinEdge) * (1.0 - uNightFactor * 0.78);

        // Under-cloud shadow tones (#6E88AC day/slate, #2D1B36 dusk/sunset)
        float duskMix = smoothstep(0.15, 0.65, uNightFactor) * (1.0 - smoothstep(0.65, 1.0, uNightFactor));
        vec3 shadowTone = mix(uCloudShadowDay, uCloudShadowDusk, duskMix);
        shadowTone = mix(shadowTone, uSkyZenithColor * 0.55, smoothstep(0.65, 1.0, uNightFactor));
        shadowTone *= mix(1.0, 0.42, uNightFactor);

        vec3 litTone = mix(uSkyHorizonColor * 0.85, uCloudSilverColor * 1.06, 0.58) * (1.0 - uNightFactor * 0.82);
        litTone += uMoonCoronaColor * (0.28 * nightThreshold);

        vec3 cumColor = mix(shadowTone, litTone, clamp(lightTrans * 0.7 + topBias * 0.35, 0.0, 1.0));
        cumColor += silverGoldLining;

        // Horizon mist integration
        cumColor = mix(uFogColor, cumColor, smoothstep(0.004, 0.18, dir.y));

        // Composite cumulus over cirrus
        cloudAccumColor = mix(cloudAccumColor, cumColor, cumAlpha);
        totalCloudAlpha = clamp(totalCloudAlpha * (1.0 - cumAlpha) + cumAlpha, 0.0, 1.0);
      }
    }

    // Mask stars & moon smoothly by cloud opacity
    float skyTransmission = 1.0 - clamp(totalCloudAlpha * 1.18, 0.0, 1.0);
    vec3 finalSky = skyCol + (starsCol + moonContrib) * skyTransmission;
    finalSky = mix(finalSky, cloudAccumColor, totalCloudAlpha);

    // Horizon aerial fog blend
    float horizonFog = smoothstep(0.09, -0.05, dir.y);
    finalSky = mix(finalSky, uFogColor, horizonFog * 0.68);

    gl_FragColor = vec4(max(finalSky, vec3(0.0)), 1.0);
    #include <tonemapping_fragment>
    #include <colorspace_fragment>
  }
`;

export class ProceduralSkySystem {
  public readonly container = new THREE.Group();
  public readonly skyMesh: THREE.Mesh<THREE.SphereGeometry, THREE.ShaderMaterial>;
  public readonly sunLight: THREE.DirectionalLight;
  public readonly hemiLight: THREE.HemisphereLight;
  public readonly fog = new THREE.FogExp2(
    LOOK_SPEC.goldenHour.fogColorHex,
    LOOK_SPEC.goldenHour.fogDensity
  );

  private readonly skyGeo: THREE.SphereGeometry;
  private readonly skyMat: THREE.ShaderMaterial;

  // Lightweight isolated PMREM IBL scene
  private pmrem: THREE.PMREMGenerator | null = null;
  private readonly iblScene: THREE.Scene;
  private readonly iblGeo: THREE.SphereGeometry;
  private readonly iblMat: THREE.ShaderMaterial;
  private readonly iblDome: THREE.Mesh;
  private readonly iblGroundGeo: THREE.CircleGeometry;
  private readonly iblGroundMat: THREE.MeshBasicMaterial;
  private readonly iblGround: THREE.Mesh;
  private envRenderTarget: THREE.WebGLRenderTarget | null = null;

  private probeCooldown = 0;
  private lastProbeKey = '';
  private shadowFrustumHalf: number = LOOK_SPEC.shadows.frustumHalfM;
  private useExternalEnvProbe = false;

  private readonly tmpSnapTarget = new THREE.Vector3();
  private readonly tmpLightDir = new THREE.Vector3();
  private readonly tmpBiomeGround = new THREE.Color();

  constructor(
    private readonly renderer?: THREE.WebGLRenderer,
    private readonly scene?: THREE.Scene
  ) {
    this.container.name = 'ProceduralSkySystem';

    // 1. Atmospheric Sky Dome (radius = 4500m, follows camera XZ every frame, never culled)
    this.skyGeo = new THREE.SphereGeometry(4500, 48, 32);
    this.skyMat = new THREE.ShaderMaterial({
      side: THREE.BackSide,
      depthWrite: false,
      fog: false,
      uniforms: {
        uTime: WorldEnvironmentState.uniforms.uTime,
        uWorldOffset: WorldEnvironmentState.uniforms.uWorldOffset,
        uWindDirection: WorldEnvironmentState.uniforms.uWindDirection,
        uWindSpeed: WorldEnvironmentState.uniforms.uWindSpeed,
        uSunDirection: WorldEnvironmentState.uniforms.uSunDirection,
        uSunColor: WorldEnvironmentState.uniforms.uSunColor,
        uSkyZenithColor: WorldEnvironmentState.uniforms.uSkyZenithColor,
        uSkyHorizonColor: WorldEnvironmentState.uniforms.uSkyHorizonColor,
        uFogColor: WorldEnvironmentState.uniforms.uFogColor,
        uNightFactor: WorldEnvironmentState.uniforms.uNightFactor,
        uMoonDirection: { value: new THREE.Vector3(-0.32, 0.38, -0.87).normalize() },
        uMoonCoronaColor: { value: new THREE.Color('#B8D4F5') },
        uCloudShadowDay: { value: new THREE.Color(LOOK_SPEC.goldenHour.cloudUnderColorHex) },
        uCloudShadowDusk: { value: new THREE.Color('#2D1B36') },
        uCloudSilverColor: { value: new THREE.Color(LOOK_SPEC.goldenHour.cloudSilverColorHex) },
        uCloudCoverage: { value: 0.44 },
        uMieStrength: { value: 0.86 },
        uRainFactor: { value: 0.0 },
        uStarOpacity: { value: 0.0 },
        uDisableFlatClouds: { value: 1.0 },
      },
      vertexShader: SKY_VERTEX_SHADER,
      fragmentShader: SKY_FRAGMENT_SHADER,
    });

    this.skyMesh = new THREE.Mesh(this.skyGeo, this.skyMat);
    this.skyMesh.frustumCulled = false;
    this.skyMesh.renderOrder = -10;
    this.container.add(this.skyMesh);

    // 2. Directional sun/moon key light + Hemisphere sky/ground bounce
    this.sunLight = new THREE.DirectionalLight(
      LOOK_SPEC.goldenHour.sunColorHex,
      LOOK_SPEC.goldenHour.sunIntensity
    );
    this.sunLight.castShadow = true;
    this.sunLight.shadow.mapSize.set(
      LOOK_SPEC.shadows.mapSizeDesktop,
      LOOK_SPEC.shadows.mapSizeDesktop
    );
    this.sunLight.shadow.camera.near = LOOK_SPEC.shadows.near;
    this.sunLight.shadow.camera.far = LOOK_SPEC.shadows.far;
    this.sunLight.shadow.camera.left = -this.shadowFrustumHalf;
    this.sunLight.shadow.camera.right = this.shadowFrustumHalf;
    this.sunLight.shadow.camera.top = this.shadowFrustumHalf;
    this.sunLight.shadow.camera.bottom = -this.shadowFrustumHalf;
    this.sunLight.shadow.radius = 2.0;
    tuneCarShadowLight(this.sunLight);
    this.sunLight.shadow.bias = LOOK_SPEC.shadows.bias;
    this.sunLight.shadow.normalBias = LOOK_SPEC.shadows.normalBias;
    this.container.add(this.sunLight);
    this.container.add(this.sunLight.target);

    this.hemiLight = new THREE.HemisphereLight(
      LOOK_SPEC.goldenHour.hemiSkyHex,
      LOOK_SPEC.goldenHour.hemiGroundHex,
      LOOK_SPEC.goldenHour.hemiIntensity
    );
    this.container.add(this.hemiLight);

    // 3. Lightweight Isolated PMREM IBL Scene (reusing live sky shader at 1,000m radius)
    this.iblScene = new THREE.Scene();
    this.iblGeo = new THREE.SphereGeometry(1000, 24, 16);
    this.iblMat = new THREE.ShaderMaterial({
      side: THREE.BackSide,
      depthWrite: false,
      fog: false,
      uniforms: {
        uTime: this.skyMat.uniforms.uTime,
        uWorldOffset: this.skyMat.uniforms.uWorldOffset,
        uWindDirection: this.skyMat.uniforms.uWindDirection,
        uWindSpeed: this.skyMat.uniforms.uWindSpeed,
        uSunDirection: this.skyMat.uniforms.uSunDirection,
        uSunColor: this.skyMat.uniforms.uSunColor,
        uSkyZenithColor: this.skyMat.uniforms.uSkyZenithColor,
        uSkyHorizonColor: this.skyMat.uniforms.uSkyHorizonColor,
        uFogColor: this.skyMat.uniforms.uFogColor,
        uNightFactor: this.skyMat.uniforms.uNightFactor,
        uMoonDirection: this.skyMat.uniforms.uMoonDirection,
        uMoonCoronaColor: this.skyMat.uniforms.uMoonCoronaColor,
        uCloudShadowDay: this.skyMat.uniforms.uCloudShadowDay,
        uCloudShadowDusk: this.skyMat.uniforms.uCloudShadowDusk,
        uCloudSilverColor: this.skyMat.uniforms.uCloudSilverColor,
        uCloudCoverage: this.skyMat.uniforms.uCloudCoverage,
        uMieStrength: this.skyMat.uniforms.uMieStrength,
        uRainFactor: this.skyMat.uniforms.uRainFactor,
        uStarOpacity: this.skyMat.uniforms.uStarOpacity,
        uDisableFlatClouds: { value: 0.0 },
      },
      vertexShader: SKY_VERTEX_SHADER,
      fragmentShader: SKY_FRAGMENT_SHADER,
    });
    this.iblDome = new THREE.Mesh(this.iblGeo, this.iblMat);
    this.iblScene.add(this.iblDome);

    this.iblGroundGeo = new THREE.CircleGeometry(960, 24);
    this.iblGroundGeo.rotateX(-Math.PI / 2);
    this.iblGroundMat = new THREE.MeshBasicMaterial({ color: LOOK_SPEC.goldenHour.hemiGroundHex });
    normalizeMaterialTextureSpaces(this.skyMat);
    normalizeMaterialTextureSpaces(this.iblMat);
    normalizeMaterialTextureSpaces(this.iblGroundMat);
    this.iblGround = new THREE.Mesh(this.iblGroundGeo, this.iblGroundMat);
    this.iblGround.position.y = -4;
    this.iblScene.add(this.iblGround);

    if (this.scene) {
      this.scene.fog = this.fog;
    }
  }

  public setExternalEnvironmentProbe(external: boolean, disableFlatSkyClouds = true): void {
    this.useExternalEnvProbe = external;
    this.skyMat.uniforms.uDisableFlatClouds.value = disableFlatSkyClouds ? 1.0 : 0.0;
  }

  public getEnvironmentProbeScene(): THREE.Scene {
    return this.iblScene;
  }

  public getEnvironmentTexture(): THREE.Texture | null {
    return this.envRenderTarget?.texture ?? null;
  }

  public setShadowQuality(mapSize: number, frustumHalf: number): void {
    const clampedMapSize = THREE.MathUtils.clamp(
      mapSize,
      LOOK_SPEC.shadows.mapSizeMobile,
      LOOK_SPEC.shadows.mapSizeDesktop
    );
    this.shadowFrustumHalf = frustumHalf;
    if (this.sunLight.shadow.mapSize.x !== clampedMapSize) {
      this.sunLight.shadow.mapSize.set(clampedMapSize, clampedMapSize);
      this.sunLight.shadow.map?.dispose();
      this.sunLight.shadow.map = null;
    }
    this.sunLight.shadow.bias = LOOK_SPEC.shadows.bias;
    this.sunLight.shadow.normalBias = LOOK_SPEC.shadows.normalBias;
    const cam = this.sunLight.shadow.camera;
    cam.near = LOOK_SPEC.shadows.near;
    cam.far = LOOK_SPEC.shadows.far;
    cam.left = -frustumHalf;
    cam.right = frustumHalf;
    cam.top = frustumHalf;
    cam.bottom = -frustumHalf;
    cam.updateProjectionMatrix();
  }

  public update(
    dt: number,
    cameraPos: THREE.Vector3,
    preset: TimeOfDayPreset,
    rainFactor: number,
    biomeWeights: BiomeWeights,
    inTunnel = false
  ): AtmosphereState {
    const state = computeAtmosphereState(preset, rainFactor, biomeWeights, sharedAtmosphereOut);
    const rain = THREE.MathUtils.clamp(rainFactor, 0, 1);

    // Follow camera XZ every frame so horizon & stars stay seamlessly centered
    this.skyMesh.position.set(cameraPos.x, 0, cameraPos.z);

    // Update sky-specific shader controls
    const spec = SKY_PRESETS[preset];
    this.skyMat.uniforms.uCloudCoverage.value = state.cloudCoverage;
    this.skyMat.uniforms.uMieStrength.value = spec.mieStrength;
    this.skyMat.uniforms.uRainFactor.value = rain;
    this.skyMat.uniforms.uStarOpacity.value = state.starOpacity;

    // Update scene lights & fog
    const tunnelAtten = inTunnel ? 0.08 : 1.0;
    this.sunLight.color.copy(state.sunColor);
    this.sunLight.intensity = state.sunIntensity * tunnelAtten;

    if (spec.elevationDeg < 2) {
      this.tmpLightDir
        .set(state.sunDir.x, Math.max(0.32, Math.abs(state.sunDir.y) + 0.3), state.sunDir.z)
        .normalize();
    } else {
      this.tmpLightDir.copy(state.sunDir);
    }

    const unitsPerTexel = (this.shadowFrustumHalf * 2) / Math.max(1, this.sunLight.shadow.mapSize.x);
    const snapX = Math.round(cameraPos.x / unitsPerTexel) * unitsPerTexel;
    const snapZ = Math.round(cameraPos.z / unitsPerTexel) * unitsPerTexel;
    this.tmpSnapTarget.set(snapX, cameraPos.y, snapZ);
    this.sunLight.target.position.copy(this.tmpSnapTarget);
    this.sunLight.position.copy(this.tmpSnapTarget).addScaledVector(this.tmpLightDir, 120);

    // Biome-tinted ground hemisphere bounce
    this.tmpBiomeGround
      .set('#4A5D36')
      .multiplyScalar(biomeWeights.coastal * 0.4 + biomeWeights.alpine * 0.5)
      .lerp(tmpDesertGround, biomeWeights.desert * 0.65);
    this.hemiLight.color.copy(state.hemiSky);
    this.hemiLight.groundColor.copy(state.hemiGround).lerp(this.tmpBiomeGround, 0.25);
    this.hemiLight.intensity = state.hemiIntensity * (inTunnel ? 0.28 : 1.0);

    this.fog.color.copy(state.fogColor);
    this.fog.density = state.fogDensity * (inTunnel ? 1.55 : 1.0);

    this.iblGroundMat.color
      .copy(this.hemiLight.groundColor)
      .multiplyScalar(0.45 * (1 - state.nightFactor * 0.5));

    if (!this.useExternalEnvProbe) {
      // Track preset/weather change to trigger PMREM probe update
      this.probeCooldown = Math.max(0, this.probeCooldown - Math.max(0, dt));
      const probeKey = `${preset}|${Math.round(rain * 5)}|${biomeWeights.primaryId}`;
      if (this.renderer && (probeKey !== this.lastProbeKey || this.envRenderTarget === null)) {
        if (this.probeCooldown <= 0 || this.envRenderTarget === null) {
          this.lastProbeKey = probeKey;
          this.updateEnvironmentProbe(this.renderer, true);
        }
      } else if (this.renderer && this.probeCooldown <= 0) {
        this.updateEnvironmentProbe(this.renderer, false);
      }
    } else {
      // Update 360 IBL ground/sky intensity cleanly while external CloudEnvironmentProbe owns capture
      if (this.scene) {
        const night = WorldEnvironmentState.uniforms.uNightFactor.value;
        const r = this.skyMat.uniforms.uRainFactor.value as number;
        this.scene.environmentIntensity = THREE.MathUtils.lerp(
          1.15,
          0.72,
          r * 0.45 + night * 0.35
        );
      }
    }

    return state;
  }

  /**
   * Throttled PMREMGenerator environment probe updater (rebuilds at most every 0.5s
   * unless `force === true`, disposing previous WebGLRenderTarget cleanly).
   */
  public updateEnvironmentProbe(
    renderer: THREE.WebGLRenderer,
    force = false
  ): THREE.Texture | null {
    if (!force && this.probeCooldown > 0 && this.envRenderTarget) {
      return this.envRenderTarget.texture;
    }

    if (!this.pmrem) {
      this.pmrem = new THREE.PMREMGenerator(renderer);
      this.pmrem.compileEquirectangularShader();
    }

    const prevRT = this.envRenderTarget;
    this.envRenderTarget = this.pmrem.fromScene(this.iblScene, 0.014, 0.1, 2500);
    this.probeCooldown = 0.5;

    if (this.scene) {
      this.scene.environment = this.envRenderTarget.texture;
      const night = WorldEnvironmentState.uniforms.uNightFactor.value;
      const rain = this.skyMat.uniforms.uRainFactor.value as number;
      this.scene.environmentIntensity = THREE.MathUtils.lerp(
        1.15,
        0.72,
        rain * 0.45 + night * 0.35
      );
    }

    if (prevRT) {
      prevRT.dispose();
    }

    return this.envRenderTarget.texture;
  }

  public onOriginShift(_shift: THREE.Vector3): void {
    // Sky dome tracks camera XZ every frame & cloud shader reads cameraPosition.xz + uWorldOffset.xz
  }

  public dispose(): void {
    this.container.removeFromParent();
    this.envRenderTarget?.dispose();
    this.envRenderTarget = null;
    this.pmrem?.dispose();
    this.pmrem = null;

    this.skyGeo.dispose();
    this.skyMat.dispose();
    this.iblGeo.dispose();
    this.iblMat.dispose();
    this.iblGroundGeo.dispose();
    this.iblGroundMat.dispose();
  }
}
