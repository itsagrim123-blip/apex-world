import { GERSTNER_WAVE_OCTAVES } from '../AtmosphereHydroContract';

const GERSTNER_EVAL_BLOCK = GERSTNER_WAVE_OCTAVES.map((w, idx) => {
  const k = (Math.PI * 2) / w.wavelength;
  const c = Math.sqrt(9.81 / k) * w.speedScale;
  return `  evalGerstnerOctave(absXZ, ${w.dirX.toFixed(4)}, ${w.dirZ.toFixed(4)}, ${k.toFixed(6)}, ${w.amplitude.toFixed(5)}, ${w.steepness.toFixed(4)}, ${c.toFixed(5)}, ${w.wavelength.toFixed(2)}, waveScale, shoreDamp, shoalFactor, estSpacing, horX, dY, horZ, tx, tz); // octave ${idx}`;
}).join('\n');

export const PHYSICAL_WATER_VERTEX_SHADER = /* glsl */ `
  uniform float uTime;
  uniform vec3 uWorldOffset;
  uniform float uWaterChoppiness;
  uniform vec3 uPlayerPosition;
  uniform sampler2D uInteractiveWaveTex;
  uniform float uWaveScale;
  uniform float uIsRiver;
  uniform float uIsPuddle;

  attribute float aTerrainDelta; // terrainY - waterY (negative = submerged depth, positive = above waterline)
  attribute vec4 aWaterMeta;     // ocean/river: (slope, presence, onRoadClip, radialNorm) | puddle: (roadNx, tunnelVis, signedLat, roadNz)

  varying vec3 vLocalWorldPos;
  varying float vTerrainDelta;
  varying vec4 vWaterMeta;
  varying vec3 vGerstnerNormal;
  varying vec3 vGerstnerTangent;
  varying vec3 vGerstnerBitangent;
  varying float vCrestFold;
  varying float vWaveDy;
  varying float vSwashRunup;
  varying float vViewDist;

  void evalGerstnerOctave(
    in vec2 absXZ,
    in float dirX,
    in float dirZ,
    in float k,
    in float baseAmp,
    in float baseSteep,
    in float c,
    in float wavelength,
    in float waveScale,
    in float shoreDamp,
    in float shoalFactor,
    in float estSpacing,
    inout float horX,
    inout float dY,
    inout float horZ,
    inout vec3 tx,
    inout vec3 tz
  ) {
    // Smooth Nyquist anti-aliasing LOD fade at far mesh distances
    float nyquistFade = (uIsRiver > 0.5)
      ? 1.0
      : smoothstep(estSpacing * 0.72, estSpacing * 1.85, wavelength);

    // Shoreline shoaling: boost steepness and slightly peak amplitude in 0.05m..1.8m shallows
    float shoalAmpBoost = 1.0 + shoalFactor * 0.26;
    float amp = baseAmp * waveScale * shoreDamp * shoalAmpBoost * nyquistFade;
    if (amp <= 0.0001) return;

    float chopMix = mix(0.42, 1.16, clamp(uWaterChoppiness, 0.0, 1.35));
    float shoalSteep = shoalFactor * (0.28 + 0.36 * baseSteep);
    float effSteep = min(0.92, baseSteep * chopMix + shoalSteep) * shoreDamp * nyquistFade;
    float q = effSteep / max(0.0006, k * amp * 4.35);

    // Keep phase argument wrapped modulo 2*PI for float32 trig stability
    float rawPhase = k * (dirX * absXZ.x + dirZ * absXZ.y - c * uTime);
    float phase = mod(rawPhase, 6.28318530718);
    float sinP = sin(phase);
    float cosP = cos(phase);

    horX += q * amp * dirX * cosP;
    horZ += q * amp * dirZ * cosP;
    dY += amp * sinP;

    float wa = k * amp;
    float qwaSin = q * wa * sinP;
    float waCos = wa * cosP;

    tx += vec3(-qwaSin * dirX * dirX, dirX * waCos, -qwaSin * dirX * dirZ);
    tz += vec3(-qwaSin * dirX * dirZ, dirZ * waCos, -qwaSin * dirZ * dirZ);
  }

  void main() {
    vec4 baseWorld = modelMatrix * vec4(position, 1.0);
    vec2 localXZ = baseWorld.xz;
    vec2 absXZ = localXZ + uWorldOffset.xz;

    // Sample interactive wake heightfield (64m x 64m centered on local uPlayerPosition.xz)
    vec2 wakeUV = (localXZ - uPlayerPosition.xz) / 64.0 + 0.5;
    float wakeInBounds =
      step(0.002, wakeUV.x) * step(wakeUV.x, 0.998) *
      step(0.002, wakeUV.y) * step(wakeUV.y, 0.998);
    vec2 wakeEdge = min(wakeUV, 1.0 - wakeUV);
    float wakeFade = smoothstep(0.0, 0.085, min(wakeEdge.x, wakeEdge.y)) * wakeInBounds;
    vec2 clampedWakeUV = clamp(wakeUV, 0.0, 1.0);

    float wakeH = texture2D(uInteractiveWaveTex, clampedWakeUV).r * wakeFade;
    float wakeEps = 1.0 / 128.0;
    float wL = texture2D(uInteractiveWaveTex, clamp(clampedWakeUV - vec2(wakeEps, 0.0), 0.0, 1.0)).r;
    float wR = texture2D(uInteractiveWaveTex, clamp(clampedWakeUV + vec2(wakeEps, 0.0), 0.0, 1.0)).r;
    float wB = texture2D(uInteractiveWaveTex, clamp(clampedWakeUV - vec2(0.0, wakeEps), 0.0, 1.0)).r;
    float wF = texture2D(uInteractiveWaveTex, clamp(clampedWakeUV + vec2(0.0, wakeEps), 0.0, 1.0)).r;
    vec2 wakeGrad = vec2(wR - wL, wF - wB) * wakeFade;

    vec3 dispPos = position;
    vec3 tx = vec3(1.0, 0.0, 0.0);
    vec3 tz = vec3(0.0, 0.0, 1.0);
    float crestFold = 0.0;
    float dY = 0.0;
    float swashRunup = 0.0;

    if (uIsPuddle > 0.5) {
      // Highway puddle sheet: follow banked road normal, lift strictly upward on tire wake crests
      vec3 roadN = normalize(vec3(aWaterMeta.x, 1.0, aWaterMeta.w));
      vec3 roadT = normalize(cross(roadN, vec3(0.0, 0.0, 1.0)));
      vec3 roadB = normalize(cross(roadT, roadN));
      tx = roadT;
      tz = roadB;
      float puddleWakeDisp = clamp(wakeH * 0.36, -0.003, 0.14);
      dispPos.y += puddleWakeDisp;
      dY = puddleWakeDisp;
    } else {
      float rawDepth = max(0.0, -aTerrainDelta);
      float shoreDamp = smoothstep(-0.18, 2.2, -aTerrainDelta);
      // Shoreline shoaling concentrated across 0.05m..1.8m water column depth
      float shoalFactor = (uIsRiver > 0.5)
        ? 0.0
        : smoothstep(0.04, 0.52, rawDepth) * (1.0 - smoothstep(1.05, 1.9, rawDepth));

      float rNorm = clamp(aWaterMeta.w, 0.0, 1.0);
      float estSpacing = 2400.0 * (0.032 + 0.28 * rNorm + 2.65 * pow(max(1e-4, rNorm), 2.2)) * (1.0 / 80.0);
      float waveScale = uWaveScale * uWaterChoppiness;

      float horX = 0.0;
      float horZ = 0.0;
${GERSTNER_EVAL_BLOCK}

      // Add interactive wake displacement & slope into displaced ocean/river surface
      float wakeDisp = wakeH * smoothstep(-0.08, 0.45, -aTerrainDelta);
      dY += wakeDisp;
      tx.y += wakeGrad.x * 0.65 * shoreDamp;
      tz.y += wakeGrad.y * 0.65 * shoreDamp;

      dispPos.x += horX;
      dispPos.y += dY;
      dispPos.z += horZ;

      // Rhythmic coastal swash run-up sheet on gentle sandy beaches
      float swashPhase = uTime * 1.35 - absXZ.x * 0.028 + absXZ.y * 0.014 + sin(absXZ.y * 0.045) * 1.75;
      float swashWave = 0.5 + 0.5 * sin(swashPhase);
      swashRunup = mix(0.06, 0.72, pow(max(1e-4, swashWave), 1.35));

      if (uIsRiver < 0.5) {
        float beachSlopeMask = 1.0 - smoothstep(0.22, 0.40, aWaterMeta.x);
        float swashZone = (1.0 - smoothstep(0.75, 0.96, aTerrainDelta)) *
                          smoothstep(-0.35, -0.02, aTerrainDelta) *
                          beachSlopeMask *
                          smoothstep(0.02, 0.15, aWaterMeta.y);
        float targetSwashY = position.y + aTerrainDelta + mix(0.036, 0.018, smoothstep(swashRunup - 0.12, swashRunup + 0.14, aTerrainDelta));
        dispPos.y = mix(dispPos.y, max(dispPos.y, targetSwashY), swashZone);
      }

      float jacobian = tx.x * tz.z - tx.z * tz.x;
      crestFold = clamp(1.0 - jacobian, 0.0, 1.5);
    }

    vec3 analyticN = normalize(cross(tz, tx));
    if (analyticN.y < 0.14) {
      analyticN = normalize(vec3(analyticN.x, 0.14, analyticN.z));
    }

    vec4 wp = modelMatrix * vec4(dispPos, 1.0);
    vLocalWorldPos = wp.xyz;
    vTerrainDelta = aTerrainDelta;
    vWaterMeta = aWaterMeta;
    vGerstnerNormal = analyticN;
    vGerstnerTangent = normalize(tx);
    vGerstnerBitangent = normalize(tz);
    vCrestFold = crestFold;
    vWaveDy = dY;
    vSwashRunup = swashRunup;

    vec4 mvPos = viewMatrix * wp;
    vViewDist = length(mvPos.xyz);
    gl_Position = projectionMatrix * mvPos;
  }
`;

export const PHYSICAL_WATER_FRAGMENT_SHADER = /* glsl */ `
  uniform float uTime;
  uniform vec3 uWorldOffset;
  uniform vec2 uWindDirection;
  uniform float uWindSpeed;
  uniform vec3 uPlayerPosition;
  uniform vec3 uSunDirection;
  uniform vec3 uSunColor;
  uniform vec3 uSkyZenithColor;
  uniform vec3 uSkyHorizonColor;
  uniform vec3 uFogColor;
  uniform float uFogDensity;
  uniform float uNightFactor;
  uniform float uWetness;
  uniform float uCloudCoverage;
  uniform float uCloudDensity;
  uniform float uCloudAltitudeMin;
  uniform float uCloudAltitudeMax;
  uniform float uWaterChoppiness;
  uniform float uWaterClarity;
  uniform sampler2D uInteractiveWaveTex;
  uniform sampler2D uCapillaryNormalA;
  uniform sampler2D uCapillaryNormalB;
  uniform sampler2D uSurfFoamMap;
  uniform sampler2D uCausticsMap;
  uniform float uWaterOpacity;
  uniform float uIsRiver;
  uniform float uIsPuddle;
  uniform vec2 uFlowDir;
  uniform vec3 uCloudUnderColor;
  uniform vec3 uCloudSilverColor;

  varying vec3 vLocalWorldPos;
  varying float vTerrainDelta;
  varying vec4 vWaterMeta;
  varying vec3 vGerstnerNormal;
  varying vec3 vGerstnerTangent;
  varying vec3 vGerstnerBitangent;
  varying float vCrestFold;
  varying float vWaveDy;
  varying float vSwashRunup;
  varying float vViewDist;

  float wHash12(vec2 p) {
    vec3 p3 = fract(vec3(p.xyx) * 0.1031);
    p3 += dot(p3, p3.yzx + 33.33);
    return fract((p3.x + p3.y) * p3.z);
  }

  vec2 wHash22(vec2 p) {
    vec3 p3 = fract(vec3(p.xyx) * vec3(0.1031, 0.1030, 0.0973));
    p3 += dot(p3, p3.yzx + 33.33);
    return fract((p3.xx + p3.yz) * p3.zy);
  }

  float wValueNoise(vec2 p) {
    vec2 i = floor(p);
    vec2 f = fract(p);
    vec2 u = f * f * (3.0 - 2.0 * f);
    return mix(
      mix(wHash12(i), wHash12(i + vec2(1.0, 0.0)), u.x),
      mix(wHash12(i + vec2(0.0, 1.0)), wHash12(i + vec2(1.0, 1.0)), u.x),
      u.y
    );
  }

  float wFbm3(vec2 p) {
    return wValueNoise(p) * 0.57 +
           wValueNoise(p * 2.03 + vec2(13.7, -9.2)) * 0.29 +
           wValueNoise(p * 4.11 + vec2(-5.1, 17.3)) * 0.14;
  }

  vec3 srgbLin(vec3 c) {
    return pow(max(c, vec3(1e-5)), vec3(2.2));
  }

  // Exact Floating-Origin invariant tiled UV preserving hardware mipmap derivatives
  vec2 evalTiledUV(vec2 localXZ, vec2 worldOffXZ, float freq, vec2 scroll) {
    return localXZ * freq + mod(worldOffXZ * freq, 1.0) - mod(scroll, 1.0);
  }

  // Exact GLSL mirror of AtmosphereHydroContract.ts sampleCloudCoverage()
  float sampleCloudCoverageGLSL(vec2 absXZ, vec3 sunDir) {
    if (uCloudCoverage <= 0.03) return 0.0;
    float midAlt = 0.5 * (uCloudAltitudeMin + uCloudAltitudeMax);
    vec2 windDir = normalize(uWindDirection + vec2(1e-5, 0.0));
    float invSunY = 1.0 / max(0.18, abs(sunDir.y));
    vec2 hitXZ = absXZ + sunDir.xz * invSunY * midAlt;
    float advect = uTime * (22.0 + uWindSpeed * 42.0);
    vec2 sampleXZ = (hitXZ - windDir * advect) * 0.00052;

    float weatherMap = wFbm3(sampleXZ);
    float anvilCell = wFbm3(sampleXZ * 2.15 + vec2(uTime * 0.012, -uTime * 0.009));
    float rawCloud = weatherMap * 0.72 + anvilCell * 0.28;

    float threshold = 1.0 - clamp(uCloudCoverage, 0.05, 0.96) * 0.88;
    float density = smoothstep(threshold - 0.14, threshold + 0.22, rawCloud);
    return clamp(density * uCloudDensity, 0.0, 1.0);
  }

  // Reflected overhead cloud density along reflection ray R
  float sampleReflectedCloud(vec2 absXZ, vec3 reflDir) {
    if (uCloudCoverage <= 0.03 || reflDir.y <= 0.015) return 0.0;
    float midAlt = 0.5 * (uCloudAltitudeMin + uCloudAltitudeMax);
    vec2 windDir = normalize(uWindDirection + vec2(1e-5, 0.0));
    float invRY = 1.0 / max(0.08, reflDir.y);
    vec2 hitXZ = absXZ + reflDir.xz * min(invRY * midAlt, 16000.0);
    float advect = uTime * (22.0 + uWindSpeed * 42.0);
    vec2 sampleXZ = (hitXZ - windDir * advect) * 0.00052;

    float weatherMap = wFbm3(sampleXZ);
    float anvilCell = wFbm3(sampleXZ * 2.15 + vec2(uTime * 0.012, -uTime * 0.009));
    float rawCloud = weatherMap * 0.72 + anvilCell * 0.28;

    float threshold = 1.0 - clamp(uCloudCoverage, 0.05, 0.96) * 0.88;
    float density = smoothstep(threshold - 0.14, threshold + 0.22, rawCloud);
    return clamp(density * uCloudDensity, 0.0, 1.0) * smoothstep(0.015, 0.14, reflDir.y);
  }

  vec2 raindropRippleGradient(vec2 coords, float timeSec) {
    vec2 cell = floor(coords);
    vec2 local = fract(coords);
    vec2 grad = vec2(0.0);
    for (int j = -1; j <= 1; j++) {
      for (int i = -1; i <= 1; i++) {
        vec2 nb = vec2(float(i), float(j));
        vec2 rnd = wHash22(cell + nb);
        float t = fract(timeSec * 1.55 + rnd.x * 6.73);
        vec2 center = nb + 0.22 + 0.56 * rnd - local;
        float d = length(center);
        float ring = d - t * 0.72;
        float env = (1.0 - t) * exp(-ring * ring * 64.0) * smoothstep(0.74, 0.12, d);
        float wave = cos(ring * 30.0) * env;
        grad += (center / (d + 0.001)) * wave;
      }
    }
    return grad;
  }

  float evalGgxSpecular(vec3 N, vec3 V, vec3 L, float roughness) {
    vec3 H = normalize(L + V);
    float ndoth = max(0.0, dot(N, H));
    float ndotl = max(0.0, dot(N, L));
    float a = max(0.02, roughness);
    float a2 = a * a;
    float denom = ndoth * ndoth * (a2 - 1.0) + 1.0;
    float D = a2 / max(0.0001, 3.14159265 * denom * denom);
    return D * ndotl;
  }

  vec3 evalSkyCloudReflection(vec3 R, vec3 L, vec2 absXZ, float sunAtten) {
    float reflY = clamp(R.y, 0.0, 1.0);
    float opticalDepth = 1.0 / (reflY + 0.13);
    float horizonMix = clamp(1.0 - exp(-opticalDepth * 0.28), 0.0, 1.0);
    vec3 skyReflect = mix(uSkyZenithColor, uSkyHorizonColor, pow(horizonMix, 1.35));

    // Solar / lunar forward Mie scatter + crisp horizon sun-path shimmer
    float rDotL = max(0.0, dot(R, L));
    float sunDayVis = sunAtten * (1.0 - uNightFactor * 0.72);
    skyReflect += uSunColor * (pow(max(1e-4, rDotL), 16.0) * 0.28 + pow(max(1e-4, rDotL), 180.0) * 1.15) * sunDayVis;

    // Reflected volumetric-style clouds calibrated to cool undersides & golden silver lining
    float reflCloud = sampleReflectedCloud(absXZ, R);
    vec3 cloudUnderside = mix(uCloudUnderColor, uSkyZenithColor * 0.65, 0.25) * mix(1.0, 0.30, uNightFactor);
    vec3 cloudLitEdge = mix(uCloudSilverColor, uSunColor * 1.05, 0.40) * mix(1.0, 0.26, uNightFactor);
    vec3 cloudReflColor = mix(cloudUnderside, cloudLitEdge, 0.38 + 0.52 * rDotL);
    skyReflect = mix(skyReflect, cloudReflColor, reflCloud * 0.74);

    // Grazing coastal / horizon bounce below R.y = 0
    vec3 coastBounce = mix(uSkyHorizonColor * 0.34, uSkyZenithColor * 0.32, 0.55) * mix(1.0, 0.35, uNightFactor);
    return mix(coastBounce, skyReflect, smoothstep(-0.10, 0.06, R.y));
  }

  void sampleWakeField(vec2 localXZ, out float wakeH, out vec2 wakeGrad, out float wakeFade) {
    vec2 wakeUV = (localXZ - uPlayerPosition.xz) / 64.0 + 0.5;
    float inBounds =
      step(0.002, wakeUV.x) * step(wakeUV.x, 0.998) *
      step(0.002, wakeUV.y) * step(wakeUV.y, 0.998);
    vec2 edgeDist = min(wakeUV, 1.0 - wakeUV);
    wakeFade = smoothstep(0.0, 0.085, min(edgeDist.x, edgeDist.y)) * inBounds;
    if (wakeFade <= 0.001) {
      wakeH = 0.0;
      wakeGrad = vec2(0.0);
      return;
    }

    vec2 cuv = clamp(wakeUV, 0.0, 1.0);
    wakeH = texture2D(uInteractiveWaveTex, cuv).r * wakeFade;
    float eps = 1.0 / 128.0; // 0.5m across 64m domain
    float hL = texture2D(uInteractiveWaveTex, clamp(cuv - vec2(eps, 0.0), 0.0, 1.0)).r;
    float hR = texture2D(uInteractiveWaveTex, clamp(cuv + vec2(eps, 0.0), 0.0, 1.0)).r;
    float hB = texture2D(uInteractiveWaveTex, clamp(cuv - vec2(0.0, eps), 0.0, 1.0)).r;
    float hF = texture2D(uInteractiveWaveTex, clamp(cuv + vec2(0.0, eps), 0.0, 1.0)).r;
    wakeGrad = vec2(hR - hL, hF - hB) * wakeFade;
  }

  void main() {
    if (uWaterOpacity <= 0.01) discard;

    vec2 localXZ = vLocalWorldPos.xz;
    vec2 absXZ = localXZ + uWorldOffset.xz;
    vec3 V = normalize(cameraPosition - vLocalWorldPos);
    vec3 L = normalize(uSunDirection);

    // -------------------------------------------------------------------------
    // 1. HIGHWAY RAIN PUDDLES MODE (uIsPuddle > 0.5)
    // -------------------------------------------------------------------------
    if (uIsPuddle > 0.5) {
      if (uWetness <= 0.22) discard;
      float tunnelVis = clamp(vWaterMeta.y, 0.0, 1.0);
      if (tunnelVis <= 0.02) discard;

      float signedLat = vWaterMeta.z;
      float puddlePatch = wFbm3(absXZ * 0.085);
      float rutDist = (abs(signedLat) - 2.1) / 0.85;
      float inWheelRut = exp(-rutDist * rutDist);
      float puddleDepth = max(0.0, (puddlePatch - 0.5 + inWheelRut * 0.14) * uWetness * 0.14);

      float wakeH;
      vec2 wakeGrad;
      float wakeFade;
      sampleWakeField(vLocalWorldPos.xz, wakeH, wakeGrad, wakeFade);
      float wakeEnergy = clamp(length(wakeGrad) * 7.2 + abs(wakeH) * 12.5, 0.0, 1.8);

      float basePuddleMask = smoothstep(0.010, 0.026, puddleDepth);
      float activeMask = clamp(max(basePuddleMask, wakeEnergy * 0.85 * smoothstep(0.22, 0.45, uWetness)), 0.0, 1.0);
      if (activeMask <= 0.01) discard;

      // Oblique capillary wind ripples + raindrop rings + interactive wake derivative
      vec2 windDir = normalize(uWindDirection + vec2(1e-5, 0.0));
      vec2 perpWind = vec2(-windDir.y, windDir.x);
      vec2 uvA = evalTiledUV(localXZ, uWorldOffset.xz, 0.125, normalize(windDir * 0.86 + perpWind * 0.4) * uTime * 0.055);
      vec2 uvB = evalTiledUV(localXZ, uWorldOffset.xz, 0.25, normalize(windDir * 0.78 - perpWind * 0.52) * uTime * 0.078);
      vec3 nA = texture2D(uCapillaryNormalA, uvA).xyz * 2.0 - 1.0;
      vec3 nB = texture2D(uCapillaryNormalB, uvB).xyz * 2.0 - 1.0;
      vec2 rainGrad = raindropRippleGradient(absXZ * 1.15, uTime) * smoothstep(0.25, 0.9, uWetness) * 0.16;

      float distDamp = 1.0 / (1.0 + vViewDist * 0.008);
      vec2 capSlope = (nA.xy * 0.55 + nB.xy * 0.45) * (0.14 + uWindSpeed * 0.18) * distDamp + rainGrad;
      vec3 baseN = normalize(vGerstnerNormal);
      vec3 N = normalize(
        baseN +
        vGerstnerTangent * capSlope.x +
        vGerstnerBitangent * capSlope.y +
        vec3(-wakeGrad.x, 0.0, -wakeGrad.y) * 1.45
      );

      vec3 R = reflect(-V, N);
      float ndotv = clamp(dot(N, V), 0.0, 1.0);
      float omv = 1.0 - ndotv;
      float omv2 = omv * omv;
      float fresnel = 0.02 + 0.98 * (omv2 * omv2 * omv);

      float cloudShadow = sampleCloudCoverageGLSL(absXZ, L);
      float sunAttenPuddle = 1.0 - cloudShadow * 0.78;
      vec3 skyRefl = evalSkyCloudReflection(R, L, absXZ, sunAttenPuddle);

      float specVis = (1.0 - cloudShadow * 0.82) * mix(1.0, 0.42, uNightFactor);
      float spec = evalGgxSpecular(N, V, L, 0.045) * 0.52 * specVis;
      vec3 specCol = uSunColor * spec;

      // Subtle wake tire foam spray along steep puddle V-wakes
      vec4 foamTex = texture2D(uSurfFoamMap, evalTiledUV(localXZ, uWorldOffset.xz, 0.390625, windDir * uTime * 0.03));
      float wakeFoam = smoothstep(0.18, 0.72, wakeEnergy) * (0.45 + 0.55 * foamTex.r);
      vec3 foamCol = srgbLin(vec3(0.88, 0.93, 0.97)) * (0.38 + 0.62 * max(0.0, dot(N, L))) * mix(1.0, 0.25, uNightFactor);

      vec3 puddleBody = srgbLin(vec3(0.015, 0.028, 0.036));
      vec3 puddleColor = mix(puddleBody, skyRefl, clamp(fresnel * 1.12, 0.08, 0.96)) + specCol;
      puddleColor = mix(puddleColor, foamCol, wakeFoam * 0.82);

      // Fade smoothly at ends of streamed puddle sheet (passed in vTerrainDelta)
      float sheetFade = clamp(vTerrainDelta, 0.0, 1.0);

      float fogFactor = 1.0 - exp(-uFogDensity * uFogDensity * vViewDist * vViewDist);
      puddleColor = mix(puddleColor, uFogColor, clamp(fogFactor, 0.0, 1.0));

      float puddleAlpha = clamp((fresnel * 0.72 + basePuddleMask * 0.24 + wakeFoam * 0.65 + wakeEnergy * 0.32), 0.0, 0.92);
      puddleAlpha *= activeMask * tunnelVis * sheetFade * uWaterOpacity;
      if (puddleAlpha <= 0.01) discard;

      gl_FragColor = vec4(max(puddleColor, vec3(0.0)), puddleAlpha);
      #include <tonemapping_fragment>
      #include <colorspace_fragment>
      return;
    }

    // -------------------------------------------------------------------------
    // 2. COASTAL OCEAN & GORGE RIVER OPTICAL SHADING
    // -------------------------------------------------------------------------
    float presence = vWaterMeta.y;
    float onRoadClip = vWaterMeta.z;
    if (onRoadClip > 0.5) discard;

    float biomeVis = (uIsRiver > 0.5) ? 1.0 : smoothstep(0.02, 0.22, presence);
    if (biomeVis <= 0.01) discard;

    float beachSlopeMask = (uIsRiver > 0.5) ? 0.0 : (1.0 - smoothstep(0.22, 0.40, vWaterMeta.x));
    float maxShoreDelta = mix(0.22, 0.90, beachSlopeMask);
    if (vTerrainDelta > maxShoreDelta) discard;

    // Sample interactive wake field at fragment resolution
    float wakeH;
    vec2 wakeGrad;
    float wakeFade;
    sampleWakeField(vLocalWorldPos.xz, wakeH, wakeGrad, wakeFade);

    // Advection vectors: river flow vs wind direction
    vec2 windDir = normalize(uWindDirection + vec2(1e-5, 0.0));
    vec2 mainFlow = (uIsRiver > 0.5) ? normalize(uFlowDir + vec2(1e-5, 0.0)) : windDir;
    vec2 perpFlow = vec2(-mainFlow.y, mainFlow.x);

    // 2 oblique scrolling capillary normal maps (exact uWorldOffset-invariant tiling)
    float flowRate = (uIsRiver > 0.5) ? 0.095 : (0.028 + uWindSpeed * 0.036);
    vec2 dirA = normalize(mainFlow * 0.85 + perpFlow * 0.44);
    vec2 dirB = normalize(mainFlow * 0.78 - perpFlow * 0.54);

    vec2 uvA = evalTiledUV(localXZ, uWorldOffset.xz, 0.0625, dirA * uTime * flowRate);
    vec2 uvB = evalTiledUV(localXZ, uWorldOffset.xz, 0.125, dirB * uTime * (flowRate * 1.28)) + vec2(0.37, 0.61);
    vec2 uvFine = evalTiledUV(localXZ, uWorldOffset.xz, 0.25, dirA * uTime * (flowRate * 1.55)) + vec2(0.19, 0.83);

    vec3 nA = texture2D(uCapillaryNormalA, uvA).xyz * 2.0 - 1.0;
    vec3 nB = texture2D(uCapillaryNormalB, uvB).xyz * 2.0 - 1.0;
    vec3 nFine = texture2D(uCapillaryNormalA, uvFine).xyz * 2.0 - 1.0;

    float nearDetailFade = exp(-vViewDist * 0.011);
    float distNormalDamp = 1.0 / (1.0 + vViewDist * 0.0038);
    float capStrength = ((uIsRiver > 0.5) ? 0.46 : (0.24 + uWindSpeed * 0.22)) * distNormalDamp;

    vec2 capSlope = (nA.xy * 0.52 + nB.xy * 0.48 + nFine.xy * 0.22 * nearDetailFade) * capStrength;
    if (uWetness > 0.15) {
      capSlope += raindropRippleGradient(absXZ * 0.95, uTime) * smoothstep(0.15, 0.95, uWetness) * 0.12 * nearDetailFade;
    }

    vec3 N = normalize(
      vGerstnerNormal +
      vGerstnerTangent * capSlope.x +
      vGerstnerBitangent * capSlope.y +
      vec3(-wakeGrad.x, 0.0, -wakeGrad.y) * 1.15
    );
    if (N.y < 0.08) N = normalize(vec3(N.x, 0.08, N.z));

    vec3 R = reflect(-V, N);
    float ndotv = clamp(dot(N, V), 0.0, 1.0);
    float ndotl = max(0.0, dot(N, L));

    // Overhead cloud shadow along sun ray (shared AtmosphereHydroContract mirror)
    float cloudShadow = sampleCloudCoverageGLSL(absXZ, L);
    float sunAtten = 1.0 - cloudShadow * 0.78;
    float dayScale = mix(1.0, 0.16, uNightFactor);

    // True water column depth (waterY + waveDy - terrainY)
    float colDepth = max(0.0, -vTerrainDelta + vWaveDy);
    float opticalDepth = colDepth / max(0.22, ndotv);

    // Beer-Lambert RGB spectral extinction (red absorbs rapidly, blue penetrates deepest)
    float clarity = clamp(uWaterClarity, 0.35, 1.0);
    vec3 extinction = vec3(0.74, 0.22, 0.14) / clarity;
    vec3 beerTransmittance = exp(-extinction * opticalDepth);

    // Snell-refracted seafloor coordinates scaled by water depth
    vec3 refractedRay = refract(-V, N, 0.75); // 1.0 / 1.333
    float refractOffsetScale = clamp(colDepth / max(0.28, -refractedRay.y), 0.0, 2.4);
    vec2 refractOffset = refractedRay.xz * refractOffsetScale;
    vec2 refractedAbsXZ = absXZ + refractOffset;

    // Underwater rocky/sandy seabed sediment tint
    float bedMacro = wFbm3(refractedAbsXZ * 0.048);
    float bedRipple = sin(refractedAbsXZ.x * 1.3 + bedMacro * 3.8) * 0.5 + 0.5;
    vec3 sandBed = mix(srgbLin(vec3(0.62, 0.54, 0.40)), srgbLin(vec3(0.78, 0.69, 0.52)), bedMacro * 0.7 + bedRipple * 0.3);
    vec3 rockBed = mix(srgbLin(vec3(0.20, 0.22, 0.21)), srgbLin(vec3(0.32, 0.30, 0.26)), bedMacro);
    float rockRatio = (uIsRiver > 0.5)
      ? 0.72 + 0.28 * smoothstep(0.4, 0.8, bedMacro)
      : clamp(smoothstep(1.2, 4.2, colDepth) + smoothstep(0.2, 0.48, vWaterMeta.x), 0.0, 1.0);
    vec3 seabedAlbedo = mix(sandBed, rockBed, rockRatio);
    vec3 seabedLit = seabedAlbedo * (uSkyHorizonColor * 0.22 + uSunColor * (0.68 * sunAtten * max(0.15, L.y))) * dayScale;

    // Dual-layer animated Voronoi solar caustics in shallows (depth < 5.5m)
    float causticMask = (1.0 - smoothstep(1.8, 5.5, colDepth)) * smoothstep(0.01, 0.14, colDepth);
    if (causticMask > 0.005) {
      vec2 sunProj = L.xz / max(0.25, abs(L.y)) * min(colDepth * 0.42, 2.2);
      vec2 cLocal = localXZ + refractOffset + sunProj;
      vec2 cUv1 = evalTiledUV(cLocal, uWorldOffset.xz, 0.0625, -vec2(0.031, 0.019) * uTime);
      vec2 cUv2 = evalTiledUV(cLocal, uWorldOffset.xz, 0.078125, vec2(0.023, -0.028) * uTime) + vec2(0.41, 0.23);
      float cA = texture2D(uCausticsMap, cUv1).r;
      float cB = texture2D(uCausticsMap, cUv2).g;
      float causticPattern = pow(max(1e-4, min(cA, cB) * 1.45 + cA * cB * 0.9), 1.45);
      float sunElevVis = smoothstep(0.01, 0.24, L.y) * (1.0 - uNightFactor * 0.88);
      vec3 causticLight = uSunColor * (causticPattern * 1.75 * sunAtten * sunElevVis * clarity);
      seabedLit += causticLight * causticMask;
    }

    // Water volume scatter: #1E8A8A crystal turquoise shallows -> #072536 deep ocean pelagic teal-navy
    vec3 shallowTurquoise = (uIsRiver > 0.5)
      ? srgbLin(vec3(0.095, 0.440, 0.425))
      : srgbLin(vec3(0.118, 0.541, 0.541)); // #1E8A8A
    vec3 deepPelagic = srgbLin(vec3(0.027, 0.145, 0.212)); // #072536

    float shallowToDeep = 1.0 - exp(-max(0.0, colDepth - 0.2) * 0.48);
    vec3 volumeColor = mix(shallowTurquoise, deepPelagic, shallowToDeep);
    vec3 waterAmbient = (uSkyZenithColor * 0.24 + uSkyHorizonColor * 0.34) * dayScale;
    vec3 waterDiffuse = uSunColor * (0.36 * ndotl * sunAtten + 0.12) * dayScale;

    // Wave-crest subsurface forward scattering (sunlit emerald glow inside tall crests)
    float sssDot = max(0.0, dot(V, normalize(-L + N * 0.45)));
    float sss = (sssDot * sssDot * sssDot) *
                smoothstep(0.06, 0.52, vWaveDy) *
                sunAtten *
                (1.0 - uNightFactor * 0.82);
    vec3 sssGlow = shallowTurquoise * uSunColor * (sss * 1.15);

    vec3 volumeLit = volumeColor * (waterAmbient + waterDiffuse + vec3(0.28) * dayScale) + sssGlow;
    vec3 refractedInterior = mix(volumeLit, seabedLit, beerTransmittance);

    // Schlick Fresnel (F0 = 0.02) + sky/cloud/coastal reflections (no PlanarReflectionPass needed)
    float omv = 1.0 - ndotv;
    float omv2 = omv * omv;
    float fresnel = 0.02 + 0.98 * (omv2 * omv2 * omv);
    vec3 skyReflect = evalSkyCloudReflection(R, L, absXZ, sunAtten);

    // Crisp micro-facet sun/moon glitter sparkles on wave crests
    vec3 glitterN = normalize(
      vGerstnerNormal +
      vGerstnerTangent * (nA.x - nB.y) * 0.55 * distNormalDamp +
      vGerstnerBitangent * (nA.y + nB.x) * 0.55 * distNormalDamp +
      vec3(-wakeGrad.x, 0.0, -wakeGrad.y) * 0.85
    );
    float crestSparkleBoost = 1.0 + vCrestFold * 0.75;
    float tightGlitter = evalGgxSpecular(glitterN, V, L, 0.022) * 0.24 * crestSparkleBoost;
    float broadSun = evalGgxSpecular(N, V, L, 0.09) * 0.34;
    vec3 specGlitter = uSunColor * (tightGlitter + broadSun) * sunAtten * mix(1.0, 0.46, uNightFactor);

    vec3 surfaceCol = mix(refractedInterior, skyReflect, clamp(fresnel, 0.02, 0.98)) + specGlitter;

    // -------------------------------------------------------------------------
    // 3. CELLULAR WHITE-WATER SURF FOAM, JACOBIAN WHITECAPS & WET-SAND SWASH
    // -------------------------------------------------------------------------
    vec2 foamUV1 = evalTiledUV(localXZ, uWorldOffset.xz, 0.09765625, dirA * uTime * (flowRate * 0.7));
    vec2 foamUV2 = evalTiledUV(localXZ, uWorldOffset.xz, 0.1953125, -dirB * uTime * (flowRate * 0.55)) + vec2(0.29, 0.67);
    vec4 foamTexA = texture2D(uSurfFoamMap, foamUV1);
    vec4 foamTexB = texture2D(uSurfFoamMap, foamUV2);
    float bubbles = foamTexA.r * 0.6 + foamTexB.r * 0.4;
    float laceWeb = foamTexA.g * 0.65 + foamTexB.g * 0.35;
    float softFroth = foamTexA.b * 0.6 + foamTexB.b * 0.4;

    float foamMask = 0.0;

    // A) Offshore Jacobian wave crest folding whitecaps (vCrestFold > 0.35)
    float crestWhitecap = smoothstep(0.35, 0.82, vCrestFold) * smoothstep(0.35, 1.05, uWaterChoppiness);
    foamMask = max(foamMask, crestWhitecap * smoothstep(0.22, 0.72, bubbles * 0.65 + softFroth * 0.35));

    // B) Shallow breaking surf lines (depth < 1.8m)
    if (colDepth < 1.85 && vTerrainDelta < 0.35) {
      float surfPulse = 0.5 + 0.5 * sin(colDepth * 4.4 - uTime * 2.5 + wFbm3(absXZ * 0.08) * 3.4);
      float breakerLine = smoothstep(1.85, 0.25, colDepth) * smoothstep(0.42, 0.88, surfPulse);
      float contactTurbulence = smoothstep(0.55, 0.02, colDepth);
      float shoreTexture = mix(laceWeb, bubbles, contactTurbulence * 0.65 + breakerLine * 0.35);
      foamMask = max(foamMask, clamp((breakerLine * 0.82 + contactTurbulence * 0.78) * smoothstep(0.18, 0.68, shoreTexture), 0.0, 1.0));
    }

    // C) Canyon river whitewater rapids
    if (uIsRiver > 0.5) {
      float rapidCell = wFbm3(absXZ * 0.16 - mainFlow * uTime * 2.1);
      float shallowRapid = smoothstep(1.6, 0.12, colDepth);
      float rapidFoam = smoothstep(0.52, 0.84, rapidCell + shallowRapid * 0.32) * (0.45 + 0.55 * bubbles);
      foamMask = max(foamMask, rapidFoam * 0.85);
    }

    // D) Interactive tire/hull wake foam turbulence
    float wakeFoamIntensity = clamp((length(wakeGrad) * 4.8 + max(0.0, wakeH) * 8.2) * wakeFade, 0.0, 1.0);
    foamMask = max(foamMask, smoothstep(0.08, 0.52, wakeFoamIntensity) * (0.48 + 0.52 * bubbles));

    // Rhythmic wet-sand swash band (roughness = 0.08) & receding swash foam
    float waterAlpha = smoothstep(0.18, -0.18, vTerrainDelta);
    if (uIsRiver < 0.5 && vTerrainDelta > -0.12) {
      float swashFrontDist = vTerrainDelta - vSwashRunup;
      float inSwashTongue = (1.0 - smoothstep(-0.08, 0.08, swashFrontDist)) * beachSlopeMask;
      float sfNorm = swashFrontDist / 0.11;
      float leadingEdgeFoam = exp(-sfNorm * sfNorm) * beachSlopeMask;
      foamMask = max(foamMask, leadingEdgeFoam * smoothstep(0.18, 0.72, laceWeb * 0.72 + bubbles * 0.28) * 0.92);

      // Receding wet-sand swash glaze (roughness = 0.08) behind max wave runup
      float wetSandBand = smoothstep(0.0, 0.12, swashFrontDist) * (1.0 - smoothstep(0.55, 0.88, vTerrainDelta)) * beachSlopeMask;
      if (wetSandBand > 0.01) {
        vec3 wetSandTint = srgbLin(vec3(0.16, 0.13, 0.095)) * (waterAmbient + uSunColor * 0.32 * sunAtten * dayScale);
        float wetSandSpec = evalGgxSpecular(N, V, L, 0.08) * 0.38 * sunAtten * mix(1.0, 0.4, uNightFactor);
        vec3 wetSandCol = mix(wetSandTint, skyReflect, clamp(fresnel * 0.95, 0.04, 0.9)) + uSunColor * wetSandSpec;
        // Delicate receding cellular lace foam streaks across wet sand
        float recedeLace = smoothstep(0.56, 0.86, laceWeb) * (1.0 - smoothstep(0.15, 0.62, swashFrontDist)) * 0.55;
        surfaceCol = mix(surfaceCol, wetSandCol, wetSandBand);
        foamMask = max(foamMask, recedeLace * wetSandBand);
        waterAlpha = max(waterAlpha, max(inSwashTongue * 0.82, wetSandBand * 0.66));
      } else {
        waterAlpha = max(waterAlpha, inSwashTongue * 0.82);
      }
    }

    vec3 foamAlbedo = mix(srgbLin(vec3(0.86, 0.92, 0.96)), vec3(0.95), 0.35);
    vec3 foamLit = foamAlbedo * (uSkyHorizonColor * 0.38 + uSkyZenithColor * 0.22 + uSunColor * (0.72 * ndotl * sunAtten + 0.18)) * dayScale;
    surfaceCol = mix(surfaceCol, foamLit, clamp(foamMask * 0.94, 0.0, 1.0));

    // Distance FogExp2 matching Three.js scene.fog
    float fogFactor = 1.0 - exp(-uFogDensity * uFogDensity * vViewDist * vViewDist);
    surfaceCol = mix(surfaceCol, uFogColor, clamp(fogFactor, 0.0, 1.0));

    float finalAlpha = clamp(max(waterAlpha, foamMask * 0.85), 0.0, 1.0) * biomeVis * uWaterOpacity;
    if (finalAlpha <= 0.01) discard;

    gl_FragColor = vec4(max(surfaceCol, vec3(0.0)), finalAlpha);
    #include <tonemapping_fragment>
    #include <colorspace_fragment>
  }
`;
