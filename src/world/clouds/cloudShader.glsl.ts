export const CLOUD_RAYMARCH_VERTEX_SHADER = /* glsl */ `
  varying vec2 vUv;

  void main() {
    vUv = uv;
    gl_Position = vec4(position.xy, 0.0, 1.0);
  }
`;

export const CLOUD_RAYMARCH_FRAGMENT_SHADER = /* glsl */ `
  precision highp float;
  precision highp sampler3D;

  // Strictly bound WorldEnvironmentState uniforms
  uniform vec3 uWorldOffset;
  uniform float uTime;
  uniform vec2 uWindDirection;
  uniform float uWindSpeed;
  uniform vec3 uSunDirection;
  uniform vec3 uSunColor;
  uniform vec3 uSkyZenithColor;
  uniform vec3 uSkyHorizonColor;
  uniform vec3 uCloudUnderColor;
  uniform vec3 uCloudSilverColor;
  uniform float uCloudCoverage;
  uniform float uCloudDensity;
  uniform float uCloudAltitudeMin;
  uniform float uCloudAltitudeMax;
  uniform float uNightFactor;
  uniform float uWetness;

  // VolumetricCloudSystem textures, camera, & temporal reprojection uniforms
  uniform sampler3D uShapeNoiseTex;
  uniform sampler2D uWeatherTex;
  uniform sampler2D uBlueNoiseTex;
  uniform sampler2D uPrevCloudTex;

  uniform mat4 uInvViewProjMatrix;
  uniform mat4 uPrevViewProjMatrix;
  uniform vec3 uCameraWorldPos;
  uniform vec3 uOriginShiftDelta;
  uniform vec2 uResolution;
  uniform float uFrameIndex;
  uniform float uTemporalBlend;
  uniform float uMaxSteps;
  uniform float uHdrEncodeScale;
  uniform float uHdrDecodeScale;

  varying vec2 vUv;

  const float PI = 3.14159265359;
  const float R_EARTH = 6371000.0;
  const float GOLDEN_RATIO = 0.61803398875;

  float remap01(float v, float inMin, float inMax) {
    return clamp((v - inMin) / max(1e-5, inMax - inMin), 0.0, 1.0);
  }

  float henyeyGreenstein(float cosTheta, float g) {
    float g2 = g * g;
    float denom = max(0.002, 1.0 + g2 - 2.0 * g * cosTheta);
    return (1.0 - g2) / (4.0 * PI * pow(denom, 1.5));
  }

  // Cancellation-free altitude above curved Earth (y0 = camera height above sea level)
  float evalCurvedAltitude(float y0, float dy, float t) {
    float r0 = R_EARTH + y0;
    float deltaSq = y0 * (2.0 * R_EARTH + y0) + 2.0 * r0 * dy * t + t * t;
    float lenPC = sqrt(max(0.0, r0 * r0 + 2.0 * r0 * dy * t + t * t));
    return deltaSq / max(lenPC + R_EARTH, 1.0);
  }

  // Cancellation-free ray intersection against concentric spherical cloud shell [altMin, altMax]
  bool intersectCloudShell(
    float y0,
    float dy,
    float altMin,
    float altMax,
    out float tEnter,
    out float tExit
  ) {
    tEnter = 0.0;
    tExit = 0.0;

    float r0 = R_EARTH + y0;
    float b = r0 * dy;

    float dHMin = altMin - y0;
    float negCMin = dHMin * (2.0 * R_EARTH + altMin + y0);
    float discMin = b * b + negCMin;

    float dHMax = altMax - y0;
    float negCMax = dHMax * (2.0 * R_EARTH + altMax + y0);
    float discMax = b * b + negCMax;

    if (y0 < altMin) {
      // Below cloud deck: discard downward rays that intersect Earth horizon
      if (dy < 0.0) {
        float discGround = b * b - y0 * (2.0 * R_EARTH + y0);
        if (discGround >= 0.0) return false;
      }
      if (discMax <= 0.0 || discMin <= 0.0) return false;
      float sMin = sqrt(discMin);
      float sMax = sqrt(discMax);
      tEnter = (b >= 0.0) ? (negCMin / (sMin + b)) : (-b + sMin);
      tExit  = (b >= 0.0) ? (negCMax / (sMax + b)) : (-b + sMax);
      return tExit > tEnter && tEnter < 110000.0;
    }

    if (y0 <= altMax) {
      // Camera inside cloud deck
      tEnter = 0.0;
      if (dy < 0.0 && discMin > 0.0) {
        float sMin = sqrt(discMin);
        tExit = (-negCMin) / (-b + sMin);
      } else {
        if (discMax <= 0.0) return false;
        float sMax = sqrt(discMax);
        tExit = (b >= 0.0) ? (negCMax / (sMax + b)) : (-b + sMax);
      }
      return tExit > 1.0;
    }

    // Above cloud deck
    if (dy >= 0.0 || discMax <= 0.0) return false;
    float sMax = sqrt(discMax);
    tEnter = (-negCMax) / (-b + sMax);
    if (discMin > 0.0) {
      float sMin = sqrt(discMin);
      tExit = (-negCMin) / (-b + sMin);
    } else {
      tExit = -b + sMax;
    }
    return tExit > tEnter && tEnter < 110000.0;
  }

  // Evaluates macro weather + base Perlin-Worley shape + high cirrus wisps (fast, used for coarse skip & sun cone)
  float sampleCloudDensityCheap(
    vec2 absXZ,
    float alt,
    float h,
    vec2 windDir,
    vec2 windAdvect,
    out float outShapedBase,
    out float outCirrus,
    out float outMoisture,
    out vec3 outShapeCoord
  ) {
    // Altitude wind shear leans upper towers and anvils downwind ahead of flat bases
    vec2 shearXZ = windDir * (h * h * 460.0 + h * 190.0) * (0.45 + 0.75 * uWindSpeed);
    vec2 advectedXZ = absXZ - windAdvect;

    vec2 weatherUV = (advectedXZ - shearXZ * 0.28 + windAdvect * 0.35) * 0.000036;
    vec4 weather = texture(uWeatherTex, weatherUV);
    float macroCover = weather.r;
    float cloudType = weather.g;
    outMoisture = weather.b;
    float cirrusMap = weather.a;

    // Altitude stratification: flat condensation base (0..0.12), rounded cumulus towers (0.25..0.85)
    float flatBase = smoothstep(0.0, 0.12, h);
    float topCap = mix(0.42, 0.90, cloudType);
    float roundedTop = 1.0 - smoothstep(topCap * 0.56, topCap, h);
    float anvilSpread = smoothstep(0.54, 0.86, cloudType) *
                        smoothstep(0.64, 0.80, h) *
                        (1.0 - smoothstep(0.84, 0.96, h));
    float cumulusProfile = clamp(flatBase * roundedTop + anvilSpread * 0.42, 0.0, 1.0);

    float globalCov = clamp(uCloudCoverage + uWetness * 0.12, 0.0, 1.0);
    float localCov = clamp(
      mix(macroCover, 1.0, smoothstep(0.60, 0.98, globalCov)) *
        smoothstep(0.02, 0.50, globalCov) * 1.42 +
        (globalCov - 0.44) * 0.58,
      0.0,
      1.0
    );
    localCov = clamp(localCov + anvilSpread * 0.18, 0.0, 1.0);

    outShapeCoord = vec3(advectedXZ.x - shearXZ.x, alt * 1.12, advectedXZ.y - shearXZ.y);
    vec3 morphSlow = vec3(windDir.x * 0.003, -0.006, windDir.y * 0.003) * (uTime * (0.35 + uWindSpeed));
    vec3 shapeUVW = outShapeCoord * 0.00028 + morphSlow;
    float perlinWorley = texture(uShapeNoiseTex, shapeUVW).r;

    outShapedBase = remap01(perlinWorley * cumulusProfile, 1.0 - localCov, 1.0);

    // High cirrus wisps (h = 0.80..1.0)
    float cirrusBand = smoothstep(0.76, 0.86, h) * (1.0 - smoothstep(0.93, 1.0, h));
    outCirrus = 0.0;
    if (cirrusBand > 0.002) {
      vec2 cirrusXZ = advectedXZ - windDir * (h * 880.0 + uTime * 12.0);
      float cShape = texture(uShapeNoiseTex, vec3(cirrusXZ * 0.00022, h * 0.55)).g;
      float cThresh = mix(0.56, 0.24, clamp(globalCov + 0.14, 0.0, 1.0));
      outCirrus = cirrusBand * smoothstep(cThresh, cThresh + 0.30, cirrusMap * cShape) * 0.28;
    }

    return outShapedBase + outCirrus;
  }

  // Full density including convective-morphing 3D Worley cellular erosion
  float sampleCloudDensityFull(
    float shapedBase,
    float cirrusDens,
    float moisture,
    float h,
    vec3 shapeCoord,
    vec2 windDir
  ) {
    float cumulusDens = 0.0;
    if (shapedBase > 0.001) {
      // Convective morphing slowly rolls & billows 3D Worley erosion cells upward over time
      vec3 morphOffset = vec3(windDir.x * 0.26, -0.48, windDir.y * 0.26) * (uTime * (0.018 + uWindSpeed * 0.025));
      vec3 detailUVW = shapeCoord * 0.00145 + morphOffset;
      vec3 detailGBA = texture(uShapeNoiseTex, detailUVW).gba;
      float detailFbm = dot(detailGBA, vec3(0.625, 0.25, 0.125));

      // Inverted Worley puffs near cumulus tops, wispy frayed erosion near condensation base
      float detailMod = mix(detailFbm, 1.0 - detailFbm, clamp(h * 4.5, 0.0, 1.0));
      float erosion = detailMod * 0.34 * (1.0 - 0.30 * moisture);
      cumulusDens = remap01(shapedBase, erosion, 1.0);
      cumulusDens *= mix(0.62, 1.28, smoothstep(0.08, 0.65, h)) * (0.72 + 0.58 * moisture);
    }

    return (cumulusDens + cirrusDens) * uCloudDensity * (1.0 + uWetness * 0.32);
  }

  // 6-step cone-sampled sun optical depth
  float sampleSunConeOpticalDepth(
    vec3 sampleLocalPos,
    float sampleAlt,
    vec3 lightDir,
    vec3 lightRight,
    vec3 lightUp,
    vec2 windDir,
    vec2 windAdvect
  ) {
    const vec3 CONE_OFFSETS[6] = vec3[6](
      vec3( 0.00,  0.00, 0.32),
      vec3( 0.58,  0.16, 0.72),
      vec3(-0.44,  0.50, 1.25),
      vec3( 0.26, -0.66, 1.90),
      vec3(-0.74, -0.34, 2.75),
      vec3( 0.12,  0.80, 4.20)
    );

    float altSpan = max(1.0, uCloudAltitudeMax - uCloudAltitudeMin);
    float coneBase = 74.0;
    float opticalDepth = 0.0;

    for (int i = 0; i < 6; i++) {
      vec3 cOff = CONE_OFFSETS[i];
      float dist = coneBase * cOff.z;
      vec3 offsetVec = lightDir * dist + (lightRight * cOff.x + lightUp * cOff.y) * (dist * 0.28);
      vec3 lPos = sampleLocalPos + offsetVec;

      // Exact curved-Earth altitude delta for cone sample
      float lAlt = evalCurvedAltitude(uCameraWorldPos.y, normalize(lPos - uCameraWorldPos).y, length(lPos - uCameraWorldPos));
      if (lAlt >= uCloudAltitudeMin && lAlt <= uCloudAltitudeMax) {
        float lh = clamp((lAlt - uCloudAltitudeMin) / altSpan, 0.0, 1.0);
        float sb, cir, moist;
        vec3 sc;
        float cheapD = sampleCloudDensityCheap(lPos.xz + uWorldOffset.xz, lAlt, lh, windDir, windAdvect, sb, cir, moist, sc);
        float estDens = (cheapD * 0.72 * (0.75 + 0.5 * moist)) * uCloudDensity * (1.0 + uWetness * 0.32);
        float segLen = (i == 5) ? 240.0 : coneBase * (0.44 + float(i) * 0.16);
        opticalDepth += estDens * segLen * 0.0135;
      }
    }

    return opticalDepth;
  }

  void main() {
    // Reconstruct exact world-space ray from NDC
    vec2 ndc = vUv * 2.0 - 1.0;
    vec4 nearH = uInvViewProjMatrix * vec4(ndc, -1.0, 1.0);
    vec4 farH  = uInvViewProjMatrix * vec4(ndc,  1.0, 1.0);
    vec3 rayNear = nearH.xyz / max(abs(nearH.w), 1e-6);
    vec3 rayFar  = farH.xyz / max(abs(farH.w), 1e-6);
    vec3 rayDir = normalize(rayFar - rayNear);

    float tEnter = 0.0;
    float tExit = 0.0;
    if (!intersectCloudShell(uCameraWorldPos.y, rayDir.y, uCloudAltitudeMin, uCloudAltitudeMax, tEnter, tExit)) {
      gl_FragColor = vec4(0.0);
      return;
    }

    float maxSpan = min(tExit - tEnter, 24000.0);
    if (maxSpan <= 1.0) {
      gl_FragColor = vec4(0.0);
      return;
    }

    float tEnd = tEnter + maxSpan;
    int stepBudget = int(clamp(uMaxSteps, 12.0, 22.0));
    float baseStep = maxSpan / float(stepBudget);

    // Screen-space blue-noise jitter animated with golden ratio to eliminate banding
    ivec2 bnCoord = ivec2(mod(gl_FragCoord.xy, 64.0));
    float blueSample = texelFetch(uBlueNoiseTex, bnCoord, 0).r;
    float jitter = fract(blueSample + mod(uFrameIndex, 64.0) * GOLDEN_RATIO);

    vec2 windDir = normalize(uWindDirection + vec2(1e-5, 0.0));
    float windVel = 18.0 + uWindSpeed * 42.0;
    vec2 windAdvect = windDir * (uTime * windVel);

    // Solar / nocturnal lunar light direction & orthonormal cone basis
    vec3 rawSunDir = normalize(uSunDirection);
    float nightBlend = smoothstep(0.04, -0.05, rawSunDir.y) * uNightFactor;
    vec3 nightMoonDir = normalize(vec3(-rawSunDir.x * 0.72, max(0.32, -rawSunDir.y + 0.25), -rawSunDir.z * 0.72));
    vec3 lightDir = normalize(mix(rawSunDir, nightMoonDir, nightBlend));
    vec3 upRef = abs(lightDir.y) < 0.96 ? vec3(0.0, 1.0, 0.0) : vec3(1.0, 0.0, 0.0);
    vec3 lightRight = normalize(cross(upRef, lightDir));
    vec3 lightUp = normalize(cross(lightDir, lightRight));

    float cosTheta = dot(rayDir, lightDir);
    float hgFwd = henyeyGreenstein(cosTheta, 0.65);
    float hgBack = henyeyGreenstein(cosTheta, -0.25);

    vec3 sunBaseColor = mix(uSunColor, vec3(0.52, 0.68, 0.96) * 0.45, nightBlend);
    float altSpan = max(1.0, uCloudAltitudeMax - uCloudAltitudeMin);

    vec3 accumLight = vec3(0.0);
    float transmittance = 1.0;
    float weightedT = 0.0;
    float weightSum = 0.0;

    float t = tEnter + baseStep * jitter;
    bool inCloud = false;
    int emptyStreak = 0;

    for (int i = 0; i < 22; i++) {
      if (i >= stepBudget || t >= tEnd || transmittance < 0.012) break;

      float sampleAlt = evalCurvedAltitude(uCameraWorldPos.y, rayDir.y, t);
      float h = clamp((sampleAlt - uCloudAltitudeMin) / altSpan, 0.0, 1.0);
      vec3 sampleLocalPos = uCameraWorldPos + rayDir * t;
      vec2 sampleAbsXZ = sampleLocalPos.xz + uWorldOffset.xz;

      float shapedBase, cirrusDens, moist;
      vec3 shapeCoord;
      float cheapDens = sampleCloudDensityCheap(
        sampleAbsXZ,
        sampleAlt,
        h,
        windDir,
        windAdvect,
        shapedBase,
        cirrusDens,
        moist,
        shapeCoord
      );

      if (!inCloud) {
        if (cheapDens > 0.0015) {
          // Backstep cleanly onto cloud boundary and switch to fine sampling
          t = max(tEnter + baseStep * 0.05 * jitter, t - baseStep * 0.65);
          inCloud = true;
          emptyStreak = 0;
          continue;
        }
        t += baseStep * 1.35;
        continue;
      }

      float density = sampleCloudDensityFull(shapedBase, cirrusDens, moist, h, shapeCoord, windDir);
      float ds = baseStep * 0.90;

      if (density > 0.0015) {
        emptyStreak = 0;
        float sigmaT = density * 0.0135;
        float stepTrans = exp(-sigmaT * ds);

        // 6 cone-sampled light steps toward sun/moon
        float lightOD = sampleSunConeOpticalDepth(
          sampleLocalPos,
          sampleAlt,
          lightDir,
          lightRight,
          lightUp,
          windDir,
          windAdvect
        );

        // Beer-Lambert + Multi-Scattering + Powder-Sugar crease brightening/darkening
        float beer = exp(-lightOD);
        float multiScatter = exp(-lightOD * 0.24) * 0.36;
        float powder = 1.0 - exp(-lightOD * 2.0);
        float backSunFactor = smoothstep(0.65, -0.35, cosTheta);
        float powderMod = mix(1.0, 0.44 + 1.46 * powder, backSunFactor);
        float directAtten = max(beer * powderMod, multiScatter * (0.45 + 0.55 * powder));

        // Dual-Lobe Henyey-Greenstein + crisp forward silver/golden-lining rim
        float hgRim = henyeyGreenstein(cosTheta, 0.88) * exp(-lightOD * 0.55) * 0.28;
        float phase = 0.66 * hgFwd + 0.34 * hgBack + hgRim;

        vec3 silverBase = mix(uCloudSilverColor, sunBaseColor, 0.35);
        vec3 silverColor = mix(silverBase, sunBaseColor, nightBlend);
        vec3 directLight = silverColor * directAtten * phase * 3.65 * mix(1.0, 0.56, uWetness);

        // Cool slate-blue ambient undersides (#6E88AC) vs crisp sunlit zenith top illumination
        float heightAO = mix(0.62, 1.0, smoothstep(0.0, 0.58, h));
        vec3 coolUnder = mix(uCloudUnderColor, uSkyZenithColor * 0.72, 0.22);
        vec3 zenithTop = mix(uCloudUnderColor * 1.12, max(uSkyZenithColor * 1.25, uCloudUnderColor * 1.05), 0.55 + 0.45 * h);
        vec3 ambient = mix(coolUnder, zenithTop, smoothstep(0.08, 0.88, h)) * heightAO;
        ambient *= mix(1.0, 0.24, uNightFactor) * mix(1.0, 0.70, uWetness);
        ambient += vec3(0.09, 0.14, 0.24) * (0.28 * uNightFactor);

        vec3 stepLight = directLight + ambient * (0.86 + 0.34 * multiScatter);

        // Energy-conserving volumetric step integral
        float alphaStep = 1.0 - stepTrans;
        accumLight += transmittance * stepLight * alphaStep;
        weightedT += transmittance * alphaStep * t;
        weightSum += transmittance * alphaStep;
        transmittance *= stepTrans;
      } else {
        emptyStreak++;
        if (emptyStreak >= 2) {
          inCloud = false;
        }
      }

      t += ds;
    }

    float cloudAlpha = clamp(1.0 - transmittance, 0.0, 1.0);
    float avgT = weightSum > 1e-4 ? (weightedT / weightSum) : mix(tEnter, tEnd, 0.45);

    // Distance aerial fade smoothly melts distant horizon clouds into atmospheric haze
    float horizonFade = exp(-max(0.0, avgT - 14000.0) * 0.000020);
    accumLight *= horizonFade;
    cloudAlpha *= horizonFade;

    vec4 currPremul = vec4(max(accumLight, vec3(0.0)), cloudAlpha);

    // Temporal ping-pong reprojection with origin-shift delta compensation
    vec3 reprojWorld = uCameraWorldPos + rayDir * clamp(avgT, uCloudAltitudeMin, 60000.0) + uOriginShiftDelta;
    vec4 prevClip = uPrevViewProjMatrix * vec4(reprojWorld, 1.0);
    vec4 finalPremul = currPremul;

    if (prevClip.w > 0.001 && uTemporalBlend < 0.99) {
      vec2 prevUV = (prevClip.xy / prevClip.w) * 0.5 + 0.5;
      if (prevUV.x > 0.002 && prevUV.x < 0.998 && prevUV.y > 0.002 && prevUV.y < 0.998) {
        vec4 hist = texture(uPrevCloudTex, prevUV);
        hist.rgb *= uHdrDecodeScale;
        float motion = length(prevUV - vUv);
        float alphaDiff = abs(currPremul.a - hist.a);
        float lumaCurr = dot(currPremul.rgb, vec3(0.299, 0.587, 0.114));
        float lumaHist = dot(hist.rgb, vec3(0.299, 0.587, 0.114));
        float lumaDiff = abs(lumaCurr - lumaHist) / max(0.25, max(lumaCurr, lumaHist));
        float blend = clamp(uTemporalBlend + motion * 1.65 + alphaDiff * 0.48 + lumaDiff * 0.22, 0.08, 0.85);
        finalPremul = mix(hist, currPremul, blend);
      }
    }

    gl_FragColor = vec4(clamp(finalPremul.rgb * uHdrEncodeScale, 0.0, 65000.0), clamp(finalPremul.a, 0.0, 1.0));
  }
`;

export const CLOUD_COMPOSITE_VERTEX_SHADER = /* glsl */ `
  uniform vec3 uCameraWorldPos;

  varying vec3 vWorldDir;

  void main() {
    vec4 worldPos = modelMatrix * vec4(position, 1.0);
    vWorldDir = worldPos.xyz - uCameraWorldPos;
    gl_Position = projectionMatrix * viewMatrix * worldPos;
  }
`;

export const CLOUD_COMPOSITE_FRAGMENT_SHADER = /* glsl */ `
  precision highp float;

  uniform sampler2D uCloudTex;
  uniform mat4 uMainViewProjMatrix;
  uniform vec3 uCameraWorldPos;
  uniform vec2 uCloudTexelSize;
  uniform float uHdrDecodeScale;
  uniform float uOpacityScale;

  varying vec3 vWorldDir;

  void main() {
    vec3 dir = normalize(vWorldDir);
    if (dir.y < -0.03) discard;

    // Project ray direction into main camera's half-res cloud render target
    // (pixel-exact for main camera & geometrically coherent for wet-road planar reflections)
    vec4 clipPos = uMainViewProjMatrix * vec4(uCameraWorldPos + dir * 4200.0, 1.0);
    if (clipPos.w <= 0.001) discard;

    vec2 uv = (clipPos.xy / clipPos.w) * 0.5 + 0.5;
    float edgeMargin = max(max(-uv.x, uv.x - 1.0), max(-uv.y, uv.y - 1.0));
    if (edgeMargin > 0.25) discard;

    float edgeFade = 1.0 - smoothstep(0.0, 0.25, edgeMargin);
    vec2 safeUV = clamp(uv, uCloudTexelSize * 0.5, 1.0 - uCloudTexelSize * 0.5);

    vec4 c0 = texture2D(uCloudTex, safeUV);
    c0.rgb *= uHdrDecodeScale;

    // Bilateral edge-aware 5-tap cross + 4-tap diagonal upsample smoothing
    vec2 dx = vec2(uCloudTexelSize.x, 0.0);
    vec2 dy = vec2(0.0, uCloudTexelSize.y);

    vec4 s1 = texture2D(uCloudTex, safeUV + dx);
    vec4 s2 = texture2D(uCloudTex, safeUV - dx);
    vec4 s3 = texture2D(uCloudTex, safeUV + dy);
    vec4 s4 = texture2D(uCloudTex, safeUV - dy);
    vec4 s5 = texture2D(uCloudTex, safeUV + dx + dy);
    vec4 s6 = texture2D(uCloudTex, safeUV - dx + dy);
    vec4 s7 = texture2D(uCloudTex, safeUV + dx - dy);
    vec4 s8 = texture2D(uCloudTex, safeUV - dx - dy);

    float maxNeighborA = max(max(max(s1.a, s2.a), max(s3.a, s4.a)), c0.a);
    if (maxNeighborA < 0.002) discard;

    s1.rgb *= uHdrDecodeScale;
    s2.rgb *= uHdrDecodeScale;
    s3.rgb *= uHdrDecodeScale;
    s4.rgb *= uHdrDecodeScale;
    s5.rgb *= uHdrDecodeScale;
    s6.rgb *= uHdrDecodeScale;
    s7.rgb *= uHdrDecodeScale;
    s8.rgb *= uHdrDecodeScale;

    float l0 = dot(c0.rgb, vec3(0.299, 0.587, 0.114));
    vec4 accum = c0;
    float wSum = 1.0;

    const float W_AXIS = 0.72;
    const float W_DIAG = 0.45;

    float d1 = abs(s1.a - c0.a) * 3.4 + abs(dot(s1.rgb, vec3(0.299, 0.587, 0.114)) - l0) * 1.3;
    float w1 = W_AXIS * exp(-d1 * d1 * 7.5);
    accum += s1 * w1; wSum += w1;

    float d2 = abs(s2.a - c0.a) * 3.4 + abs(dot(s2.rgb, vec3(0.299, 0.587, 0.114)) - l0) * 1.3;
    float w2 = W_AXIS * exp(-d2 * d2 * 7.5);
    accum += s2 * w2; wSum += w2;

    float d3 = abs(s3.a - c0.a) * 3.4 + abs(dot(s3.rgb, vec3(0.299, 0.587, 0.114)) - l0) * 1.3;
    float w3 = W_AXIS * exp(-d3 * d3 * 7.5);
    accum += s3 * w3; wSum += w3;

    float d4 = abs(s4.a - c0.a) * 3.4 + abs(dot(s4.rgb, vec3(0.299, 0.587, 0.114)) - l0) * 1.3;
    float w4 = W_AXIS * exp(-d4 * d4 * 7.5);
    accum += s4 * w4; wSum += w4;

    float d5 = abs(s5.a - c0.a) * 3.4 + abs(dot(s5.rgb, vec3(0.299, 0.587, 0.114)) - l0) * 1.3;
    float w5 = W_DIAG * exp(-d5 * d5 * 7.5);
    accum += s5 * w5; wSum += w5;

    float d6 = abs(s6.a - c0.a) * 3.4 + abs(dot(s6.rgb, vec3(0.299, 0.587, 0.114)) - l0) * 1.3;
    float w6 = W_DIAG * exp(-d6 * d6 * 7.5);
    accum += s6 * w6; wSum += w6;

    float d7 = abs(s7.a - c0.a) * 3.4 + abs(dot(s7.rgb, vec3(0.299, 0.587, 0.114)) - l0) * 1.3;
    float w7 = W_DIAG * exp(-d7 * d7 * 7.5);
    accum += s7 * w7; wSum += w7;

    float d8 = abs(s8.a - c0.a) * 3.4 + abs(dot(s8.rgb, vec3(0.299, 0.587, 0.114)) - l0) * 1.3;
    float w8 = W_DIAG * exp(-d8 * d8 * 7.5);
    accum += s8 * w8; wSum += w8;

    vec4 smoothed = accum / max(wSum, 1e-4);
    float alpha = clamp(smoothed.a * edgeFade * uOpacityScale, 0.0, 1.0);
    if (alpha < 0.002) discard;

    // Unpremultiply smoothed linear radiance cleanly for NormalBlending over sky dome
    vec3 cloudColor = smoothed.rgb / max(smoothed.a, 0.002);

    gl_FragColor = vec4(max(cloudColor, vec3(0.0)), alpha);
    #include <tonemapping_fragment>
    #include <colorspace_fragment>
  }
`;
