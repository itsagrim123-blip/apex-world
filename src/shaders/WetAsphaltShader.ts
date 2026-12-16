import * as THREE from 'three';

export interface WetAsphaltUniforms {
  uWetness: { value: number };
  uRainIntensity: { value: number };
  uTime: { value: number };
  uPuddleMap: { value: THREE.Texture };
  uReflectionMap: { value: THREE.Texture | null };
  uReflectionMatrix: { value: THREE.Matrix4 };
  uPlanarStrength: { value: number };
  uStreakElongation: { value: number };
  uStreakIntensity: { value: number };
  uStreetlightFactor: { value: number };
}

let fallbackBlackTex: THREE.DataTexture | null = null;

function getFallbackBlackTexture(): THREE.DataTexture {
  if (!fallbackBlackTex) {
    const data = new Uint8Array([0, 0, 0, 255]);
    fallbackBlackTex = new THREE.DataTexture(data, 1, 1, THREE.RGBAFormat);
    fallbackBlackTex.minFilter = THREE.LinearFilter;
    fallbackBlackTex.magFilter = THREE.LinearFilter;
    fallbackBlackTex.needsUpdate = true;
  }
  return fallbackBlackTex;
}

/**
 * Helper to bind or update the half-resolution planar reflection texture, matrix,
 * and anisotropic streak parameters without triggering shader recompilation.
 */
export function setWetAsphaltReflection(
  uniforms: WetAsphaltUniforms,
  texture: THREE.Texture | null,
  matrix: THREE.Matrix4,
  planarStrength: number,
  streakElongation = 1.0,
  streakIntensity = 1.0,
  streetlightFactor = 0.0
): void {
  uniforms.uReflectionMap.value = texture ?? getFallbackBlackTexture();
  uniforms.uReflectionMatrix.value.copy(matrix);
  uniforms.uPlanarStrength.value = THREE.MathUtils.clamp(planarStrength, 0, 1.5);
  uniforms.uStreakElongation.value = THREE.MathUtils.clamp(streakElongation, 0.25, 2.5);
  uniforms.uStreakIntensity.value = THREE.MathUtils.clamp(streakIntensity, 0, 2.5);
  uniforms.uStreetlightFactor.value = THREE.MathUtils.clamp(streetlightFactor, 0, 1.5);
}

/**
 * Hooks a Three.js MeshPhysicalMaterial (used for the procedural road ribbon)
 * to render realistic non-repeating procedural standing-water puddles contrasted
 * against rough damp aggregate asphalt, animated raindrop ripple normals,
 * half-res mirrored planar reflections, and long vertically-stretched
 * anisotropic specular light streaks from sun/moon, streetlights, and headlights.
 */
export function applyWetAsphaltShader(
  material: THREE.MeshPhysicalMaterial,
  puddleMap: THREE.Texture
): WetAsphaltUniforms {
  const uniforms: WetAsphaltUniforms = {
    uWetness: { value: 0.0 },
    uRainIntensity: { value: 0.0 },
    uTime: { value: 0.0 },
    uPuddleMap: { value: puddleMap },
    uReflectionMap: { value: getFallbackBlackTexture() },
    uReflectionMatrix: { value: new THREE.Matrix4() },
    uPlanarStrength: { value: 0.0 },
    uStreakElongation: { value: 1.0 },
    uStreakIntensity: { value: 1.0 },
    uStreetlightFactor: { value: 0.0 },
  };

  material.customProgramCacheKey = () => 'wet-asphalt-puddle-planar-v2';
  material.onBeforeCompile = (shader) => {
    shader.uniforms.uWetness = uniforms.uWetness;
    shader.uniforms.uRainIntensity = uniforms.uRainIntensity;
    shader.uniforms.uTime = uniforms.uTime;
    shader.uniforms.uPuddleMap = uniforms.uPuddleMap;
    shader.uniforms.uReflectionMap = uniforms.uReflectionMap;
    shader.uniforms.uReflectionMatrix = uniforms.uReflectionMatrix;
    shader.uniforms.uPlanarStrength = uniforms.uPlanarStrength;
    shader.uniforms.uStreakElongation = uniforms.uStreakElongation;
    shader.uniforms.uStreakIntensity = uniforms.uStreakIntensity;
    shader.uniforms.uStreetlightFactor = uniforms.uStreetlightFactor;

    shader.vertexShader = shader.vertexShader
      .replace(
        '#include <common>',
        `#include <common>
attribute float aRoadS;
uniform mat4 uReflectionMatrix;
varying vec2 vRoadCoords;
varying vec4 vReflectionCoord;`
      )
      .replace(
        '#include <uv_vertex>',
        `#include <uv_vertex>
vRoadCoords = vec2(uv.x, aRoadS);`
      )
      .replace(
        '#include <project_vertex>',
        `#include <project_vertex>
vec4 wetWorldPos = modelMatrix * vec4(transformed, 1.0);
vReflectionCoord = uReflectionMatrix * wetWorldPos;`
      );

    shader.fragmentShader = shader.fragmentShader
      .replace(
        '#include <common>',
        `#include <common>
uniform float uWetness;
uniform float uRainIntensity;
uniform float uTime;
uniform sampler2D uPuddleMap;
uniform sampler2D uReflectionMap;
uniform float uPlanarStrength;
uniform float uStreakElongation;
uniform float uStreakIntensity;
uniform float uStreetlightFactor;
varying vec2 vRoadCoords;
varying vec4 vReflectionCoord;

vec2 wetHash22(vec2 p) {
  p = vec2(dot(p, vec2(127.1, 311.7)), dot(p, vec2(269.5, 183.3)));
  return fract(sin(p) * 43758.5453123);
}

vec2 wetRippleGradient(vec2 coords, float timeSec) {
  vec2 cell = floor(coords);
  vec2 local = fract(coords);
  vec2 grad = vec2(0.0);

  for (int j = -1; j <= 1; j++) {
    for (int i = -1; i <= 1; i++) {
      vec2 nb = vec2(float(i), float(j));
      vec2 rnd = wetHash22(cell + nb);
      float t = fract(timeSec * 1.45 + rnd.x * 7.13);
      vec2 center = nb + 0.25 + 0.5 * rnd - local;
      float d = length(center);
      float ring = d - t * 0.72;
      float env = (1.0 - t) * exp(-ring * ring * 68.0) * smoothstep(0.75, 0.15, d);
      float wave = cos(ring * 32.0) * env;
      grad += (center / (d + 0.001)) * wave;
    }
  }
  return grad;
}

float wetAnisotropicStreak(
  const in vec3 L,
  const in vec3 V,
  const in vec3 N,
  const in vec3 T_view,
  const in vec3 B_side,
  const in float alphaAlong,
  const in float alphaAcross
) {
  vec3 hRaw = L + V;
  float hLen = length(hRaw);
  if (hLen < 1e-4) return 0.0;
  vec3 H = hRaw / hLen;
  float dotNH = saturate(dot(N, H));
  float dotNL = saturate(dot(N, L));
  if (dotNH <= 0.001 || dotNL <= 0.001) return 0.0;

  float dotTH = dot(T_view, H);
  float dotBH = dot(B_side, H);
  float a2 = alphaAlong * alphaAcross;
  vec3 v = vec3(alphaAcross * dotTH, alphaAlong * dotBH, a2 * dotNH);
  float v2 = max(dot(v, v), 1e-6);
  float w2 = a2 / v2;
  float D = (0.318309886 * a2) * (w2 * w2);
  return D * dotNL * 0.18;
}`
      )
      .replace(
        '#include <color_fragment>',
        `#include <color_fragment>
float wetPuddle = 0.0;
if (uWetness > 0.001) {
  float roadU = vRoadCoords.x;
  // 2000m periodic phase so puddle shapes remain 100% seamless across 200m chunks
  float roadPhase = vRoadCoords.y * (6.28318530718 / 2000.0);

  #ifdef USE_MAP
    float texPuddle = texture2D(uPuddleMap, vMapUv).r;
  #else
    float texPuddle = 0.5;
  #endif

  float macroA = sin(roadPhase * 17.0 + roadU * 6.2831853 + 0.4) *
                 cos(roadPhase * 29.0 - roadU * 12.5663706 + 1.1);
  float macroB = sin(roadPhase * 53.0 - roadU * 18.8495559 + 2.3) * 0.55 +
                 cos(roadPhase * 97.0 + roadU * 12.5663706) * 0.35;
  float macroMask = clamp(0.47 + 0.35 * macroA + 0.24 * macroB, 0.0, 1.0);

  // Subtle pooling in the 4 highway tire wear ruts
  float ruts =
    exp(-pow((roadU - 0.21) / 0.055, 2.0)) +
    exp(-pow((roadU - 0.34) / 0.055, 2.0)) +
    exp(-pow((roadU - 0.66) / 0.055, 2.0)) +
    exp(-pow((roadU - 0.79) / 0.055, 2.0));
  ruts = min(1.0, ruts);

  // Preserve crisp visibility of painted road markings
  float isPaint = smoothstep(0.10, 0.24, max(diffuseColor.r, diffuseColor.g));

  float rawPuddle = texPuddle * 0.52 + macroMask * 0.44 + ruts * 0.26;
  wetPuddle = smoothstep(0.54, 0.74, rawPuddle) * (1.0 - isPaint * 0.74) * uWetness;

  // Wet asphalt porosity darkening (damp aggregate darkens, standing puddles darken deeper)
  float dampDarken = mix(1.0, mix(0.54, 0.88, isPaint), uWetness);
  float puddleDarken = mix(1.0, mix(0.70, 0.92, isPaint), wetPuddle);
  diffuseColor.rgb *= dampDarken * puddleDarken;
}`
      )
      .replace(
        '#include <roughnessmap_fragment>',
        `#include <roughnessmap_fragment>
if (uWetness > 0.001) {
  // Strong contrast: rough damp aggregate (~0.48-0.58) vs mirror-like puddles (~0.042)
  float dampRough = mix(roughnessFactor, 0.56 - 0.10 * uRainIntensity, uWetness * (1.0 - wetPuddle * 0.35));
  roughnessFactor = mix(dampRough, 0.042, wetPuddle);
}`
      )
      .replace(
        '#include <normal_fragment_maps>',
        `#include <normal_fragment_maps>
if (wetPuddle > 0.001) {
  // Flatten rough aggregate normals inside puddles for clean specular reflections
  normal = normalize(mix(normal, nonPerturbedNormal, wetPuddle * 0.94));
}`
      )
      .replace(
        '#include <clearcoat_normal_fragment_maps>',
        `#include <clearcoat_normal_fragment_maps>
vec2 wetRippleGrad = vec2(0.0);
#ifdef USE_CLEARCOAT
  if (wetPuddle > 0.02 && uRainIntensity > 0.02) {
    vec2 rippleUv = vec2(vRoadCoords.x * 16.0, vRoadCoords.y * 1.15);
    wetRippleGrad = wetRippleGradient(rippleUv, uTime);
    #ifdef USE_NORMALMAP_TANGENTSPACE
      float rAmp = 0.068 * wetPuddle * uRainIntensity;
      clearcoatNormal = normalize(clearcoatNormal + (tbn[0] * wetRippleGrad.x + tbn[1] * wetRippleGrad.y) * rAmp);
    #endif
  }
#endif`
      )
      .replace(
        '#include <lights_physical_fragment>',
        `#include <lights_physical_fragment>
#ifdef USE_CLEARCOAT
  if (uWetness > 0.001) {
    material.clearcoat = clamp(uWetness * 0.24 + wetPuddle * 0.94, 0.0, 1.0);
    material.clearcoatRoughness = clamp(max(mix(0.30, 0.0525, wetPuddle), 0.0525) + geometryRoughness, 0.0525, 1.0);
  } else {
    material.clearcoat = 0.0;
  }
#endif`
      )
      .replace(
        '#include <lights_fragment_end>',
        `#include <lights_fragment_end>
if (uWetness > 0.001) {
  #ifdef USE_CLEARCOAT
    vec3 wetN = geometryClearcoatNormal;
  #else
    vec3 wetN = geometryNormal;
  #endif
  float dotNV_wet = saturate(dot(wetN, geometryViewDir));
  float grazingWet = 1.0 - dotNV_wet;

  // 1. Half-res planar reflection blended inside puddles & grazing wet sheen,
  // with vertical anisotropic multi-tap light-streak elongation on damp aggregate.
  if (uPlanarStrength > 0.001 && vReflectionCoord.w > 0.001) {
    vec2 reflUv = vReflectionCoord.xy / vReflectionCoord.w;
    float uvEdge =
      smoothstep(0.0, 0.035, reflUv.x) * smoothstep(1.0, 0.965, reflUv.x) *
      smoothstep(0.0, 0.035, reflUv.y) * smoothstep(1.0, 0.965, reflUv.y);

    if (uvEdge > 0.001) {
      float dampFactor = 1.0 - wetPuddle;
      vec2 rippleOff = wetRippleGrad * (0.015 * wetPuddle * uRainIntensity);
      float microHoriz = sin(vRoadCoords.x * 165.0 + vRoadCoords.y * 14.0) * 0.0018 * dampFactor;
      vec2 baseUv = clamp(reflUv + rippleOff + vec2(microHoriz, 0.0), vec2(0.002), vec2(0.998));

      float streakSpan = (0.0025 + 0.024 * dampFactor) * clamp(uStreakElongation, 0.25, 2.5) * (0.35 + 0.65 * grazingWet);
      vec3 reflCenter = texture2D(uReflectionMap, baseUv).rgb;
      vec3 reflUp1 = texture2D(uReflectionMap, clamp(baseUv + vec2(0.0, streakSpan * 0.45), vec2(0.002), vec2(0.998))).rgb;
      vec3 reflDn1 = texture2D(uReflectionMap, clamp(baseUv - vec2(0.0, streakSpan * 0.45), vec2(0.002), vec2(0.998))).rgb;
      vec3 reflUp2 = texture2D(uReflectionMap, clamp(baseUv + vec2(0.0, streakSpan), vec2(0.002), vec2(0.998))).rgb;
      vec3 reflDn2 = texture2D(uReflectionMap, clamp(baseUv - vec2(0.0, streakSpan), vec2(0.002), vec2(0.998))).rgb;

      // Preserve crisp mirror inside puddles while stretching bright light columns vertically on damp bitumen
      vec3 blurredPlanar = reflCenter * 0.34 + (reflUp1 + reflDn1) * 0.22 + (reflUp2 + reflDn2) * 0.11;
      vec3 streakPeak = max(reflCenter, max(max(reflUp1, reflDn1) * 0.86, max(reflUp2, reflDn2) * 0.68));
      vec3 planarColor = mix(blurredPlanar, mix(reflCenter, streakPeak, 0.28 * dampFactor), wetPuddle * 0.78 + 0.22);

      float planarWeight = clamp(
        uPlanarStrength * uWetness * mix(0.28, 1.0, wetPuddle) * mix(0.42, 1.0, grazingWet) * uvEdge,
        0.0,
        1.0
      );

      #ifdef USE_CLEARCOAT
        vec3 ccFresnelWet = F_Schlick(material.clearcoatF0, material.clearcoatF90, dotNV_wet);
        clearcoatSpecularIndirect = mix(clearcoatSpecularIndirect, planarColor * ccFresnelWet, planarWeight);
      #else
        vec3 baseFresnelWet = F_Schlick(vec3(0.04), 1.0, dotNV_wet);
        reflectedLight.indirectSpecular = mix(reflectedLight.indirectSpecular, planarColor * baseFresnelWet, planarWeight);
      #endif
    }
  }

  // 2. Anisotropic vertical specular light streaks from directional sun/moon, headlights & point lights
  if (uStreakIntensity > 0.001) {
    vec3 tRaw = geometryViewDir - wetN * dot(wetN, geometryViewDir);
    float tLen = length(tRaw);
    vec3 fallbackT = abs(wetN.z) < 0.9 ? vec3(0.0, 0.0, 1.0) : vec3(1.0, 0.0, 0.0);
    vec3 T_view = tLen > 0.0005 ? tRaw / tLen : normalize(cross(wetN, fallbackT));
    vec3 bRaw = cross(wetN, T_view);
    vec3 B_side = length(bRaw) > 0.0005 ? normalize(bRaw) : vec3(1.0, 0.0, 0.0);

    float alphaAlong = mix(0.46, 0.15, wetPuddle) * clamp(uStreakElongation, 0.25, 2.5);
    float alphaAcross = mix(0.048, 0.022, wetPuddle);
    float streakGain = uWetness * uStreakIntensity * (0.32 + 0.68 * grazingWet) * mix(0.45, 1.0, wetPuddle);
    vec3 streakSpecAccum = vec3(0.0);
    IncidentLight streakLight;

    #if NUM_DIR_LIGHTS > 0
      for (int i = 0; i < NUM_DIR_LIGHTS; i++) {
        getDirectionalLightInfo(directionalLights[i], streakLight);
        if (streakLight.visible) {
          float lobe = wetAnisotropicStreak(streakLight.direction, geometryViewDir, wetN, T_view, B_side, alphaAlong, alphaAcross);
          streakSpecAccum += streakLight.color * lobe;
        }
      }
    #endif

    #if NUM_SPOT_LIGHTS > 0
      for (int i = 0; i < NUM_SPOT_LIGHTS; i++) {
        getSpotLightInfo(spotLights[i], geometryPosition, streakLight);
        if (streakLight.visible) {
          float lobe = wetAnisotropicStreak(streakLight.direction, geometryViewDir, wetN, T_view, B_side, alphaAlong * 1.15, alphaAcross * 1.1);
          streakSpecAccum += streakLight.color * lobe * 1.35;
        }
      }
    #endif

    #if NUM_POINT_LIGHTS > 0
      for (int i = 0; i < NUM_POINT_LIGHTS; i++) {
        getPointLightInfo(pointLights[i], geometryPosition, streakLight);
        if (streakLight.visible) {
          float lobe = wetAnisotropicStreak(streakLight.direction, geometryViewDir, wetN, T_view, B_side, alphaAlong, alphaAcross);
          streakSpecAccum += streakLight.color * lobe * 1.25;
        }
      }
    #endif

    // Subtle rhythmic highway overhead lamp reflection columns along wet road at dusk/night
    if (uStreetlightFactor > 0.01) {
      float periodS = 40.0;
      float sPhase = fract(vRoadCoords.y / periodS);
      float lampPulse = exp(-pow((sPhase - 0.5) / 0.24, 2.0));
      float sideL = exp(-pow((vRoadCoords.x - 0.14) / 0.11, 2.0));
      float sideR = exp(-pow((vRoadCoords.x - 0.86) / 0.11, 2.0));
      float microBreakup = 0.65 + 0.35 * sin(vRoadCoords.y * 1.7 + vRoadCoords.x * 42.0);
      streakSpecAccum += vec3(1.15, 0.82, 0.45) * (sideL + sideR) * lampPulse * microBreakup * uStreetlightFactor * 0.22;
    }

    #ifdef USE_CLEARCOAT
      clearcoatSpecularDirect += streakSpecAccum * streakGain;
    #else
      reflectedLight.directSpecular += streakSpecAccum * streakGain;
    #endif
  }
}`
      );
  };

  return uniforms;
}
