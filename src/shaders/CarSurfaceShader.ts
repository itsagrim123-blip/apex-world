import * as THREE from 'three';

export interface PaintFlakeAndRainUniforms {
  uTime: { value: number };
  uSpeedMs: { value: number };
  uRainBeading: { value: number };
  uFlakeStrength: { value: number };
  uFlakeScale: { value: number };
}

export interface PaintFlakeAndRainHandle {
  uniforms: PaintFlakeAndRainUniforms;
  setParams: (params: {
    timeSec: number;
    speedMs: number;
    rainBeading: number;
    flakeStrength?: number;
    flakeScale?: number;
  }) => void;
}

export interface WindshieldRainUniforms {
  uSpeedMs: { value: number };
  uRainIntensity: { value: number };
  uBeadingEnabled: { value: number };
  uTime: { value: number };
}

export interface WindshieldRainHandle {
  uniforms: WindshieldRainUniforms;
  setParams: (params: {
    timeSec: number;
    speedMs: number;
    rainIntensity: number;
    beadingEnabled: boolean;
  }) => void;
}

/**
 * Shared GLSL helper for wind-sheared droplets and upward-racing water streaks.
 * Returns vec4(gradU, gradV, beadMask, streakTrailMask).
 */
export const WINDSHIELD_RAIN_GLSL_COMMON = /* glsl */ `
vec3 wsHash32(vec2 p) {
  vec3 p3 = fract(vec3(p.xyx) * vec3(0.1031, 0.1030, 0.0973));
  p3 += dot(p3, p3.yzx + 33.33);
  return fract((p3.xxy + p3.yzz) * p3.zyx);
}

vec4 wsRainLayer(vec2 coord, float scale, float speedMs, float timeSec, float density) {
  float windNorm = smoothstep(3.0, 58.0, speedMs);
  float flowRate = mix(-0.14, 2.85, windNorm);
  // Subtle lateral turbulence wiggle at high aerodynamic speeds
  float wobble = sin(coord.y * 11.0 + timeSec * 7.5) * 0.025 * windNorm;
  vec2 st = vec2(coord.x + wobble, coord.y) * scale;
  st.y -= timeSec * flowRate;

  vec2 cell = floor(st);
  vec2 gv = fract(st) - 0.5;

  vec3 rnd = wsHash32(cell);
  if (rnd.x > density) {
    return vec4(0.0);
  }

  // Per-cell phase drift so beads slide at organically varied rates
  float cellSlide = fract(timeSec * (0.12 + rnd.z * 0.25) * (0.25 + windNorm) + rnd.y) - 0.5;
  vec2 center = vec2((rnd.y - 0.5) * 0.56, cellSlide * 0.48);
  vec2 d = gv - center;

  float stretch = mix(1.15, 2.95, windNorm);
  vec2 dBead = vec2(d.x, d.y / stretch);
  float dist = length(dBead);
  float radius = mix(0.16, 0.11, windNorm) + rnd.z * 0.06;

  float beadMask = smoothstep(radius, radius * 0.22, dist);
  vec2 grad = (dist > 0.0001) ? (dBead / max(radius, 0.001)) * beadMask : vec2(0.0);

  // Tapering wet trail left behind fast upward-racing droplets (toward -st.y / cowl side)
  float trailLen = mix(0.12, 0.72, windNorm);
  float trailX = smoothstep(radius * 0.72, 0.0, abs(d.x));
  float trailY = smoothstep(0.0, -0.05, d.y) * smoothstep(-trailLen, -0.04, d.y);
  float trailMask = trailX * trailY * (0.28 + 0.55 * windNorm);

  // Subtle narrow rivulet edges on trails
  vec2 trailGrad = vec2(d.x * 2.2, 0.12) * trailMask * 0.45;
  return vec4(grad + trailGrad, beadMask, trailMask);
}

vec4 evaluateWindshieldRain(vec2 glassCoord, float speedMs, float rainIntensity, float timeSec) {
  if (rainIntensity <= 0.005) return vec4(0.0);

  float densityA = mix(0.28, 0.72, rainIntensity);
  float densityB = mix(0.34, 0.85, rainIntensity);

  vec4 layerA = wsRainLayer(glassCoord, 9.5, speedMs, timeSec, densityA);
  vec4 layerB = wsRainLayer(glassCoord + vec2(0.37, 0.61), 19.0, speedMs * 0.82, timeSec * 1.24, densityB);
  vec4 layerC = wsRainLayer(glassCoord + vec2(0.71, 0.19), 34.0, speedMs * 0.45, timeSec * 0.75, densityB * 0.9);

  vec2 totalGrad = layerA.xy * 1.15 + layerB.xy * 0.8 + layerC.xy * 0.48;
  float totalBead = clamp(layerA.z + layerB.z * 0.75 + layerC.z * 0.5, 0.0, 1.0);
  float totalTrail = clamp(layerA.w + layerB.w * 0.72, 0.0, 1.0);

  return vec4(totalGrad * rainIntensity, totalBead * rainIntensity, totalTrail * rainIntensity);
}
`;

/**
 * Hooks a Three.js `MeshPhysicalMaterial` car paint material to add:
 * 1. Object-space (`vLocalCarPos`) 3D metallic micro-flake normal/roughness sparkle with
 *    zero UV seams and `fwidth`-based mip anti-aliasing.
 * 2. Dynamic triplanar raindrop beading domes (`uRainBeading`) across body curves that
 *    distort clearcoat reflections and tighten local droplet specular sharpness while
 *    preserving ModularKitSystem clearcoat, iridescence, and sheen.
 */
export function applyPaintFlakeAndRainShader(
  paintMat: THREE.MeshPhysicalMaterial
): PaintFlakeAndRainHandle {
  const uniforms: PaintFlakeAndRainUniforms = {
    uTime: { value: 0 },
    uSpeedMs: { value: 0 },
    uRainBeading: { value: 0 },
    uFlakeStrength: { value: 1.0 },
    uFlakeScale: { value: 235.0 },
  };

  paintMat.customProgramCacheKey = () => 'car-paint-flake-rain-v1';
  paintMat.onBeforeCompile = (shader) => {
    shader.uniforms.uTime = uniforms.uTime;
    shader.uniforms.uSpeedMs = uniforms.uSpeedMs;
    shader.uniforms.uRainBeading = uniforms.uRainBeading;
    shader.uniforms.uFlakeStrength = uniforms.uFlakeStrength;
    shader.uniforms.uFlakeScale = uniforms.uFlakeScale;

    shader.vertexShader = shader.vertexShader
      .replace(
        '#include <common>',
        `#include <common>
varying vec3 vLocalCarPos;
varying vec3 vLocalCarNormal;
varying vec3 vCarRightView;
varying vec3 vCarUpView;
varying vec3 vCarFwdView;`
      )
      .replace(
        '#include <beginnormal_vertex>',
        `#include <beginnormal_vertex>
vLocalCarNormal = normalize(objectNormal);
vCarRightView = normalize(normalMatrix * vec3(1.0, 0.0, 0.0));
vCarUpView = normalize(normalMatrix * vec3(0.0, 1.0, 0.0));
vCarFwdView = normalize(normalMatrix * vec3(0.0, 0.0, 1.0));`
      )
      .replace(
        '#include <begin_vertex>',
        `#include <begin_vertex>
vLocalCarPos = transformed;`
      );

    shader.fragmentShader = shader.fragmentShader
      .replace(
        '#include <common>',
        `#include <common>
uniform float uTime;
uniform float uSpeedMs;
uniform float uRainBeading;
uniform float uFlakeStrength;
uniform float uFlakeScale;

varying vec3 vLocalCarPos;
varying vec3 vLocalCarNormal;
varying vec3 vCarRightView;
varying vec3 vCarUpView;
varying vec3 vCarFwdView;

vec3 carHash33(vec3 p) {
  p = vec3(
    dot(p, vec3(127.1, 311.7, 74.7)),
    dot(p, vec3(269.5, 183.3, 246.1)),
    dot(p, vec3(113.5, 271.9, 124.6))
  );
  return fract(sin(p) * 43758.5453123);
}

void evalCarMicroFlakes(vec3 localPos, float scale, out vec3 flakeGradLocal, out float sparkle) {
  vec3 sp = localPos * scale;
  vec3 cell = floor(sp);
  vec3 f = fract(sp) - 0.5;
  vec3 rnd = carHash33(cell);
  // Radial falloff inside cellular flake grain
  float d = length(f - (rnd - 0.5) * 0.45);
  float grain = smoothstep(0.48, 0.08, d);
  vec3 tilt = (rnd * 2.0 - 1.0);
  flakeGradLocal = tilt * grain;
  sparkle = grain * smoothstep(0.58, 0.98, rnd.z);
}

vec3 carBead2D(vec2 uv, float scale, vec2 flowVel, float timeSec, out float maskOut) {
  vec2 st = uv * scale - flowVel * timeSec;
  vec2 cell = floor(st);
  vec2 gv = fract(st) - 0.5;
  vec3 rnd = carHash33(vec3(cell, 13.7));
  if (rnd.x < 0.36) {
    maskOut = 0.0;
    return vec3(0.0);
  }
  vec2 center = (rnd.yz - 0.5) * 0.48;
  vec2 d = gv - center;
  float r = 0.14 + rnd.x * 0.09;
  float dist = length(d);
  float mask = smoothstep(r, r * 0.2, dist);
  maskOut = mask;
  vec2 g = (dist > 0.0001) ? (d / max(r, 0.001)) * mask : vec2(0.0);
  return vec3(g, mask);
}

void evalCarBodyRainBeads(vec3 localPos, vec3 localN, float speedMs, float timeSec, out vec3 gradLocal, out float beadMask) {
  vec3 absN = abs(localN);
  vec3 w = pow(absN, vec3(4.0));
  w /= max(w.x + w.y + w.z, 0.0001);

  float windNorm = smoothstep(5.0, 62.0, speedMs);
  float shearZ = mix(0.02, 0.72, windNorm);
  float gravY = mix(0.04, 0.01, windNorm);

  float mTopA = 0.0;
  float mTopB = 0.0;
  vec3 bTopA = carBead2D(localPos.xz, 13.5, vec2(0.0, shearZ), timeSec, mTopA);
  vec3 bTopB = carBead2D(localPos.xz + vec2(0.31, 0.17), 27.0, vec2(0.0, shearZ * 0.45), timeSec, mTopB);

  float mSideA = 0.0;
  float mSideB = 0.0;
  vec3 bSideA = carBead2D(localPos.zy, 13.5, vec2(shearZ, -gravY), timeSec, mSideA);
  vec3 bSideB = carBead2D(localPos.zy + vec2(0.19, 0.43), 27.0, vec2(shearZ * 0.5, -gravY * 0.5), timeSec, mSideB);

  float mFront = 0.0;
  vec3 bFront = carBead2D(localPos.xy, 15.0, vec2(0.0, -gravY), timeSec, mFront);

  vec3 gTop = vec3(bTopA.x + bTopB.x * 0.65, 0.0, bTopA.y + bTopB.y * 0.65);
  vec3 gSide = vec3(0.0, bSideA.y + bSideB.y * 0.65, bSideA.x + bSideB.x * 0.65);
  vec3 gFront = vec3(bFront.x, bFront.y, 0.0);

  gradLocal = gTop * w.y + gSide * w.x + gFront * w.z;
  beadMask = clamp(
    max(mTopA, mTopB * 0.8) * w.y +
    max(mSideA, mSideB * 0.8) * w.x +
    mFront * w.z,
    0.0,
    1.0
  );
}`
      )
      .replace(
        '#include <color_fragment>',
        `#include <color_fragment>
vec3 flakeGradLocal = vec3(0.0);
float flakeSparkle = 0.0;
float flakeAa = 0.0;
if (uFlakeStrength > 0.001) {
  float span = length(fwidth(vLocalCarPos));
  flakeAa = 1.0 - smoothstep(0.0035, 0.026, span);
  if (flakeAa > 0.005) {
    vec3 fgA = vec3(0.0);
    vec3 fgB = vec3(0.0);
    float spA = 0.0;
    float spB = 0.0;
    evalCarMicroFlakes(vLocalCarPos, uFlakeScale, fgA, spA);
    evalCarMicroFlakes(vLocalCarPos + vec3(0.13, 0.27, 0.41), uFlakeScale * 0.58, fgB, spB);
    flakeGradLocal = fgA * 0.68 + fgB * 0.52;
    flakeSparkle = clamp(spA * 0.72 + spB * 0.58, 0.0, 1.0);
  }
}

vec3 beadGradLocal = vec3(0.0);
float carBeadMask = 0.0;
if (uRainBeading > 0.005) {
  float beadAa = 1.0 - smoothstep(0.015, 0.095, length(fwidth(vLocalCarPos)));
  if (beadAa > 0.005) {
    evalCarBodyRainBeads(vLocalCarPos, normalize(vLocalCarNormal), uSpeedMs, uTime, beadGradLocal, carBeadMask);
    beadGradLocal *= beadAa * uRainBeading;
    carBeadMask *= beadAa * uRainBeading;
  }
}`
      )
      .replace(
        '#include <metalnessmap_fragment>',
        `#include <metalnessmap_fragment>
float flakeFactor = uFlakeStrength * flakeAa * mix(0.16, 1.0, smoothstep(0.28, 0.70, metalnessFactor));
if (flakeFactor > 0.005) {
  diffuseColor.rgb *= 1.0 + flakeSparkle * 0.14 * flakeFactor;
  roughnessFactor = clamp(roughnessFactor - flakeSparkle * 0.055 * flakeFactor, 0.04, 1.0);
}`
      )
      .replace(
        '#include <normal_fragment_maps>',
        `#include <normal_fragment_maps>
if (flakeFactor > 0.005) {
  vec3 flakeView = vCarRightView * flakeGradLocal.x + vCarUpView * flakeGradLocal.y + vCarFwdView * flakeGradLocal.z;
  vec3 flakeSurfGrad = flakeView - normal * dot(flakeView, normal);
  normal = normalize(normal - flakeSurfGrad * (0.14 * flakeFactor));
}
if (carBeadMask > 0.005) {
  vec3 beadViewN = vCarRightView * beadGradLocal.x + vCarUpView * beadGradLocal.y + vCarFwdView * beadGradLocal.z;
  vec3 beadSurfN = beadViewN - normal * dot(beadViewN, normal);
  normal = normalize(normal - beadSurfN * 0.22);
}`
      )
      .replace(
        '#include <clearcoat_normal_fragment_maps>',
        `#include <clearcoat_normal_fragment_maps>
#ifdef USE_CLEARCOAT
  if (carBeadMask > 0.005) {
    vec3 beadViewCC = vCarRightView * beadGradLocal.x + vCarUpView * beadGradLocal.y + vCarFwdView * beadGradLocal.z;
    vec3 beadSurfCC = beadViewCC - clearcoatNormal * dot(beadViewCC, clearcoatNormal);
    clearcoatNormal = normalize(clearcoatNormal - beadSurfCC * 0.58);
  }
#endif`
      )
      .replace(
        '#include <lights_physical_fragment>',
        `#include <lights_physical_fragment>
#ifdef USE_CLEARCOAT
  if (carBeadMask > 0.005) {
    material.clearcoat = clamp(mix(material.clearcoat, 1.0, carBeadMask * 0.85), 0.0, 1.0);
    material.clearcoatRoughness = clamp(mix(material.clearcoatRoughness, 0.0525 + geometryRoughness, carBeadMask * 0.9), 0.0525, 1.0);
  }
#endif`
      );
  };

  paintMat.needsUpdate = true;

  return {
    uniforms,
    setParams: ({ timeSec, speedMs, rainBeading, flakeStrength, flakeScale }) => {
      uniforms.uTime.value = timeSec;
      uniforms.uSpeedMs.value = Math.max(0, speedMs);
      uniforms.uRainBeading.value = THREE.MathUtils.clamp(rainBeading, 0, 1);
      if (flakeStrength !== undefined) {
        uniforms.uFlakeStrength.value = THREE.MathUtils.clamp(flakeStrength, 0, 2);
      }
      if (flakeScale !== undefined) {
        uniforms.uFlakeScale.value = Math.max(40, flakeScale);
      }
    },
  };
}

/**
 * Hooks a Three.js `MeshPhysicalMaterial` windshield/canopy glass material to render
 * animated wind-sheared raindrop beads and upward-racing water streaks toward the roofline
 * in local windshield coordinates (zero `needsUpdate` calls per frame).
 */
export function applyWindshieldRainShader(
  glassMat: THREE.MeshPhysicalMaterial
): WindshieldRainHandle {
  const uniforms: WindshieldRainUniforms = {
    uSpeedMs: { value: 0 },
    uRainIntensity: { value: 0 },
    uBeadingEnabled: { value: 1 },
    uTime: { value: 0 },
  };

  glassMat.customProgramCacheKey = () => 'windshield-rain-streaks-v1';
  glassMat.onBeforeCompile = (shader) => {
    shader.uniforms.uSpeedMs = uniforms.uSpeedMs;
    shader.uniforms.uRainIntensity = uniforms.uRainIntensity;
    shader.uniforms.uBeadingEnabled = uniforms.uBeadingEnabled;
    shader.uniforms.uTime = uniforms.uTime;

    shader.vertexShader = shader.vertexShader
      .replace(
        '#include <common>',
        `#include <common>
varying vec3 vGlassLocalPos;
varying vec3 vGlassLocalNormal;
varying vec3 vGlassRightView;
varying vec3 vGlassUpView;
varying vec3 vGlassFwdView;`
      )
      .replace(
        '#include <beginnormal_vertex>',
        `#include <beginnormal_vertex>
vGlassLocalNormal = normalize(objectNormal);
vGlassRightView = normalize(normalMatrix * vec3(1.0, 0.0, 0.0));
vGlassUpView = normalize(normalMatrix * vec3(0.0, 1.0, 0.0));
vGlassFwdView = normalize(normalMatrix * vec3(0.0, 0.0, 1.0));`
      )
      .replace(
        '#include <begin_vertex>',
        `#include <begin_vertex>
vGlassLocalPos = transformed;`
      );

    shader.fragmentShader = shader.fragmentShader
      .replace(
        '#include <common>',
        `#include <common>
uniform float uSpeedMs;
uniform float uRainIntensity;
uniform float uBeadingEnabled;
uniform float uTime;

varying vec3 vGlassLocalPos;
varying vec3 vGlassLocalNormal;
varying vec3 vGlassRightView;
varying vec3 vGlassUpView;
varying vec3 vGlassFwdView;
${WINDSHIELD_RAIN_GLSL_COMMON}`
      )
      .replace(
        '#include <color_fragment>',
        `#include <color_fragment>
vec4 wsRain = vec4(0.0);
float effGlassRain = uRainIntensity * step(0.1, uBeadingEnabled);
if (effGlassRain > 0.005) {
  // Engine glass PlaneGeometry faces local +Z (-Y is rear); teardrop canopy flows along +Z & +Y toward roofline
  vec2 glassCoord = abs(vGlassLocalNormal.z) > 0.85
    ? vec2(vGlassLocalPos.x, -vGlassLocalPos.y)
    : vec2(vGlassLocalPos.x * 1.15, vGlassLocalPos.z + (vGlassLocalPos.y - 0.7) * 0.55);
  wsRain = evaluateWindshieldRain(glassCoord, uSpeedMs, effGlassRain, uTime);
  float dropDensity = clamp(wsRain.z + wsRain.w * 0.75, 0.0, 1.0);
  // Subtle crisp bead rim visibility without tinting/fogging driving sightlines
  diffuseColor.a = clamp(diffuseColor.a + dropDensity * 0.22, 0.0, 0.94);
  diffuseColor.rgb = mix(diffuseColor.rgb, vec3(0.55, 0.68, 0.82), dropDensity * 0.25);
}`
      )
      .replace(
        '#include <normal_fragment_maps>',
        `#include <normal_fragment_maps>
if (effGlassRain > 0.005) {
  vec3 gLocal = vec3(wsRain.x, wsRain.y * 0.45, wsRain.y);
  vec3 gView = vGlassRightView * gLocal.x + vGlassUpView * gLocal.y + vGlassFwdView * gLocal.z;
  vec3 gSurf = gView - normal * dot(gView, normal);
  normal = normalize(normal - gSurf * 0.48);
}`
      )
      .replace(
        '#include <clearcoat_normal_fragment_maps>',
        `#include <clearcoat_normal_fragment_maps>
#ifdef USE_CLEARCOAT
  if (effGlassRain > 0.005) {
    vec3 gLocalCC = vec3(wsRain.x, wsRain.y * 0.45, wsRain.y);
    vec3 gViewCC = vGlassRightView * gLocalCC.x + vGlassUpView * gLocalCC.y + vGlassFwdView * gLocalCC.z;
    vec3 gSurfCC = gViewCC - clearcoatNormal * dot(gViewCC, clearcoatNormal);
    clearcoatNormal = normalize(clearcoatNormal - gSurfCC * 0.72);
  }
#endif`
      )
      .replace(
        '#include <lights_physical_fragment>',
        `#include <lights_physical_fragment>
#ifdef USE_CLEARCOAT
  if (effGlassRain > 0.005) {
    float dropMask = clamp(wsRain.z + wsRain.w * 0.6, 0.0, 1.0);
    material.clearcoat = clamp(mix(material.clearcoat, 1.0, dropMask), 0.0, 1.0);
    material.clearcoatRoughness = clamp(mix(material.clearcoatRoughness, 0.0525, dropMask), 0.0525, 1.0);
  }
#endif`
      );
  };

  glassMat.needsUpdate = true;

  return {
    uniforms,
    setParams: ({ timeSec, speedMs, rainIntensity, beadingEnabled }) => {
      uniforms.uTime.value = timeSec;
      uniforms.uSpeedMs.value = Math.max(0, speedMs);
      uniforms.uRainIntensity.value = THREE.MathUtils.clamp(rainIntensity, 0, 1);
      uniforms.uBeadingEnabled.value = beadingEnabled ? 1.0 : 0.0;
    },
  };
}
