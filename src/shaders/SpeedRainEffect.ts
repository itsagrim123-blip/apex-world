import { BlendFunction, Effect, EffectAttribute } from 'postprocessing';
import * as THREE from 'three';

const SPEED_RAIN_FRAGMENT_SHADER = /* glsl */ `
uniform float uSpeedFactor;
uniform float uRainFactor;
uniform float uTime;
uniform float uAspect;

float srHash21(vec2 p) {
  p = fract(p * vec2(123.34, 456.21));
  p += dot(p, p + 45.32);
  return fract(p.x * p.y);
}

vec3 srDropletLayer(vec2 uv, float scale, float speedTilt, float timeSec) {
  // Returns (offsetX, offsetY, dropMask)
  vec2 st = uv * vec2(scale * uAspect, scale);
  st.y += timeSec * (0.28 + speedTilt * 0.65);

  vec2 cell = floor(st);
  vec2 gv = fract(st) - 0.5;
  float r1 = srHash21(cell);
  float r2 = srHash21(cell + 17.31);

  // Keep lens droplets fairly sparse so center view remains crisp
  if (r1 < 0.62) {
    return vec3(0.0);
  }

  vec2 center = vec2((r1 - 0.81) * 1.4, (r2 - 0.5) * 0.55);
  vec2 d = gv - center;

  // Elongate droplets slightly downward / outward at high speed
  float stretch = mix(1.25, 2.6, speedTilt);
  vec2 dBead = vec2(d.x, d.y / stretch);
  float beadDist = length(dBead);
  float radius = 0.11 + r2 * 0.06;
  float beadMask = smoothstep(radius, radius * 0.35, beadDist);

  // Subtle upward trailing streak behind droplet
  float trailX = smoothstep(radius * 0.55, 0.0, abs(d.x));
  float trailY = smoothstep(0.0, 0.08, d.y) * smoothstep(0.42 + speedTilt * 0.28, 0.05, d.y);
  float trailMask = trailX * trailY * 0.42;

  float mask = clamp(beadMask + trailMask, 0.0, 1.0);
  vec2 normalOffset = dBead * beadMask * 1.65 + vec2(d.x, -0.04) * trailMask * 0.4;
  return vec3(normalOffset, mask);
}

void mainImage(const in vec4 inputColor, const in vec2 uv, out vec4 outputColor) {
  vec2 centered = uv - 0.5;
  vec2 aspectCentered = centered * vec2(uAspect, 1.0);
  float radialDist = length(aspectCentered);
  float edgeMask = smoothstep(0.32, 0.92, radialDist);

  vec3 col = inputColor.rgb;

  // 1. Subtle micro-droplet lens streaks when raining
  if (uRainFactor > 0.005) {
    vec2 flowDir = radialDist > 0.04 ? normalize(centered) : vec2(0.0, 1.0);
    // Rotate UVs gently toward radial streak flow at high speed
    float streakBias = uSpeedFactor * 0.65;
    vec2 lensUv = mix(uv, uv - flowDir * 0.025 * radialDist, streakBias);

    vec3 layerA = srDropletLayer(lensUv, 14.0, uSpeedFactor, uTime);
    vec3 layerB = srDropletLayer(lensUv + vec2(0.37, 0.19), 22.0, uSpeedFactor, uTime * 1.32);

    vec2 dropOffset = (layerA.xy + layerB.xy * 0.72) * 0.016 * uRainFactor;
    float dropMask = clamp(layerA.z + layerB.z * 0.78, 0.0, 1.0) * uRainFactor;

    // Fade droplets slightly in the dead center for clear visibility of road apex
    float centerProtect = smoothstep(0.12, 0.58, radialDist);
    dropMask *= mix(0.32, 1.0, centerProtect);
    dropOffset *= mix(0.32, 1.0, centerProtect);

    if (dropMask > 0.002) {
      vec2 refractUv = clamp(uv - dropOffset, vec2(0.001), vec2(0.999));
      vec3 refracted = texture2D(inputBuffer, refractUv).rgb;
      // Gentle bright rim on droplet edges
      float glint = length(dropOffset) * 14.0;
      col = mix(col, refracted + vec3(0.10, 0.13, 0.16) * glint, dropMask * 0.85);
    }
  }

  // 2. Radial screen-edge speed blur + speed-line vignette above 180 km/h
  if (uSpeedFactor > 0.005 && edgeMask > 0.002) {
    float blurWeight = uSpeedFactor * edgeMask;
    vec2 radialStep = centered * (0.024 * blurWeight);

    vec3 blurAccum = col;
    float totalW = 1.0;
    for (int i = 1; i <= 5; i++) {
      float fi = float(i) / 5.0;
      float w = 1.0 - fi * 0.45;
      vec2 sampleUv = clamp(uv - radialStep * fi, vec2(0.001), vec2(0.999));
      blurAccum += texture2D(inputBuffer, sampleUv).rgb * w;
      totalW += w;
    }
    vec3 blurred = blurAccum / totalW;
    col = mix(col, blurred, clamp(blurWeight * 0.72, 0.0, 0.72));

    // Subtle angular radial speed lines along outer periphery
    float angle = atan(aspectCentered.y, aspectCentered.x);
    float lineWaveA = sin(angle * 84.0 + floor(uTime * 22.0) * 1.7);
    float lineWaveB = cos(angle * 138.0 - floor(uTime * 31.0) * 2.3);
    float speedLines = smoothstep(0.76, 0.99, lineWaveA * 0.55 + lineWaveB * 0.45);
    float outerBand = smoothstep(0.48, 0.96, radialDist);
    col += vec3(0.65, 0.78, 0.95) * speedLines * outerBand * uSpeedFactor * 0.095;

    // Subtle dark peripheral speed-tunnel focus vignette
    col *= 1.0 - outerBand * uSpeedFactor * 0.18;
  }

  outputColor = vec4(col, inputColor.a);
}
`;

export class SpeedRainEffect extends Effect {
  constructor() {
    super('SpeedRainEffect', SPEED_RAIN_FRAGMENT_SHADER, {
      attributes: EffectAttribute.CONVOLUTION,
      blendFunction: BlendFunction.NORMAL,
      uniforms: new Map<string, THREE.Uniform>([
        ['uSpeedFactor', new THREE.Uniform(0)],
        ['uRainFactor', new THREE.Uniform(0)],
        ['uTime', new THREE.Uniform(0)],
        ['uAspect', new THREE.Uniform(16 / 9)],
      ]),
    });
  }

  public setParams(
    speedKmh: number,
    isRaining: boolean,
    rainIntensity: number,
    timeSec: number,
    aspect: number
  ): void {
    const speedNorm = THREE.MathUtils.clamp((speedKmh - 180) / 160, 0, 1);
    const smoothSpeed = speedNorm * speedNorm * (3 - 2 * speedNorm);
    const rainFactor = isRaining ? THREE.MathUtils.clamp(rainIntensity, 0, 1) : 0;

    this.uniforms.get('uSpeedFactor')!.value = smoothSpeed;
    this.uniforms.get('uRainFactor')!.value = rainFactor;
    this.uniforms.get('uTime')!.value = timeSec;
    this.uniforms.get('uAspect')!.value = Math.max(0.5, aspect);
  }
}
