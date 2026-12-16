import { BlendFunction, Effect, EffectAttribute } from 'postprocessing';
import * as THREE from 'three';

const ANAMORPHIC_GLARE_FRAGMENT_SHADER = /* glsl */ `
uniform float uThreshold;
uniform float uIntensity;
uniform float uStreakLength;
uniform vec2 uTexelSize;
uniform vec3 uTint;

float agLuma(vec3 c) {
  return dot(c, vec3(0.2126, 0.7152, 0.0722));
}

vec3 agExtractHighlight(vec3 sampleCol, float threshold) {
  float lum = agLuma(sampleCol);
  float excess = max(0.0, lum - threshold);
  if (excess <= 0.0001) {
    return vec3(0.0);
  }
  // Soft saturation knee keeps sun highlights refined instead of blowing out full width
  float compressed = excess / (1.0 + excess * 0.22);
  return sampleCol * (compressed / max(lum, 0.0001));
}

void mainImage(const in vec4 inputColor, const in vec2 uv, out vec4 outputColor) {
  vec3 streakAccum = agExtractHighlight(inputColor.rgb, uThreshold) * 0.34;
  float weightSum = 0.34;

  // 8 symmetric horizontal tap pairs with quadratic bilinear spacing for smooth anamorphic streaks
  float stepScale = uTexelSize.x * max(0.25, uStreakLength);
  float verticalJitter = uTexelSize.y * 0.45;

  for (int i = 0; i < 8; i++) {
    float fi = float(i + 1) / 8.0;
    float offsetPx = 1.5 + float(i * i) * 1.85;
    float dx = offsetPx * stepScale;
    float dy = (mod(float(i), 2.0) - 0.5) * verticalJitter;
    float w = exp(-fi * 2.55);

    vec2 uvRight = clamp(uv + vec2(dx, dy), vec2(0.001), vec2(0.999));
    vec2 uvLeft = clamp(uv + vec2(-dx, -dy), vec2(0.001), vec2(0.999));

    vec3 rCol = agExtractHighlight(texture2D(inputBuffer, uvRight).rgb, uThreshold);
    vec3 lCol = agExtractHighlight(texture2D(inputBuffer, uvLeft).rgb, uThreshold);

    streakAccum += (rCol + lCol) * w;
    weightSum += 2.0 * w;
  }

  vec3 streak = (streakAccum / max(weightSum, 0.001)) * mix(vec3(1.0), uTint, 0.62);
  vec3 finalCol = inputColor.rgb + streak * uIntensity;
  outputColor = vec4(finalCol, inputColor.a);
}
`;

export interface AnamorphicGlareParams {
  threshold: number;
  intensity: number;
  streakLength: number;
  tint?: THREE.ColorRepresentation;
}

/**
 * Isolated CONVOLUTION horizontal anamorphic streak effect triggered strictly on ultra-bright
 * HDR highlights (> ~1.8 luminance such as headlights, sun glare, and highway gantries).
 * Always place in its own dedicated EffectPass.
 */
export class AnamorphicGlareEffect extends Effect {
  private readonly texelSize = new THREE.Vector2(1 / 1280, 1 / 720);
  private readonly tintColor = new THREE.Color(0.55, 0.78, 1.0);

  constructor() {
    super('AnamorphicGlareEffect', ANAMORPHIC_GLARE_FRAGMENT_SHADER, {
      attributes: EffectAttribute.CONVOLUTION,
      blendFunction: BlendFunction.NORMAL,
      uniforms: new Map<string, THREE.Uniform>([
        ['uThreshold', new THREE.Uniform(1.82)],
        ['uIntensity', new THREE.Uniform(0.88)],
        ['uStreakLength', new THREE.Uniform(1.0)],
        ['uTexelSize', new THREE.Uniform(new THREE.Vector2(1 / 1280, 1 / 720))],
        ['uTint', new THREE.Uniform(new THREE.Color(0.55, 0.78, 1.0))],
      ]),
    });
    this.uniforms.get('uTexelSize')!.value = this.texelSize;
    this.uniforms.get('uTint')!.value = this.tintColor;
  }

  public override setSize(width: number, height: number): void {
    const safeW = Math.max(1, width);
    const safeH = Math.max(1, height);
    this.texelSize.set(1 / safeW, 1 / safeH);
  }

  public setParams(params: Partial<AnamorphicGlareParams>): void {
    if (params.threshold !== undefined) {
      this.uniforms.get('uThreshold')!.value = Math.max(0.5, params.threshold);
    }
    if (params.intensity !== undefined) {
      this.uniforms.get('uIntensity')!.value = Math.max(0, params.intensity);
    }
    if (params.streakLength !== undefined) {
      this.uniforms.get('uStreakLength')!.value = THREE.MathUtils.clamp(
        params.streakLength,
        0.25,
        2.5
      );
    }
    if (params.tint !== undefined) {
      this.tintColor.set(params.tint);
    }
  }
}
