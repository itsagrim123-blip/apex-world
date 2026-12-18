import { BlendFunction, Effect, EffectAttribute } from 'postprocessing';
import * as THREE from 'three';
import { LOOK_SPEC } from '../../core/PerfAndLookSpec';
import type { ColorLutPreset } from '../../types/sim';

export const COLOR_LUT_INDEX: Record<ColorLutPreset, number> = {
  natural_filmic: 0,
  golden_kodak: 1,
  midnight_rain: 2,
  motorsport_broadcast: 3,
};

export const COLOR_LUT_LABELS: Record<ColorLutPreset, string> = {
  natural_filmic: 'Natural Filmic',
  golden_kodak: 'Golden Kodak',
  midnight_rain: 'Midnight Rain',
  motorsport_broadcast: 'Motorsport Broadcast',
};

const FILMIC_GRADE_FRAGMENT_SHADER = /* glsl */ `
uniform float uLutPreset;
uniform float uLutFrom;
uniform float uLutMix;
uniform float uContrast;
uniform float uSaturation;
uniform float uExposureBias;
uniform float uExposureScale;

vec3 fgRrtAndOdtFit(vec3 v) {
  vec3 a = v * (v + 0.0245786) - 0.000090537;
  vec3 b = v * (0.983729 * v + 0.4329510) + 0.238081;
  return a / b;
}

vec3 fgAcesFilmic(vec3 color, float exposure) {
  mat3 acesInput = mat3(
    vec3(0.59719, 0.07600, 0.02840),
    vec3(0.35458, 0.90834, 0.13383),
    vec3(0.04823, 0.01566, 0.83777)
  );
  mat3 acesOutput = mat3(
    vec3(1.60475, -0.10208, -0.00327),
    vec3(-0.53108, 1.10813, -0.07276),
    vec3(-0.07367, -0.00605, 1.07602)
  );
  vec3 c = max(color, vec3(0.0)) * (exposure / 0.6);
  c = acesInput * c;
  c = fgRrtAndOdtFit(c);
  c = acesOutput * c;
  return clamp(c, 0.0, 1.0);
}

vec3 fgLinearToSRGB(vec3 c) {
  vec3 safe = max(c, vec3(0.0));
  return mix(
    safe * 12.92,
    1.055 * pow(safe, vec3(1.0 / 2.4)) - 0.055,
    step(vec3(0.0031308), safe)
  );
}

vec3 fgSRGBToLinear(vec3 c) {
  vec3 safe = clamp(c, 0.0, 1.0);
  return mix(
    safe / 12.92,
    pow((safe + 0.055) / 1.055, vec3(2.4)),
    step(vec3(0.04045), safe)
  );
}

vec3 fgAdjustSat(vec3 c, float sat) {
  float luma = dot(c, vec3(0.2126, 0.7152, 0.0722));
  return clamp(mix(vec3(luma), c, sat), 0.0, 1.0);
}

vec3 fgApplyContrast(vec3 c, float contrastVal) {
  float pivot = 0.45;
  vec3 shifted = (c - pivot) * contrastVal + pivot;
  // Preserve crisp sunlit clearcoat & highlights up to 0.96, rolling off only near-clipping overshoot
  vec3 softToe = max(shifted, vec3(0.0));
  vec3 over = max(softToe - 0.96, vec3(0.0));
  vec3 shoulder = min(softToe, vec3(0.96)) + over / (1.0 + over * 0.65);
  return clamp(shoulder, 0.0, 1.0);
}

vec3 fgEvaluateLut(vec3 c, float presetIdx) {
  float luma = dot(c, vec3(0.2126, 0.7152, 0.0722));
  float shadowW = smoothstep(0.56, 0.04, luma);
  float midW = clamp(4.0 * luma * (1.0 - luma), 0.0, 1.0);
  float highW = smoothstep(0.42, 0.96, luma);

  if (presetIdx < 0.5) {
    // 0: natural_filmic - crisp split-tone clarity preserving sunlit highlights & rich shadows
    vec3 outCol = c * mix(vec3(0.985, 0.995, 1.015), vec3(1.015, 1.005, 0.988), highW);
    outCol = max(outCol - vec3(0.004) * shadowW, vec3(0.0));
    return clamp(outCol, 0.0, 1.0);
  }

  if (presetIdx < 1.5) {
    // 1: golden_kodak - warm golden highlights, rich teal/chocolate shadows
    vec3 shadowLift = c + vec3(0.015, 0.010, 0.008) * shadowW;
    vec3 splitShadow = shadowLift * mix(vec3(1.0), vec3(0.89, 0.96, 1.03), shadowW * 0.62);
    vec3 warmMid = splitShadow * mix(vec3(1.0), vec3(1.03, 0.995, 0.94), midW * 0.68);
    vec3 goldenHigh = warmMid * mix(vec3(1.0), vec3(1.10, 1.01, 0.85), highW * 0.85);
    vec3 graded = fgApplyContrast(goldenHigh, 1.02);
    return fgAdjustSat(graded, 1.07);
  }

  if (presetIdx < 2.5) {
    // 2: midnight_rain - cool cyan/steel shadows, saturated amber/crimson neon lights
    float warmthMask = smoothstep(0.03, 0.28, max(c.r - c.b, c.r * 0.7 + c.g * 0.3 - c.b));
    vec3 coolShadows = c * mix(vec3(1.0), vec3(0.82, 0.98, 1.14), shadowW * 0.72 * (1.0 - warmthMask * 0.8));
    vec3 steelMids = coolShadows * mix(vec3(1.0), vec3(0.93, 0.98, 1.06), midW * 0.55 * (1.0 - warmthMask));
    // Boost saturation selectively on neon amber/crimson highlights
    vec3 neonBoost = fgAdjustSat(steelMids, 1.01 + warmthMask * 0.30);
    vec3 graded = fgApplyContrast(neonBoost, 1.03);
    // Crisp deep black point
    graded = max(graded - vec3(0.006, 0.004, 0.002) * shadowW, vec3(0.0));
    return clamp(graded, 0.0, 1.0);
  }

  // 3: motorsport_broadcast - high clarity, neutral daylight punch
  vec3 neutralClean = pow(clamp(c, 0.0, 1.0), vec3(0.98, 0.985, 0.99));
  vec3 punch = fgApplyContrast(neutralClean, 1.06);
  // Subtle micro-clarity boost in midtones without crushing darks
  punch = clamp(punch + (punch - vec3(luma)) * (0.08 * midW), 0.0, 1.0);
  return fgAdjustSat(punch, 1.09);
}

void mainImage(const in vec4 inputColor, const in vec2 uv, out vec4 outputColor) {
  float combinedExposure = max(0.01, uExposureScale) * exp2(clamp(uExposureBias, -4.0, 4.0));
  vec3 mappedLinear = fgAcesFilmic(inputColor.rgb, combinedExposure);
  vec3 srgb = fgLinearToSRGB(mappedLinear);

  vec3 lutTarget = fgEvaluateLut(srgb, uLutPreset);
  vec3 graded = lutTarget;
  if (uLutMix < 0.999) {
    vec3 lutPrev = fgEvaluateLut(srgb, uLutFrom);
    graded = mix(lutPrev, lutTarget, clamp(uLutMix, 0.0, 1.0));
  }

  graded = fgApplyContrast(graded, clamp(uContrast, 0.65, 1.6));
  graded = fgAdjustSat(graded, clamp(uSaturation, 0.5, 1.6));
  vec3 outLinear = fgSRGBToLinear(graded);
  outputColor = vec4(outLinear, inputColor.a);
}
`;

export interface FilmicGradeParams {
  colorLut: ColorLutPreset;
  contrast: number;
  saturation?: number;
  exposureBias: number;
  exposureScale: number;
}

/**
 * Non-convolution filmic tone-mapping + 4-preset cinematic color LUT + contrast grading pass.
 */
export class FilmicGradeEffect extends Effect {
  private currentPreset: ColorLutPreset = 'natural_filmic';
  private fromIndex = 0;
  private targetIndex = 0;
  private mixProgress = 1;

  constructor() {
    super('FilmicGradeEffect', FILMIC_GRADE_FRAGMENT_SHADER, {
      attributes: EffectAttribute.NONE,
      blendFunction: BlendFunction.NORMAL,
      uniforms: new Map<string, THREE.Uniform>([
        ['uLutPreset', new THREE.Uniform(0)],
        ['uLutFrom', new THREE.Uniform(0)],
        ['uLutMix', new THREE.Uniform(1)],
        ['uContrast', new THREE.Uniform(LOOK_SPEC.postProcessing.gradeContrast)],
        ['uSaturation', new THREE.Uniform(LOOK_SPEC.postProcessing.gradeSaturation)],
        ['uExposureBias', new THREE.Uniform(0.0)],
        ['uExposureScale', new THREE.Uniform(LOOK_SPEC.postProcessing.toneMappingExposure)],
      ]),
    });
  }

  public setLutPreset(preset: ColorLutPreset, instant = false): void {
    const nextIdx = COLOR_LUT_INDEX[preset] ?? 0;
    if (preset === this.currentPreset && this.mixProgress >= 1) {
      return;
    }
    if (instant) {
      this.currentPreset = preset;
      this.fromIndex = nextIdx;
      this.targetIndex = nextIdx;
      this.mixProgress = 1;
    } else if (preset !== this.currentPreset) {
      this.fromIndex = this.targetIndex;
      this.targetIndex = nextIdx;
      this.currentPreset = preset;
      this.mixProgress = 0;
    }
    this.uniforms.get('uLutFrom')!.value = this.fromIndex;
    this.uniforms.get('uLutPreset')!.value = this.targetIndex;
    this.uniforms.get('uLutMix')!.value = this.mixProgress;
  }

  public stepTransition(deltaSeconds: number): void {
    if (this.mixProgress >= 1) return;
    this.mixProgress = Math.min(1, this.mixProgress + Math.max(0.001, deltaSeconds) * 4.5);
    this.uniforms.get('uLutMix')!.value = this.mixProgress;
  }

  public setParams(params: Partial<FilmicGradeParams>): void {
    if (params.colorLut !== undefined) {
      this.setLutPreset(params.colorLut, false);
    }
    if (params.contrast !== undefined) {
      this.uniforms.get('uContrast')!.value = THREE.MathUtils.clamp(params.contrast, 0.65, 1.6);
    }
    if (params.saturation !== undefined) {
      this.uniforms.get('uSaturation')!.value = THREE.MathUtils.clamp(params.saturation, 0.5, 1.6);
    }
    if (params.exposureBias !== undefined) {
      this.uniforms.get('uExposureBias')!.value = THREE.MathUtils.clamp(
        params.exposureBias,
        -3.5,
        3.5
      );
    }
    if (params.exposureScale !== undefined) {
      this.uniforms.get('uExposureScale')!.value = Math.max(0.02, params.exposureScale);
    }
  }

  public getPreset(): ColorLutPreset {
    return this.currentPreset;
  }
}
