import * as THREE from 'three';
import {
  BloomEffect,
  ChromaticAberrationEffect,
  DepthOfFieldEffect,
  EffectComposer,
  EffectPass,
  RenderPass,
  SMAAEffect,
  SMAAPreset,
  VignetteEffect,
} from 'postprocessing';
import { LOOK_SPEC, PERF_BUDGET } from '../../core/PerfAndLookSpec';
import { ShowroomStudio } from '../../garage/ShowroomStudio';
import { SpeedRainEffect } from '../../shaders/SpeedRainEffect';
import {
  DEFAULT_GRAPHICS_SETTINGS,
  DEFAULT_PHOTO_MODE_SETTINGS,
  type ColorLutPreset,
  type GraphicsPreset,
  type GraphicsSettings,
  type PhotoModeSettings,
  type TimeOfDayPreset,
} from '../../types/sim';
import { AnamorphicGlareEffect } from './AnamorphicGlareEffect';
import {
  COLOR_LUT_INDEX,
  COLOR_LUT_LABELS,
  FilmicGradeEffect,
} from './FilmicGradeEffect';
import type { TierBudget } from '../DeviceProfile';

export {
  AnamorphicGlareEffect,
  COLOR_LUT_INDEX,
  COLOR_LUT_LABELS,
  FilmicGradeEffect,
};

export const GRAPHICS_PRESET_DEFAULTS: Record<GraphicsPreset, GraphicsSettings> = {
  ultra: {
    preset: 'ultra',
    planarReflections: true,
    rainBeading: true,
    bokehDof: true,
    volumetricFog: true,
    motionBlur: true,
    anamorphicGlare: true,
    eyeAdaptation: true,
    auto60FpsScaler: true,
    shadowQuality: 4096,
    renderScale: 1.25,
    colorLut: 'natural_filmic',
  },
  high: {
    preset: 'high',
    planarReflections: true,
    rainBeading: true,
    bokehDof: true,
    volumetricFog: true,
    motionBlur: true,
    anamorphicGlare: true,
    eyeAdaptation: true,
    auto60FpsScaler: true,
    shadowQuality: 2048,
    renderScale: 1.0,
    colorLut: 'natural_filmic',
  },
  balanced: {
    preset: 'balanced',
    planarReflections: false,
    rainBeading: true,
    bokehDof: true,
    volumetricFog: true,
    motionBlur: true,
    anamorphicGlare: true,
    eyeAdaptation: true,
    auto60FpsScaler: true,
    shadowQuality: 2048,
    renderScale: 1.0,
    colorLut: 'natural_filmic',
  },
  performance: {
    preset: 'performance',
    planarReflections: false,
    rainBeading: false,
    bokehDof: false,
    volumetricFog: false,
    motionBlur: false,
    anamorphicGlare: false,
    eyeAdaptation: false,
    auto60FpsScaler: true,
    shadowQuality: 1024,
    renderScale: 0.85,
    colorLut: 'natural_filmic',
  },
};

const TIME_EXPOSURE_TARGETS: Record<TimeOfDayPreset, number> = {
  golden_hour: LOOK_SPEC.postProcessing.toneMappingExposure,
  high_noon: 0.88,
  retro_sunset: 1.04,
  overcast_mist: 1.0,
  deep_dusk: 1.12,
  midnight_neon: 1.28,
};

export interface OpticalPipelineUpdateInput {
  speedKmh: number;
  nitrousActive: boolean;
  inTunnel: boolean;
  isRaining?: boolean;
  rainIntensity?: number;
  timeSec?: number;
  timeOfDay?: TimeOfDayPreset;
  inShowroom?: boolean;
  isPhotoMode?: boolean;
  photoSettings?: PhotoModeSettings;
}

/**
 * Phase 4 Optical Post-Processing Pipeline:
 * - Isolated convolution passes (DepthOfFieldEffect, SpeedRainEffect, AnamorphicGlareEffect,
 *   ChromaticAberrationEffect, SMAAEffect each in dedicated EffectPasses)
 * - 4-preset FilmicGradeEffect (natural_filmic, golden_kodak, midnight_rain, motorsport_broadcast)
 * - Smooth eye adaptation across tunnel transitions & time-of-day (pauses cleanly in Showroom)
 * - Smart Auto-60FPS dynamic resolution scaler (~25-frame EMA)
 * - 2x High-Res PNG export (clamped <= 3840x2160 & maxTextureSize)
 */
export class FilmicOpticalPipeline {
  public readonly composer: EffectComposer;
  public readonly dof: DepthOfFieldEffect;
  public readonly speedRain: SpeedRainEffect;
  public readonly anamorphicGlare: AnamorphicGlareEffect;
  public readonly chromatic: ChromaticAberrationEffect;
  public readonly bloom: BloomEffect;
  public readonly vignette: VignetteEffect;
  public readonly filmicGrade: FilmicGradeEffect;
  public readonly smaa: SMAAEffect;

  private readonly renderPass: RenderPass;
  private readonly dofPass: EffectPass;
  private readonly speedRainPass: EffectPass;
  private readonly anamorphicPass: EffectPass;
  private readonly chromaticPass: EffectPass;
  private readonly hdrPass: EffectPass;
  private readonly smaaPass: EffectPass;

  private activeScene: THREE.Scene;
  private activeCamera: THREE.Camera;

  private graphics: GraphicsSettings = { ...DEFAULT_GRAPHICS_SETTINGS };
  private photoSettings: PhotoModeSettings = { ...DEFAULT_PHOTO_MODE_SETTINGS };
  private isPhotoMode = false;
  private inShowroom = false;

  private readonly caOffset = new THREE.Vector2(0, 0);
  private readonly tmpSizeVec = new THREE.Vector2();
  private enabled = true;
  private activeTier: TierBudget['tier'] | null = null;
  private tierAllowSmaa = true;
  private tierAllowDof = true;
  private tierAllowBloom = true;
  private tierForceBypass = false;
  private viewportWidth = 1280;
  private viewportHeight = 720;
  private aspect = 16 / 9;
  private elapsedSec = 0;

  // Eye adaptation state
  private adaptedLuminance = 1.0;
  private currentExposure: number = LOOK_SPEC.postProcessing.toneMappingExposure;
  private lastCapturedBaseExposure: number = LOOK_SPEC.postProcessing.toneMappingExposure;
  private lastWrittenExposure: number | null = null;
  private prevInTunnel = false;
  private lastInTunnel = false;
  private lastIsRaining = false;
  private lastRainIntensity = 0;
  private tunnelEntryDip = 0;
  private tunnelExitFlash = 0;
  private lastTimeOfDay: TimeOfDayPreset | null = null;

  // Dynamic 60 FPS scaler state (25-frame rolling EMA)
  private effectiveRenderScale = DEFAULT_GRAPHICS_SETTINGS.renderScale;
  private appliedRenderScale = DEFAULT_GRAPHICS_SETTINGS.renderScale;
  private emaFrameMs = 16.6;
  private frameSamplesSeen = 0;
  private scalerCooldownSec = 0.6;

  constructor(
    private readonly renderer: THREE.WebGLRenderer,
    scene: THREE.Scene,
    camera: THREE.Camera,
    initialGraphics?: Partial<GraphicsSettings>
  ) {
    this.activeScene = scene;
    this.activeCamera = camera;

    this.renderer.getSize(this.tmpSizeVec);
    this.viewportWidth = Math.max(1, Math.round(this.tmpSizeVec.x || window.innerWidth || 1280));
    this.viewportHeight = Math.max(1, Math.round(this.tmpSizeVec.y || window.innerHeight || 720));
    this.aspect = this.viewportWidth / Math.max(1, this.viewportHeight);

    this.composer = new EffectComposer(renderer, {
      frameBufferType: THREE.HalfFloatType,
      multisampling: 0,
    });

    this.renderPass = new RenderPass(scene, camera);

    this.dof = new DepthOfFieldEffect(camera, {
      focusDistance: DEFAULT_PHOTO_MODE_SETTINGS.focusDistanceM,
      focusRange: 2.8,
      bokehScale: 3.2,
      resolutionScale: 0.5,
    });
    this.dof.target = null;

    this.speedRain = new SpeedRainEffect();
    this.anamorphicGlare = new AnamorphicGlareEffect();

    this.chromatic = new ChromaticAberrationEffect({
      offset: this.caOffset,
      radialModulation: true,
      modulationOffset: 0.25,
    });

    this.renderer.toneMapping = LOOK_SPEC.postProcessing.toneMapping;

    this.bloom = new BloomEffect({
      mipmapBlur: true,
      resolutionScale: PERF_BUDGET.desktop.useHalfResBloom ? 0.5 : 1.0,
      luminanceThreshold: LOOK_SPEC.postProcessing.bloomLuminanceThreshold,
      luminanceSmoothing: 0.12,
      intensity: LOOK_SPEC.postProcessing.bloomIntensity,
      radius: LOOK_SPEC.postProcessing.bloomRadius,
      levels: 5,
    });

    this.vignette = new VignetteEffect({
      eskil: false,
      offset: LOOK_SPEC.postProcessing.vignetteOffset,
      darkness: LOOK_SPEC.postProcessing.vignetteDarkness,
    });

    this.filmicGrade = new FilmicGradeEffect();

    this.smaa = new SMAAEffect({
      preset: SMAAPreset.HIGH,
    });

    // CRITICAL: Isolate EVERY EffectAttribute.CONVOLUTION (and DepthOfFieldEffect) into its own EffectPass
    this.dofPass = new EffectPass(camera, this.dof);
    this.dofPass.enabled = false;

    this.speedRainPass = new EffectPass(camera, this.speedRain);
    this.speedRainPass.enabled = false;

    this.anamorphicPass = new EffectPass(camera, this.anamorphicGlare);
    this.anamorphicPass.enabled = false;

    this.chromaticPass = new EffectPass(camera, this.chromatic);
    this.chromaticPass.enabled = false;

    // Non-convolution effects safely combined before SMAA
    this.hdrPass = new EffectPass(camera, this.bloom, this.vignette, this.filmicGrade);

    this.smaaPass = new EffectPass(camera, this.smaa);

    this.composer.addPass(this.renderPass);
    this.composer.addPass(this.dofPass);
    this.composer.addPass(this.speedRainPass);
    this.composer.addPass(this.anamorphicPass);
    this.composer.addPass(this.chromaticPass);
    this.composer.addPass(this.hdrPass);
    this.composer.addPass(this.smaaPass);

    // Ensure final SMAA pass always stays enabled & renders directly to screen
    this.composer.autoRenderToScreen = false;
    this.dofPass.renderToScreen = false;
    this.speedRainPass.renderToScreen = false;
    this.anamorphicPass.renderToScreen = false;
    this.chromaticPass.renderToScreen = false;
    this.hdrPass.renderToScreen = false;
    this.smaaPass.enabled = true;
    this.smaaPass.renderToScreen = true;

    if (initialGraphics) {
      this.applyGraphicsSettings({ ...DEFAULT_GRAPHICS_SETTINGS, ...initialGraphics });
    } else {
      this.applyGraphicsSettings({ ...DEFAULT_GRAPHICS_SETTINGS });
    }
  }

  public setSize(width: number, height: number): void {
    this.viewportWidth = Math.max(1, Math.round(width));
    this.viewportHeight = Math.max(1, Math.round(height));
    this.aspect = this.viewportWidth / this.viewportHeight;
    this.applyPixelScaleNow(this.effectiveRenderScale);
  }

  private applyPixelScaleNow(scale: number): void {
    const safeScale = THREE.MathUtils.clamp(scale, 0.75, 2.0);
    this.appliedRenderScale = safeScale;
    this.renderer.setPixelRatio(safeScale);
    this.renderer.setSize(this.viewportWidth, this.viewportHeight, false);
    this.composer.setSize(this.viewportWidth, this.viewportHeight, false);
    this.renderer.getDrawingBufferSize(this.tmpSizeVec);
    this.anamorphicGlare.setSize(this.tmpSizeVec.x, this.tmpSizeVec.y);
  }

  private syncTerminalPassRouting(): void {
    const activeDpr = Math.max(this.renderer.getPixelRatio(), this.appliedRenderScale);
    const isMobileOrBattery =
      this.activeTier === 'mobile_balanced' || this.activeTier === 'battery_saver';
    const perfBudget = isMobileOrBattery ? PERF_BUDGET.mobile : PERF_BUDGET.desktop;
    const allowSmaa =
      this.tierAllowSmaa &&
      perfBudget.useSmaa &&
      !isMobileOrBattery &&
      this.graphics.preset !== 'performance' &&
      activeDpr < 1.5;

    if (allowSmaa) {
      this.hdrPass.renderToScreen = false;
      this.smaaPass.enabled = true;
      this.smaaPass.renderToScreen = true;
    } else {
      this.smaaPass.enabled = false;
      this.smaaPass.renderToScreen = false;
      this.hdrPass.enabled = true;
      this.hdrPass.renderToScreen = true;
    }
  }

  public setSceneAndCamera(scene: THREE.Scene, camera: THREE.Camera): void {
    this.activeScene = scene;
    this.activeCamera = camera;
    this.composer.setMainScene(scene);
    this.composer.setMainCamera(camera);
    this.renderPass.mainScene = scene;
    this.renderPass.mainCamera = camera;
    this.dofPass.mainCamera = camera;
    this.speedRainPass.mainCamera = camera;
    this.anamorphicPass.mainCamera = camera;
    this.chromaticPass.mainCamera = camera;
    this.hdrPass.mainCamera = camera;
    this.smaaPass.mainCamera = camera;
    this.dof.cocMaterial.adoptCameraSettings(camera);
  }

  public applyQuality(preset: GraphicsPreset): void {
    const defaults = GRAPHICS_PRESET_DEFAULTS[preset];
    // Preserve any granular overrides relative to previous preset defaults
    const prevDefaults = GRAPHICS_PRESET_DEFAULTS[this.graphics.preset];
    const next: GraphicsSettings = { ...defaults, colorLut: this.graphics.colorLut };

    (Object.keys(defaults) as Array<keyof GraphicsSettings>).forEach((key) => {
      if (key === 'preset' || key === 'colorLut') return;
      if (this.graphics[key] !== prevDefaults[key]) {
        (next as unknown as Record<string, unknown>)[key] = this.graphics[key];
      }
    });

    this.applyGraphicsSettings(next);
  }

  public applyGraphicsSettings(settings: GraphicsSettings): void {
    const clampedScale = THREE.MathUtils.clamp(settings.renderScale, 0.75, 2.0);
    this.graphics = { ...settings, renderScale: clampedScale };

    // Bypass composer cleanly in Performance preset unless user explicitly enabled composer-only overrides
    const hasComposerOverride =
      this.graphics.rainBeading ||
      this.graphics.bokehDof ||
      this.graphics.motionBlur ||
      this.graphics.anamorphicGlare ||
      this.graphics.colorLut !== 'natural_filmic';

    this.enabled =
      !this.tierForceBypass &&
      (this.graphics.preset !== 'performance' || hasComposerOverride);

    this.effectiveRenderScale = clampedScale;
    this.frameSamplesSeen = 0;
    this.scalerCooldownSec = 0.75;

    if (!this.enabled) {
      this.renderer.autoClear = true;
      this.renderer.toneMapping = LOOK_SPEC.postProcessing.toneMapping;
      this.applyPixelScaleNow(clampedScale);
      return;
    }

    this.renderer.autoClear = false;
    if (this.tierAllowSmaa) {
      if (this.graphics.preset === 'ultra') {
        this.smaa.applyPreset(SMAAPreset.HIGH);
      } else if (this.graphics.preset === 'high') {
        this.smaa.applyPreset(SMAAPreset.MEDIUM);
      } else {
        this.smaa.applyPreset(SMAAPreset.LOW);
      }
    }
    this.bloom.luminanceMaterial.threshold = LOOK_SPEC.postProcessing.bloomLuminanceThreshold;
    this.bloom.mipmapBlurPass.radius = LOOK_SPEC.postProcessing.bloomRadius;
    this.bloom.intensity = !this.tierAllowBloom
      ? 0
      : this.graphics.preset === 'ultra'
        ? LOOK_SPEC.postProcessing.bloomIntensity * 1.05
        : this.graphics.preset === 'high'
          ? LOOK_SPEC.postProcessing.bloomIntensity
          : LOOK_SPEC.postProcessing.bloomIntensity * 0.9;

    this.filmicGrade.setLutPreset(this.graphics.colorLut, false);
    this.anamorphicPass.enabled = this.isPhotoMode && this.graphics.anamorphicGlare;
    if (!this.isPhotoMode) {
      this.chromaticPass.enabled = false;
    }
    this.syncTerminalPassRouting();
    this.syncDofFromPhotoSettings();
    this.applyPixelScaleNow(clampedScale);
  }

  /**
   * Applies device-tier post-processing optimizations from DeviceProfile:
   * - Mobile Balanced: disables heavy SMAA & DoF while keeping half-res selective bloom
   * - Battery Saver: bypasses EffectComposer cleanly with direct ACESFilmicToneMapping render
   */
  public applyDeviceTierBudget(budget: TierBudget): void {
    this.activeTier = budget.tier;
    const isMobileTier = budget.tier === 'mobile_balanced' || budget.tier === 'battery_saver';
    const perfBudget = isMobileTier ? PERF_BUDGET.mobile : PERF_BUDGET.desktop;

    this.tierForceBypass = budget.postProcessBypass;
    this.tierAllowSmaa = budget.smaaEnabled && perfBudget.useSmaa && !isMobileTier;
    this.tierAllowDof = budget.dofEnabled;
    this.tierAllowBloom = budget.bloomEnabled;

    const targetBloomScale = budget.bloomHalfRes || perfBudget.useHalfResBloom ? 0.5 : 1.0;
    const scaleChanged = Math.abs(this.bloom.resolution.scale - targetBloomScale) > 0.01;
    this.bloom.resolution.scale = targetBloomScale;
    this.bloom.mipmapBlurPass.levels = isMobileTier ? 4 : 5;

    if (budget.postProcessBypass) {
      this.enabled = false;
      this.dofPass.enabled = false;
      this.speedRainPass.enabled = false;
      this.anamorphicPass.enabled = false;
      this.chromaticPass.enabled = false;
      this.smaaPass.enabled = false;
      this.smaaPass.renderToScreen = false;
      this.hdrPass.renderToScreen = false;
      this.renderer.autoClear = true;
      this.renderer.toneMapping = LOOK_SPEC.postProcessing.toneMapping;
      return;
    }

    const hasComposerOverride =
      this.graphics.rainBeading ||
      this.graphics.bokehDof ||
      this.graphics.motionBlur ||
      this.graphics.anamorphicGlare ||
      this.graphics.colorLut !== 'natural_filmic';
    this.enabled =
      budget.bloomEnabled || this.graphics.preset !== 'performance' || hasComposerOverride;

    this.renderer.autoClear = false;
    if (this.tierAllowSmaa) {
      if (budget.tier === 'ultra') {
        this.smaa.applyPreset(SMAAPreset.HIGH);
      } else if (budget.tier === 'high') {
        this.smaa.applyPreset(SMAAPreset.MEDIUM);
      } else {
        this.smaa.applyPreset(SMAAPreset.LOW);
      }
    }
    if (!this.tierAllowBloom) {
      this.bloom.intensity = 0;
    }

    this.syncTerminalPassRouting();
    this.syncDofFromPhotoSettings();

    if (scaleChanged) {
      this.renderer.getDrawingBufferSize(this.tmpSizeVec);
      this.bloom.setSize(this.tmpSizeVec.x, this.tmpSizeVec.y);
    }
  }

  public setPhotoModeState(isPhotoMode: boolean, photoSettings?: PhotoModeSettings): void {
    const wasPhotoMode = this.isPhotoMode;
    this.isPhotoMode = isPhotoMode;
    if (photoSettings) {
      this.photoSettings = { ...photoSettings };
    }
    if (!wasPhotoMode && isPhotoMode) {
      // Restore full target render scale cleanly when entering Photo Mode
      if (Math.abs(this.effectiveRenderScale - this.graphics.renderScale) > 0.02) {
        this.effectiveRenderScale = this.graphics.renderScale;
        this.applyPixelScaleNow(this.effectiveRenderScale);
      }
    } else if (wasPhotoMode && !isPhotoMode) {
      // Immediately bypass heavy photo-only passes on return to live driving
      this.chromaticPass.enabled = false;
      this.anamorphicPass.enabled = false;
    }
    this.syncDofFromPhotoSettings();
  }

  public setEnvironmentState(params: {
    timeOfDay?: TimeOfDayPreset;
    inShowroom?: boolean;
  }): void {
    if (params.timeOfDay !== undefined) {
      this.lastTimeOfDay = params.timeOfDay;
    }
    if (params.inShowroom !== undefined) {
      this.inShowroom = params.inShowroom;
    }
  }

  public update(input: OpticalPipelineUpdateInput): void {
    if (input.timeOfDay !== undefined) {
      this.lastTimeOfDay = input.timeOfDay;
    }
    if (input.inShowroom !== undefined) {
      this.inShowroom = input.inShowroom;
    }
    if (input.isPhotoMode !== undefined) {
      this.isPhotoMode = input.isPhotoMode;
    }
    if (input.photoSettings !== undefined) {
      this.photoSettings = { ...input.photoSettings };
    }

    this.updateEffects(
      input.speedKmh,
      input.nitrousActive,
      input.inTunnel,
      input.isRaining ?? false,
      input.rainIntensity ?? 0,
      input.timeSec
    );
  }

  public updateEffects(
    speedKmh: number,
    nitrousActive: boolean,
    inTunnel: boolean,
    isRaining = false,
    rainIntensity = 0,
    timeSec?: number
  ): void {
    this.lastInTunnel = inTunnel;
    this.lastIsRaining = isRaining;
    this.lastRainIntensity = rainIntensity;

    // Capture base exposure from SkyAtmosphere / ShowroomStudio if an external system wrote it
    if (
      this.lastWrittenExposure === null ||
      Math.abs(this.renderer.toneMappingExposure - this.lastWrittenExposure) > 0.0008
    ) {
      this.lastCapturedBaseExposure = THREE.MathUtils.clamp(
        this.renderer.toneMappingExposure,
        0.32,
        1.8
      );
    }

    if (!this.enabled) {
      this.updateEyeAdaptation(1 / 60, inTunnel, isRaining, rainIntensity);
      return;
    }

    const speedNorm = THREE.MathUtils.clamp((speedKmh - 110) / 230, 0, 1);

    // Lean live-gameplay composer: bypass full-res chromatic aberration & anamorphic streaks outside Photo Mode
    if (this.isPhotoMode) {
      const caAmount =
        speedNorm * speedNorm * 0.0017 + (nitrousActive ? 0.0015 : 0) + 0.00035;
      this.caOffset.set(caAmount, caAmount * 0.65);
      this.chromatic.offset = this.caOffset;
      this.chromaticPass.enabled = caAmount > 0.00005;

      this.anamorphicPass.enabled = this.graphics.anamorphicGlare;
      if (this.anamorphicPass.enabled) {
        const glareBoost =
          (inTunnel ? 1.15 : 1.0) * (nitrousActive ? 1.2 : 1.0) * 1.1;
        this.anamorphicGlare.setParams({
          threshold: 2.35,
          intensity: 0.56 * glareBoost,
          streakLength: this.graphics.preset === 'ultra' ? 1.15 : 0.95,
        });
      }
    } else {
      this.chromaticPass.enabled = false;
      this.anamorphicPass.enabled = false;
    }

    // Subtle calibrated vignette (~0.18) preserving bright peripheral readability
    const targetDarkness =
      LOOK_SPEC.postProcessing.vignetteDarkness +
      speedNorm * 0.05 +
      (nitrousActive ? 0.02 : 0) +
      (inTunnel ? 0.03 : 0) +
      (this.isPhotoMode ? 0.03 : 0);
    this.vignette.darkness = THREE.MathUtils.lerp(
      this.vignette.darkness,
      targetDarkness,
      0.12
    );

    // Half-res selective bloom calibrated from LOOK_SPEC so only true emissives (>1.18) bloom
    const flashBloomBoost = this.tunnelExitFlash * 0.16;
    const baseBloom =
      this.graphics.preset === 'ultra'
        ? LOOK_SPEC.postProcessing.bloomIntensity * 1.05
        : this.graphics.preset === 'high'
          ? LOOK_SPEC.postProcessing.bloomIntensity
          : LOOK_SPEC.postProcessing.bloomIntensity * 0.9;
    const targetBloom =
      baseBloom * (nitrousActive ? 1.2 : inTunnel ? 1.12 : 1.0) + flashBloomBoost;
    this.bloom.intensity = this.tierAllowBloom
      ? THREE.MathUtils.lerp(this.bloom.intensity, targetBloom, 0.12)
      : 0;

    // Speed/Rain pass: active in Photo Mode, or in live gameplay strictly when raining >160 km/h on desktop high/ultra
    const activeTime = timeSec !== undefined ? timeSec : this.elapsedSec;
    if (this.isPhotoMode) {
      const shutterBlur = this.computeShutterBlurFactor();
      const speedBlurActive = this.graphics.motionBlur && (speedKmh > 178 || shutterBlur > 0.02);
      const rainActive = this.graphics.rainBeading && isRaining && rainIntensity > 0.01;

      this.speedRainPass.enabled = speedBlurActive || rainActive;
      if (this.speedRainPass.enabled) {
        const photoVirtualKmh = shutterBlur > 0.02 ? 182 + shutterBlur * 135 : 0;
        const effectiveSpeed = this.graphics.motionBlur
          ? Math.max(speedKmh, photoVirtualKmh)
          : 0;
        this.speedRain.setParams(
          effectiveSpeed,
          rainActive,
          rainActive ? rainIntensity : 0,
          activeTime,
          this.aspect
        );
        if (this.graphics.motionBlur && shutterBlur > 0.02) {
          const curSpeedFactor = Number(this.speedRain.uniforms.get('uSpeedFactor')!.value);
          this.speedRain.uniforms.get('uSpeedFactor')!.value = Math.max(
            curSpeedFactor,
            shutterBlur * 0.72
          );
        }
      }
    } else {
      const isDesktopHighOrUltra =
        (this.activeTier === null || this.activeTier === 'ultra' || this.activeTier === 'high') &&
        (this.graphics.preset === 'ultra' || this.graphics.preset === 'high');
      const liveRainAtSpeed =
        isDesktopHighOrUltra &&
        this.graphics.rainBeading &&
        isRaining &&
        rainIntensity > 0.01 &&
        speedKmh > 160;

      this.speedRainPass.enabled = liveRainAtSpeed;
      if (liveRainAtSpeed) {
        this.speedRain.setParams(
          this.graphics.motionBlur ? speedKmh : 0,
          true,
          rainIntensity,
          activeTime,
          this.aspect
        );
      }
    }

    // Photo Mode Circular Bokeh Depth of Field (strictly isolated & disabled during driving)
    this.syncDofFromPhotoSettings();

    // Color Grading LUT & Photo Mode Exposure / Contrast / Saturation
    const activeLut: ColorLutPreset = this.isPhotoMode
      ? this.photoSettings.colorLut
      : this.graphics.colorLut;
    const activeContrast = this.isPhotoMode
      ? this.photoSettings.contrast
      : LOOK_SPEC.postProcessing.gradeContrast;
    const activeExposureBias = this.isPhotoMode ? this.photoSettings.exposureBias : 0.0;

    this.filmicGrade.setParams({
      colorLut: activeLut,
      contrast: activeContrast,
      saturation: LOOK_SPEC.postProcessing.gradeSaturation,
      exposureBias: activeExposureBias,
      exposureScale: this.currentExposure,
    });
  }

  private computeShutterBlurFactor(): number {
    const recip = THREE.MathUtils.clamp(this.photoSettings.shutterSpeedRecip, 30, 2000);
    if (recip > 160) return 0;
    const t = THREE.MathUtils.clamp((160 - recip) / 130, 0, 1);
    return t * t * (3 - 2 * t);
  }

  private syncDofFromPhotoSettings(): void {
    const shouldEnableDof =
      this.enabled && this.tierAllowDof && this.isPhotoMode && this.graphics.bokehDof;
    this.dofPass.enabled = shouldEnableDof;
    if (!shouldEnableDof) return;

    const fStop = THREE.MathUtils.clamp(this.photoSettings.apertureFStop, 1.4, 16.0);
    const focalMm = THREE.MathUtils.clamp(this.photoSettings.focalLengthMm, 24, 135);
    const focusDist = THREE.MathUtils.clamp(this.photoSettings.focusDistanceM, 0.8, 250);

    // Thin-lens CoC calculation in world meters (PostProcessing v6.39.6 CoC operates in meters)
    const focalFactor = 50 / focalMm;
    const fStopRatio = fStop / 2.2;
    const distScale = Math.max(1.5, focusDist) / 5.5;
    const focusRange = THREE.MathUtils.clamp(
      2.6 * fStopRatio * focalFactor * focalFactor * Math.pow(distScale, 1.15),
      0.55,
      120.0
    );

    const bokehScale = THREE.MathUtils.clamp(
      (2.8 / Math.pow(fStop, 0.72)) * Math.pow(focalMm / 50, 0.55) * 2.2,
      0.35,
      5.2
    );

    this.dof.target = null;
    this.dof.cocMaterial.focusDistance = focusDist;
    this.dof.cocMaterial.focusRange = focusRange;
    this.dof.bokehScale = bokehScale;
  }

  private updateEyeAdaptation(
    dt: number,
    inTunnel: boolean,
    isRaining: boolean,
    rainIntensity: number
  ): void {
    const safeDt = THREE.MathUtils.clamp(dt, 0.001, 0.05);

    // Showroom Studio locks cleanly to calibrated STUDIO_EXPOSURE
    const isStudioScene =
      this.inShowroom ||
      (this.activeScene.background instanceof THREE.Color &&
        Math.abs(this.renderer.toneMappingExposure - ShowroomStudio.STUDIO_EXPOSURE) < 0.005);

    if (isStudioScene) {
      this.currentExposure = ShowroomStudio.STUDIO_EXPOSURE;
      this.adaptedLuminance = 1.0;
      this.tunnelEntryDip = 0;
      this.tunnelExitFlash = 0;
      this.prevInTunnel = false;
      this.renderer.toneMappingExposure = this.currentExposure;
      this.lastWrittenExposure = this.currentExposure;
      this.filmicGrade.uniforms.get('uExposureScale')!.value = Math.max(
        0.02,
        this.currentExposure
      );
      return;
    }

    // Refresh captured external base exposure if SkyAtmosphere updated it prior to render()
    if (
      this.lastWrittenExposure === null ||
      Math.abs(this.renderer.toneMappingExposure - this.lastWrittenExposure) > 0.0008
    ) {
      this.lastCapturedBaseExposure = THREE.MathUtils.clamp(
        this.renderer.toneMappingExposure,
        0.32,
        1.8
      );
    }

    // Determine exterior base target exposure
    let baseExposure =
      this.lastTimeOfDay !== null
        ? TIME_EXPOSURE_TARGETS[this.lastTimeOfDay]
        : this.lastCapturedBaseExposure;

    if (isRaining && rainIntensity > 0.05 && !inTunnel) {
      baseExposure += 0.04 * THREE.MathUtils.clamp(rainIntensity, 0, 1);
    }

    // Detect tunnel transitions for authentic ocular adaptation curves
    if (!this.prevInTunnel && inTunnel) {
      this.tunnelEntryDip = 1.0;
      this.tunnelExitFlash = 0;
    } else if (this.prevInTunnel && !inTunnel) {
      // Dark-adapted eye experiences brief bright bloom flash when exiting into daylight
      const darkDebt = THREE.MathUtils.clamp((1.0 - this.adaptedLuminance) / 0.45, 0.2, 1.0);
      this.tunnelExitFlash = darkDebt;
      this.tunnelEntryDip = 0;
    }
    this.prevInTunnel = inTunnel;

    if (!this.graphics.eyeAdaptation) {
      this.adaptedLuminance = THREE.MathUtils.lerp(
        this.adaptedLuminance,
        1.0,
        1 - Math.exp(-5.0 * safeDt)
      );
      this.tunnelEntryDip = 0;
      this.tunnelExitFlash = 0;
      const simpleTarget = baseExposure * (inTunnel ? 1.18 : 1.0);
      this.currentExposure = THREE.MathUtils.lerp(
        this.currentExposure,
        simpleTarget,
        1 - Math.exp(-6.0 * safeDt)
      );
    } else {
      // Decay entry dip & exit flash smoothly
      this.tunnelEntryDip = Math.max(0, this.tunnelEntryDip - safeDt * 2.1);
      this.tunnelExitFlash = Math.max(0, this.tunnelExitFlash - safeDt * 1.45);

      const targetLum = inTunnel ? 0.56 : 1.0;
      const lumRate = inTunnel ? 1.35 : 2.25;
      this.adaptedLuminance = THREE.MathUtils.lerp(
        this.adaptedLuminance,
        targetLum,
        1 - Math.exp(-lumRate * safeDt)
      );

      // Inverse pupil adaptation gain: dark dip on tunnel entry, upward adaptation in tunnel,
      // bright overexposure flash on exit settling cleanly back down
      const adaptationGain = 1.0 / THREE.MathUtils.clamp(this.adaptedLuminance, 0.52, 1.1);
      const entryDipMul = 1.0 - this.tunnelEntryDip * 0.24;
      const exitFlashMul = 1.0 + this.tunnelExitFlash * 0.52;
      const desiredExposure = THREE.MathUtils.clamp(
        baseExposure * adaptationGain * entryDipMul * exitFlashMul,
        0.34,
        2.2
      );

      const expSmooth = this.isPhotoMode ? 3.5 : 7.5;
      this.currentExposure = THREE.MathUtils.lerp(
        this.currentExposure,
        desiredExposure,
        1 - Math.exp(-expSmooth * safeDt)
      );
    }

    const evBias = this.isPhotoMode ? this.photoSettings.exposureBias : 0;
    const exposureWithBias = this.currentExposure * Math.pow(2, evBias);
    this.renderer.toneMappingExposure = exposureWithBias;
    this.lastWrittenExposure = exposureWithBias;
    this.filmicGrade.uniforms.get('uExposureScale')!.value = Math.max(
      0.02,
      this.currentExposure
    );
  }

  private updateDynamicResolutionScaler(deltaSeconds: number): void {
    // Ignore huge tab-switch gaps from polluting the 25-frame EMA
    if (deltaSeconds > 0.15) return;

    const frameMs = THREE.MathUtils.clamp(deltaSeconds * 1000, 1.0, 100.0);
    const emaAlpha = 2 / (25 + 1);
    this.emaFrameMs =
      this.frameSamplesSeen === 0
        ? frameMs
        : THREE.MathUtils.lerp(this.emaFrameMs, frameMs, emaAlpha);
    this.frameSamplesSeen++;

    if (!this.graphics.auto60FpsScaler || this.isPhotoMode) {
      if (Math.abs(this.effectiveRenderScale - this.graphics.renderScale) > 0.02) {
        this.effectiveRenderScale = this.graphics.renderScale;
        this.applyPixelScaleNow(this.effectiveRenderScale);
      }
      return;
    }

    this.scalerCooldownSec = Math.max(0, this.scalerCooldownSec - deltaSeconds);
    if (this.frameSamplesSeen < 25 || this.scalerCooldownSec > 0) {
      return;
    }

    if (this.emaFrameMs > 18.0 && this.effectiveRenderScale > 0.75) {
      const steppedDown = Math.max(
        0.75,
        Math.round((this.effectiveRenderScale - 0.08) * 100) / 100
      );
      if (Math.abs(steppedDown - this.appliedRenderScale) >= 0.02) {
        this.effectiveRenderScale = steppedDown;
        this.applyPixelScaleNow(steppedDown);
        this.scalerCooldownSec = 0.55;
      }
    } else if (
      this.emaFrameMs < 14.0 &&
      this.effectiveRenderScale < this.graphics.renderScale
    ) {
      const steppedUp = Math.min(
        this.graphics.renderScale,
        Math.round((this.effectiveRenderScale + 0.05) * 100) / 100
      );
      if (Math.abs(steppedUp - this.appliedRenderScale) >= 0.02) {
        this.effectiveRenderScale = steppedUp;
        this.applyPixelScaleNow(steppedUp);
        this.scalerCooldownSec = 0.75;
      }
    }
  }

  public render(
    scene: THREE.Scene,
    camera: THREE.Camera,
    deltaSeconds: number,
    inTunnel = this.lastInTunnel,
    isRaining = this.lastIsRaining,
    rainIntensity = this.lastRainIntensity
  ): void {
    const safeDt = Math.max(0.0005, deltaSeconds);
    this.elapsedSec += safeDt;

    if (scene !== this.activeScene || camera !== this.activeCamera) {
      this.setSceneAndCamera(scene, camera);
    }

    this.filmicGrade.stepTransition(safeDt);
    this.updateEyeAdaptation(safeDt, inTunnel, isRaining, rainIntensity);
    this.updateDynamicResolutionScaler(safeDt);

    if (!this.enabled) {
      const prevAutoReset = this.renderer.info.autoReset;
      this.renderer.info.autoReset = false;
      this.renderer.info.reset();
      this.renderer.setRenderTarget(null);
      this.renderer.toneMapping = THREE.ACESFilmicToneMapping;
      this.renderer.autoClear = true;
      this.renderer.clear(true, true, true);
      this.renderer.render(scene, camera);
      this.renderer.info.autoReset = prevAutoReset;
      return;
    }

    this.renderer.autoClear = false;
    this.syncTerminalPassRouting();
    const prevAutoReset = this.renderer.info.autoReset;
    this.renderer.info.autoReset = false;
    this.renderer.info.reset();
    this.composer.render(safeDt);
    this.renderer.info.autoReset = prevAutoReset;
  }

  /**
   * Temporarily sizes composer/renderer cleanly to 2x viewport (clamped safely to <= 3840x2160
   * and WebGL maxTextureSize), renders 1 crisp frame, captures PNG data URL, and restores immediately.
   */
  public captureHighResPng(
    scene: THREE.Scene = this.activeScene,
    camera: THREE.Camera = this.activeCamera
  ): string {
    if (scene !== this.activeScene || camera !== this.activeCamera) {
      this.setSceneAndCamera(scene, camera);
    }

    const prevPixelRatio = this.renderer.getPixelRatio();
    const prevAutoClear = this.renderer.autoClear;
    const prevW = this.viewportWidth;
    const prevH = this.viewportHeight;

    const maxTex = Math.max(1024, this.renderer.capabilities.maxTextureSize || 4096);
    const maxW = Math.min(3840, maxTex);
    const maxH = Math.min(2160, maxTex);

    const target2xW = Math.max(1, Math.round(prevW * 2));
    const target2xH = Math.max(1, Math.round(prevH * 2));
    const clampRatio = Math.min(1, maxW / target2xW, maxH / target2xH);
    const exportW = Math.max(1, Math.round(target2xW * clampRatio));
    const exportH = Math.max(1, Math.round(target2xH * clampRatio));

    try {
      this.renderer.setPixelRatio(1);
      this.renderer.setSize(exportW, exportH, false);
      this.composer.setSize(exportW, exportH, false);
      this.anamorphicGlare.setSize(exportW, exportH);

      if (!this.enabled) {
        this.renderer.setRenderTarget(null);
        this.renderer.toneMapping = THREE.ACESFilmicToneMapping;
        this.renderer.autoClear = true;
        this.renderer.clear(true, true, true);
        this.renderer.render(scene, camera);
      } else {
        this.renderer.autoClear = false;
        this.syncTerminalPassRouting();
        this.composer.render(1 / 60);
      }

      return this.renderer.domElement.toDataURL('image/png');
    } finally {
      this.renderer.setPixelRatio(prevPixelRatio);
      this.renderer.setSize(prevW, prevH, false);
      this.composer.setSize(prevW, prevH, false);
      this.renderer.getDrawingBufferSize(this.tmpSizeVec);
      this.anamorphicGlare.setSize(this.tmpSizeVec.x, this.tmpSizeVec.y);
      this.renderer.autoClear = prevAutoClear;
    }
  }

  public downloadHighResPng(
    filename = `apex-infinite-${Date.now()}.png`,
    scene: THREE.Scene = this.activeScene,
    camera: THREE.Camera = this.activeCamera
  ): string {
    const dataUrl = this.captureHighResPng(scene, camera);
    const link = document.createElement('a');
    link.href = dataUrl;
    link.download = filename;
    link.click();
    return dataUrl;
  }

  public getCurrentExposure(): number {
    return this.currentExposure;
  }

  public getEffectiveExposureWithBias(): number {
    const evBias = this.isPhotoMode ? this.photoSettings.exposureBias : 0;
    return this.currentExposure * Math.pow(2, evBias);
  }

  public getExposureEvOffset(): number {
    return Math.log2(
      Math.max(0.05, this.getEffectiveExposureWithBias() / LOOK_SPEC.postProcessing.toneMappingExposure)
    );
  }

  public getEffectiveRenderScale(): number {
    return this.effectiveRenderScale;
  }

  public getGraphicsSettings(): GraphicsSettings {
    return { ...this.graphics };
  }

  public getRollingFps(): number {
    return this.emaFrameMs > 0 ? Math.round(1000 / this.emaFrameMs) : 60;
  }

  public isComposerEnabled(): boolean {
    return this.enabled;
  }

  public dispose(): void {
    this.speedRain.dispose();
    this.anamorphicGlare.dispose();
    this.filmicGrade.dispose();
    this.dof.dispose();
    this.composer.dispose();
  }
}
