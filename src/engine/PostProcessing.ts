import * as THREE from 'three';
import {
  BloomEffect,
  ChromaticAberrationEffect,
  EffectComposer,
  EffectPass,
  RenderPass,
  SMAAEffect,
  SMAAPreset,
  ToneMappingEffect,
  ToneMappingMode,
  VignetteEffect,
} from 'postprocessing';
import { SpeedRainEffect } from '../shaders/SpeedRainEffect';
import type { GraphicsPreset } from '../types/sim';

export class PostProcessingPipeline {
  public readonly composer: EffectComposer;
  private readonly bloom: BloomEffect;
  private readonly chromatic: ChromaticAberrationEffect;
  private readonly vignette: VignetteEffect;
  private readonly smaa: SMAAEffect;
  private readonly toneMapping: ToneMappingEffect;
  private readonly speedRain: SpeedRainEffect;

  private readonly speedRainPass: EffectPass;
  private readonly hdrPass: EffectPass;
  private readonly smaaPass: EffectPass;
  private readonly renderPass: RenderPass;

  private readonly caOffset = new THREE.Vector2(0, 0);
  private enabled = true;
  private aspect = window.innerWidth / Math.max(1, window.innerHeight);
  private elapsedSec = 0;

  constructor(
    private readonly renderer: THREE.WebGLRenderer,
    scene: THREE.Scene,
    camera: THREE.Camera
  ) {
    this.composer = new EffectComposer(renderer, {
      frameBufferType: THREE.HalfFloatType,
      multisampling: 0,
    });

    this.renderPass = new RenderPass(scene, camera);

    this.speedRain = new SpeedRainEffect();

    this.bloom = new BloomEffect({
      mipmapBlur: true,
      luminanceThreshold: 1.18,
      luminanceSmoothing: 0.16,
      intensity: 0.78,
      radius: 0.62,
      levels: 6,
    });

    this.chromatic = new ChromaticAberrationEffect({
      offset: this.caOffset,
      radialModulation: true,
      modulationOffset: 0.25,
    });

    this.vignette = new VignetteEffect({
      eskil: false,
      offset: 0.34,
      darkness: 0.45,
    });

    this.smaa = new SMAAEffect({
      preset: SMAAPreset.HIGH,
    });

    this.toneMapping = new ToneMappingEffect({
      mode: ToneMappingMode.ACES_FILMIC,
    });

    // Separate CONVOLUTION effects (SpeedRainEffect, ChromaticAberrationEffect, SMAAEffect)
    // into distinct EffectPasses so postprocessing never throws "Convolution effects cannot be merged".
    this.speedRainPass = new EffectPass(camera, this.speedRain);
    this.speedRainPass.enabled = false;

    this.hdrPass = new EffectPass(
      camera,
      this.bloom,
      this.vignette,
      this.chromatic,
      this.toneMapping
    );

    this.smaaPass = new EffectPass(camera, this.smaa);

    this.composer.addPass(this.renderPass);
    this.composer.addPass(this.speedRainPass);
    this.composer.addPass(this.hdrPass);
    this.composer.addPass(this.smaaPass);

    // Ensure final pass always renders to screen from frame 0 onward
    this.smaaPass.enabled = true;
    this.smaaPass.renderToScreen = true;
  }

  public setSize(width: number, height: number): void {
    this.aspect = width / Math.max(1, height);
    this.composer.setSize(width, height, false);
  }

  public setSceneAndCamera(scene: THREE.Scene, camera: THREE.Camera): void {
    this.renderPass.mainScene = scene;
    this.renderPass.mainCamera = camera;
    this.speedRainPass.mainCamera = camera;
    this.hdrPass.mainCamera = camera;
    this.smaaPass.mainCamera = camera;
  }

  public applyQuality(preset: GraphicsPreset): void {
    if (preset === 'performance') {
      this.enabled = false;
      this.renderer.autoClear = true;
      this.renderer.setPixelRatio(Math.min(window.devicePixelRatio, 1.25));
      return;
    }

    this.enabled = true;
    this.renderer.autoClear = false;
    if (preset === 'high') {
      this.renderer.setPixelRatio(Math.min(window.devicePixelRatio, 1.5));
      this.bloom.intensity = 0.72;
      this.smaa.applyPreset(SMAAPreset.MEDIUM);
    } else {
      this.renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2.0));
      this.bloom.intensity = 0.86;
      this.smaa.applyPreset(SMAAPreset.HIGH);
    }
    this.setSize(window.innerWidth, window.innerHeight);
  }

  public updateEffects(
    speedKmh: number,
    nitrousActive: boolean,
    inTunnel: boolean,
    isRaining = false,
    rainIntensity = 0,
    timeSec?: number
  ): void {
    if (!this.enabled) return;

    const speedNorm = THREE.MathUtils.clamp((speedKmh - 110) / 230, 0, 1);
    const caAmount = speedNorm * speedNorm * 0.0017 + (nitrousActive ? 0.0015 : 0);
    this.caOffset.set(caAmount, caAmount * 0.65);
    this.chromatic.offset = this.caOffset;

    const targetDarkness =
      0.40 + speedNorm * 0.15 + (nitrousActive ? 0.07 : 0) + (inTunnel ? 0.08 : 0);
    this.vignette.darkness = THREE.MathUtils.lerp(this.vignette.darkness, targetDarkness, 0.12);
    this.bloom.intensity = THREE.MathUtils.lerp(
      this.bloom.intensity,
      nitrousActive ? 1.04 : inTunnel ? 0.94 : 0.78,
      0.1
    );

    const activeTime = timeSec !== undefined ? timeSec : this.elapsedSec;
    const speedBlurActive = speedKmh > 178;
    const rainActive = isRaining && rainIntensity > 0.01;
    this.speedRainPass.enabled = speedBlurActive || rainActive;
    if (this.speedRainPass.enabled) {
      this.speedRain.setParams(speedKmh, isRaining, rainIntensity, activeTime, this.aspect);
    }
  }

  public render(scene: THREE.Scene, camera: THREE.Camera, deltaSeconds: number): void {
    this.elapsedSec += deltaSeconds;
    if (!this.enabled) {
      this.renderer.setRenderTarget(null);
      this.renderer.autoClear = true;
      this.renderer.clear(true, true, true);
      this.renderer.render(scene, camera);
      return;
    }
    this.renderer.autoClear = false;
    this.composer.render(deltaSeconds);
  }

  public dispose(): void {
    this.speedRain.dispose();
    this.composer.dispose();
  }
}
