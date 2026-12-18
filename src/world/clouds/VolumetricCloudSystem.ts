import * as THREE from 'three';
import { LOOK_SPEC, PERF_BUDGET, normalizeMaterialTextureSpaces } from '../../core/PerfAndLookSpec';
import { WorldEnvironmentState } from '../WorldEnvironmentState';
import { CloudNoiseGenerator } from './CloudNoiseGenerator';
import {
  CLOUD_COMPOSITE_FRAGMENT_SHADER,
  CLOUD_COMPOSITE_VERTEX_SHADER,
  CLOUD_RAYMARCH_FRAGMENT_SHADER,
  CLOUD_RAYMARCH_VERTEX_SHADER,
} from './cloudShader.glsl';

export interface VolumetricCloudSystemOptions {
  /** Initial viewport width before first resize/render (default: 1280). */
  initialWidth?: number;
  /** Initial viewport height before first resize/render (default: 720). */
  initialHeight?: number;
  /** Adaptive raymarch step budget clamped strictly to [16, 22] (default: 22). */
  maxSteps?: number;
  /** Optional FBO resolution scale (default: PERF_BUDGET.desktop.cloudFboScale = 0.42). */
  fboScale?: number;
}

export interface VolumetricCloudDebugStats {
  enabled: boolean;
  halfResWidth: number;
  halfResHeight: number;
  maxSteps: number;
  frameIndex: number;
  cloudCoverage: number;
  cloudDensity: number;
  usingHalfFloat: boolean;
  lastCpuTimeMs: number;
  noiseGenTimeMs: number;
  noise3DSize: number;
  weatherMapSize: number;
}

function createCloudRenderTarget(
  width: number,
  height: number,
  type: THREE.TextureDataType
): THREE.WebGLRenderTarget {
  const rt = new THREE.WebGLRenderTarget(width, height, {
    minFilter: THREE.LinearFilter,
    magFilter: THREE.LinearFilter,
    format: THREE.RGBAFormat,
    type,
    wrapS: THREE.ClampToEdgeWrapping,
    wrapT: THREE.ClampToEdgeWrapping,
    depthBuffer: false,
    stencilBuffer: false,
    generateMipmaps: false,
  });
  rt.texture.colorSpace = THREE.NoColorSpace;
  rt.texture.name = 'volumetricCloudHalfRes';
  return rt;
}

/**
 * Half-resolution (0.5x) temporally accumulated volumetric cloud raymarching system
 * with blue-noise jitter, curved-Earth shell integration, 6-step cone solar scattering,
 * Floating-Origin invariance, and a 4200m depth-tested sky-shell composite sphere.
 */
export class VolumetricCloudSystem {
  public readonly cloudCompositeMesh: THREE.Mesh<THREE.SphereGeometry, THREE.ShaderMaterial>;

  private readonly noise: CloudNoiseGenerator;
  private renderTargets: [THREE.WebGLRenderTarget, THREE.WebGLRenderTarget];
  private pingPongIdx = 0;
  private halfWidth: number;
  private halfHeight: number;
  private fboScale = PERF_BUDGET.desktop.cloudFboScale;
  private viewportWidth: number;
  private viewportHeight: number;
  private maxSteps: number;
  private usingHalfFloat = true;
  private capabilitiesChecked = false;
  private enabled = true;

  private readonly raymarchScene = new THREE.Scene();
  private readonly raymarchCamera = new THREE.OrthographicCamera(-1, 1, 1, -1, 0, 1);
  private readonly raymarchGeo: THREE.PlaneGeometry;
  private readonly raymarchMat: THREE.ShaderMaterial;
  private readonly raymarchQuad: THREE.Mesh<THREE.PlaneGeometry, THREE.ShaderMaterial>;

  private readonly compositeGeo: THREE.SphereGeometry;
  private readonly compositeMat: THREE.ShaderMaterial;

  private frameIndex = 0;
  private historyValid = false;
  private lastCpuTimeMs = 0;

  private readonly currViewProj = new THREE.Matrix4();
  private readonly invViewProj = new THREE.Matrix4();
  private readonly prevViewProj = new THREE.Matrix4();
  private readonly prevCameraPos = new THREE.Vector3();
  private readonly pendingOriginShift = new THREE.Vector3();
  private readonly tmpDrawSize = new THREE.Vector2();

  constructor(options: VolumetricCloudSystemOptions = {}) {
    const initW = Math.max(128, Math.floor(options.initialWidth ?? 1280));
    const initH = Math.max(128, Math.floor(options.initialHeight ?? 720));
    this.viewportWidth = initW;
    this.viewportHeight = initH;
    if (options.fboScale !== undefined) {
      this.fboScale = THREE.MathUtils.clamp(options.fboScale, 0.25, 0.55);
    }
    this.halfWidth = Math.max(64, Math.floor(initW * this.fboScale));
    this.halfHeight = Math.max(64, Math.floor(initH * this.fboScale));
    this.maxSteps = THREE.MathUtils.clamp(
      Math.round(options.maxSteps ?? PERF_BUDGET.desktop.cloudMaxSteps),
      PERF_BUDGET.mobile.cloudMaxSteps,
      PERF_BUDGET.desktop.cloudMaxSteps
    );

    this.noise = new CloudNoiseGenerator();

    this.renderTargets = [
      createCloudRenderTarget(this.halfWidth, this.halfHeight, THREE.HalfFloatType),
      createCloudRenderTarget(this.halfWidth, this.halfHeight, THREE.HalfFloatType),
    ];

    const env = WorldEnvironmentState.uniforms;

    // 1. Offscreen Half-Resolution Volumetric Raymarch Pass
    this.raymarchGeo = new THREE.PlaneGeometry(2, 2);
    this.raymarchMat = new THREE.ShaderMaterial({
      depthTest: false,
      depthWrite: false,
      fog: false,
      toneMapped: false,
      uniforms: {
        // Strict WorldEnvironmentState bindings
        uWorldOffset: env.uWorldOffset,
        uTime: env.uTime,
        uWindDirection: env.uWindDirection,
        uWindSpeed: env.uWindSpeed,
        uSunDirection: env.uSunDirection,
        uSunColor: env.uSunColor,
        uSkyZenithColor: env.uSkyZenithColor,
        uSkyHorizonColor: env.uSkyHorizonColor,
        uCloudUnderColor: { value: new THREE.Color(LOOK_SPEC.goldenHour.cloudUnderColorHex) },
        uCloudSilverColor: { value: new THREE.Color(LOOK_SPEC.goldenHour.cloudSilverColorHex) },
        uCloudCoverage: env.uCloudCoverage,
        uCloudDensity: env.uCloudDensity,
        uCloudAltitudeMin: env.uCloudAltitudeMin,
        uCloudAltitudeMax: env.uCloudAltitudeMax,
        uNightFactor: env.uNightFactor,
        uWetness: env.uWetness,
        // Cloud noise, history, camera & temporal state
        uShapeNoiseTex: { value: this.noise.shapeTexture },
        uWeatherTex: { value: this.noise.weatherTexture },
        uBlueNoiseTex: { value: this.noise.blueNoiseTexture },
        uPrevCloudTex: { value: this.renderTargets[1].texture },
        uInvViewProjMatrix: { value: this.invViewProj },
        uPrevViewProjMatrix: { value: this.prevViewProj },
        uCameraWorldPos: { value: new THREE.Vector3() },
        uOriginShiftDelta: { value: new THREE.Vector3() },
        uResolution: { value: new THREE.Vector2(this.halfWidth, this.halfHeight) },
        uFrameIndex: { value: 0 },
        uTemporalBlend: { value: 1.0 },
        uMaxSteps: { value: this.maxSteps },
        uHdrEncodeScale: { value: 1.0 },
        uHdrDecodeScale: { value: 1.0 },
      },
      vertexShader: CLOUD_RAYMARCH_VERTEX_SHADER,
      fragmentShader: CLOUD_RAYMARCH_FRAGMENT_SHADER,
    });

    this.raymarchQuad = new THREE.Mesh(this.raymarchGeo, this.raymarchMat);
    this.raymarchQuad.frustumCulled = false;
    this.raymarchScene.add(this.raymarchQuad);

    // 2. 4200m Sky-Shell Composite Mesh (depthTest=true so mountains, bridges, trees, buildings, & cars occlude cleanly)
    this.compositeGeo = new THREE.SphereGeometry(4200, 48, 32);
    this.compositeMat = new THREE.ShaderMaterial({
      side: THREE.BackSide,
      depthTest: true,
      depthWrite: false,
      transparent: true,
      premultipliedAlpha: false,
      blending: THREE.NormalBlending,
      fog: false,
      uniforms: {
        uCloudTex: { value: this.renderTargets[0].texture },
        uMainViewProjMatrix: { value: this.currViewProj },
        uCameraWorldPos: { value: new THREE.Vector3() },
        uCloudTexelSize: { value: new THREE.Vector2(1 / this.halfWidth, 1 / this.halfHeight) },
        uHdrDecodeScale: { value: 1.0 },
        uOpacityScale: { value: 1.0 },
      },
      vertexShader: CLOUD_COMPOSITE_VERTEX_SHADER,
      fragmentShader: CLOUD_COMPOSITE_FRAGMENT_SHADER,
    });

    this.cloudCompositeMesh = new THREE.Mesh(this.compositeGeo, this.compositeMat);
    this.cloudCompositeMesh.name = 'VolumetricCloudSkyShell';
    this.cloudCompositeMesh.frustumCulled = false;
    this.cloudCompositeMesh.renderOrder = -9;
    normalizeMaterialTextureSpaces(this.raymarchMat);
    normalizeMaterialTextureSpaces(this.compositeMat);
  }

  public setEnabled(enabled: boolean): void {
    if (this.enabled === enabled) return;
    this.enabled = enabled;
    this.cloudCompositeMesh.visible = enabled;
    if (enabled) {
      this.historyValid = false;
    }
  }

  public setMaxSteps(steps: number): void {
    this.maxSteps = THREE.MathUtils.clamp(
      Math.round(steps),
      PERF_BUDGET.mobile.cloudMaxSteps,
      PERF_BUDGET.desktop.cloudMaxSteps
    );
    this.raymarchMat.uniforms.uMaxSteps.value = this.maxSteps;
  }

  public applyDeviceBudget(
    enabled: boolean,
    fboScale: number,
    maxSteps: number,
    viewportW?: number,
    viewportH?: number
  ): void {
    this.setEnabled(enabled);
    if (!enabled) return;
    this.fboScale = THREE.MathUtils.clamp(fboScale, 0.25, 0.55);
    this.setMaxSteps(maxSteps);
    if (viewportW !== undefined && viewportH !== undefined) {
      this.viewportWidth = Math.max(128, Math.floor(viewportW));
      this.viewportHeight = Math.max(128, Math.floor(viewportH));
    }
    const nextW = Math.max(64, Math.floor(this.viewportWidth * this.fboScale));
    const nextH = Math.max(64, Math.floor(this.viewportHeight * this.fboScale));
    this.applyHalfResSize(nextW, nextH);
  }

  /**
   * Resizes the fraction-resolution ping-pong FBOs to `fboScale * (w, h)` and resets temporal history.
   */
  public resize(w: number, h: number): void {
    this.viewportWidth = Math.max(128, Math.floor(w));
    this.viewportHeight = Math.max(128, Math.floor(h));
    const nextHalfW = Math.max(64, Math.floor(this.viewportWidth * this.fboScale));
    const nextHalfH = Math.max(64, Math.floor(this.viewportHeight * this.fboScale));
    this.applyHalfResSize(nextHalfW, nextHalfH);
  }

  private applyHalfResSize(nextHalfW: number, nextHalfH: number): void {
    if (nextHalfW === this.halfWidth && nextHalfH === this.halfHeight) return;
    this.halfWidth = nextHalfW;
    this.halfHeight = nextHalfH;

    this.renderTargets[0].setSize(nextHalfW, nextHalfH);
    this.renderTargets[1].setSize(nextHalfW, nextHalfH);

    (this.raymarchMat.uniforms.uResolution.value as THREE.Vector2).set(nextHalfW, nextHalfH);
    (this.compositeMat.uniforms.uCloudTexelSize.value as THREE.Vector2).set(
      1 / nextHalfW,
      1 / nextHalfH
    );
    this.historyValid = false;
  }

  /**
   * Records a Floating-Origin rebase vector so temporal reprojection aligns seamlessly
   * across 1,000m world shifts with zero ghosting or streaks.
   */
  public onOriginShift(shift: THREE.Vector3): void {
    this.pendingOriginShift.add(shift);
    this.prevCameraPos.sub(shift);
  }

  private ensureTargetPrecision(renderer: THREE.WebGLRenderer): void {
    if (this.capabilitiesChecked) return;
    this.capabilitiesChecked = true;

    const canHalfFloat =
      renderer.capabilities.isWebGL2 &&
      (renderer.extensions.has('EXT_color_buffer_float') ||
        renderer.extensions.has('EXT_color_buffer_half_float'));

    if (!canHalfFloat) {
      this.usingHalfFloat = false;
      this.renderTargets[0].dispose();
      this.renderTargets[1].dispose();
      this.renderTargets = [
        createCloudRenderTarget(this.halfWidth, this.halfHeight, THREE.UnsignedByteType),
        createCloudRenderTarget(this.halfWidth, this.halfHeight, THREE.UnsignedByteType),
      ];
      // Pack up to 4.0 HDR radiance into [0, 1] UnsignedByte if half-float FBO is unavailable
      this.raymarchMat.uniforms.uHdrEncodeScale.value = 0.25;
      this.raymarchMat.uniforms.uHdrDecodeScale.value = 4.0;
      this.compositeMat.uniforms.uHdrDecodeScale.value = 4.0;
      this.historyValid = false;
    }
  }

  /**
   * Renders the half-resolution volumetric cloud raymarch pass into the ping-pong FBO,
   * blends against reprojected temporal history, and updates the 4200m sky-shell composite.
   */
  public renderHalfResAndUpdate(
    renderer: THREE.WebGLRenderer,
    camera: THREE.PerspectiveCamera,
    dt: number
  ): void {
    const env = WorldEnvironmentState.uniforms;
    const hasClouds =
      this.enabled && (env.uCloudCoverage.value > 0.004 || env.uCloudDensity.value > 0.004);

    if (!hasClouds) {
      this.cloudCompositeMesh.visible = false;
      this.historyValid = false;
      this.pendingOriginShift.set(0, 0, 0);
      this.lastCpuTimeMs = 0;
      return;
    }

    const tStartCpu = typeof performance !== 'undefined' ? performance.now() : 0;
    this.cloudCompositeMesh.visible = true;
    this.ensureTargetPrecision(renderer);

    // Sync scaled FBO target cleanly with actual WebGL drawing buffer dimensions * this.fboScale
    renderer.getDrawingBufferSize(this.tmpDrawSize);
    if (this.tmpDrawSize.x > 0 && this.tmpDrawSize.y > 0) {
      const targetScaledW = Math.max(64, Math.floor(this.tmpDrawSize.x * this.fboScale));
      const targetScaledH = Math.max(64, Math.floor(this.tmpDrawSize.y * this.fboScale));
      if (targetScaledW !== this.halfWidth || targetScaledH !== this.halfHeight) {
        this.applyHalfResSize(targetScaledW, targetScaledH);
      }
    }

    camera.updateMatrixWorld();
    camera.matrixWorldInverse.copy(camera.matrixWorld).invert();
    this.currViewProj.multiplyMatrices(camera.projectionMatrix, camera.matrixWorldInverse);
    this.invViewProj.copy(this.currViewProj).invert();

    // Keep 4200m sky-shell centered on camera XZ
    this.cloudCompositeMesh.position.set(camera.position.x, 0, camera.position.z);

    const uRay = this.raymarchMat.uniforms;
    const uComp = this.compositeMat.uniforms;

    (uRay.uCameraWorldPos.value as THREE.Vector3).copy(camera.position);
    (uComp.uCameraWorldPos.value as THREE.Vector3).copy(camera.position);

    // Flush history on first frame, post-resize, or large camera teleport (>150m without origin shift)
    const camJumpSq = this.historyValid
      ? camera.position.distanceToSquared(this.prevCameraPos)
      : 1e9;
    const flushHistory = !this.historyValid || camJumpSq > 150 * 150;

    if (flushHistory) {
      this.prevViewProj.copy(this.currViewProj);
      (uRay.uOriginShiftDelta.value as THREE.Vector3).set(0, 0, 0);
      uRay.uTemporalBlend.value = 1.0;
    } else {
      (uRay.uOriginShiftDelta.value as THREE.Vector3).copy(this.pendingOriginShift);
      const safeDt = THREE.MathUtils.clamp(dt, 0.001, 0.1);
      uRay.uTemporalBlend.value = THREE.MathUtils.clamp(1.0 - Math.exp(-safeDt * 7.5), 0.08, 0.42);
    }

    this.frameIndex = (this.frameIndex + 1) & 0x7fffffff;
    uRay.uFrameIndex.value = this.frameIndex;

    const writeTarget = this.renderTargets[this.pingPongIdx];
    const readTarget = this.renderTargets[1 - this.pingPongIdx];
    uRay.uPrevCloudTex.value = readTarget.texture;

    // Preserve renderer state completely around isolated offscreen raymarch
    const prevTarget = renderer.getRenderTarget();
    const prevAutoClear = renderer.autoClear;
    const prevToneMapping = renderer.toneMapping;
    const prevXrEnabled = renderer.xr.enabled;

    renderer.xr.enabled = false;
    renderer.toneMapping = THREE.NoToneMapping;
    renderer.autoClear = false;
    renderer.setRenderTarget(writeTarget);
    renderer.render(this.raymarchScene, this.raymarchCamera);

    renderer.setRenderTarget(prevTarget);
    renderer.autoClear = prevAutoClear;
    renderer.toneMapping = prevToneMapping;
    renderer.xr.enabled = prevXrEnabled;

    // Bind newly rendered target for sky-shell composite & advance ping-pong state
    uComp.uCloudTex.value = writeTarget.texture;
    this.pingPongIdx = 1 - this.pingPongIdx;
    this.prevViewProj.copy(this.currViewProj);
    this.prevCameraPos.copy(camera.position);
    this.pendingOriginShift.set(0, 0, 0);
    this.historyValid = true;

    const tEndCpu = typeof performance !== 'undefined' ? performance.now() : 0;
    this.lastCpuTimeMs = Math.max(0, tEndCpu - tStartCpu);
  }

  public getDebugStats(): VolumetricCloudDebugStats {
    const env = WorldEnvironmentState.uniforms;
    return {
      enabled: this.enabled,
      halfResWidth: this.halfWidth,
      halfResHeight: this.halfHeight,
      maxSteps: this.maxSteps,
      frameIndex: this.frameIndex,
      cloudCoverage: env.uCloudCoverage.value,
      cloudDensity: env.uCloudDensity.value,
      usingHalfFloat: this.usingHalfFloat,
      lastCpuTimeMs: this.lastCpuTimeMs,
      noiseGenTimeMs: this.noise.generationTimeMs,
      noise3DSize: 128,
      weatherMapSize: 256,
    };
  }

  public dispose(): void {
    this.cloudCompositeMesh.removeFromParent();
    this.raymarchQuad.removeFromParent();

    this.renderTargets[0].dispose();
    this.renderTargets[1].dispose();
    this.noise.dispose();

    this.raymarchGeo.dispose();
    this.raymarchMat.dispose();
    this.compositeGeo.dispose();
    this.compositeMat.dispose();
  }
}
