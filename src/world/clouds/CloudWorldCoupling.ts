import * as THREE from 'three';
import { LOOK_SPEC, PERF_BUDGET } from '../../core/PerfAndLookSpec';
import { sampleCloudCoverage } from '../AtmosphereHydroContract';
import { WorldEnvironmentState } from '../WorldEnvironmentState';

export { sampleCloudCoverage };

const CLOUD_SHADOW_STRENGTH_KEY = '__apexCloudShadowStrengthUniform';
const CLOUD_SHADOW_INJECTED_KEY = '__apexCloudShadowInjected';
const DEFAULT_PROBE_INTERVAL_SEC = 15.0;

/**
 * Evaluates normalized solar irradiance transmission (`0.38..1.0`) under drifting overhead
 * clouds at absolute world coordinates `(absX, absZ)`.
 */
export function evaluateSunCloudTransmission(
  absX: number,
  absZ: number,
  timeSec: number
): number {
  const coverage = THREE.MathUtils.clamp(sampleCloudCoverage(absX, absZ, timeSec), 0, 1);
  return 1.0 - coverage * 0.62;
}

function ensureFragmentUniform(glsl: string, decl: string, name: string): string {
  const re = new RegExp(`\\buniform\\s+\\w+\\s+${name}\\b`);
  return re.test(glsl) ? '' : `${decl}\n`;
}

/**
 * Hooks a Three.js `MeshStandardMaterial` or `MeshPhysicalMaterial` via `onBeforeCompile`
 * to cast drifting world-space FBM cloud shadows synced strictly to `WorldEnvironmentState.uniforms`,
 * smoothly darkening directional sunlight diffuse and specular beneath overhead clouds.
 * Safely chains onto any existing `onBeforeCompile` / `customProgramCacheKey` hooks.
 */
export function injectCloudShadowShader(
  material: THREE.MeshStandardMaterial | THREE.MeshPhysicalMaterial,
  strength = 1.0
): void {
  const clampedStrength = THREE.MathUtils.clamp(strength, 0, 1.5);

  if (material.userData[CLOUD_SHADOW_INJECTED_KEY]) {
    const existingUniform = material.userData[CLOUD_SHADOW_STRENGTH_KEY] as
      | { value: number }
      | undefined;
    if (existingUniform) {
      existingUniform.value = clampedStrength;
    }
    return;
  }

  const strengthUniform = { value: clampedStrength };
  material.userData[CLOUD_SHADOW_INJECTED_KEY] = true;
  material.userData[CLOUD_SHADOW_STRENGTH_KEY] = strengthUniform;

  const prevOnBeforeCompile = material.onBeforeCompile;
  const prevCacheKey = material.customProgramCacheKey;

  material.customProgramCacheKey = () => {
    const baseKey = prevCacheKey ? prevCacheKey.call(material) : '';
    return `${baseKey}|apex_cloud_shadow_v1`;
  };

  material.onBeforeCompile = (shader, renderer) => {
    if (prevOnBeforeCompile) {
      prevOnBeforeCompile.call(material, shader, renderer);
    }

    const env = WorldEnvironmentState.uniforms;
    shader.uniforms.uTime ??= env.uTime;
    shader.uniforms.uWorldOffset ??= env.uWorldOffset;
    shader.uniforms.uWindDirection ??= env.uWindDirection;
    shader.uniforms.uWindSpeed ??= env.uWindSpeed;
    shader.uniforms.uSunDirection ??= env.uSunDirection;
    shader.uniforms.uCloudCoverage ??= env.uCloudCoverage;
    shader.uniforms.uCloudDensity ??= env.uCloudDensity;
    shader.uniforms.uCloudAltitudeMin ??= env.uCloudAltitudeMin;
    shader.uniforms.uCloudAltitudeMax ??= env.uCloudAltitudeMax;
    shader.uniforms.uNightFactor ??= env.uNightFactor;
    shader.uniforms.uCloudShadowStrength = strengthUniform;

    // 1. Vertex shader: pass local world-space position (supports regular, Instanced & Batched meshes)
    if (!/\bvarying\s+vec3\s+vCloudShadowWorldPos\b/.test(shader.vertexShader)) {
      const worldAssign = /* glsl */ `
          vec4 csWp = vec4( transformed, 1.0 );
          #ifdef USE_BATCHING
            csWp = batchingMatrix * csWp;
          #endif
          #ifdef USE_INSTANCING
            csWp = instanceMatrix * csWp;
          #endif
          csWp = modelMatrix * csWp;
          vCloudShadowWorldPos = csWp.xyz;
      `;
      shader.vertexShader = shader.vertexShader.replace(
        '#include <common>',
        /* glsl */ `
        #include <common>
        varying vec3 vCloudShadowWorldPos;
        `
      );
      if (shader.vertexShader.includes('#include <project_vertex>')) {
        shader.vertexShader = shader.vertexShader.replace(
          '#include <project_vertex>',
          `#include <project_vertex>\n${worldAssign}`
        );
      } else if (shader.vertexShader.includes('#include <worldpos_vertex>')) {
        shader.vertexShader = shader.vertexShader.replace(
          '#include <worldpos_vertex>',
          `#include <worldpos_vertex>\n${worldAssign}`
        );
      }
    }

    // 2. Fragment shader: inject collision-free uniforms + world-space FBM cloud shadow sampler
    const fragUniformHeader =
      ensureFragmentUniform(shader.fragmentShader, 'uniform float uTime;', 'uTime') +
      ensureFragmentUniform(shader.fragmentShader, 'uniform vec3 uWorldOffset;', 'uWorldOffset') +
      ensureFragmentUniform(shader.fragmentShader, 'uniform vec2 uWindDirection;', 'uWindDirection') +
      ensureFragmentUniform(shader.fragmentShader, 'uniform float uWindSpeed;', 'uWindSpeed') +
      ensureFragmentUniform(shader.fragmentShader, 'uniform vec3 uSunDirection;', 'uSunDirection') +
      ensureFragmentUniform(shader.fragmentShader, 'uniform float uCloudCoverage;', 'uCloudCoverage') +
      ensureFragmentUniform(shader.fragmentShader, 'uniform float uCloudDensity;', 'uCloudDensity') +
      ensureFragmentUniform(shader.fragmentShader, 'uniform float uCloudAltitudeMin;', 'uCloudAltitudeMin') +
      ensureFragmentUniform(shader.fragmentShader, 'uniform float uCloudAltitudeMax;', 'uCloudAltitudeMax') +
      ensureFragmentUniform(shader.fragmentShader, 'uniform float uNightFactor;', 'uNightFactor') +
      ensureFragmentUniform(shader.fragmentShader, 'uniform float uCloudShadowStrength;', 'uCloudShadowStrength');

    const shadowFragBlock = /* glsl */ `
      ${fragUniformHeader}
      varying vec3 vCloudShadowWorldPos;

      float csHash12(vec2 p) {
        vec3 p3 = fract(vec3(p.xyx) * 0.1031);
        p3 += dot(p3, p3.yzx + 33.33);
        return fract((p3.x + p3.y) * p3.z);
      }

      float csNoise2D(vec2 p) {
        vec2 i = floor(p);
        vec2 f = fract(p);
        vec2 u = f * f * (3.0 - 2.0 * f);
        return mix(
          mix(csHash12(i), csHash12(i + vec2(1.0, 0.0)), u.x),
          mix(csHash12(i + vec2(0.0, 1.0)), csHash12(i + vec2(1.0, 1.0)), u.x),
          u.y
        );
      }

      float csFbm3(vec2 p) {
        return (
          csNoise2D(p) * 0.57 +
          csNoise2D(p * 2.03 + vec2(13.7, -9.2)) * 0.29 +
          csNoise2D(p * 4.11 + vec2(-5.1, 17.3)) * 0.14
        );
      }

      float csEvalSunTransmission(vec2 absXZ) {
        if (uCloudCoverage <= 0.03 || uNightFactor >= 0.92 || uCloudShadowStrength <= 0.001) {
          return 1.0;
        }
        float midAlt = 0.5 * (uCloudAltitudeMin + uCloudAltitudeMax);
        float invSunY = 1.0 / max(0.18, abs(uSunDirection.y));
        vec2 hitXZ = absXZ + uSunDirection.xz * invSunY * midAlt;
        float advect = uTime * (22.0 + uWindSpeed * 42.0);
        vec2 sampleXZ = (hitXZ - uWindDirection * advect) * 0.00052;

        float weatherMap = csFbm3(sampleXZ);
        float anvilCell = csFbm3(sampleXZ * 2.15 + vec2(uTime * 0.012, -uTime * 0.009));
        float rawCloud = weatherMap * 0.72 + anvilCell * 0.28;

        float threshold = 1.0 - clamp(uCloudCoverage, 0.05, 0.96) * 0.88;
        float density = smoothstep(threshold - 0.14, threshold + 0.22, rawCloud);
        float cloudCov = clamp(density * uCloudDensity, 0.0, 1.0);
        float dayMask = 1.0 - smoothstep(0.45, 0.92, uNightFactor);
        float atten = clamp(cloudCov * 0.62 * uCloudShadowStrength * dayMask, 0.0, 0.88);
        return 1.0 - atten;
      }
    `;

    // Inject strictly AFTER all #include <common> uniforms (e.g. WetAsphaltShader's uniform float uTime)
    if (shader.fragmentShader.includes('#include <lights_pars_begin>')) {
      shader.fragmentShader = shader.fragmentShader.replace(
        '#include <lights_pars_begin>',
        `${shadowFragBlock}\n#include <lights_pars_begin>`
      );
    } else if (shader.fragmentShader.includes('#include <clipping_planes_pars_fragment>')) {
      shader.fragmentShader = shader.fragmentShader.replace(
        '#include <clipping_planes_pars_fragment>',
        `${shadowFragBlock}\n#include <clipping_planes_pars_fragment>`
      );
    } else {
      shader.fragmentShader = shader.fragmentShader.replace(
        '#include <common>',
        `#include <common>\n${shadowFragBlock}`
      );
    }

    const lightsBeginChunk = THREE.ShaderChunk.lights_fragment_begin;
    const dirCall = 'getDirectionalLightInfo( directionalLight, directLight );';
    if (
      shader.fragmentShader.includes('#include <lights_fragment_begin>') &&
      lightsBeginChunk &&
      lightsBeginChunk.includes(dirCall)
    ) {
      const patchedLightsBegin = lightsBeginChunk.replace(
        dirCall,
        `${dirCall}\n\tdirectLight.color *= csSunTransmittance;`
      );
      shader.fragmentShader = shader.fragmentShader.replace(
        '#include <lights_fragment_begin>',
        /* glsl */ `
        float csSunTransmittance = csEvalSunTransmission(vCloudShadowWorldPos.xz + uWorldOffset.xz);
        ${patchedLightsBegin}
        `
      );
    } else if (shader.fragmentShader.includes('#include <lights_fragment_begin>')) {
      shader.fragmentShader = shader.fragmentShader.replace(
        '#include <lights_fragment_begin>',
        /* glsl */ `
        #include <lights_fragment_begin>
        float csSunTransmittance = csEvalSunTransmission(vCloudShadowWorldPos.xz + uWorldOffset.xz);
        reflectedLight.directDiffuse *= csSunTransmittance;
        reflectedLight.directSpecular *= csSunTransmittance;
        #ifdef USE_CLEARCOAT
          clearcoatSpecularDirect *= csSunTransmittance;
        #endif
        `
      );
    }
  };

  material.needsUpdate = true;
}

export interface CloudEnvironmentProbeOptions {
  /** Minimum interval in seconds between PMREM environment captures (default: 0.4s). */
  intervalSec?: number;
  /** PMREM prefilter blur radius in radians (default: 0.015). */
  sigma?: number;
  /** Capture near plane (default: 0.1). */
  near?: number;
  /** Capture far plane (default: 6500). */
  far?: number;
  /** PMREM face size (default: 128). */
  size?: number;
  /** Use CubeCamera -> fromCubemap path instead of direct PMREMGenerator.fromScene. */
  useCubeCamera?: boolean;
}

export interface CloudProbeUpdateParams {
  renderer?: THREE.WebGLRenderer;
  scene?: THREE.Scene;
  dt?: number;
  force?: boolean;
  cameraPos?: THREE.Vector3;
  /** Optional isolated scene containing sky + volumetric cloud domes. */
  probeScene?: THREE.Scene;
  /** Optional objects inside `scene` (e.g. [skyMesh, cloudDome]) to isolate during capture. */
  captureObjects?: ReadonlyArray<THREE.Object3D>;
}

/**
 * Single-shot / throttled `PMREMGenerator` environment probe capturing live sky
 * and volumetric cloud domes into `scene.environment` while cleanly disposing old render targets.
 * Avoids redundant PMREM re-renders unless `capture()` is invoked directly (e.g. preset switches)
 * or the atmospheric state signature changes after cooldown.
 */
export class CloudEnvironmentProbe {
  public readonly intervalSec: number;
  public readonly sigma: number;
  public readonly near: number;
  public readonly far: number;
  public readonly size: number;
  public readonly useCubeCamera: boolean;

  private renderer: THREE.WebGLRenderer | null = null;
  private targetScene: THREE.Scene | null = null;
  private pmrem: THREE.PMREMGenerator | null = null;
  private envRenderTarget: THREE.WebGLRenderTarget | null = null;
  private cubeRenderTarget: THREE.WebGLCubeRenderTarget | null = null;
  private cubeCamera: THREE.CubeCamera | null = null;

  private cooldownSec = 0;
  private lastAtmSignature = '';
  private disposed = false;

  private readonly savedVisibility: Array<{ obj: THREE.Object3D; visible: boolean }> = [];
  private readonly keepVisibleSet = new Set<THREE.Object3D>();
  private readonly tmpOrigin = new THREE.Vector3(0, 0, 0);

  constructor(
    rendererOrOptions?: THREE.WebGLRenderer | CloudEnvironmentProbeOptions,
    targetScene?: THREE.Scene,
    maybeOptions?: CloudEnvironmentProbeOptions
  ) {
    let opts: CloudEnvironmentProbeOptions | undefined;
    if (rendererOrOptions && 'render' in rendererOrOptions) {
      this.renderer = rendererOrOptions;
      this.targetScene = targetScene ?? null;
      opts = maybeOptions;
    } else {
      opts = rendererOrOptions;
    }

    this.intervalSec = Math.max(0.25, opts?.intervalSec ?? DEFAULT_PROBE_INTERVAL_SEC);
    this.sigma = opts?.sigma ?? 0.015;
    this.near = opts?.near ?? 0.1;
    this.far = opts?.far ?? Math.max(3000, PERF_BUDGET.desktop.terrainAheadM * 4);
    this.size = opts?.size ?? 128;
    this.useCubeCamera = opts?.useCubeCamera ?? false;
  }

  public getEnvironmentTexture(): THREE.Texture | null {
    return this.envRenderTarget?.texture ?? null;
  }

  public reset(): void {
    this.cooldownSec = 0;
    this.lastAtmSignature = '';
  }

  private computeAtmosphereSignature(): string {
    const u = WorldEnvironmentState.uniforms;
    const sd = u.uSunDirection.value;
    const sz = u.uSkyZenithColor.value;
    const sh = u.uSkyHorizonColor.value;
    return (
      `${Math.round(sd.x * 20)},${Math.round(sd.y * 20)},${Math.round(sd.z * 20)}|` +
      `${Math.round(sz.r * 24)},${Math.round(sz.g * 24)},${Math.round(sz.b * 24)}|` +
      `${Math.round(sh.r * 24)},${Math.round(sh.g * 24)},${Math.round(sh.b * 24)}|` +
      `${Math.round(u.uCloudCoverage.value * 12)}|${Math.round(u.uNightFactor.value * 20)}|${Math.round(u.uWetness.value * 8)}`
    );
  }

  /**
   * Advances the 0.4s throttle timer and captures a fresh PMREM environment map
   * into `scene.environment` whenever due or when `force` is true.
   */
  public update(dt: number, params?: CloudProbeUpdateParams): THREE.Texture | null;
  public update(
    renderer: THREE.WebGLRenderer,
    scene: THREE.Scene,
    dt: number,
    params?: Omit<CloudProbeUpdateParams, 'renderer' | 'scene' | 'dt'>
  ): THREE.Texture | null;
  public update(
    dtOrRenderer: number | THREE.WebGLRenderer,
    sceneOrParams?: THREE.Scene | CloudProbeUpdateParams,
    maybeDt?: number,
    maybeExtra?: Omit<CloudProbeUpdateParams, 'renderer' | 'scene' | 'dt'>
  ): THREE.Texture | null {
    if (this.disposed) return null;

    let dt = 0;
    let renderer: THREE.WebGLRenderer | null = this.renderer;
    let scene: THREE.Scene | null = this.targetScene;
    let params: CloudProbeUpdateParams | undefined;

    if (typeof dtOrRenderer === 'number') {
      dt = dtOrRenderer;
      params = sceneOrParams as CloudProbeUpdateParams | undefined;
      renderer = params?.renderer ?? renderer;
      scene = params?.scene ?? scene;
    } else {
      renderer = dtOrRenderer;
      scene = sceneOrParams as THREE.Scene;
      dt = maybeDt ?? 0;
      params = maybeExtra;
    }

    if (!renderer || !scene) {
      return this.envRenderTarget?.texture ?? null;
    }

    this.renderer = renderer;
    this.targetScene = scene;

    this.cooldownSec = Math.max(0, this.cooldownSec - Math.max(0, dt));
    const force = Boolean(params?.force);

    if (!force && this.envRenderTarget) {
      if (this.cooldownSec > 0) {
        return this.envRenderTarget.texture;
      }
      const sig = this.computeAtmosphereSignature();
      if (sig === this.lastAtmSignature) {
        this.cooldownSec = this.intervalSec;
        return this.envRenderTarget.texture;
      }
    }

    return this.capture(renderer, scene, params);
  }

  public capture(
    renderer: THREE.WebGLRenderer,
    scene: THREE.Scene,
    params?: Omit<CloudProbeUpdateParams, 'renderer' | 'scene'>
  ): THREE.Texture | null {
    if (this.disposed) return null;

    this.renderer = renderer;
    this.targetScene = scene;

    if (!this.pmrem) {
      this.pmrem = new THREE.PMREMGenerator(renderer);
      if (this.useCubeCamera) {
        this.pmrem.compileCubemapShader();
      }
    }

    const sourceScene = params?.probeScene ?? scene;
    const capturePos = params?.cameraPos ?? this.tmpOrigin;
    const prevRT = this.envRenderTarget;

    const filterObjects =
      !params?.probeScene && params?.captureObjects && params.captureObjects.length > 0
        ? params.captureObjects
        : null;

    const prevFog = sourceScene.fog;
    const prevShadowAutoUpdate = renderer.shadowMap.autoUpdate;
    const prevToneMapping = renderer.toneMapping;
    if (filterObjects) {
      this.isolateCaptureObjects(sourceScene, filterObjects);
      sourceScene.fog = null;
    }

    let nextRT: THREE.WebGLRenderTarget;
    try {
      renderer.shadowMap.autoUpdate = false;
      renderer.toneMapping = LOOK_SPEC.postProcessing.toneMapping;
      if (this.useCubeCamera) {
        if (!this.cubeRenderTarget || !this.cubeCamera) {
          this.cubeRenderTarget = new THREE.WebGLCubeRenderTarget(this.size, {
            type: THREE.HalfFloatType,
            format: THREE.RGBAFormat,
            generateMipmaps: true,
            minFilter: THREE.LinearMipmapLinearFilter,
          });
          this.cubeCamera = new THREE.CubeCamera(this.near, this.far, this.cubeRenderTarget);
        }
        this.cubeCamera.position.copy(capturePos);
        this.cubeCamera.update(renderer, sourceScene);
        nextRT = this.pmrem.fromCubemap(this.cubeRenderTarget.texture);
      } else {
        nextRT = this.pmrem.fromScene(sourceScene, this.sigma, this.near, this.far, {
          size: this.size,
          position: capturePos,
        });
      }
    } finally {
      renderer.shadowMap.autoUpdate = prevShadowAutoUpdate;
      renderer.toneMapping = prevToneMapping;
      if (filterObjects) {
        sourceScene.fog = prevFog;
        this.restoreCapturedObjects();
      }
    }

    this.envRenderTarget = nextRT;
    this.cooldownSec = this.intervalSec;
    this.lastAtmSignature = this.computeAtmosphereSignature();
    scene.environment = nextRT.texture;

    if (prevRT && prevRT !== nextRT) {
      prevRT.dispose();
    }

    return nextRT.texture;
  }

  private isolateCaptureObjects(
    rootScene: THREE.Scene,
    targets: ReadonlyArray<THREE.Object3D>
  ): void {
    this.keepVisibleSet.clear();
    this.savedVisibility.length = 0;

    for (let i = 0; i < targets.length; i++) {
      let cur: THREE.Object3D | null = targets[i];
      while (cur) {
        this.keepVisibleSet.add(cur);
        if (cur === rootScene) break;
        cur = cur.parent;
      }
      targets[i].traverse((desc) => {
        this.keepVisibleSet.add(desc);
      });
    }

    rootScene.traverse((obj) => {
      if (obj === rootScene) return;
      if ((obj as THREE.Light).isLight) return;
      if (!this.keepVisibleSet.has(obj)) {
        if (obj.visible) {
          this.savedVisibility.push({ obj, visible: true });
          obj.visible = false;
        }
      }
    });
  }

  private restoreCapturedObjects(): void {
    for (let i = 0; i < this.savedVisibility.length; i++) {
      const entry = this.savedVisibility[i];
      entry.obj.visible = entry.visible;
    }
    this.savedVisibility.length = 0;
    this.keepVisibleSet.clear();
  }

  public dispose(): void {
    if (this.disposed) return;
    this.disposed = true;

    if (
      this.targetScene &&
      this.envRenderTarget &&
      this.targetScene.environment === this.envRenderTarget.texture
    ) {
      this.targetScene.environment = null;
    }

    this.envRenderTarget?.dispose();
    this.envRenderTarget = null;

    this.cubeRenderTarget?.dispose();
    this.cubeRenderTarget = null;
    this.cubeCamera = null;

    this.pmrem?.dispose();
    this.pmrem = null;

    this.savedVisibility.length = 0;
    this.keepVisibleSet.clear();
    this.renderer = null;
    this.targetScene = null;
  }
}
