import * as THREE from 'three';
import { WorldEnvironmentState } from '../WorldEnvironmentState';

export interface WaveImpulse {
  absX: number;
  absZ: number;
  radiusM: number;
  strength: number;
}

export interface InteractiveWaveSimOptions {
  /** Square world-space domain covered by the FBO centered on the player (meters). */
  domainSizeM?: number;
  /** Texture resolution along each axis (default 128 -> 128x128). */
  resolution?: number;
  /** Shallow capillary-gravity wave propagation speed in m/s. */
  waveSpeedMps?: number;
  /** Exponential velocity damping rate (1/s). */
  damping?: number;
}

const DEFAULT_DOMAIN_SIZE_M = 64.0;
const DEFAULT_RESOLUTION = 128;
const DEFAULT_WAVE_SPEED_MPS = 4.2;
const DEFAULT_DAMPING = 1.65;
const MAX_IMPULSES = 24;
const MAX_SUBSTEP_DT = 1 / 110;
const TELEPORT_RESET_DIST_SQ = 32 * 32;

const WAVE_VERTEX_SHADER = /* glsl */ `
  varying vec2 vUv;

  void main() {
    vUv = uv;
    gl_Position = vec4(position.xy, 0.0, 1.0);
  }
`;

const WAVE_FRAGMENT_SHADER = /* glsl */ `
  precision highp float;

  uniform sampler2D uPrevState;
  uniform vec2 uScrollUV;
  uniform vec2 uMoveUV;
  uniform float uDt;
  uniform float uResolution;
  uniform float uCellSize;
  uniform float uWaveSpeed;
  uniform float uDamping;
  uniform float uByteEncoded;
  uniform int uImpulseCount;
  uniform vec4 uImpulses[${MAX_IMPULSES}];

  varying vec2 vUv;

  vec2 decodeHV(vec4 raw) {
    if (uByteEncoded > 0.5) {
      return vec2((raw.r - 0.5) * 2.0, (raw.g - 0.5) * 8.0);
    }
    return raw.rg;
  }

  float sampleHeight(vec2 uv) {
    if (uv.x < 0.002 || uv.x > 0.998 || uv.y < 0.002 || uv.y > 0.998) {
      return 0.0;
    }
    vec4 raw = texture2D(uPrevState, uv);
    return decodeHV(raw).x;
  }

  void main() {
    float texel = 1.0 / uResolution;
    vec2 uvPrev = vUv + uScrollUV;

    float hC = 0.0;
    float vC = 0.0;
    bool insidePrev = (
      uvPrev.x >= 0.002 && uvPrev.x <= 0.998 &&
      uvPrev.y >= 0.002 && uvPrev.y <= 0.998
    );

    if (insidePrev) {
      vec2 hv = decodeHV(texture2D(uPrevState, uvPrev));
      hC = hv.x;
      vC = hv.y;
    }

    // 9-point isotropic Laplacian eliminates diamond grid anisotropy on circular ripples & V-wakes
    float hL = sampleHeight(uvPrev + vec2(-texel, 0.0));
    float hR = sampleHeight(uvPrev + vec2( texel, 0.0));
    float hD = sampleHeight(uvPrev + vec2(0.0, -texel));
    float hU = sampleHeight(uvPrev + vec2(0.0,  texel));

    float hDL = sampleHeight(uvPrev + vec2(-texel, -texel));
    float hDR = sampleHeight(uvPrev + vec2( texel, -texel));
    float hUL = sampleHeight(uvPrev + vec2(-texel,  texel));
    float hUR = sampleHeight(uvPrev + vec2( texel,  texel));

    float laplacian = (
      4.0 * (hL + hR + hD + hU) +
      (hDL + hDR + hUL + hUR) -
      20.0 * hC
    ) / (6.0 * uCellSize * uCellSize);

    // Clamp effective Courant factor to stay strictly within CFL stability
    float maxSafeC = (0.62 * uCellSize) / max(0.0005, uDt);
    float cEff = min(uWaveSpeed, maxSafeC);

    float accel = cEff * cEff * laplacian - uDamping * vC;
    float vNext = vC + accel * uDt;
    float hNext = hC + vNext * uDt;

    // Finite-difference horizontal surface gradients for normals (nx, nz)
    float dhdx = (hR - hL) / (2.0 * uCellSize);
    float dhdz = (hU - hD) / (2.0 * uCellSize);

    // Inject Gaussian tire contact impulses & swept high-speed V-wake impulses
    float moveLenSq = dot(uMoveUV, uMoveUV);
    for (int i = 0; i < ${MAX_IMPULSES}; i++) {
      if (i >= uImpulseCount) break;
      vec4 imp = uImpulses[i];
      float sigmaUV = max(0.004, imp.z);
      float invTwoSigmaSq = 0.5 / (sigmaUV * sigmaUV);

      // Swept segment for impulses moving with the player footprint prevents high-speed dotted wakes
      vec2 deltaToCar = imp.xy - vec2(0.5);
      bool isCarLocal = dot(deltaToCar, deltaToCar) < (0.14 * 0.14);
      vec2 closestDelta;
      float dSq;
      if (isCarLocal && moveLenSq > 0.000025) {
        vec2 segA = imp.xy - uMoveUV;
        vec2 ab = uMoveUV;
        float t = clamp(dot(vUv - segA, ab) / moveLenSq, 0.0, 1.0);
        closestDelta = vUv - (segA + ab * t);
        dSq = dot(closestDelta, closestDelta);
      } else {
        closestDelta = vUv - imp.xy;
        dSq = dot(closestDelta, closestDelta);
      }

      if (dSq < sigmaUV * sigmaUV * 16.0) {
        float g = exp(-dSq * invTwoSigmaSq);
        float impulseH = imp.w * g * 0.032;
        vNext += imp.w * g * 1.25;
        hNext += impulseH;

        // Instant analytical normal gradient contribution for injected ripple
        float domainM = uCellSize * uResolution;
        vec2 deltaM = closestDelta * domainM;
        float sigmaM = sigmaUV * domainM;
        float gradScale = -impulseH / max(0.02, sigmaM * sigmaM);
        dhdx += gradScale * deltaM.x;
        dhdz += gradScale * deltaM.y;
      }
    }

    // Absorbing sponge border prevents outgoing waves from reflecting off the 64m boundary
    float edgeDist = min(min(vUv.x, 1.0 - vUv.x), min(vUv.y, 1.0 - vUv.y));
    float sponge = smoothstep(0.0, 0.065, edgeDist);
    hNext = clamp(hNext * sponge, -0.85, 0.85);
    vNext = clamp(vNext * sponge, -4.0, 4.0);

    vec3 surfNormal = normalize(vec3(-dhdx, 1.0, -dhdz));

    if (uByteEncoded > 0.5) {
      gl_FragColor = vec4(
        clamp(hNext * 0.5 + 0.5, 0.0, 1.0),
        clamp(vNext * 0.125 + 0.5, 0.0, 1.0),
        clamp(surfNormal.x * 0.5 + 0.5, 0.0, 1.0),
        clamp(surfNormal.z * 0.5 + 0.5, 0.0, 1.0)
      );
    } else {
      gl_FragColor = vec4(hNext, vNext, surfNormal.x, surfNormal.z);
    }
  }
`;

let sharedFallbackFlatTex: THREE.DataTexture | null = null;
function getFlatWaveTexture(): THREE.DataTexture {
  if (!sharedFallbackFlatTex) {
    const data = new Float32Array([0, 0, 0, 0]);
    sharedFallbackFlatTex = new THREE.DataTexture(data, 1, 1, THREE.RGBAFormat, THREE.FloatType);
    sharedFallbackFlatTex.minFilter = THREE.NearestFilter;
    sharedFallbackFlatTex.magFilter = THREE.NearestFilter;
    sharedFallbackFlatTex.colorSpace = THREE.NoColorSpace;
    sharedFallbackFlatTex.needsUpdate = true;
  }
  return sharedFallbackFlatTex;
}

/**
 * 128x128 ping-pong HalfFloat/Float FBO 2D damped wave-equation solver covering a 64m x 64m
 * world-space window centered dynamically on the player car with exact UV scroll invariance
 * across vehicle motion and Floating-Origin rebasing.
 */
export class InteractiveWaveSim {
  public readonly domainSizeM: number;
  public readonly resolution: number;
  public readonly cellSizeM: number;

  private targets: [THREE.WebGLRenderTarget, THREE.WebGLRenderTarget] | null = null;
  private readIndex = 0;
  private isByteEncoded = false;
  private needsClear = true;
  private disposed = false;

  private hasPrevCenter = false;
  private prevCenterAbsX = 0;
  private prevCenterAbsZ = 0;

  private readonly simScene: THREE.Scene;
  private readonly simCamera: THREE.OrthographicCamera;
  private readonly quadGeo: THREE.PlaneGeometry;
  private readonly simMat: THREE.ShaderMaterial;
  private readonly quadMesh: THREE.Mesh;

  private readonly impulseUniformArray: THREE.Vector4[];
  private readonly clearColorScratch = new THREE.Color();
  private readonly byteClearColor = new THREE.Color(0.5, 0.5, 0.5);
  private readonly zeroClearColor = new THREE.Color(0, 0, 0);

  constructor(
    rendererOrOptions?: THREE.WebGLRenderer | InteractiveWaveSimOptions,
    maybeOptions?: InteractiveWaveSimOptions
  ) {
    const renderer =
      rendererOrOptions && 'render' in rendererOrOptions ? rendererOrOptions : undefined;
    const options =
      rendererOrOptions && !('render' in rendererOrOptions)
        ? rendererOrOptions
        : maybeOptions;

    this.domainSizeM = options?.domainSizeM ?? DEFAULT_DOMAIN_SIZE_M;
    this.resolution = options?.resolution ?? DEFAULT_RESOLUTION;
    this.cellSizeM = this.domainSizeM / this.resolution;

    this.impulseUniformArray = Array.from(
      { length: MAX_IMPULSES },
      () => new THREE.Vector4(0, 0, 0.01, 0)
    );

    this.simScene = new THREE.Scene();
    this.simCamera = new THREE.OrthographicCamera(-1, 1, 1, -1, 0, 1);
    this.quadGeo = new THREE.PlaneGeometry(2, 2);

    this.simMat = new THREE.ShaderMaterial({
      depthTest: false,
      depthWrite: false,
      toneMapped: false,
      fog: false,
      uniforms: {
        uPrevState: { value: getFlatWaveTexture() },
        uScrollUV: { value: new THREE.Vector2(0, 0) },
        uMoveUV: { value: new THREE.Vector2(0, 0) },
        uDt: { value: 1 / 120 },
        uResolution: { value: this.resolution },
        uCellSize: { value: this.cellSizeM },
        uWaveSpeed: { value: options?.waveSpeedMps ?? DEFAULT_WAVE_SPEED_MPS },
        uDamping: { value: options?.damping ?? DEFAULT_DAMPING },
        uByteEncoded: { value: 0.0 },
        uImpulseCount: { value: 0 },
        uImpulses: { value: this.impulseUniformArray },
      },
      vertexShader: WAVE_VERTEX_SHADER,
      fragmentShader: WAVE_FRAGMENT_SHADER,
    });

    this.quadMesh = new THREE.Mesh(this.quadGeo, this.simMat);
    this.quadMesh.frustumCulled = false;
    this.simScene.add(this.quadMesh);

    if (renderer) {
      this.ensureRenderTargets(renderer);
      this.clearTargets(renderer);
      WorldEnvironmentState.uniforms.uInteractiveWaveTex.value =
        this.targets![this.readIndex].texture;
    }
  }

  private ensureRenderTargets(renderer: THREE.WebGLRenderer): void {
    if (this.targets || this.disposed) return;

    const hasHalfFloat =
      renderer.extensions.has('EXT_color_buffer_half_float') ||
      renderer.extensions.has('EXT_color_buffer_float');
    const hasFloat = renderer.extensions.has('EXT_color_buffer_float');
    const hasFloatLinear = renderer.extensions.has('OES_texture_float_linear');

    let texType: THREE.TextureDataType = THREE.HalfFloatType;
    let filter: THREE.MagnificationTextureFilter = THREE.LinearFilter;
    this.isByteEncoded = false;

    if (hasHalfFloat) {
      texType = THREE.HalfFloatType;
      filter = THREE.LinearFilter;
    } else if (hasFloat) {
      texType = THREE.FloatType;
      filter = hasFloatLinear ? THREE.LinearFilter : THREE.NearestFilter;
    } else {
      texType = THREE.UnsignedByteType;
      filter = THREE.LinearFilter;
      this.isByteEncoded = true;
    }

    const rtOpts: THREE.RenderTargetOptions = {
      type: texType,
      format: THREE.RGBAFormat,
      minFilter: filter,
      magFilter: filter,
      wrapS: THREE.ClampToEdgeWrapping,
      wrapT: THREE.ClampToEdgeWrapping,
      depthBuffer: false,
      stencilBuffer: false,
      generateMipmaps: false,
      colorSpace: THREE.NoColorSpace,
    };

    this.targets = [
      new THREE.WebGLRenderTarget(this.resolution, this.resolution, rtOpts),
      new THREE.WebGLRenderTarget(this.resolution, this.resolution, rtOpts),
    ];
    this.simMat.uniforms.uByteEncoded.value = this.isByteEncoded ? 1.0 : 0.0;
    this.needsClear = true;
  }

  private clearTargets(renderer: THREE.WebGLRenderer): void {
    if (!this.targets) return;

    const prevTarget = renderer.getRenderTarget();
    const prevAutoClear = renderer.autoClear;
    const prevClearAlpha = renderer.getClearAlpha();
    renderer.getClearColor(this.clearColorScratch);

    if (this.isByteEncoded) {
      renderer.setClearColor(this.byteClearColor, 0.5);
    } else {
      renderer.setClearColor(this.zeroClearColor, 0.0);
    }
    renderer.autoClear = false;

    for (let i = 0; i < 2; i++) {
      renderer.setRenderTarget(this.targets[i]);
      renderer.clear(true, false, false);
    }

    renderer.setClearColor(this.clearColorScratch, prevClearAlpha);
    renderer.autoClear = prevAutoClear;
    renderer.setRenderTarget(prevTarget);
    this.needsClear = false;
  }

  public getOutputTexture(): THREE.Texture | null {
    return this.targets ? this.targets[this.readIndex].texture : null;
  }

  public getCenterAbs(out = new THREE.Vector2()): THREE.Vector2 {
    return out.set(this.prevCenterAbsX, this.prevCenterAbsZ);
  }

  public getDomainSizeMeters(): number {
    return this.domainSizeM;
  }

  /**
   * Advances the 2D damped wave equation in stable substeps, preserving true world-space
   * positions via exact UV scrolling `(deltaAbsX / 64, deltaAbsZ / 64)`, and binds the
   * resulting height/velocity/normal texture directly to `WorldEnvironmentState.uniforms.uInteractiveWaveTex`.
   */
  public step(
    renderer: THREE.WebGLRenderer,
    dt: number,
    playerAbsX: number,
    playerAbsZ: number,
    impulses: ReadonlyArray<WaveImpulse> = []
  ): THREE.Texture {
    if (this.disposed) {
      return getFlatWaveTexture();
    }

    this.ensureRenderTargets(renderer);
    if (!this.targets) {
      return getFlatWaveTexture();
    }

    if (this.needsClear) {
      this.clearTargets(renderer);
    }

    if (!Number.isFinite(playerAbsX) || !Number.isFinite(playerAbsZ)) {
      return this.targets[this.readIndex].texture;
    }

    let deltaAbsX = 0;
    let deltaAbsZ = 0;
    if (this.hasPrevCenter) {
      deltaAbsX = playerAbsX - this.prevCenterAbsX;
      deltaAbsZ = playerAbsZ - this.prevCenterAbsZ;

      // Teleport / recovery jump clears stale waves instead of warping across the grid
      if (deltaAbsX * deltaAbsX + deltaAbsZ * deltaAbsZ > TELEPORT_RESET_DIST_SQ) {
        this.clearTargets(renderer);
        deltaAbsX = 0;
        deltaAbsZ = 0;
      }
    }
    this.hasPrevCenter = true;
    this.prevCenterAbsX = playerAbsX;
    this.prevCenterAbsZ = playerAbsZ;

    const clampedDt = THREE.MathUtils.clamp(dt, 0, 0.05);
    if (clampedDt <= 1e-6 && impulses.length === 0) {
      const currentTex = this.targets[this.readIndex].texture;
      WorldEnvironmentState.uniforms.uInteractiveWaveTex.value = currentTex;
      return currentTex;
    }

    const invDomain = 1.0 / this.domainSizeM;
    const scrollU = deltaAbsX * invDomain;
    const scrollV = deltaAbsZ * invDomain;

    // Pack valid impulses centered on current (playerAbsX, playerAbsZ)
    let activeImpulseCount = 0;
    const limit = Math.min(impulses.length, MAX_IMPULSES);
    for (let i = 0; i < limit; i++) {
      const imp = impulses[i];
      if (!Number.isFinite(imp.strength) || Math.abs(imp.strength) < 1e-5) continue;
      const u = 0.5 + (imp.absX - playerAbsX) * invDomain;
      const v = 0.5 + (imp.absZ - playerAbsZ) * invDomain;
      if (u < -0.15 || u > 1.15 || v < -0.15 || v > 1.15) continue;

      const radiusUV = Math.max(0.25, imp.radiusM) * invDomain;
      this.impulseUniformArray[activeImpulseCount].set(u, v, radiusUV, imp.strength);
      activeImpulseCount++;
    }

    // Run at least 2 ping-pong passes when active so finite-diff normals reflect fresh impulses immediately
    const effectiveDt = Math.max(1 / 120, clampedDt);
    const substeps = Math.max(
      2,
      Math.min(4, Math.ceil(effectiveDt / MAX_SUBSTEP_DT))
    );
    const subDt = effectiveDt / substeps;

    const prevTarget = renderer.getRenderTarget();
    const prevAutoClear = renderer.autoClear;
    renderer.autoClear = false;

    const uScroll = this.simMat.uniforms.uScrollUV.value as THREE.Vector2;
    const uMove = this.simMat.uniforms.uMoveUV.value as THREE.Vector2;
    this.simMat.uniforms.uDt.value = subDt;

    for (let s = 0; s < substeps; s++) {
      const writeIndex = 1 - this.readIndex;
      const readTarget = this.targets[this.readIndex];
      const writeTarget = this.targets[writeIndex];

      this.simMat.uniforms.uPrevState.value = readTarget.texture;
      if (s === 0) {
        uScroll.set(scrollU, scrollV);
        uMove.set(scrollU, scrollV);
        this.simMat.uniforms.uImpulseCount.value = activeImpulseCount;
      } else {
        uScroll.set(0, 0);
        uMove.set(0, 0);
        this.simMat.uniforms.uImpulseCount.value = 0;
      }

      renderer.setRenderTarget(writeTarget);
      renderer.render(this.simScene, this.simCamera);
      this.readIndex = writeIndex;
    }

    renderer.autoClear = prevAutoClear;
    renderer.setRenderTarget(prevTarget);

    const outTex = this.targets[this.readIndex].texture;
    WorldEnvironmentState.uniforms.uInteractiveWaveTex.value = outTex;
    return outTex;
  }

  public reset(renderer?: THREE.WebGLRenderer): void {
    this.hasPrevCenter = false;
    this.prevCenterAbsX = 0;
    this.prevCenterAbsZ = 0;
    this.needsClear = true;
    this.readIndex = 0;

    if (renderer && this.targets) {
      this.clearTargets(renderer);
      WorldEnvironmentState.uniforms.uInteractiveWaveTex.value =
        this.targets[this.readIndex].texture;
    }
  }

  public dispose(): void {
    if (this.disposed) return;
    this.disposed = true;

    if (this.targets) {
      const currentTex = WorldEnvironmentState.uniforms.uInteractiveWaveTex.value;
      if (currentTex === this.targets[0].texture || currentTex === this.targets[1].texture) {
        WorldEnvironmentState.uniforms.uInteractiveWaveTex.value = getFlatWaveTexture();
      }
      this.targets[0].dispose();
      this.targets[1].dispose();
      this.targets = null;
    }

    this.quadGeo.dispose();
    this.simMat.dispose();
  }
}
