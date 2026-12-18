import * as THREE from 'three';
import { PERF_BUDGET } from '../../core/PerfAndLookSpec';

export interface PlanarReflectionOptions {
  /** Whether the planar scene re-render pass is enabled (defaults to PERF_BUDGET.desktop.usePlanarSceneRerender = false). */
  enabled?: boolean;
  /** Render target resolution multiplier relative to renderer drawing buffer (default: 0.5). */
  resolutionScale?: number;
  /** Oblique near-plane bias in meters to avoid clipping curbs/tires on curved/banked roads (default: 0.12). */
  clipBias?: number;
  /** Initial render target width if rendered before first resize (default: 640). */
  initialWidth?: number;
  /** Initial render target height if rendered before first resize (default: 360). */
  initialHeight?: number;
}

/**
 * Half-resolution planar reflection render pass mirrored across the active road plane.
 * Floating-Origin safe: recomputes `virtualCamera` and `textureMatrix` from current
 * rebased world coordinates every frame.
 * Honors `enabled` (defaulting to `PERF_BUDGET.desktop.usePlanarSceneRerender = false`)
 * with lazy FBO allocation and a 1x1 fallback texture so shader bindings never break or leak FBOs.
 */
export class PlanarReflectionPass {
  public readonly textureMatrix = new THREE.Matrix4();
  public enabled: boolean;

  private renderTarget: THREE.WebGLRenderTarget | null = null;
  private readonly fallbackTexture: THREE.DataTexture;
  private resolutionScale: number;
  private readonly clipBias: number;
  private targetWidth: number;
  private targetHeight: number;

  private readonly virtualCamera = new THREE.PerspectiveCamera();
  private readonly reflectorPlane = new THREE.Plane();
  private readonly normal = new THREE.Vector3();
  private readonly reflectorWorldPos = new THREE.Vector3();
  private readonly cameraWorldPos = new THREE.Vector3();
  private readonly lookAtPos = new THREE.Vector3();
  private readonly viewVec = new THREE.Vector3();
  private readonly targetVec = new THREE.Vector3();
  private readonly rotationMatrix = new THREE.Matrix4();
  private readonly clipPlane = new THREE.Vector4();
  private readonly qVec = new THREE.Vector4();
  private readonly drawSize = new THREE.Vector2();
  private readonly prevVisibleFlags: boolean[] = [];

  constructor(options: PlanarReflectionOptions = {}) {
    this.enabled = options.enabled ?? PERF_BUDGET.desktop.usePlanarSceneRerender;
    this.resolutionScale = THREE.MathUtils.clamp(options.resolutionScale ?? 0.5, 0.2, 1.0);
    this.clipBias = options.clipBias ?? 0.12;
    this.targetWidth = Math.max(64, Math.round(options.initialWidth ?? 640));
    this.targetHeight = Math.max(64, Math.round(options.initialHeight ?? 360));

    const blackPixel = new Uint8Array([0, 0, 0, 255]);
    this.fallbackTexture = new THREE.DataTexture(blackPixel, 1, 1, THREE.RGBAFormat);
    this.fallbackTexture.minFilter = THREE.LinearFilter;
    this.fallbackTexture.magFilter = THREE.LinearFilter;
    this.fallbackTexture.needsUpdate = true;
    this.fallbackTexture.name = 'planarReflectionFallback';

    if (this.enabled) {
      this.ensureRenderTarget();
    }
  }

  private ensureRenderTarget(): THREE.WebGLRenderTarget {
    if (!this.renderTarget) {
      this.renderTarget = new THREE.WebGLRenderTarget(this.targetWidth, this.targetHeight, {
        minFilter: THREE.LinearFilter,
        magFilter: THREE.LinearFilter,
        format: THREE.RGBAFormat,
        type: THREE.HalfFloatType,
        depthBuffer: true,
        stencilBuffer: false,
        generateMipmaps: false,
      });
      this.renderTarget.texture.name = 'planarReflectionMap';
    }
    return this.renderTarget;
  }

  public setEnabled(enabled: boolean): void {
    if (this.enabled === enabled) return;
    this.enabled = enabled;
    if (!enabled && this.renderTarget) {
      this.renderTarget.dispose();
      this.renderTarget = null;
    }
  }

  /**
   * Reflection render target texture sampled by WetAsphaltShader (`uReflectionMap`).
   * Safely returns a 1x1 fallback texture when disabled so shader bindings never break.
   */
  public get texture(): THREE.Texture {
    return this.enabled && this.renderTarget ? this.renderTarget.texture : this.fallbackTexture;
  }

  /**
   * Adjusts reflection resolution multiplier (e.g. 0.5 for High/Ultra, 0.35 for Balanced).
   */
  public setResolutionScale(scale: number): void {
    const clamped = THREE.MathUtils.clamp(scale, 0.2, 1.0);
    if (Math.abs(clamped - this.resolutionScale) < 1e-4) return;
    this.resolutionScale = clamped;
  }

  /**
   * Mirrors `sourceCamera` across `(reflectPoint, reflectNormal)`, hides `objectsToHide`
   * to eliminate WebGL texture feedback loops, renders into the half-res target with
   * `shadowMap.autoUpdate` disabled, and cleanly restores all renderer & visibility state.
   */
  public render(
    renderer: THREE.WebGLRenderer,
    scene: THREE.Scene,
    sourceCamera: THREE.Camera,
    reflectPoint: THREE.Vector3,
    reflectNormal: THREE.Vector3,
    objectsToHide: ReadonlyArray<THREE.Object3D> = []
  ): void {
    if (!this.enabled) {
      return;
    }

    const rt = this.ensureRenderTarget();
    renderer.getDrawingBufferSize(this.drawSize);
    const desiredW = Math.max(64, Math.round(this.drawSize.x * this.resolutionScale));
    const desiredH = Math.max(64, Math.round(this.drawSize.y * this.resolutionScale));
    if (desiredW !== this.targetWidth || desiredH !== this.targetHeight) {
      this.targetWidth = desiredW;
      this.targetHeight = desiredH;
      rt.setSize(desiredW, desiredH);
    }

    sourceCamera.updateMatrixWorld();
    this.reflectorWorldPos.copy(reflectPoint);
    this.cameraWorldPos.setFromMatrixPosition(sourceCamera.matrixWorld);
    this.normal.copy(reflectNormal);
    if (this.normal.lengthSq() < 1e-6) {
      this.normal.set(0, 1, 0);
    } else {
      this.normal.normalize();
    }

    // Ensure camera is strictly above the reflection plane before mirroring
    this.viewVec.subVectors(this.reflectorWorldPos, this.cameraWorldPos);
    if (this.viewVec.dot(this.normal) >= -0.02) {
      return;
    }

    // Reflect camera position across road plane
    this.viewVec.reflect(this.normal).negate().add(this.reflectorWorldPos);

    // Reflect lookAt target across road plane
    this.rotationMatrix.extractRotation(sourceCamera.matrixWorld);
    this.lookAtPos.set(0, 0, -1).applyMatrix4(this.rotationMatrix).add(this.cameraWorldPos);

    this.targetVec.subVectors(this.reflectorWorldPos, this.lookAtPos);
    this.targetVec.reflect(this.normal).negate().add(this.reflectorWorldPos);

    // Configure mirrored virtual camera
    this.virtualCamera.position.copy(this.viewVec);
    this.virtualCamera.up.set(0, 1, 0).applyMatrix4(this.rotationMatrix).reflect(this.normal);
    this.virtualCamera.lookAt(this.targetVec);

    if ((sourceCamera as THREE.PerspectiveCamera).isPerspectiveCamera) {
      const persp = sourceCamera as THREE.PerspectiveCamera;
      this.virtualCamera.fov = persp.fov;
      this.virtualCamera.aspect = persp.aspect;
      this.virtualCamera.near = persp.near;
      this.virtualCamera.far = persp.far;
    } else {
      this.virtualCamera.near = 0.15;
      this.virtualCamera.far = 16000;
    }
    this.virtualCamera.layers.mask = sourceCamera.layers.mask;
    this.virtualCamera.updateMatrixWorld(true);
    this.virtualCamera.projectionMatrix.copy(sourceCamera.projectionMatrix);

    // Compute world-to-reflection-UV projection matrix (Floating-Origin safe)
    this.textureMatrix.set(
      0.5, 0.0, 0.0, 0.5,
      0.0, 0.5, 0.0, 0.5,
      0.0, 0.0, 0.5, 0.5,
      0.0, 0.0, 0.0, 1.0
    );
    this.textureMatrix.multiply(this.virtualCamera.projectionMatrix);
    this.textureMatrix.multiply(this.virtualCamera.matrixWorldInverse);

    // Apply Lengyel oblique near-plane clipping along road plane
    this.reflectorPlane.setFromNormalAndCoplanarPoint(this.normal, this.reflectorWorldPos);
    this.reflectorPlane.applyMatrix4(this.virtualCamera.matrixWorldInverse);
    this.clipPlane.set(
      this.reflectorPlane.normal.x,
      this.reflectorPlane.normal.y,
      this.reflectorPlane.normal.z,
      this.reflectorPlane.constant
    );

    const proj = this.virtualCamera.projectionMatrix;
    this.qVec.x = (Math.sign(this.clipPlane.x) + proj.elements[8]) / proj.elements[0];
    this.qVec.y = (Math.sign(this.clipPlane.y) + proj.elements[9]) / proj.elements[5];
    this.qVec.z = -1.0;
    this.qVec.w = (1.0 + proj.elements[10]) / proj.elements[14];

    const dotCQ = this.clipPlane.dot(this.qVec);
    if (Math.abs(dotCQ) > 1e-5) {
      this.clipPlane.multiplyScalar(2.0 / dotCQ);
      proj.elements[2] = this.clipPlane.x;
      proj.elements[6] = this.clipPlane.y;
      proj.elements[10] = this.clipPlane.z + 1.0 - this.clipBias;
      proj.elements[14] = this.clipPlane.w;
    }

    // Save renderer & visibility state cleanly before offscreen render
    const prevRenderTarget = renderer.getRenderTarget();
    const prevXrEnabled = renderer.xr.enabled;
    const prevShadowAutoUpdate = renderer.shadowMap.autoUpdate;

    this.prevVisibleFlags.length = objectsToHide.length;
    for (let i = 0; i < objectsToHide.length; i++) {
      this.prevVisibleFlags[i] = objectsToHide[i].visible;
      objectsToHide[i].visible = false;
    }

    try {
      renderer.xr.enabled = false;
      renderer.shadowMap.autoUpdate = false;
      renderer.setRenderTarget(rt);
      renderer.state.buffers.depth.setMask(true);
      renderer.clear(true, true, false);
      renderer.render(scene, this.virtualCamera);
    } finally {
      for (let i = 0; i < objectsToHide.length; i++) {
        objectsToHide[i].visible = this.prevVisibleFlags[i];
      }
      renderer.xr.enabled = prevXrEnabled;
      renderer.shadowMap.autoUpdate = prevShadowAutoUpdate;
      renderer.setRenderTarget(prevRenderTarget);

      const viewport = (sourceCamera as THREE.Camera & { viewport?: THREE.Vector4 }).viewport;
      if (viewport !== undefined) {
        renderer.state.viewport(viewport);
      }
    }
  }

  public dispose(): void {
    if (this.renderTarget) {
      this.renderTarget.dispose();
      this.renderTarget = null;
    }
    this.fallbackTexture.dispose();
  }
}

/**
 * Collects meshes within `root` using `targetMaterial` (useful as `objectsToHide`
 * so road ribbons are hidden during reflection capture while guardrails, tunnels,
 * streetlights, cliffs, sky, and cars still reflect cleanly).
 */
export function collectMeshesByMaterial(
  root: THREE.Object3D,
  targetMaterial: THREE.Material,
  out: THREE.Object3D[] = []
): THREE.Object3D[] {
  out.length = 0;
  root.traverse((obj) => {
    const mesh = obj as THREE.Mesh;
    if (!mesh.isMesh) return;
    if (Array.isArray(mesh.material)) {
      if (mesh.material.includes(targetMaterial)) out.push(mesh);
    } else if (mesh.material === targetMaterial) {
      out.push(mesh);
    }
  });
  return out;
}
