import * as THREE from 'three';
import { mergeGeometries } from 'three/examples/jsm/utils/BufferGeometryUtils.js';
import { LOOK_SPEC, PERF_BUDGET } from '../core/PerfAndLookSpec';
import {
  deviceProfileManager,
  type DeviceProfileSnapshot,
  type ResolvedGraphicsTier,
  type TierBudget,
} from './DeviceProfile';

export interface RendererMetrics {
  fps: number;
  frameMs: number;
  drawCalls: number;
  triangles: number;
  geometries: number;
  textures: number;
  resolvedTier: ResolvedGraphicsTier;
  dynamicRenderScale: number;
  targetDrawCalls: number;
}

export interface StaticBatchResult {
  mergedMeshesCreated: number;
  originalMeshesReplaced: number;
  drawCallsSaved: number;
  createdMeshes: THREE.Mesh[];
}

export interface RendererOptimizerOptions {
  sunLight?: THREE.DirectionalLight | null;
  userRenderScale?: number;
  onBudgetChanged?: (budget: TierBudget, snapshot: DeviceProfileSnapshot) => void;
  onPause?: () => void;
  onResume?: () => void;
}

// Module-level zero-allocation scratch objects for hot-path culling and matrix math.
const _frustum = new THREE.Frustum();
const _projScreenMatrix = new THREE.Matrix4();
const _invGroupMatrix = new THREE.Matrix4();
const _relMatrix = new THREE.Matrix4();
const _box3 = new THREE.Box3();
const _childBox = new THREE.Box3();
const _sphere = new THREE.Sphere();
const _vec3 = new THREE.Vector3();
const _camPos = new THREE.Vector3();
const _sizeVec = new THREE.Vector2();

function resolveBucketAttributes(
  meshes: THREE.Mesh[]
): { commonAttrs: string[]; useIndexed: boolean } {
  if (meshes.length === 0) {
    return { commonAttrs: ['position'], useIndexed: false };
  }

  let allIndexed = true;
  const firstAttrs = Object.keys(meshes[0].geometry.attributes);
  const commonAttrs: string[] = [];

  for (let a = 0; a < firstAttrs.length; a++) {
    const attrName = firstAttrs[a];
    let presentEverywhere = true;
    const firstAttr = meshes[0].geometry.getAttribute(attrName);
    const itemSize = firstAttr.itemSize;

    for (let m = 1; m < meshes.length; m++) {
      const candidate = meshes[m].geometry.getAttribute(attrName);
      if (!candidate || candidate.itemSize !== itemSize) {
        presentEverywhere = false;
        break;
      }
    }
    if (presentEverywhere) {
      commonAttrs.push(attrName);
    }
  }

  for (let m = 0; m < meshes.length; m++) {
    if (!meshes[m].geometry.index) {
      allIndexed = false;
      break;
    }
  }

  return { commonAttrs, useIndexed: allIndexed };
}

function getGeometryAttrSignature(geo: THREE.BufferGeometry): string {
  const hasNormal = geo.getAttribute('normal') ? '1' : '0';
  const hasUv = geo.getAttribute('uv') ? '1' : '0';
  const hasColor = geo.getAttribute('color') ? '1' : '0';
  const hasUv1 = geo.getAttribute('uv1') ? '1' : '0';
  const indexed = geo.index ? '1' : '0';
  return `${hasNormal}${hasUv}${hasColor}${hasUv1}${indexed}`;
}

function isRenderableObject(
  obj: THREE.Object3D
): obj is THREE.Mesh | THREE.Points | THREE.Line {
  return (
    (obj as THREE.Mesh).isMesh === true ||
    (obj as THREE.Points).isPoints === true ||
    (obj as THREE.Line).isLine === true
  );
}

function isLocalLightObject(
  obj: THREE.Object3D
): obj is THREE.PointLight | THREE.SpotLight {
  return (
    (obj as THREE.PointLight).isPointLight === true ||
    (obj as THREE.SpotLight).isSpotLight === true
  );
}

/**
 * Coordinates WebGLRenderer DPR capping, dynamic resolution scaling, shadow map sizing,
 * tab/lock-screen visibility pause/resume hooks, zero-allocation frustum/distance culling,
 * and static geometry batching aligned with DeviceProfile budgets.
 */
export class RendererOptimizer {
  private static activeInstance: RendererOptimizer | null = null;

  public static getActiveInstance(): RendererOptimizer | null {
    return RendererOptimizer.activeInstance;
  }

  public static getActiveMetrics(): RendererMetrics | null {
    return RendererOptimizer.activeInstance
      ? RendererOptimizer.activeInstance.getMetrics()
      : null;
  }

  private sunLight: THREE.DirectionalLight | null;
  private userRenderScale: number;
  private onBudgetChanged?: (budget: TierBudget, snapshot: DeviceProfileSnapshot) => void;

  private appliedDpr = -1;
  private appliedShadowsEnabled: boolean | null = null;
  private appliedShadowMapSize = -1;
  private lastResolvedTier: ResolvedGraphicsTier | null = null;
  private lastDynamicScale = 1.0;

  private viewportWidth: number;
  private viewportHeight: number;
  private paused: boolean;
  private disposed = false;

  private readonly pauseCallbacks = new Set<() => void>();
  private readonly resumeCallbacks = new Set<() => void>();
  private readonly unsubscribeProfile: () => void;
  private readonly visibilityHandler: () => void;

  constructor(
    private readonly renderer: THREE.WebGLRenderer,
    private readonly scene: THREE.Scene,
    private camera: THREE.Camera,
    options: RendererOptimizerOptions = {}
  ) {
    this.sunLight = options.sunLight ?? null;
    this.userRenderScale = options.userRenderScale ?? 1.0;
    this.onBudgetChanged = options.onBudgetChanged;

    if (options.onPause) this.pauseCallbacks.add(options.onPause);
    if (options.onResume) this.resumeCallbacks.add(options.onResume);

    this.renderer.getSize(_sizeVec);
    this.viewportWidth = Math.max(
      1,
      Math.round(_sizeVec.x || (typeof window !== 'undefined' ? window.innerWidth : 1280))
    );
    this.viewportHeight = Math.max(
      1,
      Math.round(_sizeVec.y || (typeof window !== 'undefined' ? window.innerHeight : 720))
    );

    this.paused =
      typeof document !== 'undefined'
        ? document.hidden || document.visibilityState === 'hidden'
        : false;
    this.visibilityHandler = this.handleVisibilityChange.bind(this);
    if (typeof document !== 'undefined') {
      document.addEventListener('visibilitychange', this.visibilityHandler);
    }

    this.unsubscribeProfile = deviceProfileManager.subscribe(this.handleProfileUpdate);

    RendererOptimizer.activeInstance = this;
    this.applyDeviceProfileNow(deviceProfileManager.getSnapshot());
  }

  private readonly handleProfileUpdate = (): void => {
    if (this.disposed) return;
    this.applyDeviceProfileNow(deviceProfileManager.getSnapshot());
  };

  private handleVisibilityChange(): void {
    if (this.disposed || typeof document === 'undefined') return;
    const isHidden = document.visibilityState === 'hidden' || document.hidden;
    if (isHidden === this.paused) return;

    this.paused = isHidden;
    if (isHidden) {
      this.pauseCallbacks.forEach((cb) => cb());
    } else {
      this.resumeCallbacks.forEach((cb) => cb());
    }
  }

  public setCamera(camera: THREE.Camera): void {
    this.camera = camera;
  }

  public getCamera(): THREE.Camera {
    return this.camera;
  }

  public setSunLight(light: THREE.DirectionalLight | null): void {
    this.sunLight = light;
    this.appliedShadowMapSize = -1;
    this.appliedShadowsEnabled = null;
    this.applyDeviceProfileNow(deviceProfileManager.getSnapshot());
  }

  public setViewportSize(width: number, height: number): void {
    const w = Math.max(1, Math.round(width));
    const h = Math.max(1, Math.round(height));
    const changed = w !== this.viewportWidth || h !== this.viewportHeight;
    this.viewportWidth = w;
    this.viewportHeight = h;
    if (changed) {
      this.applyDprOnly(deviceProfileManager.getSnapshot(), true);
    }
  }

  public setUserRenderScale(scale: number): void {
    const clamped = Math.max(0.5, Math.min(2.0, scale));
    if (Math.abs(clamped - this.userRenderScale) < 0.005) return;
    this.userRenderScale = clamped;
    this.applyDprOnly(deviceProfileManager.getSnapshot(), false);
  }

  public isPaused(): boolean {
    return this.paused;
  }

  public onPause(cb: () => void): () => void {
    this.pauseCallbacks.add(cb);
    return () => {
      this.pauseCallbacks.delete(cb);
    };
  }

  public onResume(cb: () => void): () => void {
    this.resumeCallbacks.add(cb);
    return () => {
      this.resumeCallbacks.delete(cb);
    };
  }

  public registerVisibilityCallbacks(
    onPause?: () => void,
    onResume?: () => void
  ): () => void {
    if (onPause) this.pauseCallbacks.add(onPause);
    if (onResume) this.resumeCallbacks.add(onResume);
    return () => {
      if (onPause) this.pauseCallbacks.delete(onPause);
      if (onResume) this.resumeCallbacks.delete(onResume);
    };
  }

  private computeTargetDpr(snapshot: DeviceProfileSnapshot): number {
    const { hardware, budget, dynamicRenderScale } = snapshot;
    const isMobile =
      hardware.isSmallScreenDprCap ||
      budget.tier === 'mobile_balanced' ||
      budget.tier === 'battery_saver';
    const hardCap = isMobile ? PERF_BUDGET.mobile.maxDpr : 1.75;

    if (budget.tier === 'battery_saver') {
      // Strictly cap Battery Saver at 1.0 DPR (scaling down cleanly if dynamic scaler engages).
      return Math.max(0.5, Math.min(1.0, dynamicRenderScale));
    }

    const tierMaxDpr = Math.min(hardCap, budget.maxDpr);
    const effective = deviceProfileManager.computeEffectiveDpr(this.userRenderScale);
    return Math.max(0.5, Math.min(tierMaxDpr, effective));
  }

  private applyDprOnly(snapshot: DeviceProfileSnapshot, forceResize: boolean): void {
    const targetDpr = this.computeTargetDpr(snapshot);
    const dprChanged = Math.abs(targetDpr - this.appliedDpr) > 0.004;
    if (!dprChanged && !forceResize) return;

    if (dprChanged) {
      this.appliedDpr = targetDpr;
      this.renderer.setPixelRatio(targetDpr);
    }
    this.renderer.setSize(this.viewportWidth, this.viewportHeight, false);
  }

  private updateShadowLight(
    light: THREE.Light,
    shadowsEnabled: boolean,
    mapSize: number,
    frustumHalf: number
  ): void {
    const shadow = (light as THREE.DirectionalLight | THREE.SpotLight).shadow;
    if (!shadow) return;

    if (!shadowsEnabled) {
      if (shadow.map) {
        shadow.map.dispose();
        shadow.map = null;
      }
      return;
    }

    if (shadow.mapSize.x !== mapSize || shadow.mapSize.y !== mapSize) {
      shadow.mapSize.set(mapSize, mapSize);
      if (shadow.map) {
        shadow.map.dispose();
        shadow.map = null;
      }
    }

    if ((light as THREE.DirectionalLight).isDirectionalLight) {
      shadow.bias = LOOK_SPEC.shadows.bias;
      shadow.normalBias = LOOK_SPEC.shadows.normalBias;
      const cam = shadow.camera as THREE.OrthographicCamera;
      if (cam && cam.isOrthographicCamera) {
        cam.left = -frustumHalf;
        cam.right = frustumHalf;
        cam.top = frustumHalf;
        cam.bottom = -frustumHalf;
        cam.near = LOOK_SPEC.shadows.near;
        cam.far = LOOK_SPEC.shadows.far;
        cam.updateProjectionMatrix();
      }
    }
  }

  private applyShadowBudget(budget: TierBudget): void {
    const isMobile = budget.tier === 'mobile_balanced' || budget.tier === 'battery_saver';
    const platformBudget = isMobile ? PERF_BUDGET.mobile : PERF_BUDGET.desktop;
    const shadowsEnabled = budget.shadowsEnabled;
    const mapSize = Math.min(budget.shadowMapSize, platformBudget.shadowMapSize);
    const frustumHalf = platformBudget.shadowFrustumHalfM;

    if (
      this.appliedShadowsEnabled === shadowsEnabled &&
      this.appliedShadowMapSize === mapSize
    ) {
      return;
    }

    const wasEnabled = this.appliedShadowsEnabled;
    this.appliedShadowsEnabled = shadowsEnabled;
    this.appliedShadowMapSize = mapSize;

    this.renderer.shadowMap.enabled = shadowsEnabled;
    this.renderer.shadowMap.autoUpdate = shadowsEnabled;

    if (this.sunLight) {
      this.updateShadowLight(this.sunLight, shadowsEnabled, mapSize, frustumHalf);
    } else {
      this.scene.traverse((obj) => {
        if ((obj as THREE.Light).isLight && obj.castShadow) {
          this.updateShadowLight(obj as THREE.Light, shadowsEnabled, mapSize, frustumHalf);
        }
      });
    }

    if (shadowsEnabled && (!wasEnabled || this.appliedShadowMapSize !== mapSize)) {
      this.renderer.shadowMap.needsUpdate = true;
    }
  }

  public applyDeviceProfileNow(
    snapshot: DeviceProfileSnapshot = deviceProfileManager.getSnapshot()
  ): void {
    this.lastDynamicScale = snapshot.dynamicRenderScale;
    this.applyDprOnly(snapshot, false);
    this.applyShadowBudget(snapshot.budget);

    if (this.lastResolvedTier !== snapshot.resolvedTier) {
      this.lastResolvedTier = snapshot.resolvedTier;
      this.onBudgetChanged?.(snapshot.budget, snapshot);
    }
  }

  /**
   * Zero-allocation frame timing entry point feeding DeviceProfile's adaptive scaler
   * and adjusting DPR cleanly whenever dynamicRenderScale steps.
   */
  public recordFrameTime(frameMs: number): number {
    const nextScale = deviceProfileManager.recordFrameTime(frameMs);
    if (nextScale !== this.lastDynamicScale) {
      this.lastDynamicScale = nextScale;
      this.applyDprOnly(deviceProfileManager.getSnapshot(), false);
    }
    return nextScale;
  }

  /**
   * Computes an axis-aligned world-space bounding box for `node` using module-level scratch math.
   * Returns `1` when bounds were accumulated, `0` when empty, or `-1` if an uncullable subtree
   * (e.g. sky/cloud/shader-displaced mesh with `neverCull` or `frustumCulled = false`) is present.
   */
  private computeWorldBoxZeroAlloc(node: THREE.Object3D, outBox: THREE.Box3): -1 | 0 | 1 {
    if (node.userData && node.userData.neverCull === true) {
      return -1;
    }

    const asInstanced = node as THREE.InstancedMesh;
    if (asInstanced.isInstancedMesh) {
      if (!asInstanced.frustumCulled) return -1;
      if (asInstanced.boundingBox !== null) {
        _childBox.copy(asInstanced.boundingBox).applyMatrix4(asInstanced.matrixWorld);
        outBox.union(_childBox);
        return 1;
      }
      if (asInstanced.boundingSphere !== null) {
        _sphere.copy(asInstanced.boundingSphere).applyMatrix4(asInstanced.matrixWorld);
        _sphere.getBoundingBox(_childBox);
        outBox.union(_childBox);
        return 1;
      }
      if (asInstanced.count > 0 && asInstanced.count <= 2048) {
        asInstanced.computeBoundingBox();
        if (asInstanced.boundingBox !== null) {
          _childBox.copy(asInstanced.boundingBox).applyMatrix4(asInstanced.matrixWorld);
          outBox.union(_childBox);
          return 1;
        }
      }
      return -1;
    }

    if (isRenderableObject(node)) {
      if (!node.frustumCulled) return -1;
      const geo = node.geometry;
      if (!geo) return 0;
      if (geo.boundingBox === null) {
        geo.computeBoundingBox();
      }
      if (geo.boundingBox !== null && !geo.boundingBox.isEmpty()) {
        _childBox.copy(geo.boundingBox).applyMatrix4(node.matrixWorld);
        outBox.union(_childBox);
        return 1;
      }
      return 0;
    }

    let status: -1 | 0 | 1 = 0;
    const children = node.children;
    for (let i = 0, len = children.length; i < len; i++) {
      const childStatus = this.computeWorldBoxZeroAlloc(children[i], outBox);
      if (childStatus === -1) {
        return -1;
      }
      if (childStatus === 1) {
        status = 1;
      }
    }
    return status;
  }

  private cullNodeZeroAlloc(node: THREE.Object3D, maxDist: number): number {
    if (node.userData && node.userData.neverCull === true) {
      return 0;
    }

    // Cull non-sun point/spot lights encountered directly in the hierarchy.
    if (isLocalLightObject(node)) {
      _vec3.setFromMatrixPosition(node.matrixWorld);
      const range = node.distance > 0 ? node.distance : 75;
      const maxRange = maxDist + range;
      const distSq = _vec3.distanceToSquared(_camPos);
      _sphere.set(_vec3, range);
      const visible = distSq <= maxRange * maxRange && _frustum.intersectsSphere(_sphere);
      node.visible = visible;
      return visible ? 0 : 1;
    }

    if (isRenderableObject(node)) {
      if (!node.frustumCulled) return 0;
      _box3.makeEmpty();
      if (this.computeWorldBoxZeroAlloc(node, _box3) !== 1 || _box3.isEmpty()) {
        return 0;
      }
      _box3.getBoundingSphere(_sphere);
      const limit = maxDist + _sphere.radius;
      const distSq = _vec3.subVectors(_sphere.center, _camPos).lengthSq();
      const visible = distSq <= limit * limit && _frustum.intersectsBox(_box3);
      node.visible = visible;
      return visible ? 0 : 1;
    }

    // Group / container node: test group bounds when self-contained; recurse when visible or container-level.
    const children = node.children;
    if (children.length === 0) return 0;

    _box3.makeEmpty();
    const boundsStatus = this.computeWorldBoxZeroAlloc(node, _box3);
    if (boundsStatus === 1 && !_box3.isEmpty()) {
      _box3.getBoundingSphere(_sphere);
      const limit = maxDist + _sphere.radius;
      const distSq = _vec3.subVectors(_sphere.center, _camPos).lengthSq();
      const visible = distSq <= limit * limit && _frustum.intersectsBox(_box3);
      if (!visible) {
        node.visible = false;
        return 1;
      }
      node.visible = true;
    } else if (boundsStatus === -1) {
      node.visible = true;
    }

    let culledCount = 0;
    for (let i = 0, len = children.length; i < len; i++) {
      culledCount += this.cullNodeZeroAlloc(children[i], maxDist);
    }
    return culledCount;
  }

  /**
   * Zero-allocation Frustum & Distance Culler toggling `.visible` cleanly on chunk groups,
   * particle systems (`THREE.Points`), meshes, and non-sun `PointLight`/`SpotLight` nodes.
   */
  public cullHierarchy(
    camera: THREE.Camera,
    roots: THREE.Object3D | ReadonlyArray<THREE.Object3D>,
    maxDistSq: number,
    lights?: ReadonlyArray<THREE.Light>
  ): number {
    camera.updateMatrixWorld();
    camera.matrixWorldInverse.copy(camera.matrixWorld).invert();
    _projScreenMatrix.multiplyMatrices(camera.projectionMatrix, camera.matrixWorldInverse);
    _frustum.setFromProjectionMatrix(_projScreenMatrix);
    _camPos.setFromMatrixPosition(camera.matrixWorld);

    const maxDist = Math.sqrt(Math.max(0, maxDistSq));
    let culled = 0;

    if (Array.isArray(roots)) {
      const rootList = roots as ReadonlyArray<THREE.Object3D>;
      for (let i = 0, len = rootList.length; i < len; i++) {
        const root = rootList[i];
        root.updateMatrixWorld();
        culled += this.cullNodeZeroAlloc(root, maxDist);
      }
    } else {
      const singleRoot = roots as THREE.Object3D;
      singleRoot.updateMatrixWorld();
      culled += this.cullNodeZeroAlloc(singleRoot, maxDist);
    }

    if (lights) {
      for (let i = 0, len = lights.length; i < len; i++) {
        const light = lights[i];
        if (!isLocalLightObject(light)) {
          continue;
        }
        light.updateMatrixWorld();
        _vec3.setFromMatrixPosition(light.matrixWorld);
        const range = light.distance > 0 ? light.distance : 75;
        const limit = maxDist + range;
        const distSq = _vec3.distanceToSquared(_camPos);
        _sphere.set(_vec3, range);
        const visible = distSq <= limit * limit && _frustum.intersectsSphere(_sphere);
        light.visible = visible;
        if (!visible) culled++;
      }
    }

    return culled;
  }

  /**
   * Static geometry consolidation helper grouping static child meshes by material UUID
   * (plus shadow flags, layer mask, and attribute signature) and merging them via Three.js
   * `mergeGeometries` to reduce draw calls below mobile/desktop budgets.
   */
  public static mergeStaticGroup(
    group: THREE.Object3D,
    onGeoCreated?: (geo: THREE.BufferGeometry) => void
  ): StaticBatchResult {
    group.updateMatrixWorld(true);
    _invGroupMatrix.copy(group.matrixWorld).invert();

    const buckets = new Map<
      string,
      {
        material: THREE.Material;
        castShadow: boolean;
        receiveShadow: boolean;
        layersMask: number;
        meshes: THREE.Mesh[];
      }
    >();

    group.traverse((obj) => {
      const mesh = obj as THREE.Mesh;
      if (!mesh.isMesh) return;
      if (!mesh.visible) return;
      if ((mesh as THREE.InstancedMesh).isInstancedMesh) return;
      if ((mesh as THREE.SkinnedMesh).isSkinnedMesh) return;
      if (Array.isArray(mesh.material) || !mesh.material) return;
      if (!mesh.geometry || !mesh.geometry.getAttribute('position')) return;

      let cur: THREE.Object3D | null = mesh;
      while (cur) {
        if (cur.userData?.dynamic === true || cur.userData?.noBatch === true) return;
        if (cur === group) break;
        cur = cur.parent;
      }

      const attrSig = getGeometryAttrSignature(mesh.geometry);
      const key = `${mesh.material.uuid}|${mesh.castShadow ? 1 : 0}|${mesh.receiveShadow ? 1 : 0}|${mesh.layers.mask}|${attrSig}`;

      let bucket = buckets.get(key);
      if (!bucket) {
        bucket = {
          material: mesh.material,
          castShadow: mesh.castShadow,
          receiveShadow: mesh.receiveShadow,
          layersMask: mesh.layers.mask,
          meshes: [],
        };
        buckets.set(key, bucket);
      }
      bucket.meshes.push(mesh);
    });

    const createdMeshes: THREE.Mesh[] = [];
    let originalMeshesReplaced = 0;

    buckets.forEach((bucket) => {
      if (bucket.meshes.length < 2) return;

      const { commonAttrs, useIndexed } = resolveBucketAttributes(bucket.meshes);
      const clonedGeos: THREE.BufferGeometry[] = [];

      for (let i = 0; i < bucket.meshes.length; i++) {
        const srcMesh = bucket.meshes[i];
        let cloned = srcMesh.geometry.clone();

        if (!useIndexed && cloned.index) {
          const nonIndexed = cloned.toNonIndexed();
          cloned.dispose();
          cloned = nonIndexed;
        }

        const existingNames = Object.keys(cloned.attributes);
        for (let a = 0; a < existingNames.length; a++) {
          const attrName = existingNames[a];
          if (!commonAttrs.includes(attrName)) {
            cloned.deleteAttribute(attrName);
          }
        }

        _relMatrix.multiplyMatrices(_invGroupMatrix, srcMesh.matrixWorld);
        cloned.applyMatrix4(_relMatrix);
        clonedGeos.push(cloned);
      }

      const mergedGeo = mergeGeometries(clonedGeos, false);
      for (let i = 0; i < clonedGeos.length; i++) {
        clonedGeos[i].dispose();
      }

      if (!mergedGeo) return;

      mergedGeo.computeBoundingBox();
      mergedGeo.computeBoundingSphere();
      onGeoCreated?.(mergedGeo);

      const mergedMesh = new THREE.Mesh(mergedGeo, bucket.material);
      mergedMesh.name = `batched_${bucket.material.name || bucket.material.uuid.slice(0, 8)}`;
      mergedMesh.castShadow = bucket.castShadow;
      mergedMesh.receiveShadow = bucket.receiveShadow;
      mergedMesh.layers.mask = bucket.layersMask;
      group.add(mergedMesh);
      createdMeshes.push(mergedMesh);

      for (let i = 0; i < bucket.meshes.length; i++) {
        const orig = bucket.meshes[i];
        orig.removeFromParent();
        originalMeshesReplaced++;
      }
    });

    const mergedMeshesCreated = createdMeshes.length;
    return {
      mergedMeshesCreated,
      originalMeshesReplaced,
      drawCallsSaved: Math.max(0, originalMeshesReplaced - mergedMeshesCreated),
      createdMeshes,
    };
  }

  public mergeOrBatchStaticMeshes(group: THREE.Object3D): StaticBatchResult {
    return RendererOptimizer.mergeStaticGroup(group);
  }

  public getMetrics(): RendererMetrics {
    const snap = deviceProfileManager.getSnapshot();
    return {
      fps: snap.fps,
      frameMs: snap.avgFrameMs,
      drawCalls: this.renderer.info.render.calls,
      triangles: this.renderer.info.render.triangles,
      geometries: this.renderer.info.memory.geometries,
      textures: this.renderer.info.memory.textures,
      resolvedTier: snap.resolvedTier,
      dynamicRenderScale: snap.dynamicRenderScale,
      targetDrawCalls: snap.budget.targetDrawCalls,
    };
  }

  public dispose(): void {
    if (this.disposed) return;
    this.disposed = true;

    this.unsubscribeProfile();
    if (typeof document !== 'undefined') {
      document.removeEventListener('visibilitychange', this.visibilityHandler);
    }
    this.pauseCallbacks.clear();
    this.resumeCallbacks.clear();

    if (RendererOptimizer.activeInstance === this) {
      RendererOptimizer.activeInstance = null;
    }
  }
}
