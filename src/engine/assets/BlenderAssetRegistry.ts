import * as THREE from 'three';
import { GLTFLoader } from 'three/examples/jsm/loaders/GLTFLoader.js';
import { DRACOLoader } from 'three/examples/jsm/loaders/DRACOLoader.js';
import { mergeGeometries } from 'three/examples/jsm/utils/BufferGeometryUtils.js';
import { normalizeMaterialTextureSpaces } from '../../core/PerfAndLookSpec';

export interface AssetManifestEntry {
  id: number;
  name: string;
  category: string;
  status: string;
  integrated: boolean;
  glbAbsolutePath: string;
  glbWebPath: string;
  blendAbsolutePath: string;
  previewPaths: string[];
  triangleCount: number;
  vertexCount: number;
  fileSizeBytes: number;
  fileSizeHuman: string;
  dimensionsMeters: { width: number; height: number; length: number };
  boundsMin: { x: number; y: number; z: number };
  boundsMax: { x: number; y: number; z: number };
  originGroundOffset: number;
  forwardAxis: string;
  dracoCompressed: boolean;
  materials: string[];
  childNodes: string[];
  anchors: {
    wheelCenters?: Record<string, [number, number, number]>;
    wheelRadius?: number;
    rearWheelRadius?: number;
    headlights?: Array<[number, number, number]>;
    taillights?: Array<[number, number, number]>;
    exhausts?: Array<[number, number, number]>;
    cockpitCam?: [number, number, number];
    hoodCam?: [number, number, number];
    extra?: Record<string, unknown>;
  };
  notes: string;
}

export interface AssetManifest {
  project: string;
  blenderVersion: string;
  gltfForwardAxis: string;
  dracoEnabled: boolean;
  imageFormat: string;
  updatedAt: string;
  assets: AssetManifestEntry[];
}

export interface LoadedBlenderAsset {
  entry: AssetManifestEntry;
  scene: THREE.Group;
}

export interface ExtractedPart {
  geometry: THREE.BufferGeometry;
  material: THREE.Material;
}

export interface DisposeObjectOptions {
  disposeGeometries?: boolean;
  disposeMaterials?: boolean;
  disposeTextures?: boolean;
}

const MATERIAL_TEXTURE_SLOTS = [
  'map',
  'emissiveMap',
  'normalMap',
  'roughnessMap',
  'metalnessMap',
  'aoMap',
  'bumpMap',
  'alphaMap',
  'displacementMap',
  'envMap',
  'lightMap',
  'specularMap',
  'clearcoatMap',
  'clearcoatNormalMap',
  'clearcoatRoughnessMap',
  'sheenColorMap',
  'sheenRoughnessMap',
  'transmissionMap',
  'thicknessMap',
] as const;

/**
 * Ensures all PBR materials on a loaded scene follow color-space discipline:
 * SRGBColorSpace for albedo/emissive maps, NoColorSpace for linear data maps.
 */
function normalizeSceneMaterials(root: THREE.Object3D): void {
  const seen = new Set<THREE.Material>();
  root.traverse((obj) => {
    const m = obj as THREE.Mesh;
    if (!m.isMesh || !m.material) return;
    const mats = Array.isArray(m.material) ? m.material : [m.material];
    for (const mat of mats) {
      if (!mat || seen.has(mat)) continue;
      seen.add(mat);
      normalizeMaterialTextureSpaces(mat);
    }
  });
}

function toNonIndexedOwned(geo: THREE.BufferGeometry): THREE.BufferGeometry {
  if (!geo.index) return geo;
  const nonIdx = geo.toNonIndexed();
  geo.dispose();
  return nonIdx;
}

/**
 * Central manifest-driven loader and template cache for all 41 Blender GLB assets.
 * Uses local Draco decoders at `/draco/` with zero external network dependencies.
 */
export class BlenderAssetRegistry {
  public static readonly DRACO_DECODER_PATH = '/draco/';
  private static _instance: BlenderAssetRegistry | null = null;
  public static get instance(): BlenderAssetRegistry {
    if (!BlenderAssetRegistry._instance) {
      BlenderAssetRegistry._instance = new BlenderAssetRegistry();
    }
    return BlenderAssetRegistry._instance;
  }

  /**
   * Safely disposes unused cloned geometries, materials, and (optionally) textures on any Object3D
   * without double-disposing shared references. Leave `disposeTextures: false` when disposing
   * shallow clones that still share textures with cached templates.
   */
  public static disposeObject3D(root: THREE.Object3D, options: DisposeObjectOptions = {}): void {
    const {
      disposeGeometries = true,
      disposeMaterials = true,
      disposeTextures = false,
    } = options;
    const geos = new Set<THREE.BufferGeometry>();
    const mats = new Set<THREE.Material>();
    const textures = new Set<THREE.Texture>();

    root.traverse((obj) => {
      const mesh = obj as THREE.Mesh;
      if (!mesh.isMesh) return;
      if (disposeGeometries && mesh.geometry) {
        geos.add(mesh.geometry);
      }
      if (mesh.material) {
        const list = Array.isArray(mesh.material) ? mesh.material : [mesh.material];
        for (const mat of list) {
          if (!mat) continue;
          if (disposeMaterials) mats.add(mat);
          if (disposeTextures) {
            const record = mat as unknown as Record<string, unknown>;
            for (const slot of MATERIAL_TEXTURE_SLOTS) {
              const tex = record[slot];
              if (tex && typeof tex === 'object' && 'isTexture' in tex) {
                textures.add(tex as THREE.Texture);
              }
            }
          }
        }
      }
    });

    for (const tex of textures) tex.dispose();
    for (const mat of mats) mat.dispose();
    for (const geo of geos) geo.dispose();
  }

  private readonly gltfLoader: GLTFLoader;
  private readonly dracoLoader: DRACOLoader;
  private manifest: AssetManifest | null = null;
  private manifestPromise: Promise<AssetManifest | null> | null = null;
  private readonly templates = new Map<string, LoadedBlenderAsset>();
  private readonly inflight = new Map<string, Promise<LoadedBlenderAsset | null>>();

  public isReady = false;
  public loadedCount = 0;
  public totalCount = 0;

  private constructor() {
    this.dracoLoader = new DRACOLoader();
    this.dracoLoader.setDecoderPath(BlenderAssetRegistry.DRACO_DECODER_PATH);
    this.gltfLoader = new GLTFLoader();
    this.gltfLoader.setDRACOLoader(this.dracoLoader);
  }

  public getDracoDecoderPath(): string {
    return BlenderAssetRegistry.DRACO_DECODER_PATH;
  }

  /**
   * Verifies that the local `/draco/` decoder files are reachable when running in a browser.
   */
  public async verifyDracoSetup(): Promise<boolean> {
    if (typeof fetch !== 'function') return false;
    try {
      const res = await fetch(`${BlenderAssetRegistry.DRACO_DECODER_PATH}draco_wasm_wrapper.js`, {
        method: 'HEAD',
      });
      return res.ok;
    } catch {
      return false;
    }
  }

  public async loadManifest(): Promise<AssetManifest | null> {
    if (this.manifest) return this.manifest;
    if (this.manifestPromise) return this.manifestPromise;

    this.manifestPromise = (async () => {
      try {
        const res = await fetch('/models/asset-manifest.json');
        if (!res.ok) {
          this.manifestPromise = null;
          return null;
        }
        const data = (await res.json()) as AssetManifest;
        if (!data || !Array.isArray(data.assets)) {
          this.manifestPromise = null;
          return null;
        }
        for (const asset of data.assets) {
          if (typeof asset.originGroundOffset !== 'number' || !Number.isFinite(asset.originGroundOffset)) {
            const fallbackMinY = asset.boundsMin?.y;
            asset.originGroundOffset =
              typeof fallbackMinY === 'number' && Number.isFinite(fallbackMinY) ? fallbackMinY : 0;
          }
        }
        this.manifest = data;
        this.totalCount = data.assets.length;
        return data;
      } catch {
        this.manifestPromise = null;
        return null;
      }
    })();
    return this.manifestPromise;
  }

  public getEntry(name: string): AssetManifestEntry | null {
    return this.manifest?.assets.find((a) => a.name === name) ?? null;
  }

  public getOriginGroundOffset(name: string): number {
    const entry = this.getEntry(name);
    if (!entry) return 0;
    return Number.isFinite(entry.originGroundOffset) ? entry.originGroundOffset : 0;
  }

  public getManifest(): AssetManifest | null {
    return this.manifest;
  }

  public async loadAsset(name: string): Promise<LoadedBlenderAsset | null> {
    const cached = this.templates.get(name);
    if (cached) return cached;

    const existing = this.inflight.get(name);
    if (existing) return existing;

    const job = (async (): Promise<LoadedBlenderAsset | null> => {
      const manifest = await this.loadManifest();
      const entry = manifest?.assets.find((a) => a.name === name);
      if (!entry) return null;

      try {
        const gltf = await this.gltfLoader.loadAsync(entry.glbWebPath);
        gltf.scene.updateMatrixWorld(true);
        normalizeSceneMaterials(gltf.scene);
        gltf.scene.traverse((obj) => {
          const m = obj as THREE.Mesh;
          if (!m.isMesh) return;
          const lower = m.name.toLowerCase();
          const isSmallOrInterior =
            /interior|emitter|glass|lens|blinker|brake|beacon|neon|canopy_lights|signal/.test(lower);
          m.castShadow = !isSmallOrInterior;
          m.receiveShadow = true;
        });

        if (!Number.isFinite(entry.originGroundOffset)) {
          const box = new THREE.Box3().setFromObject(gltf.scene);
          entry.originGroundOffset = box.isEmpty() ? 0 : box.min.y;
        }

        const wrapped: LoadedBlenderAsset = { entry, scene: gltf.scene };
        this.templates.set(name, wrapped);
        this.loadedCount = this.templates.size;
        return wrapped;
      } catch (err) {
        console.warn(`[BlenderAssetRegistry] Failed loading ${entry.glbWebPath}:`, err);
        return null;
      } finally {
        this.inflight.delete(name);
      }
    })();

    this.inflight.set(name, job);
    return job;
  }

  public async preloadAll(onProgress?: (loaded: number, total: number) => void): Promise<void> {
    const manifest = await this.loadManifest();
    if (!manifest || !manifest.assets) {
      this.isReady = true;
      return;
    }
    this.totalCount = manifest.assets.length;
    // Load sequentially in small batches of 4 to avoid choking WebGL/worker decode
    const names = manifest.assets.map((a) => a.name);
    for (let i = 0; i < names.length; i += 4) {
      const batch = names.slice(i, i + 4);
      await Promise.all(batch.map((n) => this.loadAsset(n)));
      onProgress?.(this.loadedCount, this.totalCount);
    }
    this.isReady = true;
  }

  public cloneTemplate(
    name: string
  ): { group: THREE.Group; entry: AssetManifestEntry; originGroundOffset: number } | null {
    const tpl = this.templates.get(name);
    if (!tpl) return null;
    const cloned = tpl.scene.clone(true);
    cloned.updateMatrixWorld(true);
    const originGroundOffset = Number.isFinite(tpl.entry.originGroundOffset)
      ? tpl.entry.originGroundOffset
      : 0;
    return { group: cloned, entry: tpl.entry, originGroundOffset };
  }

  public async loadPlayerCar(): Promise<{
    group: THREE.Group;
    entry: AssetManifestEntry;
    originGroundOffset: number;
  } | null> {
    const loaded = await this.loadAsset('player-apex-supercar');
    if (!loaded) return null;
    const originGroundOffset = Number.isFinite(loaded.entry.originGroundOffset)
      ? loaded.entry.originGroundOffset
      : 0;
    return { group: loaded.scene.clone(true), entry: loaded.entry, originGroundOffset };
  }

  public getTrafficTemplate(name: string): LoadedBlenderAsset | null {
    return this.templates.get(name) ?? null;
  }

  /**
   * Disposes a cloned Object3D's geometries/materials (and optionally owned textures).
   */
  public disposeClonedObject(root: THREE.Object3D, options?: DisposeObjectOptions): void {
    BlenderAssetRegistry.disposeObject3D(root, options);
  }

  /**
   * Extracts a merged BufferGeometry + first Material for matching child mesh names,
   * baking each mesh's transform relative to the template root cleanly for InstancedMesh use.
   */
  public extractPart(
    assetName: string,
    nameMatcher: RegExp | ((meshName: string, matName: string) => boolean),
    options?: { normalizeAttributes?: boolean }
  ): ExtractedPart | null {
    const tpl = this.templates.get(assetName);
    if (!tpl) return null;
    tpl.scene.updateMatrixWorld(true);
    const rootInv = tpl.scene.matrixWorld.clone().invert();
    const geos: THREE.BufferGeometry[] = [];
    let chosenMat: THREE.Material | null = null;

    tpl.scene.traverse((obj) => {
      const mesh = obj as THREE.Mesh;
      if (!mesh.isMesh || !mesh.geometry) return;
      const mats = Array.isArray(mesh.material) ? mesh.material : [mesh.material];
      const matName = mats[0]?.name ?? '';
      const matched =
        typeof nameMatcher === 'function'
          ? nameMatcher(mesh.name, matName)
          : nameMatcher.test(mesh.name) || nameMatcher.test(matName);
      if (!matched) return;

      if (!chosenMat && mats[0]) {
        chosenMat = mats[0];
      }
      const g = mesh.geometry.clone();
      const relMat = new THREE.Matrix4().multiplyMatrices(rootInv, mesh.matrixWorld);
      g.applyMatrix4(relMat);
      // Ensure uniform attributes so mergeGeometries never rejects mixed indexed/non-indexed parts
      const nonIdx = toNonIndexedOwned(g);
      if (!nonIdx.getAttribute('normal')) nonIdx.computeVertexNormals();
      if (!nonIdx.getAttribute('uv')) {
        const count = nonIdx.getAttribute('position').count;
        nonIdx.setAttribute('uv', new THREE.BufferAttribute(new Float32Array(count * 2), 2));
      }
      if (options?.normalizeAttributes !== false) {
        for (const attrName of Object.keys(nonIdx.attributes)) {
          if (attrName !== 'position' && attrName !== 'normal' && attrName !== 'uv') {
            nonIdx.deleteAttribute(attrName);
          }
        }
      }
      geos.push(nonIdx);
    });

    if (geos.length === 0 || !chosenMat) {
      for (const g of geos) g.dispose();
      return null;
    }
    const merged = geos.length === 1 ? geos[0] : mergeGeometries(geos, false);
    if (geos.length > 1) {
      for (const g of geos) g.dispose();
    }
    if (!merged) return null;
    merged.computeBoundingSphere();
    return { geometry: merged, material: chosenMat };
  }

  /**
   * Builds a multi-material merged BufferGeometry + Material[] array from an entire asset
   * so any complex Blender asset (landmark, pylon, crane, gantry, etc.) renders as 1 Mesh
   * with full PBR textures preserved!
   */
  public extractMultiMaterialMerged(
    assetName: string,
    excludeMatcher?: RegExp
  ): { geometry: THREE.BufferGeometry; materials: THREE.Material[] } | null {
    const tpl = this.templates.get(assetName);
    if (!tpl) return null;
    tpl.scene.updateMatrixWorld(true);
    const rootInv = tpl.scene.matrixWorld.clone().invert();

    const byMat = new Map<THREE.Material, THREE.BufferGeometry[]>();
    const matOrder: THREE.Material[] = [];

    tpl.scene.traverse((obj) => {
      const mesh = obj as THREE.Mesh;
      if (!mesh.isMesh || !mesh.geometry) return;
      if (excludeMatcher && excludeMatcher.test(mesh.name)) return;

      const mats = Array.isArray(mesh.material) ? mesh.material : [mesh.material];
      const relMat = new THREE.Matrix4().multiplyMatrices(rootInv, mesh.matrixWorld);
      const groups =
        mesh.geometry.groups.length > 0 && Array.isArray(mesh.material)
          ? mesh.geometry.groups
          : [{ start: 0, count: mesh.geometry.index ? mesh.geometry.index.count : mesh.geometry.getAttribute('position').count, materialIndex: 0 }];

      // Fast path for single-material mesh
      if (mats.length <= 1 || groups.length <= 1) {
        const mat = mats[0];
        if (!mat) return;
        const g = mesh.geometry.clone();
        g.applyMatrix4(relMat);
        const nonIdx = toNonIndexedOwned(g);
        if (!nonIdx.getAttribute('normal')) nonIdx.computeVertexNormals();
        if (!nonIdx.getAttribute('uv')) {
          nonIdx.setAttribute('uv', new THREE.BufferAttribute(new Float32Array(nonIdx.getAttribute('position').count * 2), 2));
        }
        for (const attrName of Object.keys(nonIdx.attributes)) {
          if (attrName !== 'position' && attrName !== 'normal' && attrName !== 'uv') {
            nonIdx.deleteAttribute(attrName);
          }
        }
        if (!byMat.has(mat)) {
          byMat.set(mat, []);
          matOrder.push(mat);
        }
        byMat.get(mat)!.push(nonIdx);
      } else {
        // Multi-primitive mesh: split by material group cleanly
        const baseNonIdx = mesh.geometry.index ? mesh.geometry.toNonIndexed() : mesh.geometry.clone();
        baseNonIdx.applyMatrix4(relMat);
        if (!baseNonIdx.getAttribute('normal')) baseNonIdx.computeVertexNormals();
        if (!baseNonIdx.getAttribute('uv')) {
          baseNonIdx.setAttribute('uv', new THREE.BufferAttribute(new Float32Array(baseNonIdx.getAttribute('position').count * 2), 2));
        }
        const posArr = baseNonIdx.getAttribute('position').array as Float32Array;
        const normArr = baseNonIdx.getAttribute('normal').array as Float32Array;
        const uvArr = baseNonIdx.getAttribute('uv').array as Float32Array;

        for (const grp of groups) {
          const mat = mats[grp.materialIndex ?? 0] ?? mats[0];
          if (!mat) continue;
          const sg = new THREE.BufferGeometry();
          const s = grp.start;
          const e = grp.start + grp.count;
          sg.setAttribute('position', new THREE.BufferAttribute(posArr.slice(s * 3, e * 3), 3));
          sg.setAttribute('normal', new THREE.BufferAttribute(normArr.slice(s * 3, e * 3), 3));
          sg.setAttribute('uv', new THREE.BufferAttribute(uvArr.slice(s * 2, e * 2), 2));
          if (!byMat.has(mat)) {
            byMat.set(mat, []);
            matOrder.push(mat);
          }
          byMat.get(mat)!.push(sg);
        }
        baseNonIdx.dispose();
      }
    });

    if (matOrder.length === 0) return null;
    const perMatMerged: THREE.BufferGeometry[] = [];
    for (const mat of matOrder) {
      const list = byMat.get(mat)!;
      const m = list.length === 1 ? list[0] : mergeGeometries(list, false);
      if (list.length > 1) list.forEach((g) => g.dispose());
      if (m) perMatMerged.push(m);
    }
    if (perMatMerged.length === 0) return null;
    const finalGeo = mergeGeometries(perMatMerged, true);
    perMatMerged.forEach((g) => g.dispose());
    if (!finalGeo) return null;
    finalGeo.computeBoundingSphere();
    return { geometry: finalGeo, materials: matOrder };
  }

  public dispose(): void {
    for (const tpl of this.templates.values()) {
      BlenderAssetRegistry.disposeObject3D(tpl.scene, {
        disposeGeometries: true,
        disposeMaterials: true,
        disposeTextures: true,
      });
    }
    this.dracoLoader.dispose();
    this.templates.clear();
    this.inflight.clear();
    this.manifest = null;
    this.manifestPromise = null;
    this.isReady = false;
    this.loadedCount = 0;
    this.totalCount = 0;
    if (BlenderAssetRegistry._instance === this) {
      BlenderAssetRegistry._instance = null;
    }
  }
}
