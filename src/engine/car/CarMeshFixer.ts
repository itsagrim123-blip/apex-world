import * as THREE from 'three';
import {
  LOOK_SPEC,
  normalizeMaterialTextureSpaces,
  VEHICLE_AXIS_GROUND_RULE,
} from '../../core/PerfAndLookSpec';

export interface PlayerWheelRigInput {
  pivot: THREE.Object3D;
  wheelGroup: THREE.Object3D;
  restY: number;
  isFront: boolean;
  radius?: number;
}

export interface CustomWheelCornerRig {
  corner: 'FL' | 'FR' | 'RL' | 'RR';
  isFront: boolean;
  isLeft: boolean;
  radius: number;
  width: number;
  steerPivot: THREE.Group;
  camberPivot: THREE.Group;
  spinPivot: THREE.Group;
  wheelNode: THREE.Object3D;
  rotorNode: THREE.Object3D | null;
  caliperNode: THREE.Object3D | null;
  basePos: THREE.Vector3;
}

export interface FixPlayerCarMeshOptions {
  isCustomGlb?: boolean;
  disposeReplacedGeometries?: boolean;
  wheelRigs?: PlayerWheelRigInput[];
  expectedRadius?: number;
}

export interface WheelSuspensionBoundsResult {
  steerRad: number;
  compressions: number[];
}

export interface CarMeshFixReport {
  bodyMeshesCreaseFixed: number;
  zFightMeshesFixed: number;
  wheelsCentered: number;
  groundShiftY: number;
  lowestTireMinY: number;
  shadowCastEnabledCount: number;
  shadowCastDisabledCount: number;
  fixedGeometries: THREE.BufferGeometry[];
  dispose: () => void;
}

const DEFAULT_CREASE_ANGLE_DEG = 38;
const Z_FIGHT_OFFSET_M = 0.003;

const RE_NON_MESH_VFX = /cone|flame|exhaust_flame|shadow|bounce|spill|flare|spray|particle/i;
const RE_WHEEL_ASSEMBLY = /\b(wheel|tire|tyre|rim|alloy|spoke|hub|rotor|brake_?disc|caliper)\b|wheel_?(fl|fr|rl|rr)|tire_?(fl|fr|rl|rr)|rim_?(fl|fr|rl|rr)/i;
const RE_NOT_WHEEL = /steering|arch|well|house|fender|flare|liner|tub|skirt/i;
const RE_CALIPER_OR_ROTOR = /caliper|brake_?pad|rotor|brake_?disc|hat/i;
const RE_TIRE = /tire|tyre/i;
const RE_LENS_OR_COVER = /headlight|head_?light|taillight|tail_?light|tail_?cover|lamp_?cover|lens|fog_?light|blinker|indicator|brake_?light|third_?light|light_?cover/i;
const RE_EMITTER = /emitter|third_?light/i;
const RE_EMBLEM_OR_BADGE = /emblem|badge|logo|crest|decal|script|lettering|monogram|nameplate|license|numplate|plate_?face|sticker|seam/i;
const RE_GLASS = /glass|windshield|windscreen|window|canopy|sunroof|visor|overlay/i;
const RE_INTERIOR = /cockpit|interior|seat|dash|instrument|cluster|gauge|console|steering|cabin|pedal|shifter|gearstick|headrest|carpet|floor_?mat|door_?panel|inner_?trim/i;
const RE_FASTENER = /bolt|nut|screw|fastener|rivet|lug|stud|washer|pin|clip|valve|center_?lock/i;

// Reusable scratch objects for mesh inspection (non-reentrant helpers only)
const _boxA = new THREE.Box3();
const _boxB = new THREE.Box3();
const _vecA = new THREE.Vector3();
const _vecB = new THREE.Vector3();
const _vecC = new THREE.Vector3();
const _matA = new THREE.Matrix4();
const _matB = new THREE.Matrix4();
const _mat3A = new THREE.Matrix3();
const _normalMat = new THREE.Matrix3();

function getAncestryNameChain(obj: THREE.Object3D, stopAt: THREE.Object3D): string {
  const parts: string[] = [];
  let cur: THREE.Object3D | null = obj;
  while (cur && cur !== stopAt) {
    if (cur.name) parts.push(cur.name);
    cur = cur.parent;
  }
  return parts.join(' ');
}

function getMaterialsArray(material: THREE.Material | THREE.Material[]): THREE.Material[] {
  return Array.isArray(material) ? material : [material];
}

function hasTransparentMaterial(mesh: THREE.Mesh): boolean {
  const mats = getMaterialsArray(mesh.material);
  for (let i = 0; i < mats.length; i++) {
    const m = mats[i];
    if (m && m.transparent && m.opacity < 0.98) return true;
  }
  return false;
}

function isVfxOrHelperMesh(mesh: THREE.Mesh, chainName: string): boolean {
  if (RE_NON_MESH_VFX.test(chainName)) return true;
  const mats = getMaterialsArray(mesh.material);
  for (let i = 0; i < mats.length; i++) {
    const m = mats[i];
    if (!m) continue;
    if (m.blending === THREE.AdditiveBlending) return true;
    if ((m as THREE.ShaderMaterial).isShaderMaterial && m.transparent && !m.depthWrite) return true;
  }
  return false;
}

function isWheelRelated(chainName: string): boolean {
  if (RE_NOT_WHEEL.test(chainName)) return false;
  return RE_WHEEL_ASSEMBLY.test(chainName);
}

function isSmoothCircularPrimitive(geo: THREE.BufferGeometry): boolean {
  if (geo.type === 'LatheGeometry' || geo.type === 'TorusGeometry' || geo.type === 'SphereGeometry') {
    return true;
  }
  return geo.userData?.isLathe === true;
}

function swapTriangleVerticesInAttributes(geo: THREE.BufferGeometry, triIndex: number): void {
  const i1 = triIndex * 3 + 1;
  const i2 = triIndex * 3 + 2;
  const attrNames = Object.keys(geo.attributes);
  for (let a = 0; a < attrNames.length; a++) {
    const attr = geo.getAttribute(attrNames[a]);
    if (!attr || ('isInterleavedBufferAttribute' in attr && attr.isInterleavedBufferAttribute)) continue;
    const itemSize = attr.itemSize;
    const arr = attr.array as Float32Array | Uint16Array | Uint32Array | Int32Array | Uint8Array;
    const off1 = i1 * itemSize;
    const off2 = i2 * itemSize;
    for (let k = 0; k < itemSize; k++) {
      const tmp = arr[off1 + k];
      arr[off1 + k] = arr[off2 + k];
      arr[off2 + k] = tmp;
    }
    attr.needsUpdate = true;
  }
}

function compactNonIndexedGeometryByTriangleMask(
  geo: THREE.BufferGeometry,
  keepTri: Uint8Array,
  keptCount: number
): void {
  const oldTriCount = keepTri.length;
  const newVertCount = keptCount * 3;
  const attrNames = Object.keys(geo.attributes);

  for (let a = 0; a < attrNames.length; a++) {
    const name = attrNames[a];
    const attr = geo.getAttribute(name);
    if (!attr) continue;
    const itemSize = attr.itemSize;

    // Create matching typed array without mutating any shared backing buffer
    const SrcCtor = attr.array.constructor as new (len: number) => Float32Array;
    const dstArr = new SrcCtor(newVertCount * itemSize);

    let writeVert = 0;
    if ('isInterleavedBufferAttribute' in attr && attr.isInterleavedBufferAttribute) {
      for (let t = 0; t < oldTriCount; t++) {
        if (keepTri[t] === 0) continue;
        const base = t * 3;
        for (let c = 0; c < 3; c++) {
          const sv = base + c;
          const dv = writeVert * itemSize;
          if (itemSize >= 1) dstArr[dv] = attr.getX(sv);
          if (itemSize >= 2) dstArr[dv + 1] = attr.getY(sv);
          if (itemSize >= 3) dstArr[dv + 2] = attr.getZ(sv);
          if (itemSize >= 4) dstArr[dv + 3] = attr.getW(sv);
          writeVert++;
        }
      }
    } else {
      const srcArr = attr.array as ArrayLike<number>;
      for (let t = 0; t < oldTriCount; t++) {
        if (keepTri[t] === 0) continue;
        const srcStart = t * 3 * itemSize;
        const dstStart = writeVert * itemSize;
        const span = 3 * itemSize;
        for (let k = 0; k < span; k++) {
          dstArr[dstStart + k] = srcArr[srcStart + k];
        }
        writeVert += 3;
      }
    }

    geo.setAttribute(name, new THREE.BufferAttribute(dstArr, itemSize, attr.normalized));
  }
}

/**
 * Audits triangle winding and degenerate zero-area triangles, then recomputes smooth
 * vertex normals while splitting hard edges exceeding `creaseAngleDeg` (default 38°).
 * Leaves the caller's input geometry unmutated and disposes intermediate buffers cleanly.
 */
export function computeCreaseSplitNormals(
  geometry: THREE.BufferGeometry,
  creaseAngleDeg = DEFAULT_CREASE_ANGLE_DEG
): THREE.BufferGeometry {
  const inputPos = geometry.getAttribute('position');
  if (!inputPos || inputPos.count < 3) {
    return geometry;
  }

  const isMultiMaterial = geometry.groups.length > 1;
  const hasGroups = geometry.groups.length > 0;
  const hasMorphs = Object.keys(geometry.morphAttributes).length > 0;

  // Create unowned working copy (toNonIndexed preserves groups and expands indices cleanly)
  const workGeo = geometry.index ? geometry.toNonIndexed() : geometry.clone();
  let posAttr = workGeo.getAttribute('position');
  if (!posAttr || posAttr.count < 3) {
    return workGeo;
  }

  // Compute scale-invariant bounds for degenerate threshold and spatial quantization
  workGeo.computeBoundingBox();
  const bbox = workGeo.boundingBox;
  const diagSq = bbox ? bbox.min.distanceToSquared(bbox.max) : 1;
  const diag = Math.sqrt(Math.max(1e-12, diagSq));
  const crossThresholdSq = Math.max(1e-28, diagSq * diagSq * 1e-22);
  const quantScale = 1 / Math.max(1e-6, diag * 2e-5);

  const initialTriCount = Math.floor(posAttr.count / 3);
  if (initialTriCount === 0) {
    return workGeo;
  }

  // 1. Audit degenerate triangles (drop cleanly when unindexed & single-material without groups/morphs)
  if (!hasGroups && !isMultiMaterial && !hasMorphs) {
    const keepTri = new Uint8Array(initialTriCount);
    let keptCount = 0;

    for (let t = 0; t < initialTriCount; t++) {
      const i0 = t * 3;
      const ax = posAttr.getX(i0);
      const ay = posAttr.getY(i0);
      const az = posAttr.getZ(i0);
      const bx = posAttr.getX(i0 + 1);
      const by = posAttr.getY(i0 + 1);
      const bz = posAttr.getZ(i0 + 1);
      const cx = posAttr.getX(i0 + 2);
      const cy = posAttr.getY(i0 + 2);
      const cz = posAttr.getZ(i0 + 2);

      if (
        !Number.isFinite(ax) ||
        !Number.isFinite(ay) ||
        !Number.isFinite(az) ||
        !Number.isFinite(bx) ||
        !Number.isFinite(by) ||
        !Number.isFinite(bz) ||
        !Number.isFinite(cx) ||
        !Number.isFinite(cy) ||
        !Number.isFinite(cz)
      ) {
        continue;
      }

      const abx = bx - ax;
      const aby = by - ay;
      const abz = bz - az;
      const acx = cx - ax;
      const acy = cy - ay;
      const acz = cz - az;

      const nx = aby * acz - abz * acy;
      const ny = abz * acx - abx * acz;
      const nz = abx * acy - aby * acx;
      const lenSq = nx * nx + ny * ny + nz * nz;

      if (lenSq > crossThresholdSq) {
        keepTri[t] = 1;
        keptCount++;
      }
    }

    if (keptCount > 0 && keptCount < initialTriCount) {
      compactNonIndexedGeometryByTriangleMask(workGeo, keepTri, keptCount);
      posAttr = workGeo.getAttribute('position');
    }
  }

  const triCount = Math.floor(posAttr.count / 3);
  const vertCount = triCount * 3;
  if (triCount === 0) {
    return workGeo;
  }

  // 2. Audit closed-manifold winding (only flip if watertight AND strictly negative signed volume)
  if (triCount <= 120000) {
    const edgeBalance = new Map<string, number>();
    let canBeClosed = true;
    let signedVolume6 = 0;

    for (let t = 0; t < triCount; t++) {
      const i0 = t * 3;
      const ax = posAttr.getX(i0);
      const ay = posAttr.getY(i0);
      const az = posAttr.getZ(i0);
      const bx = posAttr.getX(i0 + 1);
      const by = posAttr.getY(i0 + 1);
      const bz = posAttr.getZ(i0 + 1);
      const cx = posAttr.getX(i0 + 2);
      const cy = posAttr.getY(i0 + 2);
      const cz = posAttr.getZ(i0 + 2);

      if (
        !Number.isFinite(ax) ||
        !Number.isFinite(ay) ||
        !Number.isFinite(az) ||
        !Number.isFinite(bx) ||
        !Number.isFinite(by) ||
        !Number.isFinite(bz) ||
        !Number.isFinite(cx) ||
        !Number.isFinite(cy) ||
        !Number.isFinite(cz)
      ) {
        canBeClosed = false;
        break;
      }

      signedVolume6 +=
        ax * (by * cz - bz * cy) +
        ay * (bz * cx - bx * cz) +
        az * (bx * cy - by * cx);

      const ha = `${Math.round(ax * quantScale)},${Math.round(ay * quantScale)},${Math.round(az * quantScale)}`;
      const hb = `${Math.round(bx * quantScale)},${Math.round(by * quantScale)},${Math.round(bz * quantScale)}`;
      const hc = `${Math.round(cx * quantScale)},${Math.round(cy * quantScale)},${Math.round(cz * quantScale)}`;

      const pairs: [[string, string], [string, string], [string, string]] = [
        [ha, hb],
        [hb, hc],
        [hc, ha],
      ];
      for (let e = 0; e < 3; e++) {
        const u = pairs[e][0];
        const v = pairs[e][1];
        if (u === v) {
          canBeClosed = false;
          break;
        }
        const canon = u < v ? `${u}|${v}` : `${v}|${u}`;
        const delta = u < v ? 1 : -1;
        edgeBalance.set(canon, (edgeBalance.get(canon) ?? 0) + delta);
      }
      if (!canBeClosed) break;
    }

    if (canBeClosed) {
      for (const bal of edgeBalance.values()) {
        if (bal !== 0) {
          canBeClosed = false;
          break;
        }
      }
    }
    edgeBalance.clear();

    const volumeEps = Math.max(1e-12, diag * diag * diag * 1e-8);
    if (canBeClosed && signedVolume6 < -volumeEps) {
      for (let t = 0; t < triCount; t++) {
        swapTriangleVerticesInAttributes(workGeo, t);
      }
      if (workGeo.getAttribute('tangent')) {
        workGeo.deleteAttribute('tangent');
      }
      posAttr = workGeo.getAttribute('position');
    }
  }

  // 3. Build area-weighted face normals and flat spatial linked list for O(1) crease lookup
  const creaseRad = THREE.MathUtils.degToRad(THREE.MathUtils.clamp(creaseAngleDeg, 0, 180));
  const creaseDot = Math.cos(creaseRad);

  const faceNormals = new Float32Array(triCount * 3);
  const faceAreas = new Float32Array(triCount);
  const cornerBucket = new Int32Array(vertCount);
  const nextCorner = new Int32Array(vertCount);
  nextCorner.fill(-1);

  const bucketMap = new Map<string, number>();
  const bucketHead: number[] = [];

  for (let t = 0; t < triCount; t++) {
    const i0 = t * 3;
    const ax = posAttr.getX(i0);
    const ay = posAttr.getY(i0);
    const az = posAttr.getZ(i0);
    const bx = posAttr.getX(i0 + 1);
    const by = posAttr.getY(i0 + 1);
    const bz = posAttr.getZ(i0 + 1);
    const cx = posAttr.getX(i0 + 2);
    const cy = posAttr.getY(i0 + 2);
    const cz = posAttr.getZ(i0 + 2);

    const abx = bx - ax;
    const aby = by - ay;
    const abz = bz - az;
    const acx = cx - ax;
    const acy = cy - ay;
    const acz = cz - az;

    const nx = aby * acz - abz * acy;
    const ny = abz * acx - abx * acz;
    const nz = abx * acy - aby * acx;
    const lenSq = nx * nx + ny * ny + nz * nz;

    const fnOff = t * 3;
    if (Number.isFinite(lenSq) && lenSq > crossThresholdSq) {
      const len = Math.sqrt(lenSq);
      const invLen = 1 / len;
      faceNormals[fnOff] = nx * invLen;
      faceNormals[fnOff + 1] = ny * invLen;
      faceNormals[fnOff + 2] = nz * invLen;
      faceAreas[t] = len;
    } else {
      faceNormals[fnOff] = 0;
      faceNormals[fnOff + 1] = 1;
      faceNormals[fnOff + 2] = 0;
      faceAreas[t] = 0;
    }

    const xs = [ax, bx, cx];
    const ys = [ay, by, cy];
    const zs = [az, bz, cz];
    for (let c = 0; c < 3; c++) {
      const cornerIdx = i0 + c;
      const vx = xs[c];
      const vy = ys[c];
      const vz = zs[c];
      const hash =
        Number.isFinite(vx) && Number.isFinite(vy) && Number.isFinite(vz)
          ? `${Math.round(vx * quantScale)},${Math.round(vy * quantScale)},${Math.round(vz * quantScale)}`
          : 'nan';

      let bId = bucketMap.get(hash);
      if (bId === undefined) {
        bId = bucketHead.length;
        bucketMap.set(hash, bId);
        bucketHead.push(-1);
      }
      cornerBucket[cornerIdx] = bId;
      nextCorner[cornerIdx] = bucketHead[bId];
      bucketHead[bId] = cornerIdx;
    }
  }

  // 4. Average adjacent face normals within crease angle threshold, splitting hard edges cleanly
  const outNormals = new Float32Array(posAttr.count * 3);
  for (let t = 0; t < triCount; t++) {
    const fnOff = t * 3;
    const fnx = faceNormals[fnOff];
    const fny = faceNormals[fnOff + 1];
    const fnz = faceNormals[fnOff + 2];
    const fArea = faceAreas[t];

    for (let c = 0; c < 3; c++) {
      const cornerIdx = t * 3 + c;
      const outOff = cornerIdx * 3;

      if (fArea <= 0) {
        outNormals[outOff] = 0;
        outNormals[outOff + 1] = 1;
        outNormals[outOff + 2] = 0;
        continue;
      }

      let sx = 0;
      let sy = 0;
      let sz = 0;
      let cur = bucketHead[cornerBucket[cornerIdx]];
      while (cur !== -1) {
        const otherTri = (cur / 3) | 0;
        const oArea = faceAreas[otherTri];
        if (oArea > 0) {
          const oOff = otherTri * 3;
          const ox = faceNormals[oOff];
          const oy = faceNormals[oOff + 1];
          const oz = faceNormals[oOff + 2];
          const dot = fnx * ox + fny * oy + fnz * oz;
          if (dot > creaseDot) {
            sx += ox * oArea;
            sy += oy * oArea;
            sz += oz * oArea;
          }
        }
        cur = nextCorner[cur];
      }

      const sumLenSq = sx * sx + sy * sy + sz * sz;
      if (sumLenSq > 1e-24) {
        const invSum = 1 / Math.sqrt(sumLenSq);
        outNormals[outOff] = sx * invSum;
        outNormals[outOff + 1] = sy * invSum;
        outNormals[outOff + 2] = sz * invSum;
      } else {
        outNormals[outOff] = fnx;
        outNormals[outOff + 1] = fny;
        outNormals[outOff + 2] = fnz;
      }
    }
  }

  // Fill any trailing non-multiple-of-3 vertex normal cleanly
  for (let v = vertCount; v < posAttr.count; v++) {
    outNormals[v * 3 + 1] = 1;
  }

  bucketMap.clear();
  bucketHead.length = 0;

  workGeo.setAttribute('normal', new THREE.BufferAttribute(outNormals, 3));
  workGeo.computeBoundingBox();
  workGeo.computeBoundingSphere();
  workGeo.userData.creaseSplitAngleDeg = creaseAngleDeg;

  return workGeo;
}

/**
 * Computes a mesh's bounding box in the reference coordinate space of `refObject`.
 */
function computeObjectSpaceBox(obj: THREE.Object3D, refObject: THREE.Object3D, outBox: THREE.Box3): THREE.Box3 {
  outBox.makeEmpty();
  obj.updateMatrixWorld(true);
  refObject.updateMatrixWorld(true);
  _matA.copy(refObject.matrixWorld).invert();

  obj.traverse((child) => {
    const mesh = child as THREE.Mesh;
    if (!mesh.isMesh) return;
    const geo = mesh.geometry;
    if (!geo) return;
    if (!geo.boundingBox) geo.computeBoundingBox();
    if (!geo.boundingBox || geo.boundingBox.isEmpty()) return;

    _matB.multiplyMatrices(_matA, mesh.matrixWorld);
    _boxB.copy(geo.boundingBox).applyMatrix4(_matB);
    outBox.union(_boxB);
  });

  return outBox;
}

/**
 * Computes average vertex normal of a mesh transformed into `refObject` space.
 */
function computeAverageNormalInSpace(mesh: THREE.Mesh, refObject: THREE.Object3D, outDir: THREE.Vector3): boolean {
  const normAttr = mesh.geometry?.getAttribute('normal');
  if (!normAttr || normAttr.count === 0) return false;

  _vecA.set(0, 0, 0);
  const step = Math.max(1, Math.floor(normAttr.count / 64));
  for (let i = 0; i < normAttr.count; i += step) {
    _vecA.x += normAttr.getX(i);
    _vecA.y += normAttr.getY(i);
    _vecA.z += normAttr.getZ(i);
  }
  if (_vecA.lengthSq() < 1e-6) return false;

  refObject.updateMatrixWorld(true);
  mesh.updateMatrixWorld(true);
  _matA.copy(refObject.matrixWorld).invert();
  _matB.multiplyMatrices(_matA, mesh.matrixWorld);
  _normalMat.getNormalMatrix(_matB);
  outDir.copy(_vecA).applyMatrix3(_normalMat);

  if (outDir.lengthSq() < 1e-6) return false;
  outDir.normalize();
  return true;
}

/**
 * Translates a mesh's geometry so its local bounding-box center aligns to `(0, 0, 0)`
 * (only cloning shared geometries when `geoRefCount > 1`).
 */
function centerGeometryAroundOrigin(
  mesh: THREE.Mesh,
  dx: number,
  dy: number,
  dz: number,
  geoRefCount: Map<THREE.BufferGeometry, number>,
  fixedGeoCache: Set<THREE.BufferGeometry>
): void {
  const orig = mesh.geometry;
  if (!orig) return;
  const refs = geoRefCount.get(orig) ?? 1;
  if (refs > 1) {
    const cloned = orig.clone();
    cloned.translate(dx, dy, dz);
    cloned.computeBoundingBox();
    cloned.computeBoundingSphere();
    mesh.geometry = cloned;
    fixedGeoCache.add(cloned);
    geoRefCount.set(orig, refs - 1);
    geoRefCount.set(cloned, 1);
  } else {
    orig.translate(dx, dy, dz);
    orig.computeBoundingBox();
    orig.computeBoundingSphere();
  }
}

function toMeshPhysicalMaterial(mat: THREE.Material): THREE.MeshPhysicalMaterial {
  if ((mat as THREE.MeshPhysicalMaterial).isMeshPhysicalMaterial) {
    return mat as THREE.MeshPhysicalMaterial;
  }
  const src = mat as THREE.MeshStandardMaterial;
  const phys = new THREE.MeshPhysicalMaterial({
    name: src.name,
    color: src.color ? src.color.clone() : new THREE.Color(0xffffff),
    map: src.map ?? null,
    normalMap: src.normalMap ?? null,
    normalScale: src.normalScale ? src.normalScale.clone() : new THREE.Vector2(1, 1),
    roughnessMap: src.roughnessMap ?? null,
    metalnessMap: src.metalnessMap ?? null,
    aoMap: src.aoMap ?? null,
    aoMapIntensity: src.aoMapIntensity ?? 1,
    emissive: src.emissive ? src.emissive.clone() : new THREE.Color(0x000000),
    emissiveMap: src.emissiveMap ?? null,
    emissiveIntensity: src.emissiveIntensity ?? 1,
    metalness: src.metalness ?? 0,
    roughness: src.roughness ?? 0.5,
    envMapIntensity: src.envMapIntensity ?? 1,
    transparent: src.transparent,
    opacity: src.opacity,
    alphaTest: src.alphaTest,
    side: src.side,
    depthWrite: src.depthWrite,
    depthTest: src.depthTest,
  });
  return phys;
}

function calibrateSingleCarMaterial(
  mat: THREE.Material,
  meshName: string,
  chainName: string,
  upgradedMap: Map<THREE.Material, THREE.Material>
): THREE.Material {
  const existing = upgradedMap.get(mat);
  if (existing) {
    normalizeMaterialTextureSpaces(existing);
    return existing;
  }

  normalizeMaterialTextureSpaces(mat);
  const full = `${mat.name ?? ''} ${meshName} ${chainName}`;
  const mName = mat.name ?? '';
  let outMat: THREE.Material = mat;

  if (/paint_player|paint_body/i.test(mName) || (/paint_body/i.test(meshName) && !/carbon|glass|trim|liner/i.test(mName))) {
    const pm = toMeshPhysicalMaterial(mat);
    pm.metalness = LOOK_SPEC.vehicleMaterials.paintMetalness;
    pm.roughness = LOOK_SPEC.vehicleMaterials.paintRoughness;
    pm.clearcoat = LOOK_SPEC.vehicleMaterials.paintClearcoat;
    pm.clearcoatRoughness = LOOK_SPEC.vehicleMaterials.paintClearcoatRoughness;
    pm.envMapIntensity = LOOK_SPEC.vehicleMaterials.paintEnvMapIntensity;
    pm.reflectivity = 0.95;
    pm.needsUpdate = true;
    outMat = pm;
  } else if (/carbon_aero|carbon/i.test(mName)) {
    const pm = toMeshPhysicalMaterial(mat);
    pm.color.set(LOOK_SPEC.vehicleMaterials.carbonColorHex);
    pm.metalness = LOOK_SPEC.vehicleMaterials.carbonMetalness;
    pm.roughness = LOOK_SPEC.vehicleMaterials.carbonRoughness;
    pm.clearcoat = LOOK_SPEC.vehicleMaterials.carbonClearcoat;
    pm.clearcoatRoughness = 0.28;
    pm.envMapIntensity = 0.72;
    pm.needsUpdate = true;
    outMat = pm;
  } else if (/glass_tinted|glass_windows/i.test(mName) || (/glass_windows|windshield/i.test(full) && !/headlight|taillight|lens/i.test(full))) {
    const pm = toMeshPhysicalMaterial(mat);
    pm.color.set(LOOK_SPEC.vehicleMaterials.glassColorHex);
    pm.transparent = true;
    pm.opacity = LOOK_SPEC.vehicleMaterials.glassOpacity;
    pm.roughness = LOOK_SPEC.vehicleMaterials.glassRoughness;
    pm.metalness = LOOK_SPEC.vehicleMaterials.glassMetalness;
    pm.envMapIntensity = LOOK_SPEC.vehicleMaterials.glassEnvMapIntensity;
    pm.clearcoat = 1.0;
    pm.clearcoatRoughness = 0.03;
    pm.depthWrite = false;
    pm.side = THREE.FrontSide;
    pm.needsUpdate = true;
    outMat = pm;
  } else if (/headlight_glass|taillight_glass/i.test(mName) || /headlight_glass|taillight_glass/i.test(full)) {
    const std = mat as THREE.MeshStandardMaterial;
    std.transparent = true;
    std.depthWrite = false;
    std.roughness = 0.04;
    std.envMapIntensity = 1.65;
    std.needsUpdate = true;
  } else if (/tire_rubber/i.test(mName)) {
    const std = mat as THREE.MeshStandardMaterial;
    if (!std.map) {
      std.color.set(LOOK_SPEC.vehicleMaterials.tireRubberHex);
    }
    std.roughness = LOOK_SPEC.vehicleMaterials.tireRoughness;
    std.metalness = 0.02;
    std.envMapIntensity = 0.65;
    std.needsUpdate = true;
  }

  normalizeMaterialTextureSpaces(outMat);
  upgradedMap.set(mat, outMat);
  return outMat;
}

const WHEEL_CORNERS: ReadonlyArray<{
  corner: 'FL' | 'FR' | 'RL' | 'RR';
  isFront: boolean;
  isLeft: boolean;
  specKey: 'fl' | 'fr' | 'rl' | 'rr';
}> = [
  { corner: 'FL', isFront: true, isLeft: true, specKey: 'fl' },
  { corner: 'FR', isFront: true, isLeft: false, specKey: 'fr' },
  { corner: 'RL', isFront: false, isLeft: true, specKey: 'rl' },
  { corner: 'RR', isFront: false, isLeft: false, specKey: 'rr' },
];

function findCornerObject(
  carRoot: THREE.Object3D,
  exactName: string,
  fallbackRegex: RegExp,
  excludeRegex?: RegExp
): THREE.Object3D | null {
  const exact = carRoot.getObjectByName(exactName);
  if (exact) return exact;
  let found: THREE.Object3D | null = null;
  carRoot.traverse((obj) => {
    if (found || obj === carRoot) return;
    if (excludeRegex && excludeRegex.test(obj.name)) return;
    if (fallbackRegex.test(obj.name)) {
      found = obj;
    }
  });
  return found;
}

/**
 * Builds clean hierarchical corner pivots on custom GLB vehicles:
 * `steerPivot` (exact axle center) -> `camberPivot` -> (`Caliper_*` non-spinning, `spinPivot` -> (`Wheel_*`, `Rotor_*`)).
 */
function buildCustomWheelCornerRigs(carRoot: THREE.Object3D): CustomWheelCornerRig[] {
  if (Array.isArray(carRoot.userData?.wheelCornerRigs) && carRoot.userData.wheelCornerRigs.length > 0) {
    return carRoot.userData.wheelCornerRigs as CustomWheelCornerRig[];
  }

  carRoot.updateMatrixWorld(true);
  const rigs: CustomWheelCornerRig[] = [];

  for (const def of WHEEL_CORNERS) {
    const { corner, isFront, isLeft, specKey } = def;
    const wheelNode = findCornerObject(
      carRoot,
      `Wheel_${corner}`,
      new RegExp(`^(?:wheel|tire|tyre|rim)_?${corner}$`, 'i'),
      RE_NOT_WHEEL
    );
    if (!wheelNode) continue;

    const rotorNode = findCornerObject(
      carRoot,
      `Rotor_${corner}`,
      new RegExp(`^(?:rotor|brake_?disc)_?${corner}$`, 'i')
    );
    const caliperNode = findCornerObject(
      carRoot,
      `Caliper_${corner}`,
      new RegExp(`^caliper_?${corner}$`, 'i')
    );

    const wheelBox = computeObjectSpaceBox(wheelNode, carRoot, _boxA).clone();
    if (wheelBox.isEmpty()) continue;

    const axleCenter = wheelBox.getCenter(new THREE.Vector3());
    const wheelSize = wheelBox.getSize(new THREE.Vector3());
    const specCenter = VEHICLE_AXIS_GROUND_RULE.wheelCenters[specKey];
    if (
      Math.abs(axleCenter.x - specCenter[0]) < 0.015 &&
      Math.abs(axleCenter.y - specCenter[1]) < 0.015 &&
      Math.abs(axleCenter.z - specCenter[2]) < 0.015
    ) {
      // Preserve exact geometric tire spin center while staying aligned with VEHICLE_AXIS_GROUND_RULE
      axleCenter.x = specCenter[0];
    }

    const radius = Math.max(0.1, (wheelSize.y + wheelSize.z) * 0.25);
    const width = Math.max(0.12, wheelSize.x);

    const steerPivot = new THREE.Group();
    steerPivot.name = `WheelSteerPivot_${corner}`;
    steerPivot.position.copy(axleCenter);
    carRoot.add(steerPivot);

    const camberPivot = new THREE.Group();
    camberPivot.name = `WheelCamberPivot_${corner}`;
    steerPivot.add(camberPivot);

    const spinPivot = new THREE.Group();
    spinPivot.name = `WheelSpinPivot_${corner}`;
    camberPivot.add(spinPivot);

    steerPivot.updateMatrixWorld(true);
    camberPivot.updateMatrixWorld(true);
    spinPivot.updateMatrixWorld(true);

    // Reparent Wheel_* inside spinPivot centered locally at (0,0,0)
    spinPivot.attach(wheelNode);
    spinPivot.updateMatrixWorld(true);
    const wheelLocalBox = computeObjectSpaceBox(wheelNode, spinPivot, _boxB);
    if (!wheelLocalBox.isEmpty()) {
      const wOff = wheelLocalBox.getCenter(_vecA);
      if (wOff.lengthSq() > 1e-8) {
        wheelNode.position.sub(wOff);
      }
    }

    // Reparent Rotor_* inside spinPivot centered on YZ=(0,0) spin axis (preserving axial hub X offset)
    if (rotorNode) {
      spinPivot.attach(rotorNode);
      spinPivot.updateMatrixWorld(true);
      const rotorLocalBox = computeObjectSpaceBox(rotorNode, spinPivot, _boxB);
      if (!rotorLocalBox.isEmpty()) {
        const rOff = rotorLocalBox.getCenter(_vecA);
        rotorNode.position.y -= rOff.y;
        rotorNode.position.z -= rOff.z;
      }
    }

    // Reparent Caliper_* inside camberPivot (child of steerPivot, outside spinPivot -> non-spinning, steers on front!)
    if (caliperNode) {
      camberPivot.attach(caliperNode);
    }

    const basePos = axleCenter.clone();
    steerPivot.userData.basePos = basePos;

    rigs.push({
      corner,
      isFront,
      isLeft,
      radius,
      width,
      steerPivot,
      camberPivot,
      spinPivot,
      wheelNode,
      rotorNode,
      caliperNode,
      basePos,
    });
  }

  if (rigs.length > 0) {
    carRoot.userData.wheelCornerRigs = rigs;
  }
  return rigs;
}

/**
 * Repairs player car geometry (works for both built-in `SupercarBuilder` and custom `.glb` models):
 * - PBR material calibration & texture color-space normalization via LOOK_SPEC
 * - 38° crease-split normals on exterior body/aero panels
 * - Idempotent +0.003m Z-fighting separation & polygonOffset on lenses, emblems & glass overlays
 * - Hierarchical corner pivots (steerPivot -> Caliper + spinPivot(Wheel + Rotor)) & y = 0 ground flushness
 * - Shadow casting optimization (opaque exterior body/aero/wheels only)
 */
export function fixPlayerCarMesh(
  carRoot: THREE.Object3D,
  options: FixPlayerCarMeshOptions = {}
): CarMeshFixReport {
  carRoot.updateMatrixWorld(true);

  const report: CarMeshFixReport = {
    bodyMeshesCreaseFixed: 0,
    zFightMeshesFixed: 0,
    wheelsCentered: 0,
    groundShiftY: 0,
    lowestTireMinY: 0,
    shadowCastEnabledCount: 0,
    shadowCastDisabledCount: 0,
    fixedGeometries: [],
    dispose: () => {
      for (let i = 0; i < report.fixedGeometries.length; i++) {
        report.fixedGeometries[i].dispose();
      }
      report.fixedGeometries.length = 0;
    },
  };

  // Build hierarchical corner pivots for custom GLB models before collecting/fixing meshes
  const customCornerRigs = options.isCustomGlb ? buildCustomWheelCornerRigs(carRoot) : [];

  // Calibrate PBR materials & normalize texture color spaces across all car meshes
  const upgradedMatMap = new Map<THREE.Material, THREE.Material>();
  carRoot.traverse((obj) => {
    const mesh = obj as THREE.Mesh;
    if (!mesh.isMesh || !mesh.material) return;
    const chain = getAncestryNameChain(mesh, carRoot);
    if (Array.isArray(mesh.material)) {
      let changed = false;
      const nextMats = mesh.material.map((m) => {
        if (!m) return m;
        const upgraded = calibrateSingleCarMaterial(m, mesh.name, chain, upgradedMatMap);
        if (upgraded !== m) changed = true;
        return upgraded;
      });
      if (changed) mesh.material = nextMats;
    } else {
      const upgraded = calibrateSingleCarMaterial(mesh.material, mesh.name, chain, upgradedMatMap);
      if (upgraded !== mesh.material) {
        mesh.material = upgraded;
      }
    }
  });

  // Count geometry sharing across carRoot so we never mutate shared geometries inconsistently
  const geoRefCount = new Map<THREE.BufferGeometry, number>();
  const allMeshes: THREE.Mesh[] = [];
  carRoot.traverse((obj) => {
    const mesh = obj as THREE.Mesh;
    if (!mesh.isMesh || !mesh.geometry) return;
    allMeshes.push(mesh);
    geoRefCount.set(mesh.geometry, (geoRefCount.get(mesh.geometry) ?? 0) + 1);
  });

  // Compute overall car bounds in carRoot space for classification heuristics
  const carBox = new THREE.Box3();
  for (let i = 0; i < allMeshes.length; i++) {
    const m = allMeshes[i];
    const chain = getAncestryNameChain(m, carRoot);
    if (isVfxOrHelperMesh(m, chain)) continue;
    computeObjectSpaceBox(m, carRoot, _boxA);
    carBox.union(_boxA);
  }
  const carCenter = new THREE.Vector3();
  const carSize = new THREE.Vector3();
  if (!carBox.isEmpty()) {
    carBox.getCenter(carCenter);
    carBox.getSize(carSize);
  } else {
    carCenter.set(0, 0.5, 0);
    carSize.set(2.0, 1.2, 4.5);
  }

  // Collect explicit wheel rig meshes (and detect unnamed procedural wheel groups containing radial Lathe tire meshes)
  const rigWheelMeshes = new Set<THREE.Object3D>();
  const detectedSpinGroups = new Set<THREE.Object3D>();
  const detectedCaliperMeshes = new Set<THREE.Object3D>();
  const detectedRotorMeshes = new Set<THREE.Object3D>();

  if (options.wheelRigs) {
    for (let r = 0; r < options.wheelRigs.length; r++) {
      options.wheelRigs[r].wheelGroup.traverse((child) => {
        if ((child as THREE.Mesh).isMesh) rigWheelMeshes.add(child);
      });
    }
  } else {
    // Structural detection for unnamed wheel rigs (e.g. SupercarBuilder steerGroup -> camberGroup -> spinGroup)
    for (let i = 0; i < allMeshes.length; i++) {
      const m = allMeshes[i];
      if (m.geometry.type !== 'LatheGeometry') continue;
      const box = computeObjectSpaceBox(m, carRoot, _boxA);
      if (box.isEmpty()) continue;
      const sx = box.max.x - box.min.x;
      const sy = box.max.y - box.min.y;
      const sz = box.max.z - box.min.z;
      const center = box.getCenter(_vecA);
      // Tire LatheGeometry is circular in YZ (0.45..1.15m diameter), narrow in X, positioned off-centerline
      const isTireLike =
        Math.abs(center.x - carCenter.x) > 0.45 &&
        Math.abs(center.z - carCenter.z) > 0.65 &&
        sy >= 0.45 &&
        sy <= 1.15 &&
        Math.abs(sy - sz) < 0.08 &&
        sx >= 0.14 &&
        sx <= 0.52 &&
        sy > sx * 1.15;
      if (isTireLike && m.parent && m.parent !== carRoot) {
        const spinGroup = m.parent;
        detectedSpinGroups.add(spinGroup);
        spinGroup.traverse((child) => {
          const cm = child as THREE.Mesh;
          if (!cm.isMesh) return;
          rigWheelMeshes.add(cm);
          if (cm !== m && cm.geometry.type === 'CylinderGeometry') {
            const cb = computeObjectSpaceBox(cm, spinGroup, _boxB);
            const csy = cb.max.y - cb.min.y;
            const csx = cb.max.x - cb.min.x;
            // Thin large disc behind spokes = brake rotor; small center hub = rotor hat/lock nut
            if (csy > sy * 0.42 && csx < 0.06) {
              detectedRotorMeshes.add(cm);
            }
          }
        });
        // Check sibling camberGroup children (stationary brake calipers outside spinGroup)
        const camberGroup = spinGroup.parent;
        if (camberGroup && camberGroup !== carRoot) {
          for (let c = 0; c < camberGroup.children.length; c++) {
            const sib = camberGroup.children[c];
            if (sib !== spinGroup && (sib as THREE.Mesh).isMesh) {
              detectedCaliperMeshes.add(sib);
              rigWheelMeshes.add(sib);
            }
          }
        }
      }
    }
  }

  const creaseGeoMap = new Map<THREE.BufferGeometry, THREE.BufferGeometry>();
  const createdGeoSet = new Set<THREE.BufferGeometry>();
  const replacedOrigGeos = new Set<THREE.BufferGeometry>();

  const detectedTireMeshes: THREE.Mesh[] = [];
  const detectedWheelMeshes: THREE.Mesh[] = [];

  // Pass 1: Normals, Z-fighting, classification & shadow optimization
  for (let i = 0; i < allMeshes.length; i++) {
    const mesh = allMeshes[i];
    const chain = getAncestryNameChain(mesh, carRoot);

    if (isVfxOrHelperMesh(mesh, chain)) {
      mesh.castShadow = false;
      mesh.receiveShadow = false;
      report.shadowCastDisabledCount++;
      continue;
    }

    const matNames = getMaterialsArray(mesh.material)
      .map((m) => m?.name ?? '')
      .join(' ');
    const fullName = `${chain} ${matNames}`;

    const meshCarBox = computeObjectSpaceBox(mesh, carRoot, _boxA).clone();
    const meshSize = meshCarBox.getSize(_vecA);
    const meshCenter = meshCarBox.getCenter(_vecB);
    const maxDim = Math.max(meshSize.x, meshSize.y, meshSize.z);
    const minDim = Math.min(meshSize.x, meshSize.y, meshSize.z);

    const isTransparent = hasTransparentMaterial(mesh);
    const isWheel = rigWheelMeshes.has(mesh) || isWheelRelated(fullName);
    const isCaliperOrRotor =
      RE_CALIPER_OR_ROTOR.test(fullName) ||
      detectedCaliperMeshes.has(mesh) ||
      detectedRotorMeshes.has(mesh);
    const isLens = RE_LENS_OR_COVER.test(fullName) || (isTransparent && /lens|cover|lamp/i.test(fullName));
    const isEmitter = RE_EMITTER.test(fullName);
    const isEmblem = RE_EMBLEM_OR_BADGE.test(fullName);
    const isGlass = RE_GLASS.test(fullName) || (isTransparent && !isLens && !isEmblem);

    // Detect SupercarBuilder-style transparent outer lens (tintedLensMat has depthWrite=false & opacity<=0.45)
    const mats = getMaterialsArray(mesh.material);
    const hasOuterLensMatProps = mats.some(
      (m) => m && m.transparent && m.opacity <= 0.42 && m.depthWrite === false
    );
    const isOuterLensOrOverlay =
      isLens || isEmblem || hasOuterLensMatProps || /overlay/i.test(fullName);

    const isTinyFastener =
      RE_FASTENER.test(fullName) ||
      (!isWheel && !isOuterLensOrOverlay && !isEmitter && maxDim < 0.06) ||
      (isWheel && !isCaliperOrRotor && maxDim < 0.085 && mesh.geometry.type === 'CylinderGeometry');

    // Heuristic cockpit interior detection (name match OR small opaque parts nested deep inside upper cabin)
    const insideCabinBounds =
      !isWheel &&
      !isGlass &&
      !isLens &&
      maxDim < 1.35 &&
      Math.abs(meshCenter.x - carCenter.x) < carSize.x * 0.34 &&
      meshCenter.z > carBox.min.z + carSize.z * 0.24 &&
      meshCenter.z < carBox.max.z - carSize.z * 0.28 &&
      meshCenter.y > carBox.min.y + carSize.y * 0.22 &&
      meshCenter.y < carBox.max.y - carSize.y * 0.16 &&
      minDim > 0.015;
    const isInterior = RE_INTERIOR.test(fullName) || (insideCabinBounds && !/wing|spoiler|roof|scoop|buttress|hood|engine|plenum|louver/i.test(fullName));

    if (isWheel && !isCaliperOrRotor) {
      detectedWheelMeshes.push(mesh);
      if (RE_TIRE.test(fullName) || (!/rim|spoke|hub|nut|bolt|lock|lip/i.test(fullName) && maxDim > 0.42)) {
        detectedTireMeshes.push(mesh);
      }
    }

    // 1a. Apply 38° crease-split normals to exterior car body/aero panels
    const isExteriorBodyOrAero =
      !isWheel &&
      !isInterior &&
      !isTinyFastener &&
      !isOuterLensOrOverlay &&
      !isEmitter &&
      !isGlass &&
      !isSmoothCircularPrimitive(mesh.geometry) &&
      maxDim >= 0.08;

    if (isExteriorBodyOrAero && mesh.geometry.userData?.creaseSplitAngleDeg !== DEFAULT_CREASE_ANGLE_DEG) {
      let fixedGeo = creaseGeoMap.get(mesh.geometry);
      if (!fixedGeo) {
        fixedGeo = computeCreaseSplitNormals(mesh.geometry, DEFAULT_CREASE_ANGLE_DEG);
        creaseGeoMap.set(mesh.geometry, fixedGeo);
        if (fixedGeo !== mesh.geometry) {
          createdGeoSet.add(fixedGeo);
          replacedOrigGeos.add(mesh.geometry);
        }
      }
      if (fixedGeo !== mesh.geometry) {
        mesh.geometry = fixedGeo;
        report.bodyMeshesCreaseFixed++;
      } else {
        mesh.geometry.userData.creaseSplitAngleDeg = DEFAULT_CREASE_ANGLE_DEG;
        report.bodyMeshesCreaseFixed++;
      }
    }

    // 1b. Fix Z-fighting & renderOrder on headlight lenses, taillight covers, emblems/badges, and glass overlays
    if (isOuterLensOrOverlay || isGlass) {
      if (isGlass || /headlight_glass|taillight_glass/i.test(fullName)) {
        mesh.renderOrder = Math.max(mesh.renderOrder, 2);
      }
      for (let mIdx = 0; mIdx < mats.length; mIdx++) {
        const mat = mats[mIdx];
        if (!mat) continue;
        mat.polygonOffset = true;
        mat.polygonOffsetFactor = -1;
        mat.polygonOffsetUnits = -2;
        if ((isLens || isOuterLensOrOverlay || isGlass) && mat.transparent) {
          mat.depthWrite = false;
        }
        mat.needsUpdate = true;
      }

      if (isOuterLensOrOverlay && !isEmitter && mesh.userData.zFightFixed !== true) {
        const outwardCarDir = _vecC.subVectors(meshCenter, carCenter);
        if (outwardCarDir.lengthSq() < 1e-6) {
          outwardCarDir.set(0, 1, 0);
        } else {
          outwardCarDir.normalize();
        }

        const avgNorm = new THREE.Vector3();
        if (computeAverageNormalInSpace(mesh, carRoot, avgNorm) && avgNorm.dot(outwardCarDir) > 0.1) {
          outwardCarDir.copy(avgNorm);
        }

        // Convert +0.003m car-space offset into mesh.parent's local space (handles scaled GLB nodes)
        if (mesh.parent) {
          carRoot.updateMatrixWorld(true);
          mesh.parent.updateMatrixWorld(true);
          _matA.copy(mesh.parent.matrixWorld).invert().multiply(carRoot.matrixWorld);
          _mat3A.setFromMatrix4(_matA);
          outwardCarDir.multiplyScalar(Z_FIGHT_OFFSET_M).applyMatrix3(_mat3A);
          mesh.position.add(outwardCarDir);
        } else {
          mesh.position.addScaledVector(outwardCarDir, Z_FIGHT_OFFSET_M);
        }

        mesh.userData.zFightFixed = true;
        report.zFightMeshesFixed++;
      }
    }

    // 1c. Optimize shadow casting (only opaque chassis & wheels cast crisp shadow)
    const shouldCastShadow =
      !isInterior &&
      !isOuterLensOrOverlay &&
      !isEmitter &&
      !isGlass &&
      !isCaliperOrRotor &&
      !isTinyFastener &&
      !isTransparent;

    mesh.castShadow = shouldCastShadow;
    mesh.receiveShadow = !isTransparent && !isOuterLensOrOverlay && !isEmitter;
    if (shouldCastShadow) {
      report.shadowCastEnabledCount++;
    } else {
      report.shadowCastDisabledCount++;
    }
  }

  // Safely dispose original GLB geometries only when explicitly owned (never dispose shared template cache geos)
  if (options.isCustomGlb && options.disposeReplacedGeometries) {
    for (const orig of replacedOrigGeos) {
      let stillUsed = false;
      for (let i = 0; i < allMeshes.length; i++) {
        if (allMeshes[i].geometry === orig) {
          stillUsed = true;
          break;
        }
      }
      if (!stillUsed) orig.dispose();
    }
  }

  // Update geoRefCount after potential geometry replacements
  geoRefCount.clear();
  for (let i = 0; i < allMeshes.length; i++) {
    const g = allMeshes[i].geometry;
    if (g) geoRefCount.set(g, (geoRefCount.get(g) ?? 0) + 1);
  }

  // Pass 2: Wheel hub centering & rest height flushness
  const groundMeshes: THREE.Mesh[] =
    detectedTireMeshes.length > 0 ? detectedTireMeshes : detectedWheelMeshes;

  if (customCornerRigs.length > 0) {
    report.wheelsCentered = customCornerRigs.length;
  } else if (options.wheelRigs && options.wheelRigs.length > 0) {
    carRoot.updateMatrixWorld(true);

    for (let r = 0; r < options.wheelRigs.length; r++) {
      const rig = options.wheelRigs[r];
      const wg = rig.wheelGroup;
      const pivot = rig.pivot;

      // Measure primary tire / spinning wheel bounding box in wheelGroup local space
      const spinMeshes: THREE.Mesh[] = [];
      let primaryTireMesh: THREE.Mesh | null = null;
      wg.traverse((child) => {
        const m = child as THREE.Mesh;
        if (!m.isMesh || !m.geometry) return;
        const n = getAncestryNameChain(m, wg);
        if (RE_CALIPER_OR_ROTOR.test(n)) return;
        spinMeshes.push(m);
        if (!primaryTireMesh && RE_TIRE.test(n)) {
          primaryTireMesh = m;
        }
      });

      if (spinMeshes.length > 0) {
        const spinBox = computeObjectSpaceBox(wg, wg, _boxA).clone();
        const spinCenter = spinBox.getCenter(new THREE.Vector3());

        // Use tire mesh X center when available so asymmetric deep-dish wheel hubs preserve track offset
        let centerX = spinCenter.x;
        if (primaryTireMesh) {
          const tBox = computeObjectSpaceBox(primaryTireMesh, wg, _boxB);
          if (!tBox.isEmpty()) {
            centerX = tBox.getCenter(_vecA).x;
          }
        }
        const offsetInWg = new THREE.Vector3(centerX, spinCenter.y, spinCenter.z);

        if (offsetInWg.lengthSq() > 1e-8) {
          for (let s = 0; s < spinMeshes.length; s++) {
            const sm = spinMeshes[s];
            if (sm.parent === wg && sm.position.lengthSq() < 1e-8) {
              // Convert offsetInWg into sm local coordinates for geometry translation
              sm.updateMatrixWorld(true);
              wg.updateMatrixWorld(true);
              _matA.copy(sm.matrixWorld).invert().multiply(wg.matrixWorld);
              _mat3A.setFromMatrix4(_matA);
              const localDelta = offsetInWg.clone().negate().applyMatrix3(_mat3A);
              centerGeometryAroundOrigin(
                sm,
                localDelta.x,
                localDelta.y,
                localDelta.z,
                geoRefCount,
                createdGeoSet
              );
            } else {
              // Adjust position in wg space for nested/positioned child meshes
              if (sm.parent === wg) {
                sm.position.sub(offsetInWg);
              } else {
                sm.updateMatrixWorld(true);
                wg.updateMatrixWorld(true);
                _matA.copy(sm.parent!.matrixWorld).invert().multiply(wg.matrixWorld);
                _mat3A.setFromMatrix4(_matA);
                const parentDelta = offsetInWg.clone().applyMatrix3(_mat3A);
                sm.position.sub(parentDelta);
              }
            }
          }

          // Compensate pivot position in pivot.parent space so world wheel position remains identical
          if (pivot.parent) {
            wg.updateMatrixWorld(true);
            pivot.parent.updateMatrixWorld(true);
            _matA.copy(pivot.parent.matrixWorld).invert().multiply(wg.matrixWorld);
            _mat3A.setFromMatrix4(_matA);
            const pivotDelta = offsetInWg.clone().applyMatrix3(_mat3A);
            pivot.position.add(pivotDelta);
          } else {
            pivot.position.add(offsetInWg);
          }
          report.wheelsCentered++;
        } else {
          report.wheelsCentered++;
        }
      }

      // Verify wheel rest height flushness relative to y = 0 when in ground-plane frame (restY >= 0)
      carRoot.updateMatrixWorld(true);
      const wgBoxCar = computeObjectSpaceBox(wg, carRoot, _boxA).clone();
      if (!wgBoxCar.isEmpty()) {
        const measuredRadius = (wgBoxCar.max.y - wgBoxCar.min.y) * 0.5;
        if (rig.radius === undefined && measuredRadius > 0.05) {
          rig.radius = measuredRadius;
        }
        if (rig.restY >= 0) {
          let desiredDeltaCarY = -wgBoxCar.min.y;
          if (
            options.expectedRadius !== undefined &&
            Math.abs(measuredRadius - options.expectedRadius) < 1e-4
          ) {
            desiredDeltaCarY = options.expectedRadius - (wgBoxCar.min.y + measuredRadius);
          }
          if (Math.abs(desiredDeltaCarY) > 1e-4) {
            if (pivot.parent && pivot.parent !== carRoot) {
              pivot.parent.updateMatrixWorld(true);
              _matA.copy(pivot.parent.matrixWorld).invert().multiply(carRoot.matrixWorld);
              _mat3A.setFromMatrix4(_matA);
              _vecA.set(0, desiredDeltaCarY, 0).applyMatrix3(_mat3A);
              pivot.position.add(_vecA);
            } else {
              pivot.position.y += desiredDeltaCarY;
            }
          }
          carRoot.updateMatrixWorld(true);
          rig.restY = pivot.position.y;
        }
      }
    }
  } else {
    // Auto-detect wheel nodes / wheel meshes (supports custom GLB & procedural carRoot)
    const wheelGroupsProcessed = new Set<THREE.Object3D>();
    for (let i = 0; i < groundMeshes.length; i++) {
      const wm = groundMeshes[i];
      // Find dedicated wheel parent group if named wheel/tire/rim or structurally detected spinGroup
      let hubNode: THREE.Object3D = wm;
      let cur: THREE.Object3D | null = wm.parent;
      while (cur && cur !== carRoot) {
        if (
          detectedSpinGroups.has(cur) ||
          (cur.name && isWheelRelated(cur.name) && !RE_CALIPER_OR_ROTOR.test(cur.name))
        ) {
          hubNode = cur;
          if (detectedSpinGroups.has(cur)) break;
        }
        cur = cur.parent;
      }
      if (wheelGroupsProcessed.has(hubNode)) continue;
      wheelGroupsProcessed.add(hubNode);

      const boxInHub = computeObjectSpaceBox(hubNode, hubNode, _boxA).clone();
      if (boxInHub.isEmpty()) continue;
      const center = boxInHub.getCenter(new THREE.Vector3());
      if (detectedSpinGroups.has(hubNode) && wm.geometry.type === 'LatheGeometry') {
        const tireBox = computeObjectSpaceBox(wm, hubNode, _boxB);
        if (!tireBox.isEmpty()) {
          center.x = tireBox.getCenter(_vecA).x;
        }
      }

      if (center.lengthSq() > 1e-8) {
        if ((hubNode as THREE.Mesh).isMesh) {
          const m = hubNode as THREE.Mesh;
          centerGeometryAroundOrigin(
            m,
            -center.x,
            -center.y,
            -center.z,
            geoRefCount,
            createdGeoSet
          );
          m.updateMatrix();
          _mat3A.setFromMatrix4(m.matrix);
          m.position.add(center.clone().applyMatrix3(_mat3A));
        } else {
          // Shift child geometries/positions around hubNode (0,0,0) and compensate hubNode.position
          const childMeshes: THREE.Mesh[] = [];
          hubNode.traverse((c) => {
            const cm = c as THREE.Mesh;
            if (cm.isMesh && cm.geometry) childMeshes.push(cm);
          });
          for (let c = 0; c < childMeshes.length; c++) {
            const cm = childMeshes[c];
            if (cm.parent === hubNode && cm.position.lengthSq() < 1e-8) {
              centerGeometryAroundOrigin(
                cm,
                -center.x,
                -center.y,
                -center.z,
                geoRefCount,
                createdGeoSet
              );
            } else if (cm.parent === hubNode) {
              cm.position.sub(center);
            }
          }
          if (hubNode.parent) {
            hubNode.updateMatrixWorld(true);
            hubNode.parent.updateMatrixWorld(true);
            _matA.copy(hubNode.parent.matrixWorld).invert().multiply(hubNode.matrixWorld);
            _mat3A.setFromMatrix4(_matA);
            hubNode.position.add(center.clone().applyMatrix3(_mat3A));
          } else {
            hubNode.position.add(center);
          }
        }
      }
      report.wheelsCentered++;
    }
  }

  // Measure lowest tire min.y in carRoot local space (excluding carRoot's own position offset)
  carRoot.updateMatrixWorld(true);
  let lowestTireMinY = Infinity;
  const tireSource = groundMeshes.length > 0 ? groundMeshes : allMeshes;
  for (let i = 0; i < tireSource.length; i++) {
    const m = tireSource[i];
    const chain = getAncestryNameChain(m, carRoot);
    if (isVfxOrHelperMesh(m, chain)) continue;
    const b = computeObjectSpaceBox(m, carRoot, _boxA);
    if (!b.isEmpty() && b.min.y < lowestTireMinY) {
      lowestTireMinY = b.min.y;
    }
  }

  // Detect SupercarBuilder physics-COM root (has negative steerGroup placeholders & proceduralBodyGroup at -0.265)
  const hasComRig = Boolean(options.wheelRigs && options.wheelRigs.some((r) => r.restY < -0.1));
  const isComPhysicsRoot =
    !options.isCustomGlb &&
    (hasComRig ||
      (!options.wheelRigs &&
        carRoot.children.some((c) => c.position.y < -0.15 && c.children.length > 0) &&
        lowestTireMinY < -0.45));

  if (Number.isFinite(lowestTireMinY) && !isComPhysicsRoot && Math.abs(lowestTireMinY) > 1e-5) {
    const shiftY = -lowestTireMinY;
    for (let i = 0; i < carRoot.children.length; i++) {
      carRoot.children[i].position.y += shiftY;
    }
    for (let r = 0; r < customCornerRigs.length; r++) {
      customCornerRigs[r].basePos.y += shiftY;
    }
    if (options.wheelRigs) {
      for (let r = 0; r < options.wheelRigs.length; r++) {
        options.wheelRigs[r].restY += shiftY;
      }
    }
    carRoot.updateMatrixWorld(true);
    lowestTireMinY = 0;
    report.groundShiftY = shiftY;
  } else if (!Number.isFinite(lowestTireMinY)) {
    lowestTireMinY = 0;
  }

  carRoot.userData.groundMinY = lowestTireMinY;
  carRoot.userData._carMeshFixed = true;

  report.lowestTireMinY = lowestTireMinY;
  for (const g of createdGeoSet) {
    report.fixedGeometries.push(g);
  }

  return report;
}

/**
 * Clamps steering lock angle and wheel suspension bump/droop travel to guarantee
 * zero tire-to-fender clipping at full lock or hard braking.
 * Zero allocations when a reusable `out` object is provided.
 */
export function enforceWheelSuspensionBounds(
  steeringAngleRad: number,
  wheelCompression: ReadonlyArray<number>,
  maxCompression = 0.085,
  maxDroop = 0.055,
  steerLockClearanceRad = 0.56,
  out?: WheelSuspensionBoundsResult
): WheelSuspensionBoundsResult {
  const safeSteerLimit = Number.isFinite(steerLockClearanceRad) ? Math.max(0, steerLockClearanceRad) : 0.56;
  const safeMaxComp = Number.isFinite(maxCompression) ? Math.max(0, maxCompression) : 0.085;
  const safeMaxDroop = Number.isFinite(maxDroop) ? Math.max(0, maxDroop) : 0.055;

  const rawSteer = Number.isFinite(steeringAngleRad) ? steeringAngleRad : 0;
  const clampedSteer = Math.min(safeSteerLimit, Math.max(-safeSteerLimit, rawSteer));

  const target: WheelSuspensionBoundsResult = out ?? {
    steerRad: clampedSteer,
    compressions: new Array<number>(wheelCompression.length),
  };

  target.steerRad = clampedSteer;
  if (target.compressions.length !== wheelCompression.length) {
    target.compressions.length = wheelCompression.length;
  }

  for (let i = 0; i < wheelCompression.length; i++) {
    const rawComp = Number.isFinite(wheelCompression[i]) ? wheelCompression[i] : 0;
    target.compressions[i] = Math.min(safeMaxComp, Math.max(-safeMaxDroop, rawComp));
  }

  return target;
}

/**
 * Tunes a DirectionalLight's shadow bias and normalBias to eliminate shadow acne
 * and peter-panning across curved supercar bodywork.
 */
export function tuneCarShadowLight(light: THREE.DirectionalLight): THREE.DirectionalLight {
  if (light && light.shadow) {
    light.shadow.bias = -0.0004;
    light.shadow.normalBias = 0.025;
  }
  return light;
}
