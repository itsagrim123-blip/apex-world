import * as THREE from 'three';
import { LOOK_SPEC, normalizeMaterialTextureSpaces } from '../../core/PerfAndLookSpec';
import { computeCreaseSplitNormals } from '../../engine/car/CarMeshFixer';
import { mergeGeometryParts, type GeometryPart } from '../road/GeomUtils';
import type { WheelAssemblyGeometries } from './AutoLoftBuilder';
import type { TrafficMaterialBundle } from './TrafficMaterials';
import type { NPCVehicleClassId, NPCVehicleModelSpec } from './TrafficTypes';

export const TRAFFIC_CONTACT_SHADOW_PARAMS = {
  size: 256,
  bellyHalfW: 0.31,
  bellyHalfL: 0.41,
  bellyPower: 1.55,
  bellyAlpha: 0.88,
  tireCenterX: 0.255,
  tireCenterY: 0.23,
  tireRadiusX: 0.072,
  tireRadiusY: 0.095,
  tireAlpha: 0.98,
  groundYOffset: 0.012,
  opacity: 0.88,
  polygonOffsetFactor: -3,
  polygonOffsetUnits: -3,
} as const;

export type PolishableNPCSpec = NPCVehicleModelSpec & {
  bodyGeo?: THREE.BufferGeometry;
  bumperGeo?: THREE.BufferGeometry;
  trimGeo?: THREE.BufferGeometry;
  wheelWellGeo?: THREE.BufferGeometry;
  tireGeo?: THREE.BufferGeometry;
  rimGeo?: THREE.BufferGeometry;
  rotorGeo?: THREE.BufferGeometry;
  caliperGeo?: THREE.BufferGeometry;
  wheelAssembly?: Partial<WheelAssemblyGeometries>;
  glassMat?: THREE.Material;
  materials?: Partial<TrafficMaterialBundle> & { glassMat?: THREE.Material; contactShadowMat?: THREE.Material };
};

export interface TrafficTemplateBucket {
  specs?: PolishableNPCSpec[];
  baseSpecs?: PolishableNPCSpec[];
}

export type TrafficFleetTemplatesInput =
  | Map<NPCVehicleClassId, TrafficTemplateBucket | PolishableNPCSpec[] | PolishableNPCSpec>
  | Partial<Record<NPCVehicleClassId, PolishableNPCSpec>>
  | Record<string, PolishableNPCSpec>
  | PolishableNPCSpec[];

export interface TrafficMeshFixOptions {
  materials?: Partial<TrafficMaterialBundle> | { glassMat?: THREE.Material; contactShadowMat?: THREE.Material };
  wheelAssemblies?: ReadonlyArray<Partial<WheelAssemblyGeometries>>;
  shadowMeshes?: ReadonlyArray<THREE.Mesh>;
}

export interface NPCSpecFixResult {
  id: NPCVehicleClassId;
  creaseGeometriesFixed: number;
  linersTightened: number;
  wheelsAligned: number;
  shadowTightened: boolean;
  glassTuned: boolean;
}

export interface TrafficFleetFixReport {
  specsPolished: number;
  classesPolished: NPCVehicleClassId[];
  wheelAssembliesCentered: number;
  linersTightened: number;
  materialsTuned: number;
  results: NPCSpecFixResult[];
}

const NPCS_POLISHED = new WeakSet<object>();
const WHEELHOUSE_LINER_HEX = 0x0e1014;
const NPC_CREASE_ANGLE_DEG = 38;

let cachedTightContactShadowTex: THREE.Texture | null = null;

function smoothstepRange(e0: number, e1: number, x: number): number {
  const t = THREE.MathUtils.clamp((x - e0) / Math.max(1e-6, e1 - e0), 0, 1);
  return t * t * (3 - 2 * t);
}

/**
 * Generates a tight contact-shadow texture that hugs tire footprints and rocker sills
 * without spilling dark halo bloat into neighboring highway lanes.
 */
export function createTightTrafficContactShadowTexture(
  overrides: Partial<typeof TRAFFIC_CONTACT_SHADOW_PARAMS> = {}
): THREE.Texture {
  const cfg = { ...TRAFFIC_CONTACT_SHADOW_PARAMS, ...overrides };
  const size = cfg.size;
  const rgba = new Uint8Array(size * size * 4);

  const tirePatches: ReadonlyArray<[number, number]> = [
    [cfg.tireCenterX, cfg.tireCenterY],
    [1 - cfg.tireCenterX, cfg.tireCenterY],
    [cfg.tireCenterX, 1 - cfg.tireCenterY],
    [1 - cfg.tireCenterX, 1 - cfg.tireCenterY],
  ];

  for (let y = 0; y < size; y++) {
    const cy = (y + 0.5) / size;
    const fy = smoothstepRange(0.035, 0.16, cy) * smoothstepRange(0.965, 0.84, cy);
    for (let x = 0; x < size; x++) {
      const cx = (x + 0.5) / size;
      const fx = smoothstepRange(0.04, 0.18, cx) * smoothstepRange(0.96, 0.82, cx);

      const coreDx = Math.abs(cx - 0.5) / cfg.bellyHalfW;
      const coreDy = Math.abs(cy - 0.5) / cfg.bellyHalfL;
      const coreDist = Math.sqrt(coreDx * coreDx + coreDy * coreDy);
      const bellyAO = Math.pow(Math.max(0, 1 - coreDist * 0.85), cfg.bellyPower) * cfg.bellyAlpha;

      let tireDark = 0;
      for (let t = 0; t < tirePatches.length; t++) {
        const dx = (cx - tirePatches[t][0]) / cfg.tireRadiusX;
        const dy = (cy - tirePatches[t][1]) / cfg.tireRadiusY;
        tireDark = Math.max(tireDark, Math.exp(-(dx * dx + dy * dy) * 1.85));
      }

      const alpha = THREE.MathUtils.clamp(Math.max(bellyAO, tireDark * cfg.tireAlpha) * fx * fy, 0, 1);
      const p = (y * size + x) * 4;
      rgba[p] = 6;
      rgba[p + 1] = 8;
      rgba[p + 2] = 12;
      rgba[p + 3] = Math.round(alpha * 255);
    }
  }

  if (typeof document !== 'undefined') {
    const canvas = document.createElement('canvas');
    canvas.width = size;
    canvas.height = size;
    const ctx = canvas.getContext('2d');
    if (ctx) {
      const img = ctx.createImageData(size, size);
      img.data.set(rgba);
      ctx.putImageData(img, 0, 0);
      const tex = new THREE.CanvasTexture(canvas);
      tex.colorSpace = THREE.SRGBColorSpace;
      tex.wrapS = THREE.ClampToEdgeWrapping;
      tex.wrapT = THREE.ClampToEdgeWrapping;
      tex.needsUpdate = true;
      return tex;
    }
  }

  const dataTex = new THREE.DataTexture(rgba, size, size, THREE.RGBAFormat);
  dataTex.colorSpace = THREE.SRGBColorSpace;
  dataTex.wrapS = THREE.ClampToEdgeWrapping;
  dataTex.wrapT = THREE.ClampToEdgeWrapping;
  dataTex.magFilter = THREE.LinearFilter;
  dataTex.minFilter = THREE.LinearFilter;
  dataTex.needsUpdate = true;
  return dataTex;
}

function getSharedTightContactShadowTexture(): THREE.Texture {
  if (!cachedTightContactShadowTex) {
    cachedTightContactShadowTex = createTightTrafficContactShadowTexture();
  }
  return cachedTightContactShadowTex;
}

/**
 * Releases cached shared textures created by `TrafficMeshFixer`.
 */
export function disposeTrafficMeshFixerResources(): void {
  if (cachedTightContactShadowTex) {
    cachedTightContactShadowTex.dispose();
    cachedTightContactShadowTex = null;
  }
}

/**
 * Tunes an NPC vehicle glass material for crisp, non-pitch-black translucent reflections
 * calibrated to `LOOK_SPEC.vehicleMaterials` (`depthWrite: false`, `opacity: ~0.58`).
 */
export function tuneNPCGlassMaterial(material: THREE.Material): THREE.Material {
  const std = material as THREE.MeshStandardMaterial;
  const phys = material as THREE.MeshPhysicalMaterial;
  const vm = LOOK_SPEC.vehicleMaterials;

  if (typeof std.roughness === 'number') {
    std.roughness = vm.glassRoughness;
  }
  if (typeof std.metalness === 'number') {
    std.metalness = vm.glassMetalness;
  }

  std.transparent = true;
  std.opacity = vm.glassOpacity;
  std.envMapIntensity = vm.glassEnvMapIntensity;
  std.depthWrite = false;
  std.side = THREE.FrontSide;

  if (std.color && std.color.isColor) {
    std.color.set(vm.glassColorHex);
  }

  if (phys.isMeshPhysicalMaterial) {
    phys.transmission = 0;
    phys.clearcoat = 1.0;
    phys.clearcoatRoughness = Math.min(phys.clearcoatRoughness ?? 0.03, 0.04);
    phys.ior = 1.5;
    phys.reflectivity = Math.max(phys.reflectivity ?? 0.95, 0.9);
  }

  normalizeMaterialTextureSpaces(material);
  std.userData.npcGlassTuned = true;
  std.needsUpdate = true;
  return material;
}

/**
 * Polishes an NPC contact shadow Mesh or InstancedMesh with tight asphalt grounding,
 * zero shadow self-casting, and crisp polygonOffset parameters.
 */
export function polishTrafficInstanceShadow(
  shadowMesh: THREE.Mesh,
  options: { opacity?: number; groundYOffset?: number; texture?: THREE.Texture } = {}
): THREE.Mesh {
  shadowMesh.castShadow = false;
  shadowMesh.receiveShadow = false;
  shadowMesh.renderOrder = Math.max(shadowMesh.renderOrder ?? 0, 1);

  if (!(shadowMesh as THREE.InstancedMesh).isInstancedMesh) {
    const targetY = options.groundYOffset ?? TRAFFIC_CONTACT_SHADOW_PARAMS.groundYOffset;
    if (shadowMesh.position.y > 0.025 || shadowMesh.position.y < 0.004) {
      shadowMesh.position.y = targetY;
    }
  }

  const mats = Array.isArray(shadowMesh.material) ? shadowMesh.material : [shadowMesh.material];
  const tex = options.texture ?? getSharedTightContactShadowTexture();
  const targetOpacity = THREE.MathUtils.clamp(
    options.opacity ?? TRAFFIC_CONTACT_SHADOW_PARAMS.opacity,
    0.82,
    0.94
  );

  for (let i = 0; i < mats.length; i++) {
    const mat = mats[i] as THREE.MeshBasicMaterial | undefined;
    if (!mat) continue;
    mat.transparent = true;
    mat.depthWrite = false;
    mat.polygonOffset = true;
    mat.polygonOffsetFactor = TRAFFIC_CONTACT_SHADOW_PARAMS.polygonOffsetFactor;
    mat.polygonOffsetUnits = TRAFFIC_CONTACT_SHADOW_PARAMS.polygonOffsetUnits;
    mat.opacity = targetOpacity;
    if ('map' in mat) {
      mat.map = tex;
    }
    normalizeMaterialTextureSpaces(mat);
    mat.userData.tightShadowApplied = true;
    mat.needsUpdate = true;
  }

  return shadowMesh;
}

/**
 * Recenters spinning NPC wheel geometries (`tireGeo`, `rimGeo`, `rotorGeo`) strictly around
 * `(y=0, z=0)` axle centroid and keeps stationary `caliperGeo` aligned with the axle frame.
 * Verifies unit tire ground-contact radius (`min.y = -1.0`, `max.y = +1.0`).
 */
export function polishNPCWheelAssembly(assembly: Partial<WheelAssemblyGeometries>): boolean {
  let modified = false;
  let axleShiftY = 0;
  let axleShiftZ = 0;
  const center = new THREE.Vector3();

  if (assembly.tireGeo) {
    const g = assembly.tireGeo;
    g.computeBoundingBox();
    if (g.boundingBox && !g.boundingBox.isEmpty()) {
      g.boundingBox.getCenter(center);
      if (Math.abs(center.x) > 1e-5 || Math.abs(center.y) > 1e-5 || Math.abs(center.z) > 1e-5) {
        g.translate(-center.x, -center.y, -center.z);
        axleShiftY = -center.y;
        axleShiftZ = -center.z;
        modified = true;
      }
      g.computeBoundingBox();
      if (g.boundingBox) {
        const halfH = (g.boundingBox.max.y - g.boundingBox.min.y) * 0.5;
        if (halfH > 1e-4 && Math.abs(halfH - 1.0) > 1e-3) {
          const invR = 1 / halfH;
          g.scale(1, invR, invR);
          modified = true;
        }
      }
      g.computeBoundingBox();
      g.computeBoundingSphere();
      g.userData.wheelAxleCentered = true;
    }
  }

  for (const geo of [assembly.rimGeo, assembly.rotorGeo]) {
    if (!geo) continue;
    geo.computeBoundingBox();
    if (geo.boundingBox && !geo.boundingBox.isEmpty()) {
      geo.boundingBox.getCenter(center);
      if (Math.abs(center.y) > 1e-5 || Math.abs(center.z) > 1e-5) {
        if (!assembly.tireGeo && axleShiftY === 0 && axleShiftZ === 0) {
          axleShiftY = -center.y;
          axleShiftZ = -center.z;
        }
        geo.translate(0, -center.y, -center.z);
        geo.computeBoundingBox();
        geo.computeBoundingSphere();
        modified = true;
      }
      geo.userData.wheelAxleCentered = true;
    }
  }

  if (assembly.caliperGeo) {
    const cg = assembly.caliperGeo;
    if (Math.abs(axleShiftY) > 1e-5 || Math.abs(axleShiftZ) > 1e-5) {
      cg.translate(0, axleShiftY, axleShiftZ);
      cg.computeBoundingBox();
      cg.computeBoundingSphere();
      modified = true;
    }
    cg.userData.wheelAxleCentered = true;
  }

  return modified;
}

function hasRenderableGeo(geo: THREE.BufferGeometry | undefined): geo is THREE.BufferGeometry {
  if (!geo) return false;
  const pos = geo.getAttribute('position');
  return Boolean(pos && pos.count >= 3);
}

/**
 * Generates sealed matte-black wheelhouse inner liners matching the car's painted fender arches
 * so zero sky or road light leaks through wheel openings.
 */
function buildTightWheelhouseLinersForSpec(spec: PolishableNPCSpec): {
  linerGeo: THREE.BufferGeometry | null;
  count: number;
} {
  const isCommercial = spec.id === 'box_truck' || spec.id === 'semi_trailer';
  const bodyPos = spec.bodyPaintGeo?.getAttribute('position');
  const linerParts: GeometryPart[] = [];
  let count = 0;

  for (let i = 0; i < spec.wheels.length; i++) {
    const wm = spec.wheels[i];
    // On commercial trucks, only cab steer wheels sit inside enclosed fenders
    if (isCommercial && !wm.isFront) continue;

    const side = wm.x >= 0 ? 1 : -1;
    const absWheelX = Math.abs(wm.x);

    let fenderMaxX = -Infinity;
    let archMinR = Infinity;
    let sillMinY = Infinity;

    if (bodyPos && bodyPos.count > 0) {
      const zRange = wm.radius * 1.45;
      const zThroatMin = wm.radius * 1.02;
      for (let v = 0; v < bodyPos.count; v++) {
        const vx = bodyPos.getX(v);
        if (vx * side <= absWheelX * 0.45) continue;
        const vy = bodyPos.getY(v);
        const vz = bodyPos.getZ(v);
        const absDz = Math.abs(vz - wm.z);
        if (absDz > zRange) continue;

        if (absDz <= wm.radius * 1.05 && vy >= wm.y - 0.05 && vy <= wm.y + wm.radius * 1.45) {
          const ax = Math.abs(vx);
          if (ax > fenderMaxX) fenderMaxX = ax;
        }
        if (vy >= wm.y + 0.03 && Math.abs(vx) >= absWheelX * 0.65) {
          const r = Math.hypot(vz - wm.z, vy - wm.y);
          if (r < archMinR) archMinR = r;
        }
        if (absDz >= zThroatMin && vy >= 0.05) {
          if (vy < sillMinY) sillMinY = vy;
        }
      }
    }

    const rArch = THREE.MathUtils.clamp(
      Number.isFinite(archMinR) ? archMinR - 0.01 : wm.radius + 0.072,
      wm.radius + 0.032,
      wm.radius + 0.088
    );
    const outerX = THREE.MathUtils.clamp(
      Number.isFinite(fenderMaxX) ? fenderMaxX - 0.022 : absWheelX + wm.width * 0.46,
      absWheelX + wm.width * 0.24,
      absWheelX + wm.width * 0.56
    );
    const innerX = Math.max(0.18, absWheelX - wm.width * 0.56 - 0.14);
    const floorY = Math.max(
      0.1,
      Number.isFinite(sillMinY) ? sillMinY - 0.008 : wm.y - wm.radius * 0.52
    );

    const segs = 26;
    const archStart = -0.14 * Math.PI;
    const archEnd = 1.14 * Math.PI;
    const pos: number[] = [];
    const idx: number[] = [];

    for (let s = 0; s <= segs; s++) {
      const ang = THREE.MathUtils.lerp(archStart, archEnd, s / segs);
      const cz = wm.z - Math.cos(ang) * rArch;
      const cy = Math.max(floorY, wm.y + Math.sin(ang) * rArch);
      // 0: outer lip, 1: deep inner edge, 2: inner bulkhead lower hub center
      pos.push(side * outerX, cy, cz);
      pos.push(side * innerX, cy, cz);
      pos.push(side * innerX, floorY, wm.z);
    }

    for (let s = 0; s < segs; s++) {
      const b0 = s * 3;
      const b1 = (s + 1) * 3;
      if (side > 0) {
        idx.push(b0, b0 + 1, b1, b1, b0 + 1, b1 + 1);
        idx.push(b0 + 1, b0 + 2, b1 + 1, b1 + 1, b0 + 2, b1 + 2);
        // Backface reinforcement for interior/low-angle grazing rays
        idx.push(b0, b1, b0 + 1, b1, b1 + 1, b0 + 1);
      } else {
        idx.push(b0, b1, b0 + 1, b1, b1 + 1, b0 + 1);
        idx.push(b0 + 1, b1 + 1, b0 + 2, b1 + 1, b1 + 2, b0 + 2);
        idx.push(b0, b0 + 1, b1, b1, b0 + 1, b1 + 1);
      }
    }

    const tubGeo = new THREE.BufferGeometry();
    tubGeo.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3));
    tubGeo.setIndex(idx);
    tubGeo.computeVertexNormals();
    linerParts.push({ geo: tubGeo, color: WHEELHOUSE_LINER_HEX });
    count++;
  }

  if (linerParts.length === 0) {
    return { linerGeo: null, count: 0 };
  }

  const merged = mergeGeometryParts(linerParts);
  for (let i = 0; i < linerParts.length; i++) {
    linerParts[i].geo.dispose();
  }
  return { linerGeo: merged, count };
}

function applyCreasePassToSpecField(
  spec: PolishableNPCSpec,
  key: 'bodyPaintGeo' | 'trimMatGeo' | 'bodyGeo' | 'bumperGeo' | 'trimGeo',
  createdGeos: THREE.BufferGeometry[],
  sharedGeoOwners: Map<THREE.BufferGeometry, number> | null
): boolean {
  const geo = spec[key];
  if (!hasRenderableGeo(geo)) return false;
  if (geo.userData?.creaseSplitAngleDeg === NPC_CREASE_ANGLE_DEG) return false;

  const fixed = computeCreaseSplitNormals(geo, NPC_CREASE_ANGLE_DEG);
  if (fixed !== geo) {
    spec[key] = fixed;
    createdGeos.push(fixed);
    const refCount = sharedGeoOwners?.get(geo) ?? 1;
    if (refCount <= 1) {
      geo.dispose();
    } else if (sharedGeoOwners) {
      sharedGeoOwners.set(geo, refCount - 1);
    }
  } else {
    geo.userData.creaseSplitAngleDeg = NPC_CREASE_ANGLE_DEG;
  }
  return true;
}

function polishSpecInternal(
  spec: PolishableNPCSpec,
  options: TrafficMeshFixOptions,
  sharedGeoOwners: Map<THREE.BufferGeometry, number> | null
): NPCSpecFixResult {
  if (NPCS_POLISHED.has(spec)) {
    return {
      id: spec.id,
      creaseGeometriesFixed: 0,
      linersTightened: 0,
      wheelsAligned: 0,
      shadowTightened: false,
      glassTuned: false,
    };
  }
  NPCS_POLISHED.add(spec);

  const createdGeos: THREE.BufferGeometry[] = [];
  let creaseGeometriesFixed = 0;
  let linersTightened = 0;
  let wheelsAligned = 0;
  let shadowTightened = false;
  let glassTuned = false;

  // 1. 38° crease-angle normal pass on body/bumper/trim geometry (preserving crisp beltlines)
  for (const field of ['bodyPaintGeo', 'bodyGeo', 'bumperGeo'] as const) {
    if (applyCreasePassToSpecField(spec, field, createdGeos, sharedGeoOwners)) {
      creaseGeometriesFixed++;
    }
  }

  // 2. Verify and tighten recessed matte-black wheelhouse inner liners in trimMatGeo
  if (spec.trimMatGeo && spec.trimMatGeo.userData?.wheelhouseLinersFixed !== true) {
    const { linerGeo, count } = buildTightWheelhouseLinersForSpec(spec);
    if (linerGeo) {
      linersTightened = count;
      if (hasRenderableGeo(spec.trimMatGeo)) {
        const origTrim = spec.trimMatGeo;
        const mergedTrim = mergeGeometryParts([{ geo: origTrim }, { geo: linerGeo }]);
        linerGeo.dispose();
        const creasedTrim = computeCreaseSplitNormals(mergedTrim, NPC_CREASE_ANGLE_DEG);
        if (creasedTrim !== mergedTrim) mergedTrim.dispose();
        creasedTrim.userData.wheelhouseLinersFixed = true;
        spec.trimMatGeo = creasedTrim;
        createdGeos.push(creasedTrim);
        creaseGeometriesFixed++;
        const refCount = sharedGeoOwners?.get(origTrim) ?? 1;
        if (refCount <= 1) origTrim.dispose();
      } else {
        const creasedLiner = computeCreaseSplitNormals(linerGeo, NPC_CREASE_ANGLE_DEG);
        if (creasedLiner !== linerGeo) linerGeo.dispose();
        creasedLiner.userData.wheelhouseLinersFixed = true;
        spec.trimMatGeo = creasedLiner;
        createdGeos.push(creasedLiner);
      }
    }
  }

  for (const field of ['trimMatGeo', 'trimGeo'] as const) {
    if (applyCreasePassToSpecField(spec, field, createdGeos, sharedGeoOwners)) {
      creaseGeometriesFixed++;
    }
  }

  // 3. Verify wheel ground contact radius alignment & any inline wheel geometries
  if (spec.wheels && spec.wheels.length > 0) {
    let radiusSum = 0;
    for (let i = 0; i < spec.wheels.length; i++) {
      const wm = spec.wheels[i];
      if (wm.radius > 0.05 && Math.abs(wm.y - wm.radius) > 1e-5) {
        wm.y = wm.radius;
      }
      radiusSum += wm.radius;
      wheelsAligned++;
    }
    const meanR = radiusSum / spec.wheels.length;
    if (Number.isFinite(meanR) && Math.abs(spec.meanWheelRadius - meanR) > 1e-4) {
      spec.meanWheelRadius = meanR;
    }
  }

  if (spec.wheelAssembly) {
    polishNPCWheelAssembly(spec.wheelAssembly);
    wheelsAligned++;
  }
  if (spec.tireGeo || spec.rimGeo || spec.rotorGeo || spec.caliperGeo) {
    polishNPCWheelAssembly({
      tireGeo: spec.tireGeo,
      rimGeo: spec.rimGeo,
      rotorGeo: spec.rotorGeo,
      caliperGeo: spec.caliperGeo,
    });
    wheelsAligned++;
  }

  // 4. Tighten contact shadow dimensions tightly around chassis & tires
  const bodyFullW = spec.halfWidth * 2;
  const bodyFullL = spec.halfLength * 2;
  if (bodyFullW > 0.1 && bodyFullL > 0.1) {
    const targetW = THREE.MathUtils.clamp(spec.shadowWidth, bodyFullW * 1.06, bodyFullW * 1.15);
    const targetL = THREE.MathUtils.clamp(spec.shadowLength, bodyFullL * 1.03, bodyFullL * 1.09);
    if (Math.abs(spec.shadowWidth - targetW) > 1e-4 || Math.abs(spec.shadowLength - targetL) > 1e-4) {
      spec.shadowWidth = targetW;
      spec.shadowLength = targetL;
      shadowTightened = true;
    }
  }

  // 5. Tune inline glass / contact shadow materials if attached on spec or options
  const glassCandidate = spec.glassMat ?? spec.materials?.glassMat ?? options.materials?.glassMat;
  if (glassCandidate && glassCandidate.userData?.npcGlassTuned !== true) {
    tuneNPCGlassMaterial(glassCandidate);
    glassTuned = true;
  }

  const shadowMatCandidate = spec.materials?.contactShadowMat ?? options.materials?.contactShadowMat;
  if (shadowMatCandidate && shadowMatCandidate.userData?.tightShadowApplied !== true) {
    const basicMat = shadowMatCandidate as THREE.MeshBasicMaterial;
    basicMat.transparent = true;
    basicMat.depthWrite = false;
    basicMat.polygonOffset = true;
    basicMat.polygonOffsetFactor = TRAFFIC_CONTACT_SHADOW_PARAMS.polygonOffsetFactor;
    basicMat.polygonOffsetUnits = TRAFFIC_CONTACT_SHADOW_PARAMS.polygonOffsetUnits;
    basicMat.opacity = TRAFFIC_CONTACT_SHADOW_PARAMS.opacity;
    if ('map' in basicMat) {
      basicMat.map = getSharedTightContactShadowTexture();
    }
    normalizeMaterialTextureSpaces(basicMat);
    basicMat.userData.tightShadowApplied = true;
    basicMat.needsUpdate = true;
  }

  // Chain spec.dispose so newly allocated crease/liner geometries never leak
  if (createdGeos.length > 0) {
    const prevDispose = typeof spec.dispose === 'function' ? spec.dispose : null;
    spec.dispose = () => {
      for (let i = 0; i < createdGeos.length; i++) {
        createdGeos[i].dispose();
      }
      prevDispose?.();
    };
  }

  return {
    id: spec.id,
    creaseGeometriesFixed,
    linersTightened,
    wheelsAligned,
    shadowTightened,
    glassTuned,
  };
}

/**
 * Idempotently audits and polishes a single `NPCVehicleModelSpec`.
 */
export function polishNPCSpec(
  spec: PolishableNPCSpec,
  options: TrafficMeshFixOptions = {}
): NPCSpecFixResult {
  return polishSpecInternal(spec, options, null);
}

/**
 * Re-enforces flush tire-to-asphalt grounding (`wm.y === wm.radius`, `originGroundOffset = 0`)
 * and tight contact-shadow footprint after GLB assets upgrade a vehicle spec.
 */
export function repolishNPCSpecAfterUpgrade(spec: PolishableNPCSpec): void {
  if (spec.wheels && spec.wheels.length > 0) {
    let radiusSum = 0;
    for (let i = 0; i < spec.wheels.length; i++) {
      const wm = spec.wheels[i];
      if (wm.radius > 0.05) {
        wm.y = wm.radius;
      }
      radiusSum += wm.radius;
    }
    const meanR = radiusSum / spec.wheels.length;
    if (Number.isFinite(meanR) && meanR > 0.05) {
      spec.meanWheelRadius = meanR;
    }
  }

  const bodyFullW = spec.halfWidth * 2;
  const bodyFullL = spec.halfLength * 2;
  if (bodyFullW > 0.1 && bodyFullL > 0.1) {
    spec.shadowWidth = THREE.MathUtils.clamp(spec.shadowWidth, bodyFullW * 1.06, bodyFullW * 1.12);
    spec.shadowLength = THREE.MathUtils.clamp(spec.shadowLength, bodyFullL * 1.02, bodyFullL * 1.07);
  }
}

function collectSpecsFromTemplates(templates: TrafficFleetTemplatesInput): PolishableNPCSpec[] {
  const specs: PolishableNPCSpec[] = [];
  if (templates instanceof Map) {
    for (const entry of templates.values()) {
      if (!entry) continue;
      if (Array.isArray(entry)) {
        for (let i = 0; i < entry.length; i++) {
          if (entry[i]) specs.push(entry[i]);
        }
      } else if ('bodyPaintGeo' in entry && entry.bodyPaintGeo) {
        specs.push(entry as PolishableNPCSpec);
      } else {
        const bucket = entry as TrafficTemplateBucket;
        if (Array.isArray(bucket.specs)) {
          for (let i = 0; i < bucket.specs.length; i++) {
            if (bucket.specs[i]) specs.push(bucket.specs[i]);
          }
        }
        if (Array.isArray(bucket.baseSpecs)) {
          for (let i = 0; i < bucket.baseSpecs.length; i++) {
            if (bucket.baseSpecs[i]) specs.push(bucket.baseSpecs[i]);
          }
        }
      }
    }
  } else if (Array.isArray(templates)) {
    for (let i = 0; i < templates.length; i++) {
      if (templates[i]) specs.push(templates[i]);
    }
  } else if (templates && typeof templates === 'object') {
    const vals = Object.values(templates);
    for (let i = 0; i < vals.length; i++) {
      const v = vals[i];
      if (!v) continue;
      if (Array.isArray(v)) {
        for (let j = 0; j < v.length; j++) {
          if (v[j]) specs.push(v[j]);
        }
      } else if (typeof v === 'object' && 'id' in v) {
        specs.push(v as PolishableNPCSpec);
      }
    }
  }
  return specs;
}

/**
 * Idempotently audits and polishes all 6 NPC traffic classes (`retro_coupe`, `sports_fastback`,
 * `compact_hatch`, `family_suv`, `box_truck`, `semi_trailer`) across Map, Record, or Array inputs.
 */
export function fixTrafficFleetModels(
  templates: TrafficFleetTemplatesInput,
  options: TrafficMeshFixOptions = {}
): TrafficFleetFixReport {
  const specs = collectSpecsFromTemplates(templates);
  const sharedGeoOwners = new Map<THREE.BufferGeometry, number>();

  for (let i = 0; i < specs.length; i++) {
    const s = specs[i];
    for (const g of [s.bodyPaintGeo, s.trimMatGeo, s.bodyGeo, s.bumperGeo, s.trimGeo]) {
      if (g) sharedGeoOwners.set(g, (sharedGeoOwners.get(g) ?? 0) + 1);
    }
  }

  const results: NPCSpecFixResult[] = [];
  const classSet = new Set<NPCVehicleClassId>();
  let linersTightened = 0;
  let materialsTuned = 0;

  let wheelAssembliesCentered = 0;
  for (let i = 0; i < specs.length; i++) {
    const s = specs[i];
    const res = polishSpecInternal(s, options, sharedGeoOwners);
    results.push(res);
    if (s.id) classSet.add(s.id);
    linersTightened += res.linersTightened;
    if (s.wheelAssembly || s.tireGeo || s.rimGeo || s.rotorGeo || s.caliperGeo) {
      wheelAssembliesCentered++;
    }
    if (res.glassTuned) materialsTuned++;
  }

  if (options.wheelAssemblies) {
    for (let i = 0; i < options.wheelAssemblies.length; i++) {
      polishNPCWheelAssembly(options.wheelAssemblies[i]);
      wheelAssembliesCentered++;
    }
  }

  if (options.materials?.glassMat && options.materials.glassMat.userData?.npcGlassTuned !== true) {
    tuneNPCGlassMaterial(options.materials.glassMat);
    materialsTuned++;
  }

  if (options.materials?.contactShadowMat && options.materials.contactShadowMat.userData?.tightShadowApplied !== true) {
    const basicMat = options.materials.contactShadowMat as THREE.MeshBasicMaterial;
    basicMat.transparent = true;
    basicMat.depthWrite = false;
    basicMat.polygonOffset = true;
    basicMat.polygonOffsetFactor = TRAFFIC_CONTACT_SHADOW_PARAMS.polygonOffsetFactor;
    basicMat.polygonOffsetUnits = TRAFFIC_CONTACT_SHADOW_PARAMS.polygonOffsetUnits;
    basicMat.opacity = TRAFFIC_CONTACT_SHADOW_PARAMS.opacity;
    if ('map' in basicMat) {
      basicMat.map = getSharedTightContactShadowTexture();
    }
    normalizeMaterialTextureSpaces(basicMat);
    basicMat.userData.tightShadowApplied = true;
    basicMat.needsUpdate = true;
    materialsTuned++;
  }

  if (options.shadowMeshes) {
    for (let i = 0; i < options.shadowMeshes.length; i++) {
      polishTrafficInstanceShadow(options.shadowMeshes[i]);
    }
  }

  return {
    specsPolished: specs.length,
    classesPolished: Array.from(classSet),
    wheelAssembliesCentered,
    linersTightened,
    materialsTuned,
    results,
  };
}
