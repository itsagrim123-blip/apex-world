import * as THREE from 'three';
import {
  LOOK_SPEC,
  normalizeMaterialTextureSpaces,
  VEHICLE_AXIS_GROUND_RULE,
} from '../../core/PerfAndLookSpec';
import { BlenderAssetRegistry } from '../assets/BlenderAssetRegistry';
import type { CustomWheelCornerRig } from '../car/CarMeshFixer';
import {
  DEFAULT_CUSTOMIZATION,
  type BodyKitId,
  type CustomizationConfig,
  type PaintFinish,
  type RearWingId,
  type SavedCarBuild,
  type WheelStyleId,
} from '../../types/sim';
import type {
  SupercarCustomizationHandles,
  SupercarWheelRigHandle,
} from '../../vehicle/SupercarBuilder';

export const SAVED_BUILDS_STORAGE_KEY = 'apex_infinite_saved_builds_v1';
export const ACTIVE_BUILD_SLOT_STORAGE_KEY = 'apex_infinite_active_build_slot_v1';

export const MIN_RIDE_HEIGHT_OFFSET = -0.032;
export const MAX_RIDE_HEIGHT_OFFSET = 0.045;
export const MIN_CAMBER_DEG = -6.0;
export const MAX_CAMBER_DEG = 0.0;
export const MIN_WINDOW_TINT = 0.25;
export const MAX_WINDOW_TINT = 0.90;

export function clampRideHeightOffset(value: number): number {
  if (!Number.isFinite(value)) return 0;
  return THREE.MathUtils.clamp(value, MIN_RIDE_HEIGHT_OFFSET, MAX_RIDE_HEIGHT_OFFSET);
}

export function clampCamberDeg(value: number): number {
  if (!Number.isFinite(value)) return DEFAULT_CUSTOMIZATION.camberDeg;
  return THREE.MathUtils.clamp(value, MIN_CAMBER_DEG, MAX_CAMBER_DEG);
}

export function clampWindowTint(value: number): number {
  if (!Number.isFinite(value)) return DEFAULT_CUSTOMIZATION.windowTint;
  return THREE.MathUtils.clamp(value, MIN_WINDOW_TINT, MAX_WINDOW_TINT);
}

export function clampCustomizationConfig(
  cfg: Partial<CustomizationConfig> | undefined
): CustomizationConfig {
  const merged: CustomizationConfig = {
    ...DEFAULT_CUSTOMIZATION,
    ...(cfg ?? {}),
  };
  return {
    ...merged,
    camberDeg: clampCamberDeg(merged.camberDeg),
    windowTint: clampWindowTint(merged.windowTint),
  };
}

export function createDefaultSavedBuilds(): SavedCarBuild[] {
  const now = Date.now();
  return [
    {
      slot: 0,
      name: 'Apex Corsa',
      customization: { ...DEFAULT_CUSTOMIZATION },
      rideHeightOffset: 0,
      updatedAt: now,
    },
    {
      slot: 1,
      name: 'GT3 Track Spec',
      customization: {
        ...DEFAULT_CUSTOMIZATION,
        bodyKit: 'gt3_widebody',
        rearWing: 'swan_neck_gt',
        wheelStyle: 'turbofan',
        caliperColor: '#f59e0b',
        paintColor: '#f59e0b',
        paintFinish: 'satin',
        carbonHood: true,
        windowTint: 0.72,
        camberDeg: -3.2,
      },
      rideHeightOffset: -0.024,
      updatedAt: now,
    },
    {
      slot: 2,
      name: 'Midnight Street',
      customization: {
        ...DEFAULT_CUSTOMIZATION,
        bodyKit: 'street_aero',
        rearWing: 'ducktail',
        wheelStyle: 'deep_dish',
        caliperColor: '#22d3ee',
        paintColor: '#0ea5e9',
        paintFinish: 'iridescent',
        carbonHood: false,
        windowTint: 0.65,
        underglowEnabled: true,
        underglowColor: '#22d3ee',
        camberDeg: -4.2,
      },
      rideHeightOffset: -0.028,
      updatedAt: now,
    },
  ];
}

export function loadSavedCarBuilds(): SavedCarBuild[] {
  const defaults = createDefaultSavedBuilds();
  try {
    const raw = window.localStorage.getItem(SAVED_BUILDS_STORAGE_KEY);
    if (!raw) return defaults;
    const parsed = JSON.parse(raw) as unknown;
    if (!Array.isArray(parsed)) return defaults;

    return defaults.map((def, idx) => {
      const candidate = parsed.find(
        (item): item is SavedCarBuild =>
          Boolean(item && typeof item === 'object' && (item as SavedCarBuild).slot === idx)
      );
      if (!candidate) return def;
      return {
        slot: idx as 0 | 1 | 2,
        name:
          typeof candidate.name === 'string' && candidate.name.trim().length > 0
            ? candidate.name.trim().slice(0, 28)
            : def.name,
        customization: clampCustomizationConfig(candidate.customization),
        rideHeightOffset: clampRideHeightOffset(candidate.rideHeightOffset),
        updatedAt: typeof candidate.updatedAt === 'number' ? candidate.updatedAt : Date.now(),
      };
    });
  } catch {
    return defaults;
  }
}

function writeSavedCarBuilds(builds: SavedCarBuild[]): void {
  try {
    window.localStorage.setItem(SAVED_BUILDS_STORAGE_KEY, JSON.stringify(builds));
  } catch {
    // Ignore storage quota or private-mode errors
  }
}

export function saveCarBuildToSlot(
  slot: 0 | 1 | 2,
  customization: CustomizationConfig,
  rideHeightOffset: number,
  name?: string
): SavedCarBuild[] {
  const builds = loadSavedCarBuilds();
  const next = builds.map((b) => {
    if (b.slot !== slot) return b;
    const cleanName =
      typeof name === 'string' && name.trim().length > 0 ? name.trim().slice(0, 28) : b.name;
    return {
      slot,
      name: cleanName,
      customization: clampCustomizationConfig(customization),
      rideHeightOffset: clampRideHeightOffset(rideHeightOffset),
      updatedAt: Date.now(),
    };
  });
  writeSavedCarBuilds(next);
  setActiveBuildSlot(slot);
  return next;
}

export function renameSavedCarBuild(slot: 0 | 1 | 2, name: string): SavedCarBuild[] {
  const builds = loadSavedCarBuilds();
  const trimmed = name.trim().slice(0, 28);
  if (!trimmed) return builds;
  const next = builds.map((b) =>
    b.slot === slot ? { ...b, name: trimmed, updatedAt: Date.now() } : b
  );
  writeSavedCarBuilds(next);
  return next;
}

export function getActiveBuildSlot(): 0 | 1 | 2 {
  try {
    const raw = window.localStorage.getItem(ACTIVE_BUILD_SLOT_STORAGE_KEY);
    if (raw === '0' || raw === '1' || raw === '2') {
      return Number(raw) as 0 | 1 | 2;
    }
  } catch {
    // Ignore storage access error
  }
  return 0;
}

export function setActiveBuildSlot(slot: 0 | 1 | 2): void {
  try {
    window.localStorage.setItem(ACTIVE_BUILD_SLOT_STORAGE_KEY, String(slot));
  } catch {
    // Ignore storage access error
  }
}

// ============================================================================
// Supercar Body Surface Math (mirrors SupercarBuilder.ts CONTROL_STATIONS)
// Used for zero-clipping Exposed Carbon Hood & Widebody Overfender conformity
// ============================================================================

interface BodyStation {
  z: number;
  halfW: number;
  bottomY: number;
  beltY: number;
  crownY: number;
  hoodIndent: number;
  sidePinch: number;
  cabinHalfW: number;
  roofY: number;
}

const BODY_STATIONS: BodyStation[] = [
  { z: -2.26, halfW: 0.68, bottomY: 0.135, beltY: 0.23, crownY: 0.26, hoodIndent: 0.0, sidePinch: 0.0, cabinHalfW: 0.0, roofY: 0.26 },
  { z: -2.06, halfW: 0.89, bottomY: 0.14, beltY: 0.34, crownY: 0.42, hoodIndent: 0.025, sidePinch: 0.0, cabinHalfW: 0.0, roofY: 0.42 },
  { z: -1.78, halfW: 0.99, bottomY: 0.15, beltY: 0.49, crownY: 0.59, hoodIndent: 0.055, sidePinch: 0.01, cabinHalfW: 0.0, roofY: 0.59 },
  { z: -1.36, halfW: 1.05, bottomY: 0.22, beltY: 0.64, crownY: 0.70, hoodIndent: 0.065, sidePinch: 0.0, cabinHalfW: 0.0, roofY: 0.70 },
  { z: -0.94, halfW: 0.98, bottomY: 0.15, beltY: 0.66, crownY: 0.72, hoodIndent: 0.025, sidePinch: 0.03, cabinHalfW: 0.0, roofY: 0.72 },
  { z: -0.48, halfW: 0.93, bottomY: 0.145, beltY: 0.65, crownY: 0.68, hoodIndent: 0.0, sidePinch: 0.065, cabinHalfW: 0.0, roofY: 0.68 },
  { z: 0.06, halfW: 0.94, bottomY: 0.145, beltY: 0.68, crownY: 0.70, hoodIndent: 0.0, sidePinch: 0.075, cabinHalfW: 0.0, roofY: 0.70 },
  { z: 0.48, halfW: 1.01, bottomY: 0.155, beltY: 0.74, crownY: 0.77, hoodIndent: 0.01, sidePinch: 0.055, cabinHalfW: 0.46, roofY: 0.96 },
  { z: 0.96, halfW: 1.07, bottomY: 0.20, beltY: 0.80, crownY: 0.82, hoodIndent: 0.02, sidePinch: 0.015, cabinHalfW: 0.40, roofY: 0.86 },
  { z: 1.36, halfW: 1.09, bottomY: 0.25, beltY: 0.82, crownY: 0.84, hoodIndent: 0.02, sidePinch: 0.0, cabinHalfW: 0.0, roofY: 0.84 },
  { z: 1.84, halfW: 1.01, bottomY: 0.22, beltY: 0.77, crownY: 0.79, hoodIndent: 0.0, sidePinch: 0.0, cabinHalfW: 0.0, roofY: 0.79 },
  { z: 2.18, halfW: 0.92, bottomY: 0.28, beltY: 0.72, crownY: 0.74, hoodIndent: 0.0, sidePinch: 0.0, cabinHalfW: 0.0, roofY: 0.74 },
];

function smoothstepRange(edge0: number, edge1: number, x: number): number {
  const t = THREE.MathUtils.clamp((x - edge0) / (edge1 - edge0), 0, 1);
  return t * t * (3 - 2 * t);
}

function interpolateBodyStation(z: number): BodyStation {
  if (z <= BODY_STATIONS[0].z) return BODY_STATIONS[0];
  const last = BODY_STATIONS[BODY_STATIONS.length - 1];
  if (z >= last.z) return last;

  let idx = 0;
  for (let i = 0; i < BODY_STATIONS.length - 1; i++) {
    if (z >= BODY_STATIONS[i].z && z <= BODY_STATIONS[i + 1].z) {
      idx = i;
      break;
    }
  }
  const a = BODY_STATIONS[idx];
  const b = BODY_STATIONS[idx + 1];
  const rawT = (z - a.z) / Math.max(0.0001, b.z - a.z);
  const t = rawT * rawT * (3 - 2 * rawT);
  return {
    z,
    halfW: THREE.MathUtils.lerp(a.halfW, b.halfW, t),
    bottomY: THREE.MathUtils.lerp(a.bottomY, b.bottomY, t),
    beltY: THREE.MathUtils.lerp(a.beltY, b.beltY, t),
    crownY: THREE.MathUtils.lerp(a.crownY, b.crownY, t),
    hoodIndent: THREE.MathUtils.lerp(a.hoodIndent, b.hoodIndent, t),
    sidePinch: THREE.MathUtils.lerp(a.sidePinch, b.sidePinch, t),
    cabinHalfW: THREE.MathUtils.lerp(a.cabinHalfW, b.cabinHalfW, t),
    roofY: THREE.MathUtils.lerp(a.roofY, b.roofY, t),
  };
}

function evaluateHoodPoint(z: number, theta: number, out: THREE.Vector3): THREE.Vector3 {
  const st = interpolateBodyStation(z);
  const sinT = Math.sin(theta);
  const cosT = Math.cos(theta);
  const absSin = Math.abs(sinT);

  const frontHaunch = Math.exp(-Math.pow((z + 1.36) / 0.38, 2));
  const rearHaunch = Math.exp(-Math.pow((z - 1.34) / 0.44, 2));
  const haunchFlare = (frontHaunch * 0.045 + rearHaunch * 0.06) * Math.pow(absSin, 1.4);

  const x = sinT * (st.halfW + haunchFlare);
  const f = Math.max(0, cosT);
  let y = THREE.MathUtils.lerp(st.beltY, st.crownY, Math.pow(f, 0.78));

  const shoulderMask = Math.sin(Math.min(1, absSin * 1.15) * Math.PI);
  y += (frontHaunch * 0.045 + rearHaunch * 0.05) * shoulderMask * Math.pow(f, 0.65);

  if (z < -0.95 && z > -2.08 && st.hoodIndent > 0.001) {
    const ventLong = smoothstepRange(-2.06, -1.78, z) * (1 - smoothstepRange(-1.26, -0.98, z));
    const absX = Math.abs(x);
    const channelBell = Math.exp(-Math.pow((absX - 0.34) / 0.14, 2));
    y -= st.hoodIndent * 1.15 * channelBell * ventLong * Math.pow(f, 0.7);
  }

  out.set(x, y, z);
  return out;
}

/**
 * Generates an exact conformal overlay panel covering the front frunk/hood between seam lines.
 */
function createCarbonHoodOverlayGeometry(): THREE.BufferGeometry {
  const zSteps = 22;
  const tSteps = 24;
  const zMin = -1.915;
  const zMax = -0.965;
  const thMin = Math.PI - 0.51;
  const thMax = Math.PI + 0.51;

  const pos: number[] = [];
  const uvs: number[] = [];
  const idx: number[] = [];

  const p = new THREE.Vector3();
  const pz1 = new THREE.Vector3();
  const pz2 = new THREE.Vector3();
  const pt1 = new THREE.Vector3();
  const pt2 = new THREE.Vector3();
  const dZ = new THREE.Vector3();
  const dT = new THREE.Vector3();
  const norm = new THREE.Vector3();

  for (let iz = 0; iz <= zSteps; iz++) {
    const vz = iz / zSteps;
    const z = THREE.MathUtils.lerp(zMin, zMax, vz);
    for (let it = 0; it <= tSteps; it++) {
      const ut = it / tSteps;
      const theta = THREE.MathUtils.lerp(thMin, thMax, ut);

      evaluateHoodPoint(z, theta, p);
      evaluateHoodPoint(z + 0.015, theta, pz1);
      evaluateHoodPoint(z - 0.015, theta, pz2);
      evaluateHoodPoint(z, theta + 0.02, pt1);
      evaluateHoodPoint(z, theta - 0.02, pt2);

      dZ.copy(pz1).sub(pz2);
      dT.copy(pt1).sub(pt2);
      norm.crossVectors(dZ, dT);
      if (norm.y < 0) norm.negate();
      if (norm.lengthSq() < 1e-8) norm.set(0, 1, 0);
      norm.normalize();

      p.addScaledVector(norm, 0.0028);
      pos.push(p.x, p.y, p.z);
      uvs.push(ut, vz);
    }
  }

  const stride = tSteps + 1;
  for (let iz = 0; iz < zSteps; iz++) {
    for (let it = 0; it < tSteps; it++) {
      const a = iz * stride + it;
      const b = a + stride;
      const c = b + 1;
      const d = a + 1;
      idx.push(a, d, b);
      idx.push(b, d, c);
    }
  }

  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3));
  geo.setAttribute('uv', new THREE.Float32BufferAttribute(uvs, 2));
  geo.setIndex(idx);
  geo.computeVertexNormals();
  return geo;
}

/**
 * Generates a sculpted GT3 widebody overfender flare snugly hugging the fender & wheel opening
 * without overlapping the tire clearance envelope.
 */
function createWidebodyFlareGeometry(
  sideSign: 1 | -1,
  zAxle: number,
  archCenterY: number,
  rInner: number,
  extraWidth: number
): THREE.BufferGeometry {
  const arcSegs = 28;
  const startA = -Math.PI * 0.06;
  const endA = Math.PI * 1.06;
  const pos: number[] = [];
  const uvs: number[] = [];
  const idx: number[] = [];

  for (let i = 0; i <= arcSegs; i++) {
    const v = i / arcSegs;
    const a = THREE.MathUtils.lerp(startA, endA, v);
    const cosA = Math.cos(a);
    const sinA = Math.sin(a);
    const baseFenderX = THREE.MathUtils.lerp(0.955, 1.078, Math.pow(Math.max(0, sinA), 0.72));
    // Smooth widebody arch bulge peaking across upper shoulder and trailing aero exit
    const archEnvelope = Math.pow(Math.sin(Math.PI * THREE.MathUtils.clamp(v, 0.02, 0.98)), 0.58);
    const bulgeX = baseFenderX + extraWidth * archEnvelope;

    const rRoot = rInner + 0.088;
    const rShoulder = rInner + 0.068;
    const rLip = rInner + 0.018;
    const rReturn = rInner + 0.006;

    const pts: Array<[number, number, number]> = [
      [sideSign * (baseFenderX - 0.032), archCenterY + sinA * rRoot, zAxle + cosA * rRoot],
      [sideSign * bulgeX, archCenterY + sinA * rShoulder, zAxle + cosA * rShoulder],
      [sideSign * (bulgeX + 0.008), archCenterY + sinA * rLip, zAxle + cosA * rLip],
      [sideSign * (baseFenderX - 0.028), archCenterY + sinA * rReturn, zAxle + cosA * rReturn],
    ];

    for (let k = 0; k < 4; k++) {
      pos.push(pts[k][0], pts[k][1], pts[k][2]);
      uvs.push(k / 3, v);
    }
  }

  for (let i = 0; i < arcSegs; i++) {
    const a = i * 4;
    const b = a + 4;
    for (let k = 0; k < 3; k++) {
      if (sideSign > 0) {
        idx.push(a + k, a + k + 1, b + k);
        idx.push(a + k + 1, b + k + 1, b + k);
      } else {
        idx.push(a + k, b + k, a + k + 1);
        idx.push(a + k + 1, b + k, b + k + 1);
      }
    }
  }

  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3));
  geo.setAttribute('uv', new THREE.Float32BufferAttribute(uvs, 2));
  geo.setIndex(idx);
  geo.computeVertexNormals();
  return geo;
}

/**
 * Generates a smooth soft-edged radial ground-bounce glow sprite for underglow.
 */
function createUnderglowTexture(): THREE.CanvasTexture {
  const w = 256;
  const h = 256;
  const canvas = document.createElement('canvas');
  canvas.width = w;
  canvas.height = h;
  const ctx = canvas.getContext('2d')!;
  const img = ctx.createImageData(w, h);

  for (let y = 0; y < h; y++) {
    const ny = (y / (h - 1)) * 2 - 1;
    for (let x = 0; x < w; x++) {
      const nx = (x / (w - 1)) * 2 - 1;
      // Elongated underbody capsule distance field
      const ax = Math.max(0, Math.abs(nx) - 0.24) / 0.72;
      const ay = Math.max(0, Math.abs(ny) - 0.36) / 0.60;
      const d = Math.hypot(ax, ay);
      const falloff = Math.pow(THREE.MathUtils.clamp(1 - d, 0, 1), 2.3);
      // Slightly hollow core directly underneath floorpan so light pools outward cleanly around skirts
      const skirtRing = 0.55 + 0.45 * smoothstepRange(0.15, 0.55, d);
      const intensity = falloff * skirtRing;

      const p = (y * w + x) * 4;
      img.data[p] = 255;
      img.data[p + 1] = 255;
      img.data[p + 2] = 255;
      img.data[p + 3] = Math.round(intensity * 255);
    }
  }
  ctx.putImageData(img, 0, 0);

  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.wrapS = THREE.ClampToEdgeWrapping;
  tex.wrapT = THREE.ClampToEdgeWrapping;
  tex.needsUpdate = true;
  return tex;
}

interface WheelCustomSet {
  rig: SupercarWheelRigHandle;
  fiveSpoke: THREE.Group;
  turbofan: THREE.Group;
  deepDish: THREE.Group;
}

/**
 * Modular 3D customization system mounting directly onto SupercarBuilder's customizationHandles.
 * Handles body kits, rear wings, wheel styles, calipers, camber/ride-height safety clamping,
 * carbon hood overlay, paint finishes, window tint, and ground-bounce underglow.
 */
export class ModularKitSystem {
  private readonly disposables: {
    geos: THREE.BufferGeometry[];
    mats: THREE.Material[];
    texs: THREE.Texture[];
  } = { geos: [], mats: [], texs: [] };

  // Body Kit Groups (attached to proceduralBodyGroup)
  private readonly gt3WidebodyGroup = new THREE.Group();
  private readonly streetAeroGroup = new THREE.Group();

  // Rear Wing Groups (attached to proceduralBodyGroup)
  private readonly swanNeckWingGroup = new THREE.Group();
  private readonly ducktailGroup = new THREE.Group();

  // Carbon Hood Overlay (attached to proceduralBodyGroup)
  private readonly carbonHoodMesh: THREE.Mesh;

  // Ground-Bounce Underglow (attached to proceduralBodyGroup)
  private readonly underglowGroup = new THREE.Group();
  private readonly underglowPlane: THREE.Mesh;
  private readonly underglowPlaneMat: THREE.MeshBasicMaterial;
  private readonly underglowStripMat: THREE.MeshBasicMaterial;
  private readonly underglowLights: THREE.PointLight[] = [];

  // Custom Wheel Rim Sets per wheel rig
  private readonly wheelSets: WheelCustomSet[] = [];
  private readonly deepDishCenterMat: THREE.MeshStandardMaterial;
  private readonly forgedSpokeMat: THREE.MeshStandardMaterial;

  private currentConfig: CustomizationConfig = { ...DEFAULT_CUSTOMIZATION };
  private currentRideHeight = 0;
  private disposed = false;

  constructor(private readonly handles: SupercarCustomizationHandles) {
    const trackGeo = <T extends THREE.BufferGeometry>(g: T): T => {
      this.disposables.geos.push(g);
      return g;
    };
    const trackMat = <T extends THREE.Material>(m: T): T => {
      this.disposables.mats.push(m);
      return m;
    };
    const trackTex = <T extends THREE.Texture>(t: T): T => {
      this.disposables.texs.push(t);
      return t;
    };

    const { proceduralBodyGroup, paintMat, carbonMat } = this.handles;

    // ------------------------------------------------------------------------
    // 1. GT3 Widebody Kit
    // ------------------------------------------------------------------------
    this.gt3WidebodyGroup.visible = false;
    proceduralBodyGroup.add(this.gt3WidebodyGroup);

    const ventLouverMat = trackMat(
      new THREE.MeshStandardMaterial({ color: 0x0b0e14, metalness: 0.25, roughness: 0.72 })
    );

    for (const s of [-1, 1] as const) {
      // Flared front & rear overfenders
      const frontFlareGeo = trackGeo(createWidebodyFlareGeometry(s, -1.36, 0.21, 0.425, 0.068));
      const frontFlare = new THREE.Mesh(frontFlareGeo, paintMat);
      frontFlare.castShadow = true;
      frontFlare.receiveShadow = true;
      this.gt3WidebodyGroup.add(frontFlare);

      const rearFlareGeo = trackGeo(createWidebodyFlareGeometry(s, 1.34, 0.22, 0.445, 0.078));
      const rearFlare = new THREE.Mesh(rearFlareGeo, paintMat);
      rearFlare.castShadow = true;
      rearFlare.receiveShadow = true;
      this.gt3WidebodyGroup.add(rearFlare);

      // Fender wake louver trim behind front arch
      const louverGeo = trackGeo(new THREE.BoxGeometry(0.055, 0.022, 0.095));
      for (let lv = 0; lv < 3; lv++) {
        const slat = new THREE.Mesh(louverGeo, carbonMat);
        slat.position.set(s * 1.075, 0.34 + lv * 0.052, -0.90);
        slat.rotation.y = s * -0.18;
        slat.rotation.x = 0.28;
        this.gt3WidebodyGroup.add(slat);
      }

      // Twin stacked front carbon dive planes / canards
      const canardShape = new THREE.Shape();
      canardShape.moveTo(0, 0);
      canardShape.lineTo(0.28, -0.02);
      canardShape.lineTo(0.24, 0.09);
      canardShape.lineTo(0.02, 0.06);
      canardShape.closePath();
      const diveGeo = trackGeo(
        new THREE.ExtrudeGeometry(canardShape, { depth: 0.014, bevelEnabled: false })
      );
      diveGeo.rotateX(Math.PI / 2);
      diveGeo.rotateY(Math.PI / 2);

      for (const cy of [0.255, 0.345]) {
        const dive = new THREE.Mesh(diveGeo, carbonMat);
        dive.position.set(s * 0.94, cy, -2.14);
        dive.rotation.z = s * 0.16;
        dive.rotation.y = s * -0.14;
        this.gt3WidebodyGroup.add(dive);
      }

      // Front splitter upright endplate
      const endplateGeo = trackGeo(new THREE.BoxGeometry(0.024, 0.14, 0.36));
      const frontEndplate = new THREE.Mesh(endplateGeo, carbonMat);
      frontEndplate.position.set(s * 1.055, 0.19, -2.14);
      this.gt3WidebodyGroup.add(frontEndplate);

      // Extended wide carbon side-skirt blades + rear bargeboard winglet
      const gtSkirtGeo = trackGeo(new THREE.BoxGeometry(0.18, 0.042, 1.84));
      const gtSkirt = new THREE.Mesh(gtSkirtGeo, carbonMat);
      gtSkirt.position.set(s * 1.03, 0.148, -0.02);
      gtSkirt.castShadow = true;
      this.gt3WidebodyGroup.add(gtSkirt);

      const bargeGeo = trackGeo(new THREE.BoxGeometry(0.024, 0.185, 0.28));
      const barge = new THREE.Mesh(bargeGeo, carbonMat);
      barge.position.set(s * 1.11, 0.22, 0.78);
      this.gt3WidebodyGroup.add(barge);

      // Rear widebody bumper aero spat
      const rearSpatGeo = trackGeo(new THREE.BoxGeometry(0.12, 0.12, 0.32));
      const rearSpat = new THREE.Mesh(rearSpatGeo, carbonMat);
      rearSpat.position.set(s * 0.98, 0.22, 2.02);
      this.gt3WidebodyGroup.add(rearSpat);
    }

    // Extended sculpted GT3 carbon front splitter blade
    const gtSplitterShape = new THREE.Shape();
    gtSplitterShape.moveTo(-1.05, 0);
    gtSplitterShape.lineTo(1.05, 0);
    gtSplitterShape.lineTo(0.96, 0.38);
    gtSplitterShape.lineTo(0.38, 0.44);
    gtSplitterShape.lineTo(0, 0.47);
    gtSplitterShape.lineTo(-0.38, 0.44);
    gtSplitterShape.lineTo(-0.96, 0.38);
    gtSplitterShape.closePath();
    const gtSplitterGeo = trackGeo(
      new THREE.ExtrudeGeometry(gtSplitterShape, {
        depth: 0.026,
        bevelEnabled: true,
        bevelThickness: 0.005,
        bevelSize: 0.005,
        bevelSegments: 2,
      })
    );
    gtSplitterGeo.rotateX(Math.PI / 2);
    const gtSplitter = new THREE.Mesh(gtSplitterGeo, carbonMat);
    gtSplitter.position.set(0, 0.146, -2.42);
    gtSplitter.castShadow = true;
    this.gt3WidebodyGroup.add(gtSplitter);

    // Extended multi-fin GT3 rear carbon diffuser tucked cleanly under rear valance (clear of quad exhaust tips)
    const gtDiffuserUndertray = new THREE.Mesh(
      trackGeo(new THREE.BoxGeometry(1.86, 0.05, 0.30)),
      carbonMat
    );
    gtDiffuserUndertray.position.set(0, 0.182, 2.02);
    this.gt3WidebodyGroup.add(gtDiffuserUndertray);

    const gtFinGeo = trackGeo(new THREE.BoxGeometry(0.022, 0.19, 0.32));
    for (const fx of [-0.84, -0.62, -0.10, 0.10, 0.62, 0.84]) {
      const fin = new THREE.Mesh(gtFinGeo, carbonMat);
      fin.position.set(fx, 0.198, 2.03);
      fin.rotation.x = -0.08;
      this.gt3WidebodyGroup.add(fin);
    }

    // Subtle carbon rear grille surround trim
    const gtRearDeckVent = new THREE.Mesh(
      trackGeo(new THREE.BoxGeometry(1.56, 0.04, 0.12)),
      ventLouverMat
    );
    gtRearDeckVent.position.set(0, 0.72, 2.08);
    this.gt3WidebodyGroup.add(gtRearDeckVent);

    // ------------------------------------------------------------------------
    // 2. Street Aero Kit (OEM+ subtle lip, rocker blades, rear spats)
    // ------------------------------------------------------------------------
    this.streetAeroGroup.visible = false;
    proceduralBodyGroup.add(this.streetAeroGroup);

    const streetLipShape = new THREE.Shape();
    streetLipShape.moveTo(-0.98, 0);
    streetLipShape.lineTo(0.98, 0);
    streetLipShape.lineTo(0.88, 0.24);
    streetLipShape.lineTo(0, 0.30);
    streetLipShape.lineTo(-0.88, 0.24);
    streetLipShape.closePath();
    const streetLipGeo = trackGeo(
      new THREE.ExtrudeGeometry(streetLipShape, {
        depth: 0.022,
        bevelEnabled: true,
        bevelThickness: 0.004,
        bevelSize: 0.004,
        bevelSegments: 2,
      })
    );
    streetLipGeo.rotateX(Math.PI / 2);
    const streetLip = new THREE.Mesh(streetLipGeo, carbonMat);
    streetLip.position.set(0, 0.145, -2.35);
    streetLip.castShadow = true;
    this.streetAeroGroup.add(streetLip);

    const streetSkirtGeo = trackGeo(new THREE.BoxGeometry(0.11, 0.032, 1.76));
    const streetKickGeo = trackGeo(new THREE.BoxGeometry(0.022, 0.11, 0.20));
    const streetSpatGeo = trackGeo(new THREE.BoxGeometry(0.09, 0.09, 0.26));
    for (const s of [-1, 1] as const) {
      const blade = new THREE.Mesh(streetSkirtGeo, carbonMat);
      blade.position.set(s * 0.97, 0.152, -0.02);
      blade.castShadow = true;
      this.streetAeroGroup.add(blade);

      const kick = new THREE.Mesh(streetKickGeo, carbonMat);
      kick.position.set(s * 1.015, 0.19, 0.78);
      this.streetAeroGroup.add(kick);

      const spat = new THREE.Mesh(streetSpatGeo, carbonMat);
      spat.position.set(s * 0.93, 0.21, 2.02);
      this.streetAeroGroup.add(spat);
    }

    const streetDiffStrakeGeo = trackGeo(new THREE.BoxGeometry(0.02, 0.14, 0.38));
    for (const fx of [-0.52, 0, 0.52]) {
      const st = new THREE.Mesh(streetDiffStrakeGeo, carbonMat);
      st.position.set(fx, 0.195, 2.15);
      this.streetAeroGroup.add(st);
    }

    // ------------------------------------------------------------------------
    // 3. Modular Rear Wings ('swan_neck_gt' & 'ducktail')
    // ------------------------------------------------------------------------
    const pylonMat = trackMat(
      new THREE.MeshStandardMaterial({
        color: 0xc2cbd8,
        metalness: 0.92,
        roughness: 0.18,
      })
    );

    // 3a. Swan-Neck GT Wing
    this.swanNeckWingGroup.visible = false;
    proceduralBodyGroup.add(this.swanNeckWingGroup);

    const swanShape = new THREE.Shape();
    swanShape.moveTo(0.0, 0.0);
    swanShape.lineTo(0.12, 0.0);
    swanShape.quadraticCurveTo(0.26, 0.26, 0.36, 0.45);
    swanShape.quadraticCurveTo(0.42, 0.53, 0.34, 0.54);
    swanShape.lineTo(0.24, 0.49);
    swanShape.lineTo(0.24, 0.43);
    swanShape.quadraticCurveTo(0.32, 0.46, 0.28, 0.41);
    swanShape.quadraticCurveTo(0.16, 0.24, 0.0, 0.0);
    swanShape.closePath();

    const swanPylonGeo = trackGeo(
      new THREE.ExtrudeGeometry(swanShape, {
        depth: 0.026,
        bevelEnabled: true,
        bevelThickness: 0.004,
        bevelSize: 0.004,
        bevelSegments: 2,
      })
    );
    swanPylonGeo.translate(0, 0, -0.013);
    swanPylonGeo.rotateY(-Math.PI / 2);

    for (const s of [-1, 1] as const) {
      const pylon = new THREE.Mesh(swanPylonGeo, pylonMat);
      pylon.position.set(s * 0.46, 0.74, 1.84);
      pylon.castShadow = true;
      this.swanNeckWingGroup.add(pylon);
    }

    // Main airfoil element
    const mainFoilShape = new THREE.Shape();
    mainFoilShape.moveTo(-0.14, 0.015);
    mainFoilShape.quadraticCurveTo(0.0, 0.036, 0.15, 0.004);
    mainFoilShape.quadraticCurveTo(0.0, -0.014, -0.14, 0.015);
    const mainFoilGeo = trackGeo(
      new THREE.ExtrudeGeometry(mainFoilShape, { depth: 2.02, bevelEnabled: false })
    );
    mainFoilGeo.translate(0, 0, -1.01);
    mainFoilGeo.rotateY(-Math.PI / 2);
    const mainFoil = new THREE.Mesh(mainFoilGeo, carbonMat);
    mainFoil.position.set(0, 1.14, 2.15);
    mainFoil.castShadow = true;
    this.swanNeckWingGroup.add(mainFoil);

    // Upper slotted second airfoil element
    const upperFoilShape = new THREE.Shape();
    upperFoilShape.moveTo(-0.065, 0.01);
    upperFoilShape.quadraticCurveTo(0.0, 0.022, 0.07, 0.004);
    upperFoilShape.quadraticCurveTo(0.0, -0.006, -0.065, 0.01);
    const upperFoilGeo = trackGeo(
      new THREE.ExtrudeGeometry(upperFoilShape, { depth: 1.98, bevelEnabled: false })
    );
    upperFoilGeo.translate(0, 0, -0.99);
    upperFoilGeo.rotateY(-Math.PI / 2);
    const upperFoil = new THREE.Mesh(upperFoilGeo, carbonMat);
    upperFoil.position.set(0, 1.205, 2.27);
    upperFoil.rotation.x = 0.24;
    upperFoil.castShadow = true;
    this.swanNeckWingGroup.add(upperFoil);

    // Sculpted GT Endplates
    const epShape = new THREE.Shape();
    epShape.moveTo(-0.22, -0.11);
    epShape.lineTo(0.20, -0.09);
    epShape.lineTo(0.24, 0.12);
    epShape.lineTo(-0.14, 0.09);
    epShape.closePath();
    const gtEpGeo = trackGeo(
      new THREE.ExtrudeGeometry(epShape, {
        depth: 0.018,
        bevelEnabled: true,
        bevelThickness: 0.003,
        bevelSize: 0.003,
        bevelSegments: 1,
      })
    );
    gtEpGeo.translate(0, 0, -0.009);
    gtEpGeo.rotateY(-Math.PI / 2);

    const epAccentGeo = trackGeo(new THREE.BoxGeometry(0.008, 0.03, 0.34));
    for (const s of [-1, 1] as const) {
      const ep = new THREE.Mesh(gtEpGeo, carbonMat);
      ep.position.set(s * 1.01, 1.155, 2.19);
      ep.castShadow = true;
      this.swanNeckWingGroup.add(ep);

      const accent = new THREE.Mesh(epAccentGeo, paintMat);
      accent.position.set(s * 1.022, 1.155, 2.19);
      this.swanNeckWingGroup.add(accent);
    }

    // 3b. Sculpted Flush Ducktail Spoiler
    this.ducktailGroup.visible = false;
    proceduralBodyGroup.add(this.ducktailGroup);

    const duckShape = new THREE.Shape();
    duckShape.moveTo(0.0, 0.0);
    duckShape.lineTo(0.32, -0.03);
    duckShape.lineTo(0.39, 0.105);
    duckShape.quadraticCurveTo(0.22, 0.08, 0.0, 0.025);
    duckShape.closePath();

    const duckGeo = trackGeo(
      new THREE.ExtrudeGeometry(duckShape, {
        depth: 1.82,
        bevelEnabled: true,
        bevelThickness: 0.012,
        bevelSize: 0.01,
        bevelSegments: 3,
      })
    );
    duckGeo.translate(0, 0, -0.91);
    duckGeo.rotateY(-Math.PI / 2);
    const duckMesh = new THREE.Mesh(duckGeo, paintMat);
    duckMesh.position.set(0, 0.745, 1.90);
    duckMesh.castShadow = true;
    duckMesh.receiveShadow = true;
    this.ducktailGroup.add(duckMesh);

    const gurneyLip = new THREE.Mesh(
      trackGeo(new THREE.BoxGeometry(1.78, 0.022, 0.032)),
      carbonMat
    );
    gurneyLip.position.set(0, 0.858, 2.285);
    gurneyLip.rotation.x = -0.35;
    this.ducktailGroup.add(gurneyLip);

    // ------------------------------------------------------------------------
    // 4. Exposed Carbon Hood Overlay
    // ------------------------------------------------------------------------
    this.carbonHoodMesh = new THREE.Mesh(trackGeo(createCarbonHoodOverlayGeometry()), carbonMat);
    this.carbonHoodMesh.visible = false;
    this.carbonHoodMesh.castShadow = true;
    this.carbonHoodMesh.receiveShadow = true;
    proceduralBodyGroup.add(this.carbonHoodMesh);

    // ------------------------------------------------------------------------
    // 5. Realistic Ground-Bounce Underglow
    // ------------------------------------------------------------------------
    this.underglowGroup.visible = false;
    proceduralBodyGroup.add(this.underglowGroup);

    const underglowTex = trackTex(createUnderglowTexture());
    this.underglowPlaneMat = trackMat(
      new THREE.MeshBasicMaterial({
        map: underglowTex,
        color: new THREE.Color('#22d3ee'),
        transparent: true,
        opacity: 0.30,
        blending: THREE.AdditiveBlending,
        depthWrite: false,
        polygonOffset: true,
        polygonOffsetFactor: -2,
        toneMapped: false,
      })
    );
    this.underglowPlane = new THREE.Mesh(
      trackGeo(new THREE.PlaneGeometry(2.65, 4.9)),
      this.underglowPlaneMat
    );
    this.underglowPlane.rotation.x = -Math.PI / 2;
    this.underglowPlane.position.set(0, -0.112, -0.02);
    this.underglowGroup.add(this.underglowPlane);

    this.underglowStripMat = trackMat(
      new THREE.MeshBasicMaterial({
        color: new THREE.Color('#22d3ee'),
        transparent: true,
        opacity: 0.52,
        toneMapped: false,
      })
    );
    const stripGeo = trackGeo(new THREE.BoxGeometry(0.032, 0.01, 1.72));
    for (const s of [-1, 1]) {
      const strip = new THREE.Mesh(stripGeo, this.underglowStripMat);
      strip.position.set(s * 0.82, 0.126, -0.02);
      this.underglowGroup.add(strip);
    }

    for (const lz of [-0.85, 0.85]) {
      const pt = new THREE.PointLight(0x22d3ee, 0.85, 2.2, 2.0);
      pt.position.set(0, 0.11, lz);
      this.underglowGroup.add(pt);
      this.underglowLights.push(pt);
    }

    // ------------------------------------------------------------------------
    // 6. Custom Wheel Styles (5-Spoke Forged, Aero Turbofan, Deep-Dish Split)
    // ------------------------------------------------------------------------
    this.forgedSpokeMat = trackMat(
      new THREE.MeshStandardMaterial({
        color: 0xaab4c4,
        metalness: 0.94,
        roughness: 0.16,
      })
    );
    this.deepDishCenterMat = trackMat(
      new THREE.MeshStandardMaterial({
        color: 0xc9ab76,
        metalness: 0.92,
        roughness: 0.18,
      })
    );

    for (const rig of this.handles.wheelRigs) {
      this.wheelSets.push(this.buildWheelStyleGroups(rig, trackGeo, trackMat));
    }
  }

  private buildWheelStyleGroups(
    rig: SupercarWheelRigHandle,
    trackGeo: <T extends THREE.BufferGeometry>(g: T) => T,
    trackMat: <T extends THREE.Material>(m: T) => T
  ): WheelCustomSet {
    const sideSign = rig.isLeft ? -1 : 1;
    const rimRadius = rig.radius * 0.69;
    const hubX = sideSign * rig.width * 0.13;
    const rStart = 0.064;
    const rEnd = rimRadius * 0.925;
    const xInner = hubX + sideSign * 0.018;
    const xOuter = sideSign * (rig.width * 0.39);

    // 1. 5-Spoke Forged Concave
    const fiveSpoke = new THREE.Group();
    fiveSpoke.visible = false;
    rig.spinGroup.add(fiveSpoke);

    const dx5 = xOuter - xInner;
    const rSpan5 = rEnd - rStart;
    const len5 = Math.hypot(rSpan5, dx5);
    const concave5 = Math.atan2(dx5, rSpan5);
    const armGeo = trackGeo(new THREE.BoxGeometry(0.026, len5, 0.026));
    const midR5 = (rStart + rEnd) * 0.5;
    const midX5 = (xInner + xOuter) * 0.5;

    for (let s = 0; s < 5; s++) {
      const baseAngle = (s / 5) * Math.PI * 2;
      for (const side of [-1, 1]) {
        const pivot = new THREE.Group();
        pivot.rotation.x = baseAngle;
        const arm = new THREE.Mesh(armGeo, this.forgedSpokeMat);
        arm.position.set(midX5, midR5, side * 0.022);
        arm.rotation.z = -concave5;
        arm.rotation.x = side * -0.055;
        pivot.add(arm);
        fiveSpoke.add(pivot);
      }
    }

    // 2. Aero Turbofan (Matte carbon cover + radial intake vanes)
    const turbofan = new THREE.Group();
    turbofan.visible = false;
    rig.spinGroup.add(turbofan);

    const discProfile: THREE.Vector2[] = [
      new THREE.Vector2(0.048, sideSign * (rig.width * 0.31)),
      new THREE.Vector2(rimRadius * 0.56, sideSign * (rig.width * 0.385)),
      new THREE.Vector2(rimRadius * 0.93, sideSign * (rig.width * 0.37)),
      new THREE.Vector2(rimRadius * 0.95, sideSign * (rig.width * 0.34)),
    ];
    if (sideSign < 0) discProfile.reverse();
    const discGeo = trackGeo(new THREE.LatheGeometry(discProfile, 36));
    discGeo.rotateZ(-Math.PI / 2);
    const discMesh = new THREE.Mesh(discGeo, this.handles.carbonMat);
    turbofan.add(discMesh);

    const vaneGeo = trackGeo(new THREE.BoxGeometry(0.016, rimRadius * 0.32, 0.012));
    const vaneMat = trackMat(
      new THREE.MeshStandardMaterial({ color: 0x20252f, metalness: 0.72, roughness: 0.28 })
    );
    for (let v = 0; v < 18; v++) {
      const a = (v / 18) * Math.PI * 2;
      const pivot = new THREE.Group();
      pivot.rotation.x = a;
      const vane = new THREE.Mesh(vaneGeo, vaneMat);
      vane.position.set(sideSign * (rig.width * 0.39), rimRadius * 0.72, 0);
      vane.rotation.x = 0.24;
      pivot.add(vane);
      turbofan.add(pivot);
    }

    const fanRingGeo = trackGeo(new THREE.TorusGeometry(rimRadius * 0.56, 0.009, 8, 32));
    fanRingGeo.rotateY(Math.PI / 2);
    const fanRing = new THREE.Mesh(fanRingGeo, this.forgedSpokeMat);
    fanRing.position.x = sideSign * (rig.width * 0.39);
    turbofan.add(fanRing);

    // 3. Deep-Dish Split (Stepped polished aluminum lip + recessed split spokes + perimeter bolts)
    const deepDish = new THREE.Group();
    deepDish.visible = false;
    rig.spinGroup.add(deepDish);

    const stepDishProfile: THREE.Vector2[] = [
      new THREE.Vector2(rimRadius * 0.96, sideSign * (rig.width * 0.44)),
      new THREE.Vector2(rimRadius * 0.92, sideSign * (rig.width * 0.36)),
      new THREE.Vector2(rimRadius * 0.86, sideSign * (rig.width * 0.26)),
      new THREE.Vector2(rimRadius * 0.85, sideSign * (rig.width * 0.19)),
    ];
    if (sideSign < 0) stepDishProfile.reverse();
    const stepDishGeo = trackGeo(new THREE.LatheGeometry(stepDishProfile, 36));
    stepDishGeo.rotateZ(-Math.PI / 2);
    const stepDish = new THREE.Mesh(stepDishGeo, rig.lipMat);
    deepDish.add(stepDish);

    const ddOuterX = sideSign * (rig.width * 0.24);
    const ddInnerX = sideSign * (rig.width * 0.11);
    const ddSpanR = rimRadius * 0.84 - 0.06;
    const ddDx = ddOuterX - ddInnerX;
    const ddLen = Math.hypot(ddSpanR, ddDx);
    const ddAngle = Math.atan2(ddDx, ddSpanR);
    const ddSpokeGeo = trackGeo(new THREE.BoxGeometry(0.017, ddLen, 0.017));

    for (let s = 0; s < 5; s++) {
      const baseAngle = (s / 5) * Math.PI * 2;
      for (const branch of [-1, 1]) {
        const pivot = new THREE.Group();
        pivot.rotation.x = baseAngle + branch * 0.14;
        const spoke = new THREE.Mesh(ddSpokeGeo, this.deepDishCenterMat);
        spoke.position.set((ddInnerX + ddOuterX) * 0.5, (0.06 + rimRadius * 0.84) * 0.5, branch * 0.014);
        spoke.rotation.z = -ddAngle;
        spoke.rotation.x = branch * 0.15;
        pivot.add(spoke);
        deepDish.add(pivot);
      }
    }

    const rivetGeo = trackGeo(new THREE.CylinderGeometry(0.0055, 0.0055, 0.016, 6));
    rivetGeo.rotateZ(Math.PI / 2);
    for (let b = 0; b < 20; b++) {
      const a = (b / 20) * Math.PI * 2;
      const rivet = new THREE.Mesh(rivetGeo, rig.lipMat);
      rivet.position.set(
        sideSign * (rig.width * 0.255),
        Math.cos(a) * (rimRadius * 0.84),
        Math.sin(a) * (rimRadius * 0.84)
      );
      deepDish.add(rivet);
    }

    return { rig, fiveSpoke, turbofan, deepDish };
  }

  public getConfig(): CustomizationConfig {
    return { ...this.currentConfig };
  }

  public getRideHeightOffset(): number {
    return this.currentRideHeight;
  }

  /**
   * Applies full visual customization & stance clamping onto SupercarBuilder handles.
   */
  public apply(
    config: CustomizationConfig,
    rideHeightOffset = 0,
    options?: { poseWheelsToFloor?: boolean; carRootY?: number }
  ): void {
    if (this.disposed) return;

    const cleanCfg = clampCustomizationConfig(config);
    const clampedRide = clampRideHeightOffset(rideHeightOffset);
    this.currentConfig = cleanCfg;
    this.currentRideHeight = clampedRide;

    // 1. Body Kit visibility
    this.applyBodyKit(cleanCfg.bodyKit);

    // 2. Rear Wing visibility
    this.applyRearWing(cleanCfg.rearWing);

    // 3. Wheel Style & Caliper Tint
    this.applyWheelStyle(cleanCfg.wheelStyle);
    this.handles.caliperMat.color.set(cleanCfg.caliperColor);

    // 4. Camber & Non-Clipping Floor Compensation
    this.applyCamberAndStance(
      cleanCfg.camberDeg,
      clampedRide,
      options?.poseWheelsToFloor ?? false,
      options?.carRootY ?? 0.386
    );

    // 5. Paint, Finish, Carbon Hood, Window Tint & Underglow
    const hasCustom = Boolean(this.handles.getCustomModelGroup());
    this.applyPaintAndFinish(cleanCfg.paintColor, cleanCfg.paintFinish);
    this.carbonHoodMesh.visible = !hasCustom && cleanCfg.carbonHood;

    if (Math.abs(cleanCfg.windowTint - DEFAULT_CUSTOMIZATION.windowTint) < 1e-4) {
      this.handles.glassMat.opacity = LOOK_SPEC.vehicleMaterials.glassOpacity;
      this.handles.glassMat.color.set(LOOK_SPEC.vehicleMaterials.glassColorHex);
    } else {
      this.handles.glassMat.opacity = cleanCfg.windowTint;
      const tintDark = THREE.MathUtils.clamp((cleanCfg.windowTint - 0.25) / 0.65, 0, 1);
      this.handles.glassMat.color.set(LOOK_SPEC.vehicleMaterials.glassColorHex);
      this.handles.glassMat.color.lerp(
        new THREE.Color(tintDark < 0.35 ? '#26394A' : '#0B1218'),
        Math.abs(tintDark - 0.35) * 0.65
      );
    }
    this.handles.glassMat.depthWrite = false;
    this.handles.glassMat.roughness = LOOK_SPEC.vehicleMaterials.glassRoughness;
    this.handles.glassMat.metalness = LOOK_SPEC.vehicleMaterials.glassMetalness;
    this.handles.glassMat.envMapIntensity = LOOK_SPEC.vehicleMaterials.glassEnvMapIntensity;
    this.handles.glassMat.needsUpdate = true;

    const custom = this.handles.getCustomModelGroup();
    if (custom) {
      custom.traverse((obj) => {
        const mesh = obj as THREE.Mesh;
        if (!mesh.isMesh) return;
        const mats = Array.isArray(mesh.material) ? mesh.material : [mesh.material];
        for (const m of mats) {
          if (!m) continue;
          if (/glass_tinted/i.test(m.name) || /glass_windows/i.test(mesh.name)) {
            const gm = m as THREE.MeshStandardMaterial;
            gm.transparent = true;
            gm.depthWrite = false;
            gm.opacity = this.handles.glassMat.opacity;
            gm.color.copy(this.handles.glassMat.color);
            gm.roughness = LOOK_SPEC.vehicleMaterials.glassRoughness;
            gm.envMapIntensity = LOOK_SPEC.vehicleMaterials.glassEnvMapIntensity;
            gm.needsUpdate = true;
            mesh.renderOrder = Math.max(mesh.renderOrder, 2);
          }
        }
      });
    }

    this.applyUnderglow(cleanCfg.underglowEnabled, cleanCfg.underglowColor, clampedRide);
  }

  /**
   * Seats wheels flush onto studio floor y = 0 and applies safe ride height & camber clearance.
   */
  public applyShowroomStance(carRootY = 0.386, rideHeightOffset = this.currentRideHeight): void {
    if (this.disposed) return;
    const clampedRide = clampRideHeightOffset(rideHeightOffset);
    this.currentRideHeight = clampedRide;
    this.applyCamberAndStance(this.currentConfig.camberDeg, clampedRide, true, carRootY);
    this.applyUnderglow(
      this.currentConfig.underglowEnabled,
      this.currentConfig.underglowColor,
      clampedRide
    );
  }

  private applyBodyKit(kit: BodyKitId): void {
    const hasCustom = Boolean(this.handles.getCustomModelGroup());
    // Never expose duplicate procedural splitters/skirts when a custom GLB model is active
    this.gt3WidebodyGroup.visible = !hasCustom && kit === 'gt3_widebody';
    this.streetAeroGroup.visible = !hasCustom && kit === 'street_aero';
  }

  private normalizeCustomAddonNode(node: THREE.Object3D): void {
    node.traverse((obj) => {
      const mesh = obj as THREE.Mesh;
      if (!mesh.isMesh) return;
      mesh.castShadow = true;
      mesh.receiveShadow = true;
      const mats = Array.isArray(mesh.material) ? mesh.material : [mesh.material];
      for (const m of mats) {
        if (!m) continue;
        normalizeMaterialTextureSpaces(m);
        if (/carbon_aero|carbon/i.test(m.name)) {
          const pm = m as THREE.MeshPhysicalMaterial;
          pm.color.set(LOOK_SPEC.vehicleMaterials.carbonColorHex);
          pm.metalness = LOOK_SPEC.vehicleMaterials.carbonMetalness;
          pm.roughness = LOOK_SPEC.vehicleMaterials.carbonRoughness;
          if (pm.isMeshPhysicalMaterial) {
            pm.clearcoat = LOOK_SPEC.vehicleMaterials.carbonClearcoat;
            pm.clearcoatRoughness = 0.28;
          }
          pm.envMapIntensity = 0.72;
          pm.needsUpdate = true;
        }
      }
    });
  }

  private applyRearWing(wing: RearWingId): void {
    const custom = this.handles.getCustomModelGroup();
    this.handles.factoryWingGroup.visible = !custom && wing === 'active_flush';
    this.swanNeckWingGroup.visible = !custom && wing === 'swan_neck_gt';
    this.ducktailGroup.visible = !custom && wing === 'ducktail';

    if (!custom) return;

    const activeSpoiler = custom.getObjectByName('Active_Spoiler');
    if (activeSpoiler) {
      activeSpoiler.visible = wing === 'active_flush';
    }

    let gt3Node = custom.getObjectByName('Blender_Garage_Wing_GT3');
    if (!gt3Node && wing === 'swan_neck_gt') {
      const cloned = BlenderAssetRegistry.instance.cloneTemplate('garage-wing-gt3');
      if (cloned) {
        gt3Node = cloned.group;
        gt3Node.name = 'Blender_Garage_Wing_GT3';
        const baseZ = activeSpoiler ? activeSpoiler.position.z - 0.03 : 2.02;
        gt3Node.position.set(0, 0.80, baseZ);
        this.normalizeCustomAddonNode(gt3Node);
        custom.add(gt3Node);
      }
    }
    if (gt3Node) gt3Node.visible = wing === 'swan_neck_gt';

    let duckNode = custom.getObjectByName('Blender_Garage_Wing_Ducktail');
    if (!duckNode && wing === 'ducktail') {
      const cloned = BlenderAssetRegistry.instance.cloneTemplate('garage-wing-ducktail');
      if (cloned) {
        duckNode = cloned.group;
        duckNode.name = 'Blender_Garage_Wing_Ducktail';
        const baseZ = activeSpoiler ? activeSpoiler.position.z + 0.01 : 2.06;
        duckNode.position.set(0, 0.80, baseZ);
        this.normalizeCustomAddonNode(duckNode);
        custom.add(duckNode);
      }
    }
    if (duckNode) duckNode.visible = wing === 'ducktail';
  }

  private applyWheelStyle(style: WheelStyleId): void {
    for (const ws of this.wheelSets) {
      ws.rig.defaultRimGroup.visible = style === 'multi_mesh';
      ws.fiveSpoke.visible = style === 'five_spoke';
      ws.turbofan.visible = style === 'turbofan';
      ws.deepDish.visible = style === 'deep_dish';

      if (style === 'multi_mesh') {
        ws.rig.rimMat.color.setHex(0xc2c9d6);
        ws.rig.rimMat.roughness = 0.16;
      } else if (style === 'five_spoke') {
        ws.rig.rimMat.color.setHex(0x8892a4);
        ws.rig.rimMat.roughness = 0.20;
      } else if (style === 'turbofan') {
        ws.rig.rimMat.color.setHex(0x1f242e);
        ws.rig.rimMat.roughness = 0.34;
      } else {
        ws.rig.rimMat.color.setHex(0xc2c9d6);
        ws.rig.rimMat.roughness = 0.14;
      }
    }

    const custom = this.handles.getCustomModelGroup();
    if (!custom) return;
    const styleAssetMap: Partial<Record<WheelStyleId, string>> = {
      five_spoke: 'garage-wheel-5spoke',
      turbofan: 'garage-wheel-turbofan',
      deep_dish: 'garage-wheel-mesh',
    };
    const chosenAsset = styleAssetMap[style] ?? null;
    for (const wName of ['Wheel_FL', 'Wheel_FR', 'Wheel_RL', 'Wheel_RR'] as const) {
      const wheelNode = custom.getObjectByName(wName);
      if (!wheelNode) continue;
      const isLeft = wName === 'Wheel_FL' || wName === 'Wheel_RL';
      const isRear = wName === 'Wheel_RL' || wName === 'Wheel_RR';

      if (wheelNode instanceof THREE.Mesh) {
        // Store original geometry/material once on userData so multi_mesh restores cleanly
        if (!wheelNode.userData._origGeo) {
          wheelNode.userData._origGeo = wheelNode.geometry;
          wheelNode.userData._origMat = wheelNode.material;
        }
        if (chosenAsset) {
          const part = BlenderAssetRegistry.instance.extractMultiMaterialMerged(chosenAsset);
          if (part) {
            for (const mat of part.materials) normalizeMaterialTextureSpaces(mat);
            const targetR = isRear
              ? VEHICLE_AXIS_GROUND_RULE.rearWheelRadiusM
              : VEHICLE_AXIS_GROUND_RULE.frontWheelRadiusM;
            const scaleR = targetR / 0.3313;
            const scaleW = (isRear ? 0.315 : 0.265) / 0.263;
            wheelNode.geometry = part.geometry;
            wheelNode.material = part.materials;
            wheelNode.scale.set(scaleW, scaleR, scaleR);
            wheelNode.rotation.y = isLeft ? 0 : Math.PI;
          }
        } else if (wheelNode.userData._origGeo) {
          wheelNode.geometry = wheelNode.userData._origGeo as THREE.BufferGeometry;
          wheelNode.material = wheelNode.userData._origMat as THREE.Material | THREE.Material[];
          wheelNode.scale.set(1, 1, 1);
          wheelNode.rotation.y = 0;
        }
      } else {
        // Multi-primitive GLTF wheel Group (e.g. player-apex-supercar.glb Wheel_FL/FR/RL/RR)
        const swapName = chosenAsset ? `Blender_Garage_Wheel_${style}` : '';
        let swapMesh = chosenAsset ? wheelNode.getObjectByName(swapName) : null;
        if (chosenAsset && !swapMesh) {
          const part = BlenderAssetRegistry.instance.extractMultiMaterialMerged(chosenAsset);
          if (part) {
            for (const mat of part.materials) normalizeMaterialTextureSpaces(mat);
            const targetR = isRear
              ? VEHICLE_AXIS_GROUND_RULE.rearWheelRadiusM
              : VEHICLE_AXIS_GROUND_RULE.frontWheelRadiusM;
            const scaleR = targetR / 0.3313;
            const scaleW = (isRear ? 0.315 : 0.265) / 0.263;
            const m = new THREE.Mesh(part.geometry, part.materials);
            m.name = swapName;
            m.castShadow = true;
            m.receiveShadow = true;
            m.scale.set(scaleW, scaleR, scaleR);
            m.rotation.y = isLeft ? 0 : Math.PI;
            wheelNode.add(m);
            swapMesh = m;
          }
        }
        for (const ch of wheelNode.children) {
          if (ch.name.startsWith('Blender_Garage_Wheel_')) {
            ch.visible = Boolean(chosenAsset && ch.name === swapName);
          } else {
            ch.visible = !chosenAsset || !swapMesh;
          }
        }
      }
    }
  }

  private applyCamberAndStance(
    camberDeg: number,
    rideHeightOffset: number,
    poseWheelsToFloor: boolean,
    carRootY: number
  ): void {
    const clampedCamber = clampCamberDeg(camberDeg);
    const camberMagRad = THREE.MathUtils.degToRad(-clampedCamber);

    let minSafeChassisY = -Infinity;

    for (const rig of this.handles.wheelRigs) {
      // Negative camber tilts top INWARD toward centerline, bottom OUTWARD
      const sideSign = rig.isLeft ? -1 : 1;
      rig.camberGroup.rotation.z = sideSign * camberMagRad;

      // Exact tire outer-shoulder floor drop compensation so tilted tires never sink below y = 0
      const maxReachY = Math.max(
        rig.radius,
        rig.radius * Math.cos(camberMagRad) + rig.width * 0.36 * Math.sin(camberMagRad),
        rig.radius * 0.94 * Math.cos(camberMagRad) + rig.width * 0.49 * Math.sin(camberMagRad)
      );
      const liftY = Math.max(0, maxReachY - rig.radius);
      rig.camberGroup.position.y = liftY;

      if (poseWheelsToFloor) {
        rig.steerGroup.position.y = rig.radius - carRootY;
        rig.steerGroup.rotation.y = 0;
      }

      // Compute minimum chassisGroup.y to preserve positive fender-liner clearance
      const tireTopY = rig.steerGroup.position.y + liftY + rig.radius;
      const linerTopBase = rig.isFront ? 0.360 : 0.390;
      const neededChassisY = tireTopY - linerTopBase + 0.008;
      minSafeChassisY = Math.max(minSafeChassisY, neededChassisY);
    }

    const chassisGroup = this.handles.proceduralBodyGroup.parent;
    const custom = this.handles.getCustomModelGroup();
    if (custom) {
      const cornerRigs = custom.userData?.wheelCornerRigs as CustomWheelCornerRig[] | undefined;
      const customMinY =
        typeof custom.userData?.groundMinY === 'number' && Number.isFinite(custom.userData.groundMinY)
          ? (custom.userData.groundMinY as number)
          : 0;
      const safeBodyOffset = THREE.MathUtils.clamp(rideHeightOffset, -0.028, MAX_RIDE_HEIGHT_OFFSET);
      if (chassisGroup && poseWheelsToFloor) {
        chassisGroup.rotation.set(0, 0, 0);
        chassisGroup.position.y = -carRootY - customMinY + safeBodyOffset;
      }
      if (Array.isArray(cornerRigs)) {
        for (const cr of cornerRigs) {
          const sideSign = cr.isLeft ? -1 : 1;
          cr.camberPivot.rotation.z = sideSign * camberMagRad;
          const maxReachY = Math.max(
            cr.radius,
            cr.radius * Math.cos(camberMagRad) + cr.width * 0.36 * Math.sin(camberMagRad),
            cr.radius * 0.94 * Math.cos(camberMagRad) + cr.width * 0.49 * Math.sin(camberMagRad)
          );
          const liftY = Math.max(0, maxReachY - cr.radius);
          cr.camberPivot.position.y = liftY;
          if (poseWheelsToFloor) {
            cr.steerPivot.rotation.y = 0;
            cr.steerPivot.position.y = cr.basePos.y - safeBodyOffset;
          }
        }
      }
      return;
    }

    if (chassisGroup && poseWheelsToFloor) {
      chassisGroup.rotation.set(0, 0, 0);
      chassisGroup.position.y = Math.max(rideHeightOffset, minSafeChassisY);
    } else if (chassisGroup) {
      chassisGroup.position.y = Math.max(chassisGroup.position.y, minSafeChassisY);
    }
  }

  private applyPaintAndFinish(paintColor: string, finish: PaintFinish): void {
    const { paintMat } = this.handles;
    paintMat.color.set(paintColor);

    if (finish === 'metallic') {
      paintMat.metalness = LOOK_SPEC.vehicleMaterials.paintMetalness;
      paintMat.roughness = LOOK_SPEC.vehicleMaterials.paintRoughness;
      paintMat.clearcoat = LOOK_SPEC.vehicleMaterials.paintClearcoat;
      paintMat.clearcoatRoughness = LOOK_SPEC.vehicleMaterials.paintClearcoatRoughness;
      paintMat.envMapIntensity = LOOK_SPEC.vehicleMaterials.paintEnvMapIntensity;
      paintMat.iridescence = 0;
      paintMat.sheen = 0;
    } else if (finish === 'matte') {
      paintMat.metalness = 0.35;
      paintMat.roughness = 0.56;
      paintMat.clearcoat = 0.08;
      paintMat.clearcoatRoughness = 0.45;
      paintMat.envMapIntensity = 0.95;
      paintMat.iridescence = 0;
      paintMat.sheen = 0;
    } else if (finish === 'satin') {
      paintMat.metalness = 0.62;
      paintMat.roughness = 0.34;
      paintMat.clearcoat = 0.45;
      paintMat.clearcoatRoughness = 0.22;
      paintMat.envMapIntensity = 1.15;
      paintMat.iridescence = 0;
      paintMat.sheen = 0.28;
      paintMat.sheenRoughness = 0.48;
      paintMat.sheenColor.set(paintColor).offsetHSL(0, -0.1, 0.15);
    } else {
      // Pearlescent color-shift via iridescence + complementary sheen
      paintMat.metalness = 0.80;
      paintMat.roughness = 0.14;
      paintMat.clearcoat = 1.0;
      paintMat.clearcoatRoughness = 0.03;
      paintMat.envMapIntensity = LOOK_SPEC.vehicleMaterials.paintEnvMapIntensity;
      paintMat.iridescence = 1.0;
      paintMat.iridescenceIOR = 1.42;
      paintMat.iridescenceThicknessRange = [180, 560];
      paintMat.sheen = 0.62;
      paintMat.sheenRoughness = 0.26;
      paintMat.sheenColor.set(paintColor).offsetHSL(0.16, 0.15, 0.14);
    }
    paintMat.needsUpdate = true;

    const custom = this.handles.getCustomModelGroup();
    if (custom) {
      custom.traverse((obj) => {
        const mesh = obj as THREE.Mesh;
        if (!mesh.isMesh) return;
        const mats = Array.isArray(mesh.material) ? mesh.material : [mesh.material];
        for (const m of mats) {
          if (!m) continue;
          if (/paint_player|paint_body/i.test(m.name) || /paint_body/i.test(mesh.name)) {
            const std = m as THREE.MeshStandardMaterial;
            std.color.copy(paintMat.color);
            std.metalness = paintMat.metalness;
            std.roughness = paintMat.roughness;
            std.envMapIntensity = paintMat.envMapIntensity;
            if ((std as THREE.MeshPhysicalMaterial).isMeshPhysicalMaterial) {
              const pm = std as THREE.MeshPhysicalMaterial;
              pm.clearcoat = paintMat.clearcoat;
              pm.clearcoatRoughness = paintMat.clearcoatRoughness;
              pm.iridescence = paintMat.iridescence;
              pm.iridescenceIOR = paintMat.iridescenceIOR;
              pm.iridescenceThicknessRange = paintMat.iridescenceThicknessRange;
              pm.sheen = paintMat.sheen;
              pm.sheenRoughness = paintMat.sheenRoughness;
              pm.sheenColor.copy(paintMat.sheenColor);
            }
            std.needsUpdate = true;
          } else if (/brake_caliper/i.test(m.name) || /caliper/i.test(mesh.name)) {
            (m as THREE.MeshStandardMaterial).color.copy(this.handles.caliperMat.color);
          }
        }
      });
    }
  }

  private applyUnderglow(enabled: boolean, colorHex: string, rideHeightOffset: number): void {
    this.underglowGroup.visible = enabled;
    if (!enabled) return;

    this.underglowPlaneMat.color.set(colorHex).multiplyScalar(0.82);
    this.underglowStripMat.color.set(colorHex);
    for (const light of this.underglowLights) {
      light.color.set(colorHex);
    }

    // Anchor ground projection plane 10mm above exact tire-contact plane so it never clips floor or floats
    const refRig = this.handles.wheelRigs[2] ?? this.handles.wheelRigs[0];
    const chassisY = this.handles.proceduralBodyGroup.parent?.position.y ?? rideHeightOffset;
    const procY = this.handles.proceduralBodyGroup.position.y;
    if (refRig) {
      const theta = Math.abs(refRig.camberGroup.rotation.z);
      const maxReachY = Math.max(
        refRig.radius,
        refRig.radius * Math.cos(theta) + refRig.width * 0.36 * Math.sin(theta),
        refRig.radius * 0.94 * Math.cos(theta) + refRig.width * 0.49 * Math.sin(theta)
      );
      const floorInRootY = refRig.steerGroup.position.y + refRig.camberGroup.position.y - maxReachY;
      this.underglowPlane.position.y = floorInRootY - chassisY - procY + 0.010;
    } else {
      this.underglowPlane.position.y = -0.108 - chassisY;
    }
  }

  public dispose(): void {
    if (this.disposed) return;
    this.disposed = true;

    this.handles.factoryWingGroup.visible = true;
    for (const ws of this.wheelSets) {
      ws.rig.defaultRimGroup.visible = true;
      ws.rig.camberGroup.rotation.z = 0;
      ws.rig.camberGroup.position.y = 0;
      ws.fiveSpoke.removeFromParent();
      ws.turbofan.removeFromParent();
      ws.deepDish.removeFromParent();
    }

    this.gt3WidebodyGroup.removeFromParent();
    this.streetAeroGroup.removeFromParent();
    this.swanNeckWingGroup.removeFromParent();
    this.ducktailGroup.removeFromParent();
    this.carbonHoodMesh.removeFromParent();
    this.underglowGroup.removeFromParent();

    for (const g of this.disposables.geos) g.dispose();
    for (const m of this.disposables.mats) m.dispose();
    for (const t of this.disposables.texs) t.dispose();

    this.disposables.geos.length = 0;
    this.disposables.mats.length = 0;
    this.disposables.texs.length = 0;
  }
}
