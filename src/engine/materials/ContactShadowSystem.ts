import * as THREE from 'three';
import {
  normalizeMaterialTextureSpaces,
  VEHICLE_AXIS_GROUND_RULE,
} from '../../core/PerfAndLookSpec';
import type { WheelTelemetry } from '../../types/sim';

export interface ContactShadowOptions {
  /** World-space quad width in meters (default: 3.15 for supercar). */
  width?: number;
  /** World-space quad length in meters (default: 5.65 for supercar). */
  length?: number;
  /** Base shadow darkness opacity 0..1 (default: 0.82). */
  opacity?: number;
  /** Vertical clearance above asphalt in meters to avoid Z-fighting (default: 0.008). */
  groundYOffset?: number;
  /** Enables additive rear taillight, front headlight spill & brake-rotor inner barrel glows. */
  includeGroundBounce?: boolean;
  /** Enables inner wheel-barrel & caliper pocket rotor heat glow (defaults to includeGroundBounce). */
  includeBarrelGlows?: boolean;
  /** Optional subtle PointLight for rear brake ground bounce (default: false to minimize shader lights). */
  enablePointLights?: boolean;
}

export interface ContactShadowUpdateParams {
  /** Braking input 0..1. */
  brake?: number;
  /** Headlights active flag. */
  headlightsOn?: boolean;
  /** Scene night factor 0..1 (0 = bright noon, 1 = midnight). */
  nightFactor?: number;
  /** Road surface wetness 0..1 (amplifies ground bounce sheen). */
  wetness?: number;
  /** Whether the vehicle is currently inside an illuminated tunnel. */
  inTunnel?: boolean;
  /** Local Y position of the asphalt contact plane relative to parent group (default: 0). */
  groundLocalY?: number;
  /** Optional live 4-wheel telemetry for suspension-grounded height, steer & >340C brake glow. */
  wheels?: ReadonlyArray<Pick<WheelTelemetry, 'brakeTempC' | 'hubOffsetY' | 'steerAngleRad' | 'grounded'>>;
  /** Extra scalar multiplier for contact shadow opacity (e.g. airborne fade). */
  opacityScale?: number;
  /** Override front wheel radius if different from supercar default (0.345m). */
  frontWheelRadius?: number;
  /** Override rear wheel radius if different from supercar default (0.36m). */
  rearWheelRadius?: number;
}

export interface VehicleContactShadowHandle {
  readonly group: THREE.Group;
  readonly shadowMesh: THREE.Mesh;
  updateContactShadowAndBounce: (params: ContactShadowUpdateParams) => void;
  dispose: () => void;
}

interface SharedContactTextures {
  contactShadowTex: THREE.CanvasTexture;
  rearBounceTex: THREE.CanvasTexture;
  headlightSpillTex: THREE.CanvasTexture;
  barrelGlowTex: THREE.CanvasTexture;
}

let cachedTextures: SharedContactTextures | null = null;

function smoothstep(edge0: number, edge1: number, x: number): number {
  const t = THREE.MathUtils.clamp((x - edge0) / (edge1 - edge0), 0, 1);
  return t * t * (3 - 2 * t);
}

function buildContactShadowTexture(): THREE.CanvasTexture {
  const size = 512;
  const canvas = document.createElement('canvas');
  canvas.width = size;
  canvas.height = size;
  const ctx = canvas.getContext('2d')!;
  const img = ctx.createImageData(size, size);
  const data = img.data;

  // PlaneGeometry rotated -PI/2 around X:
  // u in [0, 1] -> -X (left) to +X (right)
  // canvas y=0 (v=1) -> -Z (front nose), canvas y=size (v=0) -> +Z (rear tail)
  const quadW = 3.15;
  const quadL = 5.65;
  const wc = VEHICLE_AXIS_GROUND_RULE.wheelCenters;
  const tirePatches: ReadonlyArray<{ cx: number; cy: number; rx: number; ry: number; weight: number }> = [
    // FL & FR tires (tight rubber contact patch matching VEHICLE_AXIS_GROUND_RULE)
    { cx: 0.5 + wc.fl[0] / quadW, cy: 0.5 + wc.fl[2] / quadL, rx: 0.048, ry: 0.056, weight: 1.0 },
    { cx: 0.5 + wc.fr[0] / quadW, cy: 0.5 + wc.fr[2] / quadL, rx: 0.048, ry: 0.056, weight: 1.0 },
    // RL & RR tires (wider rear tires)
    { cx: 0.5 + wc.rl[0] / quadW, cy: 0.5 + wc.rl[2] / quadL, rx: 0.056, ry: 0.062, weight: 1.0 },
    { cx: 0.5 + wc.rr[0] / quadW, cy: 0.5 + wc.rr[2] / quadL, rx: 0.056, ry: 0.062, weight: 1.0 },
  ];

  for (let y = 0; y < size; y++) {
    const cy = (y + 0.5) / size;
    const borderY = smoothstep(0.025, 0.13, cy) * smoothstep(0.975, 0.87, cy);

    for (let x = 0; x < size; x++) {
      const cx = (x + 0.5) / size;
      const borderX = smoothstep(0.03, 0.15, cx) * smoothstep(0.97, 0.85, cx);
      const quadFeather = borderX * borderY;

      // 1. Tight underbody chassis sill AO core (dense beneath side skirts/splitter/diffuser, crisp sill edge)
      const dxBody = (cx - 0.5) / 0.308;
      const dyBody = (cy - 0.5) / 0.396;
      const bodySuperEllipse = Math.pow(Math.abs(dxBody), 4.2) + Math.pow(Math.abs(dyBody), 4.8);
      const underbodyCore = Math.exp(-bodySuperEllipse * 1.85) * 0.91;

      // Restrained soft ambient occlusion halo outside sill & under-bumper skirts
      const dxHalo = (cx - 0.5) / 0.36;
      const dyHalo = (cy - 0.5) / 0.43;
      const haloDistSq = dxHalo * dxHalo + dyHalo * dyHalo;
      const ambientHalo = Math.exp(-haloDistSq * 2.6) * 0.32;

      // 2. Four tight dark tire contact patches + subtle wheel-arch pocket bleed
      let tireOcclusion = 0;
      for (let t = 0; t < tirePatches.length; t++) {
        const tp = tirePatches[t];
        const tx = (cx - tp.cx) / tp.rx;
        const ty = (cy - tp.cy) / tp.ry;
        const d2 = tx * tx + ty * ty;
        // Crisp dark contact footprint directly beneath rubber patch + softer shoulder bleed
        const contactCore = Math.exp(-Math.pow(d2, 1.3) * 2.75) * tp.weight;
        const archBleed = Math.exp(-d2 * 0.92) * 0.34;
        tireOcclusion = Math.max(tireOcclusion, Math.min(1, contactCore + archBleed));
      }

      // Combine cleanly with zero rectangular border clipping
      const rawAlpha = 1 - (1 - Math.max(underbodyCore, ambientHalo)) * (1 - tireOcclusion * 0.96);
      const alpha = THREE.MathUtils.clamp(rawAlpha * quadFeather, 0, 1);

      const idx = (y * size + x) * 4;
      data[idx] = 6;
      data[idx + 1] = 8;
      data[idx + 2] = 12;
      data[idx + 3] = Math.round(alpha * 255);
    }
  }

  ctx.putImageData(img, 0, 0);
  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.wrapS = THREE.ClampToEdgeWrapping;
  tex.wrapT = THREE.ClampToEdgeWrapping;
  tex.minFilter = THREE.LinearMipmapLinearFilter;
  tex.magFilter = THREE.LinearFilter;
  tex.needsUpdate = true;
  return tex;
}

function buildRearBounceTexture(): THREE.CanvasTexture {
  const size = 256;
  const canvas = document.createElement('canvas');
  canvas.width = size;
  canvas.height = size;
  const ctx = canvas.getContext('2d')!;
  const img = ctx.createImageData(size, size);
  const data = img.data;

  // Twin crimson taillight bounce lobes + soft center diffuser glow
  // Canvas top (y=0) is near rear bumper (-Z of this quad), y=size extends backward (+Z)
  for (let y = 0; y < size; y++) {
    const cy = (y + 0.5) / size;
    const edgeY = smoothstep(0.02, 0.16, cy) * smoothstep(0.98, 0.65, cy);
    for (let x = 0; x < size; x++) {
      const cx = (x + 0.5) / size;
      const edgeX = smoothstep(0.03, 0.18, cx) * smoothstep(0.97, 0.82, cx);

      const leftLobe = Math.exp(
        -(Math.pow((cx - 0.27) / 0.17, 2) + Math.pow((cy - 0.34) / 0.24, 2)) * 2.2
      );
      const rightLobe = Math.exp(
        -(Math.pow((cx - 0.73) / 0.17, 2) + Math.pow((cy - 0.34) / 0.24, 2)) * 2.2
      );
      const centerBar = Math.exp(
        -(Math.pow((cx - 0.5) / 0.28, 2) + Math.pow((cy - 0.28) / 0.2, 2)) * 2.4
      );
      const trailWash = Math.exp(
        -(Math.pow((cx - 0.5) / 0.34, 2) + Math.pow((cy - 0.52) / 0.32, 2)) * 2.0
      );

      const intensity = THREE.MathUtils.clamp(
        (leftLobe * 0.95 + rightLobe * 0.95 + centerBar * 0.52 + trailWash * 0.35) * edgeX * edgeY,
        0,
        1
      );

      const idx = (y * size + x) * 4;
      data[idx] = 255;
      data[idx + 1] = Math.round(32 + intensity * 34);
      data[idx + 2] = Math.round(28 + intensity * 18);
      data[idx + 3] = Math.round(intensity * 255);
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

function buildHeadlightSpillTexture(): THREE.CanvasTexture {
  const size = 256;
  const canvas = document.createElement('canvas');
  canvas.width = size;
  canvas.height = size;
  const ctx = canvas.getContext('2d')!;
  const img = ctx.createImageData(size, size);
  const data = img.data;

  // Canvas bottom (cy -> 1.0) sits at front splitter (-Z start); top (cy -> 0.0) extends far ahead (-Z)
  for (let y = 0; y < size; y++) {
    const cy = (y + 0.5) / size;
    // Distance forward from nose (0 at splitter, 1 at far end)
    const forwardDist = 1 - cy;
    const edgeY = smoothstep(0.015, 0.12, forwardDist) * smoothstep(0.99, 0.32, forwardDist);
    // Beam expands laterally as it projects further ahead
    const beamSpread = 0.08 + forwardDist * 0.22;
    const beamCenterOffset = 0.115 + forwardDist * 0.095;

    for (let x = 0; x < size; x++) {
      const cx = (x + 0.5) / size;
      const edgeX = smoothstep(0.02, 0.15, cx) * smoothstep(0.98, 0.85, cx);

      const lBeam = Math.exp(-Math.pow((cx - (0.5 - beamCenterOffset)) / beamSpread, 2) * 2.1);
      const rBeam = Math.exp(-Math.pow((cx - (0.5 + beamCenterOffset)) / beamSpread, 2) * 2.1);
      const nearHotspot =
        Math.exp(-Math.pow((cx - 0.5) / 0.24, 2) * 1.8) * Math.exp(-Math.pow((forwardDist - 0.22) / 0.22, 2));

      const axialDecay = Math.pow(Math.max(0, 1 - forwardDist * 0.82), 1.35);
      const intensity = THREE.MathUtils.clamp(
        ((lBeam + rBeam) * 0.82 * axialDecay + nearHotspot * 0.45) * edgeX * edgeY,
        0,
        1
      );

      const idx = (y * size + x) * 4;
      data[idx] = 228;
      data[idx + 1] = 242;
      data[idx + 2] = 255;
      data[idx + 3] = Math.round(intensity * 255);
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

function buildBarrelGlowTexture(): THREE.CanvasTexture {
  const size = 128;
  const canvas = document.createElement('canvas');
  canvas.width = size;
  canvas.height = size;
  const ctx = canvas.getContext('2d')!;
  const img = ctx.createImageData(size, size);
  const data = img.data;

  // Annular ring matching heated brake rotor + caliper bounce inside wheel barrel
  for (let y = 0; y < size; y++) {
    const dy = ((y + 0.5) / size) * 2 - 1;
    for (let x = 0; x < size; x++) {
      const dx = ((x + 0.5) / size) * 2 - 1;
      const r = Math.hypot(dx, dy);
      const ring = Math.exp(-Math.pow((r - 0.54) / 0.22, 2) * 2.4);
      const outerFade = smoothstep(0.98, 0.62, r);
      const innerBellMask = smoothstep(0.18, 0.42, r);
      const intensity = THREE.MathUtils.clamp(ring * outerFade * (0.35 + 0.65 * innerBellMask), 0, 1);

      const idx = (y * size + x) * 4;
      data[idx] = 255;
      data[idx + 1] = Math.round(92 + intensity * 85);
      data[idx + 2] = Math.round(16 + intensity * 28);
      data[idx + 3] = Math.round(intensity * 255);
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

function getSharedTextures(): SharedContactTextures {
  if (!cachedTextures) {
    cachedTextures = {
      contactShadowTex: buildContactShadowTexture(),
      rearBounceTex: buildRearBounceTexture(),
      headlightSpillTex: buildHeadlightSpillTexture(),
      barrelGlowTex: buildBarrelGlowTexture(),
    };
  }
  return cachedTextures;
}

/**
 * Returns the cached procedural vehicle underbody AO + 4-tire contact shadow texture.
 */
export function getSharedContactShadowTexture(): THREE.CanvasTexture {
  return getSharedTextures().contactShadowTex;
}

/**
 * Releases cached shared procedural contact-shadow textures (typically only on full app teardown).
 */
export function disposeSharedContactShadowResources(): void {
  if (!cachedTextures) return;
  cachedTextures.contactShadowTex.dispose();
  cachedTextures.rearBounceTex.dispose();
  cachedTextures.headlightSpillTex.dispose();
  cachedTextures.barrelGlowTex.dispose();
  cachedTextures = null;
}

const WHEEL_LOCAL_ANCHORS: ReadonlyArray<{ x: number; z: number; isFront: boolean; isLeft: boolean }> = [
  { x: VEHICLE_AXIS_GROUND_RULE.wheelCenters.fl[0], z: VEHICLE_AXIS_GROUND_RULE.wheelCenters.fl[2], isFront: true, isLeft: true },
  { x: VEHICLE_AXIS_GROUND_RULE.wheelCenters.fr[0], z: VEHICLE_AXIS_GROUND_RULE.wheelCenters.fr[2], isFront: true, isLeft: false },
  { x: VEHICLE_AXIS_GROUND_RULE.wheelCenters.rl[0], z: VEHICLE_AXIS_GROUND_RULE.wheelCenters.rl[2], isFront: false, isLeft: true },
  { x: VEHICLE_AXIS_GROUND_RULE.wheelCenters.rr[0], z: VEHICLE_AXIS_GROUND_RULE.wheelCenters.rr[2], isFront: false, isLeft: false },
];

/**
 * Creates a grounded contact-shadow quad (~6 mm above asphalt, polygon-offset) and,
 * when `includeGroundBounce` is true, additive rear taillight ground bounce,
 * front headlight ground spill, and >340C brake-rotor inner wheel-barrel glows.
 */
export function createVehicleContactShadowGroup(
  options: ContactShadowOptions = {}
): VehicleContactShadowHandle {
  const width = options.width ?? 3.15;
  const length = options.length ?? 5.65;
  const baseOpacity = options.opacity ?? 0.90;
  const groundYOffset = options.groundYOffset ?? 0.006;
  const includeGroundBounce = options.includeGroundBounce ?? false;
  const includeBarrelGlows = options.includeBarrelGlows ?? includeGroundBounce;
  const enablePointLights = options.enablePointLights ?? false;

  const textures = getSharedTextures();
  const group = new THREE.Group();
  group.name = 'vehicleContactShadowGroup';

  const geometries: THREE.BufferGeometry[] = [];
  const materials: THREE.Material[] = [];

  // 1. Grounded contact shadow quad (6 mm above asphalt, zero Z-fighting)
  const shadowGeo = new THREE.PlaneGeometry(width, length);
  shadowGeo.rotateX(-Math.PI / 2);
  geometries.push(shadowGeo);

  const shadowMat = new THREE.MeshBasicMaterial({
    map: textures.contactShadowTex,
    transparent: true,
    opacity: baseOpacity,
    depthWrite: false,
    polygonOffset: true,
    polygonOffsetFactor: -3,
    polygonOffsetUnits: -3,
  });
  normalizeMaterialTextureSpaces(shadowMat);
  materials.push(shadowMat);

  const shadowMesh = new THREE.Mesh(shadowGeo, shadowMat);
  shadowMesh.position.y = groundYOffset;
  shadowMesh.renderOrder = 1;
  shadowMesh.castShadow = false;
  shadowMesh.receiveShadow = false;
  group.add(shadowMesh);

  // 2. Optional additive ground bounce projections & brake-rotor wheel-barrel glows
  let rearBounceMesh: THREE.Mesh | null = null;
  let rearBounceMat: THREE.MeshBasicMaterial | null = null;
  let headlightSpillMesh: THREE.Mesh | null = null;
  let headlightSpillMat: THREE.MeshBasicMaterial | null = null;
  let rearPointLight: THREE.PointLight | null = null;

  interface BarrelGlowEntry {
    anchorX: number;
    anchorZ: number;
    isFront: boolean;
    barrelMesh: THREE.Mesh;
    barrelMat: THREE.MeshBasicMaterial;
    groundPatchMesh: THREE.Mesh;
    groundPatchMat: THREE.MeshBasicMaterial;
  }
  const barrelGlows: BarrelGlowEntry[] = [];

  if (includeGroundBounce) {
    // Rear crimson taillight & brake bounce plane behind rear diffuser
    const rearGeo = new THREE.PlaneGeometry(3.1, 2.35);
    rearGeo.rotateX(-Math.PI / 2);
    geometries.push(rearGeo);

    rearBounceMat = new THREE.MeshBasicMaterial({
      map: textures.rearBounceTex,
      color: new THREE.Color(1.0, 0.14, 0.12),
      transparent: true,
      opacity: 0,
      blending: THREE.AdditiveBlending,
      depthWrite: false,
      polygonOffset: true,
      polygonOffsetFactor: -4,
      polygonOffsetUnits: -4,
      toneMapped: false,
    });
    materials.push(rearBounceMat);

    rearBounceMesh = new THREE.Mesh(rearGeo, rearBounceMat);
    rearBounceMesh.position.set(0, groundYOffset + 0.002, length * 0.36 + 0.72);
    rearBounceMesh.visible = false;
    rearBounceMesh.renderOrder = 2;
    group.add(rearBounceMesh);

    // Front headlight ground spill plane stretching ahead of splitter
    const hlGeo = new THREE.PlaneGeometry(6.8, 12.6);
    hlGeo.rotateX(-Math.PI / 2);
    geometries.push(hlGeo);

    headlightSpillMat = new THREE.MeshBasicMaterial({
      map: textures.headlightSpillTex,
      color: new THREE.Color(0.92, 0.96, 1.0),
      transparent: true,
      opacity: 0,
      blending: THREE.AdditiveBlending,
      depthWrite: false,
      polygonOffset: true,
      polygonOffsetFactor: -4,
      polygonOffsetUnits: -4,
      toneMapped: false,
    });
    materials.push(headlightSpillMat);

    headlightSpillMesh = new THREE.Mesh(hlGeo, headlightSpillMat);
    headlightSpillMesh.position.set(0, groundYOffset + 0.002, -length * 0.38 - 5.9);
    headlightSpillMesh.visible = false;
    headlightSpillMesh.renderOrder = 2;
    group.add(headlightSpillMesh);

    if (enablePointLights) {
      rearPointLight = new THREE.PointLight(0xff1e27, 0, 5.2, 2.0);
      rearPointLight.position.set(0, groundYOffset + 0.34, length * 0.42);
      group.add(rearPointLight);
    }
  }

  if (includeBarrelGlows) {
    const barrelGeo = new THREE.PlaneGeometry(0.46, 0.46);
    barrelGeo.rotateY(Math.PI / 2);
    const groundPatchGeo = new THREE.PlaneGeometry(0.92, 0.92);
    groundPatchGeo.rotateX(-Math.PI / 2);
    geometries.push(barrelGeo, groundPatchGeo);

    for (const anchor of WHEEL_LOCAL_ANCHORS) {
      const barrelMat = new THREE.MeshBasicMaterial({
        map: textures.barrelGlowTex,
        color: new THREE.Color(1.0, 0.32, 0.04),
        transparent: true,
        opacity: 0,
        blending: THREE.AdditiveBlending,
        depthWrite: false,
        side: THREE.DoubleSide,
        toneMapped: false,
      });
      const groundPatchMat = new THREE.MeshBasicMaterial({
        map: textures.barrelGlowTex,
        color: new THREE.Color(1.0, 0.3, 0.04),
        transparent: true,
        opacity: 0,
        blending: THREE.AdditiveBlending,
        depthWrite: false,
        polygonOffset: true,
        polygonOffsetFactor: -4,
        polygonOffsetUnits: -4,
        toneMapped: false,
      });
      materials.push(barrelMat, groundPatchMat);

      const barrelMesh = new THREE.Mesh(barrelGeo, barrelMat);
      barrelMesh.position.set(anchor.x, groundYOffset + 0.34, anchor.z);
      barrelMesh.visible = false;
      barrelMesh.renderOrder = 3;

      const groundPatchMesh = new THREE.Mesh(groundPatchGeo, groundPatchMat);
      groundPatchMesh.position.set(anchor.x * 1.08, groundYOffset + 0.003, anchor.z);
      groundPatchMesh.visible = false;
      groundPatchMesh.renderOrder = 2;

      group.add(barrelMesh, groundPatchMesh);
      barrelGlows.push({
        anchorX: anchor.x,
        anchorZ: anchor.z,
        isFront: anchor.isFront,
        barrelMesh,
        barrelMat,
        groundPatchMesh,
        groundPatchMat,
      });
    }
  }

  const tmpColor = new THREE.Color();

  const updateContactShadowAndBounce = (params: ContactShadowUpdateParams): void => {
    const frontR = params.frontWheelRadius ?? VEHICLE_AXIS_GROUND_RULE.frontWheelRadiusM;
    const rearR = params.rearWheelRadius ?? VEHICLE_AXIS_GROUND_RULE.rearWheelRadiusM;
    const brake = THREE.MathUtils.clamp(params.brake ?? 0, 0, 1);
    const night = THREE.MathUtils.clamp(params.nightFactor ?? 0, 0, 1);
    const wetness = THREE.MathUtils.clamp(params.wetness ?? 0, 0, 1);
    const headlightsOn = Boolean(params.headlightsOn);
    const inTunnel = Boolean(params.inTunnel);
    const opacityScale = THREE.MathUtils.clamp(params.opacityScale ?? 1, 0, 1.5);

    // Derive exact road plane local Y from grounded tire bottoms if wheels are provided
    let resolvedGroundY = params.groundLocalY;
    let groundedCount = 0;
    if (resolvedGroundY === undefined && params.wheels && params.wheels.length >= 4) {
      let sumY = 0;
      for (let i = 0; i < 4; i++) {
        const w = params.wheels[i];
        const r = i < 2 ? frontR : rearR;
        if (w.grounded) {
          sumY += w.hubOffsetY - r;
          groundedCount++;
        }
      }
      if (groundedCount > 0) {
        resolvedGroundY = sumY / groundedCount;
      } else {
        resolvedGroundY = params.wheels[0].hubOffsetY - frontR;
      }
    }
    const baseGroundY = (resolvedGroundY ?? 0) + groundYOffset;

    const airAtten =
      params.wheels && params.wheels.length >= 4
        ? groundedCount === 0
          ? 0.28
          : 0.45 + 0.55 * (groundedCount / 4)
        : 1.0;

    shadowMesh.position.y = baseGroundY;
    shadowMat.opacity = THREE.MathUtils.clamp(
      baseOpacity * opacityScale * airAtten * (1 - night * 0.12),
      0,
      0.95
    );

    const envBoost = 0.55 + Math.max(night, inTunnel ? 0.78 : 0) * 0.85 + wetness * 0.55;

    if (rearBounceMesh && rearBounceMat) {
      const isBraking = brake > 0.05;
      const rearStrength = isBraking
        ? (0.48 + brake * 0.42) * envBoost
        : headlightsOn
          ? 0.18 * envBoost
          : 0;
      const clampedRear = THREE.MathUtils.clamp(rearStrength, 0, 0.95);
      rearBounceMesh.visible = clampedRear > 0.01;
      if (rearBounceMesh.visible) {
        rearBounceMesh.position.y = baseGroundY + 0.002;
        rearBounceMat.opacity = clampedRear;
        const lum = isBraking ? 1.15 + night * 0.45 : 0.7;
        rearBounceMat.color.setRGB(lum, isBraking ? 0.14 : 0.05, isBraking ? 0.1 : 0.04);
      }
      if (rearPointLight) {
        rearPointLight.position.y = baseGroundY + 0.34;
        rearPointLight.intensity = isBraking ? 2.2 * (0.6 + wetness * 0.5) : headlightsOn ? 0.35 : 0;
      }
    }

    if (headlightSpillMesh && headlightSpillMat) {
      const spillStrength = headlightsOn
        ? THREE.MathUtils.clamp(
            0.08 + Math.max(night, inTunnel ? 0.78 : 0) * 0.18 + wetness * 0.10,
            0,
            0.34
          )
        : 0;
      headlightSpillMesh.visible = spillStrength > 0.01;
      if (headlightSpillMesh.visible) {
        headlightSpillMesh.position.y = baseGroundY + 0.002;
        headlightSpillMat.opacity = spillStrength;
      }
    }

    for (let i = 0; i < barrelGlows.length; i++) {
      const entry = barrelGlows[i];
      const w = params.wheels?.[i];
      const tempC = w?.brakeTempC ?? 65;
      const heatNorm = THREE.MathUtils.clamp((tempC - 340) / 520, 0, 1);

      if (heatNorm <= 0.015) {
        entry.barrelMesh.visible = false;
        entry.groundPatchMesh.visible = false;
        continue;
      }

      const glowIntensity = heatNorm * heatNorm;
      tmpColor.setHSL(
        THREE.MathUtils.lerp(0.018, 0.082, heatNorm),
        1.0,
        THREE.MathUtils.lerp(0.42, 0.62, heatNorm)
      );

      entry.barrelMesh.visible = true;
      entry.barrelMesh.position.y = w ? w.hubOffsetY : baseGroundY + (entry.isFront ? frontR : rearR);
      entry.barrelMesh.rotation.y = Math.PI / 2 - (w?.steerAngleRad ?? 0);
      entry.barrelMat.color.copy(tmpColor).multiplyScalar(1.35);
      entry.barrelMat.opacity = THREE.MathUtils.clamp(glowIntensity * (0.55 + night * 0.35), 0, 0.92);

      entry.groundPatchMesh.visible = true;
      entry.groundPatchMesh.position.y = baseGroundY + 0.003;
      entry.groundPatchMat.color.copy(tmpColor);
      entry.groundPatchMat.opacity = THREE.MathUtils.clamp(
        glowIntensity * (0.26 + night * 0.28 + wetness * 0.25),
        0,
        0.72
      );
    }
  };

  const dispose = (): void => {
    group.removeFromParent();
    for (const geo of geometries) geo.dispose();
    for (const mat of materials) mat.dispose();
    geometries.length = 0;
    materials.length = 0;
  };

  return {
    group,
    shadowMesh,
    updateContactShadowAndBounce,
    dispose,
  };
}

/**
 * Convenience function wrapper to update a contact shadow & ground bounce handle.
 */
export function updateContactShadowAndBounce(
  handle: VehicleContactShadowHandle,
  params: ContactShadowUpdateParams
): void {
  handle.updateContactShadowAndBounce(params);
}
