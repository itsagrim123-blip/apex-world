import * as THREE from 'three';
import {
  LOOK_SPEC,
  normalizeMaterialTextureSpaces,
  VEHICLE_AXIS_GROUND_RULE,
} from '../core/PerfAndLookSpec';
import {
  enforceWheelSuspensionBounds,
  fixPlayerCarMesh,
  type CarMeshFixReport,
  type WheelSuspensionBoundsResult,
} from '../engine/car/CarMeshFixer';
import { RendererOptimizer } from '../engine/RendererOptimizer';
import type { ProceduralTextureSet } from '../engine/ProceduralTextures';
import {
  applyPaintFlakeAndRainShader,
  type PaintFlakeAndRainHandle,
} from '../shaders/CarSurfaceShader';
import {
  createHeadlightConeGeometry,
  createHeadlightConeMaterial,
} from '../shaders/HeadlightConeShader';
import type { PaintFinish, TuningConfig, WheelTelemetry } from '../types/sim';

export interface SupercarWheelRigHandle {
  steerGroup: THREE.Group;
  camberGroup: THREE.Group;
  spinGroup: THREE.Group;
  defaultRimGroup: THREE.Group;
  rimMat: THREE.MeshStandardMaterial;
  lipMat: THREE.MeshStandardMaterial;
  isFront: boolean;
  isLeft: boolean;
  radius: number;
  width: number;
  baseX: number;
  baseZ: number;
}

export interface SupercarCustomizationHandles {
  proceduralBodyGroup: THREE.Group;
  factoryWingGroup: THREE.Group;
  wingPivot: THREE.Group;
  paintMat: THREE.MeshPhysicalMaterial;
  carbonMat: THREE.MeshPhysicalMaterial;
  glassMat: THREE.MeshPhysicalMaterial;
  caliperMat: THREE.MeshStandardMaterial;
  wheelRigs: SupercarWheelRigHandle[];
  getCustomModelGroup: () => THREE.Group | null;
}

export interface SupercarVisuals {
  root: THREE.Group;
  chassisGroup: THREE.Group;
  cockpitAnchorLocal: THREE.Vector3;
  hoodAnchorLocal: THREE.Vector3;
  exhaustPositionsLocal: [THREE.Vector3, THREE.Vector3];
  customizationHandles: SupercarCustomizationHandles;
  updateFromSim: (params: {
    dt: number;
    time: number;
    wheels: [WheelTelemetry, WheelTelemetry, WheelTelemetry, WheelTelemetry];
    pitchRad: number;
    rollRad: number;
    activeWingAngleRad: number;
    steering: number;
    brake: number;
    gear: number;
    rpm: number;
    maxRpm: number;
    speedKmh: number;
    turboPsi: number;
    nitrousActive: boolean;
    backfirePulse: number;
    headlightsOn: boolean;
    nightFactor: number;
    tuning: TuningConfig;
    rainFactor?: number;
    inTunnel?: boolean;
    hazardsBlinkOn?: boolean;
  }) => void;
  setCustomModel: (model: THREE.Group | null) => void;
  dispose: () => void;
}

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

const CONTROL_STATIONS: BodyStation[] = [
  { z: -2.26, halfW: 0.68, bottomY: 0.135, beltY: 0.23, crownY: 0.26, hoodIndent: 0.0, sidePinch: 0.0, cabinHalfW: 0.0, roofY: 0.26 },
  { z: -2.06, halfW: 0.89, bottomY: 0.14, beltY: 0.34, crownY: 0.42, hoodIndent: 0.025, sidePinch: 0.0, cabinHalfW: 0.0, roofY: 0.42 },
  { z: -1.78, halfW: 0.99, bottomY: 0.15, beltY: 0.49, crownY: 0.59, hoodIndent: 0.055, sidePinch: 0.01, cabinHalfW: 0.0, roofY: 0.59 },
  { z: -1.36, halfW: 1.05, bottomY: 0.22, beltY: 0.64, crownY: 0.70, hoodIndent: 0.065, sidePinch: 0.0, cabinHalfW: 0.0, roofY: 0.70 }, // Front axle haunch
  { z: -0.94, halfW: 0.98, bottomY: 0.15, beltY: 0.66, crownY: 0.72, hoodIndent: 0.025, sidePinch: 0.03, cabinHalfW: 0.0, roofY: 0.72 }, // Windshield base (open cockpit)
  { z: -0.48, halfW: 0.93, bottomY: 0.145, beltY: 0.65, crownY: 0.68, hoodIndent: 0.0, sidePinch: 0.065, cabinHalfW: 0.0, roofY: 0.68 }, // Cockpit coke-bottle waist
  { z: 0.06, halfW: 0.94, bottomY: 0.145, beltY: 0.68, crownY: 0.70, hoodIndent: 0.0, sidePinch: 0.075, cabinHalfW: 0.0, roofY: 0.70 }, // Rear canopy bulkhead (open cockpit)
  { z: 0.48, halfW: 1.01, bottomY: 0.155, beltY: 0.74, crownY: 0.77, hoodIndent: 0.01, sidePinch: 0.055, cabinHalfW: 0.46, roofY: 0.96 }, // Intake & buttress shoulder
  { z: 0.96, halfW: 1.07, bottomY: 0.20, beltY: 0.80, crownY: 0.82, hoodIndent: 0.02, sidePinch: 0.015, cabinHalfW: 0.40, roofY: 0.86 }, // Rear haunch swell
  { z: 1.36, halfW: 1.09, bottomY: 0.25, beltY: 0.82, crownY: 0.84, hoodIndent: 0.02, sidePinch: 0.0, cabinHalfW: 0.0, roofY: 0.84 }, // Rear axle haunch
  { z: 1.84, halfW: 1.01, bottomY: 0.22, beltY: 0.77, crownY: 0.79, hoodIndent: 0.0, sidePinch: 0.0, cabinHalfW: 0.0, roofY: 0.79 },
  { z: 2.18, halfW: 0.92, bottomY: 0.28, beltY: 0.72, crownY: 0.74, hoodIndent: 0.0, sidePinch: 0.0, cabinHalfW: 0.0, roofY: 0.74 },
];

function smoothstepRange(edge0: number, edge1: number, x: number): number {
  const t = THREE.MathUtils.clamp((x - edge0) / (edge1 - edge0), 0, 1);
  return t * t * (3 - 2 * t);
}

function interpolateStation(z: number): BodyStation {
  if (z <= CONTROL_STATIONS[0].z) return CONTROL_STATIONS[0];
  const last = CONTROL_STATIONS[CONTROL_STATIONS.length - 1];
  if (z >= last.z) return last;

  let idx = 0;
  for (let i = 0; i < CONTROL_STATIONS.length - 1; i++) {
    if (z >= CONTROL_STATIONS[i].z && z <= CONTROL_STATIONS[i + 1].z) {
      idx = i;
      break;
    }
  }

  const a = CONTROL_STATIONS[idx];
  const b = CONTROL_STATIONS[idx + 1];
  const rawT = (z - a.z) / Math.max(0.0001, b.z - a.z);
  const t = rawT * rawT * (3 - 2 * rawT); // Smooth C1 Hermite transition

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

/**
 * Evaluates a point on the compound-curved supercar fuselage.
 * theta = 0 (bottom center), PI/2 (right belt), PI (top center), 3PI/2 (left belt).
 */
function evaluateBodyPoint(z: number, theta: number, out: THREE.Vector3): THREE.Vector3 {
  const st = interpolateStation(z);
  const sinT = Math.sin(theta);
  const cosT = Math.cos(theta);
  const absSin = Math.abs(sinT);

  // Base lateral width with sculpted fender haunches over front (-1.36) & rear (+1.34) axles
  const frontHaunch = Math.exp(-Math.pow((z + 1.36) / 0.38, 2));
  const rearHaunch = Math.exp(-Math.pow((z - 1.34) / 0.44, 2));
  const haunchFlare = (frontHaunch * 0.045 + rearHaunch * 0.06) * Math.pow(absSin, 1.4);

  let x = sinT * (st.halfW + haunchFlare);
  let y: number;

  if (cosT < 0) {
    // Lower fuselage (underbody -> rocker -> beltline)
    const f = -cosT;
    y = THREE.MathUtils.lerp(st.beltY, st.bottomY, Math.pow(f, 0.72));
    x *= 0.86 + 0.14 * (1 - f * f);
  } else {
    // Upper fuselage (beltline -> fender shoulder -> hood/deck crown)
    const f = cosT;
    y = THREE.MathUtils.lerp(st.beltY, st.crownY, Math.pow(f, 0.78));

    // Muscular fender crown swell along outer upper shoulders over wheels
    const shoulderMask = Math.sin(Math.min(1, absSin * 1.15) * Math.PI);
    y += (frontHaunch * 0.045 + rearHaunch * 0.05) * shoulderMask * Math.pow(f, 0.65);

    // Sculpted twin hood vent channels (z = -1.96 to -1.04) centered around |x| ~ 0.34
    if (z < -0.95 && z > -2.08 && st.hoodIndent > 0.001) {
      const ventLong = smoothstepRange(-2.06, -1.78, z) * (1 - smoothstepRange(-1.26, -0.98, z));
      const absX = Math.abs(x);
      const channelBell = Math.exp(-Math.pow((absX - 0.34) / 0.14, 2));
      y -= st.hoodIndent * 1.15 * channelBell * ventLong * Math.pow(f, 0.7);
    }

    // Center engine deck / rear cove slight sculpt
    if (z > 0.6 && f > 0.55) {
      y -= st.hoodIndent * ((f - 0.55) / 0.45);
    }

    // Smooth blend into rear buttresses aft of open cockpit
    if (st.cabinHalfW > 0.05 && Math.abs(x) < st.cabinHalfW + 0.18) {
      const cabBlend = Math.max(0, 1 - Math.abs(x) / (st.cabinHalfW + 0.15));
      y = Math.max(y, THREE.MathUtils.lerp(st.crownY, st.roofY, Math.pow(cabBlend, 1.3)));
    }
  }

  // Coke-bottle recessed door flank & side air-intake pocket (keep lower rocker sill solid onto side skirt!)
  if (st.sidePinch > 0.001 && absSin > 0.55 && cosT > -0.15) {
    const flankBell = Math.exp(-Math.pow((cosT - 0.22) / 0.32, 2));
    x -= Math.sign(x) * st.sidePinch * flankBell * Math.pow(absSin, 2.0);
  }

  // True circular wheel-arch cutouts around FL/FR (-1.36) and RL/RR (+1.34)
  const archRFront = 0.455;
  const archRRear = 0.475;
  const dzF = Math.abs(z + 1.36);
  const dzR = Math.abs(z - 1.34);
  let archCircle = 0;
  if (dzF < archRFront) {
    archCircle = Math.max(archCircle, Math.sqrt(Math.max(0, 1 - (dzF / archRFront) ** 2)));
  }
  if (dzR < archRRear) {
    archCircle = Math.max(archCircle, Math.sqrt(Math.max(0, 1 - (dzR / archRRear) ** 2)));
  }
  if (archCircle > 0 && Math.abs(x) > 0.62 && y < 0.62) {
    y = Math.max(y, 0.18 + archCircle * 0.42);
  }

  out.set(x, y, z);
  return out;
}

function createLoftedBodyGeometry(): THREE.BufferGeometry {
  // High-resolution Z stations densely placed around nose, wheel arches, intakes & tail
  const zStations: number[] = [];
  const addRange = (from: number, to: number, steps: number) => {
    for (let i = 0; i < steps; i++) {
      zStations.push(THREE.MathUtils.lerp(from, to, i / steps));
    }
  };
  addRange(-2.26, -1.85, 5);
  addRange(-1.85, -0.90, 9);
  addRange(-0.90, 0.20, 7);
  addRange(0.20, 0.90, 6);
  addRange(0.90, 1.85, 9);
  addRange(1.85, 2.18, 4);
  zStations.push(2.18);

  const ringSegments = 52;
  const positions: number[] = [];
  const uvs: number[] = [];
  const indices: number[] = [];
  const tmp = new THREE.Vector3();

  for (let s = 0; s < zStations.length; s++) {
    const z = zStations[s];
    const vCoord = s / (zStations.length - 1);
    for (let i = 0; i <= ringSegments; i++) {
      const t = i / ringSegments;
      const theta = t * Math.PI * 2;
      evaluateBodyPoint(z, theta, tmp);
      positions.push(tmp.x, tmp.y, tmp.z);
      uvs.push(t, vCoord);
    }
  }

  const stride = ringSegments + 1;
  for (let s = 0; s < zStations.length - 1; s++) {
    for (let i = 0; i < ringSegments; i++) {
      const a = s * stride + i;
      const b = a + stride;
      const c = b + 1;
      const d = a + 1;
      indices.push(a, b, d);
      indices.push(b, c, d);
    }
  }

  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
  geo.setAttribute('uv', new THREE.Float32BufferAttribute(uvs, 2));
  geo.setIndex(indices);
  geo.computeVertexNormals();
  return geo;
}

/**
 * Generates a crisp flush dark panel-gap seam ribbon hugging the exact lofted surface.
 */
function createSurfaceSeamStrip(
  samples: Array<{ z: number; theta: number }>,
  halfWidth = 0.005,
  normalLift = 0.003
): THREE.BufferGeometry {
  const pos: number[] = [];
  const idx: number[] = [];
  const p = new THREE.Vector3();
  const pNext = new THREE.Vector3();
  const pPrev = new THREE.Vector3();
  const pZPlus = new THREE.Vector3();
  const pZMinus = new THREE.Vector3();
  const pThPlus = new THREE.Vector3();
  const pThMinus = new THREE.Vector3();
  const tangent = new THREE.Vector3();
  const dZ = new THREE.Vector3();
  const dTh = new THREE.Vector3();
  const normal = new THREE.Vector3();
  const radialCheck = new THREE.Vector3();
  const sideDir = new THREE.Vector3();

  for (let i = 0; i < samples.length; i++) {
    const cur = samples[i];
    const nxt = samples[Math.min(samples.length - 1, i + 1)];
    const prv = samples[Math.max(0, i - 1)];

    evaluateBodyPoint(cur.z, cur.theta, p);
    evaluateBodyPoint(nxt.z, nxt.theta, pNext);
    evaluateBodyPoint(prv.z, prv.theta, pPrev);
    tangent.copy(pNext).sub(pPrev);
    if (tangent.lengthSq() < 1e-8) tangent.set(0, 0, 1);
    tangent.normalize();

    evaluateBodyPoint(cur.z + 0.02, cur.theta, pZPlus);
    evaluateBodyPoint(cur.z - 0.02, cur.theta, pZMinus);
    dZ.copy(pZPlus).sub(pZMinus);

    evaluateBodyPoint(cur.z, cur.theta + 0.03, pThPlus);
    evaluateBodyPoint(cur.z, cur.theta - 0.03, pThMinus);
    dTh.copy(pThPlus).sub(pThMinus);

    normal.crossVectors(dZ, dTh);
    if (normal.lengthSq() < 1e-8) normal.set(0, 1, 0);
    normal.normalize();
    radialCheck.set(p.x, p.y - 0.42, p.z * 0.25);
    if (normal.dot(radialCheck) < 0) normal.negate();

    sideDir.crossVectors(tangent, normal);
    if (sideDir.lengthSq() < 1e-8) sideDir.set(1, 0, 0);
    sideDir.normalize();

    const lifted = p.clone().addScaledVector(normal, normalLift);
    pos.push(
      lifted.x - sideDir.x * halfWidth,
      lifted.y - sideDir.y * halfWidth,
      lifted.z - sideDir.z * halfWidth,
      lifted.x + sideDir.x * halfWidth,
      lifted.y + sideDir.y * halfWidth,
      lifted.z + sideDir.z * halfWidth
    );
  }

  for (let i = 0; i < samples.length - 1; i++) {
    const a = i * 2;
    const b = a + 2;
    idx.push(a, b, a + 1, a + 1, b, b + 1);
  }

  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3));
  geo.setIndex(idx);
  geo.computeVertexNormals();
  return geo;
}

/**
 * Creates a contoured teardrop canopy glass dome spanning cowl to rear deck.
 */
function createTeardropCanopyGeometry(): THREE.BufferGeometry {
  const zSteps = 18;
  const uSteps = 20;
  const pos: number[] = [];
  const uvs: number[] = [];
  const idx: number[] = [];

  const zStart = -0.94;
  const zEnd = 0.92;

  for (let iz = 0; iz <= zSteps; iz++) {
    const v = iz / zSteps;
    const z = THREE.MathUtils.lerp(zStart, zEnd, v);
    // Teardrop crown height: rises rapidly from cowl, peaks near z=0.05, tapers cleanly aft
    const arch =
      v < 0.54
        ? Math.sin((v / 0.54) * (Math.PI * 0.5))
        : Math.cos(((v - 0.54) / 0.46) * (Math.PI * 0.5));
    const halfW = THREE.MathUtils.lerp(0.60, 0.36, Math.pow(v, 1.35)) * (0.9 + 0.14 * Math.sin(v * Math.PI));
    const baseEdgeY = THREE.MathUtils.lerp(0.69, 0.77, v);
    const topY = baseEdgeY + arch * 0.44;

    for (let iu = 0; iu <= uSteps; iu++) {
      const u = iu / uSteps;
      const angle = (u - 0.5) * Math.PI; // -PI/2 (left) -> 0 (center crown) -> +PI/2 (right)
      const x = Math.sin(angle) * halfW;
      const y = THREE.MathUtils.lerp(baseEdgeY, topY, Math.pow(Math.cos(angle), 0.78));
      pos.push(x, y, z);
      uvs.push(u, v);
    }
  }

  const stride = uSteps + 1;
  for (let iz = 0; iz < zSteps; iz++) {
    for (let iu = 0; iu < uSteps; iu++) {
      const a = iz * stride + iu;
      const b = a + stride;
      const c = b + 1;
      const d = a + 1;
      // Outward/upward normals (+Y on crown) so FrontSide renders exterior reflections & culls cockpit interior
      idx.push(a, b, d);
      idx.push(b, c, d);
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
 * Creates a sculpted fender wheel-arch flare lip hugging the wheel opening.
 */
function createWheelArchLipGeometry(
  sideSign: 1 | -1,
  zAxle: number,
  archCenterY: number,
  radius: number,
  lipWidth = 0.052
): THREE.BufferGeometry {
  const arcSegs = 26;
  const startA = -Math.PI * 0.05;
  const endA = Math.PI * 1.05;
  const pos: number[] = [];
  const idx: number[] = [];

  for (let i = 0; i <= arcSegs; i++) {
    const a = THREE.MathUtils.lerp(startA, endA, i / arcSegs);
    const cosA = Math.cos(a);
    const sinA = Math.sin(a);
    const rInner = radius;
    const rOuter = radius + lipWidth;
    // Follow the flared fender surface width smoothly from lower rocker up to fender crown
    const fenderX = THREE.MathUtils.lerp(0.955, 1.078, Math.pow(Math.max(0, sinA), 0.72));
    pos.push(
      sideSign * (fenderX - 0.025), archCenterY + sinA * rOuter, zAxle + cosA * rOuter,
      sideSign * (fenderX + 0.022), archCenterY + sinA * (rInner + lipWidth * 0.42), zAxle + cosA * (rInner + lipWidth * 0.42),
      sideSign * (fenderX - 0.045), archCenterY + sinA * rInner, zAxle + cosA * rInner
    );
  }

  for (let i = 0; i < arcSegs; i++) {
    const a = i * 3;
    const b = a + 3;
    if (sideSign > 0) {
      idx.push(a, a + 1, b, a + 1, b + 1, b);
      idx.push(a + 1, a + 2, b + 1, a + 2, b + 2, b + 1);
    } else {
      idx.push(a, b, a + 1, a + 1, b, b + 1);
      idx.push(a + 1, b + 1, a + 2, a + 2, b + 1, b + 2);
    }
  }

  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3));
  geo.setIndex(idx);
  geo.computeVertexNormals();
  return geo;
}

/**
 * Creates an arched multi-piston Brembo brake caliper wrapping around the rotor arc.
 */
function createBrakeCaliperGeometry(innerR: number, outerR: number, thickness: number): THREE.BufferGeometry {
  const shape = new THREE.Shape();
  const startA = -0.38;
  const endA = 0.38;
  const steps = 10;

  for (let i = 0; i <= steps; i++) {
    const a = THREE.MathUtils.lerp(startA, endA, i / steps);
    const px = Math.cos(a) * outerR;
    const py = Math.sin(a) * outerR;
    if (i === 0) shape.moveTo(px, py);
    else shape.lineTo(px, py);
  }
  for (let i = steps; i >= 0; i--) {
    const a = THREE.MathUtils.lerp(startA, endA, i / steps);
    shape.lineTo(Math.cos(a) * innerR, Math.sin(a) * innerR);
  }
  shape.closePath();

  const geo = new THREE.ExtrudeGeometry(shape, {
    depth: thickness,
    bevelEnabled: true,
    bevelThickness: 0.008,
    bevelSize: 0.006,
    bevelSegments: 2,
  });
  geo.translate(0, 0, -thickness * 0.5);
  // Rotate so shape X-Y plane becomes wheel Y-Z plane (extrude depth along X axle)
  geo.rotateY(Math.PI * 0.5);
  return geo;
}

function createWheelAssembly(
  isFront: boolean,
  isLeft: boolean,
  textures: ProceduralTextureSet,
  caliperMat: THREE.MeshStandardMaterial,
  disposables: { geos: THREE.BufferGeometry[]; mats: THREE.Material[] }
): {
  steerGroup: THREE.Group;
  camberGroup: THREE.Group;
  spinGroup: THREE.Group;
  defaultRimGroup: THREE.Group;
  rimMat: THREE.MeshStandardMaterial;
  lipMat: THREE.MeshStandardMaterial;
  rotorMat: THREE.MeshStandardMaterial;
  isFront: boolean;
  isLeft: boolean;
  radius: number;
  width: number;
} {
  const steerGroup = new THREE.Group();
  const camberGroup = new THREE.Group();
  const spinGroup = new THREE.Group();
  const defaultRimGroup = new THREE.Group();
  steerGroup.add(camberGroup);
  camberGroup.add(spinGroup);
  spinGroup.add(defaultRimGroup);

  const radius = isFront ? VEHICLE_AXIS_GROUND_RULE.frontWheelRadiusM : VEHICLE_AXIS_GROUND_RULE.rearWheelRadiusM;
  const width = isFront ? 0.265 : 0.315;
  const sideSign = isLeft ? -1 : 1;

  // Sculpted tire profile via LatheGeometry (axis Y -> rotate Z 90 deg to align with X axle)
  const profile: THREE.Vector2[] = [
    new THREE.Vector2(radius * 0.67, -width * 0.46),
    new THREE.Vector2(radius * 0.94, -width * 0.49),
    new THREE.Vector2(radius, -width * 0.36),
    new THREE.Vector2(radius, width * 0.36),
    new THREE.Vector2(radius * 0.94, width * 0.49),
    new THREE.Vector2(radius * 0.67, width * 0.46),
  ];
  const tireGeo = new THREE.LatheGeometry(profile, 36);
  tireGeo.rotateZ(Math.PI / 2);

  const tireMat = new THREE.MeshStandardMaterial({
    color: LOOK_SPEC.vehicleMaterials.tireRubberHex,
    roughness: LOOK_SPEC.vehicleMaterials.tireRoughness,
    metalness: 0.04,
    normalMap: textures.tireNormal,
    normalScale: new THREE.Vector2(0.85, 0.85),
  });
  normalizeMaterialTextureSpaces(tireMat);
  const tireMesh = new THREE.Mesh(tireGeo, tireMat);
  tireMesh.castShadow = true;
  tireMesh.receiveShadow = true;
  spinGroup.add(tireMesh);
  disposables.geos.push(tireGeo);
  disposables.mats.push(tireMat);

  // Deep-dish stepped forged rim barrel (via LatheGeometry for real outer dish lip!)
  const rimRadius = radius * 0.69;
  const outerLipX = sideSign * (width * 0.45);
  const dishStepX = sideSign * (width * 0.31);
  const innerRimX = -sideSign * (width * 0.42);
  const barrelProfile: THREE.Vector2[] = [
    new THREE.Vector2(rimRadius * 0.98, outerLipX),
    new THREE.Vector2(rimRadius, outerLipX - sideSign * 0.014),
    new THREE.Vector2(rimRadius * 0.94, outerLipX - sideSign * 0.022),
    new THREE.Vector2(rimRadius * 0.91, dishStepX),
    new THREE.Vector2(rimRadius * 0.89, innerRimX),
  ];
  // Ensure consistent Lathe winding regardless of sideSign
  if (sideSign < 0) barrelProfile.reverse();
  const barrelGeo = new THREE.LatheGeometry(barrelProfile, 36);
  barrelGeo.rotateZ(-Math.PI / 2);

  const rimMat = new THREE.MeshStandardMaterial({
    color: 0xc2c9d6,
    metalness: 0.94,
    roughness: 0.16,
    side: THREE.DoubleSide,
  });
  const lipMat = new THREE.MeshStandardMaterial({
    color: 0xe2e8f0,
    metalness: 0.98,
    roughness: 0.09,
    side: THREE.DoubleSide,
  });
  const barrel = new THREE.Mesh(barrelGeo, rimMat);
  spinGroup.add(barrel);

  // Bright machined deep-dish outer lip ring
  const lipRingGeo = new THREE.TorusGeometry(rimRadius * 0.955, 0.012, 10, 36);
  lipRingGeo.rotateY(Math.PI / 2);
  const lipRing = new THREE.Mesh(lipRingGeo, lipMat);
  lipRing.position.x = sideSign * (width * 0.435);
  spinGroup.add(lipRing);

  // Recessed concave center hub + center-lock anodized nut
  const hubX = sideSign * (width * 0.13);
  const hubGeo = new THREE.CylinderGeometry(0.072, 0.082, width * 0.34, 18);
  hubGeo.rotateZ(Math.PI / 2);
  const hub = new THREE.Mesh(hubGeo, rimMat);
  hub.position.x = hubX;
  spinGroup.add(hub);

  const lockGeo = new THREE.CylinderGeometry(0.036, 0.04, 0.036, 6);
  lockGeo.rotateZ(Math.PI / 2);
  const lockMat = new THREE.MeshStandardMaterial({
    color: 0xe11d48,
    metalness: 0.88,
    roughness: 0.22,
  });
  const lockNut = new THREE.Mesh(lockGeo, lockMat);
  lockNut.position.x = hubX + sideSign * 0.05;
  spinGroup.add(lockNut);

  // 10 Concave Y-Spokes angling strongly INWARD from outer rim dish (x ~ 0.39*w) to recessed center hub (x ~ 0.15*w)!
  const rStart = 0.058;
  const rEnd = rimRadius * 0.93;
  const rSpan = rEnd - rStart;
  const xInner = hubX + sideSign * 0.015;
  const xOuter = sideSign * (width * 0.39);
  const dxConcave = xOuter - xInner;
  const spokeLen = Math.hypot(rSpan, dxConcave);
  const concaveAngle = Math.atan2(dxConcave, rSpan);

  // Tapered forged spoke bar aligned radially along +Y, centered at mid-radius
  const spokeGeo = new THREE.BoxGeometry(0.022, spokeLen, 0.022);
  for (let s = 0; s < 5; s++) {
    const baseAngle = (s / 5) * Math.PI * 2;
    for (const branch of [-1, 1]) {
      const spokePivot = new THREE.Group();
      const midR = (rStart + rEnd) * 0.5;
      const midX = (xInner + xOuter) * 0.5;
      const angle = baseAngle + branch * 0.155;

      // Position pivot along wheel radial angle, then pitch inward toward center hub!
      spokePivot.rotation.x = angle;
      const spoke = new THREE.Mesh(spokeGeo, rimMat);
      spoke.position.set(midX, midR, branch * 0.016);
      // Tilt spoke inward toward hub along X and flare slightly into Y-split
      spoke.rotation.z = -concaveAngle;
      spoke.rotation.x = branch * 0.14;
      spokePivot.add(spoke);
      defaultRimGroup.add(spokePivot);
    }
  }
  RendererOptimizer.mergeStaticGroup(defaultRimGroup, (geo) => disposables.geos.push(geo));

  // Cross-drilled vented brake rotor (with dynamic emissive heat glow!)
  const rotorMat = new THREE.MeshStandardMaterial({
    map: textures.rotorAlbedo,
    normalMap: textures.rotorNormal,
    metalness: 0.9,
    roughness: 0.26,
    emissive: new THREE.Color('#ff3d00'),
    emissiveIntensity: 0,
  });
  normalizeMaterialTextureSpaces(rotorMat);
  const rotorGeo = new THREE.CylinderGeometry(rimRadius * 0.84, rimRadius * 0.84, 0.028, 32);
  rotorGeo.rotateZ(Math.PI / 2);
  const rotorMesh = new THREE.Mesh(rotorGeo, rotorMat);
  rotorMesh.position.x = sideSign * (width * 0.03);
  spinGroup.add(rotorMesh);

  // Rotor anodized center bell hat
  const hatGeo = new THREE.CylinderGeometry(rimRadius * 0.42, rimRadius * 0.44, 0.042, 20);
  hatGeo.rotateZ(Math.PI / 2);
  const hatMat = new THREE.MeshStandardMaterial({ color: 0x1e222a, metalness: 0.78, roughness: 0.35 });
  const hatMesh = new THREE.Mesh(hatGeo, hatMat);
  hatMesh.position.x = sideSign * (width * 0.04);
  spinGroup.add(hatMesh);

  // Detailed arched 6-piston brake caliper (attached to camberGroup so it tilts with camber without spinning!)
  const caliperGeo = createBrakeCaliperGeometry(rimRadius * 0.56, rimRadius * 0.92, 0.072);
  const caliper = new THREE.Mesh(caliperGeo, caliperMat);
  caliper.position.set(sideSign * (width * 0.045), 0, 0);
  caliper.rotation.x = isFront ? 0.25 : Math.PI - 0.25;
  camberGroup.add(caliper);

  disposables.geos.push(barrelGeo, lipRingGeo, hubGeo, lockGeo, spokeGeo, rotorGeo, hatGeo, caliperGeo);
  disposables.mats.push(rimMat, lipMat, lockMat, rotorMat, hatMat);

  return {
    steerGroup,
    camberGroup,
    spinGroup,
    defaultRimGroup,
    rimMat,
    lipMat,
    rotorMat,
    isFront,
    isLeft,
    radius,
    width,
  };
}

function createExhaustFlameMesh(): {
  mesh: THREE.Mesh;
  geometry: THREE.BufferGeometry;
  material: THREE.ShaderMaterial;
} {
  const geo = new THREE.ConeGeometry(0.065, 0.52, 12, 1, true);
  geo.translate(0, 0.26, 0);
  geo.rotateX(Math.PI / 2); // point along +Z (out rear exhaust)

  const material = new THREE.ShaderMaterial({
    transparent: true,
    depthWrite: false,
    blending: THREE.AdditiveBlending,
    side: THREE.DoubleSide,
    uniforms: {
      uTime: { value: 0 },
      uIntensity: { value: 0 },
      uNitrous: { value: 0 },
    },
    vertexShader: /* glsl */ `
      varying vec2 vUv;
      varying vec3 vViewNormal;
      varying vec3 vViewPos;
      uniform float uTime;
      uniform float uIntensity;
      void main() {
        vUv = uv;
        vec3 p = position;
        float flutter = sin(uTime * 62.0 + p.z * 28.0) * 0.014 * uv.y;
        p.x += flutter;
        p.y += cos(uTime * 51.0 + p.z * 24.0) * 0.011 * uv.y;
        p.z *= (0.45 + 0.85 * uIntensity);
        vec4 mvPos = modelViewMatrix * vec4(p, 1.0);
        vViewPos = mvPos.xyz;
        vViewNormal = normalize(normalMatrix * normal);
        gl_Position = projectionMatrix * mvPos;
      }
    `,
    fragmentShader: /* glsl */ `
      varying vec2 vUv;
      varying vec3 vViewNormal;
      varying vec3 vViewPos;
      uniform float uIntensity;
      uniform float uNitrous;
      void main() {
        vec3 viewDir = normalize(-vViewPos);
        float edgeFade = pow(clamp(abs(dot(normalize(vViewNormal), viewDir)), 0.0, 1.0), 1.75);
        float axialFade = smoothstep(0.0, 0.14, vUv.y) * pow(1.0 - vUv.y, 1.9);
        float core = pow(1.0 - vUv.y, 2.2) * edgeFade;
        vec3 fireCol = mix(vec3(1.0, 0.28, 0.04), vec3(1.0, 0.72, 0.3), core);
        vec3 nitroCol = mix(vec3(0.05, 0.42, 1.0), vec3(0.45, 0.85, 1.0), core);
        vec3 col = mix(fireCol, nitroCol, uNitrous) * (0.95 + core * 1.15);
        float alpha = clamp(axialFade * edgeFade * uIntensity * 0.78, 0.0, 0.78);
        if (alpha <= 0.01) discard;
        gl_FragColor = vec4(col, alpha);
      }
    `,
  });

  const mesh = new THREE.Mesh(geo, material);
  mesh.visible = false;
  return { mesh, geometry: geo, material };
}

export function createSupercarVisuals(textures: ProceduralTextureSet): SupercarVisuals {
  const root = new THREE.Group();
  const chassisGroup = new THREE.Group();
  root.add(chassisGroup);

  const proceduralBodyGroup = new THREE.Group();
  // Seat sculpted supercar body cleanly onto wheels (~13cm splitter/skirt ground clearance)
  proceduralBodyGroup.position.y = -0.265;
  chassisGroup.add(proceduralBodyGroup);

  const disposables: { geos: THREE.BufferGeometry[]; mats: THREE.Material[] } = {
    geos: [],
    mats: [],
  };
  const trackGeo = <T extends THREE.BufferGeometry>(g: T): T => {
    disposables.geos.push(g);
    return g;
  };
  const trackMat = <T extends THREE.Material>(m: T): T => {
    disposables.mats.push(m);
    return m;
  };

  // Digital dash canvas (live cluster inside cockpit!)
  const dashCanvas = document.createElement('canvas');
  dashCanvas.width = 256;
  dashCanvas.height = 96;
  const dashCtx = dashCanvas.getContext('2d')!;
  const dashTex = new THREE.CanvasTexture(dashCanvas);
  dashTex.colorSpace = THREE.SRGBColorSpace;

  // Materials (calibrated via LOOK_SPEC.vehicleMaterials & texture color-space discipline)
  const paintMat = trackMat(
    new THREE.MeshPhysicalMaterial({
      color: new THREE.Color('#c8102e'),
      metalness: LOOK_SPEC.vehicleMaterials.paintMetalness,
      roughness: LOOK_SPEC.vehicleMaterials.paintRoughness,
      clearcoat: LOOK_SPEC.vehicleMaterials.paintClearcoat,
      clearcoatRoughness: LOOK_SPEC.vehicleMaterials.paintClearcoatRoughness,
      reflectivity: 0.95,
      envMapIntensity: LOOK_SPEC.vehicleMaterials.paintEnvMapIntensity,
    })
  );

  const carbonMat = trackMat(
    new THREE.MeshPhysicalMaterial({
      color: new THREE.Color(LOOK_SPEC.vehicleMaterials.carbonColorHex),
      map: textures.carbonAlbedo,
      normalMap: textures.carbonNormal,
      normalScale: new THREE.Vector2(0.38, 0.38),
      roughnessMap: textures.carbonRoughness,
      metalness: LOOK_SPEC.vehicleMaterials.carbonMetalness,
      roughness: LOOK_SPEC.vehicleMaterials.carbonRoughness,
      clearcoat: LOOK_SPEC.vehicleMaterials.carbonClearcoat,
      clearcoatRoughness: 0.28,
      envMapIntensity: 0.72,
    })
  );
  normalizeMaterialTextureSpaces(carbonMat);

  // FrontSide glass ensures crystal-clear unobstructed Cockpit Cam view looking forward out windshield
  const glassMat = trackMat(
    new THREE.MeshPhysicalMaterial({
      color: new THREE.Color(LOOK_SPEC.vehicleMaterials.glassColorHex),
      metalness: LOOK_SPEC.vehicleMaterials.glassMetalness,
      roughness: LOOK_SPEC.vehicleMaterials.glassRoughness,
      clearcoat: 1.0,
      clearcoatRoughness: 0.03,
      transparent: true,
      depthWrite: false,
      opacity: LOOK_SPEC.vehicleMaterials.glassOpacity,
      envMapIntensity: LOOK_SPEC.vehicleMaterials.glassEnvMapIntensity,
      side: THREE.FrontSide,
    })
  );

  const tintedLensMat = trackMat(
    new THREE.MeshPhysicalMaterial({
      color: 0x0d1522,
      metalness: 0.1,
      roughness: 0.03,
      clearcoat: 1.0,
      clearcoatRoughness: 0.02,
      transparent: true,
      opacity: 0.34,
      depthWrite: false,
      envMapIntensity: 1.9,
    })
  );

  const darkTrimMat = trackMat(
    new THREE.MeshStandardMaterial({
      color: 0x101318,
      metalness: 0.38,
      roughness: 0.58,
    })
  );

  const seamMat = trackMat(
    new THREE.MeshStandardMaterial({
      color: 0x050608,
      metalness: 0.1,
      roughness: 0.88,
      side: THREE.DoubleSide,
    })
  );

  const titaniumMat = trackMat(
    new THREE.MeshStandardMaterial({
      color: 0xa4adb9,
      metalness: 0.96,
      roughness: 0.18,
      side: THREE.DoubleSide,
    })
  );

  const titaniumBlueMat = trackMat(
    new THREE.MeshStandardMaterial({
      color: 0x5c7ca8,
      metalness: 0.95,
      roughness: 0.15,
      side: THREE.DoubleSide,
    })
  );

  const caliperMat = trackMat(
    new THREE.MeshStandardMaterial({
      color: 0xe11d48,
      metalness: 0.5,
      roughness: 0.24,
    })
  );

  // 1. Main Smooth Compound-Curved Sculpted Body Shell
  const bodyGeo = trackGeo(createLoftedBodyGeometry());
  const bodyMesh = new THREE.Mesh(bodyGeo, paintMat);
  bodyMesh.castShadow = true;
  bodyMesh.receiveShadow = true;
  proceduralBodyGroup.add(bodyMesh);

  // 2. Sculpted Recessed Wheel-Arch Flare Lips & Inner Fender Liners
  const frontWellGeo = trackGeo(new THREE.CylinderGeometry(0.415, 0.415, 0.34, 20, 1, true, 0, Math.PI));
  frontWellGeo.rotateZ(Math.PI / 2);
  const rearWellGeo = trackGeo(new THREE.CylinderGeometry(0.435, 0.435, 0.38, 20, 1, true, 0, Math.PI));
  rearWellGeo.rotateZ(Math.PI / 2);
  const linerMat = trackMat(
    new THREE.MeshStandardMaterial({ color: 0x090b0f, roughness: 0.9, side: THREE.DoubleSide })
  );

  for (const s of [-1, 1] as const) {
    const fLip = new THREE.Mesh(
      trackGeo(createWheelArchLipGeometry(s, -1.36, 0.21, 0.425, 0.052)),
      paintMat
    );
    proceduralBodyGroup.add(fLip);

    const rLip = new THREE.Mesh(
      trackGeo(createWheelArchLipGeometry(s, 1.34, 0.22, 0.445, 0.056)),
      paintMat
    );
    proceduralBodyGroup.add(rLip);

    const fWell = new THREE.Mesh(frontWellGeo, linerMat);
    fWell.position.set(s * 0.84, 0.21, -1.36);
    proceduralBodyGroup.add(fWell);

    const rWell = new THREE.Mesh(rearWellGeo, linerMat);
    rWell.position.set(s * 0.86, 0.22, 1.34);
    proceduralBodyGroup.add(rWell);
  }

  // 3. Sculpted Hood Vent Channels + Carbon Louver Slats (recessed cleanly inside hood scoop contour)
  const ventBucketGeo = trackGeo(new THREE.BoxGeometry(0.20, 0.024, 0.36));
  const louverGeo = trackGeo(new THREE.BoxGeometry(0.17, 0.009, 0.052));
  for (const s of [-1, 1]) {
    const bucket = new THREE.Mesh(ventBucketGeo, darkTrimMat);
    bucket.position.set(s * 0.34, 0.492, -1.42);
    bucket.rotation.x = 0.24;
    bucket.rotation.z = s * -0.06;
    proceduralBodyGroup.add(bucket);

    for (let l = 0; l < 4; l++) {
      const louver = new THREE.Mesh(louverGeo, carbonMat);
      louver.position.set(s * 0.34, 0.514 - l * 0.015, -1.30 - l * 0.082);
      louver.rotation.x = 0.34;
      proceduralBodyGroup.add(louver);
    }
  }

  // 4. Crisp Dark Panel-Gap Seam Lines (Hood/Frunk, Door Shutlines, Rear Engine Deck)
  // Hood / frunk seam (left & right + nose edge)
  const hoodSeamSamples: Array<{ z: number; theta: number }> = [];
  for (let i = 0; i <= 10; i++) {
    const z = THREE.MathUtils.lerp(-1.92, -0.96, i / 10);
    hoodSeamSamples.push({ z, theta: Math.PI - 0.52 });
  }
  const hoodSeamL = trackGeo(createSurfaceSeamStrip(hoodSeamSamples));
  const hoodSeamR = trackGeo(
    createSurfaceSeamStrip(hoodSeamSamples.map((p) => ({ z: p.z, theta: Math.PI + 0.52 })))
  );
  const noseCutSamples: Array<{ z: number; theta: number }> = [];
  for (let i = 0; i <= 10; i++) {
    noseCutSamples.push({
      z: -1.92,
      theta: THREE.MathUtils.lerp(Math.PI - 0.52, Math.PI + 0.52, i / 10),
    });
  }
  const noseCutGeo = trackGeo(createSurfaceSeamStrip(noseCutSamples));
  proceduralBodyGroup.add(new THREE.Mesh(hoodSeamL, seamMat), new THREE.Mesh(hoodSeamR, seamMat), new THREE.Mesh(noseCutGeo, seamMat));

  // Door shutlines (front fender vertical cut + lower sill + rear intake sweep)
  for (const s of [-1, 1]) {
    const beltBase = s > 0 ? Math.PI * 0.5 : Math.PI * 1.5;
    const frontDoorCut: Array<{ z: number; theta: number }> = [];
    for (let i = 0; i <= 8; i++) {
      frontDoorCut.push({
        z: -0.86 + (i / 8) * 0.04,
        theta: beltBase + s * THREE.MathUtils.lerp(-0.55, 0.32, i / 8),
      });
    }
    const sillCut: Array<{ z: number; theta: number }> = [];
    for (let i = 0; i <= 10; i++) {
      sillCut.push({
        z: THREE.MathUtils.lerp(-0.82, 0.24, i / 10),
        theta: beltBase + s * 0.32,
      });
    }
    const rearDoorCut: Array<{ z: number; theta: number }> = [];
    for (let i = 0; i <= 8; i++) {
      rearDoorCut.push({
        z: THREE.MathUtils.lerp(0.24, 0.18, i / 8),
        theta: beltBase + s * THREE.MathUtils.lerp(0.32, -0.45, i / 8),
      });
    }
    proceduralBodyGroup.add(
      new THREE.Mesh(trackGeo(createSurfaceSeamStrip(frontDoorCut)), seamMat),
      new THREE.Mesh(trackGeo(createSurfaceSeamStrip(sillCut)), seamMat),
      new THREE.Mesh(trackGeo(createSurfaceSeamStrip(rearDoorCut)), seamMat)
    );
  }

  // Rear engine deck seam lines
  const deckSeamSamplesL: Array<{ z: number; theta: number }> = [];
  const deckSeamSamplesR: Array<{ z: number; theta: number }> = [];
  for (let i = 0; i <= 10; i++) {
    const z = THREE.MathUtils.lerp(0.84, 1.94, i / 10);
    deckSeamSamplesL.push({ z, theta: Math.PI - 0.58 });
    deckSeamSamplesR.push({ z, theta: Math.PI + 0.58 });
  }
  proceduralBodyGroup.add(
    new THREE.Mesh(trackGeo(createSurfaceSeamStrip(deckSeamSamplesL)), seamMat),
    new THREE.Mesh(trackGeo(createSurfaceSeamStrip(deckSeamSamplesR)), seamMat)
  );

  // 5. Curved Teardrop Glasshouse + Slim A-Pillars + Roof Spine + Flying Rear Buttresses
  const windshieldGeo = trackGeo(createTeardropCanopyGeometry());
  const windshieldMesh = new THREE.Mesh(windshieldGeo, glassMat);
  windshieldMesh.renderOrder = 2;
  proceduralBodyGroup.add(windshieldMesh);

  // Slim A-pillars along true outer edge of canopy so Cockpit Cam forward view stays crystal clear
  const aPillarGeo = trackGeo(new THREE.BoxGeometry(0.022, 0.024, 0.90));
  for (const s of [-1, 1]) {
    const pillar = new THREE.Mesh(aPillarGeo, carbonMat);
    pillar.position.set(s * 0.55, 0.87, -0.46);
    pillar.rotation.x = -0.34;
    pillar.rotation.y = s * -0.18;
    proceduralBodyGroup.add(pillar);
  }

  // Carbon Roof Spine & Overhead Scoop (positioned aft of cockpit eye z = -0.06)
  const roofCapGeo = trackGeo(new THREE.BoxGeometry(0.68, 0.032, 0.58));
  const roofCap = new THREE.Mesh(roofCapGeo, carbonMat);
  roofCap.position.set(0, 1.13, 0.28);
  roofCap.castShadow = true;
  proceduralBodyGroup.add(roofCap);

  const roofScoopGeo = trackGeo(new THREE.BoxGeometry(0.24, 0.06, 0.42));
  const roofScoop = new THREE.Mesh(roofScoopGeo, carbonMat);
  roofScoop.position.set(0, 1.16, 0.34);
  proceduralBodyGroup.add(roofScoop);

  // Flying Rear Buttresses arching from roof trailing corners to rear haunches
  const buttressShape = new THREE.Shape();
  buttressShape.moveTo(0.26, 1.11);
  buttressShape.lineTo(0.56, 1.04);
  buttressShape.lineTo(1.56, 0.84);
  buttressShape.lineTo(1.48, 0.78);
  buttressShape.lineTo(0.52, 0.93);
  buttressShape.lineTo(0.26, 0.99);
  buttressShape.closePath();
  const buttressGeo = trackGeo(
    new THREE.ExtrudeGeometry(buttressShape, {
      depth: 0.065,
      bevelEnabled: true,
      bevelThickness: 0.012,
      bevelSize: 0.01,
      bevelSegments: 2,
    })
  );
  buttressGeo.translate(0, 0, -0.0325);
  buttressGeo.rotateY(-Math.PI / 2); // Align profile +X -> +Z aft
  for (const s of [-1, 1]) {
    const buttress = new THREE.Mesh(buttressGeo, paintMat);
    buttress.position.set(s * 0.36, 0, 0);
    buttress.rotation.y = s * 0.12;
    buttress.castShadow = true;
    proceduralBodyGroup.add(buttress);
  }

  // 6. Recessed Side Air-Intake Pockets with Dark Radiator Mesh Backing & Aero Blades
  const radBackingGeo = trackGeo(new THREE.BoxGeometry(0.04, 0.34, 0.66));
  const radSlatGeo = trackGeo(new THREE.BoxGeometry(0.055, 0.012, 0.62));
  const intakeShroudGeo = trackGeo(new THREE.BoxGeometry(0.08, 0.37, 0.68));
  const intakeBladeGeo = trackGeo(new THREE.BoxGeometry(0.11, 0.022, 0.56));
  const stalkGeo = trackGeo(new THREE.BoxGeometry(0.19, 0.032, 0.052));
  const mirrorGeo = trackGeo(new THREE.BoxGeometry(0.155, 0.068, 0.105));

  for (const s of [-1, 1]) {
    // Dark radiator heat-exchanger core recessed in intake pocket
    const radBack = new THREE.Mesh(radBackingGeo, darkTrimMat);
    radBack.position.set(s * 0.87, 0.49, 0.44);
    radBack.rotation.y = s * -0.09;
    proceduralBodyGroup.add(radBack);

    for (let k = -2; k <= 2; k++) {
      const fin = new THREE.Mesh(radSlatGeo, seamMat);
      fin.position.set(s * 0.885, 0.49 + k * 0.055, 0.44);
      fin.rotation.y = s * -0.09;
      proceduralBodyGroup.add(fin);
    }

    // Outer sculpted carbon shroud & dual horizontal intake strake blades
    const shroud = new THREE.Mesh(intakeShroudGeo, carbonMat);
    shroud.position.set(s * 0.94, 0.49, 0.54);
    shroud.rotation.y = s * -0.14;
    proceduralBodyGroup.add(shroud);

    for (const bladeY of [0.43, 0.55]) {
      const blade = new THREE.Mesh(intakeBladeGeo, paintMat);
      blade.position.set(s * 0.955, bladeY, 0.38);
      blade.rotation.y = s * -0.16;
      proceduralBodyGroup.add(blade);
    }

    // Sculpted aero wing mirrors solidly anchored into door shoulder
    const stalk = new THREE.Mesh(stalkGeo, carbonMat);
    stalk.position.set(s * 0.87, 0.672, -0.58);
    stalk.rotation.z = s * 0.26;
    proceduralBodyGroup.add(stalk);
    const mirror = new THREE.Mesh(mirrorGeo, carbonMat);
    mirror.position.set(s * 0.96, 0.706, -0.56);
    mirror.rotation.y = s * 0.2;
    proceduralBodyGroup.add(mirror);
  }

  // 7. Carbon Front Splitter, Canards, Side Skirts & Multi-Fin Rear Diffuser
  const splitter = new THREE.Mesh(trackGeo(new THREE.BoxGeometry(1.96, 0.032, 0.48)), carbonMat);
  splitter.position.set(0, 0.142, -2.09);
  splitter.castShadow = true;
  proceduralBodyGroup.add(splitter);

  const canardGeo = trackGeo(new THREE.BoxGeometry(0.028, 0.12, 0.26));
  const skirtGeo = trackGeo(new THREE.BoxGeometry(0.24, 0.085, 1.92));
  const wingletGeo = trackGeo(new THREE.BoxGeometry(0.03, 0.15, 0.24));
  for (const s of [-1, 1]) {
    const canard = new THREE.Mesh(canardGeo, carbonMat);
    canard.position.set(s * 0.98, 0.20, -2.05);
    proceduralBodyGroup.add(canard);

    const skirt = new THREE.Mesh(skirtGeo, carbonMat);
    skirt.position.set(s * 0.88, 0.175, 0.02);
    skirt.castShadow = true;
    proceduralBodyGroup.add(skirt);

    const winglet = new THREE.Mesh(wingletGeo, carbonMat);
    winglet.position.set(s * 1.01, 0.22, 0.84);
    proceduralBodyGroup.add(winglet);
  }

  const diffuserBase = new THREE.Mesh(trackGeo(new THREE.BoxGeometry(1.66, 0.14, 0.36)), carbonMat);
  diffuserBase.position.set(0, 0.22, 2.08);
  proceduralBodyGroup.add(diffuserBase);
  const finGeo = trackGeo(new THREE.BoxGeometry(0.022, 0.19, 0.44));
  for (let f = -3; f <= 3; f++) {
    const fin = new THREE.Mesh(finGeo, carbonMat);
    fin.position.set(f * 0.24, 0.21, 2.09);
    proceduralBodyGroup.add(fin);
  }

  // Rear grille mesh panel + mid-engine bay + clear louvered engine cover
  const rearGrille = new THREE.Mesh(trackGeo(new THREE.BoxGeometry(1.70, 0.28, 0.06)), darkTrimMat);
  rearGrille.position.set(0, 0.54, 2.17);
  proceduralBodyGroup.add(rearGrille);

  const engineBlock = new THREE.Mesh(trackGeo(new THREE.BoxGeometry(0.56, 0.22, 0.68)), darkTrimMat);
  engineBlock.position.set(0, 0.65, 1.08);
  proceduralBodyGroup.add(engineBlock);
  const plenumGeo = trackGeo(new THREE.CylinderGeometry(0.075, 0.075, 0.58, 12));
  plenumGeo.rotateX(Math.PI / 2);
  for (const s of [-1, 1]) {
    const plenum = new THREE.Mesh(plenumGeo, caliperMat);
    plenum.position.set(s * 0.17, 0.75, 1.08);
    proceduralBodyGroup.add(plenum);
  }
  const engineGlass = new THREE.Mesh(trackGeo(new THREE.PlaneGeometry(0.68, 0.78)), glassMat);
  engineGlass.position.set(0, 0.84, 1.18);
  engineGlass.rotation.x = -Math.PI * 0.5 + 0.05;
  engineGlass.renderOrder = 2;
  proceduralBodyGroup.add(engineGlass);
  const engineLouverGeo = trackGeo(new THREE.BoxGeometry(0.66, 0.015, 0.08));
  for (let l = 0; l < 4; l++) {
    const louver = new THREE.Mesh(engineLouverGeo, carbonMat);
    louver.position.set(0, 0.855, 0.92 + l * 0.18);
    louver.rotation.x = 0.22;
    proceduralBodyGroup.add(louver);
  }

  // 8. Active Rear Wing (Swan-neck pylons + cambered airfoil wrapped in factoryWingGroup)
  const factoryWingGroup = new THREE.Group();
  factoryWingGroup.userData.noBatch = true;
  proceduralBodyGroup.add(factoryWingGroup);
  const pylonGeo = trackGeo(new THREE.BoxGeometry(0.032, 0.29, 0.18));
  for (const s of [-1, 1]) {
    const pylon = new THREE.Mesh(pylonGeo, carbonMat);
    pylon.position.set(s * 0.44, 0.87, 1.98);
    pylon.rotation.x = 0.22;
    factoryWingGroup.add(pylon);
  }
  const wingPivot = new THREE.Group();
  wingPivot.position.set(0, 1.01, 2.03);
  factoryWingGroup.add(wingPivot);

  const airfoilShape = new THREE.Shape();
  airfoilShape.moveTo(-0.14, 0.012);
  airfoilShape.quadraticCurveTo(0.0, 0.028, 0.15, 0.008);
  airfoilShape.quadraticCurveTo(0.0, -0.012, -0.14, 0.012);
  const wingBladeGeo = trackGeo(
    new THREE.ExtrudeGeometry(airfoilShape, { depth: 1.88, bevelEnabled: false })
  );
  wingBladeGeo.translate(0, 0, -0.94);
  wingBladeGeo.rotateY(-Math.PI / 2);
  const wingBlade = new THREE.Mesh(wingBladeGeo, carbonMat);
  wingBlade.castShadow = true;
  wingPivot.add(wingBlade);

  const endplateGeo = trackGeo(new THREE.BoxGeometry(0.025, 0.19, 0.36));
  for (const s of [-1, 1]) {
    const endplate = new THREE.Mesh(endplateGeo, carbonMat);
    endplate.position.set(s * 0.94, -0.02, 0.02);
    wingPivot.add(endplate);
  }

  // 9. Cockpit Interior (Seats, Console, Live Dash, Rotating Steering Wheel)
  const cockpitGroup = new THREE.Group();
  proceduralBodyGroup.add(cockpitGroup);

  const seatBackGeo = trackGeo(new THREE.BoxGeometry(0.38, 0.52, 0.1));
  const seatBaseGeo = trackGeo(new THREE.BoxGeometry(0.38, 0.1, 0.42));
  for (const s of [-1, 1]) {
    const seatBack = new THREE.Mesh(seatBackGeo, darkTrimMat);
    seatBack.position.set(s * 0.31, 0.58, 0.24);
    seatBack.rotation.x = -0.22;
    cockpitGroup.add(seatBack);
    const seatBase = new THREE.Mesh(seatBaseGeo, darkTrimMat);
    seatBase.position.set(s * 0.31, 0.32, 0.04);
    cockpitGroup.add(seatBase);
  }
  const consoleTunnel = new THREE.Mesh(trackGeo(new THREE.BoxGeometry(0.18, 0.22, 0.88)), carbonMat);
  consoleTunnel.position.set(0, 0.38, -0.22);
  cockpitGroup.add(consoleTunnel);

  const dashCowl = new THREE.Mesh(trackGeo(new THREE.BoxGeometry(1.16, 0.18, 0.30)), darkTrimMat);
  dashCowl.position.set(0, 0.66, -0.76);
  cockpitGroup.add(dashCowl);

  // Live glowing digital instrument cluster clearly visible behind steering wheel
  const dashScreenMat = trackMat(
    new THREE.MeshBasicMaterial({
      map: dashTex,
      toneMapped: false,
    })
  );
  const dashScreen = new THREE.Mesh(trackGeo(new THREE.PlaneGeometry(0.28, 0.11)), dashScreenMat);
  dashScreen.userData.noBatch = true;
  dashScreen.position.set(-0.31, 0.72, -0.57);
  dashScreen.rotation.x = -0.14;
  cockpitGroup.add(dashScreen);

  // Rotating steering wheel
  const steeringPivot = new THREE.Group();
  steeringPivot.userData.noBatch = true;
  steeringPivot.position.set(-0.31, 0.68, -0.37);
  steeringPivot.rotation.x = -0.24;
  cockpitGroup.add(steeringPivot);

  const rimWheel = new THREE.Mesh(
    trackGeo(new THREE.TorusGeometry(0.145, 0.018, 10, 24)),
    darkTrimMat
  );
  steeringPivot.add(rimWheel);
  const wheelBar = new THREE.Mesh(trackGeo(new THREE.BoxGeometry(0.27, 0.036, 0.022)), carbonMat);
  steeringPivot.add(wheelBar);
  const markerMat = trackMat(new THREE.MeshBasicMaterial({ color: 0xff3b30 }));
  const centerMarker = new THREE.Mesh(trackGeo(new THREE.BoxGeometry(0.022, 0.036, 0.04)), markerMat);
  centerMarker.position.set(0, 0.145, 0);
  steeringPivot.add(centerMarker);

  // 10. Tinted Clear-Lens Headlight Housings, LED Projectors, DRL Blades & Volumetric Cones
  const drlMat = trackMat(
    new THREE.MeshBasicMaterial({ color: new THREE.Color(2.2, 2.4, 2.8), toneMapped: false })
  );
  const projectorMat = trackMat(
    new THREE.MeshBasicMaterial({ color: new THREE.Color(0.3, 0.35, 0.4), toneMapped: false })
  );
  const tailMat = trackMat(
    new THREE.MeshBasicMaterial({ color: new THREE.Color(0.22, 0.015, 0.015), toneMapped: false })
  );
  const brakeMat = trackMat(
    new THREE.MeshBasicMaterial({ color: new THREE.Color(0.22, 0.012, 0.012), toneMapped: false })
  );
  const reverseMat = trackMat(
    new THREE.MeshBasicMaterial({ color: new THREE.Color(0.12, 0.12, 0.12), toneMapped: false })
  );
  const signalLeftMat = new THREE.MeshBasicMaterial({ color: new THREE.Color(0.15, 0.08, 0.0), toneMapped: false });
  const signalRightMat = new THREE.MeshBasicMaterial({ color: new THREE.Color(0.15, 0.08, 0.0), toneMapped: false });

  const hlBucketGeo = trackGeo(new THREE.BoxGeometry(0.25, 0.054, 0.105));
  const hlLensGeo = trackGeo(new THREE.BoxGeometry(0.26, 0.06, 0.115));
  const projBezelGeo = trackGeo(new THREE.CylinderGeometry(0.022, 0.025, 0.032, 16));
  projBezelGeo.rotateX(Math.PI / 2);
  const projCoreGeo = trackGeo(new THREE.CircleGeometry(0.017, 16));
  const drlLowerGeo = trackGeo(new THREE.BoxGeometry(0.23, 0.014, 0.032));
  const drlWingGeo = trackGeo(new THREE.BoxGeometry(0.075, 0.014, 0.085));

  const coneGeo = trackGeo(createHeadlightConeGeometry(0.09, 2.35, 28.0));
  const coneHandle = createHeadlightConeMaterial();
  trackMat(coneHandle.material);

  const headlights: THREE.SpotLight[] = [];
  const flareMat = trackMat(
    new THREE.SpriteMaterial({
      map: textures.headlightFlare,
      color: 0xe0f2fe,
      transparent: true,
      opacity: 0.0,
      blending: THREE.AdditiveBlending,
      depthWrite: false,
    })
  );

  for (const s of [-1, 1]) {
    const hlGroup = new THREE.Group();
    hlGroup.userData.noBatch = true;
    // Recessed & pitched flush along the sloping front fender contour
    hlGroup.position.set(s * 0.66, 0.365, -1.94);
    hlGroup.rotation.y = s * -0.24;
    hlGroup.rotation.x = 0.36;
    hlGroup.rotation.z = s * -0.10;
    proceduralBodyGroup.add(hlGroup);

    // Recessed dark housing bucket
    const bucket = new THREE.Mesh(hlBucketGeo, darkTrimMat);
    hlGroup.add(bucket);

    // Twin internal LED projector optics
    for (const px of [-0.055, 0.045]) {
      const bezel = new THREE.Mesh(projBezelGeo, titaniumMat);
      bezel.position.set(px, 0.005, -0.042);
      hlGroup.add(bezel);

      const core = new THREE.Mesh(projCoreGeo, projectorMat);
      core.position.set(px, 0.005, -0.059);
      core.rotation.y = Math.PI;
      hlGroup.add(core);
    }

    // Razor-sharp chevron DRL blade
    const drlLower = new THREE.Mesh(drlLowerGeo, drlMat);
    drlLower.position.set(0, -0.022, -0.048);
    hlGroup.add(drlLower);
    const drlWing = new THREE.Mesh(drlWingGeo, drlMat);
    drlWing.position.set(s * 0.095, 0.002, -0.016);
    drlWing.rotation.z = s * 0.55;
    hlGroup.add(drlWing);

    // Smoked clear-lens polycarbonate outer cover
    const lens = new THREE.Mesh(hlLensGeo, tintedLensMat);
    lens.position.set(0, 0.002, -0.008);
    hlGroup.add(lens);

    // Real SpotLight illuminating road & wet puddles ahead
    const spot = new THREE.SpotLight(0xeef6ff, 0, 125, Math.PI / 5.0, 0.45, 1.2);
    spot.position.set(s * 0.67, 0.18, -2.12);
    const target = new THREE.Object3D();
    target.position.set(s * 0.85, -0.22, -34);
    chassisGroup.add(spot, target);
    spot.target = target;
    headlights.push(spot);

    // Subtle lens flare sprite
    const flare = new THREE.Sprite(flareMat);
    flare.position.set(s * 0.67, 0.445, -2.10);
    flare.scale.set(0.52, 0.28, 1);
    proceduralBodyGroup.add(flare);

    // Volumetric headlight beam cone starting strictly in front of lens (z <= -2.14)
    const coneMesh = new THREE.Mesh(coneGeo, coneHandle.material);
    coneMesh.position.set(s * 0.67, 0.43, -2.14);
    coneMesh.rotation.x = -0.035; // Pitch subtly downward toward road plane
    coneMesh.rotation.y = s * -0.02;
    coneMesh.visible = false;
    coneMesh.userData.noBatch = true;
    proceduralBodyGroup.add(coneMesh);
    coneMesh.name = 'volumetricHeadlightCone';
  }

  // 11. Layered 3D Sculpted Tail-Light Blades + Center F1 Beacon + Rear Ground Brake Glow
  const tailBar = new THREE.Mesh(trackGeo(new THREE.BoxGeometry(1.72, 0.026, 0.04)), tailMat);
  tailBar.userData.noBatch = true;
  tailBar.position.set(0, 0.675, 2.185);
  proceduralBodyGroup.add(tailBar);

  const tailBladeGeo = trackGeo(new THREE.BoxGeometry(0.24, 0.016, 0.045));
  const tailHousingGeo = trackGeo(new THREE.BoxGeometry(0.32, 0.095, 0.055));
  for (const s of [-1, 1]) {
    const housing = new THREE.Mesh(tailHousingGeo, darkTrimMat);
    housing.position.set(s * 0.70, 0.675, 2.165);
    proceduralBodyGroup.add(housing);

    // 3 stacked layered 3D glowing crimson tail-light blades per side
    for (let layer = 0; layer < 3; layer++) {
      const blade = new THREE.Mesh(tailBladeGeo, brakeMat);
      blade.userData.noBatch = true;
      blade.position.set(s * (0.66 + layer * 0.03), 0.648 + layer * 0.026, 2.192 + layer * 0.004);
      blade.rotation.z = s * (-0.08 + layer * 0.04);
      proceduralBodyGroup.add(blade);
    }

    const tailCover = new THREE.Mesh(tailHousingGeo, tintedLensMat);
    tailCover.userData.noBatch = true;
    tailCover.position.set(s * 0.70, 0.675, 2.185);
    proceduralBodyGroup.add(tailCover);
  }

  const centerBrake = new THREE.Mesh(trackGeo(new THREE.BoxGeometry(0.10, 0.05, 0.045)), brakeMat);
  centerBrake.userData.noBatch = true;
  centerBrake.position.set(0, 0.44, 2.19);
  proceduralBodyGroup.add(centerBrake);

  // Subtle rear brake bounce PointLight (illuminates wet asphalt behind car when braking!)
  const brakeBounceLight = new THREE.PointLight(0xff1e27, 0, 5.5, 2.0);
  brakeBounceLight.position.set(0, 0.36, 2.28);
  chassisGroup.add(brakeBounceLight);

  // Reverse lamps
  const revGeo = trackGeo(new THREE.BoxGeometry(0.14, 0.024, 0.045));
  for (const s of [-1, 1]) {
    const rev = new THREE.Mesh(revGeo, reverseMat);
    rev.position.set(s * 0.40, 0.615, 2.18);
    proceduralBodyGroup.add(rev);
  }

  // Sequential amber turn signals (3 segments per side)
  const leftSegMats: THREE.MeshBasicMaterial[] = [];
  const rightSegMats: THREE.MeshBasicMaterial[] = [];
  const sigGeo = trackGeo(new THREE.BoxGeometry(0.058, 0.022, 0.045));
  for (let seg = 0; seg < 3; seg++) {
    const lm = trackMat(signalLeftMat.clone());
    const rm = trackMat(signalRightMat.clone());
    leftSegMats.push(lm);
    rightSegMats.push(rm);
    const lMesh = new THREE.Mesh(sigGeo, lm);
    lMesh.position.set(-0.60 - seg * 0.075, 0.615, 2.185);
    const rMesh = new THREE.Mesh(sigGeo, rm);
    rMesh.position.set(0.60 + seg * 0.075, 0.615, 2.185);
    proceduralBodyGroup.add(lMesh, rMesh);
  }
  signalLeftMat.dispose();
  signalRightMat.dispose();

  // 12. Quad Beveled Titanium Exhaust Tips + Flame Shaders
  const exhaustPositionsLocal: [THREE.Vector3, THREE.Vector3] = [
    new THREE.Vector3(-0.32, 0.37, 2.22),
    new THREE.Vector3(0.32, 0.37, 2.22),
  ];
  const outerPipeGeo = trackGeo(new THREE.CylinderGeometry(0.054, 0.058, 0.15, 18, 1, true));
  outerPipeGeo.rotateX(Math.PI / 2);
  const innerBoreGeo = trackGeo(new THREE.CylinderGeometry(0.043, 0.045, 0.145, 16, 1, true));
  innerBoreGeo.rotateX(Math.PI / 2);
  const bevelRingGeo = trackGeo(new THREE.TorusGeometry(0.050, 0.007, 8, 18));
  const sootMat = trackMat(
    new THREE.MeshStandardMaterial({ color: 0x0b0d11, metalness: 0.2, roughness: 0.92, side: THREE.DoubleSide })
  );

  const flameRigs = [-0.37, -0.24, 0.24, 0.37].map((ex) => {
    const tipGroup = new THREE.Group();
    tipGroup.position.set(ex, 0.38, 2.16);
    // Subtle slash-cut bevel pitch
    tipGroup.rotation.x = 0.08;
    proceduralBodyGroup.add(tipGroup);

    const outerTip = new THREE.Mesh(outerPipeGeo, titaniumMat);
    const innerBore = new THREE.Mesh(innerBoreGeo, sootMat);
    const bevelRing = new THREE.Mesh(bevelRingGeo, titaniumBlueMat);
    bevelRing.position.z = 0.073;
    tipGroup.add(outerTip, innerBore, bevelRing);

    const flame = createExhaustFlameMesh();
    flame.mesh.userData.noBatch = true;
    flame.mesh.position.set(ex, 0.38, 2.21);
    proceduralBodyGroup.add(flame.mesh);
    trackGeo(flame.geometry);
    trackMat(flame.material);
    return flame;
  });

  // 13. Four Independent Concave Multi-Spoke Wheel + Brake Rotor + Caliper Assemblies
  const wc = VEHICLE_AXIS_GROUND_RULE.wheelCenters;
  const wheelDefs: Array<{ isFront: boolean; isLeft: boolean; x: number; z: number }> = [
    { isFront: true, isLeft: true, x: wc.fl[0], z: wc.fl[2] },
    { isFront: true, isLeft: false, x: wc.fr[0], z: wc.fr[2] },
    { isFront: false, isLeft: true, x: wc.rl[0], z: wc.rl[2] },
    { isFront: false, isLeft: false, x: wc.rr[0], z: wc.rr[2] },
  ];
  const wheelRigs = wheelDefs.map((wd) => {
    const rig = createWheelAssembly(wd.isFront, wd.isLeft, textures, caliperMat, disposables);
    rig.steerGroup.position.set(wd.x, -0.28, wd.z);
    root.add(rig.steerGroup);
    return { ...rig, baseX: wd.x, baseZ: wd.z };
  });

  const volumetricCones: THREE.Mesh[] = [];
  proceduralBodyGroup.traverse((obj) => {
    if (obj.name === 'volumetricHeadlightCone' && (obj as THREE.Mesh).isMesh) {
      volumetricCones.push(obj as THREE.Mesh);
    }
  });

  let customModelGroup: THREE.Group | null = null;
  let customFixReport: CarMeshFixReport | null = null;
  let customPaintMats: THREE.MeshStandardMaterial[] = [];
  let customPaintFlakeHandles: PaintFlakeAndRainHandle[] = [];
  let customCaliperMats: THREE.MeshStandardMaterial[] = [];
  let customRotorMats: THREE.MeshStandardMaterial[] = [];
  let customGlassMats: THREE.MeshStandardMaterial[] = [];
  let customHeadlightMats: THREE.MeshStandardMaterial[] = [];
  let customTaillightMats: THREE.MeshStandardMaterial[] = [];
  let customBlinkerMatsL: THREE.MeshStandardMaterial[] = [];
  let customBlinkerMatsR: THREE.MeshStandardMaterial[] = [];
  let customActiveSpoiler: THREE.Object3D | null = null;
  let customFlameGroup: THREE.Group | null = null;
  let lastPaintKey = '';
  let dashTimer = 0;

  const updateDash = (speedKmh: number, gear: number, rpm: number, maxRpm: number, turboPsi: number) => {
    dashCtx.fillStyle = '#070b14';
    dashCtx.fillRect(0, 0, 256, 96);

    const rpmFrac = THREE.MathUtils.clamp(rpm / maxRpm, 0, 1);
    dashCtx.fillStyle = '#182235';
    dashCtx.fillRect(10, 10, 236, 14);
    const barGrad = dashCtx.createLinearGradient(10, 0, 246, 0);
    barGrad.addColorStop(0, '#38bdf8');
    barGrad.addColorStop(0.75, '#f59e0b');
    barGrad.addColorStop(1, '#ef4444');
    dashCtx.fillStyle = barGrad;
    dashCtx.fillRect(10, 10, 236 * rpmFrac, 14);

    dashCtx.fillStyle = '#f8fafc';
    dashCtx.font = 'bold 42px sans-serif';
    dashCtx.textAlign = 'left';
    dashCtx.fillText(String(Math.round(speedKmh)).padStart(3, '0'), 14, 74);

    dashCtx.fillStyle = '#94a3b8';
    dashCtx.font = '12px sans-serif';
    dashCtx.fillText('KM/H', 94, 74);

    const gearText = gear === -1 ? 'R' : gear === 0 ? 'N' : String(gear);
    dashCtx.fillStyle = '#ff5733';
    dashCtx.font = 'bold 46px sans-serif';
    dashCtx.textAlign = 'center';
    dashCtx.fillText(gearText, 165, 76);

    dashCtx.fillStyle = '#22d3ee';
    dashCtx.font = 'bold 16px sans-serif';
    dashCtx.textAlign = 'right';
    dashCtx.fillText(`${turboPsi.toFixed(1)}`, 242, 58);
    dashCtx.fillStyle = '#64748b';
    dashCtx.font = '11px sans-serif';
    dashCtx.fillText('PSI', 242, 74);

    dashTex.needsUpdate = true;
  };
  updateDash(0, 0, 850, 8500, 0);

  const applyPaint = (colorHex: string, finish: PaintFinish) => {
    const key = `${colorHex}|${finish}`;
    if (key === lastPaintKey) return;
    lastPaintKey = key;

    paintMat.color.set(colorHex);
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
      paintMat.sheenColor.set(colorHex).offsetHSL(0, -0.1, 0.15);
    } else {
      paintMat.metalness = 0.78;
      paintMat.roughness = 0.16;
      paintMat.clearcoat = 1.0;
      paintMat.clearcoatRoughness = 0.04;
      paintMat.envMapIntensity = LOOK_SPEC.vehicleMaterials.paintEnvMapIntensity;
      paintMat.iridescence = 1.0;
      paintMat.iridescenceIOR = 1.38;
      paintMat.iridescenceThicknessRange = [180, 520];
      paintMat.sheen = 0.55;
      paintMat.sheenRoughness = 0.28;
      paintMat.sheenColor.set(colorHex).offsetHSL(0.16, 0.15, 0.14);
    }
    paintMat.needsUpdate = true;

    for (const cm of customPaintMats) {
      cm.color.set(colorHex);
      cm.metalness = paintMat.metalness;
      cm.roughness = paintMat.roughness;
      cm.envMapIntensity = paintMat.envMapIntensity;
      if ((cm as THREE.MeshPhysicalMaterial).isMeshPhysicalMaterial) {
        const pm = cm as THREE.MeshPhysicalMaterial;
        pm.clearcoat = paintMat.clearcoat;
        pm.clearcoatRoughness = paintMat.clearcoatRoughness;
        pm.iridescence = paintMat.iridescence;
        pm.iridescenceIOR = paintMat.iridescenceIOR;
        pm.iridescenceThicknessRange = paintMat.iridescenceThicknessRange;
        pm.sheen = paintMat.sheen;
        pm.sheenRoughness = paintMat.sheenRoughness;
        pm.sheenColor.copy(paintMat.sheenColor);
      }
      cm.needsUpdate = true;
    }
  };

  RendererOptimizer.mergeStaticGroup(proceduralBodyGroup, (geo) => disposables.geos.push(geo));

  const tmpGlowColor = new THREE.Color();
  const carFixReport = fixPlayerCarMesh(root, {
    isCustomGlb: false,
    wheelRigs: wheelRigs.map((wr) => ({
      pivot: wr.steerGroup,
      wheelGroup: wr.spinGroup,
      restY: wr.steerGroup.position.y,
      isFront: wr.isFront,
      radius: wr.radius,
    })),
  });
  const tmpCompRaw = [0, 0, 0, 0];
  const tmpSuspensionBounds: WheelSuspensionBoundsResult = {
    steerRad: 0,
    compressions: [0, 0, 0, 0],
  };

  return {
    root,
    chassisGroup,
    cockpitAnchorLocal: new THREE.Vector3(-0.25, 0.635, -0.15),
    hoodAnchorLocal: new THREE.Vector3(0, 0.56, -1.15),
    exhaustPositionsLocal,
    customizationHandles: {
      proceduralBodyGroup,
      factoryWingGroup,
      wingPivot,
      paintMat,
      carbonMat,
      glassMat,
      caliperMat,
      wheelRigs,
      getCustomModelGroup: () => customModelGroup,
    },
    setCustomModel: (model: THREE.Group | null) => {
      if (customModelGroup) {
        chassisGroup.remove(customModelGroup);
        customModelGroup = null;
      }
      if (customFixReport) {
        customFixReport.dispose();
        customFixReport = null;
      }
      if (customFlameGroup) {
        chassisGroup.remove(customFlameGroup);
        customFlameGroup = null;
      }
      customPaintMats = [];
      customPaintFlakeHandles = [];
      customCaliperMats = [];
      customRotorMats = [];
      customGlassMats = [];
      customHeadlightMats = [];
      customTaillightMats = [];
      customBlinkerMatsL = [];
      customBlinkerMatsR = [];
      customActiveSpoiler = null;
      lastPaintKey = '';

      if (model) {
        proceduralBodyGroup.visible = false;
        // Ensure GLB wheel/rotor/caliper pivots, PBR materials, texture color spaces, and shadows are repaired
        customFixReport = fixPlayerCarMesh(model, { isCustomGlb: true });
        customModelGroup = model;
        chassisGroup.add(model);
        for (const wr of wheelRigs) wr.steerGroup.visible = false;

        model.traverse((obj) => {
          if (obj.name === 'Active_Spoiler') {
            customActiveSpoiler = obj;
          }
          const mesh = obj as THREE.Mesh;
          if (!mesh.isMesh) return;
          const mats = Array.isArray(mesh.material) ? mesh.material : [mesh.material];
          const nLower = mesh.name.toLowerCase();
          for (const m of mats) {
            if (!m) continue;
            normalizeMaterialTextureSpaces(m);
            const std = m as THREE.MeshStandardMaterial;
            if (/paint_player|paint_body/i.test(m.name) || /paint_body/i.test(mesh.name)) {
              if (!customPaintMats.includes(std)) {
                customPaintMats.push(std);
                if ((std as THREE.MeshPhysicalMaterial).isMeshPhysicalMaterial) {
                  const pm = std as THREE.MeshPhysicalMaterial;
                  let handle = pm.userData._flakeShaderHandle as PaintFlakeAndRainHandle | undefined;
                  if (!handle) {
                    handle = applyPaintFlakeAndRainShader(pm);
                    pm.userData._flakeShaderHandle = handle;
                  }
                  customPaintFlakeHandles.push(handle);
                }
              }
            } else if (/brake_caliper/i.test(m.name) || /caliper/i.test(mesh.name)) {
              if (!customCaliperMats.includes(std)) customCaliperMats.push(std);
            } else if (/brake_rotor/i.test(m.name) || /rotor_/i.test(nLower)) {
              if (!customRotorMats.includes(std)) customRotorMats.push(std);
            } else if (/glass_tinted/i.test(m.name) || /glass_windows/i.test(mesh.name)) {
              std.transparent = true;
              std.depthWrite = false;
              mesh.renderOrder = Math.max(mesh.renderOrder, 2);
              if (!customGlassMats.includes(std)) customGlassMats.push(std);
            } else if (/headlight_emitter/i.test(m.name) || /headlight_emitter/i.test(mesh.name)) {
              if (!customHeadlightMats.includes(std)) customHeadlightMats.push(std);
            } else if (/taillight_emitter|brake_thirdlight/i.test(m.name) || /taillight_emitter|brake_thirdlight/i.test(mesh.name)) {
              if (!customTaillightMats.includes(std)) customTaillightMats.push(std);
            } else if (/blinker/i.test(m.name) || /blinker/i.test(nLower)) {
              const cloned = std.clone();
              mesh.material = cloned;
              if (/fl|rl/i.test(nLower)) customBlinkerMatsL.push(cloned);
              else customBlinkerMatsR.push(cloned);
            }
          }
        });
      } else {
        proceduralBodyGroup.visible = true;
        for (const wr of wheelRigs) wr.steerGroup.visible = true;
      }
    },
    updateFromSim: ({
      dt,
      time,
      wheels,
      pitchRad,
      rollRad,
      activeWingAngleRad,
      steering,
      brake,
      gear,
      rpm,
      maxRpm,
      speedKmh,
      turboPsi,
      nitrousActive,
      backfirePulse,
      headlightsOn,
      nightFactor,
      tuning,
      rainFactor = 0,
      inTunnel = false,
      hazardsBlinkOn,
    }) => {
      applyPaint(tuning.paintColor, tuning.paintFinish);

      // Chassis suspension pitch, roll & ride height feel
      chassisGroup.position.y = tuning.rideHeightOffset * 0.6;
      chassisGroup.rotation.x = THREE.MathUtils.lerp(chassisGroup.rotation.x, pitchRad, 0.35);
      chassisGroup.rotation.z = THREE.MathUtils.lerp(chassisGroup.rotation.z, rollRad, 0.35);

      // Active rear wing tilt
      wingPivot.rotation.x = -activeWingAngleRad;
      if (customActiveSpoiler) {
        customActiveSpoiler.rotation.x = -activeWingAngleRad;
      }

      // Sync custom GLB caliper, glass, and paint flake shader uniforms
      for (const cm of customCaliperMats) {
        cm.color.copy(caliperMat.color);
      }
      for (const gm of customGlassMats) {
        gm.opacity = glassMat.opacity;
        gm.color.copy(glassMat.color);
        gm.depthWrite = false;
        gm.roughness = LOOK_SPEC.vehicleMaterials.glassRoughness;
        gm.envMapIntensity = LOOK_SPEC.vehicleMaterials.glassEnvMapIntensity;
      }
      const flakeStrength =
        tuning.paintFinish === 'matte' ? 0.14 : tuning.paintFinish === 'satin' ? 0.28 : 0.42;
      const speedMs = speedKmh / 3.6;
      const rainBeading = rainFactor > 0.04 ? Math.min(1, rainFactor) : 0;
      for (let i = 0; i < customPaintFlakeHandles.length; i++) {
        customPaintFlakeHandles[i].setParams({
          timeSec: time,
          speedMs,
          rainBeading,
          flakeStrength,
          flakeScale: 240,
        });
      }

      // Steering wheel rotation inside cockpit
      steeringPivot.rotation.z = -steering * 2.1;

      // Update 4 wheel assemblies & glowing brake rotors with fender clearance clamp relative to static rest
      const REST_HUB_Y = -0.026;
      const rawFrontSteer = Math.abs(wheels[0].steerAngleRad) >= Math.abs(wheels[1].steerAngleRad)
        ? wheels[0].steerAngleRad
        : wheels[1].steerAngleRad;
      for (let i = 0; i < 4; i++) tmpCompRaw[i] = wheels[i].hubOffsetY - REST_HUB_Y;
      enforceWheelSuspensionBounds(rawFrontSteer, tmpCompRaw, 0.085, 0.055, 0.56, tmpSuspensionBounds);

      let maxBrakeTempC = 65;
      for (let i = 0; i < 4; i++) {
        const w = wheels[i];
        const rig = wheelRigs[i];
        rig.steerGroup.position.y = REST_HUB_Y + tmpSuspensionBounds.compressions[i];
        rig.steerGroup.rotation.y = rig.isFront
          ? -THREE.MathUtils.clamp(w.steerAngleRad, -0.56, 0.56)
          : -w.steerAngleRad;
        rig.spinGroup.rotation.x = w.spinAngle;
        if (w.brakeTempC > maxBrakeTempC) maxBrakeTempC = w.brakeTempC;

        // Glow brake discs fiery orange-red above ~340C -> 880C
        const heatNorm = THREE.MathUtils.clamp((w.brakeTempC - 340) / 520, 0, 1);
        tmpGlowColor.setHSL(
          THREE.MathUtils.lerp(0.015, 0.085, heatNorm),
          1.0,
          THREE.MathUtils.lerp(0.32, 0.56, heatNorm)
        );
        rig.rotorMat.emissive.copy(tmpGlowColor);
        rig.rotorMat.emissiveIntensity = heatNorm * heatNorm * 4.2;
      }
      if (customRotorMats.length > 0) {
        const customHeatNorm = THREE.MathUtils.clamp((maxBrakeTempC - 340) / 520, 0, 1);
        tmpGlowColor.setHSL(
          THREE.MathUtils.lerp(0.015, 0.085, customHeatNorm),
          1.0,
          THREE.MathUtils.lerp(0.32, 0.56, customHeatNorm)
        );
        for (const rm of customRotorMats) {
          rm.emissive.copy(tmpGlowColor);
          rm.emissiveIntensity = customHeatNorm * customHeatNorm * 4.2;
        }
      }

      // Tail-light & layered 3D brake blades (deep crimson core -> HDR crimson bloom on braking)
      const isBraking = brake > 0.05;
      const tailVal = isBraking ? 8.2 : headlightsOn ? 1.85 : 0.24;
      tailMat.color.setRGB(tailVal, isBraking ? 0.14 : 0.018, isBraking ? 0.1 : 0.018);
      for (const tm of customTaillightMats) {
        tm.emissive.setRGB(1.0, 0.04, 0.04);
        tm.emissiveIntensity = isBraking ? 12.0 : headlightsOn ? 3.8 : 0.6;
      }
      const podVal = isBraking ? 10.8 : headlightsOn ? 1.6 : 0.18;
      brakeMat.color.setRGB(podVal, isBraking ? 0.18 : 0.015, isBraking ? 0.1 : 0.015);
      brakeBounceLight.intensity = isBraking ? 2.4 : headlightsOn ? 0.35 : 0;

      // Reverse lights
      const revVal = gear === -1 ? 4.2 : 0.12;
      reverseMat.color.setRGB(revVal, revVal, revVal);

      // Sequential turn signals when steering strongly or hazard flashers toggled in Photo Mode
      const blinkCycle = (time * 3.0) % 1;
      const activeSeg = Math.floor(blinkCycle * 4);
      const hazardsActive = hazardsBlinkOn === true;
      const leftSig = hazardsActive || steering < -0.38;
      const rightSig = hazardsActive || steering > 0.38;
      for (let seg = 0; seg < 3; seg++) {
        const segLit = hazardsActive ? true : seg <= activeSeg && activeSeg < 3;
        const lLit = leftSig && segLit;
        const rLit = rightSig && segLit;
        leftSegMats[seg].color.setRGB(lLit ? 3.8 : 0.14, lLit ? 1.5 : 0.06, 0.0);
        rightSegMats[seg].color.setRGB(rLit ? 3.8 : 0.14, rLit ? 1.5 : 0.06, 0.0);
      }
      const blinkOn = (time * 3.0) % 1 < 0.5;
      for (const bmL of customBlinkerMatsL) {
        bmL.emissive.setRGB(1.0, 0.42, 0.0);
        bmL.emissiveIntensity = leftSig && blinkOn ? 6.0 : 0.0;
      }
      for (const bmR of customBlinkerMatsR) {
        bmR.emissive.setRGB(1.0, 0.42, 0.0);
        bmR.emissiveIntensity = rightSig && blinkOn ? 6.0 : 0.0;
      }

      // Headlight DRL blades, internal projectors, SpotLights & Volumetric Cones
      const drlIntensity = headlightsOn ? 3.4 : 1.95;
      drlMat.color.setRGB(drlIntensity * 0.9, drlIntensity * 0.96, drlIntensity * 1.06);

      const projIntensity = headlightsOn ? 4.8 : 0.28;
      projectorMat.color.setRGB(projIntensity * 0.88, projIntensity * 0.95, projIntensity * 1.08);
      for (const hm of customHeadlightMats) {
        hm.emissive.setRGB(0.95, 0.96, 1.0);
        hm.emissiveIntensity = headlightsOn ? 10.0 : 2.2;
      }

      const tunnelBoost = inTunnel ? 0.85 : 0.0;
      const effNight = Math.max(nightFactor, tunnelBoost);
      const spotIntensity = headlightsOn ? 72 + effNight * 48 : 0;
      for (const spot of headlights) spot.intensity = spotIntensity;
      flareMat.opacity = headlightsOn ? 0.36 + effNight * 0.24 : 0.0;

      const coneIntensity = headlightsOn ? 0.35 + effNight * 0.65 + rainFactor * 0.3 : 0.0;
      coneHandle.setState(coneIntensity, effNight, rainFactor);
      for (const cm of volumetricCones) {
        cm.visible = headlightsOn && coneIntensity > 0.02;
      }

      // Exhaust flames on nitrous or crisp brief backfire flashes
      const flameIntensity = nitrousActive ? 1.0 : backfirePulse * 0.65;
      for (const flame of flameRigs) {
        flame.mesh.visible = flameIntensity > 0.08;
        flame.material.uniforms.uTime.value = time;
        flame.material.uniforms.uIntensity.value = flameIntensity;
        flame.material.uniforms.uNitrous.value = nitrousActive ? 1.0 : 0.0;
      }

      // Update cockpit live digital dash at ~20Hz
      dashTimer += dt;
      if (dashTimer > 0.05) {
        dashTimer = 0;
        updateDash(speedKmh, gear, rpm, maxRpm, turboPsi);
      }
    },
    dispose: () => {
      carFixReport.dispose();
      customFixReport?.dispose();
      dashTex.dispose();
      for (const g of disposables.geos) g.dispose();
      for (const m of disposables.mats) m.dispose();
    },
  };
}
