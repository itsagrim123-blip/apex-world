import * as THREE from 'three';
import { toCreasedNormals } from 'three/examples/jsm/utils/BufferGeometryUtils.js';
import { WorldEnvironmentState } from '../WorldEnvironmentState';
import {
  getBiomeBlend,
  getRoadSampleAtZ,
  getRoadSignedDistance,
  getTerrainHeight,
  type BiomeWeights,
  type RoadProximity,
  type TerrainSample,
  type WorldRoadSample,
} from '../WorldQuery';
import { mergeGeometryParts, type GeometryPart } from '../road/GeomUtils';
import { hash1D, OriginSync } from '../road/OriginSync';

const ZONE_INTERVAL_M = 2500;
const FIRST_ZONE_S = 1200;
const CONES_PER_ZONE = 14;
const MAX_ZONE_SLOTS = 2;
const MAX_CONES = MAX_ZONE_SLOTS * CONES_PER_ZONE;
const MAX_SIGNALS = 24;
const MAX_SIGNAL_LENSES = MAX_SIGNALS * 3;
const MAX_DUSK_LAMPS = 48;
const S_STEP_M = 20;
const LENS_OFFSETS_Y: readonly number[] = [0.38, 0.0, -0.38];
const BARRICADE_OFFSETS: ReadonlyArray<{ ds: number; dInset: number; yawOff: number }> = [
  { ds: -26, dInset: 2.1, yawOff: 0.14 },
  { ds: -12, dInset: 2.25, yawOff: 0.04 },
  { ds: 22, dInset: 2.0, yawOff: -0.1 },
  { ds: -30, dInset: 1.45, yawOff: Math.PI * 0.5 + 0.16 },
  { ds: -16, dInset: 2.35, yawOff: 0.0 },
];

interface ConeState {
  active: boolean;
  wasKnocked: boolean;
  knocked: boolean;
  absX: number;
  absY: number;
  absZ: number;
  vx: number;
  vy: number;
  vz: number;
  angVelX: number;
  angVelY: number;
  angVelZ: number;
  quat: THREE.Quaternion;
  hitCooldown: number;
  tipTargetAngle: number;
  tipAxisAngle: number;
  settled: boolean;
}

interface BarricadeAnchor {
  group: THREE.Group;
  absPos: THREE.Vector3;
}

interface ZoneSlot {
  assignedZoneIdx: number | null;
  zoneS: number;
  zoneAbsZ: number;
  truckGroup: THREE.Group;
  truckAbsPos: THREE.Vector3;
  arrowTrailerGroup: THREE.Group;
  arrowAbsPos: THREE.Vector3;
  barricades: BarricadeAnchor[];
  cones: ConeState[];
}

interface SignalPlacement {
  absX: number;
  absY: number;
  absZ: number;
  quat: THREE.Quaternion;
  phaseOffset: number;
  nearWorkZone: boolean;
}

function createEmptyRoadSample(): WorldRoadSample {
  return {
    absZ: 0,
    splineS: 0,
    pos: new THREE.Vector3(),
    tangent: new THREE.Vector3(0, 0, -1),
    right: new THREE.Vector3(1, 0, 0),
    normal: new THREE.Vector3(0, 1, 0),
    bankAngleRad: 0,
    asphaltWidth: 14.0,
    halfAsphaltWidth: 7.0,
    shoulderWidth: 2.2,
    vergeWidth: 1.8,
    isBridge: false,
    isTunnel: false,
    bridgeGorgeDepth: 0,
    tunnelBlend: 0,
  };
}

function createEmptyProximity(roadSample: WorldRoadSample): RoadProximity {
  return {
    signedLateral: 0,
    absLateral: 0,
    outsideAsphaltDist: 0,
    outsidePavementDist: 0,
    roadY: 0,
    bankAngleRad: 0,
    closestZ: 0,
    roadSample,
  };
}

function createEmptyTerrainSample(): TerrainSample {
  return {
    height: 0,
    normal: new THREE.Vector3(0, 1, 0),
    slope: 0,
    moisture: 0.5,
    onRoad: false,
    outsideAsphaltDist: 100,
    roadY: 0,
    isBridge: false,
    isTunnel: false,
  };
}

function createEmptyBiome(): BiomeWeights {
  return {
    coastal: 1,
    alpine: 0,
    metropolis: 0,
    desert: 0,
    primaryId: 'coastal',
    secondaryId: 'alpine',
    primaryName: '',
    blendT: 0,
    biomeProgress: 0,
    oceanFactor: 1,
    neonFactor: 0,
    curveIntensity: 0.78,
    elevationIntensity: 0.72,
  };
}

function m4(
  x: number,
  y: number,
  z: number,
  rx = 0,
  ry = 0,
  rz = 0,
  sx = 1,
  sy = 1,
  sz = 1
): THREE.Matrix4 {
  const m = new THREE.Matrix4();
  const q = new THREE.Quaternion().setFromEuler(new THREE.Euler(rx, ry, rz));
  return m.compose(new THREE.Vector3(x, y, z), q, new THREE.Vector3(sx, sy, sz));
}

function makeBeveledBlock(
  w: number,
  h: number,
  d: number,
  bevel = 0.025,
  bevelSegs = 2
): THREE.BufferGeometry {
  const b = Math.min(bevel, w * 0.22, h * 0.22, d * 0.22);
  const hw = Math.max(0.004, w * 0.5 - b);
  const hh = Math.max(0.004, h * 0.5 - b);
  const depth = Math.max(0.004, d - b * 2);

  const shape = new THREE.Shape();
  shape.moveTo(-hw, -hh);
  shape.lineTo(hw, -hh);
  shape.lineTo(hw, hh);
  shape.lineTo(-hw, hh);
  shape.closePath();

  const geo = new THREE.ExtrudeGeometry(shape, {
    depth,
    curveSegments: 3,
    bevelEnabled: true,
    bevelThickness: b,
    bevelSize: b,
    bevelSegments: bevelSegs,
  });
  geo.translate(0, 0, -depth * 0.5);
  return toCreasedNormals(geo, THREE.MathUtils.degToRad(36));
}

function buildPneumaticTireGeometry(outerR: number, width: number, rimR: number): THREE.BufferGeometry {
  const hw = width * 0.5;
  const profile: THREE.Vector2[] = [
    new THREE.Vector2(rimR * 0.35, -hw * 0.65),
    new THREE.Vector2(rimR, -hw * 0.72),
    new THREE.Vector2(rimR + (outerR - rimR) * 0.35, -hw * 0.96),
    new THREE.Vector2(outerR * 0.97, -hw * 0.92),
    new THREE.Vector2(outerR, -hw * 0.55),
    new THREE.Vector2(outerR, hw * 0.55),
    new THREE.Vector2(outerR * 0.97, hw * 0.92),
    new THREE.Vector2(rimR + (outerR - rimR) * 0.35, hw * 0.96),
    new THREE.Vector2(rimR, hw * 0.72),
    new THREE.Vector2(rimR * 0.35, hw * 0.65),
    new THREE.Vector2(rimR * 0.35, -hw * 0.65),
  ];
  const geo = new THREE.LatheGeometry(profile, 20);
  geo.rotateZ(Math.PI / 2);
  geo.computeVertexNormals();
  return geo;
}

/**
 * Builds sculpted utility service truck geometries (no raw primitive boxes):
 * beveled extruded cab + utility locker bed + chevron tailgate, lathe tires/hubs,
 * glass greenhouse, and dual amber beacon domes.
 */
function buildUtilityTruckAssets(): {
  bodyGeo: THREE.BufferGeometry;
  tireGeo: THREE.BufferGeometry;
  glassGeo: THREE.BufferGeometry;
  beaconGeo: THREE.BufferGeometry;
} {
  const bodyParts: GeometryPart[] = [];
  const tireParts: GeometryPart[] = [];
  const glassParts: GeometryPart[] = [];
  const beaconParts: GeometryPart[] = [];

  // 1. Sculpted Day-Cab Profile (extruded along X width = 1.94m)
  // Truck faces -Z: front bumper at z = -2.85, cab rear at z = -0.55
  const cabShape = new THREE.Shape();
  cabShape.moveTo(-2.78, 0.42); // front lower nose
  cabShape.lineTo(-2.82, 1.05); // grille bottom-to-top
  cabShape.lineTo(-2.62, 1.30); // hood nose curve
  cabShape.lineTo(-1.82, 1.44); // cowl base
  cabShape.lineTo(-1.42, 2.24); // raked windshield
  cabShape.lineTo(-1.26, 2.34); // roof brow
  cabShape.lineTo(-0.56, 2.32); // cab rear roof
  cabShape.lineTo(-0.52, 0.44); // cab rear bulkhead
  cabShape.closePath();

  const cabRaw = new THREE.ExtrudeGeometry(cabShape, {
    depth: 1.88,
    curveSegments: 4,
    bevelEnabled: true,
    bevelThickness: 0.06,
    bevelSize: 0.05,
    bevelSegments: 2,
  });
  cabRaw.translate(0, 0, -0.94);
  cabRaw.rotateY(-Math.PI / 2); // map shape X (which was -2.82..-0.52) -> Z (-Z front!)
  // Wait: verify rotateY(-PI/2): (x, y, z) -> (-z, y, x). So shape X = -2.82 maps to Z = -2.82 (-Z front)!
  const cabGeo = toCreasedNormals(cabRaw, THREE.MathUtils.degToRad(36));
  bodyParts.push({ geo: cabGeo, color: 0xf59e0b }); // High-vis highway amber-yellow cab

  // Cab white DOT door stripe & hood trim
  bodyParts.push({
    geo: makeBeveledBlock(2.04, 0.14, 1.05, 0.02, 2),
    matrix: m4(0, 1.02, -1.16),
    color: 0xf8fafc,
  });

  // Beveled steel front bumper + recessed radiator grille + headlight bezels
  bodyParts.push({
    geo: makeBeveledBlock(2.12, 0.30, 0.28, 0.04, 2),
    matrix: m4(0, 0.50, -2.86),
    color: 0x334155,
  });
  bodyParts.push({
    geo: makeBeveledBlock(1.24, 0.48, 0.10, 0.02, 2),
    matrix: m4(0, 0.96, -2.85),
    color: 0x1e293b,
  });
  for (const s of [-1, 1]) {
    bodyParts.push({
      geo: makeBeveledBlock(0.32, 0.18, 0.10, 0.02, 2),
      matrix: m4(s * 0.78, 0.88, -2.83),
      color: 0xe2e8f0,
    });
    // Side mirror arms & beveled mirror heads
    const mArm = new THREE.CylinderGeometry(0.016, 0.016, 0.28, 8);
    mArm.rotateZ(Math.PI / 2);
    bodyParts.push({ geo: mArm, matrix: m4(s * 1.08, 1.62, -1.64), color: 0x1f2937 });
    bodyParts.push({
      geo: makeBeveledBlock(0.09, 0.28, 0.14, 0.015, 2),
      matrix: m4(s * 1.20, 1.62, -1.64),
      color: 0x1e242c,
    });
  }

  // Chassis rails & beveled rear step bumper
  bodyParts.push({
    geo: makeBeveledBlock(1.10, 0.24, 5.20, 0.03, 2),
    matrix: m4(0, 0.48, 0.15),
    color: 0x1e242b,
  });
  bodyParts.push({
    geo: makeBeveledBlock(2.14, 0.28, 0.28, 0.035, 2),
    matrix: m4(0, 0.50, 2.74),
    color: 0x475569,
  });

  // 2. Utility Service Bed (z = -0.35..+2.68) with side tool lockers & headache rack
  bodyParts.push({
    geo: makeBeveledBlock(2.08, 0.22, 3.04, 0.03, 2),
    matrix: m4(0, 0.72, 1.16),
    color: 0x334155,
  });
  for (const s of [-1, 1]) {
    // Side utility tool cabinets (front + rear locker compartments)
    bodyParts.push({
      geo: makeBeveledBlock(0.46, 0.72, 1.44, 0.035, 2),
      matrix: m4(s * 0.84, 1.16, 0.42),
      color: 0xf8fafc,
    });
    bodyParts.push({
      geo: makeBeveledBlock(0.46, 0.72, 1.40, 0.035, 2),
      matrix: m4(s * 0.84, 1.16, 1.92),
      color: 0xf1f5f9,
    });
    // Recessed dark locker handle latches
    for (const lz of [0.42, 1.92]) {
      bodyParts.push({
        geo: makeBeveledBlock(0.05, 0.11, 0.18, 0.01, 1),
        matrix: m4(s * 1.07, 1.24, lz),
        color: 0x1e293b,
      });
    }
  }
  // Rear tailgate safety stripe chevron panel (orange & white)
  for (let stripe = -2; stripe <= 2; stripe++) {
    bodyParts.push({
      geo: makeBeveledBlock(0.36, 0.48, 0.08, 0.01, 1),
      matrix: m4(stripe * 0.36, 1.06, 2.66),
      color: Math.abs(stripe) % 2 === 0 ? 0xf97316 : 0xf8fafc,
    });
  }
  // Cab headache safety rack behind cab
  for (const s of [-1, 1]) {
    const rackPost = new THREE.CylinderGeometry(0.038, 0.038, 1.42, 10);
    bodyParts.push({ geo: rackPost, matrix: m4(s * 0.92, 1.62, -0.40), color: 0x334155 });
  }
  bodyParts.push({
    geo: makeBeveledBlock(1.94, 0.12, 0.12, 0.02, 2),
    matrix: m4(0, 2.34, -0.40),
    color: 0x334155,
  });

  // 3. Lightbar Base Frame on Cab Roof
  bodyParts.push({
    geo: makeBeveledBlock(1.48, 0.08, 0.28, 0.02, 2),
    matrix: m4(0, 2.40, -0.94),
    color: 0x1e293b,
  });

  // 4. Windshield & Side Windows
  glassParts.push({
    geo: makeBeveledBlock(1.74, 0.72, 0.08, 0.015, 2),
    matrix: m4(0, 1.84, -1.62, -0.45, 0, 0),
    color: 0x132030,
  });
  for (const s of [-1, 1]) {
    glassParts.push({
      geo: makeBeveledBlock(0.06, 0.62, 0.86, 0.01, 1),
      matrix: m4(s * 0.96, 1.82, -1.04),
      color: 0x132030,
    });
  }

  // 5. Pneumatic Commercial Tires & Alloy Hubs (front z = -1.96, rear z = +1.76)
  const wheelR = 0.44;
  const tireUnit = buildPneumaticTireGeometry(wheelR, 0.30, 0.25);
  const hubUnit = new THREE.CylinderGeometry(0.24, 0.24, 0.26, 14);
  hubUnit.rotateZ(Math.PI / 2);

  for (const wz of [-1.96, 1.76]) {
    for (const s of [-1, 1]) {
      const wx = s * 0.96;
      tireParts.push({ geo: tireUnit.clone(), matrix: m4(wx, wheelR, wz), color: 0x17191e });
      tireParts.push({ geo: hubUnit.clone(), matrix: m4(wx, wheelR, wz), color: 0xcbd5e1 });
    }
  }
  tireUnit.dispose();
  hubUnit.dispose();

  // 6. Dual Amber Roof Beacon Domes + Rear Work Strobes (with aBeaconSide attribute)
  const addBeaconDome = (x: number, y: number, z: number, r: number, h: number, sideVal: number) => {
    const dome = new THREE.CylinderGeometry(r * 0.82, r, h, 14);
    const pAttr = dome.getAttribute('position');
    const sideAttr = new Float32Array(pAttr.count);
    sideAttr.fill(sideVal);
    dome.setAttribute('aBeaconSide', new THREE.BufferAttribute(sideAttr, 1));
    dome.translate(x, y, z);
    beaconParts.push({ geo: dome, color: 0xffa619 });
  };
  addBeaconDome(-0.56, 2.52, -0.94, 0.14, 0.17, -1.0);
  addBeaconDome(0.56, 2.52, -0.94, 0.14, 0.17, 1.0);
  addBeaconDome(-0.78, 1.56, 2.66, 0.08, 0.10, -1.0);
  addBeaconDome(0.78, 1.56, 2.66, 0.08, 0.10, 1.0);

  const bodyGeo = mergeGeometryParts(bodyParts);
  const tireGeo = mergeGeometryParts(tireParts);
  const glassGeo = mergeGeometryParts(glassParts);
  const beaconGeo = mergeGeometryParts(beaconParts);

  // Preserve custom aBeaconSide attribute onto merged beaconGeo
  const bPos = beaconGeo.getAttribute('position');
  const bSides = new Float32Array(bPos.count);
  for (let i = 0; i < bPos.count; i++) {
    bSides[i] = bPos.getX(i) < 0 ? -1.0 : 1.0;
  }
  beaconGeo.setAttribute('aBeaconSide', new THREE.BufferAttribute(bSides, 1));

  for (const p of bodyParts) p.geo.dispose();
  for (const p of tireParts) p.geo.dispose();
  for (const p of glassParts) p.geo.dispose();
  for (const p of beaconParts) p.geo.dispose();

  return { bodyGeo, tireGeo, glassGeo, beaconGeo };
}

/**
 * Builds sculpted solar arrow-board trailer + display frame + tilted solar panel wing.
 */
function buildArrowBoardAssets(): {
  trailerGeo: THREE.BufferGeometry;
  screenGeo: THREE.BufferGeometry;
} {
  const parts: GeometryPart[] = [];

  // Beveled trailer chassis & tongue hitch
  parts.push({
    geo: makeBeveledBlock(1.75, 0.14, 2.15, 0.02, 2),
    matrix: m4(0, 0.44, 0),
    color: 0xf59e0b,
  });
  parts.push({
    geo: makeBeveledBlock(0.18, 0.12, 1.35, 0.02, 2),
    matrix: m4(0, 0.42, -1.55),
    color: 0x334155,
  });
  // Stabilizer outrigger jacks
  for (const s of [-1, 1]) {
    for (const jz of [-0.95, 0.95]) {
      const jack = new THREE.CylinderGeometry(0.035, 0.045, 0.46, 8);
      parts.push({ geo: jack, matrix: m4(s * 0.85, 0.23, jz), color: 0x475569 });
    }
  }
  // Trailer pneumatic tires
  const tUnit = buildPneumaticTireGeometry(0.34, 0.22, 0.19);
  for (const s of [-1, 1]) {
    parts.push({ geo: tUnit.clone(), matrix: m4(s * 0.96, 0.34, 0.1), color: 0x181a20 });
  }
  tUnit.dispose();

  // Telescoping mast + frame support
  for (const s of [-1, 1]) {
    const mast = new THREE.CylinderGeometry(0.055, 0.065, 2.15, 10);
    parts.push({ geo: mast, matrix: m4(s * 0.72, 1.48, 0.05), color: 0x334155 });
  }

  // Beveled display housing box (board center at y = 2.68m, facing +Z toward approaching traffic!)
  parts.push({
    geo: makeBeveledBlock(2.58, 1.42, 0.18, 0.03, 2),
    matrix: m4(0, 2.68, 0.05),
    color: 0x181d25,
  });

  // Top tilted photovoltaic solar panel array
  parts.push({
    geo: makeBeveledBlock(1.85, 0.06, 0.92, 0.015, 2),
    matrix: m4(0, 3.62, -0.10, 0.32, 0, 0),
    color: 0x1e3a5f,
  });
  parts.push({
    geo: makeBeveledBlock(1.92, 0.04, 0.98, 0.01, 1),
    matrix: m4(0, 3.60, -0.10, 0.32, 0, 0),
    color: 0x94a3b8,
  });

  const trailerGeo = mergeGeometryParts(parts);
  for (const p of parts) p.geo.dispose();

  // Screen quad facing +Z (oncoming driver looking toward -Z sees +Z face!)
  const screenGeo = new THREE.PlaneGeometry(2.42, 1.24);
  screenGeo.translate(0, 2.68, 0.155);

  return { trailerGeo, screenGeo };
}

/**
 * Builds sculpted Type-III striped A-frame barricade + beveled Jersey safety barricade geometries.
 */
function buildBarricadeAssets(): {
  aFrameGeo: THREE.BufferGeometry;
  jerseyGeo: THREE.BufferGeometry;
} {
  // 1. Type-III A-frame Barricade (wide 1.6m, tall 1.05m)
  const aParts: GeometryPart[] = [];
  for (const s of [-1, 1]) {
    aParts.push({
      geo: makeBeveledBlock(0.08, 1.12, 0.08, 0.012, 1),
      matrix: m4(s * 0.68, 0.54, -0.16, 0.24, 0, 0),
      color: 0xe2e8f0,
    });
    aParts.push({
      geo: makeBeveledBlock(0.08, 1.12, 0.08, 0.012, 1),
      matrix: m4(s * 0.68, 0.54, 0.16, -0.24, 0, 0),
      color: 0xe2e8f0,
    });
  }
  // Dual striped horizontal rails (orange/white safety blocks)
  for (const ry of [0.56, 0.88]) {
    for (let k = -2; k <= 2; k++) {
      aParts.push({
        geo: makeBeveledBlock(0.32, 0.18, 0.05, 0.01, 1),
        matrix: m4(k * 0.32, ry, 0.10),
        color: Math.abs(k) % 2 === 0 ? 0xf97316 : 0xf8fafc,
      });
    }
  }
  // Top amber warning light puck
  aParts.push({
    geo: new THREE.CylinderGeometry(0.075, 0.085, 0.12, 12),
    matrix: m4(0.54, 1.12, 0),
    color: 0xffa818,
  });
  const aFrameGeo = mergeGeometryParts(aParts);
  for (const p of aParts) p.geo.dispose();

  // 2. Interlocking Beveled Orange/White Safety Jersey Barricade (2.0m long)
  const jShape = new THREE.Shape();
  jShape.moveTo(-0.26, 0.0);
  jShape.lineTo(0.26, 0.0);
  jShape.lineTo(0.26, 0.12);
  jShape.lineTo(0.13, 0.32);
  jShape.lineTo(0.09, 0.86);
  jShape.lineTo(-0.09, 0.86);
  jShape.lineTo(-0.13, 0.32);
  jShape.lineTo(-0.26, 0.12);
  jShape.closePath();

  const jRaw = new THREE.ExtrudeGeometry(jShape, {
    depth: 1.95,
    curveSegments: 2,
    bevelEnabled: true,
    bevelThickness: 0.025,
    bevelSize: 0.025,
    bevelSegments: 2,
  });
  jRaw.translate(0, 0, -0.975);
  const jCreased = toCreasedNormals(jRaw, THREE.MathUtils.degToRad(36));
  const jerseyGeo = mergeGeometryParts([{ geo: jCreased, color: 0xf97316 }]);
  jCreased.dispose();

  return { aFrameGeo, jerseyGeo };
}

/**
 * Builds sculpted reflective orange traffic cone geometry with heavy black rubber base
 * and twin white retro-reflective collar stripes, centered at COM (y = 0.24m).
 */
function buildTrafficConeGeometry(): THREE.BufferGeometry {
  const parts: GeometryPart[] = [];

  // Heavy beveled rubber square/octagonal base
  parts.push({
    geo: makeBeveledBlock(0.42, 0.055, 0.42, 0.015, 2),
    matrix: m4(0, 0.028, 0),
    color: 0x181b20,
  });

  // Tapered cone shaft split into safety-orange & white reflective bands
  const bands: Array<[number, number, number, number, number]> = [
    [0.05, 0.30, 0.145, 0.112, 0xff5a14],
    [0.30, 0.42, 0.112, 0.094, 0xf8fafc],
    [0.42, 0.50, 0.094, 0.080, 0xff5a14],
    [0.50, 0.58, 0.080, 0.066, 0xf8fafc],
    [0.58, 0.74, 0.066, 0.036, 0xff5a14],
  ];
  for (const [y0, y1, rBot, rTop, col] of bands) {
    const h = y1 - y0;
    const seg = new THREE.CylinderGeometry(rTop, rBot, h, 14, 1, false);
    parts.push({ geo: seg, matrix: m4(0, (y0 + y1) * 0.5, 0), color: col });
  }

  const merged = mergeGeometryParts(parts);
  for (const p of parts) p.geo.dispose();
  // Shift origin to center of mass (y = +0.24m) so tumbling physics spins naturally
  merged.translate(0, -0.24, 0);
  return merged;
}

/**
 * Builds sculpted 3-aspect overhead signal head housing with sun visors/hoods.
 */
function buildSignalHousingGeometry(): THREE.BufferGeometry {
  const parts: GeometryPart[] = [];

  // Beveled main vertical signal chassis
  parts.push({
    geo: makeBeveledBlock(0.46, 1.32, 0.34, 0.03, 2),
    matrix: m4(0, 0, 0),
    color: 0x1e242c,
  });
  // Yellow/dark safety backplate border
  parts.push({
    geo: makeBeveledBlock(0.62, 1.46, 0.06, 0.015, 2),
    matrix: m4(0, 0, -0.15),
    color: 0x2a313c,
  });
  // Top mounting yoke/post
  const mount = new THREE.CylinderGeometry(0.05, 0.05, 0.42, 10);
  parts.push({ geo: mount, matrix: m4(0, 0.85, 0), color: 0x475569 });

  // 3 protruding half-cylinder sun visors facing +Z toward approaching drivers (top hood over lens)
  const visorGeo = new THREE.CylinderGeometry(0.15, 0.15, 0.24, 12, 1, true, -Math.PI * 0.5, Math.PI);
  visorGeo.rotateX(-Math.PI / 2);
  for (const ly of [0.38, 0.0, -0.38]) {
    parts.push({
      geo: visorGeo.clone(),
      matrix: m4(0, ly + 0.02, 0.26),
      color: 0x11161d,
    });
  }
  visorGeo.dispose();

  const merged = mergeGeometryParts(parts);
  for (const p of parts) p.geo.dispose();
  return merged;
}

function buildDuskGlowSpriteTexture(): THREE.CanvasTexture {
  const size = 96;
  const canvas = document.createElement('canvas');
  canvas.width = size;
  canvas.height = size;
  const ctx = canvas.getContext('2d')!;
  const grad = ctx.createRadialGradient(size * 0.5, size * 0.5, 2, size * 0.5, size * 0.5, size * 0.5);
  grad.addColorStop(0.0, 'rgba(255, 240, 200, 1.0)');
  grad.addColorStop(0.32, 'rgba(255, 196, 108, 0.65)');
  grad.addColorStop(0.7, 'rgba(255, 152, 58, 0.18)');
  grad.addColorStop(1.0, 'rgba(255, 130, 40, 0.0)');
  ctx.fillStyle = grad;
  ctx.fillRect(0, 0, size, size);

  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.needsUpdate = true;
  return tex;
}

/**
 * Procedural living roadside events system managing:
 * 1. Highway maintenance / construction zones (~every 2,500m from s = 1,200m) with sculpted
 *    utility truck, dual amber strobe bar, animated solar chevron arrow-board, barricades,
 *    and 14 physically knockable reflective traffic cones.
 * 2. Working animated Red/Amber/Green LED tunnel & gantry signal heads.
 * 3. Staggered dusk streetlamp ignition wave helper & warm-up ground/luminaire glow markers.
 */
export class RoadEventsSystem {
  public readonly container = new THREE.Group();
  private readonly originSync = new OriginSync();

  // Shared zone assets (disposed on cleanup)
  private readonly truckAssets: ReturnType<typeof buildUtilityTruckAssets>;
  private readonly arrowAssets: ReturnType<typeof buildArrowBoardAssets>;
  private readonly barricadeAssets: ReturnType<typeof buildBarricadeAssets>;

  private readonly truckBodyMat: THREE.MeshStandardMaterial;
  private readonly truckTireMat: THREE.MeshStandardMaterial;
  private readonly truckGlassMat: THREE.MeshStandardMaterial;
  private readonly beaconMat: THREE.ShaderMaterial;
  private readonly arrowBoardMat: THREE.ShaderMaterial;
  private readonly barricadeMat: THREE.MeshStandardMaterial;

  // Zone slots (pre-allocated zero-runtime-GC pool)
  private readonly zoneSlots: ZoneSlot[] = [];

  // Pooled 14-per-zone Knockable Cones
  private coneGeo: THREE.BufferGeometry;
  private readonly coneMat: THREE.MeshStandardMaterial;
  private readonly coneInst: THREE.InstancedMesh;
  private readonly extraConeMaterials: THREE.Material[] = [];
  private knockedConesCount = 0;

  // Working Tunnel & Gantry Signals
  private readonly signalHousingGeo: THREE.BufferGeometry;
  private readonly signalHousingMat: THREE.MeshStandardMaterial;
  private readonly signalHousingInst: THREE.InstancedMesh;
  private readonly signalLensGeo: THREE.CircleGeometry;
  private readonly signalLensMat: THREE.MeshBasicMaterial;
  private readonly signalLensInst: THREE.InstancedMesh;
  private readonly signals: SignalPlacement[] = [];
  private activeSignalCount = 0;
  private lastSignalScanU = Number.NaN;

  // Staggered Dusk Streetlamp Warm-Up Pools & Halos
  private readonly duskGlowTex: THREE.CanvasTexture;
  private readonly lampPoolGeo: THREE.PlaneGeometry;
  private readonly lampPoolMat: THREE.MeshBasicMaterial;
  private readonly lampPoolInst: THREE.InstancedMesh;
  private readonly lampHaloGeo: THREE.PlaneGeometry;
  private readonly lampHaloMat: THREE.MeshBasicMaterial;
  private readonly lampHaloInst: THREE.InstancedMesh;

  // Monotonic splineS -> absZ checkpoint cache (matches RoadSpline integration exactly)
  private readonly sAbsZCache: number[] = [0];

  // Zero-alloc scratch objects
  private readonly tmpRoad = createEmptyRoadSample();
  private readonly tmpRoadPrev = createEmptyRoadSample();
  private readonly tmpProx: RoadProximity;
  private readonly tmpTerrain = createEmptyTerrainSample();
  private readonly tmpBiome = createEmptyBiome();
  private readonly tmpMat4 = new THREE.Matrix4();
  private readonly tmpBasis = new THREE.Matrix4();
  private readonly tmpPos = new THREE.Vector3();
  private readonly tmpQuat = new THREE.Quaternion();
  private readonly tmpDeltaQuat = new THREE.Quaternion();
  private readonly tmpScale = new THREE.Vector3();
  private readonly tmpColor = new THREE.Color();
  private readonly tmpEuler = new THREE.Euler();
  private readonly tmpAxis = new THREE.Vector3();
  private readonly tmpFwd = new THREE.Vector3();
  private readonly tmpRight = new THREE.Vector3();
  private readonly tmpUp = new THREE.Vector3(0, 1, 0);
  private readonly tmpOrthoUp = new THREE.Vector3();
  private readonly tmpNegFwd = new THREE.Vector3();

  private activeZoneS: number | null = null;

  constructor() {
    this.container.name = 'RoadEventsSystem';
    this.tmpProx = createEmptyProximity(this.tmpRoad);

    // 1. Build shared materials & sculpted geometries
    this.truckAssets = buildUtilityTruckAssets();
    this.arrowAssets = buildArrowBoardAssets();
    this.barricadeAssets = buildBarricadeAssets();

    this.truckBodyMat = new THREE.MeshStandardMaterial({
      vertexColors: true,
      roughness: 0.42,
      metalness: 0.34,
    });
    this.truckTireMat = new THREE.MeshStandardMaterial({
      vertexColors: true,
      roughness: 0.78,
      metalness: 0.20,
    });
    this.truckGlassMat = new THREE.MeshStandardMaterial({
      color: 0x162231,
      roughness: 0.14,
      metalness: 0.85,
    });
    this.barricadeMat = new THREE.MeshStandardMaterial({
      vertexColors: true,
      roughness: 0.48,
      metalness: 0.16,
    });

    // Dual alternating amber strobe beacon shader
    this.beaconMat = new THREE.ShaderMaterial({
      transparent: true,
      uniforms: {
        uTime: WorldEnvironmentState.uniforms.uTime,
      },
      vertexShader: /* glsl */ `
        attribute float aBeaconSide;
        varying float vSide;
        varying vec3 vNormalView;
        void main() {
          vSide = aBeaconSide;
          vNormalView = normalize(normalMatrix * normal);
          gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
        }
      `,
      fragmentShader: /* glsl */ `
        uniform float uTime;
        varying float vSide;
        varying vec3 vNormalView;
        void main() {
          float cyc = fract(uTime * 1.85);
          float pulseL = step(cyc, 0.14) + step(0.20, cyc) * step(cyc, 0.34);
          float pulseR = step(0.50, cyc) * step(cyc, 0.64) + step(0.70, cyc) * step(cyc, 0.84);
          float beaconLit = vSide < 0.0 ? clamp(pulseL, 0.0, 1.0) : clamp(pulseR, 0.0, 1.0);
          float fresnel = 0.75 + 0.25 * abs(vNormalView.z);
          vec3 offCol = vec3(0.42, 0.22, 0.04);
          vec3 onCol = vec3(2.8, 1.55, 0.18) * fresnel;
          gl_FragColor = vec4(mix(offCol, onCol, beaconLit), 1.0);
        }
      `,
    });

    // Animated glowing solar chevron arrow-board shader (sweeping left-merge <<<)
    this.arrowBoardMat = new THREE.ShaderMaterial({
      side: THREE.FrontSide,
      uniforms: {
        uTime: WorldEnvironmentState.uniforms.uTime,
        uNightFactor: WorldEnvironmentState.uniforms.uNightFactor,
      },
      vertexShader: /* glsl */ `
        varying vec2 vUv;
        void main() {
          vUv = uv;
          gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
        }
      `,
      fragmentShader: /* glsl */ `
        uniform float uTime;
        uniform float uNightFactor;
        varying vec2 vUv;

        float chevronMask(vec2 p, vec2 center) {
          vec2 d = p - center;
          // Left-pointing chevron "<": apex at center.x - 0.10, legs flare toward +x
          float legDist = abs(abs(d.y) - (d.x + 0.08) * 1.45);
          float xBounds = step(-0.09, d.x) * step(d.x, 0.09);
          float yBounds = step(abs(d.y), 0.28);
          float stroke = 1.0 - smoothstep(0.024, 0.044, legDist);
          return stroke * xBounds * yBounds;
        }

        void main() {
          // Dot-matrix LED grid quantization
          vec2 grid = vec2(44.0, 22.0);
          vec2 cellUv = fract(vUv * grid);
          float ledDot = 1.0 - smoothstep(0.24, 0.42, length(cellUv - vec2(0.5)));

          float tCycle = fract(uTime * 1.15);
          float stage = floor(tCycle * 4.0); // 0: right, 1: right+mid, 2: all 3, 3: blink hold

          float cR = chevronMask(vUv, vec2(0.75, 0.5)) * (stage < 3.0 ? 1.0 : step(0.5, fract(uTime * 4.0)));
          float cM = chevronMask(vUv, vec2(0.50, 0.5)) * (stage >= 1.0 && stage < 3.0 ? 1.0 : (stage >= 3.0 ? step(0.5, fract(uTime * 4.0)) : 0.0));
          float cL = chevronMask(vUv, vec2(0.25, 0.5)) * (stage >= 2.0 && stage < 3.0 ? 1.0 : (stage >= 3.0 ? step(0.5, fract(uTime * 4.0)) : 0.0));

          // Corner caution dots
          float cornerFlash = step(0.5, fract(uTime * 2.0));
          float cDot = (
            (1.0 - smoothstep(0.03, 0.05, length(vUv - vec2(0.08, 0.86)))) +
            (1.0 - smoothstep(0.03, 0.05, length(vUv - vec2(0.92, 0.86))))
          ) * cornerFlash;

          float litMask = clamp(max(max(cR, cM), max(cL, cDot)), 0.0, 1.0) * ledDot;
          vec3 bg = vec3(0.05, 0.055, 0.065);
          float boost = mix(2.2, 2.9, uNightFactor);
          vec3 amberLed = vec3(1.0, 0.62, 0.06) * boost;
          vec3 col = mix(bg, amberLed, litMask);
          gl_FragColor = vec4(col, 1.0);
        }
      `,
    });

    // 2. Pre-allocate 2 reusable maintenance zone slots (zero runtime allocations)
    for (let s = 0; s < MAX_ZONE_SLOTS; s++) {
      const truckGroup = new THREE.Group();
      truckGroup.name = `MaintenanceUtilityTruck_${s}`;
      const bodyMesh = new THREE.Mesh(this.truckAssets.bodyGeo, this.truckBodyMat);
      bodyMesh.castShadow = true;
      bodyMesh.receiveShadow = true;
      const tireMesh = new THREE.Mesh(this.truckAssets.tireGeo, this.truckTireMat);
      tireMesh.castShadow = true;
      const glassMesh = new THREE.Mesh(this.truckAssets.glassGeo, this.truckGlassMat);
      const beaconMesh = new THREE.Mesh(this.truckAssets.beaconGeo, this.beaconMat);
      truckGroup.add(bodyMesh, tireMesh, glassMesh, beaconMesh);
      truckGroup.visible = false;
      this.container.add(truckGroup);

      const arrowTrailerGroup = new THREE.Group();
      arrowTrailerGroup.name = `SolarArrowBoard_${s}`;
      const trailerMesh = new THREE.Mesh(this.arrowAssets.trailerGeo, this.truckBodyMat);
      trailerMesh.castShadow = true;
      trailerMesh.receiveShadow = true;
      const screenMesh = new THREE.Mesh(this.arrowAssets.screenGeo, this.arrowBoardMat);
      arrowTrailerGroup.add(trailerMesh, screenMesh);
      arrowTrailerGroup.visible = false;
      this.container.add(arrowTrailerGroup);

      const barricades: BarricadeAnchor[] = [];
      for (let b = 0; b < 5; b++) {
        const isJersey = b >= 3;
        const g = new THREE.Group();
        const m = new THREE.Mesh(
          isJersey ? this.barricadeAssets.jerseyGeo : this.barricadeAssets.aFrameGeo,
          this.barricadeMat
        );
        m.castShadow = true;
        m.receiveShadow = true;
        g.add(m);
        g.visible = false;
        this.container.add(g);
        barricades.push({ group: g, absPos: new THREE.Vector3() });
      }

      const cones: ConeState[] = [];
      for (let c = 0; c < CONES_PER_ZONE; c++) {
        cones.push({
          active: false,
          wasKnocked: false,
          knocked: false,
          absX: 0,
          absY: 0,
          absZ: 0,
          vx: 0,
          vy: 0,
          vz: 0,
          angVelX: 0,
          angVelY: 0,
          angVelZ: 0,
          quat: new THREE.Quaternion(),
          hitCooldown: 0,
          tipTargetAngle: 1.32,
          tipAxisAngle: 0,
          settled: false,
        });
      }

      this.zoneSlots.push({
        assignedZoneIdx: null,
        zoneS: 0,
        zoneAbsZ: 0,
        truckGroup,
        truckAbsPos: new THREE.Vector3(),
        arrowTrailerGroup,
        arrowAbsPos: new THREE.Vector3(),
        barricades,
        cones,
      });
    }

    // 3. Pooled Knockable Traffic Cones InstancedMesh
    this.coneGeo = buildTrafficConeGeometry();
    this.coneMat = new THREE.MeshStandardMaterial({
      vertexColors: true,
      roughness: 0.44,
      metalness: 0.08,
    });
    this.coneInst = new THREE.InstancedMesh(this.coneGeo, this.coneMat, MAX_CONES);
    this.coneInst.frustumCulled = false;
    this.coneInst.castShadow = true;
    this.coneInst.receiveShadow = true;
    this.coneInst.count = 0;
    this.coneInst.visible = false;
    this.container.add(this.coneInst);

    // 4. Working Tunnel & Gantry LED Signal Heads
    this.signalHousingGeo = buildSignalHousingGeometry();
    this.signalHousingMat = new THREE.MeshStandardMaterial({
      vertexColors: true,
      roughness: 0.45,
      metalness: 0.55,
    });
    this.signalHousingInst = new THREE.InstancedMesh(
      this.signalHousingGeo,
      this.signalHousingMat,
      MAX_SIGNALS
    );
    this.signalHousingInst.frustumCulled = false;
    this.signalHousingInst.count = 0;
    this.signalHousingInst.visible = false;
    this.container.add(this.signalHousingInst);

    this.signalLensGeo = new THREE.CircleGeometry(0.12, 16);
    this.signalLensMat = new THREE.MeshBasicMaterial({
      color: 0xffffff,
      toneMapped: false,
    });
    this.signalLensInst = new THREE.InstancedMesh(
      this.signalLensGeo,
      this.signalLensMat,
      MAX_SIGNAL_LENSES
    );
    this.signalLensInst.frustumCulled = false;
    this.signalLensInst.setColorAt(0, new THREE.Color(1, 1, 1));
    this.signalLensInst.count = 0;
    this.signalLensInst.visible = false;
    this.container.add(this.signalLensInst);

    for (let i = 0; i < MAX_SIGNALS; i++) {
      this.signals.push({
        absX: 0,
        absY: 0,
        absZ: 0,
        quat: new THREE.Quaternion(),
        phaseOffset: 0,
        nearWorkZone: false,
      });
    }

    // 5. Staggered Dusk Streetlamp Warm-Up Pools & Strike Flares
    this.duskGlowTex = buildDuskGlowSpriteTexture();
    this.lampPoolGeo = new THREE.PlaneGeometry(11.5, 12.5);
    this.lampPoolGeo.rotateX(-Math.PI / 2);
    this.lampPoolMat = new THREE.MeshBasicMaterial({
      map: this.duskGlowTex,
      transparent: true,
      opacity: 0.36,
      depthWrite: false,
      blending: THREE.AdditiveBlending,
      polygonOffset: true,
      polygonOffsetFactor: -2,
      polygonOffsetUnits: -2,
    });
    this.lampPoolInst = new THREE.InstancedMesh(this.lampPoolGeo, this.lampPoolMat, MAX_DUSK_LAMPS);
    this.lampPoolInst.frustumCulled = false;
    this.lampPoolInst.setColorAt(0, new THREE.Color(1, 0.7, 0.35));
    this.lampPoolInst.count = 0;
    this.lampPoolInst.visible = false;
    this.container.add(this.lampPoolInst);

    this.lampHaloGeo = new THREE.PlaneGeometry(4.2, 4.2);
    this.lampHaloMat = new THREE.MeshBasicMaterial({
      map: this.duskGlowTex,
      transparent: true,
      opacity: 0.55,
      depthWrite: false,
      blending: THREE.AdditiveBlending,
      side: THREE.DoubleSide,
    });
    this.lampHaloInst = new THREE.InstancedMesh(this.lampHaloGeo, this.lampHaloMat, MAX_DUSK_LAMPS);
    this.lampHaloInst.frustumCulled = false;
    this.lampHaloInst.setColorAt(0, new THREE.Color(1, 0.75, 0.4));
    this.lampHaloInst.count = 0;
    this.lampHaloInst.visible = false;
    this.container.add(this.lampHaloInst);
  }

  /**
   * Computes exact RoadSpline-compatible `absZ` for spline arc-length `targetS` using cached 20m checkpoints.
   */
  private getAbsZForSplineS(targetS: number): number {
    if (targetS <= 0) return -targetS;
    const targetIdx = Math.ceil(targetS / S_STEP_M) + 1;
    while (this.sAbsZCache.length <= targetIdx) {
      const prevZ = this.sAbsZCache[this.sAbsZCache.length - 1];
      const sp0 = getRoadSampleAtZ(prevZ, this.tmpRoad);
      const midZ = prevZ + sp0.tangent.z * (S_STEP_M * 0.5);
      const spMid = getRoadSampleAtZ(midZ, this.tmpRoadPrev);
      this.sAbsZCache.push(prevZ + spMid.tangent.z * S_STEP_M);
    }
    const fIdx = targetS / S_STEP_M;
    const i0 = Math.floor(fIdx);
    const t = fIdx - i0;
    return THREE.MathUtils.lerp(this.sAbsZCache[i0], this.sAbsZCache[i0 + 1], t);
  }

  private getZoneSplineS(zoneIdx: number): number {
    const baseS = FIRST_ZONE_S + zoneIdx * ZONE_INTERVAL_M;
    const absZ = this.getAbsZForSplineS(baseS);
    const sp = getRoadSampleAtZ(absZ, this.tmpRoad);
    if (sp.isTunnel || sp.tunnelBlend > 0.2) {
      return baseS + 380;
    }
    return baseS;
  }

  private buildRoadAlignedQuat(
    tangent: THREE.Vector3,
    upVec: THREE.Vector3,
    out: THREE.Quaternion
  ): THREE.Quaternion {
    this.tmpFwd.copy(tangent).normalize();
    this.tmpRight.crossVectors(this.tmpFwd, upVec);
    if (this.tmpRight.lengthSq() < 1e-6) this.tmpRight.set(1, 0, 0);
    else this.tmpRight.normalize();
    this.tmpOrthoUp.crossVectors(this.tmpRight, this.tmpFwd).normalize();
    this.tmpNegFwd.copy(this.tmpFwd).negate();
    this.tmpBasis.makeBasis(this.tmpRight, this.tmpOrthoUp, this.tmpNegFwd);
    return out.setFromRotationMatrix(this.tmpBasis);
  }

  private populateZoneSlot(slot: ZoneSlot, zoneIdx: number, zoneS: number): void {
    slot.assignedZoneIdx = zoneIdx;
    slot.zoneS = zoneS;
    slot.zoneAbsZ = this.getAbsZForSplineS(zoneS);

    // 1. Utility Service Truck parked cleanly on outer right lane / shoulder
    const truckZ = this.getAbsZForSplineS(zoneS + 4);
    const spTruck = getRoadSampleAtZ(truckZ, this.tmpRoad);
    const truckD = spTruck.halfAsphaltWidth - (spTruck.isBridge ? 1.15 : 0.65);
    slot.truckAbsPos.set(
      spTruck.pos.x + spTruck.right.x * truckD,
      spTruck.pos.y + spTruck.right.y * truckD,
      spTruck.pos.z + spTruck.right.z * truckD
    );
    this.buildRoadAlignedQuat(spTruck.tangent, spTruck.normal, slot.truckGroup.quaternion);
    slot.truckGroup.visible = true;

    // 2. Solar Arrow-Board Trailer ~38m ahead of truck directing merge cleanly left
    const arrowZ = this.getAbsZForSplineS(zoneS - 38);
    const spArrow = getRoadSampleAtZ(arrowZ, this.tmpRoad);
    const arrowD = spArrow.halfAsphaltWidth - (spArrow.isBridge ? 1.0 : 0.55);
    slot.arrowAbsPos.set(
      spArrow.pos.x + spArrow.right.x * arrowD,
      spArrow.pos.y + spArrow.right.y * arrowD,
      spArrow.pos.z + spArrow.right.z * arrowD
    );
    this.buildRoadAlignedQuat(spArrow.tangent, spArrow.normal, slot.arrowTrailerGroup.quaternion);
    slot.arrowTrailerGroup.visible = true;

    // 3. 5 Barricades (3 Type-III A-frame + 2 Jersey safety barricades)
    for (let b = 0; b < slot.barricades.length; b++) {
      const bar = slot.barricades[b];
      const spec = BARRICADE_OFFSETS[b];
      const bz = this.getAbsZForSplineS(zoneS + spec.ds);
      const spB = getRoadSampleAtZ(bz, this.tmpRoad);
      const bd = spB.halfAsphaltWidth - (spB.isBridge ? spec.dInset + 0.25 : spec.dInset);
      bar.absPos.set(
        spB.pos.x + spB.right.x * bd,
        spB.pos.y + spB.right.y * bd,
        spB.pos.z + spB.right.z * bd
      );
      this.buildRoadAlignedQuat(spB.tangent, spB.normal, this.tmpQuat);
      this.tmpDeltaQuat.setFromAxisAngle(this.tmpUp, spec.yawOff);
      bar.group.quaternion.copy(this.tmpQuat).multiply(this.tmpDeltaQuat);
      bar.group.visible = true;
    }

    // 4. 14 Physically Knockable Reflective Orange Traffic Cones along merge taper
    for (let c = 0; c < CONES_PER_ZONE; c++) {
      const cone = slot.cones[c];
      // Cones 0..8 form diagonal merge taper (-90m..-28m); Cones 9..13 line buffer (-20m..+24m)
      const isTaper = c < 9;
      const coneS = isTaper
        ? zoneS - 90 + (c / 8) * 62
        : zoneS - 20 + ((c - 9) / 4) * 44;
      const cz = this.getAbsZForSplineS(coneS);
      const spC = getRoadSampleAtZ(cz, this.tmpRoad);

      const outerD = spC.halfAsphaltWidth + (spC.isBridge ? 0.25 : 0.75);
      const innerD = spC.halfAsphaltWidth - (spC.isBridge ? 2.35 : 1.95);
      const taperT = isTaper ? c / 8 : 1.0;
      const cd = THREE.MathUtils.lerp(outerD, innerD, taperT);

      cone.active = true;
      cone.wasKnocked = false;
      cone.knocked = false;
      cone.settled = false;
      cone.hitCooldown = 0;
      cone.vx = 0;
      cone.vy = 0;
      cone.vz = 0;
      cone.angVelX = 0;
      cone.angVelY = 0;
      cone.angVelZ = 0;
      cone.absX = spC.pos.x + spC.right.x * cd;
      cone.absY = spC.pos.y + spC.right.y * cd + 0.24;
      cone.absZ = spC.pos.z + spC.right.z * cd;
      this.buildRoadAlignedQuat(spC.tangent, spC.normal, cone.quat);
    }
  }

  private clearZoneSlot(slot: ZoneSlot): void {
    slot.assignedZoneIdx = null;
    slot.truckGroup.visible = false;
    slot.arrowTrailerGroup.visible = false;
    for (let b = 0; b < slot.barricades.length; b++) {
      slot.barricades[b].group.visible = false;
    }
    for (let c = 0; c < slot.cones.length; c++) {
      slot.cones[c].active = false;
    }
  }

  /**
   * Returns deterministic per-pole dusk ignition power [0..1], color warmth [0..1],
   * and ballast arc-strike flicker state across `nightFactor` in 0.25..0.65.
   */
  public getStreetlampIgnitionState(
    poleIndex: number,
    nightFactor: number,
    timeSec: number
  ): { power: number; warmColorMix: number; isFlickering: boolean } {
    if (nightFactor <= 0.25) {
      return { power: 0, warmColorMix: 0, isFlickering: false };
    }
    if (nightFactor >= 0.65) {
      return { power: 1, warmColorMix: 1, isFlickering: false };
    }

    const jitter = hash1D(poleIndex * 1.73 + 0.37);
    const groupWave = ((Math.abs(poleIndex) % 5) / 5) * 0.09;
    const tOn = 0.25 + jitter * 0.22 + groupWave; // spreads pole turn-ons across 0.25..0.56
    const rampSpan = 0.09;

    const progress = THREE.MathUtils.clamp((nightFactor - tOn) / rampSpan, 0, 1);
    if (progress <= 0) {
      return { power: 0, warmColorMix: 0, isFlickering: false };
    }

    const smoothP = progress * progress * (3 - 2 * progress);
    const strikeWindow = progress > 0.04 && progress < 0.72;
    let flickerMul = 1.0;
    let isFlickering = false;
    if (strikeWindow) {
      const f =
        Math.sin(timeSec * 29.0 + poleIndex * 13.7) *
        Math.cos(timeSec * 11.3 + poleIndex * 5.1);
      if (f > 0.25) {
        flickerMul = 0.35 + (1.0 - progress) * 0.25;
        isFlickering = true;
      }
    }

    const warmColorMix = THREE.MathUtils.smoothstep(progress, 0.15, 0.95);
    const power = THREE.MathUtils.clamp(smoothP * flickerMul, 0, 1);
    return { power, warmColorMix, isFlickering };
  }

  public onOriginShift(offset: THREE.Vector3): void {
    this.originSync.recordOriginShift(offset);
    this.container.position.sub(offset);
  }

  public reset(): void {
    this.originSync.reset();
    this.container.position.set(0, 0, 0);
    this.knockedConesCount = 0;
    this.activeZoneS = null;
    this.lastSignalScanU = Number.NaN;
    this.activeSignalCount = 0;
    for (let s = 0; s < this.zoneSlots.length; s++) {
      this.clearZoneSlot(this.zoneSlots[s]);
    }
    this.coneInst.count = 0;
    this.coneInst.visible = false;
    this.signalHousingInst.count = 0;
    this.signalHousingInst.visible = false;
    this.signalLensInst.count = 0;
    this.signalLensInst.visible = false;
    this.lampPoolInst.count = 0;
    this.lampPoolInst.visible = false;
    this.lampHaloInst.count = 0;
    this.lampHaloInst.visible = false;
  }

  public getDebugStats(): { activeZoneS: number | null; knockedCones: number } {
    return {
      activeZoneS: this.activeZoneS,
      knockedCones: this.knockedConesCount,
    };
  }

  public update(
    dt: number,
    playerS: number,
    absCarPos: THREE.Vector3,
    carVel: THREE.Vector3,
    carYaw: number,
    worldOffset: THREE.Vector3,
    nightFactor: number
  ): void {
    this.container.position.set(0, 0, 0);
    const safeDt = Math.min(0.05, Math.max(0.001, dt));
    const timeSec = WorldEnvironmentState.uniforms.uTime.value;

    this.updateMaintenanceZones(safeDt, playerS, absCarPos, carVel, carYaw, worldOffset);
    this.updateTunnelAndGantrySignals(absCarPos, worldOffset, timeSec);
    this.updateDuskStreetlampWaves(absCarPos, worldOffset, nightFactor, timeSec);
  }

  private updateMaintenanceZones(
    dt: number,
    playerS: number,
    absCarPos: THREE.Vector3,
    carVel: THREE.Vector3,
    carYaw: number,
    worldOffset: THREE.Vector3
  ): void {
    const minZoneS = playerS - 260;
    const maxZoneS = playerS + 780;

    // Retire zones outside active streaming window
    for (let s = 0; s < this.zoneSlots.length; s++) {
      const slot = this.zoneSlots[s];
      if (slot.assignedZoneIdx !== null) {
        if (slot.zoneS < minZoneS - 120 || slot.zoneS > maxZoneS + 120) {
          this.clearZoneSlot(slot);
        }
      }
    }

    // Stream zones ~every 2,500m (first around 1,200m, then 3,700m, 6,200m...)
    const startIdx = Math.max(0, Math.floor((minZoneS - FIRST_ZONE_S) / ZONE_INTERVAL_M));
    const endIdx = Math.max(0, Math.floor((maxZoneS - FIRST_ZONE_S) / ZONE_INTERVAL_M) + 1);

    for (let zIdx = startIdx; zIdx <= endIdx; zIdx++) {
      const zS = this.getZoneSplineS(zIdx);
      if (zS < minZoneS || zS > maxZoneS) continue;

      let alreadyLoaded = false;
      let freeSlot: ZoneSlot | null = null;
      for (let s = 0; s < this.zoneSlots.length; s++) {
        const slot = this.zoneSlots[s];
        if (slot.assignedZoneIdx === zIdx) {
          alreadyLoaded = true;
          break;
        }
        if (slot.assignedZoneIdx === null && !freeSlot) {
          freeSlot = slot;
        }
      }

      if (!alreadyLoaded && freeSlot) {
        this.populateZoneSlot(freeSlot, zIdx, zS);
      }
    }

    // Determine nearest active zone S for debug stats & sync scene-local positions
    let bestZoneS: number | null = null;
    let bestDistS = Infinity;

    // Car forward & right unit vectors for OBB cone collision
    const sinY = Math.sin(carYaw);
    const cosY = Math.cos(carYaw);
    const carFwdX = -sinY;
    const carFwdZ = -cosY;
    const carRightX = cosY;
    const carRightZ = -sinY;
    const carSpeed = Math.hypot(carVel.x, carVel.z);

    let coneOutIdx = 0;

    for (let s = 0; s < this.zoneSlots.length; s++) {
      const slot = this.zoneSlots[s];
      if (slot.assignedZoneIdx === null) continue;

      const ds = Math.abs(slot.zoneS - playerS);
      if (ds < bestDistS) {
        bestDistS = ds;
        bestZoneS = slot.zoneS;
      }

      slot.truckGroup.position.copy(slot.truckAbsPos).sub(worldOffset);
      slot.arrowTrailerGroup.position.copy(slot.arrowAbsPos).sub(worldOffset);
      for (let b = 0; b < slot.barricades.length; b++) {
        const bar = slot.barricades[b];
        bar.group.position.copy(bar.absPos).sub(worldOffset);
      }

      // Cone collision & rigid-body tumble physics
      for (let c = 0; c < slot.cones.length; c++) {
        const cone = slot.cones[c];
        if (!cone.active) continue;

        if (cone.hitCooldown > 0) {
          cone.hitCooldown = Math.max(0, cone.hitCooldown - dt);
        }

        // Player car OBB vs cone check
        if (cone.hitCooldown <= 0) {
          const rx = cone.absX - absCarPos.x;
          const ry = cone.absY - (absCarPos.y + 0.45);
          const rz = cone.absZ - absCarPos.z;
          const localRight = rx * carRightX + rz * carRightZ;
          const localFwd = rx * carFwdX + rz * carFwdZ;

          const halfCarW = 1.04 + 0.22;
          const halfCarL = 2.38 + 0.22;
          if (Math.abs(localRight) < halfCarW && Math.abs(localFwd) < halfCarL && Math.abs(ry) < 1.35) {
            const sideSign = localRight >= 0 ? 1 : -1;
            const hitSpeed = Math.max(6.5, carSpeed);
            const scatterLat = sideSign * (2.6 + hash1D(c * 7.3 + s) * 4.5);
            const loftY = THREE.MathUtils.clamp(2.4 + hitSpeed * 0.16, 2.5, 7.6);

            cone.vx = carVel.x * 1.14 + carRightX * scatterLat + carFwdX * (hitSpeed * 0.22);
            cone.vz = carVel.z * 1.14 + carRightZ * scatterLat + carFwdZ * (hitSpeed * 0.22);
            cone.vy = loftY;

            // Angular tumble proportional to impact speed & lever arm
            const spinMag = THREE.MathUtils.clamp(hitSpeed * 0.65, 8.0, 26.0);
            cone.angVelX = (hash1D(c * 3.1) - 0.5) * spinMag * 1.8;
            cone.angVelY = sideSign * spinMag * 0.7;
            cone.angVelZ = -sideSign * spinMag * 1.4;
            cone.tipAxisAngle = Math.atan2(cone.vz, cone.vx);

            cone.knocked = true;
            cone.settled = false;
            cone.hitCooldown = 0.24;
            if (!cone.wasKnocked) {
              cone.wasKnocked = true;
              this.knockedConesCount++;
            }
          }
        }

        if (cone.knocked && !cone.settled) {
          cone.vy -= 9.81 * dt;
          cone.absX += cone.vx * dt;
          cone.absY += cone.vy * dt;
          cone.absZ += cone.vz * dt;

          // Incremental 3D tumble rotation
          const angMag = Math.hypot(cone.angVelX, cone.angVelY, cone.angVelZ);
          if (angMag > 0.01) {
            this.tmpAxis.set(cone.angVelX, cone.angVelY, cone.angVelZ).divideScalar(angMag);
            this.tmpDeltaQuat.setFromAxisAngle(this.tmpAxis, angMag * dt);
            cone.quat.premultiply(this.tmpDeltaQuat).normalize();
          }

          // Road / terrain ground contact & bounce
          const prox = getRoadSignedDistance(cone.absX, cone.absZ, this.tmpProx);
          let groundY = prox.roadY;
          if (prox.outsideAsphaltDist > 0.3 && !prox.roadSample.isBridge) {
            const terr = getTerrainHeight(cone.absX, cone.absZ, this.tmpTerrain);
            groundY = terr.height;
          }

          const restCenterY = groundY + 0.16;
          if (cone.absY <= restCenterY) {
            cone.absY = restCenterY;
            if (cone.vy < -1.25) {
              cone.vy = -cone.vy * 0.42;
              cone.vx *= 0.74;
              cone.vz *= 0.74;
              cone.angVelX *= 0.72;
              cone.angVelY *= 0.72;
              cone.angVelZ *= 0.72;
            } else {
              cone.vy = 0;
              const slideDecay = Math.exp(-4.8 * dt);
              cone.vx *= slideDecay;
              cone.vz *= slideDecay;
              const spinDecay = Math.exp(-4.2 * dt);
              cone.angVelX *= spinDecay;
              cone.angVelY *= spinDecay;
              cone.angVelZ *= spinDecay;

              // Gently relax onto side-lying posture on pavement
              this.tmpEuler.set(
                Math.sin(cone.tipAxisAngle) * cone.tipTargetAngle,
                cone.tipAxisAngle,
                Math.cos(cone.tipAxisAngle) * cone.tipTargetAngle
              );
              this.tmpDeltaQuat.setFromEuler(this.tmpEuler);
              cone.quat.slerp(this.tmpDeltaQuat, Math.min(1, dt * 6.0));

              if (Math.hypot(cone.vx, cone.vz) < 0.08 && angMag < 0.35) {
                cone.vx = 0;
                cone.vz = 0;
                cone.settled = true;
              }
            }
          }
        }

        if (coneOutIdx < MAX_CONES) {
          this.tmpPos.set(
            cone.absX - worldOffset.x,
            cone.absY - worldOffset.y,
            cone.absZ - worldOffset.z
          );
          this.tmpScale.setScalar(1.0);
          this.tmpMat4.compose(this.tmpPos, cone.quat, this.tmpScale);
          this.coneInst.setMatrixAt(coneOutIdx++, this.tmpMat4);
        }
      }
    }

    this.activeZoneS = bestZoneS;
    this.coneInst.count = coneOutIdx;
    this.coneInst.visible = coneOutIdx > 0;
    if (coneOutIdx > 0) {
      this.coneInst.instanceMatrix.needsUpdate = true;
    }
  }

  private updateTunnelAndGantrySignals(
    absCarPos: THREE.Vector3,
    worldOffset: THREE.Vector3,
    timeSec: number
  ): void {
    const playerU = Math.max(0, -absCarPos.z);

    // Rescan signal placements whenever player advances/teleports > 25m
    if (Number.isNaN(this.lastSignalScanU) || Math.abs(playerU - this.lastSignalScanU) > 25) {
      this.lastSignalScanU = playerU;
      let count = 0;
      const minU = Math.max(60, Math.floor((playerU - 140) / 20) * 20);
      const maxU = minU + 860;

      let prevIsTunnel = getRoadSampleAtZ(-minU, this.tmpRoadPrev).isTunnel;

      for (let u = minU + 20; u <= maxU && count < MAX_SIGNALS - 1; u += 20) {
        const sp = getRoadSampleAtZ(-u, this.tmpRoad);
        const biome = getBiomeBlend(sp.absZ, this.tmpBiome);

        // A. Tunnel Portal Entry Signals (~35m ahead of tunnel portal, dual overhead lane aspects)
        if (!prevIsTunnel && sp.isTunnel) {
          const preZ = -(u - 35);
          const spPre = getRoadSampleAtZ(preZ, this.tmpRoadPrev);
          this.buildRoadAlignedQuat(spPre.tangent, this.tmpUp, this.tmpQuat);
          for (const lx of [1.85, 5.05]) {
            if (count >= MAX_SIGNALS) break;
            const sig = this.signals[count++];
            sig.absX = spPre.pos.x + spPre.right.x * lx;
            sig.absY = spPre.pos.y + spPre.right.y * lx + 6.35;
            sig.absZ = spPre.pos.z + spPre.right.z * lx;
            sig.quat.copy(this.tmpQuat);
            sig.phaseOffset = (u * 0.013 + lx) % 10;
            sig.nearWorkZone = false;
          }
        }

        // B. Highway Overhead Gantry Signals (every 1,800m matching sign gantries, + 900m in Metropolis)
        const isMetroGantry = biome.metropolis > 0.45 && !sp.isTunnel && !sp.isBridge && Math.round(u) % 900 === 0;
        const isMainGantry = u >= 400 && !sp.isTunnel && !sp.isBridge && Math.round(u) % 1800 === 0;
        if (isMainGantry || isMetroGantry) {
          this.buildRoadAlignedQuat(sp.tangent, this.tmpUp, this.tmpQuat);
          for (const lx of [-2.4, 2.4]) {
            if (count >= MAX_SIGNALS) break;
            const sig = this.signals[count++];
            sig.absX = sp.pos.x + sp.right.x * lx;
            sig.absY = sp.pos.y + sp.right.y * lx + 6.38;
            sig.absZ = sp.pos.z + sp.right.z * lx;
            sig.quat.copy(this.tmpQuat);
            sig.phaseOffset = (u * 0.007 + lx) % 10;
            sig.nearWorkZone =
              this.activeZoneS !== null && Math.abs(u - this.activeZoneS) < 420;
          }
        }

        prevIsTunnel = sp.isTunnel;
      }

      this.activeSignalCount = count;
    }

    if (this.activeSignalCount === 0) {
      this.signalHousingInst.count = 0;
      this.signalHousingInst.visible = false;
      this.signalLensInst.count = 0;
      this.signalLensInst.visible = false;
      return;
    }

    let lensIdx = 0;

    for (let i = 0; i < this.activeSignalCount; i++) {
      const sig = this.signals[i];
      this.tmpPos.set(
        sig.absX - worldOffset.x,
        sig.absY - worldOffset.y,
        sig.absZ - worldOffset.z
      );
      this.tmpScale.setScalar(1.0);
      this.tmpMat4.compose(this.tmpPos, sig.quat, this.tmpScale);
      this.signalHousingInst.setMatrixAt(i, this.tmpMat4);

      // Realistic highway traffic signal phase cycle (long green -> amber -> brief red, or pulsing amber near work zone)
      const cyc = (timeSec * 0.08 + sig.phaseOffset) % 1.0;
      let activeAspect = 2; // Green
      if (sig.nearWorkZone) {
        activeAspect = Math.floor(timeSec * 1.8) % 2 === 0 ? 1 : -1; // Flashing amber warning
      } else if (cyc > 0.78 && cyc <= 0.88) {
        activeAspect = 1; // Amber
      } else if (cyc > 0.88) {
        activeAspect = 0; // Red
      }

      for (let a = 0; a < 3; a++) {
        this.tmpAxis.set(0, LENS_OFFSETS_Y[a], 0.175).applyQuaternion(sig.quat);
        this.tmpScale.setScalar(1.0);
        this.tmpMat4.compose(
          this.tmpPos.set(
            sig.absX - worldOffset.x + this.tmpAxis.x,
            sig.absY - worldOffset.y + this.tmpAxis.y,
            sig.absZ - worldOffset.z + this.tmpAxis.z
          ),
          sig.quat,
          this.tmpScale
        );
        this.signalLensInst.setMatrixAt(lensIdx, this.tmpMat4);

        const isOn = activeAspect === a;
        if (a === 0) {
          this.tmpColor.setRGB(isOn ? 2.4 : 0.12, isOn ? 0.16 : 0.03, isOn ? 0.12 : 0.03);
        } else if (a === 1) {
          this.tmpColor.setRGB(isOn ? 2.5 : 0.12, isOn ? 1.45 : 0.08, isOn ? 0.12 : 0.02);
        } else {
          this.tmpColor.setRGB(isOn ? 0.22 : 0.03, isOn ? 2.3 : 0.11, isOn ? 0.85 : 0.05);
        }
        this.signalLensInst.setColorAt(lensIdx, this.tmpColor);
        lensIdx++;
      }
    }

    this.signalHousingInst.count = this.activeSignalCount;
    this.signalHousingInst.visible = true;
    this.signalHousingInst.instanceMatrix.needsUpdate = true;

    this.signalLensInst.count = lensIdx;
    this.signalLensInst.visible = true;
    this.signalLensInst.instanceMatrix.needsUpdate = true;
    if (this.signalLensInst.instanceColor) this.signalLensInst.instanceColor.needsUpdate = true;
  }

  private updateDuskStreetlampWaves(
    absCarPos: THREE.Vector3,
    worldOffset: THREE.Vector3,
    nightFactor: number,
    timeSec: number
  ): void {
    // Only render subtle dusk warm-up waves across nightFactor 0.24..0.68
    if (nightFactor < 0.24 || nightFactor > 0.68) {
      this.lampPoolInst.count = 0;
      this.lampPoolInst.visible = false;
      this.lampHaloInst.count = 0;
      this.lampHaloInst.visible = false;
      return;
    }

    const duskEnvelope =
      THREE.MathUtils.smoothstep(nightFactor, 0.24, 0.34) *
      (1.0 - THREE.MathUtils.smoothstep(nightFactor, 0.56, 0.68));

    const playerU = Math.max(40, -absCarPos.z);
    const startU = Math.max(40, Math.floor((playerU - 120) / 40) * 40);
    let outIdx = 0;

    for (let u = startU; u <= startU + 640 && outIdx < MAX_DUSK_LAMPS; u += 40) {
      const sp = getRoadSampleAtZ(-u, this.tmpRoad);
      if (sp.isTunnel || sp.tunnelBlend > 0.35) continue;

      const poleIndex = Math.round(u / 40);
      const state = this.getStreetlampIgnitionState(poleIndex, nightFactor, timeSec);
      if (state.power <= 0.02) continue;

      const biome = getBiomeBlend(sp.absZ, this.tmpBiome);
      const isMetro = biome.metropolis > 0.42;
      const side = poleIndex % 2 === 0 ? -1 : 1;
      const poolD = isMetro ? 0 : side * (sp.halfAsphaltWidth * 0.52);
      const bulbD = isMetro ? 0 : side * (sp.halfAsphaltWidth + sp.shoulderWidth + 0.65 - 2.62);

      const powerVis = state.power * duskEnvelope;
      this.tmpColor.setRGB(
        THREE.MathUtils.lerp(0.65, 1.0, state.warmColorMix) * powerVis,
        THREE.MathUtils.lerp(0.82, 0.64, state.warmColorMix) * powerVis,
        THREE.MathUtils.lerp(1.0, 0.26, state.warmColorMix) * powerVis
      );

      // Ground warm pool marker
      this.buildRoadAlignedQuat(sp.tangent, sp.normal, this.tmpQuat);
      this.tmpPos.set(
        sp.pos.x + sp.right.x * poolD - worldOffset.x,
        sp.pos.y + sp.right.y * poolD + 0.045 - worldOffset.y,
        sp.pos.z + sp.right.z * poolD - worldOffset.z
      );
      this.tmpScale.setScalar(0.75 + 0.35 * state.power);
      this.tmpMat4.compose(this.tmpPos, this.tmpQuat, this.tmpScale);
      this.lampPoolInst.setMatrixAt(outIdx, this.tmpMat4);
      this.lampPoolInst.setColorAt(outIdx, this.tmpColor);

      // Luminaire warm strike halo
      this.tmpPos.set(
        sp.pos.x + sp.right.x * bulbD - worldOffset.x,
        sp.pos.y + sp.right.y * bulbD + 9.2 - worldOffset.y,
        sp.pos.z + sp.right.z * bulbD - worldOffset.z
      );
      this.tmpScale.setScalar(0.65 + 0.55 * state.power);
      this.tmpMat4.compose(this.tmpPos, this.tmpQuat, this.tmpScale);
      this.lampHaloInst.setMatrixAt(outIdx, this.tmpMat4);
      this.lampHaloInst.setColorAt(outIdx, this.tmpColor);

      outIdx++;
    }

    this.lampPoolInst.count = outIdx;
    this.lampPoolInst.visible = outIdx > 0;
    this.lampHaloInst.count = outIdx;
    this.lampHaloInst.visible = outIdx > 0;

    if (outIdx > 0) {
      this.lampPoolInst.instanceMatrix.needsUpdate = true;
      this.lampHaloInst.instanceMatrix.needsUpdate = true;
      if (this.lampPoolInst.instanceColor) this.lampPoolInst.instanceColor.needsUpdate = true;
      if (this.lampHaloInst.instanceColor) this.lampHaloInst.instanceColor.needsUpdate = true;
    }
  }

  public upgradeWithBlenderAssets(
    registry: import('../../engine/assets/BlenderAssetRegistry').BlenderAssetRegistry
  ): void {
    const merged = registry.extractMultiMaterialMerged('prop-traffic-cone');
    if (!merged) return;
    // Match buildTrafficConeGeometry(): shift COM down by -0.24m so base sits on road and spins cleanly
    merged.geometry.translate(0, -0.24, 0);
    merged.geometry.computeBoundingBox();
    merged.geometry.computeBoundingSphere();
    const oldGeo = this.coneGeo;
    this.coneGeo = merged.geometry;
    this.coneInst.geometry = merged.geometry;
    this.coneInst.material =
      merged.materials.length === 1 ? merged.materials[0] : merged.materials;
    this.extraConeMaterials.push(...merged.materials);
    oldGeo.dispose();
  }

  public dispose(): void {
    this.container.removeFromParent();

    this.truckAssets.bodyGeo.dispose();
    this.truckAssets.tireGeo.dispose();
    this.truckAssets.glassGeo.dispose();
    this.truckAssets.beaconGeo.dispose();
    this.arrowAssets.trailerGeo.dispose();
    this.arrowAssets.screenGeo.dispose();
    this.barricadeAssets.aFrameGeo.dispose();
    this.barricadeAssets.jerseyGeo.dispose();

    this.truckBodyMat.dispose();
    this.truckTireMat.dispose();
    this.truckGlassMat.dispose();
    this.beaconMat.dispose();
    this.arrowBoardMat.dispose();
    this.barricadeMat.dispose();

    this.coneInst.dispose();
    this.coneGeo.dispose();
    this.coneMat.dispose();
    for (const m of this.extraConeMaterials) m.dispose();

    this.signalHousingInst.dispose();
    this.signalHousingGeo.dispose();
    this.signalHousingMat.dispose();

    this.signalLensInst.dispose();
    this.signalLensGeo.dispose();
    this.signalLensMat.dispose();

    this.lampPoolInst.dispose();
    this.lampPoolGeo.dispose();
    this.lampPoolMat.dispose();

    this.lampHaloInst.dispose();
    this.lampHaloGeo.dispose();
    this.lampHaloMat.dispose();
    this.duskGlowTex.dispose();
  }
}
