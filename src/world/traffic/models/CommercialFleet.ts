import * as THREE from 'three';
import { toCreasedNormals } from 'three/examples/jsm/utils/BufferGeometryUtils.js';
import { mergeGeometryParts, type GeometryPart } from '../../road/GeomUtils';
import {
  buildGlassGreenhouse,
  buildInteriorSilhouette,
  buildLoftedChassis,
  type CrossSectionStation,
  type GlassStation,
  type WheelWellSpec,
} from '../AutoLoftBuilder';
import type {
  ClearanceMarkerMount,
  NPCVehicleModelSpec,
  WheelMountSpec,
} from '../TrafficTypes';

interface FairingStation {
  z: number;
  baseY: number;
  baseHalfW: number;
  shoulderY: number;
  shoulderHalfW: number;
  crownY: number;
}

const COL_WHEEL_TUB = 0x141619;
const COL_DARK_TRIM = 0x171a20;
const COL_CHASSIS_STEEL = 0x1f242c;
const COL_DARK_MUDFLAP = 0x131519;
const COL_RUB_RAIL = 0x9aa3ae;
const COL_BODY_PANEL = 0xe4e7ec;
const COL_ROOF_SHEET = 0xdce1e8;
const COL_DOOR_PANEL = 0xd1d7df;
const COL_ALUM_EXTRUDE = 0xd6dbe2;
const COL_CHROME = 0xdce2ea;
const COL_FUEL_TANK = 0xcdd5df;
const COL_REEFER_STAINLESS = 0xcfd6de;
const COL_CATWALK_PLATE = 0xbec6d0;
const COL_DOT_RED = 0xdc2626;
const COL_DOT_WHITE = 0xf8fafc;
const COL_LENS_COVER = 0xeef5ff;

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

function finalizePartGroup(parts: GeometryPart[]): THREE.BufferGeometry {
  const merged = mergeGeometryParts(parts);
  for (const p of parts) {
    p.geo.dispose();
  }
  return merged;
}

/**
 * Builds a chamfered/beveled rectangular extrusion centered at local origin
 * so commercial panels, bumpers, visors, and trim rails catch crisp specular edge highlights.
 */
function makeBeveledBlock(
  w: number,
  h: number,
  d: number,
  bevel = 0.018,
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
    curveSegments: 4,
    bevelEnabled: true,
    bevelThickness: b,
    bevelSize: b,
    bevelSegments: bevelSegs,
  });
  geo.translate(0, 0, -depth * 0.5);
  return toCreasedNormals(geo, THREE.MathUtils.degToRad(36));
}

/**
 * Builds a compound-curved lofted roof aerodynamic wind deflector fairing
 * with verified outward CCW winding and creased normals.
 */
function buildAeroRoofFairing(stations: ReadonlyArray<FairingStation>): THREE.BufferGeometry {
  const VERTS = 10;
  const ringCount = stations.length;
  const positions = new Float32Array(ringCount * VERTS * 3);
  const uvs = new Float32Array(ringCount * VERTS * 2);

  for (let zi = 0; zi < ringCount; zi++) {
    const s = stations[zi];
    const midSideY = THREE.MathUtils.lerp(s.baseY, s.shoulderY, 0.56);
    const midSideW = THREE.MathUtils.lerp(s.baseHalfW, s.shoulderHalfW, 0.48);
    const crestW = s.shoulderHalfW * 0.52;
    const crestY = THREE.MathUtils.lerp(s.shoulderY, s.crownY, 0.82);

    const ring: Array<[number, number]> = [
      [0, s.baseY],
      [s.baseHalfW, s.baseY],
      [midSideW, midSideY],
      [s.shoulderHalfW, s.shoulderY],
      [crestW, crestY],
      [0, s.crownY],
      [-crestW, crestY],
      [-s.shoulderHalfW, s.shoulderY],
      [-midSideW, midSideY],
      [-s.baseHalfW, s.baseY],
    ];

    const vCoord = zi / Math.max(1, ringCount - 1);
    for (let j = 0; j < VERTS; j++) {
      const vi = (zi * VERTS + j) * 3;
      positions[vi] = ring[j][0];
      positions[vi + 1] = ring[j][1];
      positions[vi + 2] = s.z;

      const uvi = (zi * VERTS + j) * 2;
      uvs[uvi] = j / VERTS;
      uvs[uvi + 1] = vCoord;
    }
  }

  const indices: number[] = [];
  for (let zi = 0; zi < ringCount - 1; zi++) {
    const r0 = zi * VERTS;
    const r1 = (zi + 1) * VERTS;
    for (let j = 0; j < VERTS; j++) {
      const jn = (j + 1) % VERTS;
      const a = r0 + j;
      const b = r1 + j;
      const c = r0 + jn;
      const d = r1 + jn;
      indices.push(a, c, b, b, c, d);
    }
  }
  for (let j = 1; j < VERTS - 1; j++) {
    indices.push(0, j + 1, j);
  }
  const lastBase = (ringCount - 1) * VERTS;
  for (let j = 1; j < VERTS - 1; j++) {
    indices.push(lastBase, lastBase + j, lastBase + j + 1);
  }

  const raw = new THREE.BufferGeometry();
  raw.setAttribute('position', new THREE.BufferAttribute(positions, 3));
  raw.setAttribute('uv', new THREE.BufferAttribute(uvs, 2));
  raw.setIndex(indices);
  return toCreasedNormals(raw, THREE.MathUtils.degToRad(36));
}

/**
 * Adds a vertical rubber windshield center mullion + cowl rubber seal & twin wipers.
 */
function addWindshieldDetails(
  trimParts: GeometryPart[],
  zBase: number,
  yBase: number,
  zTop: number,
  yTop: number,
  halfSpanW: number
): void {
  const pA = new THREE.Vector3(0, yBase, zBase);
  const pB = new THREE.Vector3(0, yTop, zTop);
  const len = pA.distanceTo(pB);
  const mid = pA.clone().lerp(pB, 0.5);
  const dir = pB.clone().sub(pA).normalize();
  const quat = new THREE.Quaternion().setFromUnitVectors(new THREE.Vector3(0, 1, 0), dir);
  const mullionMat = new THREE.Matrix4().compose(mid, quat, new THREE.Vector3(1, 1, 1));

  // Center windshield mullion & rubber gasket bar
  trimParts.push({
    geo: new THREE.BoxGeometry(0.044, len + 0.02, 0.048),
    matrix: mullionMat,
    color: COL_DARK_TRIM,
  });

  // Lower windshield rubber cowl trim molding
  trimParts.push({
    geo: new THREE.BoxGeometry(halfSpanW * 1.94, 0.036, 0.045),
    matrix: m4(0, yBase + 0.01, zBase + 0.012),
    color: COL_DARK_TRIM,
  });

  // Twin articulated windshield wiper arms & rubber blades resting along cowl
  for (const side of [-1, 1] as const) {
    const pivotX = side * halfSpanW * 0.42;
    trimParts.push({
      geo: new THREE.BoxGeometry(0.48, 0.026, 0.028),
      matrix: m4(pivotX - side * 0.14, yBase + 0.065, zBase + 0.016, 0, 0, side * 0.08),
      color: COL_WHEEL_TUB,
    });
    trimParts.push({
      geo: new THREE.BoxGeometry(0.028, 0.09, 0.026),
      matrix: m4(pivotX, yBase + 0.03, zBase + 0.012, -0.35, 0, 0),
      color: COL_DARK_TRIM,
    });
  }
}

/**
 * Adds dual-arm commercial side mirrors on tubular chrome brackets with primary & convex spotter heads.
 */
function addCommercialMirrors(
  trimParts: GeometryPart[],
  chromeParts: GeometryPart[],
  anchorX: number,
  mirrorX: number,
  yLower: number,
  yUpper: number,
  zMount: number
): void {
  const armSpan = Math.abs(mirrorX - anchorX) + 0.06;
  const armMidX = (anchorX + mirrorX) * 0.5;

  for (const side of [-1, 1] as const) {
    const sArmMidX = side * armMidX;
    const sMirrorX = side * mirrorX;

    for (const by of [yLower, yUpper]) {
      const arm = new THREE.CylinderGeometry(0.014, 0.014, armSpan, 10);
      arm.rotateZ(Math.PI / 2);
      chromeParts.push({
        geo: arm,
        matrix: m4(sArmMidX, by, zMount + 0.02),
        color: COL_CHROME,
      });

      chromeParts.push({
        geo: new THREE.BoxGeometry(0.04, 0.075, 0.06),
        matrix: m4(side * (anchorX - 0.01), by, zMount + 0.02),
        color: COL_DARK_TRIM,
      });
    }

    chromeParts.push({
      geo: new THREE.CylinderGeometry(0.014, 0.014, yUpper - yLower + 0.08, 10),
      matrix: m4(sMirrorX - side * 0.02, (yLower + yUpper) * 0.5, zMount + 0.02),
      color: COL_CHROME,
    });

    trimParts.push({
      geo: makeBeveledBlock(0.11, 0.38, 0.16, 0.016),
      matrix: m4(sMirrorX, (yLower + yUpper) * 0.5 + 0.03, zMount + 0.04),
      color: COL_DARK_TRIM,
    });
    chromeParts.push({
      geo: makeBeveledBlock(0.09, 0.34, 0.035, 0.01),
      matrix: m4(sMirrorX, (yLower + yUpper) * 0.5 + 0.03, zMount - 0.03),
      color: COL_CHROME,
    });

    trimParts.push({
      geo: makeBeveledBlock(0.10, 0.12, 0.12, 0.014),
      matrix: m4(sMirrorX, yLower - 0.04, zMount + 0.03),
      color: COL_DARK_TRIM,
    });
  }
}

/**
 * Adds a 16-segment cylindrical aluminum fuel tank with domed end caps, mounting straps & step tread.
 */
function addFuelTankAssembly(
  trimParts: GeometryPart[],
  chromeParts: GeometryPart[],
  x: number,
  y: number,
  zCenter: number,
  radius: number,
  length: number
): void {
  const tankCyl = new THREE.CylinderGeometry(radius, radius, length, 16);
  tankCyl.rotateX(Math.PI / 2);
  chromeParts.push({
    geo: tankCyl,
    matrix: m4(x, y, zCenter),
    color: COL_FUEL_TANK,
  });

  for (const end of [-1, 1] as const) {
    const cap = new THREE.CylinderGeometry(radius * 0.78, radius, 0.09, 16);
    cap.rotateX(Math.PI / 2);
    chromeParts.push({
      geo: cap,
      matrix: m4(x, y, zCenter + end * (length * 0.5 + 0.045), end < 0 ? Math.PI : 0, 0, 0),
      color: COL_FUEL_TANK,
    });
  }

  for (const sz of [zCenter - length * 0.32, zCenter + length * 0.32]) {
    const strap = new THREE.CylinderGeometry(radius + 0.012, radius + 0.012, 0.065, 16, 1, true);
    strap.rotateX(Math.PI / 2);
    trimParts.push({
      geo: strap,
      matrix: m4(x, y, sz),
      color: COL_CHASSIS_STEEL,
    });
  }

  const signX = x >= 0 ? 1 : -1;
  chromeParts.push({
    geo: new THREE.CylinderGeometry(0.045, 0.045, 0.045, 12),
    matrix: m4(x + signX * radius * 0.55, y + radius * 0.85, zCenter - length * 0.2),
    color: COL_CHROME,
  });

  trimParts.push({
    geo: new THREE.BoxGeometry(0.14, 0.032, length * 0.72),
    matrix: m4(x + signX * (radius + 0.03), y - radius * 0.35, zCenter),
    color: COL_CHASSIS_STEEL,
  });
}

/**
 * Adds twin-rail heavy ladder chassis frame, crossmembers & axle assemblies with differential pumpkins.
 */
function addLadderFrameAndAxles(
  trimParts: GeometryPart[],
  railHalfX: number,
  railY: number,
  railHeight: number,
  zFront: number,
  zRear: number,
  driveAxleZs: ReadonlyArray<number>,
  steerAxleZ: number | null,
  wheelRadius: number,
  trackHalfW: number
): void {
  const len = zRear - zFront;
  const zMid = (zFront + zRear) * 0.5;

  for (const side of [-1, 1] as const) {
    trimParts.push({
      geo: new THREE.BoxGeometry(0.085, railHeight, len),
      matrix: m4(side * railHalfX, railY, zMid),
      color: COL_CHASSIS_STEEL,
    });
  }

  const crossCount = Math.max(3, Math.floor(len / 1.25));
  for (let i = 0; i <= crossCount; i++) {
    const cz = THREE.MathUtils.lerp(zFront + 0.2, zRear - 0.15, i / crossCount);
    trimParts.push({
      geo: new THREE.BoxGeometry(railHalfX * 2 - 0.04, railHeight * 0.68, 0.09),
      matrix: m4(0, railY, cz),
      color: COL_CHASSIS_STEEL,
    });
  }

  if (steerAxleZ !== null) {
    trimParts.push({
      geo: new THREE.BoxGeometry(trackHalfW * 1.68, 0.11, 0.11),
      matrix: m4(0, wheelRadius, steerAxleZ),
      color: COL_CHASSIS_STEEL,
    });
  }

  for (const az of driveAxleZs) {
    const beam = new THREE.CylinderGeometry(0.085, 0.085, trackHalfW * 1.78, 12);
    beam.rotateZ(Math.PI / 2);
    trimParts.push({
      geo: beam,
      matrix: m4(0, wheelRadius, az),
      color: COL_CHASSIS_STEEL,
    });

    const diff = new THREE.CylinderGeometry(0.21, 0.21, 0.34, 14);
    diff.rotateX(Math.PI / 2);
    trimParts.push({
      geo: diff,
      matrix: m4(0, wheelRadius + 0.02, az),
      color: COL_DARK_TRIM,
    });

    for (const side of [-1, 1] as const) {
      const drum = new THREE.CylinderGeometry(wheelRadius * 0.56, wheelRadius * 0.56, 0.18, 16);
      drum.rotateZ(Math.PI / 2);
      trimParts.push({
        geo: drum,
        matrix: m4(side * (trackHalfW - 0.16), wheelRadius, az),
        color: COL_DARK_TRIM,
      });

      trimParts.push({
        geo: new THREE.CylinderGeometry(0.11, 0.11, 0.26, 12),
        matrix: m4(side * railHalfX, (wheelRadius + railY) * 0.52, az),
        color: COL_WHEEL_TUB,
      });
    }
  }
}

/**
 * Adds alternating red & white DOT reflective conspicuity tape segments along a longitudinal or transverse span.
 */
function addDOTConspicuityStrip(
  trimParts: GeometryPart[],
  xOrZ: number,
  y: number,
  startCoord: number,
  endCoord: number,
  isLongitudinal: boolean,
  segLen = 0.38,
  thickness = 0.024,
  height = 0.068
): void {
  const span = Math.abs(endCoord - startCoord);
  const count = Math.max(2, Math.floor(span / segLen));
  const step = (endCoord - startCoord) / count;

  for (let i = 0; i < count; i++) {
    const color = i % 2 === 0 ? COL_DOT_RED : COL_DOT_WHITE;
    if (isLongitudinal) {
      const cz = startCoord + (i + 0.5) * step;
      trimParts.push({
        geo: new THREE.BoxGeometry(thickness, height, Math.abs(step) * 0.94),
        matrix: m4(xOrZ, y, cz),
        color,
      });
    } else {
      const cx = startCoord + (i + 0.5) * step;
      trimParts.push({
        geo: new THREE.BoxGeometry(Math.abs(step) * 0.94, height, thickness),
        matrix: m4(cx, y, xOrZ),
        color,
      });
    }
  }
}

/**
 * Adds paired heavy commercial rubber mudflaps with top steel hanger brackets.
 */
function addMudflapPair(
  trimParts: GeometryPart[],
  xOffset: number,
  bottomY: number,
  flapH: number,
  flapW: number,
  zPos: number
): void {
  for (const side of [-1, 1] as const) {
    trimParts.push({
      geo: new THREE.BoxGeometry(flapW, flapH, 0.036),
      matrix: m4(side * xOffset, bottomY + flapH * 0.5, zPos),
      color: COL_DARK_MUDFLAP,
    });
    trimParts.push({
      geo: new THREE.BoxGeometry(flapW + 0.04, 0.048, 0.052),
      matrix: m4(side * xOffset, bottomY + flapH + 0.015, zPos),
      color: COL_RUB_RAIL,
    });
  }
}

/**
 * Adds extruded bright aluminum perimeter rails, vertical exterior post ribs, and horizontal steel rub-rails
 * to a commercial cargo box or dry-van trailer body.
 */
function addCargoBoxExteriors(
  trimParts: GeometryPart[],
  chromeParts: GeometryPart[],
  halfW: number,
  bottomY: number,
  topY: number,
  zFront: number,
  zRear: number,
  ribCount: number,
  includeMidRubRail: boolean
): void {
  const height = topY - bottomY;
  const midY = (bottomY + topY) * 0.5;
  const len = zRear - zFront;
  const midZ = (zFront + zRear) * 0.5;

  // Main insulated white/silver composite body core recessed 2.5cm inside rear door frame
  trimParts.push({
    geo: new THREE.BoxGeometry(halfW * 2 - 0.03, height - 0.04, len - 0.05),
    matrix: m4(0, midY, midZ - 0.005),
    color: COL_BODY_PANEL,
  });

  // Top roof sheet panel
  trimParts.push({
    geo: new THREE.BoxGeometry(halfW * 2 - 0.02, 0.04, len - 0.02),
    matrix: m4(0, topY - 0.01, midZ),
    color: COL_ROOF_SHEET,
  });

  for (const side of [-1, 1] as const) {
    chromeParts.push({
      geo: makeBeveledBlock(0.065, 0.095, len + 0.02, 0.014),
      matrix: m4(side * (halfW - 0.015), topY - 0.035, midZ),
      color: COL_ALUM_EXTRUDE,
    });
    chromeParts.push({
      geo: makeBeveledBlock(0.065, 0.11, len + 0.02, 0.014),
      matrix: m4(side * (halfW - 0.015), bottomY + 0.045, midZ),
      color: COL_ALUM_EXTRUDE,
    });
    chromeParts.push({
      geo: new THREE.CylinderGeometry(0.065, 0.065, height, 10),
      matrix: m4(side * (halfW - 0.045), midY, zFront + 0.035),
      color: COL_ALUM_EXTRUDE,
    });
    chromeParts.push({
      geo: makeBeveledBlock(0.08, height, 0.075, 0.014),
      matrix: m4(side * (halfW - 0.02), midY, zRear - 0.02),
      color: COL_ALUM_EXTRUDE,
    });

    for (let i = 1; i < ribCount; i++) {
      const rz = THREE.MathUtils.lerp(zFront + 0.25, zRear - 0.25, i / ribCount);
      chromeParts.push({
        geo: new THREE.BoxGeometry(0.026, height - 0.18, 0.048),
        matrix: m4(side * (halfW - 0.006), midY, rz),
        color: COL_ALUM_EXTRUDE,
      });
    }

    trimParts.push({
      geo: makeBeveledBlock(0.038, 0.062, len - 0.08, 0.008),
      matrix: m4(side * (halfW + 0.008), bottomY + 0.14, midZ),
      color: COL_RUB_RAIL,
    });
    if (includeMidRubRail) {
      trimParts.push({
        geo: makeBeveledBlock(0.032, 0.052, len - 0.12, 0.008),
        matrix: m4(side * (halfW + 0.006), bottomY + height * 0.42, midZ),
        color: COL_RUB_RAIL,
      });
    }
  }

  for (const hz of [zFront + 0.02, zRear - 0.02]) {
    chromeParts.push({
      geo: makeBeveledBlock(halfW * 2, 0.11, 0.065, 0.014),
      matrix: m4(0, topY - 0.04, hz),
      color: COL_ALUM_EXTRUDE,
    });
    chromeParts.push({
      geo: makeBeveledBlock(halfW * 2, 0.095, 0.065, 0.014),
      matrix: m4(0, bottomY + 0.04, hz),
      color: COL_ALUM_EXTRUDE,
    });
  }
}

/**
 * Adds vertical chrome locking-bar rods, cam latches, and hinges to rear roll-up or swing doors.
 */
function addRearLockingHardware(
  trimParts: GeometryPart[],
  chromeParts: GeometryPart[],
  zDoorFace: number,
  yBottom: number,
  yTop: number,
  rodXs: ReadonlyArray<number>,
  isSwingDoors: boolean
): void {
  const height = yTop - yBottom;
  const midY = (yBottom + yTop) * 0.5;

  if (isSwingDoors) {
    for (const side of [-1, 1] as const) {
      trimParts.push({
        geo: new THREE.BoxGeometry(1.1, height - 0.04, 0.032),
        matrix: m4(side * 0.565, midY, zDoorFace - 0.014),
        color: COL_DOOR_PANEL,
      });
      for (let hi = 0; hi < 4; hi++) {
        const hy = THREE.MathUtils.lerp(yBottom + 0.25, yTop - 0.25, hi / 3);
        chromeParts.push({
          geo: new THREE.BoxGeometry(0.14, 0.055, 0.032),
          matrix: m4(side * 1.12, hy, zDoorFace + 0.008),
          color: COL_CHROME,
        });
      }
    }
    trimParts.push({
      geo: new THREE.BoxGeometry(0.026, height - 0.02, 0.038),
      matrix: m4(0, midY, zDoorFace - 0.008),
      color: COL_DARK_TRIM,
    });
  } else {
    trimParts.push({
      geo: new THREE.BoxGeometry(2.14, height - 0.04, 0.032),
      matrix: m4(0, midY, zDoorFace - 0.014),
      color: COL_DOOR_PANEL,
    });
    const slats = 9;
    for (let si = 1; si < slats; si++) {
      const sy = THREE.MathUtils.lerp(yBottom + 0.08, yTop - 0.08, si / slats);
      trimParts.push({
        geo: new THREE.BoxGeometry(2.12, 0.016, 0.036),
        matrix: m4(0, sy, zDoorFace - 0.011),
        color: COL_RUB_RAIL,
      });
    }
    chromeParts.push({
      geo: new THREE.BoxGeometry(0.28, 0.055, 0.042),
      matrix: m4(0, yBottom + 0.12, zDoorFace + 0.012),
      color: COL_CHROME,
    });
  }

  for (const rx of rodXs) {
    chromeParts.push({
      geo: new THREE.CylinderGeometry(0.016, 0.016, height - 0.1, 10),
      matrix: m4(rx, midY, zDoorFace + 0.024),
      color: COL_CHROME,
    });
    for (const cy of [yBottom + 0.09, midY + 0.15, yTop - 0.09]) {
      chromeParts.push({
        geo: new THREE.BoxGeometry(0.062, 0.075, 0.042),
        matrix: m4(rx, cy, zDoorFace + 0.018),
        color: COL_CHROME,
      });
    }
    chromeParts.push({
      geo: new THREE.BoxGeometry(0.22, 0.042, 0.035),
      matrix: m4(rx + (rx >= 0 ? -0.1 : 0.1), yBottom + 0.42, zDoorFace + 0.038),
      color: COL_CHROME,
    });
    trimParts.push({
      geo: new THREE.BoxGeometry(0.11, 0.05, 0.042),
      matrix: m4(rx + (rx >= 0 ? -0.15 : 0.15), yBottom + 0.42, zDoorFace + 0.038),
      color: COL_DARK_TRIM,
    });
  }
}

/**
 * Adds twin vertical 16-segment chrome exhaust stacks with curved turnout tips & perforated heat-shield wraps.
 */
function addChromeExhaustStacks(
  trimParts: GeometryPart[],
  chromeParts: GeometryPart[],
  stackX: number,
  stackZ: number,
  yBottom: number,
  yTop: number
): void {
  const stackH = yTop - yBottom - 0.24;
  const stackMidY = yBottom + stackH * 0.5;

  for (const side of [-1, 1] as const) {
    const sx = side * stackX;

    const elbow = new THREE.CylinderGeometry(0.068, 0.068, 0.34, 16);
    elbow.rotateZ(side * 0.55);
    chromeParts.push({
      geo: elbow,
      matrix: m4(sx - side * 0.12, yBottom + 0.08, stackZ),
      color: COL_CHROME,
    });

    chromeParts.push({
      geo: new THREE.CylinderGeometry(0.068, 0.068, stackH, 16),
      matrix: m4(sx, stackMidY, stackZ),
      color: COL_CHROME,
    });

    chromeParts.push({
      geo: new THREE.CylinderGeometry(0.07, 0.068, 0.22, 16),
      matrix: m4(sx + side * 0.04, yTop - 0.14, stackZ, 0, 0, -side * 0.38),
      color: COL_CHROME,
    });
    chromeParts.push({
      geo: new THREE.CylinderGeometry(0.072, 0.07, 0.14, 16),
      matrix: m4(sx + side * 0.11, yTop - 0.05, stackZ, 0, 0, -side * 0.88),
      color: COL_CHROME,
    });

    // Dark recessed inner muffler core under perforated heat-shield sleeves
    trimParts.push({
      geo: new THREE.CylinderGeometry(0.076, 0.076, 1.38, 16),
      matrix: m4(sx, yBottom + 1.25, stackZ),
      color: COL_DARK_TRIM,
    });

    for (let ring = 0; ring < 7; ring++) {
      const ry = yBottom + 0.62 + ring * 0.21;
      chromeParts.push({
        geo: new THREE.CylinderGeometry(0.086, 0.086, 0.12, 16),
        matrix: m4(sx, ry, stackZ),
        color: COL_CHROME,
      });
    }
    for (let rib = 0; rib < 6; rib++) {
      const ang = (rib / 6) * Math.PI * 2;
      chromeParts.push({
        geo: new THREE.BoxGeometry(0.018, 1.36, 0.018),
        matrix: m4(sx + Math.cos(ang) * 0.082, yBottom + 1.25, stackZ + Math.sin(ang) * 0.082),
        color: COL_CHROME,
      });
    }

    chromeParts.push({
      geo: new THREE.BoxGeometry(0.16, 0.06, 0.06),
      matrix: m4(sx - side * 0.06, yBottom + 1.75, stackZ - 0.05),
      color: COL_CHROME,
    });
  }
}

function buildBoxTruckModel(): NPCVehicleModelSpec {
  const halfLength = 3.72;
  const halfWidth = 1.24;
  const height = 3.38;
  const r = 0.43;
  const frontAxleZ = -2.62;
  const rearAxleZ = 2.05;

  // 1. Lofted Cab-Over-Engine (COE) Cab (z = -3.68 to -1.50)
  const cabStations: CrossSectionStation[] = [
    { z: -3.68, sillY: 0.52, sillHalfW: 0.90, creaseY: 0.92, creaseHalfW: 0.99, beltY: 1.24, beltHalfW: 0.95, crownY: 1.27 },
    { z: -3.61, sillY: 0.50, sillHalfW: 1.03, creaseY: 1.02, creaseHalfW: 1.10, beltY: 1.39, beltHalfW: 1.08, crownY: 1.43 },
    { z: -3.48, sillY: 0.51, sillHalfW: 1.09, creaseY: 1.08, creaseHalfW: 1.14, beltY: 1.48, beltHalfW: 1.12, crownY: 1.52 },
    { z: -3.24, sillY: 0.53, sillHalfW: 1.11, creaseY: 1.10, creaseHalfW: 1.15, beltY: 1.50, beltHalfW: 1.14, crownY: 1.54 },
    { z: -2.92, sillY: 0.54, sillHalfW: 1.12, creaseY: 1.10, creaseHalfW: 1.15, beltY: 1.50, beltHalfW: 1.14, crownY: 1.54 },
    { z: -2.62, sillY: 0.54, sillHalfW: 1.12, creaseY: 1.10, creaseHalfW: 1.15, beltY: 1.50, beltHalfW: 1.14, crownY: 1.54 },
    { z: -2.30, sillY: 0.54, sillHalfW: 1.12, creaseY: 1.10, creaseHalfW: 1.15, beltY: 1.50, beltHalfW: 1.14, crownY: 1.54 },
    { z: -1.94, sillY: 0.56, sillHalfW: 1.12, creaseY: 1.12, creaseHalfW: 1.15, beltY: 1.50, beltHalfW: 1.14, crownY: 1.54 },
    { z: -1.64, sillY: 0.60, sillHalfW: 1.10, creaseY: 1.14, creaseHalfW: 1.13, beltY: 1.50, beltHalfW: 1.12, crownY: 1.53 },
    { z: -1.50, sillY: 0.64, sillHalfW: 1.06, creaseY: 1.14, creaseHalfW: 1.10, beltY: 1.50, beltHalfW: 1.09, crownY: 1.51 },
  ];

  const cabWheelWells: WheelWellSpec[] = [
    {
      z: frontAxleZ,
      centerY: r,
      archRadius: 0.52,
      trackHalfW: 1.06,
      innerDepth: 0.40,
      flareOut: 0.04,
    },
  ];

  const chassis = buildLoftedChassis(cabStations, cabWheelWells);

  // 2. Lofted COE Greenhouse (windshield rake, side doors, B-pillar, roof cap)
  const glassStations: GlassStation[] = [
    { z: -3.48, beltY: 1.49, beltHalfW: 1.11, roofY: 1.52, roofHalfW: 1.05, crownLift: 0.014 },
    { z: -3.12, beltY: 1.49, beltHalfW: 1.13, roofY: 2.55, roofHalfW: 1.03, crownLift: 0.04 },
    { z: -2.28, beltY: 1.49, beltHalfW: 1.13, roofY: 2.57, roofHalfW: 1.03, crownLift: 0.04 },
    { z: -1.58, beltY: 1.49, beltHalfW: 1.11, roofY: 2.57, roofHalfW: 1.02, crownLift: 0.036 },
    { z: -1.51, beltY: 1.49, beltHalfW: 1.09, roofY: 1.52, roofHalfW: 1.00, crownLift: 0.012 },
  ];
  const greenhouse = buildGlassGreenhouse(glassStations);

  // 3. Dark Cabin Interior Silhouette
  const interiorGeo = buildInteriorSilhouette({
    frontZ: -3.48,
    rearZ: -1.62,
    floorY: 1.18,
    roofY: 2.52,
    halfWidth: 0.94,
    includeRearBench: false,
    isTruckCab: true,
  });

  // 4. Painted Aero Roof Wind Deflector Fairing + Solid Rear Cab Bulkhead
  const aeroFairingGeo = buildAeroRoofFairing([
    { z: -3.00, baseY: 2.56, baseHalfW: 0.98, shoulderY: 2.61, shoulderHalfW: 0.92, crownY: 2.64 },
    { z: -2.66, baseY: 2.57, baseHalfW: 1.04, shoulderY: 2.86, shoulderHalfW: 0.98, crownY: 2.94 },
    { z: -2.22, baseY: 2.57, baseHalfW: 1.08, shoulderY: 3.16, shoulderHalfW: 1.04, crownY: 3.24 },
    { z: -1.78, baseY: 2.56, baseHalfW: 1.12, shoulderY: 3.31, shoulderHalfW: 1.10, crownY: 3.37 },
    { z: -1.48, baseY: 2.55, baseHalfW: 1.14, shoulderY: 3.34, shoulderHalfW: 1.13, crownY: 3.38 },
  ]);

  const paintParts: GeometryPart[] = [
    { geo: chassis.paintGeo },
    { geo: greenhouse.roofAndPillarsGeo },
    { geo: aeroFairingGeo },
    {
      geo: makeBeveledBlock(2.08, 1.06, 0.07, 0.02),
      matrix: m4(0, 2.02, -1.52),
    },
  ];
  const bodyPaintGeo = finalizePartGroup(paintParts);

  const trimParts: GeometryPart[] = [
    { geo: chassis.wheelWellGeo },
    { geo: greenhouse.trimMoldingGeo },
    { geo: interiorGeo },
  ];
  const chromeParts: GeometryPart[] = [];
  const lensParts: GeometryPart[] = [];

  addWindshieldDetails(trimParts, -3.46, 1.49, -3.11, 2.55, 1.02);
  addCommercialMirrors(trimParts, chromeParts, 1.12, 1.26, 1.62, 2.18, -3.24);

  // Heavy steel front step bumper + lower aerodynamic air dam + radiator step plate
  trimParts.push({
    geo: makeBeveledBlock(2.26, 0.28, 0.16, 0.024),
    matrix: m4(0, 0.44, -3.66),
    color: COL_CHASSIS_STEEL,
  });
  trimParts.push({
    geo: makeBeveledBlock(2.14, 0.14, 0.13, 0.018),
    matrix: m4(0, 0.29, -3.65),
    color: COL_DARK_TRIM,
  });
  chromeParts.push({
    geo: makeBeveledBlock(0.96, 0.04, 0.075, 0.008),
    matrix: m4(0, 0.54, -3.72),
    color: COL_CATWALK_PLATE,
  });

  // Recessed front radiator grille pocket & 4 crisp horizontal chrome grille slats
  trimParts.push({
    geo: new THREE.BoxGeometry(1.42, 0.34, 0.05),
    matrix: m4(0, 1.18, -3.67),
    color: COL_WHEEL_TUB,
  });
  chromeParts.push({
    geo: makeBeveledBlock(1.48, 0.04, 0.045, 0.008),
    matrix: m4(0, 1.35, -3.695),
    color: COL_CHROME,
  });
  for (let gi = 0; gi < 4; gi++) {
    const gy = 1.06 + gi * 0.075;
    chromeParts.push({
      geo: makeBeveledBlock(1.34, 0.024, 0.036, 0.006),
      matrix: m4(0, gy, -3.702),
      color: COL_CHROME,
    });
  }
  chromeParts.push({
    geo: makeBeveledBlock(0.22, 0.06, 0.03, 0.008),
    matrix: m4(0, 1.24, -3.712),
    color: COL_CHROME,
  });

  // Recessed dual-projector headlight pods, corner blinkers & clear lens covers
  for (const side of [-1, 1] as const) {
    trimParts.push({
      geo: makeBeveledBlock(0.38, 0.21, 0.05, 0.012),
      matrix: m4(side * 0.80, 0.86, -3.665, 0, side * 0.12, 0),
      color: COL_WHEEL_TUB,
    });
    for (const dx of [-0.08, 0.08]) {
      const bowl = new THREE.CylinderGeometry(0.058, 0.048, 0.026, 16);
      bowl.rotateX(Math.PI / 2);
      chromeParts.push({
        geo: bowl,
        matrix: m4(side * 0.80 + dx, 0.85, -3.694 - side * dx * 0.12, 0, side * 0.12, 0),
        color: COL_CHROME,
      });
    }
    trimParts.push({
      geo: makeBeveledBlock(0.11, 0.19, 0.06, 0.012),
      matrix: m4(side * 1.02, 0.88, -3.62, 0, side * 0.35, 0),
      color: COL_DARK_TRIM,
    });
    trimParts.push({
      geo: new THREE.BoxGeometry(0.12, 0.04, 0.34),
      matrix: m4(side * 1.12, 0.62, -2.08),
      color: COL_RUB_RAIL,
    });
    chromeParts.push({
      geo: new THREE.BoxGeometry(0.035, 0.035, 0.16),
      matrix: m4(side * 1.15, 1.34, -1.96),
      color: COL_CHROME,
    });

    lensParts.push({
      geo: makeBeveledBlock(0.36, 0.18, 0.018, 0.006),
      matrix: m4(side * 0.80, 0.86, -3.722, 0, side * 0.12, 0),
      color: COL_LENS_COVER,
    });
    lensParts.push({
      geo: makeBeveledBlock(0.10, 0.17, 0.018, 0.006),
      matrix: m4(side * 1.045, 0.88, -3.662, 0, side * 0.35, 0),
      color: COL_LENS_COVER,
    });
  }

  // Under-chassis ladder frame rails, axles, cylindrical fuel tank, battery/tool box & air tank
  addLadderFrameAndAxles(trimParts, 0.46, 0.78, 0.22, -3.52, 3.58, [rearAxleZ], frontAxleZ, r, 1.02);
  addFuelTankAssembly(trimParts, chromeParts, 0.86, 0.68, -0.32, 0.23, 1.02);

  trimParts.push({
    geo: makeBeveledBlock(0.42, 0.38, 0.72, 0.018),
    matrix: m4(-0.84, 0.72, -0.45),
    color: COL_CHASSIS_STEEL,
  });
  chromeParts.push({
    geo: new THREE.BoxGeometry(0.03, 0.07, 0.14),
    matrix: m4(-1.055, 0.74, -0.45),
    color: COL_CHROME,
  });
  const airTank = new THREE.CylinderGeometry(0.11, 0.11, 0.58, 12);
  airTank.rotateX(Math.PI / 2);
  trimParts.push({
    geo: airTank,
    matrix: m4(-0.76, 0.64, 0.42),
    color: COL_DARK_TRIM,
  });

  addMudflapPair(trimParts, 0.98, 0.16, 0.56, 0.48, rearAxleZ + 0.56);
  addMudflapPair(trimParts, 0.96, 0.22, 0.58, 0.48, 3.56);

  // Detailed Cargo Box (z = -1.35 to +3.68, bottom y = 1.04, top y = 3.38)
  addCargoBoxExteriors(trimParts, chromeParts, 1.22, 1.04, 3.38, -1.35, 3.68, 8, false);
  addRearLockingHardware(trimParts, chromeParts, 3.68, 1.08, 3.31, [-0.52, 0.52], false);

  // Steel rear step bumper (y = 0.55m) + gussets + taillight boxes
  trimParts.push({
    geo: makeBeveledBlock(2.26, 0.18, 0.20, 0.018),
    matrix: m4(0, 0.55, 3.60),
    color: COL_RUB_RAIL,
  });
  for (const side of [-1, 1] as const) {
    trimParts.push({
      geo: new THREE.BoxGeometry(0.08, 0.44, 0.14),
      matrix: m4(side * 0.68, 0.78, 3.55),
      color: COL_CHASSIS_STEEL,
    });
    trimParts.push({
      geo: makeBeveledBlock(0.56, 0.18, 0.11, 0.014),
      matrix: m4(side * 0.92, 0.86, 3.63),
      color: COL_DARK_TRIM,
    });
    lensParts.push({
      geo: makeBeveledBlock(0.52, 0.14, 0.018, 0.006),
      matrix: m4(side * 0.92, 0.86, 3.705),
      color: COL_LENS_COVER,
    });
  }

  // Alternating red/white DOT reflective conspicuity striping
  addDOTConspicuityStrip(trimParts, -1.225, 1.08, -1.25, 3.60, true, 0.42);
  addDOTConspicuityStrip(trimParts, 1.225, 1.08, -1.25, 3.60, true, 0.42);
  addDOTConspicuityStrip(trimParts, 3.712, 0.55, -1.06, 1.06, false, 0.35, 0.022, 0.065);
  addDOTConspicuityStrip(trimParts, 3.702, 1.06, -1.12, 1.12, false, 0.37, 0.022, 0.058);

  const glassGeo = finalizePartGroup([{ geo: greenhouse.glassGeo }]);
  const trimMatGeo = finalizePartGroup(trimParts);
  const chromeGeo = finalizePartGroup(chromeParts);
  const lensCoverGeo = finalizePartGroup(lensParts);

  const wheels: WheelMountSpec[] = [
    { x: -1.04, y: r, z: frontAxleZ, radius: r, width: 0.29, isFront: true, isLeft: true, rimStyle: 'heavy_steel', caliperColorHex: 0x334155 },
    { x: 1.04, y: r, z: frontAxleZ, radius: r, width: 0.29, isFront: true, isLeft: false, rimStyle: 'heavy_steel', caliperColorHex: 0x334155 },
    { x: -1.00, y: r, z: rearAxleZ, radius: r, width: 0.42, isFront: false, isLeft: true, rimStyle: 'heavy_steel', caliperColorHex: 0x334155 },
    { x: 1.00, y: r, z: rearAxleZ, radius: r, width: 0.42, isFront: false, isLeft: false, rimStyle: 'heavy_steel', caliperColorHex: 0x334155 },
  ];

  const clearanceMarkers: ClearanceMarkerMount[] = [
    { x: -0.82, y: 2.59, z: -3.12, radius: 0.036, isRed: false },
    { x: -0.22, y: 2.61, z: -3.12, radius: 0.036, isRed: false },
    { x: 0.0, y: 2.62, z: -3.12, radius: 0.036, isRed: false },
    { x: 0.22, y: 2.61, z: -3.12, radius: 0.036, isRed: false },
    { x: 0.82, y: 2.59, z: -3.12, radius: 0.036, isRed: false },
    { x: -1.16, y: 3.33, z: -1.36, radius: 0.036, isRed: false },
    { x: 1.16, y: 3.33, z: -1.36, radius: 0.036, isRed: false },
    { x: -0.22, y: 3.34, z: 3.69, radius: 0.036, isRed: true },
    { x: 0.0, y: 3.34, z: 3.69, radius: 0.036, isRed: true },
    { x: 0.22, y: 3.34, z: 3.69, radius: 0.036, isRed: true },
    { x: -1.16, y: 3.34, z: 3.69, radius: 0.036, isRed: true },
    { x: 1.16, y: 3.34, z: 3.69, radius: 0.036, isRed: true },
  ];

  return {
    id: 'box_truck',
    halfLength,
    halfWidth,
    height,
    wheelbase: rearAxleZ - frontAxleZ,
    meanWheelRadius: r,
    shadowWidth: 2.95,
    shadowLength: 8.05,
    bodyPaintGeo,
    trimMatGeo,
    glassGeo,
    chromeGeo,
    lensCoverGeo,
    wheels,
    headlightProjectors: [
      { x: -0.72, y: 0.85, z: -3.714, w: 0.12, h: 0.10, ry: -0.12 },
      { x: -0.88, y: 0.85, z: -3.695, w: 0.12, h: 0.10, ry: -0.12 },
      { x: 0.72, y: 0.85, z: -3.714, w: 0.12, h: 0.10, ry: 0.12 },
      { x: 0.88, y: 0.85, z: -3.695, w: 0.12, h: 0.10, ry: 0.12 },
    ],
    drlStrips: [
      { x: -0.80, y: 0.93, z: -3.706, w: 0.30, h: 0.028, ry: -0.12 },
      { x: 0.80, y: 0.93, z: -3.706, w: 0.30, h: 0.028, ry: 0.12 },
    ],
    taillightBlades: [
      { x: -0.84, y: 0.86, z: 3.692, w: 0.28, h: 0.11 },
      { x: 0.84, y: 0.86, z: 3.692, w: 0.28, h: 0.11 },
    ],
    thirdBrakeLight: { x: 0, y: 3.26, z: 3.698, w: 0.42, h: 0.045 },
    turnSignals: [
      { x: -1.035, y: 0.88, z: -3.65, w: 0.10, h: 0.15, d: 0.04, side: -1 },
      { x: 1.035, y: 0.88, z: -3.65, w: 0.10, h: 0.15, d: 0.04, side: 1 },
      { x: -1.10, y: 0.86, z: 3.692, w: 0.12, h: 0.11, d: 0.04, side: -1 },
      { x: 1.10, y: 0.86, z: 3.692, w: 0.12, h: 0.11, d: 0.04, side: 1 },
    ],
    clearanceMarkers,
    dispose: () => {
      bodyPaintGeo.dispose();
      trimMatGeo.dispose();
      glassGeo.dispose();
      chromeGeo.dispose();
      lensCoverGeo.dispose();
    },
  };
}

function buildSemiTrailerModel(): NPCVehicleModelSpec {
  const halfLength = 8.25;
  const halfWidth = 1.28;
  const height = 4.02;
  const r = 0.48;

  const steerAxleZ = -7.05;
  const driveAxleFrontZ = -3.75;
  const driveAxleRearZ = -2.68;
  const trailerAxleFrontZ = 5.95;
  const trailerAxleRearZ = 7.08;

  // 1. 16-Station Lofted Long-Nose Highway Tractor Hood, Sculpted Fenders & Sleeper Cab (z = -8.18 to -5.58)
  const tractorStations: CrossSectionStation[] = [
    { z: -8.18, sillY: 0.62, sillHalfW: 0.68, creaseY: 1.02, creaseHalfW: 0.96, beltY: 1.44, beltHalfW: 0.64, crownY: 1.56, powerBulge: 0.015 },
    { z: -8.10, sillY: 0.58, sillHalfW: 0.84, creaseY: 1.08, creaseHalfW: 1.06, beltY: 1.48, beltHalfW: 0.68, crownY: 1.59, powerBulge: 0.020 },
    { z: -7.96, sillY: 0.56, sillHalfW: 0.96, creaseY: 1.12, creaseHalfW: 1.12, beltY: 1.51, beltHalfW: 0.71, crownY: 1.62, powerBulge: 0.022 },
    { z: -7.74, sillY: 0.55, sillHalfW: 1.04, creaseY: 1.15, creaseHalfW: 1.14, beltY: 1.54, beltHalfW: 0.74, crownY: 1.65, powerBulge: 0.024 },
    { z: -7.50, sillY: 0.54, sillHalfW: 1.08, creaseY: 1.17, creaseHalfW: 1.15, beltY: 1.57, beltHalfW: 0.78, crownY: 1.68, powerBulge: 0.025 },
    { z: -7.28, sillY: 0.54, sillHalfW: 1.10, creaseY: 1.18, creaseHalfW: 1.16, beltY: 1.60, beltHalfW: 0.82, crownY: 1.71, powerBulge: 0.025 },
    { z: -7.05, sillY: 0.54, sillHalfW: 1.10, creaseY: 1.19, creaseHalfW: 1.16, beltY: 1.63, beltHalfW: 0.86, crownY: 1.74, powerBulge: 0.024 },
    { z: -6.86, sillY: 0.54, sillHalfW: 1.10, creaseY: 1.20, creaseHalfW: 1.16, beltY: 1.66, beltHalfW: 0.92, crownY: 1.76, powerBulge: 0.020 },
    { z: -6.72, sillY: 0.55, sillHalfW: 1.11, creaseY: 1.22, creaseHalfW: 1.16, beltY: 1.69, beltHalfW: 1.02, crownY: 1.78, powerBulge: 0.014 },
    { z: -6.60, sillY: 0.56, sillHalfW: 1.12, creaseY: 1.25, creaseHalfW: 1.16, beltY: 1.72, beltHalfW: 1.12, crownY: 1.79, powerBulge: 0.008 },
    { z: -6.45, sillY: 0.58, sillHalfW: 1.12, creaseY: 1.27, creaseHalfW: 1.16, beltY: 1.73, beltHalfW: 1.14, crownY: 1.78, powerBulge: 0.0 },
    { z: -6.28, sillY: 0.58, sillHalfW: 1.12, creaseY: 1.27, creaseHalfW: 1.16, beltY: 1.73, beltHalfW: 1.14, crownY: 1.77, powerBulge: 0.0 },
    { z: -6.08, sillY: 0.58, sillHalfW: 1.12, creaseY: 1.27, creaseHalfW: 1.16, beltY: 1.73, beltHalfW: 1.14, crownY: 1.77, powerBulge: 0.0 },
    { z: -5.88, sillY: 0.60, sillHalfW: 1.12, creaseY: 1.27, creaseHalfW: 1.16, beltY: 1.73, beltHalfW: 1.14, crownY: 1.77, powerBulge: 0.0 },
    { z: -5.70, sillY: 0.62, sillHalfW: 1.11, creaseY: 1.27, creaseHalfW: 1.15, beltY: 1.73, beltHalfW: 1.13, crownY: 1.76, powerBulge: 0.0 },
    { z: -5.58, sillY: 0.64, sillHalfW: 1.08, creaseY: 1.27, creaseHalfW: 1.12, beltY: 1.73, beltHalfW: 1.10, crownY: 1.75, powerBulge: 0.0 },
  ];

  const tractorWheelWells: WheelWellSpec[] = [
    {
      z: steerAxleZ,
      centerY: r,
      archRadius: 0.56,
      trackHalfW: 1.06,
      innerDepth: 0.42,
      flareOut: 0.045,
    },
  ];

  const chassis = buildLoftedChassis(tractorStations, tractorWheelWells);

  // 2. Lofted Tractor Greenhouse (split windshield, cab doors, sleeper shell)
  const glassStations: GlassStation[] = [
    { z: -6.62, beltY: 1.71, beltHalfW: 1.11, roofY: 1.74, roofHalfW: 1.04, crownLift: 0.014 },
    { z: -6.34, beltY: 1.71, beltHalfW: 1.13, roofY: 2.74, roofHalfW: 1.02, crownLift: 0.042 },
    { z: -5.96, beltY: 1.71, beltHalfW: 1.13, roofY: 2.78, roofHalfW: 1.02, crownLift: 0.044 },
    { z: -5.62, beltY: 1.71, beltHalfW: 1.11, roofY: 2.79, roofHalfW: 1.01, crownLift: 0.040 },
    { z: -5.58, beltY: 1.71, beltHalfW: 1.09, roofY: 1.74, roofHalfW: 0.99, crownLift: 0.012 },
  ];
  const greenhouse = buildGlassGreenhouse(glassStations);

  // 3. Dark Tractor Interior Silhouette
  const interiorGeo = buildInteriorSilhouette({
    frontZ: -6.64,
    rearZ: -5.66,
    floorY: 1.42,
    roofY: 2.74,
    halfWidth: 0.94,
    includeRearBench: false,
    isTruckCab: true,
  });

  // 4. Sleeper Cab Aerodynamic Roof Fairing (rising smoothly to y = 3.92m) + Sun Visor + Solid Sleeper Walls
  const sleeperAeroFairing = buildAeroRoofFairing([
    { z: -6.28, baseY: 2.76, baseHalfW: 0.98, shoulderY: 2.86, shoulderHalfW: 0.92, crownY: 2.90 },
    { z: -6.06, baseY: 2.78, baseHalfW: 1.02, shoulderY: 3.30, shoulderHalfW: 0.96, crownY: 3.38 },
    { z: -5.84, baseY: 2.78, baseHalfW: 1.06, shoulderY: 3.68, shoulderHalfW: 1.01, crownY: 3.76 },
    { z: -5.62, baseY: 2.77, baseHalfW: 1.08, shoulderY: 3.84, shoulderHalfW: 1.04, crownY: 3.91 },
    { z: -5.52, baseY: 2.76, baseHalfW: 1.08, shoulderY: 3.86, shoulderHalfW: 1.05, crownY: 3.92 },
  ]);

  const paintParts: GeometryPart[] = [
    { geo: chassis.paintGeo },
    { geo: greenhouse.roofAndPillarsGeo },
    { geo: sleeperAeroFairing },
    {
      geo: makeBeveledBlock(2.08, 1.12, 0.07, 0.02),
      matrix: m4(0, 2.26, -5.60),
    },
    {
      geo: makeBeveledBlock(2.04, 0.14, 0.22, 0.02),
      matrix: m4(0, 2.72, -6.42, 0.22, 0, 0),
    },
    {
      geo: makeBeveledBlock(0.055, 1.42, 0.26, 0.015),
      matrix: m4(-1.07, 3.12, -5.50),
    },
    {
      geo: makeBeveledBlock(0.055, 1.42, 0.26, 0.015),
      matrix: m4(1.07, 3.12, -5.50),
    },
  ];

  // Painted sleeper flank cheeks surrounding recessed side sleeper bunk window (matched to side glass tumblehome)
  const tumbleTilt = 0.093;
  for (const side of [-1, 1] as const) {
    // Lower sleeper flank panel below bunk window
    paintParts.push({
      geo: makeBeveledBlock(0.048, 0.34, 0.36, 0.01),
      matrix: m4(side * 1.10, 1.88, -5.78, 0, 0, side * tumbleTilt),
    });
    // Upper sleeper flank panel above bunk window
    paintParts.push({
      geo: makeBeveledBlock(0.048, 0.36, 0.36, 0.01),
      matrix: m4(side * 1.04, 2.58, -5.78, 0, 0, side * tumbleTilt),
    });
  }

  const bodyPaintGeo = finalizePartGroup(paintParts);

  const trimParts: GeometryPart[] = [
    { geo: chassis.wheelWellGeo },
    { geo: greenhouse.trimMoldingGeo },
    { geo: interiorGeo },
  ];
  const chromeParts: GeometryPart[] = [];
  const lensParts: GeometryPart[] = [];

  addWindshieldDetails(trimParts, -6.60, 1.71, -6.32, 2.73, 1.02);

  // Recessed sleeper side bunk window rubber gasket frames & cab entry steps/handles
  for (const side of [-1, 1] as const) {
    trimParts.push({
      geo: makeBeveledBlock(0.036, 0.036, 0.34, 0.008),
      matrix: m4(side * 1.08, 2.05, -5.78, 0, 0, side * tumbleTilt),
      color: COL_DARK_TRIM,
    });
    trimParts.push({
      geo: makeBeveledBlock(0.036, 0.036, 0.34, 0.008),
      matrix: m4(side * 1.05, 2.40, -5.78, 0, 0, side * tumbleTilt),
      color: COL_DARK_TRIM,
    });
    trimParts.push({
      geo: new THREE.BoxGeometry(0.14, 0.04, 0.54),
      matrix: m4(side * 1.13, 0.64, -6.18),
      color: COL_RUB_RAIL,
    });
    chromeParts.push({
      geo: new THREE.BoxGeometry(0.14, 0.04, 0.54),
      matrix: m4(side * 1.12, 0.92, -6.18),
      color: COL_CATWALK_PLATE,
    });
    chromeParts.push({
      geo: new THREE.BoxGeometry(0.035, 0.035, 0.16),
      matrix: m4(side * 1.155, 1.56, -6.08),
      color: COL_CHROME,
    });
  }

  chromeParts.push({
    geo: makeBeveledBlock(2.06, 0.032, 0.05, 0.008),
    matrix: m4(0, 2.66, -6.51, 0.22, 0, 0),
    color: COL_CHROME,
  });

  addCommercialMirrors(trimParts, chromeParts, 1.12, 1.28, 1.88, 2.48, -6.36);

  // Heavy Chrome Highway Front Bumper (front face cleanly at z = -8.25)
  chromeParts.push({
    geo: makeBeveledBlock(2.44, 0.36, 0.18, 0.026),
    matrix: m4(0, 0.44, -8.16),
    color: COL_CHROME,
  });
  trimParts.push({
    geo: new THREE.BoxGeometry(0.86, 0.14, 0.045),
    matrix: m4(0, 0.42, -8.24),
    color: COL_WHEEL_TUB,
  });

  // Chrome Vertical-Bar Radiator Grille Surround + Recessed Core + 9 Vertical Chrome Bars
  chromeParts.push({
    geo: makeBeveledBlock(1.24, 0.84, 0.08, 0.022),
    matrix: m4(0, 1.08, -8.19),
    color: COL_CHROME,
  });
  trimParts.push({
    geo: new THREE.BoxGeometry(1.10, 0.72, 0.04),
    matrix: m4(0, 1.08, -8.195),
    color: COL_WHEEL_TUB,
  });
  for (let b = -4; b <= 4; b++) {
    chromeParts.push({
      geo: makeBeveledBlock(0.026, 0.70, 0.036, 0.006),
      matrix: m4(b * 0.12, 1.08, -8.215),
      color: COL_CHROME,
    });
  }
  chromeParts.push({
    geo: makeBeveledBlock(0.24, 0.07, 0.035, 0.008),
    matrix: m4(0, 1.44, -8.215),
    color: COL_CHROME,
  });

  // Sculpted Front Fender Headlight Pods, Amber Fender Marker Pods & Lens Covers
  for (const side of [-1, 1] as const) {
    trimParts.push({
      geo: makeBeveledBlock(0.38, 0.21, 0.06, 0.012),
      matrix: m4(side * 0.88, 1.06, -8.11, 0, side * 0.15, 0),
      color: COL_WHEEL_TUB,
    });
    for (const dx of [-0.075, 0.075]) {
      const bowl = new THREE.CylinderGeometry(0.056, 0.046, 0.026, 16);
      bowl.rotateX(Math.PI / 2);
      chromeParts.push({
        geo: bowl,
        matrix: m4(side * 0.88 + dx, 1.05, -8.148 - side * dx * 0.15, 0, side * 0.15, 0),
        color: COL_CHROME,
      });
    }
    trimParts.push({
      geo: makeBeveledBlock(0.11, 0.19, 0.06, 0.012),
      matrix: m4(side * 1.06, 1.06, -8.03, 0, side * 0.34, 0),
      color: COL_DARK_TRIM,
    });

    trimParts.push({
      geo: makeBeveledBlock(0.065, 0.065, 0.16, 0.012),
      matrix: m4(side * 1.15, 1.38, steerAxleZ),
      color: COL_DARK_TRIM,
    });

    lensParts.push({
      geo: makeBeveledBlock(0.36, 0.18, 0.018, 0.006),
      matrix: m4(side * 0.88, 1.06, -8.182, 0, side * 0.15, 0),
      color: COL_LENS_COVER,
    });
    lensParts.push({
      geo: makeBeveledBlock(0.10, 0.17, 0.018, 0.006),
      matrix: m4(side * 1.08, 1.06, -8.068, 0, side * 0.34, 0),
      color: COL_LENS_COVER,
    });
  }

  addChromeExhaustStacks(trimParts, chromeParts, 1.12, -5.44, 0.90, 3.88);
  addFuelTankAssembly(trimParts, chromeParts, -0.90, 0.72, -4.98, 0.29, 1.48);
  addFuelTankAssembly(trimParts, chromeParts, 0.90, 0.72, -4.98, 0.29, 1.48);

  addLadderFrameAndAxles(
    trimParts,
    0.45,
    0.78,
    0.24,
    -8.08,
    -2.35,
    [driveAxleFrontZ, driveAxleRearZ],
    steerAxleZ,
    r,
    1.04
  );

  // Diamond-Plate Frame Catwalk behind sleeper cab + gladhand mast + Fifth-Wheel Hitch
  chromeParts.push({
    geo: makeBeveledBlock(1.12, 0.048, 1.24, 0.01),
    matrix: m4(0, 0.93, -4.84),
    color: COL_CATWALK_PLATE,
  });
  for (let ci = 0; ci < 6; ci++) {
    chromeParts.push({
      geo: new THREE.BoxGeometry(1.06, 0.015, 0.04),
      matrix: m4(0, 0.96, -5.36 + ci * 0.21),
      color: COL_CHROME,
    });
  }
  chromeParts.push({
    geo: new THREE.CylinderGeometry(0.024, 0.024, 1.22, 10),
    matrix: m4(0, 1.54, -5.42),
    color: COL_CHROME,
  });

  trimParts.push({
    geo: makeBeveledBlock(0.96, 0.14, 1.12, 0.02),
    matrix: m4(0, 1.01, -3.22),
    color: COL_DARK_TRIM,
  });
  for (const side of [-1, 1] as const) {
    trimParts.push({
      geo: makeBeveledBlock(0.46, 0.06, 0.65, 0.012),
      matrix: m4(side * 1.02, 0.99, -4.22, 0.28, 0, 0),
      color: COL_DARK_TRIM,
    });
  }
  addMudflapPair(trimParts, 1.00, 0.22, 0.56, 0.52, -2.28);

  // 5. 13.5m Dry-Van Refrigerated Freight Trailer (z = -5.15 to +8.22, bottom y = 1.08, top y = 4.02)
  addCargoBoxExteriors(trimParts, chromeParts, 1.26, 1.08, 4.02, -5.15, 8.22, 16, true);

  // Brushed Stainless Front Refrigeration (Reefer) Unit Housing (#cfd6de with louvered grille vent!)
  chromeParts.push({
    geo: makeBeveledBlock(1.60, 1.88, 0.30, 0.032),
    matrix: m4(0, 2.74, -5.29),
    color: COL_REEFER_STAINLESS,
  });
  chromeParts.push({
    geo: makeBeveledBlock(1.52, 0.36, 0.26, 0.028),
    matrix: m4(0, 3.68, -5.26, 0.32, 0, 0),
    color: COL_REEFER_STAINLESS,
  });
  trimParts.push({
    geo: new THREE.BoxGeometry(1.16, 0.72, 0.06),
    matrix: m4(0, 3.06, -5.425),
    color: COL_WHEEL_TUB,
  });
  for (let lv = 0; lv < 7; lv++) {
    chromeParts.push({
      geo: makeBeveledBlock(1.12, 0.032, 0.042, 0.006),
      matrix: m4(0, 2.78 + lv * 0.095, -5.442, -0.34, 0, 0),
      color: COL_CHROME,
    });
  }
  for (const side of [-1, 1] as const) {
    trimParts.push({
      geo: new THREE.BoxGeometry(0.025, 0.78, 0.04),
      matrix: m4(side * 0.36, 2.24, -5.43),
      color: COL_DARK_TRIM,
    });
    chromeParts.push({
      geo: new THREE.BoxGeometry(0.06, 0.11, 0.035),
      matrix: m4(side * 0.16, 2.24, -5.445),
      color: COL_CHROME,
    });
  }

  // Aerodynamic Trailer Side-Skirt Fairing Panels
  for (const side of [-1, 1] as const) {
    trimParts.push({
      geo: makeBeveledBlock(0.045, 0.56, 7.15, 0.014),
      matrix: m4(side * 1.21, 0.78, 1.52, 0, 0, -side * 0.08),
      color: COL_ROOF_SHEET,
    });
    trimParts.push({
      geo: new THREE.BoxGeometry(0.04, 0.09, 7.12),
      matrix: m4(side * 1.23, 0.47, 1.52),
      color: COL_DARK_TRIM,
    });
  }

  // Retractable Underside Landing Gear Legs with Sand-Shoes (z = -2.25)
  for (const side of [-1, 1] as const) {
    trimParts.push({
      geo: makeBeveledBlock(0.14, 0.74, 0.14, 0.014),
      matrix: m4(side * 0.84, 0.74, -2.25),
      color: COL_CHASSIS_STEEL,
    });
    trimParts.push({
      geo: new THREE.BoxGeometry(0.07, 0.07, 0.62),
      matrix: m4(side * 0.84, 0.88, -1.96, 0.48, 0, 0),
      color: COL_CHASSIS_STEEL,
    });
    trimParts.push({
      geo: makeBeveledBlock(0.24, 0.055, 0.28, 0.01),
      matrix: m4(side * 0.84, 0.36, -2.25),
      color: COL_DARK_TRIM,
    });
  }
  trimParts.push({
    geo: new THREE.BoxGeometry(1.66, 0.08, 0.08),
    matrix: m4(0, 0.72, -2.25),
    color: COL_CHASSIS_STEEL,
  });
  chromeParts.push({
    geo: new THREE.CylinderGeometry(0.02, 0.02, 0.28, 10),
    matrix: m4(1.06, 0.82, -2.25, 0, 0, Math.PI / 2),
    color: COL_CHROME,
  });

  // Tandem Rear Trailer Bogie Subframe & Axles (z = +5.95, +7.08; no duplicate steer beam)
  addLadderFrameAndAxles(
    trimParts,
    0.50,
    0.96,
    0.18,
    5.35,
    7.82,
    [trailerAxleFrontZ, trailerAxleRearZ],
    null,
    r,
    1.04
  );

  // Rear Trailer Swing-Door Framing + 4 Vertical Chrome Lock Rods & Cam Latches
  addRearLockingHardware(trimParts, chromeParts, 8.22, 1.12, 3.96, [-0.88, -0.34, 0.34, 0.88], true);

  // Rear ICC Underride Guard & Taillight Protection Framing
  trimParts.push({
    geo: makeBeveledBlock(2.44, 0.16, 0.14, 0.016),
    matrix: m4(0, 0.54, 8.15),
    color: COL_CHASSIS_STEEL,
  });
  for (const side of [-1, 1] as const) {
    trimParts.push({
      geo: new THREE.BoxGeometry(0.10, 0.56, 0.14),
      matrix: m4(side * 0.76, 0.82, 8.12),
      color: COL_CHASSIS_STEEL,
    });
    trimParts.push({
      geo: makeBeveledBlock(0.58, 0.16, 0.11, 0.014),
      matrix: m4(side * 0.94, 1.02, 8.17),
      color: COL_DARK_TRIM,
    });
    lensParts.push({
      geo: makeBeveledBlock(0.54, 0.12, 0.016, 0.006),
      matrix: m4(side * 0.94, 1.02, 8.242),
      color: COL_LENS_COVER,
    });
  }
  addMudflapPair(trimParts, 1.00, 0.22, 0.62, 0.54, 7.82);

  // Red/White DOT Conspicuity Striping along trailer side sills, rear door sill & ICC bar
  addDOTConspicuityStrip(trimParts, -1.268, 1.12, -5.05, 8.12, true, 0.45);
  addDOTConspicuityStrip(trimParts, 1.268, 1.12, -5.05, 8.12, true, 0.45);
  addDOTConspicuityStrip(trimParts, 8.235, 1.12, -1.16, 1.16, false, 0.38, 0.022, 0.058);
  addDOTConspicuityStrip(trimParts, 8.232, 0.54, -1.18, 1.18, false, 0.39, 0.024, 0.088);

  const glassGeo = finalizePartGroup([{ geo: greenhouse.glassGeo }]);
  const trimMatGeo = finalizePartGroup(trimParts);
  const chromeGeo = finalizePartGroup(chromeParts);
  const lensCoverGeo = finalizePartGroup(lensParts);

  const wheels: WheelMountSpec[] = [
    { x: -1.04, y: r, z: steerAxleZ, radius: r, width: 0.28, isFront: true, isLeft: true, rimStyle: 'heavy_steel', caliperColorHex: 0x334155 },
    { x: 1.04, y: r, z: steerAxleZ, radius: r, width: 0.28, isFront: true, isLeft: false, rimStyle: 'heavy_steel', caliperColorHex: 0x334155 },
    { x: -1.02, y: r, z: driveAxleFrontZ, radius: r, width: 0.40, isFront: false, isLeft: true, rimStyle: 'heavy_steel', caliperColorHex: 0x334155 },
    { x: 1.02, y: r, z: driveAxleFrontZ, radius: r, width: 0.40, isFront: false, isLeft: false, rimStyle: 'heavy_steel', caliperColorHex: 0x334155 },
    { x: -1.02, y: r, z: driveAxleRearZ, radius: r, width: 0.40, isFront: false, isLeft: true, rimStyle: 'heavy_steel', caliperColorHex: 0x334155 },
    { x: 1.02, y: r, z: driveAxleRearZ, radius: r, width: 0.40, isFront: false, isLeft: false, rimStyle: 'heavy_steel', caliperColorHex: 0x334155 },
    { x: -1.04, y: r, z: trailerAxleFrontZ, radius: r, width: 0.40, isFront: false, isLeft: true, rimStyle: 'heavy_steel', caliperColorHex: 0x334155 },
    { x: 1.04, y: r, z: trailerAxleFrontZ, radius: r, width: 0.40, isFront: false, isLeft: false, rimStyle: 'heavy_steel', caliperColorHex: 0x334155 },
    { x: -1.04, y: r, z: trailerAxleRearZ, radius: r, width: 0.40, isFront: false, isLeft: true, rimStyle: 'heavy_steel', caliperColorHex: 0x334155 },
    { x: 1.04, y: r, z: trailerAxleRearZ, radius: r, width: 0.40, isFront: false, isLeft: false, rimStyle: 'heavy_steel', caliperColorHex: 0x334155 },
  ];

  const clearanceMarkers: ClearanceMarkerMount[] = [
    { x: -0.84, y: 2.78, z: -6.46, radius: 0.038, isRed: false },
    { x: -0.22, y: 2.80, z: -6.46, radius: 0.038, isRed: false },
    { x: 0.0, y: 2.81, z: -6.46, radius: 0.038, isRed: false },
    { x: 0.22, y: 2.80, z: -6.46, radius: 0.038, isRed: false },
    { x: 0.84, y: 2.78, z: -6.46, radius: 0.038, isRed: false },
    { x: -1.15, y: 1.43, z: steerAxleZ, radius: 0.032, isRed: false },
    { x: 1.15, y: 1.43, z: steerAxleZ, radius: 0.032, isRed: false },
    { x: -1.20, y: 3.96, z: -5.16, radius: 0.038, isRed: false },
    { x: 1.20, y: 3.96, z: -5.16, radius: 0.038, isRed: false },
    { x: -0.22, y: 3.97, z: 8.23, radius: 0.038, isRed: true },
    { x: 0.0, y: 3.97, z: 8.23, radius: 0.038, isRed: true },
    { x: 0.22, y: 3.97, z: 8.23, radius: 0.038, isRed: true },
    { x: -1.18, y: 3.97, z: 8.23, radius: 0.038, isRed: true },
    { x: 1.18, y: 3.97, z: 8.23, radius: 0.038, isRed: true },
  ];

  return {
    id: 'semi_trailer',
    halfLength,
    halfWidth,
    height,
    wheelbase: 10.62,
    meanWheelRadius: r,
    shadowWidth: 3.18,
    shadowLength: 17.2,
    bodyPaintGeo,
    trimMatGeo,
    glassGeo,
    chromeGeo,
    lensCoverGeo,
    wheels,
    headlightProjectors: [
      { x: -0.81, y: 1.05, z: -8.172, w: 0.12, h: 0.10, ry: -0.15 },
      { x: -0.96, y: 1.05, z: -8.149, w: 0.12, h: 0.10, ry: -0.15 },
      { x: 0.81, y: 1.05, z: -8.172, w: 0.12, h: 0.10, ry: 0.15 },
      { x: 0.96, y: 1.05, z: -8.149, w: 0.12, h: 0.10, ry: 0.15 },
    ],
    drlStrips: [
      { x: -0.88, y: 1.14, z: -8.162, w: 0.28, h: 0.028, ry: -0.15 },
      { x: 0.88, y: 1.14, z: -8.162, w: 0.28, h: 0.028, ry: 0.15 },
    ],
    taillightBlades: [
      { x: -0.86, y: 1.02, z: 8.231, w: 0.30, h: 0.10 },
      { x: 0.86, y: 1.02, z: 8.231, w: 0.30, h: 0.10 },
    ],
    thirdBrakeLight: { x: 0, y: 3.91, z: 8.238, w: 0.46, h: 0.045 },
    turnSignals: [
      { x: -1.075, y: 1.06, z: -8.06, w: 0.10, h: 0.15, d: 0.04, side: -1 },
      { x: 1.075, y: 1.06, z: -8.06, w: 0.10, h: 0.15, d: 0.04, side: 1 },
      { x: -1.27, y: 1.12, z: 1.45, w: 0.04, h: 0.07, d: 0.16, side: -1 },
      { x: 1.27, y: 1.12, z: 1.45, w: 0.04, h: 0.07, d: 0.16, side: 1 },
      { x: -1.14, y: 1.02, z: 8.231, w: 0.11, h: 0.10, d: 0.04, side: -1 },
      { x: 1.14, y: 1.02, z: 8.231, w: 0.11, h: 0.10, d: 0.04, side: 1 },
    ],
    clearanceMarkers,
    dispose: () => {
      bodyPaintGeo.dispose();
      trimMatGeo.dispose();
      glassGeo.dispose();
      chromeGeo.dispose();
      lensCoverGeo.dispose();
    },
  };
}

export function buildCommercialFleetModels(): Record<'box_truck' | 'semi_trailer', NPCVehicleModelSpec> {
  return {
    box_truck: buildBoxTruckModel(),
    semi_trailer: buildSemiTrailerModel(),
  };
}
