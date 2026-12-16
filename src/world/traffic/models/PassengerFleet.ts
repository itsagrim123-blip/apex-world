import * as THREE from 'three';
import {
  buildGlassGreenhouse,
  buildInteriorSilhouette,
  buildLoftedChassis,
  type CrossSectionStation,
  type GlassStation,
  type InteriorSilhouetteBounds,
  type RimDesignStyle,
  type WheelWellSpec,
} from '../AutoLoftBuilder';
import { mergeGeometryParts, type GeometryPart } from '../../road/GeomUtils';
import type {
  HeadlightProjectorMount,
  LightBladeMount,
  NPCVehicleModelSpec,
  TurnSignalMount,
  WheelMountSpec,
} from '../TrafficTypes';

export type PassengerVehicleClassId =
  | 'retro_coupe'
  | 'sports_fastback'
  | 'compact_hatch'
  | 'family_suv';

const TRIM_DARK = 0x15181d;
const TRIM_CHARCOAL = 0x1d2128;
const TRIM_MESH = 0x101318;
const TRIM_BORE = 0x0b0d10;
const CHROME_BRIGHT = 0xe4ebf2;
const CHROME_BRUSHED = 0xbec7d2;
const PLATE_SURFACE = 0xd6dbe2;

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

function disposeParts(parts: ReadonlyArray<GeometryPart>): void {
  for (let i = 0; i < parts.length; i++) {
    parts[i].geo.dispose();
  }
}

/**
 * Extrudes a flat contoured XZ footprint plate (e.g. wrap-around chin splitter or rear diffuser)
 * from (x, z) polygon points, spanning [yBottom, yBottom + thickness].
 */
function createContourPlate(
  xzPoints: ReadonlyArray<[number, number]>,
  yBottom: number,
  thickness: number
): THREE.BufferGeometry {
  const shape = new THREE.Shape();
  // Map (x, z) -> (x, -z) so rotateX(-PI/2) yields (x, y_extrude, z)
  shape.moveTo(xzPoints[0][0], -xzPoints[0][1]);
  for (let i = 1; i < xzPoints.length; i++) {
    shape.lineTo(xzPoints[i][0], -xzPoints[i][1]);
  }
  shape.closePath();

  const geo = new THREE.ExtrudeGeometry(shape, {
    depth: thickness,
    bevelEnabled: true,
    bevelThickness: Math.min(0.006, thickness * 0.2),
    bevelSize: 0.008,
    bevelSegments: 2,
  });
  geo.rotateX(-Math.PI / 2);
  geo.translate(0, yBottom, 0);
  return geo;
}

function buildWheelMounts(
  frontZ: number,
  rearZ: number,
  frontTrackX: number,
  rearTrackX: number,
  radius: number,
  frontWidth: number,
  rearWidth: number,
  rimStyle: RimDesignStyle,
  caliperColorHex: number
): WheelMountSpec[] {
  return [
    {
      x: -frontTrackX,
      y: radius,
      z: frontZ,
      radius,
      width: frontWidth,
      isFront: true,
      isLeft: true,
      rimStyle,
      caliperColorHex,
    },
    {
      x: frontTrackX,
      y: radius,
      z: frontZ,
      radius,
      width: frontWidth,
      isFront: true,
      isLeft: false,
      rimStyle,
      caliperColorHex,
    },
    {
      x: -rearTrackX,
      y: radius,
      z: rearZ,
      radius,
      width: rearWidth,
      isFront: false,
      isLeft: true,
      rimStyle,
      caliperColorHex,
    },
    {
      x: rearTrackX,
      y: radius,
      z: rearZ,
      radius,
      width: rearWidth,
      isFront: false,
      isLeft: false,
      rimStyle,
      caliperColorHex,
    },
  ];
}

interface LightPodHousingOptions {
  xAbs: number;
  y: number;
  z: number;
  w: number;
  h: number;
  yawAbs: number;
  isFront: boolean;
  recessDepth?: number;
  includeReflectorRings?: boolean;
}

/**
 * Adds recessed dark inner headlight/taillight buckets (`trimParts`), optional chrome reflector
 * rings (`chromeParts`), and curved polycarbonate clear outer lens covers (`lensParts`).
 */
function addMirroredLightHousings(
  trimParts: GeometryPart[],
  chromeParts: GeometryPart[],
  lensParts: GeometryPart[],
  opts: LightPodHousingOptions
): void {
  const depth = opts.recessDepth ?? 0.032;
  const wallT = 0.014;
  const dir = opts.isFront ? -1 : 1; // -Z outward at front, +Z outward at rear

  for (const side of [-1, 1] as const) {
    const ry = opts.isFront ? -side * opts.yawAbs : side * opts.yawAbs;
    const baseMat = m4(side * opts.xAbs, opts.y, opts.z, 0, ry, 0);

    // Recessed dark bucket backing cavity (embedded slightly into fascia for zero gaps)
    const backM = baseMat.clone().multiply(m4(0, 0, -dir * depth * 0.15));
    trimParts.push({
      geo: new THREE.BoxGeometry(opts.w + wallT, opts.h + wallT, depth * 0.7),
      matrix: backM,
      color: TRIM_MESH,
    });

    // Top & bottom shroud bezel lips extending outward to frame the recessed optics
    for (const vSign of [-1, 1] as const) {
      const lipM = baseMat.clone().multiply(m4(0, vSign * (opts.h * 0.5 + wallT * 0.35), dir * depth * 0.25));
      trimParts.push({
        geo: new THREE.BoxGeometry(opts.w + wallT * 2, wallT, depth),
        matrix: lipM,
        color: TRIM_DARK,
      });
    }

    // Inner & outer vertical bezel side cheeks
    for (const hSign of [-1, 1] as const) {
      const sideM = baseMat.clone().multiply(m4(hSign * (opts.w * 0.5 + wallT * 0.35), 0, dir * depth * 0.25));
      trimParts.push({
        geo: new THREE.BoxGeometry(wallT, opts.h + wallT * 1.4, depth),
        matrix: sideM,
        color: TRIM_DARK,
      });
    }

    // Dual chrome projector reflector bezels seated inside the dark bucket
    if (opts.includeReflectorRings) {
      for (const pOff of [-opts.w * 0.22, opts.w * 0.22]) {
        const ringGeo = new THREE.CylinderGeometry(opts.h * 0.34, opts.h * 0.38, 0.014, 16);
        ringGeo.rotateX(Math.PI / 2);
        const ringM = baseMat.clone().multiply(m4(pOff, 0, dir * 0.008));
        chromeParts.push({ geo: ringGeo, matrix: ringM, color: CHROME_BRUSHED });
      }
    }

    // Clear polycarbonate outer lens cover flush across the outer shroud rim
    const lensM = baseMat.clone().multiply(m4(0, 0, dir * (depth * 0.72)));
    lensParts.push({
      geo: new THREE.BoxGeometry(opts.w + wallT * 1.3, opts.h + wallT * 1.1, 0.012),
      matrix: lensM,
    });
  }
}

/**
 * Adds door-mounted aero side mirrors (satin-black stalk + painted housing cap) and door handles.
 */
function addMirrorsAndDoorHandles(
  paintParts: GeometryPart[],
  trimParts: GeometryPart[],
  mirrorXAbs: number,
  mirrorY: number,
  mirrorZ: number,
  handleXAbs: number,
  handleY: number,
  handleZs: ReadonlyArray<number>,
  mirrorW = 0.15,
  mirrorH = 0.088,
  mirrorD = 0.125
): void {
  for (const side of [-1, 1] as const) {
    // Satin-black mirror stalk anchored to door shoulder
    trimParts.push({
      geo: new THREE.BoxGeometry(0.085, 0.036, 0.055),
      matrix: m4(side * (mirrorXAbs - 0.055), mirrorY - 0.03, mirrorZ + 0.01, 0, 0, side * 0.28),
      color: TRIM_DARK,
    });
    // Lower dark mirror collar
    trimParts.push({
      geo: new THREE.BoxGeometry(mirrorW, mirrorH * 0.42, mirrorD * 0.94),
      matrix: m4(side * mirrorXAbs, mirrorY - mirrorH * 0.26, mirrorZ, 0, -side * 0.14, 0),
      color: TRIM_CHARCOAL,
    });
    // Painted aero mirror cap
    paintParts.push({
      geo: new THREE.BoxGeometry(mirrorW, mirrorH * 0.72, mirrorD),
      matrix: m4(side * mirrorXAbs, mirrorY + mirrorH * 0.12, mirrorZ, 0, -side * 0.14, 0),
    });

    // Satin-black flush door pull handles
    for (let i = 0; i < handleZs.length; i++) {
      trimParts.push({
        geo: new THREE.BoxGeometry(0.022, 0.028, 0.145),
        matrix: m4(side * handleXAbs, handleY, handleZs[i]),
        color: TRIM_DARK,
      });
    }
  }
}

/**
 * Adds chrome exhaust finisher tips + recessed dark inner bores on the rear diffuser.
 */
function addExhaustOutlets(
  chromeParts: GeometryPart[],
  trimParts: GeometryPart[],
  xOffsets: ReadonlyArray<number>,
  y: number,
  z: number,
  radius: number,
  length: number,
  scaleX = 1.0,
  scaleY = 1.0
): void {
  for (let i = 0; i < xOffsets.length; i++) {
    const x = xOffsets[i];
    const outerPipe = new THREE.CylinderGeometry(radius, radius * 1.04, length, 16);
    outerPipe.rotateX(Math.PI / 2);
    chromeParts.push({
      geo: outerPipe,
      matrix: m4(x, y, z, 0, 0, 0, scaleX, scaleY, 1),
      color: CHROME_BRIGHT,
    });

    const bore = new THREE.CylinderGeometry(radius * 0.76, radius * 0.76, length * 0.55, 14);
    bore.rotateX(Math.PI / 2);
    trimParts.push({
      geo: bore,
      matrix: m4(x, y, z + length * 0.26, 0, 0, 0, scaleX, scaleY, 1),
      color: TRIM_BORE,
    });
  }
}

/**
 * Adds a sculpted rear deck or roof wing spoiler with endplates and mounting pylons.
 */
function addRearWingSpoiler(
  paintParts: GeometryPart[],
  trimParts: GeometryPart[],
  spanWidth: number,
  zCenter: number,
  yHeight: number,
  chord: number,
  pitchRad: number,
  pylonBottomY: number,
  hasEndplates = true
): void {
  paintParts.push({
    geo: new THREE.BoxGeometry(spanWidth, 0.036, chord),
    matrix: m4(0, yHeight, zCenter, pitchRad, 0, 0),
  });

  const pylonH = Math.max(0.03, yHeight - pylonBottomY);
  for (const side of [-1, 1] as const) {
    trimParts.push({
      geo: new THREE.BoxGeometry(0.048, pylonH, chord * 0.65),
      matrix: m4(side * (spanWidth * 0.34), pylonBottomY + pylonH * 0.5, zCenter - 0.02),
      color: TRIM_DARK,
    });

    if (hasEndplates) {
      paintParts.push({
        geo: new THREE.BoxGeometry(0.028, 0.078, chord * 1.12),
        matrix: m4(side * (spanWidth * 0.5), yHeight - 0.012, zCenter + 0.006, pitchRad * 0.5, 0, 0),
      });
    }
  }
}

/**
 * Combines lofted chassis, glass greenhouse, interior silhouette, and vehicle-specific parts
 * into the final `NPCVehicleModelSpec`, disposing all intermediate buffers.
 */
function finalizeVehicleSpec(params: {
  id: PassengerVehicleClassId;
  halfLength: number;
  halfWidth: number;
  height: number;
  wheelbase: number;
  meanWheelRadius: number;
  shadowWidth: number;
  shadowLength: number;
  chassisStations: ReadonlyArray<CrossSectionStation>;
  wheelWells: ReadonlyArray<WheelWellSpec>;
  glassStations: ReadonlyArray<GlassStation>;
  interiorBounds: InteriorSilhouetteBounds;
  extraPaintParts: GeometryPart[];
  extraTrimParts: GeometryPart[];
  chromeParts: GeometryPart[];
  lensParts: GeometryPart[];
  wheels: WheelMountSpec[];
  headlightProjectors: HeadlightProjectorMount[];
  drlStrips: LightBladeMount[];
  taillightBlades: LightBladeMount[];
  thirdBrakeLight: LightBladeMount;
  turnSignals: TurnSignalMount[];
}): NPCVehicleModelSpec {
  const chassis = buildLoftedChassis(params.chassisStations, params.wheelWells);
  const greenhouse = buildGlassGreenhouse(params.glassStations);
  const interiorGeo = buildInteriorSilhouette(params.interiorBounds);

  const paintParts: GeometryPart[] = [
    { geo: chassis.paintGeo },
    { geo: greenhouse.roofAndPillarsGeo },
    ...params.extraPaintParts,
  ];
  const bodyPaintGeo = mergeGeometryParts(paintParts);
  disposeParts(paintParts);

  const trimParts: GeometryPart[] = [
    { geo: chassis.wheelWellGeo },
    { geo: greenhouse.trimMoldingGeo },
    { geo: interiorGeo },
    ...params.extraTrimParts,
  ];
  const trimMatGeo = mergeGeometryParts(trimParts);
  disposeParts(trimParts);

  const glassGeo = greenhouse.glassGeo;

  const chromeGeo = mergeGeometryParts(params.chromeParts);
  disposeParts(params.chromeParts);

  const lensCoverGeo = mergeGeometryParts(params.lensParts);
  disposeParts(params.lensParts);

  return {
    id: params.id,
    halfLength: params.halfLength,
    halfWidth: params.halfWidth,
    height: params.height,
    wheelbase: params.wheelbase,
    meanWheelRadius: params.meanWheelRadius,
    shadowWidth: params.shadowWidth,
    shadowLength: params.shadowLength,
    bodyPaintGeo,
    trimMatGeo,
    glassGeo,
    chromeGeo,
    lensCoverGeo,
    wheels: params.wheels,
    headlightProjectors: params.headlightProjectors,
    drlStrips: params.drlStrips,
    taillightBlades: params.taillightBlades,
    thirdBrakeLight: params.thirdBrakeLight,
    turnSignals: params.turnSignals,
    dispose: () => {
      bodyPaintGeo.dispose();
      trimMatGeo.dispose();
      glassGeo.dispose();
      chromeGeo.dispose();
      lensCoverGeo.dispose();
    },
  };
}

/**
 * 1. `retro_coupe` (~4.42m long, 1980s retro wedge sports coupe)
 */
function buildRetroCoupe(): NPCVehicleModelSpec {
  const wheelR = 0.32;
  const frontZ = -1.30;
  const rearZ = 1.28;
  const archR = wheelR + 0.088; // 0.408m

  const chassisStations: CrossSectionStation[] = [
    { z: -2.21, sillY: 0.21, sillHalfW: 0.44, creaseY: 0.42, creaseHalfW: 0.46, beltY: 0.54, beltHalfW: 0.43, crownY: 0.56 },
    { z: -2.15, sillY: 0.20, sillHalfW: 0.78, creaseY: 0.44, creaseHalfW: 0.82, beltY: 0.58, beltHalfW: 0.78, crownY: 0.61 },
    { z: -2.02, sillY: 0.19, sillHalfW: 0.86, creaseY: 0.49, creaseHalfW: 0.90, beltY: 0.66, beltHalfW: 0.86, crownY: 0.70 },
    { z: -1.82, sillY: 0.18, sillHalfW: 0.88, creaseY: 0.54, creaseHalfW: 0.92, beltY: 0.74, beltHalfW: 0.88, crownY: 0.78 },
    { z: -1.54, sillY: 0.18, sillHalfW: 0.88, creaseY: 0.58, creaseHalfW: 0.92, beltY: 0.80, beltHalfW: 0.89, crownY: 0.84 },
    { z: -1.30, sillY: 0.18, sillHalfW: 0.88, creaseY: 0.60, creaseHalfW: 0.92, beltY: 0.825, beltHalfW: 0.89, crownY: 0.865 },
    { z: -1.02, sillY: 0.18, sillHalfW: 0.88, creaseY: 0.61, creaseHalfW: 0.92, beltY: 0.835, beltHalfW: 0.89, crownY: 0.875 },
    { z: -0.82, sillY: 0.18, sillHalfW: 0.87, creaseY: 0.61, creaseHalfW: 0.91, beltY: 0.84, beltHalfW: 0.88, crownY: 0.875 },
    { z: -0.45, sillY: 0.18, sillHalfW: 0.87, creaseY: 0.61, creaseHalfW: 0.91, beltY: 0.845, beltHalfW: 0.88, crownY: 0.875 },
    { z: 0.0, sillY: 0.18, sillHalfW: 0.87, creaseY: 0.61, creaseHalfW: 0.91, beltY: 0.85, beltHalfW: 0.88, crownY: 0.88 },
    { z: 0.48, sillY: 0.18, sillHalfW: 0.88, creaseY: 0.62, creaseHalfW: 0.92, beltY: 0.855, beltHalfW: 0.89, crownY: 0.885 },
    { z: 0.86, sillY: 0.18, sillHalfW: 0.89, creaseY: 0.62, creaseHalfW: 0.94, beltY: 0.86, beltHalfW: 0.90, crownY: 0.89 },
    { z: 1.28, sillY: 0.18, sillHalfW: 0.90, creaseY: 0.62, creaseHalfW: 0.94, beltY: 0.86, beltHalfW: 0.91, crownY: 0.89 },
    { z: 1.64, sillY: 0.20, sillHalfW: 0.89, creaseY: 0.62, creaseHalfW: 0.93, beltY: 0.855, beltHalfW: 0.90, crownY: 0.885 },
    { z: 1.88, sillY: 0.24, sillHalfW: 0.87, creaseY: 0.61, creaseHalfW: 0.91, beltY: 0.84, beltHalfW: 0.88, crownY: 0.865 },
    { z: 2.08, sillY: 0.27, sillHalfW: 0.83, creaseY: 0.59, creaseHalfW: 0.87, beltY: 0.82, beltHalfW: 0.84, crownY: 0.84 },
    { z: 2.15, sillY: 0.29, sillHalfW: 0.76, creaseY: 0.57, creaseHalfW: 0.80, beltY: 0.80, beltHalfW: 0.77, crownY: 0.82 },
    { z: 2.21, sillY: 0.30, sillHalfW: 0.45, creaseY: 0.56, creaseHalfW: 0.47, beltY: 0.79, beltHalfW: 0.45, crownY: 0.81 },
  ];

  const wheelWells: WheelWellSpec[] = [
    { z: frontZ, centerY: wheelR, archRadius: archR, trackHalfW: 0.82, innerDepth: 0.26, flareOut: 0.048 },
    { z: rearZ, centerY: wheelR, archRadius: archR, trackHalfW: 0.84, innerDepth: 0.28, flareOut: 0.052 },
  ];

  const glassStations: GlassStation[] = [
    { z: -0.82, beltY: 0.84, beltHalfW: 0.86, roofY: 1.21, roofHalfW: 0.68 },
    { z: -0.34, beltY: 0.845, beltHalfW: 0.86, roofY: 1.24, roofHalfW: 0.68, crownLift: 0.03 },
    { z: 0.2, beltY: 0.85, beltHalfW: 0.86, roofY: 1.255, roofHalfW: 0.68, crownLift: 0.032 },
    { z: 0.74, beltY: 0.855, beltHalfW: 0.87, roofY: 1.23, roofHalfW: 0.67, crownLift: 0.025 },
    { z: 1.62, beltY: 0.85, beltHalfW: 0.86, roofY: 1.04, roofHalfW: 0.68 },
  ];

  const extraPaintParts: GeometryPart[] = [];
  const extraTrimParts: GeometryPart[] = [];
  const chromeParts: GeometryPart[] = [];
  const lensParts: GeometryPart[] = [];

  // 1. Recessed dark horizontal grille pocket & 3 horizontal slats (centered on front nose cap)
  extraTrimParts.push({
    geo: new THREE.BoxGeometry(0.84, 0.14, 0.045),
    matrix: m4(0, 0.44, -2.202),
    color: TRIM_MESH,
  });
  for (const sy of [0.405, 0.44, 0.475]) {
    extraTrimParts.push({
      geo: new THREE.BoxGeometry(0.80, 0.014, 0.055),
      matrix: m4(0, sy, -2.208),
      color: TRIM_CHARCOAL,
    });
  }

  // 2. Contoured wrap-around 80s lower lip chin spoiler + lower air dam recess
  extraTrimParts.push({
    geo: createContourPlate(
      [
        [-0.46, -2.23],
        [0.46, -2.23],
        [0.80, -2.15],
        [0.86, -2.01],
        [0.86, -1.94],
        [-0.86, -1.94],
        [-0.86, -2.01],
        [-0.80, -2.15],
      ],
      0.16,
      0.044
    ),
    color: TRIM_DARK,
  });
  extraTrimParts.push({
    geo: new THREE.BoxGeometry(0.82, 0.075, 0.045),
    matrix: m4(0, 0.27, -2.204),
    color: TRIM_MESH,
  });

  // 3. Semi-pop-up twin headlight pod lids (painted wedge caps sitting above recessed lamps)
  for (const side of [-1, 1] as const) {
    extraPaintParts.push({
      geo: new THREE.BoxGeometry(0.30, 0.046, 0.20),
      matrix: m4(side * 0.62, 0.598, -2.08, 0.16, -side * 0.16, 0),
    });
  }

  // Headlight buckets + clear polycarbonate lens covers flush along front wedge fascia
  addMirroredLightHousings(extraTrimParts, chromeParts, lensParts, {
    xAbs: 0.62,
    y: 0.535,
    z: -2.19,
    w: 0.27,
    h: 0.072,
    yawAbs: 0.165,
    isFront: true,
    recessDepth: 0.034,
    includeReflectorRings: true,
  });

  // 4. Black 80s side-skirt strakes + rub strip molding + rear brake-duct strakes
  for (const side of [-1, 1] as const) {
    extraTrimParts.push({
      geo: new THREE.BoxGeometry(0.055, 0.055, 1.68),
      matrix: m4(side * 0.875, 0.20, 0.0),
      color: TRIM_DARK,
    });
    for (const sz of [0.68, 0.76]) {
      extraTrimParts.push({
        geo: new THREE.BoxGeometry(0.045, 0.12, 0.025),
        matrix: m4(side * 0.895, 0.25, sz),
        color: TRIM_CHARCOAL,
      });
    }
    extraTrimParts.push({
      geo: new THREE.BoxGeometry(0.026, 0.044, 1.66),
      matrix: m4(side * 0.908, 0.59, -0.02),
      color: TRIM_CHARCOAL,
    });
  }

  addMirrorsAndDoorHandles(extraPaintParts, extraTrimParts, 0.95, 0.89, -0.56, 0.895, 0.77, [0.34], 0.145, 0.082, 0.12);

  // 5. Rear window louvers (6 slats sloping cleanly along fastback glass + side rails)
  for (const side of [-1, 1] as const) {
    extraTrimParts.push({
      geo: new THREE.BoxGeometry(0.028, 0.032, 0.84),
      matrix: m4(side * 0.60, 1.07, 1.18, 0.27, 0, 0),
      color: TRIM_DARK,
    });
  }
  for (let i = 0; i < 6; i++) {
    const t = i / 5;
    const lz = THREE.MathUtils.lerp(0.84, 1.50, t);
    const ly = THREE.MathUtils.lerp(1.22, 0.98, t);
    const lw = THREE.MathUtils.lerp(1.24, 1.30, t);
    extraTrimParts.push({
      geo: new THREE.BoxGeometry(lw, 0.022, 0.088),
      matrix: m4(0, ly, lz, 0.08, 0, 0),
      color: TRIM_DARK,
    });
  }

  // 6. Integrated painted ducktail/wing spoiler + rear garnish panel + taillight buckets
  addRearWingSpoiler(extraPaintParts, extraTrimParts, 1.62, 2.04, 0.93, 0.24, -0.18, 0.86, true);

  // Full-width dark rear center taillight garnish + contoured lower bumper valence
  extraTrimParts.push({
    geo: new THREE.BoxGeometry(0.86, 0.115, 0.032),
    matrix: m4(0, 0.68, 2.205),
    color: TRIM_MESH,
  });
  extraTrimParts.push({
    geo: createContourPlate(
      [
        [-0.76, 2.13],
        [0.76, 2.13],
        [0.45, 2.22],
        [-0.45, 2.22],
      ],
      0.27,
      0.085
    ),
    color: TRIM_DARK,
  });

  addMirroredLightHousings(extraTrimParts, chromeParts, lensParts, {
    xAbs: 0.63,
    y: 0.685,
    z: 2.19,
    w: 0.30,
    h: 0.10,
    yawAbs: 0.18,
    isFront: false,
    recessDepth: 0.032,
  });

  // 7. Dual twin-tip chrome exhausts (4 tips: 2 left, 2 right)
  addExhaustOutlets(chromeParts, extraTrimParts, [-0.55, -0.46, 0.46, 0.55], 0.245, 2.185, 0.034, 0.12);

  return finalizeVehicleSpec({
    id: 'retro_coupe',
    halfLength: 2.21,
    halfWidth: 0.96,
    height: 1.31,
    wheelbase: rearZ - frontZ,
    meanWheelRadius: wheelR,
    shadowWidth: 2.48,
    shadowLength: 4.92,
    chassisStations,
    wheelWells,
    glassStations,
    interiorBounds: {
      frontZ: -0.92,
      rearZ: 0.85,
      floorY: 0.36,
      roofY: 1.24,
      halfWidth: 0.64,
      includeRearBench: true,
    },
    extraPaintParts,
    extraTrimParts,
    chromeParts,
    lensParts,
    wheels: buildWheelMounts(frontZ, rearZ, 0.78, 0.785, wheelR, 0.22, 0.25, 'turbine_5', 0x3b424d),
    headlightProjectors: [
      { x: -0.56, y: 0.535, z: -2.208, w: 0.10, h: 0.052, ry: 0.165 },
      { x: -0.68, y: 0.535, z: -2.188, w: 0.10, h: 0.052, ry: 0.165 },
      { x: 0.56, y: 0.535, z: -2.208, w: 0.10, h: 0.052, ry: -0.165 },
      { x: 0.68, y: 0.535, z: -2.188, w: 0.10, h: 0.052, ry: -0.165 },
    ],
    drlStrips: [
      { x: -0.62, y: 0.365, z: -2.204, w: 0.20, h: 0.026, d: 0.025, ry: 0.165 },
      { x: 0.62, y: 0.365, z: -2.204, w: 0.20, h: 0.026, d: 0.025, ry: -0.165 },
    ],
    taillightBlades: [
      { x: -0.63, y: 0.705, z: 2.206, w: 0.28, h: 0.034, d: 0.026, ry: -0.18 },
      { x: -0.63, y: 0.658, z: 2.206, w: 0.28, h: 0.03, d: 0.026, ry: -0.18 },
      { x: 0.63, y: 0.705, z: 2.206, w: 0.28, h: 0.034, d: 0.026, ry: 0.18 },
      { x: 0.63, y: 0.658, z: 2.206, w: 0.28, h: 0.03, d: 0.026, ry: 0.18 },
    ],
    thirdBrakeLight: { x: 0, y: 0.945, z: 2.14, w: 0.42, h: 0.028, d: 0.032 },
    turnSignals: [
      { x: -0.80, y: 0.49, z: -2.12, w: 0.085, h: 0.048, d: 0.095, side: -1 },
      { x: 0.80, y: 0.49, z: -2.12, w: 0.085, h: 0.048, d: 0.095, side: 1 },
      { x: -0.96, y: 0.895, z: -0.615, w: 0.09, h: 0.022, d: 0.032, side: -1 },
      { x: 0.96, y: 0.895, z: -0.615, w: 0.09, h: 0.022, d: 0.032, side: 1 },
      { x: -0.80, y: 0.68, z: 2.14, w: 0.085, h: 0.072, d: 0.095, side: -1 },
      { x: 0.80, y: 0.68, z: 2.14, w: 0.085, h: 0.072, d: 0.095, side: 1 },
    ],
  });
}

/**
 * 2. `sports_fastback` (~4.86m long, modern executive fastback sports sedan)
 */
function buildSportsFastback(): NPCVehicleModelSpec {
  const wheelR = 0.34;
  const frontZ = -1.45;
  const rearZ = 1.43;
  const archR = wheelR + 0.09; // 0.43m

  const chassisStations: CrossSectionStation[] = [
    { z: -2.43, sillY: 0.19, sillHalfW: 0.45, creaseY: 0.46, creaseHalfW: 0.47, beltY: 0.62, beltHalfW: 0.44, crownY: 0.65 },
    { z: -2.35, sillY: 0.18, sillHalfW: 0.81, creaseY: 0.49, creaseHalfW: 0.85, beltY: 0.66, beltHalfW: 0.81, crownY: 0.70, powerBulge: 0.01 },
    { z: -2.20, sillY: 0.17, sillHalfW: 0.91, creaseY: 0.53, creaseHalfW: 0.95, beltY: 0.72, beltHalfW: 0.91, crownY: 0.76, powerBulge: 0.018 },
    { z: -1.98, sillY: 0.17, sillHalfW: 0.93, creaseY: 0.58, creaseHalfW: 0.97, beltY: 0.80, beltHalfW: 0.93, crownY: 0.84, powerBulge: 0.025 },
    { z: -1.70, sillY: 0.17, sillHalfW: 0.93, creaseY: 0.61, creaseHalfW: 0.97, beltY: 0.85, beltHalfW: 0.94, crownY: 0.89, powerBulge: 0.025 },
    { z: -1.45, sillY: 0.17, sillHalfW: 0.93, creaseY: 0.62, creaseHalfW: 0.97, beltY: 0.875, beltHalfW: 0.94, crownY: 0.915, powerBulge: 0.025 },
    { z: -1.16, sillY: 0.17, sillHalfW: 0.93, creaseY: 0.63, creaseHalfW: 0.97, beltY: 0.885, beltHalfW: 0.94, crownY: 0.925, powerBulge: 0.022 },
    { z: -0.92, sillY: 0.17, sillHalfW: 0.92, creaseY: 0.63, creaseHalfW: 0.96, beltY: 0.89, beltHalfW: 0.93, crownY: 0.925, powerBulge: 0.01 },
    { z: -0.50, sillY: 0.17, sillHalfW: 0.92, creaseY: 0.63, creaseHalfW: 0.96, beltY: 0.89, beltHalfW: 0.93, crownY: 0.92 },
    { z: 0.0, sillY: 0.17, sillHalfW: 0.92, creaseY: 0.63, creaseHalfW: 0.96, beltY: 0.895, beltHalfW: 0.93, crownY: 0.925 },
    { z: 0.55, sillY: 0.17, sillHalfW: 0.93, creaseY: 0.64, creaseHalfW: 0.97, beltY: 0.90, beltHalfW: 0.94, crownY: 0.93 },
    { z: 0.98, sillY: 0.17, sillHalfW: 0.94, creaseY: 0.64, creaseHalfW: 0.99, beltY: 0.905, beltHalfW: 0.95, crownY: 0.935 },
    { z: 1.43, sillY: 0.17, sillHalfW: 0.95, creaseY: 0.64, creaseHalfW: 0.99, beltY: 0.905, beltHalfW: 0.96, crownY: 0.935 },
    { z: 1.80, sillY: 0.19, sillHalfW: 0.94, creaseY: 0.64, creaseHalfW: 0.98, beltY: 0.895, beltHalfW: 0.95, crownY: 0.925 },
    { z: 2.06, sillY: 0.22, sillHalfW: 0.91, creaseY: 0.63, creaseHalfW: 0.95, beltY: 0.875, beltHalfW: 0.92, crownY: 0.905 },
    { z: 2.24, sillY: 0.25, sillHalfW: 0.86, creaseY: 0.61, creaseHalfW: 0.90, beltY: 0.85, beltHalfW: 0.87, crownY: 0.875 },
    { z: 2.35, sillY: 0.27, sillHalfW: 0.78, creaseY: 0.59, creaseHalfW: 0.82, beltY: 0.83, beltHalfW: 0.79, crownY: 0.855 },
    { z: 2.43, sillY: 0.28, sillHalfW: 0.46, creaseY: 0.58, creaseHalfW: 0.48, beltY: 0.82, beltHalfW: 0.45, crownY: 0.845 },
  ];

  const wheelWells: WheelWellSpec[] = [
    { z: frontZ, centerY: wheelR, archRadius: archR, trackHalfW: 0.87, innerDepth: 0.28, flareOut: 0.042 },
    { z: rearZ, centerY: wheelR, archRadius: archR, trackHalfW: 0.89, innerDepth: 0.29, flareOut: 0.048 },
  ];

  const glassStations: GlassStation[] = [
    { z: -0.92, beltY: 0.89, beltHalfW: 0.91, roofY: 1.26, roofHalfW: 0.71 },
    { z: -0.36, beltY: 0.89, beltHalfW: 0.91, roofY: 1.32, roofHalfW: 0.71, crownLift: 0.036 },
    { z: 0.12, beltY: 0.895, beltHalfW: 0.91, roofY: 1.34, roofHalfW: 0.71, crownLift: 0.038 },
    { z: 0.64, beltY: 0.90, beltHalfW: 0.92, roofY: 1.315, roofHalfW: 0.70, crownLift: 0.032 },
    { z: 1.06, beltY: 0.90, beltHalfW: 0.92, roofY: 1.24, roofHalfW: 0.69, crownLift: 0.025 },
    { z: 1.88, beltY: 0.89, beltHalfW: 0.90, roofY: 1.02, roofHalfW: 0.68 },
  ];

  const extraPaintParts: GeometryPart[] = [];
  const extraTrimParts: GeometryPart[] = [];
  const chromeParts: GeometryPart[] = [];
  const lensParts: GeometryPart[] = [];

  // 1. Wide hexagonal slatted dark grille + brushed chrome 6-segment surround ring
  const hexShape = new THREE.Shape();
  hexShape.moveTo(-0.35, 0.13);
  hexShape.lineTo(0.35, 0.13);
  hexShape.lineTo(0.43, 0.01);
  hexShape.lineTo(0.36, -0.14);
  hexShape.lineTo(-0.36, -0.14);
  hexShape.lineTo(-0.43, 0.01);
  hexShape.closePath();
  const grilleGeo = new THREE.ExtrudeGeometry(hexShape, { depth: 0.04, bevelEnabled: false });
  extraTrimParts.push({
    geo: grilleGeo,
    matrix: m4(0, 0.455, -2.442),
    color: TRIM_MESH,
  });

  // 5 Horizontal slatted bars across hexagonal grille
  for (let i = 0; i < 5; i++) {
    const sy = 0.35 + i * 0.052;
    const sw = 0.70 + (i === 2 ? 0.12 : i === 1 || i === 3 ? 0.07 : 0);
    extraTrimParts.push({
      geo: new THREE.BoxGeometry(sw, 0.016, 0.055),
      matrix: m4(0, sy, -2.435),
      color: TRIM_CHARCOAL,
    });
  }

  // Brushed chrome hexagonal surround ring (6 crisp perimeter segments)
  const hexPts: Array<[number, number]> = [
    [-0.35, 0.585],
    [0.35, 0.585],
    [0.43, 0.465],
    [0.36, 0.315],
    [-0.36, 0.315],
    [-0.43, 0.465],
  ];
  for (let i = 0; i < hexPts.length; i++) {
    const [ax, ay] = hexPts[i];
    const [bx, by] = hexPts[(i + 1) % hexPts.length];
    const len = Math.hypot(bx - ax, by - ay);
    const ang = Math.atan2(by - ay, bx - ax);
    chromeParts.push({
      geo: new THREE.BoxGeometry(len + 0.015, 0.022, 0.032),
      matrix: m4((ax + bx) * 0.5, (ay + by) * 0.5, -2.432, 0, 0, ang),
      color: CHROME_BRUSHED,
    });
  }

  // 2. Contoured lower front carbon/ABS splitter & corner air curtains
  extraTrimParts.push({
    geo: createContourPlate(
      [
        [-0.46, -2.45],
        [0.46, -2.45],
        [0.82, -2.36],
        [0.92, -2.20],
        [0.92, -2.14],
        [-0.92, -2.14],
        [-0.92, -2.20],
        [-0.82, -2.36],
      ],
      0.145,
      0.04
    ),
    color: TRIM_DARK,
  });

  for (const side of [-1, 1] as const) {
    extraTrimParts.push({
      geo: new THREE.BoxGeometry(0.035, 0.09, 0.22),
      matrix: m4(side * 0.90, 0.185, -2.24, 0, -side * 0.18, 0),
      color: TRIM_DARK,
    });
    // Corner air curtain recessed intakes & diagonal aero strake blade
    extraTrimParts.push({
      geo: new THREE.BoxGeometry(0.23, 0.17, 0.055),
      matrix: m4(side * 0.76, 0.36, -2.33, 0, -side * 0.23, 0),
      color: TRIM_MESH,
    });
    extraTrimParts.push({
      geo: new THREE.BoxGeometry(0.21, 0.02, 0.075),
      matrix: m4(side * 0.76, 0.36, -2.335, 0, -side * 0.23, side * 0.08),
      color: TRIM_CHARCOAL,
    });
  }

  // 3. Recessed headlight buckets + clear polycarbonate lens covers
  addMirroredLightHousings(extraTrimParts, chromeParts, lensParts, {
    xAbs: 0.68,
    y: 0.60,
    z: -2.392,
    w: 0.30,
    h: 0.078,
    yawAbs: 0.21,
    isFront: true,
    recessDepth: 0.034,
    includeReflectorRings: true,
  });

  // 4. Lower side aero sill extensions + aero mirrors on stalks + satin-black door handles
  for (const side of [-1, 1] as const) {
    extraTrimParts.push({
      geo: new THREE.BoxGeometry(0.055, 0.05, 1.92),
      matrix: m4(side * 0.925, 0.185, -0.02),
      color: TRIM_DARK,
    });
  }
  addMirrorsAndDoorHandles(extraPaintParts, extraTrimParts, 1.00, 0.945, -0.60, 0.948, 0.815, [-0.04, 0.84], 0.16, 0.086, 0.13);

  // 5. Subtle body-colored fastback decklip spoiler + contoured rear diffuser + chrome twin oval exhausts
  extraPaintParts.push({
    geo: new THREE.BoxGeometry(1.50, 0.045, 0.16),
    matrix: m4(0, 0.878, 2.33, -0.22, 0, 0),
  });

  // Dark full-width center taillight bar + clear lens strip
  extraTrimParts.push({
    geo: new THREE.BoxGeometry(0.88, 0.042, 0.03),
    matrix: m4(0, 0.75, 2.425),
    color: TRIM_MESH,
  });
  lensParts.push({
    geo: new THREE.BoxGeometry(0.88, 0.044, 0.012),
    matrix: m4(0, 0.75, 2.444),
  });

  addMirroredLightHousings(extraTrimParts, chromeParts, lensParts, {
    xAbs: 0.66,
    y: 0.75,
    z: 2.396,
    w: 0.31,
    h: 0.072,
    yawAbs: 0.22,
    isFront: false,
    recessDepth: 0.03,
  });

  // Contoured sculpted rear diffuser + 4 vertical aero diffuser fins
  extraTrimParts.push({
    geo: createContourPlate(
      [
        [-0.82, 2.26],
        [0.82, 2.26],
        [0.78, 2.36],
        [0.46, 2.44],
        [-0.46, 2.44],
        [-0.78, 2.36],
      ],
      0.19,
      0.11
    ),
    color: TRIM_DARK,
  });
  for (const fx of [-0.28, -0.10, 0.10, 0.28]) {
    extraTrimParts.push({
      geo: new THREE.BoxGeometry(0.024, 0.11, 0.18),
      matrix: m4(fx, 0.225, 2.37),
      color: TRIM_CHARCOAL,
    });
  }

  // Twin oval chrome exhaust finishers (scaled 1.48x wide, 0.8x tall for oval RS look)
  addExhaustOutlets(chromeParts, extraTrimParts, [-0.56, 0.56], 0.25, 2.385, 0.046, 0.12, 1.48, 0.8);

  return finalizeVehicleSpec({
    id: 'sports_fastback',
    halfLength: 2.43,
    halfWidth: 1.02,
    height: 1.38,
    wheelbase: rearZ - frontZ,
    meanWheelRadius: wheelR,
    shadowWidth: 2.68,
    shadowLength: 5.36,
    chassisStations,
    wheelWells,
    glassStations,
    interiorBounds: {
      frontZ: -1.00,
      rearZ: 1.18,
      floorY: 0.38,
      roofY: 1.32,
      halfWidth: 0.67,
      includeRearBench: true,
    },
    extraPaintParts,
    extraTrimParts,
    chromeParts,
    lensParts,
    wheels: buildWheelMounts(frontZ, rearZ, 0.82, 0.83, wheelR, 0.24, 0.26, 'forged_10', 0xb91c1c),
    headlightProjectors: [
      { x: -0.61, y: 0.602, z: -2.42, w: 0.105, h: 0.046, ry: 0.21 },
      { x: -0.74, y: 0.602, z: -2.392, w: 0.105, h: 0.046, ry: 0.21 },
      { x: 0.61, y: 0.602, z: -2.42, w: 0.105, h: 0.046, ry: -0.21 },
      { x: 0.74, y: 0.602, z: -2.392, w: 0.105, h: 0.046, ry: -0.21 },
    ],
    drlStrips: [
      { x: -0.68, y: 0.566, z: -2.406, w: 0.29, h: 0.02, d: 0.024, ry: 0.21, rz: -0.04 },
      { x: 0.68, y: 0.566, z: -2.406, w: 0.29, h: 0.02, d: 0.024, ry: -0.21, rz: 0.04 },
    ],
    taillightBlades: [
      { x: 0, y: 0.75, z: 2.435, w: 0.84, h: 0.022, d: 0.022 },
      { x: -0.66, y: 0.75, z: 2.412, w: 0.29, h: 0.04, d: 0.026, ry: -0.22 },
      { x: 0.66, y: 0.75, z: 2.412, w: 0.29, h: 0.04, d: 0.026, ry: 0.22 },
    ],
    thirdBrakeLight: { x: 0, y: 0.902, z: 2.398, w: 0.48, h: 0.026, d: 0.03 },
    turnSignals: [
      { x: -0.85, y: 0.585, z: -2.33, w: 0.085, h: 0.036, d: 0.095, side: -1 },
      { x: 0.85, y: 0.585, z: -2.33, w: 0.085, h: 0.036, d: 0.095, side: 1 },
      { x: -1.01, y: 0.95, z: -0.66, w: 0.095, h: 0.022, d: 0.034, side: -1 },
      { x: 1.01, y: 0.95, z: -0.66, w: 0.095, h: 0.022, d: 0.034, side: 1 },
      { x: -0.83, y: 0.75, z: 2.34, w: 0.085, h: 0.048, d: 0.095, side: -1 },
      { x: 0.83, y: 0.75, z: 2.34, w: 0.085, h: 0.048, d: 0.095, side: 1 },
    ],
  });
}

/**
 * 3. `compact_hatch` (~4.08m long, sport compact 5-door hot-hatch)
 */
function buildCompactHatch(): NPCVehicleModelSpec {
  const wheelR = 0.31;
  const frontZ = -1.24;
  const rearZ = 1.22;
  const archR = wheelR + 0.088; // 0.398m

  const chassisStations: CrossSectionStation[] = [
    { z: -2.04, sillY: 0.21, sillHalfW: 0.44, creaseY: 0.48, creaseHalfW: 0.46, beltY: 0.65, beltHalfW: 0.43, crownY: 0.68 },
    { z: -1.96, sillY: 0.20, sillHalfW: 0.76, creaseY: 0.51, creaseHalfW: 0.80, beltY: 0.69, beltHalfW: 0.76, crownY: 0.73 },
    { z: -1.84, sillY: 0.19, sillHalfW: 0.84, creaseY: 0.55, creaseHalfW: 0.88, beltY: 0.74, beltHalfW: 0.83, crownY: 0.78 },
    { z: -1.66, sillY: 0.19, sillHalfW: 0.86, creaseY: 0.58, creaseHalfW: 0.89, beltY: 0.79, beltHalfW: 0.85, crownY: 0.83 },
    { z: -1.44, sillY: 0.19, sillHalfW: 0.86, creaseY: 0.60, creaseHalfW: 0.895, beltY: 0.825, beltHalfW: 0.86, crownY: 0.865 },
    { z: -1.24, sillY: 0.19, sillHalfW: 0.86, creaseY: 0.62, creaseHalfW: 0.895, beltY: 0.84, beltHalfW: 0.86, crownY: 0.88 },
    { z: -0.98, sillY: 0.19, sillHalfW: 0.86, creaseY: 0.63, creaseHalfW: 0.895, beltY: 0.85, beltHalfW: 0.86, crownY: 0.89 },
    { z: -0.74, sillY: 0.19, sillHalfW: 0.855, creaseY: 0.64, creaseHalfW: 0.89, beltY: 0.855, beltHalfW: 0.86, crownY: 0.89 },
    { z: -0.30, sillY: 0.19, sillHalfW: 0.855, creaseY: 0.65, creaseHalfW: 0.89, beltY: 0.865, beltHalfW: 0.86, crownY: 0.895 },
    { z: 0.20, sillY: 0.19, sillHalfW: 0.855, creaseY: 0.66, creaseHalfW: 0.89, beltY: 0.875, beltHalfW: 0.86, crownY: 0.90 },
    { z: 0.78, sillY: 0.19, sillHalfW: 0.86, creaseY: 0.67, creaseHalfW: 0.90, beltY: 0.88, beltHalfW: 0.865, crownY: 0.905 },
    { z: 1.22, sillY: 0.19, sillHalfW: 0.86, creaseY: 0.67, creaseHalfW: 0.90, beltY: 0.885, beltHalfW: 0.865, crownY: 0.91 },
    { z: 1.60, sillY: 0.21, sillHalfW: 0.85, creaseY: 0.66, creaseHalfW: 0.89, beltY: 0.88, beltHalfW: 0.855, crownY: 0.90 },
    { z: 1.82, sillY: 0.24, sillHalfW: 0.82, creaseY: 0.64, creaseHalfW: 0.86, beltY: 0.865, beltHalfW: 0.825, crownY: 0.885 },
    { z: 1.92, sillY: 0.27, sillHalfW: 0.77, creaseY: 0.62, creaseHalfW: 0.81, beltY: 0.85, beltHalfW: 0.77, crownY: 0.87 },
    { z: 1.96, sillY: 0.28, sillHalfW: 0.74, creaseY: 0.61, creaseHalfW: 0.78, beltY: 0.84, beltHalfW: 0.75, crownY: 0.86 },
    { z: 2.04, sillY: 0.29, sillHalfW: 0.45, creaseY: 0.60, creaseHalfW: 0.47, beltY: 0.835, beltHalfW: 0.45, crownY: 0.85 },
  ];

  const wheelWells: WheelWellSpec[] = [
    { z: frontZ, centerY: wheelR, archRadius: archR, trackHalfW: 0.80, innerDepth: 0.25, flareOut: 0.036 },
    { z: rearZ, centerY: wheelR, archRadius: archR, trackHalfW: 0.80, innerDepth: 0.25, flareOut: 0.038 },
  ];

  const glassStations: GlassStation[] = [
    { z: -0.74, beltY: 0.855, beltHalfW: 0.84, roofY: 1.29, roofHalfW: 0.68 },
    { z: -0.18, beltY: 0.865, beltHalfW: 0.84, roofY: 1.385, roofHalfW: 0.68, crownLift: 0.036 },
    { z: 0.45, beltY: 0.875, beltHalfW: 0.845, roofY: 1.40, roofHalfW: 0.68, crownLift: 0.038 },
    { z: 1.38, beltY: 0.88, beltHalfW: 0.84, roofY: 1.375, roofHalfW: 0.66, crownLift: 0.03 },
    { z: 1.88, beltY: 0.86, beltHalfW: 0.81, roofY: 1.00, roofHalfW: 0.64 },
  ];

  const extraPaintParts: GeometryPart[] = [];
  const extraTrimParts: GeometryPart[] = [];
  const chromeParts: GeometryPart[] = [];
  const lensParts: GeometryPart[] = [];

  // 1. Slim upper hot-hatch grille bar + chrome accent line + lower honeycomb intake grille
  extraTrimParts.push({
    geo: new THREE.BoxGeometry(0.84, 0.065, 0.045),
    matrix: m4(0, 0.60, -2.035),
    color: TRIM_MESH,
  });
  chromeParts.push({
    geo: new THREE.BoxGeometry(0.80, 0.016, 0.052),
    matrix: m4(0, 0.58, -2.04),
    color: CHROME_BRIGHT,
  });

  // Lower honeycomb intake grille (backing + crisscrossing diagonal lattice ribs)
  extraTrimParts.push({
    geo: new THREE.BoxGeometry(0.86, 0.19, 0.05),
    matrix: m4(0, 0.34, -2.035),
    color: TRIM_MESH,
  });
  for (let i = -4; i <= 4; i++) {
    const gx = i * 0.092;
    extraTrimParts.push({
      geo: new THREE.BoxGeometry(0.014, 0.18, 0.062),
      matrix: m4(gx, 0.34, -2.038, 0, 0, 0.52),
      color: TRIM_CHARCOAL,
    });
    extraTrimParts.push({
      geo: new THREE.BoxGeometry(0.014, 0.18, 0.062),
      matrix: m4(gx, 0.34, -2.038, 0, 0, -0.52),
      color: TRIM_CHARCOAL,
    });
  }

  // Contoured lower front sport chin lip
  extraTrimParts.push({
    geo: createContourPlate(
      [
        [-0.44, -2.05],
        [0.44, -2.05],
        [0.77, -1.96],
        [0.84, -1.84],
        [0.84, -1.78],
        [-0.84, -1.78],
        [-0.84, -1.84],
        [-0.77, -1.96],
      ],
      0.165,
      0.038
    ),
    color: TRIM_DARK,
  });

  // 2. Headlight buckets + clear polycarbonate lens covers
  addMirroredLightHousings(extraTrimParts, chromeParts, lensParts, {
    xAbs: 0.63,
    y: 0.625,
    z: -2.008,
    w: 0.27,
    h: 0.086,
    yawAbs: 0.23,
    isFront: true,
    recessDepth: 0.032,
    includeReflectorRings: true,
  });

  // 3. Lower side skirts + door mirrors + 5-door handles + shark-fin roof antenna
  for (const side of [-1, 1] as const) {
    extraTrimParts.push({
      geo: new THREE.BoxGeometry(0.048, 0.045, 1.54),
      matrix: m4(side * 0.855, 0.20, -0.01),
      color: TRIM_DARK,
    });
  }
  addMirrorsAndDoorHandles(extraPaintParts, extraTrimParts, 0.935, 0.91, -0.44, 0.878, 0.80, [-0.04, 0.72], 0.145, 0.084, 0.12);

  // Shark-fin roof antenna
  const finShape = new THREE.Shape();
  finShape.moveTo(0, 0);
  finShape.lineTo(0.16, 0);
  finShape.lineTo(0.14, 0.072);
  finShape.lineTo(0.04, 0.018);
  finShape.closePath();
  const finGeo = new THREE.ExtrudeGeometry(finShape, {
    depth: 0.026,
    bevelEnabled: true,
    bevelThickness: 0.004,
    bevelSize: 0.004,
    bevelSegments: 2,
  });
  finGeo.translate(0, 0, -0.013);
  finGeo.rotateY(-Math.PI / 2);
  extraPaintParts.push({
    geo: finGeo,
    matrix: m4(0, 1.395, 1.05),
  });

  // 4. Body-colored rear roof spoiler wing + recessed rear license-plate pocket + taillight buckets
  addRearWingSpoiler(extraPaintParts, extraTrimParts, 1.34, 1.54, 1.405, 0.26, -0.08, 1.365, true);

  extraTrimParts.push({
    geo: new THREE.BoxGeometry(0.56, 0.17, 0.032),
    matrix: m4(0, 0.51, 2.036),
    color: TRIM_DARK,
  });
  extraTrimParts.push({
    geo: new THREE.BoxGeometry(0.49, 0.12, 0.024),
    matrix: m4(0, 0.51, 2.044),
    color: PLATE_SURFACE,
  });

  addMirroredLightHousings(extraTrimParts, chromeParts, lensParts, {
    xAbs: 0.63,
    y: 0.77,
    z: 2.006,
    w: 0.27,
    h: 0.105,
    yawAbs: 0.24,
    isFront: false,
    recessDepth: 0.03,
  });

  // Contoured sporty rear diffuser + twin round chrome exhausts
  extraTrimParts.push({
    geo: createContourPlate(
      [
        [-0.75, 1.90],
        [0.75, 1.90],
        [0.72, 1.97],
        [0.45, 2.045],
        [-0.45, 2.045],
        [-0.72, 1.97],
      ],
      0.20,
      0.11
    ),
    color: TRIM_DARK,
  });
  addExhaustOutlets(chromeParts, extraTrimParts, [-0.46, 0.46], 0.245, 2.005, 0.042, 0.105);

  return finalizeVehicleSpec({
    id: 'compact_hatch',
    halfLength: 2.04,
    halfWidth: 0.94,
    height: 1.47,
    wheelbase: rearZ - frontZ,
    meanWheelRadius: wheelR,
    shadowWidth: 2.42,
    shadowLength: 4.52,
    chassisStations,
    wheelWells,
    glassStations,
    interiorBounds: {
      frontZ: -0.82,
      rearZ: 1.32,
      floorY: 0.42,
      roofY: 1.38,
      halfWidth: 0.63,
      includeRearBench: true,
    },
    extraPaintParts,
    extraTrimParts,
    chromeParts,
    lensParts,
    wheels: buildWheelMounts(frontZ, rearZ, 0.76, 0.76, wheelR, 0.21, 0.21, 'forged_10', 0xd97706),
    headlightProjectors: [
      { x: -0.57, y: 0.625, z: -2.032, w: 0.092, h: 0.052, ry: 0.23 },
      { x: -0.68, y: 0.625, z: -2.006, w: 0.092, h: 0.052, ry: 0.23 },
      { x: 0.57, y: 0.625, z: -2.032, w: 0.092, h: 0.052, ry: -0.23 },
      { x: 0.68, y: 0.625, z: -2.006, w: 0.092, h: 0.052, ry: -0.23 },
    ],
    drlStrips: [
      { x: -0.63, y: 0.585, z: -2.02, w: 0.24, h: 0.02, d: 0.022, ry: 0.23, rz: -0.05 },
      { x: 0.63, y: 0.585, z: -2.02, w: 0.24, h: 0.02, d: 0.022, ry: -0.23, rz: 0.05 },
    ],
    taillightBlades: [
      { x: -0.63, y: 0.785, z: 2.02, w: 0.25, h: 0.04, d: 0.026, ry: -0.24 },
      { x: -0.61, y: 0.742, z: 2.022, w: 0.22, h: 0.026, d: 0.026, ry: -0.24 },
      { x: 0.63, y: 0.785, z: 2.02, w: 0.25, h: 0.04, d: 0.026, ry: 0.24 },
      { x: 0.61, y: 0.742, z: 2.022, w: 0.22, h: 0.026, d: 0.026, ry: 0.24 },
    ],
    thirdBrakeLight: { x: 0, y: 1.415, z: 1.675, w: 0.38, h: 0.026, d: 0.03 },
    turnSignals: [
      { x: -0.78, y: 0.60, z: -1.94, w: 0.08, h: 0.045, d: 0.09, side: -1 },
      { x: 0.78, y: 0.60, z: -1.94, w: 0.08, h: 0.045, d: 0.09, side: 1 },
      { x: -0.94, y: 0.915, z: -0.495, w: 0.085, h: 0.022, d: 0.032, side: -1 },
      { x: 0.94, y: 0.915, z: -0.495, w: 0.085, h: 0.022, d: 0.032, side: 1 },
      { x: -0.78, y: 0.76, z: 1.94, w: 0.08, h: 0.065, d: 0.095, side: -1 },
      { x: 0.78, y: 0.76, z: 1.94, w: 0.08, h: 0.065, d: 0.095, side: 1 },
    ],
  });
}

/**
 * 4. `family_suv` (~4.90m long, full-size performance SUV / crossover)
 */
function buildFamilySuv(): NPCVehicleModelSpec {
  const wheelR = 0.39;
  const frontZ = -1.48;
  const rearZ = 1.46;
  const archR = wheelR + 0.095; // 0.485m

  const chassisStations: CrossSectionStation[] = [
    { z: -2.45, sillY: 0.26, sillHalfW: 0.50, creaseY: 0.64, creaseHalfW: 0.52, beltY: 0.95, beltHalfW: 0.49, crownY: 0.99 },
    { z: -2.37, sillY: 0.24, sillHalfW: 0.87, creaseY: 0.67, creaseHalfW: 0.91, beltY: 0.97, beltHalfW: 0.86, crownY: 1.02 },
    { z: -2.24, sillY: 0.22, sillHalfW: 0.96, creaseY: 0.70, creaseHalfW: 1.00, beltY: 1.00, beltHalfW: 0.95, crownY: 1.05, powerBulge: 0.014 },
    { z: -2.02, sillY: 0.22, sillHalfW: 0.98, creaseY: 0.73, creaseHalfW: 1.02, beltY: 1.03, beltHalfW: 0.97, crownY: 1.08, powerBulge: 0.018 },
    { z: -1.75, sillY: 0.22, sillHalfW: 0.98, creaseY: 0.75, creaseHalfW: 1.02, beltY: 1.055, beltHalfW: 0.98, crownY: 1.105, powerBulge: 0.018 },
    { z: -1.48, sillY: 0.22, sillHalfW: 0.98, creaseY: 0.77, creaseHalfW: 1.02, beltY: 1.07, beltHalfW: 0.98, crownY: 1.12, powerBulge: 0.016 },
    { z: -1.16, sillY: 0.22, sillHalfW: 0.98, creaseY: 0.78, creaseHalfW: 1.02, beltY: 1.08, beltHalfW: 0.98, crownY: 1.125, powerBulge: 0.01 },
    { z: -0.84, sillY: 0.22, sillHalfW: 0.975, creaseY: 0.78, creaseHalfW: 1.015, beltY: 1.085, beltHalfW: 0.975, crownY: 1.125 },
    { z: -0.30, sillY: 0.22, sillHalfW: 0.975, creaseY: 0.79, creaseHalfW: 1.015, beltY: 1.09, beltHalfW: 0.975, crownY: 1.125 },
    { z: 0.30, sillY: 0.22, sillHalfW: 0.975, creaseY: 0.795, creaseHalfW: 1.015, beltY: 1.095, beltHalfW: 0.975, crownY: 1.13 },
    { z: 0.90, sillY: 0.22, sillHalfW: 0.98, creaseY: 0.80, creaseHalfW: 1.02, beltY: 1.10, beltHalfW: 0.98, crownY: 1.135 },
    { z: 1.46, sillY: 0.22, sillHalfW: 0.98, creaseY: 0.80, creaseHalfW: 1.02, beltY: 1.10, beltHalfW: 0.98, crownY: 1.135 },
    { z: 1.92, sillY: 0.24, sillHalfW: 0.97, creaseY: 0.79, creaseHalfW: 1.01, beltY: 1.09, beltHalfW: 0.97, crownY: 1.12 },
    { z: 2.16, sillY: 0.27, sillHalfW: 0.94, creaseY: 0.77, creaseHalfW: 0.98, beltY: 1.075, beltHalfW: 0.94, crownY: 1.10 },
    { z: 2.32, sillY: 0.30, sillHalfW: 0.89, creaseY: 0.75, creaseHalfW: 0.93, beltY: 1.06, beltHalfW: 0.89, crownY: 1.085 },
    { z: 2.37, sillY: 0.32, sillHalfW: 0.84, creaseY: 0.73, creaseHalfW: 0.88, beltY: 1.05, beltHalfW: 0.84, crownY: 1.075 },
    { z: 2.45, sillY: 0.33, sillHalfW: 0.52, creaseY: 0.72, creaseHalfW: 0.54, beltY: 1.045, beltHalfW: 0.51, crownY: 1.07 },
  ];

  const wheelWells: WheelWellSpec[] = [
    { z: frontZ, centerY: wheelR, archRadius: archR, trackHalfW: 0.91, innerDepth: 0.30, flareOut: 0.045 },
    { z: rearZ, centerY: wheelR, archRadius: archR, trackHalfW: 0.91, innerDepth: 0.30, flareOut: 0.045 },
  ];

  const glassStations: GlassStation[] = [
    { z: -0.84, beltY: 1.085, beltHalfW: 0.955, roofY: 1.62, roofHalfW: 0.78 },
    { z: -0.28, beltY: 1.09, beltHalfW: 0.955, roofY: 1.71, roofHalfW: 0.775, crownLift: 0.036 },
    { z: 0.32, beltY: 1.095, beltHalfW: 0.955, roofY: 1.72, roofHalfW: 0.775, crownLift: 0.038 },
    { z: 1.02, beltY: 1.10, beltHalfW: 0.955, roofY: 1.71, roofHalfW: 0.77, crownLift: 0.035 },
    { z: 1.88, beltY: 1.085, beltHalfW: 0.945, roofY: 1.68, roofHalfW: 0.75, crownLift: 0.028 },
    { z: 2.30, beltY: 1.06, beltHalfW: 0.89, roofY: 1.24, roofHalfW: 0.72 },
  ];

  const extraPaintParts: GeometryPart[] = [];
  const extraTrimParts: GeometryPart[] = [];
  const chromeParts: GeometryPart[] = [];
  const lensParts: GeometryPart[] = [];

  // 1. Bold vertical SUV front grille + brushed chrome bars & lower skid cladding
  extraTrimParts.push({
    geo: new THREE.BoxGeometry(0.96, 0.38, 0.055),
    matrix: m4(0, 0.735, -2.446),
    color: TRIM_MESH,
  });
  for (const gy of [0.555, 0.68, 0.79, 0.915]) {
    chromeParts.push({
      geo: new THREE.BoxGeometry(0.98, 0.026, 0.068),
      matrix: m4(0, gy, -2.45),
      color: CHROME_BRUSHED,
    });
  }
  for (const gx of [-0.48, 0.48]) {
    chromeParts.push({
      geo: new THREE.BoxGeometry(0.026, 0.38, 0.068),
      matrix: m4(gx, 0.735, -2.45),
      color: CHROME_BRUSHED,
    });
  }

  // Contoured lower vertical SUV bumper cladding + brushed alloy front skid guard
  extraTrimParts.push({
    geo: createContourPlate(
      [
        [-0.51, -2.455],
        [0.51, -2.455],
        [0.86, -2.37],
        [0.92, -2.28],
        [-0.92, -2.28],
        [-0.86, -2.37],
      ],
      0.26,
      0.18
    ),
    color: TRIM_DARK,
  });
  chromeParts.push({
    geo: new THREE.BoxGeometry(0.84, 0.11, 0.075),
    matrix: m4(0, 0.31, -2.442),
    color: CHROME_BRUSHED,
  });

  // 2. Headlight buckets + clear polycarbonate lens covers
  addMirroredLightHousings(extraTrimParts, chromeParts, lensParts, {
    xAbs: 0.72,
    y: 0.835,
    z: -2.416,
    w: 0.29,
    h: 0.10,
    yawAbs: 0.20,
    isFront: true,
    recessDepth: 0.036,
    includeReflectorRings: true,
  });

  // 3. Satin-black wheel-arch fender cladding around all 4 wheel wells + lower running step boards
  const archSegs = 14;
  const claddingR = archR + 0.022;
  for (const wz of [frontZ, rearZ]) {
    for (const side of [-1, 1] as const) {
      for (let i = 0; i < archSegs; i++) {
        const a0 = THREE.MathUtils.lerp(0.02 * Math.PI, 0.98 * Math.PI, i / archSegs);
        const a1 = THREE.MathUtils.lerp(0.02 * Math.PI, 0.98 * Math.PI, (i + 1) / archSegs);
        const aMid = (a0 + a1) * 0.5;
        const cz = wz - Math.cos(aMid) * claddingR;
        const cy = Math.max(0.24, wheelR + Math.sin(aMid) * claddingR);
        const chord = 2 * claddingR * Math.sin((a1 - a0) * 0.5) + 0.015;
        const pitch = Math.PI * 0.5 - aMid;
        extraTrimParts.push({
          geo: new THREE.BoxGeometry(0.075, 0.056, chord),
          matrix: m4(side * 1.005, cy, cz, pitch, 0, 0),
          color: TRIM_DARK,
        });
      }
    }
  }

  for (const side of [-1, 1] as const) {
    extraTrimParts.push({
      geo: new THREE.BoxGeometry(0.055, 0.14, 1.88),
      matrix: m4(side * 0.995, 0.31, -0.01),
      color: TRIM_DARK,
    });
    // Running step boards tucked cleanly beneath rocker cladding
    extraTrimParts.push({
      geo: new THREE.BoxGeometry(0.13, 0.042, 1.84),
      matrix: m4(side * 1.005, 0.225, -0.01),
      color: TRIM_CHARCOAL,
    });
    chromeParts.push({
      geo: new THREE.BoxGeometry(0.022, 0.022, 1.82),
      matrix: m4(side * 1.06, 0.225, -0.01),
      color: CHROME_BRUSHED,
    });

    // Extra C-pillar satin-black sash divider for crisp 3-window upright SUV greenhouse
    const pA = new THREE.Vector3(side * 0.945, 1.10, 1.02);
    const pB = new THREE.Vector3(side * 0.762, 1.71, 1.02);
    const len = pA.distanceTo(pB);
    const mid = pA.clone().lerp(pB, 0.5);
    const dir = pB.clone().sub(pA).normalize();
    const quat = new THREE.Quaternion().setFromUnitVectors(new THREE.Vector3(0, 1, 0), dir);
    extraTrimParts.push({
      geo: new THREE.BoxGeometry(0.044, len + 0.03, 0.088),
      matrix: new THREE.Matrix4().compose(mid, quat, new THREE.Vector3(1, 1, 1)),
      color: TRIM_DARK,
    });
  }

  addMirrorsAndDoorHandles(extraPaintParts, extraTrimParts, 1.055, 1.15, -0.58, 0.992, 0.99, [-0.04, 0.96], 0.175, 0.105, 0.135);

  // 4. Brushed aluminum roof rails on satin-black mounting feet + roof antenna
  for (const side of [-1, 1] as const) {
    chromeParts.push({
      geo: new THREE.BoxGeometry(0.048, 0.038, 2.02),
      matrix: m4(side * 0.65, 1.755, 0.82),
      color: CHROME_BRUSHED,
    });
    for (const fz of [-0.14, 0.82, 1.78]) {
      extraTrimParts.push({
        geo: new THREE.BoxGeometry(0.056, 0.048, 0.12),
        matrix: m4(side * 0.65, 1.72, fz),
        color: TRIM_DARK,
      });
    }
  }
  extraPaintParts.push({
    geo: new THREE.BoxGeometry(0.036, 0.06, 0.13),
    matrix: m4(0, 1.735, 1.56, -0.18, 0, 0),
  });

  // 5. Rear roof spoiler + taillight buckets + rear skid cladding + twin bumper exhaust outlets
  addRearWingSpoiler(extraPaintParts, extraTrimParts, 1.46, 2.04, 1.695, 0.34, -0.06, 1.66, true);

  addMirroredLightHousings(extraTrimParts, chromeParts, lensParts, {
    xAbs: 0.71,
    y: 0.97,
    z: 2.416,
    w: 0.30,
    h: 0.105,
    yawAbs: 0.22,
    isFront: false,
    recessDepth: 0.034,
  });

  // Contoured rear bumper cladding + brushed rear skid diffuser
  extraTrimParts.push({
    geo: createContourPlate(
      [
        [-0.86, 2.30],
        [0.86, 2.30],
        [0.82, 2.38],
        [0.52, 2.455],
        [-0.52, 2.455],
        [-0.82, 2.38],
      ],
      0.31,
      0.19
    ),
    color: TRIM_DARK,
  });
  chromeParts.push({
    geo: new THREE.BoxGeometry(0.88, 0.10, 0.07),
    matrix: m4(0, 0.36, 2.445),
    color: CHROME_BRUSHED,
  });

  // Twin bumper exhaust outlets integrated cleanly out past contoured rear bumper cladding
  addExhaustOutlets(chromeParts, extraTrimParts, [-0.62, 0.62], 0.365, 2.405, 0.048, 0.12, 1.32, 0.9);

  return finalizeVehicleSpec({
    id: 'family_suv',
    halfLength: 2.45,
    halfWidth: 1.04,
    height: 1.78,
    wheelbase: rearZ - frontZ,
    meanWheelRadius: wheelR,
    shadowWidth: 2.78,
    shadowLength: 5.40,
    chassisStations,
    wheelWells,
    glassStations,
    interiorBounds: {
      frontZ: -0.92,
      rearZ: 1.76,
      floorY: 0.56,
      roofY: 1.70,
      halfWidth: 0.72,
      includeRearBench: true,
    },
    extraPaintParts,
    extraTrimParts,
    chromeParts,
    lensParts,
    wheels: buildWheelMounts(frontZ, rearZ, 0.85, 0.85, wheelR, 0.27, 0.27, 'forged_10', 0x475569),
    headlightProjectors: [
      { x: -0.66, y: 0.835, z: -2.442, w: 0.105, h: 0.056, ry: 0.20 },
      { x: -0.78, y: 0.835, z: -2.416, w: 0.105, h: 0.056, ry: 0.20 },
      { x: 0.66, y: 0.835, z: -2.442, w: 0.105, h: 0.056, ry: -0.20 },
      { x: 0.78, y: 0.835, z: -2.416, w: 0.105, h: 0.056, ry: -0.20 },
    ],
    drlStrips: [
      { x: -0.72, y: 0.88, z: -2.428, w: 0.27, h: 0.022, d: 0.024, ry: 0.20, rz: 0.03 },
      { x: 0.72, y: 0.88, z: -2.428, w: 0.27, h: 0.022, d: 0.024, ry: -0.20, rz: -0.03 },
    ],
    taillightBlades: [
      { x: -0.71, y: 0.99, z: 2.43, w: 0.28, h: 0.042, d: 0.028, ry: -0.22 },
      { x: -0.71, y: 0.942, z: 2.43, w: 0.24, h: 0.028, d: 0.028, ry: -0.22 },
      { x: 0.71, y: 0.99, z: 2.43, w: 0.28, h: 0.042, d: 0.028, ry: 0.22 },
      { x: 0.71, y: 0.942, z: 2.43, w: 0.24, h: 0.028, d: 0.028, ry: 0.22 },
    ],
    thirdBrakeLight: { x: 0, y: 1.70, z: 2.21, w: 0.48, h: 0.032, d: 0.034 },
    turnSignals: [
      { x: -0.89, y: 0.81, z: -2.35, w: 0.095, h: 0.052, d: 0.105, side: -1 },
      { x: 0.89, y: 0.81, z: -2.35, w: 0.095, h: 0.052, d: 0.105, side: 1 },
      { x: -1.06, y: 1.155, z: -0.64, w: 0.105, h: 0.024, d: 0.036, side: -1 },
      { x: 1.06, y: 1.155, z: -0.64, w: 0.105, h: 0.024, d: 0.036, side: 1 },
      { x: -0.88, y: 0.96, z: 2.34, w: 0.095, h: 0.068, d: 0.105, side: -1 },
      { x: 0.88, y: 0.96, z: 2.34, w: 0.095, h: 0.068, d: 0.105, side: 1 },
    ],
  });
}

/**
 * Builds and returns all 4 showroom-grade passenger vehicle model specs (`retro_coupe`,
 * `sports_fastback`, `compact_hatch`, `family_suv`) built on lofted chassis, recessed
 * greenhouse glass, and dark cabin interior silhouettes.
 */
export function buildPassengerFleetModels(): Record<PassengerVehicleClassId, NPCVehicleModelSpec> {
  return {
    retro_coupe: buildRetroCoupe(),
    sports_fastback: buildSportsFastback(),
    compact_hatch: buildCompactHatch(),
    family_suv: buildFamilySuv(),
  };
}
