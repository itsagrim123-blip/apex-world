import * as THREE from 'three';
import { toCreasedNormals } from 'three/examples/jsm/utils/BufferGeometryUtils.js';
import { mergeGeometryParts, type GeometryPart } from '../road/GeomUtils';

export interface CrossSectionStation {
  /** Longitudinal coordinate along vehicle centerline (-Z = front bumper, +Z = rear bumper). */
  z: number;
  /** Underbody floor/sill height (m). */
  sillY: number;
  /** Half-width at lower rocker sill / front chin (m). */
  sillHalfW: number;
  /** Mid-side character crease height (m). */
  creaseY: number;
  /** Widest lateral bulge at fender/door crease (m). */
  creaseHalfW: number;
  /** Beltline / hood edge / trunk shoulder height (m). */
  beltY: number;
  /** Half-width at beltline shoulder (m). */
  beltHalfW: number;
  /** Centerline crown height at x=0 (hood dome / deck camber) (m). */
  crownY: number;
  /** Optional subtle twin hood/deck power-bulge amplitude (m). */
  powerBulge?: number;
}

export interface WheelWellSpec {
  z: number;
  centerY: number;
  archRadius: number;
  trackHalfW: number;
  innerDepth: number;
  flareOut?: number;
}

export interface GlassStation {
  z: number;
  beltY: number;
  beltHalfW: number;
  roofY: number;
  roofHalfW: number;
  crownLift?: number;
}

export type RimDesignStyle = 'forged_10' | 'turbine_5' | 'heavy_steel';

export interface WheelAssemblySpec {
  style: RimDesignStyle;
  tireRadiusNorm?: number;
  caliperColorHex?: number;
}

export interface WheelAssemblyGeometries {
  tireGeo: THREE.BufferGeometry;
  rimGeo: THREE.BufferGeometry;
  rotorGeo: THREE.BufferGeometry;
  caliperGeo: THREE.BufferGeometry;
}

export interface InteriorSilhouetteBounds {
  frontZ: number;
  rearZ: number;
  floorY: number;
  roofY: number;
  halfWidth: number;
  includeRearBench?: boolean;
  isTruckCab?: boolean;
}

export interface LoftedChassisOutput {
  paintGeo: THREE.BufferGeometry;
  wheelWellGeo: THREE.BufferGeometry;
}

export interface GreenhouseOutput {
  roofAndPillarsGeo: THREE.BufferGeometry;
  trimMoldingGeo: THREE.BufferGeometry;
  glassGeo: THREE.BufferGeometry;
}

function clamp01(t: number): number {
  return t < 0 ? 0 : t > 1 ? 1 : t;
}

function smoothstep(e0: number, e1: number, x: number): number {
  const t = clamp01((x - e0) / Math.max(1e-6, e1 - e0));
  return t * t * (3 - 2 * t);
}

function sampleStations(stations: ReadonlyArray<CrossSectionStation>, z: number): CrossSectionStation {
  if (z <= stations[0].z) return stations[0];
  const last = stations[stations.length - 1];
  if (z >= last.z) return last;

  let idx = 0;
  for (let i = 0; i < stations.length - 1; i++) {
    if (z >= stations[i].z && z <= stations[i + 1].z) {
      idx = i;
      break;
    }
  }

  const s0 = stations[Math.max(0, idx - 1)];
  const s1 = stations[idx];
  const s2 = stations[idx + 1];
  const s3 = stations[Math.min(stations.length - 1, idx + 2)];
  const t = clamp01((z - s1.z) / Math.max(1e-5, s2.z - s1.z));

  // Smooth Catmull-Rom blending with overshoot clamping on linear range
  const cr = (a: number, b: number, c: number, d: number): number => {
    const t2 = t * t;
    const t3 = t2 * t;
    const val =
      0.5 *
      (2 * b +
        (-a + c) * t +
        (2 * a - 5 * b + 4 * c - d) * t2 +
        (-a + 3 * b - 3 * c + d) * t3);
    const minBC = Math.min(b, c);
    const maxBC = Math.max(b, c);
    const margin = (maxBC - minBC) * 0.22 + 0.005;
    return THREE.MathUtils.clamp(val, minBC - margin, maxBC + margin);
  };

  return {
    z,
    sillY: cr(s0.sillY, s1.sillY, s2.sillY, s3.sillY),
    sillHalfW: cr(s0.sillHalfW, s1.sillHalfW, s2.sillHalfW, s3.sillHalfW),
    creaseY: cr(s0.creaseY, s1.creaseY, s2.creaseY, s3.creaseY),
    creaseHalfW: cr(s0.creaseHalfW, s1.creaseHalfW, s2.creaseHalfW, s3.creaseHalfW),
    beltY: cr(s0.beltY, s1.beltY, s2.beltY, s3.beltY),
    beltHalfW: cr(s0.beltHalfW, s1.beltHalfW, s2.beltHalfW, s3.beltHalfW),
    crownY: cr(s0.crownY, s1.crownY, s2.crownY, s3.crownY),
    powerBulge: THREE.MathUtils.lerp(s1.powerBulge ?? 0, s2.powerBulge ?? 0, t),
  };
}

/**
 * Builds a compound-curved automotive lower chassis shell across longitudinal stations,
 * smoothly arching sill/rocker lines around front & rear wheel openings, raising sculpted
 * fender flare lips, and generating dark matte-black recessed inner wheelhouse tubs.
 */
export function buildLoftedChassis(
  stations: ReadonlyArray<CrossSectionStation>,
  wheelWells: ReadonlyArray<WheelWellSpec>
): LoftedChassisOutput {
  // Construct high-density Z slice list: stations + 12 slices across every wheel arch opening
  const rawZs: number[] = stations.map((s) => s.z);
  for (const w of wheelWells) {
    const zMin = w.z - w.archRadius;
    const zMax = w.z + w.archRadius;
    const archSteps = 14;
    for (let k = 0; k <= archSteps; k++) {
      const theta = (k / archSteps) * Math.PI;
      const zSlice = w.z - Math.cos(theta) * (w.archRadius - 0.002);
      if (zSlice > stations[0].z + 0.02 && zSlice < stations[stations.length - 1].z - 0.02) {
        rawZs.push(zSlice);
      }
    }
    rawZs.push(Math.max(stations[0].z + 0.01, zMin - 0.06));
    rawZs.push(Math.min(stations[stations.length - 1].z - 0.01, zMax + 0.06));
  }

  rawZs.sort((a, b) => a - b);
  const zList: number[] = [];
  for (let i = 0; i < rawZs.length; i++) {
    if (zList.length === 0 || rawZs[i] - zList[zList.length - 1] > 0.012) {
      zList.push(rawZs[i]);
    }
  }

  // Ring layout (15 vertices around perimeter, CCW looking from +Z toward -Z):
  // 0: (0, sillY) underbody center
  // 1..7: Right side (+X) upward to crown (0, crownY)
  // 8..13: Left side (-X) downward back toward (0, sillY)
  const RING_VERTS = 14;
  const ringCount = zList.length;
  const positions = new Float32Array(ringCount * RING_VERTS * 3);
  const uvs = new Float32Array(ringCount * RING_VERTS * 2);

  for (let zi = 0; zi < ringCount; zi++) {
    const z = zList[zi];
    const st = sampleStations(stations, z);

    // Check active wheel-arch carve & fender lip flare at this longitudinal Z
    let archLiftY = st.sillY;
    let flareAdd = 0;
    for (let wi = 0; wi < wheelWells.length; wi++) {
      const w = wheelWells[wi];
      const dz = z - w.z;
      const absDz = Math.abs(dz);
      if (absDz < w.archRadius) {
        const dy = Math.sqrt(Math.max(0, w.archRadius * w.archRadius - dz * dz));
        const rimY = w.centerY + dy;
        if (rimY > archLiftY) archLiftY = rimY;
        const archFactor = Math.sin((absDz / w.archRadius) * Math.PI * 0.5);
        flareAdd = Math.max(flareAdd, (w.flareOut ?? 0.036) * (1.0 - archFactor * 0.35));
      } else if (absDz < w.archRadius + 0.16) {
        const taper = 1.0 - smoothstep(w.archRadius, w.archRadius + 0.16, absDz);
        flareAdd = Math.max(flareAdd, (w.flareOut ?? 0.036) * 0.65 * taper);
      }
    }

    const effSillY = archLiftY;
    const bulge = st.powerBulge ?? 0;
    const creaseW = st.creaseHalfW + flareAdd;
    const midY = Math.max(effSillY + 0.04, THREE.MathUtils.lerp(effSillY, st.creaseY, 0.72));
    const upperSideY = Math.max(midY + 0.03, THREE.MathUtils.lerp(st.creaseY, st.beltY, 0.58));
    const upperSideW = THREE.MathUtils.lerp(creaseW, st.beltHalfW + flareAdd * 0.5, 0.52);
    const shoulderW = st.beltHalfW + flareAdd * 0.25;
    const deckMidW = shoulderW * 0.52;
    const deckMidY = THREE.MathUtils.lerp(st.beltY, st.crownY, 0.74) + bulge;

    // 14 symmetric cross-section points (0 = bottom center, 7 = top center crown)
    const pts: Array<[number, number]> = [
      [0.0, st.sillY],                                                   // 0 underbody spine
      [st.sillHalfW * 0.74, effSillY],                                   // 1 inner sill / arch curve
      [st.sillHalfW + flareAdd * 0.35, Math.max(effSillY + 0.015, THREE.MathUtils.lerp(effSillY, st.creaseY, 0.22))], // 2 rocker outer lip
      [creaseW, midY],                                                   // 3 flared lower door/fender
      [upperSideW, upperSideY],                                          // 4 mid tumblehome shoulder
      [shoulderW, Math.max(upperSideY + 0.02, st.beltY)],                // 5 beltline crease
      [deckMidW, deckMidY],                                              // 6 curved hood/deck crest
      [0.0, st.crownY],                                                  // 7 top centerline crown
      [-deckMidW, deckMidY],                                             // 8 left crest
      [-shoulderW, Math.max(upperSideY + 0.02, st.beltY)],               // 9 left beltline
      [-upperSideW, upperSideY],                                         // 10 left mid shoulder
      [-creaseW, midY],                                                  // 11 left fender flare
      [-(st.sillHalfW + flareAdd * 0.35), Math.max(effSillY + 0.015, THREE.MathUtils.lerp(effSillY, st.creaseY, 0.22))], // 12 left rocker
      [-st.sillHalfW * 0.74, effSillY],                                  // 13 left inner sill
    ];

    const uCoord = (z - stations[0].z) / Math.max(0.5, stations[stations.length - 1].z - stations[0].z);
    for (let j = 0; j < RING_VERTS; j++) {
      const vi = (zi * RING_VERTS + j) * 3;
      positions[vi] = pts[j][0];
      positions[vi + 1] = pts[j][1];
      positions[vi + 2] = z;

      const uvi = (zi * RING_VERTS + j) * 2;
      uvs[uvi] = j / RING_VERTS;
      uvs[uvi + 1] = uCoord;
    }
  }

  const indices: number[] = [];
  for (let zi = 0; zi < ringCount - 1; zi++) {
    const r0 = zi * RING_VERTS;
    const r1 = (zi + 1) * RING_VERTS;
    for (let j = 0; j < RING_VERTS; j++) {
      const jn = (j + 1) % RING_VERTS;
      const a = r0 + j;
      const b = r1 + j;
      const c = r0 + jn;
      const d = r1 + jn;
      // Verified outward CCW normal orientation: (a, c, b) and (b, c, d)
      indices.push(a, c, b, b, c, d);
    }
  }

  // Front nose cap (z = first, normal points -Z)
  for (let j = 1; j < RING_VERTS - 1; j++) {
    indices.push(0, j + 1, j);
  }
  // Rear diffuser cap (z = last, normal points +Z)
  const lastBase = (ringCount - 1) * RING_VERTS;
  for (let j = 1; j < RING_VERTS - 1; j++) {
    indices.push(lastBase, lastBase + j, lastBase + j + 1);
  }

  const rawPaintGeo = new THREE.BufferGeometry();
  rawPaintGeo.setAttribute('position', new THREE.BufferAttribute(positions, 3));
  rawPaintGeo.setAttribute('uv', new THREE.BufferAttribute(uvs, 2));
  rawPaintGeo.setIndex(indices);
  const paintGeo = toCreasedNormals(rawPaintGeo, THREE.MathUtils.degToRad(38));

  // Build recessed matte-black wheelhouse tubs & fender arch lip liners for all 4 wheel wells
  const wellParts: GeometryPart[] = [];
  for (const w of wheelWells) {
    const segs = 24;
    const outerX = w.trackHalfW + 0.04;
    const innerX = Math.max(0.18, outerX - w.innerDepth);
    const rIn = w.archRadius - 0.012;
    const archStartAngle = -0.06 * Math.PI;
    const archEndAngle = 1.06 * Math.PI;

    for (const side of [-1, 1] as const) {
      const tubPos: number[] = [];
      const tubIdx: number[] = [];

      // Ring pairs: (outer arch lip at side*outerX) -> (inner arch barrel at side*innerX) -> (closed center cap disk at side*innerX)
      for (let i = 0; i <= segs; i++) {
        const ang = THREE.MathUtils.lerp(archStartAngle, archEndAngle, i / segs);
        const cz = w.z - Math.cos(ang) * rIn;
        const cy = Math.max(0.06, w.centerY + Math.sin(ang) * rIn);
        // 0: outer lip edge, 1: deep inner edge, 2: hub axis point on inner bulkhead
        tubPos.push(side * outerX, cy, cz);
        tubPos.push(side * innerX, cy, cz);
        tubPos.push(side * innerX, Math.max(0.06, w.centerY * 0.45), w.z);
      }

      for (let i = 0; i < segs; i++) {
        const b0 = i * 3;
        const b1 = (i + 1) * 3;
        if (side > 0) {
          // Arch barrel facing downward/outward toward tire
          tubIdx.push(b0, b0 + 1, b1, b1, b0 + 1, b1 + 1);
          // Inner vertical splash bulkhead facing outward +X
          tubIdx.push(b0 + 1, b0 + 2, b1 + 1, b1 + 1, b0 + 2, b1 + 2);
        } else {
          // Left side mirrored outward facing -X
          tubIdx.push(b0, b1, b0 + 1, b1, b1 + 1, b0 + 1);
          tubIdx.push(b0 + 1, b1 + 1, b0 + 2, b1 + 1, b1 + 2, b0 + 2);
        }
      }

      const tubGeo = new THREE.BufferGeometry();
      tubGeo.setAttribute('position', new THREE.Float32BufferAttribute(tubPos, 3));
      tubGeo.setIndex(tubIdx);
      tubGeo.computeVertexNormals();
      wellParts.push({ geo: tubGeo, color: 0x141619 });
    }
  }

  const wheelWellGeo = mergeGeometryParts(wellParts);
  for (const p of wellParts) p.geo.dispose();

  return { paintGeo, wheelWellGeo };
}

/**
 * Generates an aerodynamic upper cabin greenhouse assembly from beltline stations to roof:
 * 1. Painted curved roof skin + tumbled A/B/C pillars (`roofAndPillarsGeo`)
 * 2. Satin-black window rubber trim sashes & pillar dividers (`trimMoldingGeo`)
 * 3. Tinted automotive glass panes inset 1.6cm cleanly inside pillars & trim (`glassGeo`)
 */
export function buildGlassGreenhouse(stations: ReadonlyArray<GlassStation>): GreenhouseOutput {
  const n = stations.length;
  const inset = 0.016; // 1.6cm recessed glass reveal inside painted pillar frames

  // 1. Recessed Glass Shell (lofted across belt -> roof stations with 1.6cm inset)
  const glassRings = 8; // 0: right belt -> 1: right roof -> 2: roof center -> 3: left roof -> 4: left belt (plus lower rim wrap)
  const gPos: number[] = [];
  const gIdx: number[] = [];
  const gUv: number[] = [];

  for (let i = 0; i < n; i++) {
    const s = stations[i];
    const dzShift = i === 0 ? 0.022 : i === n - 1 ? -0.022 : 0;
    const z = s.z + dzShift;
    const bW = Math.max(0.2, s.beltHalfW - inset);
    const rW = Math.max(0.15, s.roofHalfW - inset);
    const bY = s.beltY - 0.01;
    const rY = s.roofY - 0.014;
    const crown = rY + (s.crownLift ?? 0.028);

    const pts: Array<[number, number]> = [
      [bW * 0.65, bY - 0.02],
      [bW, bY],
      [THREE.MathUtils.lerp(bW, rW, 0.52) + 0.015, THREE.MathUtils.lerp(bY, rY, 0.52)],
      [rW, rY],
      [0, crown],
      [-rW, rY],
      [-(THREE.MathUtils.lerp(bW, rW, 0.52) + 0.015), THREE.MathUtils.lerp(bY, rY, 0.52)],
      [-bW, bY],
    ];
    const u = i / Math.max(1, n - 1);
    for (let j = 0; j < glassRings; j++) {
      gPos.push(pts[j][0], pts[j][1], z);
      gUv.push(j / glassRings, u);
    }
  }

  for (let i = 0; i < n - 1; i++) {
    const r0 = i * glassRings;
    const r1 = (i + 1) * glassRings;
    for (let j = 0; j < glassRings; j++) {
      const jn = (j + 1) % glassRings;
      gIdx.push(r0 + j, r0 + jn, r1 + j, r1 + j, r0 + jn, r1 + jn);
    }
  }
  const frontG = 0;
  for (let j = 1; j < glassRings - 1; j++) gIdx.push(frontG, frontG + j + 1, frontG + j);
  const backG = (n - 1) * glassRings;
  for (let j = 1; j < glassRings - 1; j++) gIdx.push(backG, backG + j, backG + j + 1);

  const glassGeoRaw = new THREE.BufferGeometry();
  glassGeoRaw.setAttribute('position', new THREE.Float32BufferAttribute(gPos, 3));
  glassGeoRaw.setAttribute('uv', new THREE.Float32BufferAttribute(gUv, 2));
  glassGeoRaw.setIndex(gIdx);
  const glassGeo = toCreasedNormals(glassGeoRaw, THREE.MathUtils.degToRad(40));

  // 2. Painted Sculpted Roof Cap Skin + Flushed A/B/C Pillars
  const paintParts: GeometryPart[] = [];
  const trimParts: GeometryPart[] = [];

  // Roof cap loft from station[1] (windshield top) to station[n-2] (rear backlight top)
  const roofStart = Math.min(1, n - 1);
  const roofEnd = Math.max(roofStart + 1, n - 2);
  const roofRingVerts = 6;
  const rPos: number[] = [];
  const rIdx: number[] = [];
  for (let i = roofStart; i <= roofEnd; i++) {
    const s = stations[i];
    const crown = s.roofY + (s.crownLift ?? 0.036);
    const rw = s.roofHalfW + 0.008;
    const thickness = 0.042;
    const pts: Array<[number, number]> = [
      [rw * 0.65, s.roofY - thickness],
      [rw, s.roofY - 0.006],
      [rw * 0.5, THREE.MathUtils.lerp(s.roofY, crown, 0.85)],
      [0, crown],
      [-rw * 0.5, THREE.MathUtils.lerp(s.roofY, crown, 0.85)],
      [-rw, s.roofY - 0.006],
    ];
    for (let j = 0; j < roofRingVerts; j++) {
      rPos.push(pts[j][0], pts[j][1], s.z);
    }
  }
  const roofSegs = roofEnd - roofStart;
  for (let i = 0; i < roofSegs; i++) {
    const r0 = i * roofRingVerts;
    const r1 = (i + 1) * roofRingVerts;
    for (let j = 0; j < roofRingVerts; j++) {
      const jn = (j + 1) % roofRingVerts;
      rIdx.push(r0 + j, r0 + jn, r1 + j, r1 + j, r0 + jn, r1 + jn);
    }
  }
  for (let j = 1; j < roofRingVerts - 1; j++) rIdx.push(0, j + 1, j);
  const rb = roofSegs * roofRingVerts;
  for (let j = 1; j < roofRingVerts - 1; j++) rIdx.push(rb, rb + j, rb + j + 1);

  const roofCapRaw = new THREE.BufferGeometry();
  roofCapRaw.setAttribute('position', new THREE.Float32BufferAttribute(rPos, 3));
  roofCapRaw.setIndex(rIdx);
  paintParts.push({ geo: toCreasedNormals(roofCapRaw, THREE.MathUtils.degToRad(36)) });

  // Helper to emit an exact sloped pillar / trim bar connecting point A -> point B
  const addBeam = (
    target: GeometryPart[],
    ax: number,
    ay: number,
    az: number,
    bx: number,
    by: number,
    bz: number,
    thicknessX: number,
    thicknessDepth: number,
    colorHex?: number
  ) => {
    const pA = new THREE.Vector3(ax, ay, az);
    const pB = new THREE.Vector3(bx, by, bz);
    const len = pA.distanceTo(pB);
    if (len < 0.04) return;
    const mid = pA.clone().lerp(pB, 0.5);
    const dir = pB.clone().sub(pA).normalize();
    const quat = new THREE.Quaternion().setFromUnitVectors(new THREE.Vector3(0, 1, 0), dir);
    const m = new THREE.Matrix4().compose(mid, quat, new THREE.Vector3(1, 1, 1));
    target.push({ geo: new THREE.BoxGeometry(thicknessX, len + 0.04, thicknessDepth), matrix: m, color: colorHex });
  };

  const fBelt = stations[0];
  const fRoof = stations[roofStart];
  const rRoof = stations[roofEnd];
  const rBelt = stations[n - 1];

  for (const side of [-1, 1] as const) {
    // Sculpted painted A-Pillar & C-Pillar
    addBeam(
      paintParts,
      side * fBelt.beltHalfW,
      fBelt.beltY - 0.01,
      fBelt.z,
      side * fRoof.roofHalfW,
      fRoof.roofY,
      fRoof.z,
      0.068,
      0.075
    );
    addBeam(
      paintParts,
      side * rBelt.beltHalfW,
      rBelt.beltY - 0.01,
      rBelt.z,
      side * rRoof.roofHalfW,
      rRoof.roofY,
      rRoof.z,
      0.088,
      0.135
    );

    // Satin-black B-pillar divider + upper roof rail trim & lower window belt seal strip
    if (roofSegs >= 2) {
      const bSt = stations[Math.floor((roofStart + roofEnd) * 0.5)];
      addBeam(
        trimParts,
        side * (bSt.beltHalfW - 0.008),
        bSt.beltY,
        bSt.z,
        side * (bSt.roofHalfW - 0.008),
        bSt.roofY,
        bSt.z,
        0.042,
        0.095,
        0x15181d
      );
    }

    // Lower door window rubber waist molding & roof drip trim
    for (let i = 0; i < n - 1; i++) {
      const s0 = stations[i];
      const s1 = stations[i + 1];
      addBeam(
        trimParts,
        side * (s0.beltHalfW - 0.006),
        s0.beltY,
        s0.z,
        side * (s1.beltHalfW - 0.006),
        s1.beltY,
        s1.z,
        0.026,
        0.032,
        0x16191e
      );
      if (i >= roofStart && i < roofEnd) {
        addBeam(
          trimParts,
          side * (s0.roofHalfW - 0.004),
          s0.roofY - 0.015,
          s0.z,
          side * (s1.roofHalfW - 0.004),
          s1.roofY - 0.015,
          s1.z,
          0.028,
          0.028,
          0x16191e
        );
      }
    }
  }

  const roofAndPillarsGeo = mergeGeometryParts(paintParts);
  for (const p of paintParts) p.geo.dispose();
  const trimMoldingGeo = mergeGeometryParts(trimParts);
  for (const p of trimParts) p.geo.dispose();

  return { roofAndPillarsGeo, trimMoldingGeo, glassGeo };
}

/**
 * Generates a lightweight dark matte cabin interior silhouette (#181A1E) visible inside tinted glass:
 * dashboard cowl + gauge binnacle hump, tilted steering wheel & column, sculpted front bucket seats
 * with headrests, and rear bench seatbacks/headrests.
 */
export function buildInteriorSilhouette(bounds: InteriorSilhouetteBounds): THREE.BufferGeometry {
  const parts: GeometryPart[] = [];
  const col = 0x181a1e;
  const colLight = 0x22252b;
  const w = bounds.halfWidth;
  const compose = (x: number, y: number, z: number, rx = 0, ry = 0, rz = 0): THREE.Matrix4 => {
    const m = new THREE.Matrix4();
    const q = new THREE.Quaternion().setFromEuler(new THREE.Euler(rx, ry, rz));
    return m.compose(new THREE.Vector3(x, y, z), q, new THREE.Vector3(1, 1, 1));
  };

  const dashZ = bounds.frontZ + 0.34;
  const dashY = bounds.floorY + (bounds.roofY - bounds.floorY) * 0.28;
  // Curved-edge dashboard beam & binnacle hump
  parts.push({ geo: new THREE.BoxGeometry(w * 1.75, 0.24, 0.42), matrix: compose(0, dashY, dashZ), color: col });
  parts.push({
    geo: new THREE.BoxGeometry(0.46, 0.14, 0.28),
    matrix: compose(-w * 0.44, dashY + 0.14, dashZ - 0.02),
    color: colLight,
  });

  // Angled Steering Wheel (driver left side)
  const swGeo = new THREE.TorusGeometry(0.165, 0.022, 8, 18);
  parts.push({
    geo: swGeo,
    matrix: compose(-w * 0.44, dashY + 0.16, dashZ + 0.26, -0.35, 0, 0),
    color: colLight,
  });
  parts.push({
    geo: new THREE.CylinderGeometry(0.032, 0.038, 0.26, 8),
    matrix: compose(-w * 0.44, dashY + 0.08, dashZ + 0.14, Math.PI / 2 - 0.35, 0, 0),
    color: col,
  });

  // Twin Sculpted Front Seats & Headrests
  const frontSeatZ = THREE.MathUtils.lerp(dashZ, bounds.rearZ, bounds.isTruckCab ? 0.56 : 0.44);
  const seatH = (bounds.roofY - bounds.floorY) * 0.46;
  for (const sx of [-w * 0.44, w * 0.44]) {
    parts.push({
      geo: new THREE.BoxGeometry(0.44, seatH, 0.14),
      matrix: compose(sx, bounds.floorY + seatH * 0.55, frontSeatZ + 0.14, 0.18, 0, 0),
      color: col,
    });
    // Tapered Headrest (clearly visible silhouette through rear/side glass)
    parts.push({
      geo: new THREE.BoxGeometry(0.22, 0.18, 0.1),
      matrix: compose(sx, bounds.floorY + seatH * 1.12, frontSeatZ + 0.18, 0.1, 0, 0),
      color: colLight,
    });
  }

  // Center Armrest Console
  parts.push({
    geo: new THREE.BoxGeometry(0.24, 0.2, (bounds.rearZ - dashZ) * 0.55),
    matrix: compose(0, bounds.floorY + 0.1, (dashZ + frontSeatZ) * 0.5 + 0.12),
    color: col,
  });

  if (bounds.includeRearBench !== false && !bounds.isTruckCab) {
    const rearSeatZ = bounds.rearZ - 0.26;
    parts.push({
      geo: new THREE.BoxGeometry(w * 1.56, seatH * 0.85, 0.16),
      matrix: compose(0, bounds.floorY + seatH * 0.45, rearSeatZ, 0.2, 0, 0),
      color: col,
    });
    for (const hx of [-w * 0.48, w * 0.48]) {
      parts.push({
        geo: new THREE.BoxGeometry(0.22, 0.16, 0.09),
        matrix: compose(hx, bounds.floorY + seatH * 0.96, rearSeatZ + 0.04, 0.12, 0, 0),
        color: colLight,
      });
    }
  }

  const merged = mergeGeometryParts(parts);
  for (const p of parts) p.geo.dispose();
  return merged;
}

/**
 * Generates high-detail 4-part unit wheel assemblies (radius=1.0, width=1.0 along X axis,
 * >= 32 radial segments on Lathe tire & alloy rim, 24-segment cross-drilled brake rotor,
 * and stationary painted caliper block).
 */
export function buildWheelAssembly(spec: WheelAssemblySpec): WheelAssemblyGeometries {
  const m4 = (x: number, y: number, z: number, rx = 0, ry = 0, rz = 0): THREE.Matrix4 => {
    const m = new THREE.Matrix4();
    const q = new THREE.Quaternion().setFromEuler(new THREE.Euler(rx, ry, rz));
    return m.compose(new THREE.Vector3(x, y, z), q, new THREE.Vector3(1, 1, 1));
  };

  // 1. 32-segment LatheGeometry rubber tire casing (rounded shoulder + slight sidewall bulge)
  const tireProfile = [
    new THREE.Vector2(0.64, -0.45),
    new THREE.Vector2(0.79, -0.505), // inner sidewall bulge
    new THREE.Vector2(0.92, -0.49),
    new THREE.Vector2(0.988, -0.41),
    new THREE.Vector2(1.0, -0.22),
    new THREE.Vector2(1.0, 0.22),
    new THREE.Vector2(0.988, 0.41),
    new THREE.Vector2(0.92, 0.49),
    new THREE.Vector2(0.79, 0.505), // outer sidewall bulge
    new THREE.Vector2(0.64, 0.45),
  ];
  const tireGeo = new THREE.LatheGeometry(tireProfile, 32);
  tireGeo.rotateZ(Math.PI / 2); // Revolve around X wheel axle
  tireGeo.computeVertexNormals();

  // 2. 32-segment Concave Multi-Part Alloy Rim
  const rimParts: GeometryPart[] = [];
  // Outer stepped alloy barrel lip & recessed deep barrel
  const barrelProfile = [
    new THREE.Vector2(0.56, -0.42),
    new THREE.Vector2(0.56, 0.26),
    new THREE.Vector2(0.655, 0.41),
    new THREE.Vector2(0.665, 0.46),
    new THREE.Vector2(0.635, 0.465),
    new THREE.Vector2(0.615, 0.39),
    new THREE.Vector2(0.54, 0.22),
  ];
  const barrel = new THREE.LatheGeometry(barrelProfile, 32);
  barrel.rotateZ(Math.PI / 2);
  rimParts.push({ geo: barrel, color: spec.style === 'heavy_steel' ? 0xb4bcc6 : 0xbec6d0 });

  // Inner center hub cap + recessed lug ring
  const hubCyl = new THREE.CylinderGeometry(0.19, 0.21, 0.22, 20);
  hubCyl.rotateZ(Math.PI / 2);
  rimParts.push({
    geo: hubCyl,
    matrix: m4(0.24, 0, 0),
    color: spec.style === 'heavy_steel' ? 0x9aa3ae : 0x262b34,
  });

  // Lug nuts ring (5 or 8 lugs)
  const lugCount = spec.style === 'heavy_steel' ? 8 : 5;
  const lugR = spec.style === 'heavy_steel' ? 0.28 : 0.145;
  for (let l = 0; l < lugCount; l++) {
    const ang = (l / lugCount) * Math.PI * 2;
    const lug = new THREE.CylinderGeometry(0.025, 0.025, 0.08, 8);
    lug.rotateZ(Math.PI / 2);
    rimParts.push({
      geo: lug,
      matrix: m4(0.34, Math.sin(ang) * lugR, Math.cos(ang) * lugR),
      color: 0xe2e8f0,
    });
  }

  // Spokes (Style-dependent)
  if (spec.style === 'forged_10') {
    // 10 crisp directional V/split forged alloy spokes
    for (let s = 0; s < 5; s++) {
      const baseAng = (s / 5) * Math.PI * 2;
      for (const offset of [-0.14, 0.14]) {
        const ang = baseAng + offset;
        const spoke = new THREE.BoxGeometry(0.12, 0.052, 0.48);
        const m = new THREE.Matrix4()
          .makeRotationX(ang)
          .multiply(m4(0.28, 0, 0.36, 0, 0, 0.2));
        rimParts.push({ geo: spoke, matrix: m, color: 0xd0d7e0 });
      }
    }
  } else if (spec.style === 'turbine_5') {
    // 1980s Retro deep-dish 5-blade turbine spokes + dark cooling vents
    const dish = new THREE.CylinderGeometry(0.56, 0.56, 0.08, 32);
    dish.rotateZ(Math.PI / 2);
    rimParts.push({ geo: dish, matrix: m4(0.22, 0, 0), color: 0x333942 });
    for (let s = 0; s < 10; s++) {
      const ang = (s / 10) * Math.PI * 2;
      const fin = new THREE.BoxGeometry(0.11, 0.068, 0.45);
      const m = new THREE.Matrix4()
        .makeRotationX(ang)
        .multiply(m4(0.29, 0.03, 0.36, 0.22, 0, 0.14));
      rimParts.push({ geo: fin, matrix: m, color: 0xcbd3dc });
    }
  } else {
    // Heavy commercial steel dish wheel with brushed outer lip + 8 dark vent pockets
    const steelDish = new THREE.CylinderGeometry(0.58, 0.58, 0.12, 32);
    steelDish.rotateZ(Math.PI / 2);
    rimParts.push({ geo: steelDish, matrix: m4(0.22, 0, 0), color: 0x9ca4ae });
    for (let h = 0; h < 8; h++) {
      const ang = (h / 8) * Math.PI * 2;
      const slot = new THREE.CylinderGeometry(0.065, 0.065, 0.14, 12);
      slot.rotateZ(Math.PI / 2);
      rimParts.push({
        geo: slot,
        matrix: m4(0.22, Math.sin(ang) * 0.42, Math.cos(ang) * 0.42),
        color: 0x1e2228,
      });
    }
  }

  const rimGeo = mergeGeometryParts(rimParts);
  for (const p of rimParts) p.geo.dispose();

  // 3. 24-segment Cross-Drilled Metallic Brake Rotor mounted behind spokes
  const rotorParts: GeometryPart[] = [];
  const disc = new THREE.CylinderGeometry(0.55, 0.55, 0.07, 24);
  disc.rotateZ(Math.PI / 2);
  rotorParts.push({ geo: disc, matrix: m4(0.08, 0, 0), color: 0xa6aeb9 });
  const rotorHat = new THREE.CylinderGeometry(0.27, 0.29, 0.14, 24);
  rotorHat.rotateZ(Math.PI / 2);
  rotorParts.push({ geo: rotorHat, matrix: m4(0.1, 0, 0), color: 0x2a2f38 });
  const rotorGeo = mergeGeometryParts(rotorParts);
  for (const p of rotorParts) p.geo.dispose();

  // 4. Painted Stationary Multi-Piston Brake Caliper Clamped Around Top-Rear Outer Rotor Edge
  const caliperParts: GeometryPart[] = [];
  const calColor = spec.caliperColorHex ?? 0xb91c1c;
  const calBlock = new THREE.BoxGeometry(0.18, 0.34, 0.22);
  caliperParts.push({
    geo: calBlock,
    matrix: m4(0.09, 0.34, 0.34, 0.72, 0, 0),
    color: calColor,
  });
  const caliperGeo = mergeGeometryParts(caliperParts);
  for (const p of caliperParts) p.geo.dispose();

  return { tireGeo, rimGeo, rotorGeo, caliperGeo };
}
