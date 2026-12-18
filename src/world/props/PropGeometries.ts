import * as THREE from 'three';
import { mergeGeometryParts, paintGeometryVerticalGradient, type GeometryPart } from '../road/GeomUtils';

export interface PropGeometryLibrary {
  cobraPoleGeo: THREE.BufferGeometry;
  medianGantryGeo: THREE.BufferGeometry;
  woodPoleGeo: THREE.BufferGeometry;
  woodPoleTransformerGeo: THREE.BufferGeometry;
  catenaryUnitGeo: THREE.BufferGeometry;
  bollardGeo: THREE.BufferGeometry;
  lampLensGeo: THREE.BufferGeometry;
  haloQuadGeo: THREE.BufferGeometry;
  groundPoolGeo: THREE.BufferGeometry;
  reflectorGeo: THREE.BufferGeometry;
  signBoardGeo: THREE.BufferGeometry;
  signPostGeo: THREE.BufferGeometry;
  signGantryTrussGeo: THREE.BufferGeometry;
  signGantryLodGeo: THREE.BufferGeometry;
  guardrailLodGeo: THREE.BufferGeometry;
  jerseyBarrierLodGeo: THREE.BufferGeometry;
  woodPoleLodGeo: THREE.BufferGeometry;
  tunnelFanShroudGeo: THREE.BufferGeometry;
  tunnelFanRotorGeo: THREE.BufferGeometry;
  cityTowerGeo: THREE.BufferGeometry;
  neonBillboardGeo: THREE.BufferGeometry;
  harborCraneGeo: THREE.BufferGeometry;
  surfShackGeo: THREE.BufferGeometry;
  alpineLodgeGeo: THREE.BufferGeometry;
  desertTankGeo: THREE.BufferGeometry;
  desertRockMarkerGeo: THREE.BufferGeometry;
  snowshedSectionGeo: THREE.BufferGeometry;
  dispose: () => void;
}

function m4Pos(x: number, y: number, z: number, rx = 0, ry = 0, rz = 0): THREE.Matrix4 {
  const m = new THREE.Matrix4();
  const q = new THREE.Quaternion().setFromEuler(new THREE.Euler(rx, ry, rz));
  m.compose(new THREE.Vector3(x, y, z), q, new THREE.Vector3(1, 1, 1));
  return m;
}

/**
 * Builds all sculpted multi-part BufferGeometries for RoadsidePropsSystem with baked vertex colors.
 * Every pole/building origin sits cleanly at base Y=0 (with foundation plinth extending negative Y).
 */
export function createPropGeometryLibrary(): PropGeometryLibrary {
  const allToDispose: THREE.BufferGeometry[] = [];
  const track = <T extends THREE.BufferGeometry>(g: T): T => {
    allToDispose.push(g);
    return g;
  };

  // 1. Galvanized Highway Cobra-Head Lamp (origin at ground grade, pedestal embedded -0.45m..+0.55m, luminaire at x=+2.55, y=9.15)
  const cobraParts: GeometryPart[] = [];
  const ped = new THREE.CylinderGeometry(0.28, 0.34, 1.0, 14);
  cobraParts.push({ geo: ped, matrix: m4Pos(0, 0.05, 0), color: 0x878d96 });
  const flange = new THREE.CylinderGeometry(0.22, 0.24, 0.06, 14);
  cobraParts.push({ geo: flange, matrix: m4Pos(0, 0.57, 0), color: 0x5c636d });
  const mainMast = new THREE.CylinderGeometry(0.085, 0.145, 8.2, 12);
  cobraParts.push({ geo: mainMast, matrix: m4Pos(0, 4.65, 0), color: 0xa2abb5 });
  const hatch = new THREE.BoxGeometry(0.14, 0.42, 0.06);
  cobraParts.push({ geo: hatch, matrix: m4Pos(0, 1.35, 0.12), color: 0x6b727d });
  // Curved swept cantilever arm (+X inward toward road)
  const arm1 = new THREE.CylinderGeometry(0.055, 0.072, 1.55, 12);
  cobraParts.push({ geo: arm1, matrix: m4Pos(0.68, 8.85, 0, 0, 0, -1.12), color: 0xa5aeb8 });
  const arm2 = new THREE.CylinderGeometry(0.048, 0.055, 1.4, 12);
  cobraParts.push({ geo: arm2, matrix: m4Pos(1.92, 9.24, 0, 0, 0, -1.46), color: 0xa5aeb8 });
  // Recessed Cobra Luminaire Shroud
  const head = new THREE.BoxGeometry(0.78, 0.16, 0.36);
  cobraParts.push({ geo: head, matrix: m4Pos(2.62, 9.3, 0, 0, 0, -0.05), color: 0x3a404a });
  const cobraPoleGeo = track(mergeGeometryParts(cobraParts));
  for (const p of cobraParts) p.geo.dispose();

  // 2. Twin-Arm Median Expressway Gantry (Metropolis center barrier mount, arms reach ±2.45m, y=9.65m)
  const medParts: GeometryPart[] = [];
  const medPlinth = new THREE.BoxGeometry(0.62, 1.15, 0.85);
  medParts.push({ geo: medPlinth, matrix: m4Pos(0, 0.38, 0), color: 0x7d838d });
  const medCol = new THREE.CylinderGeometry(0.14, 0.19, 8.9, 12);
  medParts.push({ geo: medCol, matrix: m4Pos(0, 5.2, 0), color: 0x4b5563 });
  for (const s of [-1, 1]) {
    const mArm = new THREE.CylinderGeometry(0.06, 0.085, 2.45, 12);
    medParts.push({ geo: mArm, matrix: m4Pos(s * 1.15, 9.48, 0, 0, 0, s * -1.32), color: 0x5c6674 });
    const strut = new THREE.CylinderGeometry(0.032, 0.032, 1.5, 10);
    medParts.push({ geo: strut, matrix: m4Pos(s * 0.65, 8.85, 0, 0, 0, s * -0.78), color: 0x6b7280 });
    const mHead = new THREE.BoxGeometry(0.86, 0.14, 0.42);
    medParts.push({ geo: mHead, matrix: m4Pos(s * 2.42, 9.74, 0), color: 0x1f2937 });
  }
  const medianGantryGeo = track(mergeGeometryParts(medParts));
  for (const p of medParts) p.geo.dispose();

  // 3. Weathered 9m Wooden Utility Pole with Cross-Arms & Ceramic Insulators
  const buildWoodPole = (withTransformer: boolean): THREE.BufferGeometry => {
    const parts: GeometryPart[] = [];
    const pole = new THREE.CylinderGeometry(0.13, 0.19, 9.8, 12);
    parts.push({ geo: pole, matrix: m4Pos(0, 4.3, 0), color: 0x5d4633 });
    // Upper & lower cross-arms aligned perpendicular to road (along X)
    const xArm = new THREE.BoxGeometry(2.6, 0.14, 0.14);
    parts.push({ geo: xArm, matrix: m4Pos(0, 8.75, 0), color: 0x6a503a });
    const braceL = new THREE.BoxGeometry(0.82, 0.04, 0.04);
    parts.push({ geo: braceL, matrix: m4Pos(-0.42, 8.42, 0.08, 0, 0, 0.72), color: 0x737b85 });
    const braceR = new THREE.BoxGeometry(0.82, 0.04, 0.04);
    parts.push({ geo: braceR, matrix: m4Pos(0.42, 8.42, 0.08, 0, 0, -0.72), color: 0x737b85 });

    // 3 Ceramic Insulators at x = -1.1, 0, +1.1, y = 8.95
    for (const ix of [-1.1, 0, 1.1]) {
      const ins = new THREE.CylinderGeometry(0.055, 0.07, 0.18, 12);
      parts.push({ geo: ins, matrix: m4Pos(ix, 8.92, 0), color: 0x8fb8cc });
    }

    if (withTransformer) {
      const drum = new THREE.CylinderGeometry(0.28, 0.28, 0.92, 14);
      parts.push({ geo: drum, matrix: m4Pos(0.38, 7.1, 0), color: 0x6f7782 });
      const cap = new THREE.CylinderGeometry(0.3, 0.3, 0.08, 14);
      parts.push({ geo: cap, matrix: m4Pos(0.38, 7.58, 0), color: 0x4b525c });
    }

    const merged = mergeGeometryParts(parts);
    for (const p of parts) p.geo.dispose();
    return merged;
  };
  const woodPoleGeo = track(buildWoodPole(false));
  const woodPoleTransformerGeo = track(buildWoodPole(true));

  // 4. Unit Sagging Catenary Wire (extends z from 0 to -1, parabolic sag along -Y)
  const catSegs = 12;
  const catGeoRaw = new THREE.BoxGeometry(0.032, 0.032, 1.0, 1, 1, catSegs);
  // Shift z from [-0.5, +0.5] to [0, -1] and apply parabolic sag y = -1.35 * 4 * t * (1 - t)
  const catPos = catGeoRaw.getAttribute('position');
  for (let i = 0; i < catPos.count; i++) {
    const zOrig = catPos.getZ(i); // -0.5 .. +0.5
    const t = 0.5 - zOrig; // 0 at start, 1 at end (-Z)
    const sag = -1.35 * 4.0 * t * (1.0 - t);
    catPos.setZ(i, -t);
    catPos.setY(i, catPos.getY(i) + sag);
  }
  catGeoRaw.computeVertexNormals();
  const catenaryUnitGeo = track(catGeoRaw);

  // 5. Architectural LED Bollard (height 1.05m)
  const bolParts: GeometryPart[] = [];
  const bolBase = new THREE.CylinderGeometry(0.11, 0.12, 1.15, 14);
  bolParts.push({ geo: bolBase, matrix: m4Pos(0, 0.38, 0), color: 0x2a303a });
  const bolCap = new THREE.CylinderGeometry(0.125, 0.125, 0.08, 14);
  bolParts.push({ geo: bolCap, matrix: m4Pos(0, 1.02, 0), color: 0x3b424e });
  const bollardGeo = track(mergeGeometryParts(bolParts));
  for (const p of bolParts) p.geo.dispose();

  // 6. Optical Lamp Lens, Volumetric Halo Quad, Ground Pool Quad
  const lampLensGeo = track(new THREE.BoxGeometry(0.62, 0.08, 0.28));
  const haloQuadGeo = track(new THREE.PlaneGeometry(1.0, 1.0));
  const poolGeo = new THREE.PlaneGeometry(1.0, 1.0);
  poolGeo.rotateX(-Math.PI / 2);
  const groundPoolGeo = track(poolGeo);

  // 7. Retro-Reflective Safety Tab / Delineator Post
  const refParts: GeometryPart[] = [];
  const refPost = new THREE.BoxGeometry(0.08, 0.95, 0.04);
  refParts.push({ geo: refPost, matrix: m4Pos(0, 0.38, 0), color: 0xe2e8f0 });
  const refBand = new THREE.BoxGeometry(0.085, 0.18, 0.05);
  refParts.push({ geo: refBand, matrix: m4Pos(0, 0.72, 0), color: 0xffffff });
  const reflectorGeo = track(mergeGeometryParts(refParts));
  for (const p of refParts) p.geo.dispose();

  // 8. Sign Board Quad (1x1 centered) & Steel Sign Post
  const signBoardGeo = track(new THREE.BoxGeometry(1.0, 1.0, 0.06));
  const signPostGeo = track(new THREE.CylinderGeometry(0.045, 0.055, 1.0, 12));

  // 9. Overhead Steel Truss Sign Gantry (19.0m clear span, height 7.4m)
  const trParts: GeometryPart[] = [];
  const spanHalf = 9.4;
  for (const s of [-1, 1]) {
    // Two vertical chords per side tower
    for (const tz of [-0.32, 0.32]) {
      const col = new THREE.CylinderGeometry(0.11, 0.13, 8.6, 12);
      trParts.push({ geo: col, matrix: m4Pos(s * spanHalf, 3.8, tz), color: 0x7a838e });
    }
    const base = new THREE.BoxGeometry(0.7, 0.9, 1.1);
    trParts.push({ geo: base, matrix: m4Pos(s * spanHalf, 0.15, 0), color: 0x8c939c });
    // Tower diagonal cross braces
    for (let y = 1.2; y <= 6.5; y += 1.6) {
      const br = new THREE.CylinderGeometry(0.04, 0.04, 1.72, 8);
      trParts.push({ geo: br, matrix: m4Pos(s * spanHalf, y, 0, 0.38, 0, 0), color: 0x868f99 });
    }
  }
  // Upper & lower horizontal truss chords (y = 6.75 and y = 7.95)
  for (const ty of [6.75, 7.95]) {
    for (const tz of [-0.32, 0.32]) {
      const beam = new THREE.CylinderGeometry(0.085, 0.085, spanHalf * 2, 12);
      trParts.push({ geo: beam, matrix: m4Pos(0, ty, tz, 0, 0, Math.PI / 2), color: 0x88919c });
    }
  }
  // Warren truss diagonal webbing across span
  const webSegs = 12;
  const webStep = (spanHalf * 2) / webSegs;
  for (let w = 0; w < webSegs; w++) {
    const xCenter = -spanHalf + (w + 0.5) * webStep;
    const tilt = w % 2 === 0 ? 0.65 : -0.65;
    for (const tz of [-0.32, 0.32]) {
      const diag = new THREE.CylinderGeometry(0.04, 0.04, 1.55, 8);
      trParts.push({ geo: diag, matrix: m4Pos(xCenter, 7.35, tz, 0, 0, tilt), color: 0x7e8792 });
    }
  }
  const signGantryTrussGeo = track(mergeGeometryParts(trParts));
  for (const p of trParts) p.geo.dispose();

  // 9b. Mid-distance LOD geometries (<= 48 tris each, used beyond 55m/95m to slash triangle bloat)
  const gantryLodParts: GeometryPart[] = [
    { geo: new THREE.BoxGeometry(0.32, 8.1, 0.36), matrix: m4Pos(-9.0, 3.7, 0), color: 0x7a838e },
    { geo: new THREE.BoxGeometry(0.32, 8.1, 0.36), matrix: m4Pos(9.0, 3.7, 0), color: 0x7a838e },
    { geo: new THREE.BoxGeometry(18.2, 0.72, 0.42), matrix: m4Pos(0, 7.25, 0), color: 0x868f9a },
  ];
  const signGantryLodGeo = track(mergeGeometryParts(gantryLodParts));
  for (const p of gantryLodParts) p.geo.dispose();

  const guardLodParts: GeometryPart[] = [
    { geo: new THREE.BoxGeometry(4.0, 0.32, 0.12), matrix: m4Pos(0, 0.62, 0), color: 0xb0b8c2 },
    { geo: new THREE.BoxGeometry(0.12, 1.12, 0.12), matrix: m4Pos(-1.0, 0.24, 0), color: 0x868e99 },
    { geo: new THREE.BoxGeometry(0.12, 1.12, 0.12), matrix: m4Pos(1.0, 0.24, 0), color: 0x868e99 },
  ];
  const guardrailLodGeo = track(mergeGeometryParts(guardLodParts));
  for (const p of guardLodParts) p.geo.dispose();

  const jerseyLodParts: GeometryPart[] = [
    { geo: new THREE.BoxGeometry(3.98, 0.96, 0.44), matrix: m4Pos(0, 0.44, 0), color: 0xd4d9df },
  ];
  const jerseyBarrierLodGeo = track(mergeGeometryParts(jerseyLodParts));
  for (const p of jerseyLodParts) p.geo.dispose();

  const woodLodParts: GeometryPart[] = [
    { geo: new THREE.CylinderGeometry(0.13, 0.19, 10.0, 6), matrix: m4Pos(0, 4.5, 0), color: 0x5d4633 },
    { geo: new THREE.BoxGeometry(2.72, 0.14, 0.14), matrix: m4Pos(0, 8.95, 0), color: 0x6a503a },
  ];
  const woodPoleLodGeo = track(mergeGeometryParts(woodLodParts));
  for (const p of woodLodParts) p.geo.dispose();

  // 10. Tunnel Jet Ventilation Fan (Shroud + Multi-blade Spinning Rotor)
  const shroudParts: GeometryPart[] = [];
  const outerTube = new THREE.CylinderGeometry(0.62, 0.62, 2.4, 24, 1, true);
  outerTube.rotateX(Math.PI / 2);
  shroudParts.push({ geo: outerTube, color: 0x4b5563 });
  const hanger = new THREE.BoxGeometry(0.24, 0.85, 1.2);
  shroudParts.push({ geo: hanger, matrix: m4Pos(0, 0.72, 0), color: 0x374151 });
  const tunnelFanShroudGeo = track(mergeGeometryParts(shroudParts));
  for (const p of shroudParts) p.geo.dispose();

  const rotorParts: GeometryPart[] = [];
  const hub = new THREE.CylinderGeometry(0.14, 0.14, 0.35, 14);
  hub.rotateX(Math.PI / 2);
  rotorParts.push({ geo: hub, color: 0xd1d5db });
  for (let b = 0; b < 6; b++) {
    const ang = (b / 6) * Math.PI * 2;
    const blade = new THREE.BoxGeometry(0.46, 0.11, 0.04);
    const m = new THREE.Matrix4().makeRotationZ(ang).multiply(m4Pos(0.28, 0, 0, 0.35, 0, 0));
    rotorParts.push({ geo: blade, matrix: m, color: 0x9ca3af });
  }
  const tunnelFanRotorGeo = track(mergeGeometryParts(rotorParts));
  for (const p of rotorParts) p.geo.dispose();

  // 11. Metropolis High-Rise Tower Unit (unit width/depth=1, height=1 with stepped top & mechanical penthouse)
  const twParts: GeometryPart[] = [];
  const mainTower = new THREE.BoxGeometry(1.0, 0.88, 1.0);
  twParts.push({ geo: mainTower, matrix: m4Pos(0, 0.44, 0), color: 0xffffff });
  const setback = new THREE.BoxGeometry(0.76, 0.12, 0.76);
  twParts.push({ geo: setback, matrix: m4Pos(0, 0.94, 0), color: 0xd1d5db });
  const spire = new THREE.BoxGeometry(0.16, 0.08, 0.16);
  twParts.push({ geo: spire, matrix: m4Pos(0, 1.04, 0), color: 0x94a3b8 });
  const cityTowerGeo = track(mergeGeometryParts(twParts));
  for (const p of twParts) p.geo.dispose();

  // 12. Neon Billboard Board + Support Frame
  const neonBillboardGeo = track(new THREE.BoxGeometry(11.0, 5.2, 0.45));

  // 13. Harbor Gantry Crane (38m tall industrial portal frame + cantilevered boom + operator cab)
  const crParts: GeometryPart[] = [];
  for (const lx of [-5.5, 5.5]) {
    for (const lz of [-4.2, 4.2]) {
      const leg = new THREE.BoxGeometry(0.95, 34, 0.95);
      crParts.push({ geo: leg, matrix: m4Pos(lx, 15, lz), color: 0xb93829 });
    }
    const sill = new THREE.BoxGeometry(1.0, 1.2, 10.5);
    crParts.push({ geo: sill, matrix: m4Pos(lx, 1.2, 0), color: 0x8f291e });
    const tie = new THREE.BoxGeometry(0.8, 1.1, 9.6);
    crParts.push({ geo: tie, matrix: m4Pos(lx, 24, 0), color: 0xc2412d });
  }
  const boom = new THREE.BoxGeometry(36.0, 1.4, 2.2);
  crParts.push({ geo: boom, matrix: m4Pos(6.0, 26.5, 0), color: 0xd1492f });
  const mastTop = new THREE.BoxGeometry(1.4, 9.0, 2.4);
  crParts.push({ geo: mastTop, matrix: m4Pos(-2.5, 32.0, 0), color: 0xb93829 });
  const cab = new THREE.BoxGeometry(3.2, 2.6, 2.8);
  crParts.push({ geo: cab, matrix: m4Pos(8.5, 24.5, 0), color: 0xe2e8f0 });
  const harborCraneGeo = track(mergeGeometryParts(crParts));
  for (const p of crParts) p.geo.dispose();

  // Helper: architectural beveled pitched gable roof extrusion (zero primitive cones)
  const buildGableRoof = (spanW: number, riseH: number, lengthD: number, overhang = 0.45): THREE.BufferGeometry => {
    const halfW = spanW * 0.5 + overhang;
    const shape = new THREE.Shape();
    shape.moveTo(-halfW, 0);
    shape.lineTo(0, riseH);
    shape.lineTo(halfW, 0);
    shape.lineTo(halfW - 0.18, -0.22);
    shape.lineTo(0, riseH - 0.28);
    shape.lineTo(-halfW + 0.18, -0.22);
    shape.closePath();
    const g = new THREE.ExtrudeGeometry(shape, {
      depth: lengthD,
      bevelEnabled: true,
      bevelThickness: 0.06,
      bevelSize: 0.05,
      bevelSegments: 2,
    });
    g.translate(0, 0, -lengthD * 0.5);
    return g;
  };

  // Helper: smooth subdivided organic sandstone outcrop boulder (detail >= 3)
  const buildSmoothOutcrop = (rx: number, ry: number, rz: number, seed: number): THREE.BufferGeometry => {
    const g = new THREE.IcosahedronGeometry(1, 3);
    const p = g.getAttribute('position') as THREE.BufferAttribute;
    for (let i = 0; i < p.count; i++) {
      const vx = p.getX(i);
      const vy = p.getY(i);
      const vz = p.getZ(i);
      const n =
        Math.sin(vx * 3.8 + seed) * Math.cos(vz * 4.1 - seed) * 0.14 +
        Math.sin(vy * 8.4 + vx * 5.2) * 0.055;
      const shelf = Math.sin(vy * 14.0 + n * 4.0) * 0.032;
      p.setXYZ(i, (vx + shelf) * rx * (1 + n), vy * ry * (1 + n * 0.5), (vz - shelf) * rz * (1 + n));
    }
    g.computeVertexNormals();
    return g;
  };

  // 14. Coastal Beach Overlook / Surf Shack (deep retaining plinth extends -5.4m down so slopes never float)
  const shParts: GeometryPart[] = [];
  const shPlinth = new THREE.BoxGeometry(8.6, 5.6, 6.6);
  shParts.push({ geo: shPlinth, matrix: m4Pos(0, -2.6, 0), color: 0x6b5c4d });
  const shBody = new THREE.BoxGeometry(7.2, 3.1, 5.2);
  shParts.push({ geo: shBody, matrix: m4Pos(0, 1.75, 0), color: 0x8c6d4f });
  const shDeck = new THREE.BoxGeometry(8.8, 0.24, 6.8);
  shParts.push({ geo: shDeck, matrix: m4Pos(0, 0.28, 0), color: 0x7c6248 });
  const shRoof = buildGableRoof(7.6, 2.05, 5.8, 0.55);
  shParts.push({ geo: shRoof, matrix: m4Pos(0, 3.25, 0), color: 0x475569 });
  const shWin = new THREE.BoxGeometry(4.2, 1.15, 5.3);
  shParts.push({ geo: shWin, matrix: m4Pos(0, 1.9, 0), color: 0xfde68a });
  const surfShackGeo = track(mergeGeometryParts(shParts));
  for (const p of shParts) p.geo.dispose();

  // 15. Alpine A-Frame Mountain Lodge (steep timber gable + glowing attic + deep stone plinth -6.25m)
  const alParts: GeometryPart[] = [];
  const alPlinth = new THREE.BoxGeometry(10.5, 6.5, 11.5);
  alParts.push({ geo: alPlinth, matrix: m4Pos(0, -3.0, 0), color: 0x5c6168 });
  const alRoof = buildGableRoof(9.4, 7.6, 10.2, 0.65);
  alParts.push({ geo: alRoof, matrix: m4Pos(0, 0.45, 0), color: 0x3b2c22 });
  const alBody = new THREE.BoxGeometry(7.6, 4.2, 8.8);
  alParts.push({ geo: alBody, matrix: m4Pos(0, 2.2, 0), color: 0x6b4931 });
  const alWin = new THREE.BoxGeometry(3.2, 2.4, 9.0);
  alParts.push({ geo: alWin, matrix: m4Pos(0, 2.6, 0), color: 0xffc971 });
  const alpineLodgeGeo = track(mergeGeometryParts(alParts));
  for (const p of alParts) p.geo.dispose();

  // 16. Desert Elevated Corrugated Steel Water Tank on Trestle (footing extends -4.1m down)
  const dtParts: GeometryPart[] = [];
  const dtFooting = new THREE.BoxGeometry(4.8, 4.2, 4.8);
  dtParts.push({ geo: dtFooting, matrix: m4Pos(0, -2.0, 0), color: 0x7c6a58 });
  for (const lx of [-1.7, 1.7]) {
    for (const lz of [-1.7, 1.7]) {
      const leg = new THREE.BoxGeometry(0.32, 5.2, 0.32);
      dtParts.push({ geo: leg, matrix: m4Pos(lx, 2.5, lz), color: 0x5c4330 });
    }
  }
  const dtPlatform = new THREE.BoxGeometry(4.6, 0.35, 4.6);
  dtParts.push({ geo: dtPlatform, matrix: m4Pos(0, 5.1, 0), color: 0x4f3b2b });
  const dtTank = paintGeometryVerticalGradient(
    new THREE.CylinderGeometry(2.1, 2.15, 4.2, 20),
    0x78736e,
    0x9ea3a8,
    -2.1,
    2.1
  );
  dtParts.push({ geo: dtTank, matrix: m4Pos(0, 7.35, 0) });
  const dtRoofProfile = [
    new THREE.Vector2(0.0, 0.62),
    new THREE.Vector2(0.35, 0.56),
    new THREE.Vector2(1.4, 0.25),
    new THREE.Vector2(2.28, 0.0),
    new THREE.Vector2(2.24, -0.06),
  ];
  const dtRoof = new THREE.LatheGeometry(dtRoofProfile, 20);
  dtParts.push({ geo: dtRoof, matrix: m4Pos(0, 9.45, 0), color: 0x7a5138 });
  const desertTankGeo = track(mergeGeometryParts(dtParts));
  for (const p of dtParts) p.geo.dispose();

  // 17. Desert Weathered Sandstone Rock Outcrop Marker (subdivided detail >= 3 smooth stratified boulders)
  const drParts: GeometryPart[] = [];
  const drPlinth = buildSmoothOutcrop(1.25, 0.72, 1.05, 1.7);
  drParts.push({ geo: drPlinth, matrix: m4Pos(0, 0.25, 0, 0.08, 0.4, 0.05), color: 0x9c4e36 });
  const drSlab = buildSmoothOutcrop(0.58, 1.45, 0.48, 3.3);
  drParts.push({ geo: drSlab, matrix: m4Pos(0.12, 1.15, 0.05, 0.05, 0.28, -0.04), color: 0xb05a3e });
  const drCap = buildSmoothOutcrop(0.75, 0.52, 0.68, 5.1);
  drParts.push({ geo: drCap, matrix: m4Pos(-0.34, 0.52, 0.52, 0.14, 0.8, 0.1), color: 0x863e28 });
  const desertRockMarkerGeo = track(mergeGeometryParts(drParts));
  for (const p of drParts) p.geo.dispose();

  // 18. Alpine Timber/Concrete Snowshed Canopy Module (15m long cantilevered shelter, deep -3.5m columns)
  const snParts: GeometryPart[] = [];
  for (const sz of [-5.0, 0.0, 5.0]) {
    const col = new THREE.BoxGeometry(0.95, 11.0, 0.95);
    snParts.push({ geo: col, matrix: m4Pos(-6.4, 2.0, sz), color: 0x7d838c });
    const colR = new THREE.BoxGeometry(0.75, 10.6, 0.75);
    snParts.push({ geo: colR, matrix: m4Pos(6.4, 1.9, sz), color: 0x7d838c });
  }
  const snowRoof = new THREE.BoxGeometry(14.8, 0.65, 15.0);
  snParts.push({ geo: snowRoof, matrix: m4Pos(0, 7.35, 0, 0, 0, -0.14), color: 0x6c727a });
  const snowshedSectionGeo = track(mergeGeometryParts(snParts));
  for (const p of snParts) p.geo.dispose();

  return {
    cobraPoleGeo,
    medianGantryGeo,
    woodPoleGeo,
    woodPoleTransformerGeo,
    catenaryUnitGeo,
    bollardGeo,
    lampLensGeo,
    haloQuadGeo,
    groundPoolGeo,
    reflectorGeo,
    signBoardGeo,
    signPostGeo,
    signGantryTrussGeo,
    signGantryLodGeo,
    guardrailLodGeo,
    jerseyBarrierLodGeo,
    woodPoleLodGeo,
    tunnelFanShroudGeo,
    tunnelFanRotorGeo,
    cityTowerGeo,
    neonBillboardGeo,
    harborCraneGeo,
    surfShackGeo,
    alpineLodgeGeo,
    desertTankGeo,
    desertRockMarkerGeo,
    snowshedSectionGeo,
    dispose: () => {
      for (const g of allToDispose) {
        g.dispose();
      }
    },
  };
}
