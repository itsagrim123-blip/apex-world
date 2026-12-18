import * as THREE from 'three';
import { PERF_BUDGET, normalizeMaterialTextureSpaces } from '../../core/PerfAndLookSpec';
import { buildWheelAssembly, type RimDesignStyle } from './AutoLoftBuilder';
import { TrafficLightsFX } from './TrafficLightsFX';
import type { TrafficMaterialBundle } from './TrafficMaterials';
import { polishNPCWheelAssembly, TRAFFIC_CONTACT_SHADOW_PARAMS } from './TrafficMeshFixer';
import { NPC_CLASS_ORDER, type NPCVehicleClassId, type NPCVehicleModelSpec } from './TrafficTypes';

export interface TrafficVisualControllerOptions {
  maxVehiclesPerClass?: number;
  maxTotalVehicles?: number;
}

export type TrafficLodTier = 'near' | 'mid' | 'proxy';

export interface TrafficVehicleRenderInput {
  vehicleId: number;
  classId: NPCVehicleClassId;
  paintColor: THREE.ColorRepresentation;
  worldPos: THREE.Vector3;
  roadQuat: THREE.Quaternion;
  wheelSpin: number;
  accelMs2: number;
  speedMs?: number;
  /** Front-wheel steering angle in radians (+ = left turn, - = right turn). Clamped to ±22 deg. */
  steerAngleRad?: number;
  /** Centripetal lateral acceleration along vehicle +X right axis (m/s^2). */
  lateralAccelMs2?: number;
  /** Lateral G load along vehicle +X right axis (used if lateralAccelMs2 is omitted). */
  lateralG?: number;
  /** Optional lane-change lateral velocity along vehicle +X right axis (m/s). */
  lateralVelMs?: number;
  /** Optional spline/path yaw rate around road normal (rad/s, + = turning right). */
  yawRateRadPerSec?: number;
  lightsOn: boolean;
  braking: boolean;
  flash: boolean;
  blinkOn: boolean;
  signalSide: -1 | 0 | 1;
  hazard: boolean;
  inTunnel: boolean;
  distSq: number;
  /** Optional LOD tier selected by NPCTrafficSystem ('near' <=75m, 'mid' <=fullDetailRadius, 'proxy' beyond). */
  lodTier?: TrafficLodTier;
  /** Whether chassis + tires cast directional shadows (true only within npcShadowMaxRadiusM). */
  allowShadow?: boolean;
}

interface ClassInstancedBatch {
  bodyPaintShadowInst: THREE.InstancedMesh;
  bodyPaintInst: THREE.InstancedMesh;
  trimInst: THREE.InstancedMesh;
  glassInst: THREE.InstancedMesh;
  chromeInst: THREE.InstancedMesh;
  lensCoverInst: THREE.InstancedMesh;
  extraInsts: THREE.InstancedMesh[];
  extraShadowInsts: Array<THREE.InstancedMesh | null>;
  extraShadowCounts: number[];
  hasTrimGeo: boolean;
  hasGlassGeo: boolean;
  hasChromeGeo: boolean;
  hasLensGeo: boolean;
  shadowCount: number;
  count: number;
}

interface ChassisSuspensionState {
  initialized: boolean;
  lastFrameId: number;
  prevWorldPos: THREE.Vector3;
  prevFwd: THREE.Vector3;
  prevLatVel: number;
  estLatAccelRight: number;
  steerRad: number;
  pitchRad: number;
  pitchVel: number;
  rollRad: number;
  rollVel: number;
}

const RIM_STYLES: readonly RimDesignStyle[] = ['forged_10', 'turbine_5', 'heavy_steel'];
const SUB_MESH_MAX_DIST_SQ = 75 * 75;
const MAX_STEER_RAD = THREE.MathUtils.degToRad(22);
const MAX_ROLL_RAD = THREE.MathUtils.degToRad(2.5);
const MAX_PITCH_RAD = THREE.MathUtils.degToRad(3.0);
const GRAVITY_MS2 = 9.81;
const TELEPORT_RESET_DIST_SQ = 25 * 25;

function getRimStyleIndex(style: RimDesignStyle): 0 | 1 | 2 {
  if (style === 'turbine_5') return 1;
  if (style === 'heavy_steel') return 2;
  return 0;
}

function hasRenderableGeometry(geo: THREE.BufferGeometry): boolean {
  const pos = geo.getAttribute('position');
  if (!pos || pos.count === 0) return false;
  if (geo.index && geo.index.count === 0) return false;
  return true;
}

function pushColoredBox(
  positions: number[],
  colors: number[],
  cx: number,
  cy: number,
  cz: number,
  sx: number,
  sy: number,
  sz: number,
  r: number,
  g: number,
  b: number
): void {
  const hx = sx * 0.5;
  const hy = sy * 0.5;
  const hz = sz * 0.5;
  const x0 = cx - hx;
  const x1 = cx + hx;
  const y0 = cy - hy;
  const y1 = cy + hy;
  const z0 = cz - hz;
  const z1 = cz + hz;

  const emitTri = (
    ax: number, ay: number, az: number,
    bx: number, by: number, bz: number,
    dx: number, dy: number, dz: number
  ) => {
    positions.push(ax, ay, az, bx, by, bz, dx, dy, dz);
    colors.push(r, g, b, r, g, b, r, g, b);
  };
  const emitQuad = (
    ax: number, ay: number, az: number,
    bx: number, by: number, bz: number,
    cx2: number, cy2: number, cz2: number,
    dx: number, dy: number, dz: number
  ) => {
    emitTri(ax, ay, az, bx, by, bz, cx2, cy2, cz2);
    emitTri(ax, ay, az, cx2, cy2, cz2, dx, dy, dz);
  };

  // +X, -X, +Y, -Y, +Z, -Z
  emitQuad(x1, y0, z1, x1, y0, z0, x1, y1, z0, x1, y1, z1);
  emitQuad(x0, y0, z0, x0, y0, z1, x0, y1, z1, x0, y1, z0);
  emitQuad(x0, y1, z1, x1, y1, z1, x1, y1, z0, x0, y1, z0);
  emitQuad(x0, y0, z0, x1, y0, z0, x1, y0, z1, x0, y0, z1);
  emitQuad(x0, y0, z1, x1, y0, z1, x1, y1, z1, x0, y1, z1);
  emitQuad(x1, y0, z0, x0, y0, z0, x0, y1, z0, x1, y1, z0);
}

/**
 * Builds a lightweight (~108–132 tri) normalized unit [1 x 1 x 1] silhouette proxy
 * spanning x:[-0.5,0.5], y:[0,1], z:[-0.5,0.5] for distant NPC LOD rendering.
 */
function buildLowPolyProxyGeometry(isCommercial: boolean): THREE.BufferGeometry {
  const positions: number[] = [];
  const colors: number[] = [];

  const emitQuad = (
    ax: number, ay: number, az: number,
    bx: number, by: number, bz: number,
    cx: number, cy: number, cz: number,
    dx: number, dy: number, dz: number,
    r: number, g: number, b: number
  ) => {
    positions.push(ax, ay, az, bx, by, bz, cx, cy, cz);
    positions.push(ax, ay, az, cx, cy, cz, dx, dy, dz);
    for (let i = 0; i < 6; i++) colors.push(r, g, b);
  };

  if (isCommercial) {
    // COE cab + windshield + tall cargo box + 4 dark wheel blocks (84 tris)
    pushColoredBox(positions, colors, 0, 0.46, -0.35, 0.94, 0.68, 0.28, 1.0, 1.0, 1.0);
    // Tinted windshield face on cab front
    emitQuad(-0.42, 0.52, -0.495, 0.42, 0.52, -0.495, 0.42, 0.78, -0.495, -0.42, 0.78, -0.495, 0.14, 0.19, 0.24);
    // Cargo box (neutral fleet satin white/alloy)
    pushColoredBox(positions, colors, 0, 0.60, 0.15, 0.98, 0.78, 0.68, 0.88, 0.89, 0.91);
    // 4 wheel blocks grounded at y=0
    pushColoredBox(positions, colors, -0.43, 0.14, -0.34, 0.14, 0.28, 0.16, 0.11, 0.12, 0.14);
    pushColoredBox(positions, colors, 0.43, 0.14, -0.34, 0.14, 0.28, 0.16, 0.11, 0.12, 0.14);
    pushColoredBox(positions, colors, -0.43, 0.14, 0.34, 0.14, 0.28, 0.24, 0.11, 0.12, 0.14);
    pushColoredBox(positions, colors, 0.43, 0.14, 0.34, 0.14, 0.28, 0.24, 0.11, 0.12, 0.14);
  } else {
    // 7-station sculpted fastback/SUV hull (52 tris) + 4 grounded wheel blocks (48 tris) = 100 tris
    const stations: ReadonlyArray<[number, number, number, number]> = [
      // [z, bottomY, topY, halfW]
      [-0.50, 0.16, 0.42, 0.45],
      [-0.41, 0.14, 0.56, 0.49],
      [-0.17, 0.14, 0.62, 0.50],
      [-0.01, 0.14, 0.99, 0.41],
      [0.24, 0.14, 0.97, 0.41],
      [0.44, 0.15, 0.68, 0.48],
      [0.50, 0.18, 0.52, 0.44],
    ];

    for (let i = 0; i < stations.length - 1; i++) {
      const [z0, b0, t0, w0] = stations[i];
      const [z1, b1, t1, w1] = stations[i + 1];
      const isWindshield = i === 2 || i === 4;
      const topR = isWindshield ? 0.14 : 1.0;
      const topG = isWindshield ? 0.20 : 1.0;
      const topB = isWindshield ? 0.26 : 1.0;
      const sideR = i === 3 ? 0.72 : 1.0;
      const sideG = i === 3 ? 0.74 : 1.0;
      const sideB = i === 3 ? 0.77 : 1.0;

      // Top face
      emitQuad(-w0, t0, z0, -w1, t1, z1, w1, t1, z1, w0, t0, z0, topR, topG, topB);
      // Bottom face
      emitQuad(-w0, b0, z0, w0, b0, z0, w1, b1, z1, -w1, b1, z1, 0.12, 0.13, 0.15);
      // Right (+X) face
      emitQuad(w0, b0, z0, w0, t0, z0, w1, t1, z1, w1, b1, z1, sideR, sideG, sideB);
      // Left (-X) face
      emitQuad(-w0, b0, z0, -w1, b1, z1, -w1, t1, z1, -w0, t0, z0, sideR, sideG, sideB);
    }

    // Front & rear end caps
    {
      const [zF, bF, tF, wF] = stations[0];
      emitQuad(-wF, bF, zF, -wF, tF, zF, wF, tF, zF, wF, bF, zF, 0.85, 0.86, 0.88);
      const [zR, bR, tR, wR] = stations[stations.length - 1];
      emitQuad(-wR, bR, zR, wR, bR, zR, wR, tR, zR, -wR, tR, zR, 0.75, 0.76, 0.78);
    }

    // 4 wheel blocks grounded at y=0
    pushColoredBox(positions, colors, -0.44, 0.21, -0.29, 0.13, 0.42, 0.18, 0.11, 0.12, 0.14);
    pushColoredBox(positions, colors, 0.44, 0.21, -0.29, 0.13, 0.42, 0.18, 0.11, 0.12, 0.14);
    pushColoredBox(positions, colors, -0.44, 0.21, 0.29, 0.13, 0.42, 0.18, 0.11, 0.12, 0.14);
    pushColoredBox(positions, colors, 0.44, 0.21, 0.29, 0.13, 0.42, 0.18, 0.11, 0.12, 0.14);
  }

  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
  geo.setAttribute('color', new THREE.Float32BufferAttribute(colors, 3));
  geo.computeVertexNormals();
  geo.computeBoundingBox();
  geo.computeBoundingSphere();
  return geo;
}

/**
 * Builds a tiny 40-tri unit alloy wheel hub disc for mid-range LOD (75m..fullDetailRadius)
 * so high-poly spoked rims, rotors, and calipers can be dropped cleanly beyond 75m.
 */
function buildFarWheelHubGeometry(): THREE.BufferGeometry {
  const geo = new THREE.CylinderGeometry(0.64, 0.64, 0.44, 10);
  geo.rotateZ(Math.PI / 2);
  const count = geo.getAttribute('position').count;
  const cols = new Float32Array(count * 3);
  for (let i = 0; i < count; i++) {
    cols[i * 3] = 0.42;
    cols[i * 3 + 1] = 0.45;
    cols[i * 3 + 2] = 0.50;
  }
  geo.setAttribute('color', new THREE.BufferAttribute(cols, 3));
  geo.computeVertexNormals();
  return geo;
}

/**
 * Orchestrates low-draw-call instanced vehicle chassis batches, shared 4-part wheel hardware
 * (tires, 3 rim styles, spinning cross-drilled rotors, stationary steered calipers),
 * 1 pooled contact shadow layer, live suspension pitch/roll + front steering, and TrafficLightsFX.
 */
export class TrafficVisualController {
  public readonly container = new THREE.Group();
  public readonly lightsFX: TrafficLightsFX;

  private readonly models: Record<NPCVehicleClassId, NPCVehicleModelSpec>;
  private readonly perClassCapacity: number;
  private readonly maxTotalVehicles: number;
  private readonly maxWheels: number;

  private readonly classBatches = new Map<NPCVehicleClassId, ClassInstancedBatch>();
  private readonly suspensionStates = new Map<number, ChassisSuspensionState>();

  // Shared hardware geometries (owned and disposed by this controller)
  private readonly sharedTireGeo: THREE.BufferGeometry;
  private readonly sharedRotorGeo: THREE.BufferGeometry;
  private readonly sharedCaliperGeo: THREE.BufferGeometry;
  private readonly farHubGeo: THREE.BufferGeometry;
  private readonly rimGeos = new Map<RimDesignStyle, THREE.BufferGeometry>();
  private readonly contactShadowGeo: THREE.BufferGeometry;
  private readonly passengerProxyGeo: THREE.BufferGeometry;
  private readonly commercialProxyGeo: THREE.BufferGeometry;
  private readonly proxyMat: THREE.MeshStandardMaterial;

  // Shared cross-fleet hardware InstancedMeshes
  private readonly tireShadowInst: THREE.InstancedMesh;
  private readonly tireInst: THREE.InstancedMesh;
  private readonly rimInsts: THREE.InstancedMesh[] = [];
  private readonly rimCounts: number[] = [0, 0, 0];
  private readonly farHubInst: THREE.InstancedMesh;
  private readonly rotorInst: THREE.InstancedMesh;
  private readonly caliperInst: THREE.InstancedMesh;
  private readonly contactShadowInst: THREE.InstancedMesh;
  private readonly passengerProxyInst: THREE.InstancedMesh;
  private readonly commercialProxyInst: THREE.InstancedMesh;

  private frameId = 0;
  private frameDt = 1 / 60;
  private mobileSimplify = false;
  private tireShadowCount = 0;
  private tireCount = 0;
  private farHubCount = 0;
  private rotorCount = 0;
  private caliperCount = 0;
  private shadowCount = 0;
  private passengerProxyCount = 0;
  private commercialProxyCount = 0;

  public setMobileSimplify(simplify: boolean): void {
    this.mobileSimplify = simplify;
    this.lightsFX.setMobileSimplify(simplify);
  }

  // Scratch math objects (zero allocations per frame)
  private readonly unitScale = new THREE.Vector3(1, 1, 1);
  private readonly xAxis = new THREE.Vector3(1, 0, 0);
  private readonly yAxis = new THREE.Vector3(0, 1, 0);
  private readonly localFwd = new THREE.Vector3(0, 0, -1);
  private readonly localRight = new THREE.Vector3(1, 0, 0);

  private readonly tmpRoadMat = new THREE.Matrix4();
  private readonly tmpSprungLocalMat = new THREE.Matrix4();
  private readonly tmpSprungWorldMat = new THREE.Matrix4();
  private readonly tmpPartMat = new THREE.Matrix4();

  private readonly tmpPos = new THREE.Vector3();
  private readonly tmpScale = new THREE.Vector3();
  private readonly tmpPivot = new THREE.Vector3();
  private readonly tmpSprungOffset = new THREE.Vector3();
  private readonly tmpFwd = new THREE.Vector3();
  private readonly tmpRight = new THREE.Vector3();
  private readonly tmpDispVel = new THREE.Vector3();
  private readonly tmpDeltaFwd = new THREE.Vector3();

  private readonly tmpQuat = new THREE.Quaternion();
  private readonly tmpSpinQuat = new THREE.Quaternion();
  private readonly tmpYawQuat = new THREE.Quaternion();
  private readonly tmpSprungQuat = new THREE.Quaternion();
  private readonly tmpEuler = new THREE.Euler(0, 0, 0, 'ZXY');
  private readonly tmpColor = new THREE.Color();

  constructor(
    models: Record<NPCVehicleClassId, NPCVehicleModelSpec>,
    materials: TrafficMaterialBundle,
    options: TrafficVisualControllerOptions = {}
  ) {
    this.container.name = 'trafficVisualController';
    this.models = models;
    this.perClassCapacity = Math.max(12, options.maxVehiclesPerClass ?? 24);
    this.maxTotalVehicles = Math.max(32, options.maxTotalVehicles ?? 48);
    this.maxWheels = this.maxTotalVehicles * 10;

    // 1. Per-class vehicle chassis InstancedMesh pools
    // Shadows cast ONLY by bodyPaintShadowInst within npcShadowMaxRadiusM; trim/glass/chrome/lens NEVER cast shadows.
    for (const cid of NPC_CLASS_ORDER) {
      const spec = models[cid];
      const bodyPaintShadowInst = this.createInstMesh(spec.bodyPaintGeo, materials.bodyPaintMat, this.perClassCapacity, {
        withColor: true,
        castShadow: true,
        receiveShadow: true,
      });
      const bodyPaintInst = this.createInstMesh(spec.bodyPaintGeo, materials.bodyPaintMat, this.perClassCapacity, {
        withColor: true,
        castShadow: false,
        receiveShadow: true,
      });
      const trimInst = this.createInstMesh(spec.trimMatGeo, materials.trimMat, this.perClassCapacity, {
        castShadow: false,
        receiveShadow: true,
      });
      const glassInst = this.createInstMesh(spec.glassGeo, materials.glassMat, this.perClassCapacity, {
        castShadow: false,
        receiveShadow: true,
      });
      const chromeInst = this.createInstMesh(spec.chromeGeo, materials.chromeMat, this.perClassCapacity, {
        castShadow: false,
        receiveShadow: true,
      });
      const lensCoverInst = this.createInstMesh(spec.lensCoverGeo, materials.lensMat, this.perClassCapacity, {
        castShadow: false,
        receiveShadow: false,
        renderOrder: 1,
      });

      this.classBatches.set(cid, {
        bodyPaintShadowInst,
        bodyPaintInst,
        trimInst,
        glassInst,
        chromeInst,
        lensCoverInst,
        extraInsts: [],
        extraShadowInsts: [],
        extraShadowCounts: [],
        hasTrimGeo: hasRenderableGeometry(spec.trimMatGeo),
        hasGlassGeo: hasRenderableGeometry(spec.glassGeo),
        hasChromeGeo: hasRenderableGeometry(spec.chromeGeo),
        hasLensGeo: hasRenderableGeometry(spec.lensCoverGeo),
        shadowCount: 0,
        count: 0,
      });
    }

    // 2. Shared cross-fleet wheel assembly geometries (1 builder call per RimDesignStyle)
    // Normalize every assembly so unit tire bottom sits strictly at y = -1.0 (flush road contact).
    const forgedAsm = buildWheelAssembly({ style: 'forged_10', caliperColorHex: 0xffffff });
    const turbineAsm = buildWheelAssembly({ style: 'turbine_5', caliperColorHex: 0xffffff });
    const heavyAsm = buildWheelAssembly({ style: 'heavy_steel', caliperColorHex: 0xffffff });
    polishNPCWheelAssembly(forgedAsm);
    polishNPCWheelAssembly(turbineAsm);
    polishNPCWheelAssembly(heavyAsm);

    this.sharedTireGeo = forgedAsm.tireGeo;
    this.sharedRotorGeo = forgedAsm.rotorGeo;
    this.sharedCaliperGeo = forgedAsm.caliperGeo;
    this.farHubGeo = buildFarWheelHubGeometry();

    // Dispose duplicate shared tire/rotor/caliper geometries from the other style assemblies
    turbineAsm.tireGeo.dispose();
    turbineAsm.rotorGeo.dispose();
    turbineAsm.caliperGeo.dispose();
    heavyAsm.tireGeo.dispose();
    heavyAsm.rotorGeo.dispose();
    heavyAsm.caliperGeo.dispose();

    this.rimGeos.set('forged_10', forgedAsm.rimGeo);
    this.rimGeos.set('turbine_5', turbineAsm.rimGeo);
    this.rimGeos.set('heavy_steel', heavyAsm.rimGeo);

    this.tireShadowInst = this.createInstMesh(this.sharedTireGeo, materials.tireMat, this.maxWheels, {
      castShadow: true,
      receiveShadow: true,
    });
    this.tireInst = this.createInstMesh(this.sharedTireGeo, materials.tireMat, this.maxWheels, {
      castShadow: false,
      receiveShadow: true,
    });

    for (let i = 0; i < RIM_STYLES.length; i++) {
      const style = RIM_STYLES[i];
      const rimGeo = this.rimGeos.get(style)!;
      const rimIm = this.createInstMesh(rimGeo, materials.rimMat, this.maxWheels, {
        castShadow: false,
        receiveShadow: true,
      });
      this.rimInsts.push(rimIm);
      this.rimCounts[i] = 0;
    }

    this.farHubInst = this.createInstMesh(this.farHubGeo, materials.rimMat, this.maxWheels, {
      castShadow: false,
      receiveShadow: true,
    });

    this.rotorInst = this.createInstMesh(this.sharedRotorGeo, materials.rotorMat, this.maxWheels, {
      castShadow: false,
      receiveShadow: true,
    });

    this.caliperInst = this.createInstMesh(this.sharedCaliperGeo, materials.caliperMat, this.maxWheels, {
      withColor: true,
      castShadow: false,
      receiveShadow: true,
    });

    // 3. Single pooled contact shadow InstancedMesh under near/mid vehicles
    this.contactShadowGeo = new THREE.PlaneGeometry(1, 1);
    this.contactShadowGeo.rotateX(-Math.PI / 2);
    this.contactShadowInst = this.createInstMesh(
      this.contactShadowGeo,
      materials.contactShadowMat,
      this.maxTotalVehicles,
      {
        castShadow: false,
        receiveShadow: false,
        renderOrder: 1,
      }
    );

    // 4. Low-poly LOD1 silhouette proxies (~100 tris) for vehicles beyond npcFullDetailRadiusM
    this.passengerProxyGeo = buildLowPolyProxyGeometry(false);
    this.commercialProxyGeo = buildLowPolyProxyGeometry(true);
    this.proxyMat = new THREE.MeshStandardMaterial({
      color: 0xffffff,
      vertexColors: true,
      roughness: 0.34,
      metalness: 0.45,
      envMapIntensity: 1.05,
    });
    normalizeMaterialTextureSpaces(this.proxyMat);
    this.passengerProxyInst = this.createInstMesh(
      this.passengerProxyGeo,
      this.proxyMat,
      this.maxTotalVehicles,
      {
        withColor: true,
        castShadow: false,
        receiveShadow: true,
      }
    );
    this.commercialProxyInst = this.createInstMesh(
      this.commercialProxyGeo,
      this.proxyMat,
      this.maxTotalVehicles,
      {
        withColor: true,
        castShadow: false,
        receiveShadow: true,
      }
    );

    // 5. Pooled optics, turn signals, markers, and road light pools
    this.lightsFX = new TrafficLightsFX(materials, this.maxTotalVehicles);
    this.container.add(this.lightsFX.container);
  }

  private createInstMesh(
    geo: THREE.BufferGeometry,
    mat: THREE.Material,
    capacity: number,
    opts: {
      withColor?: boolean;
      castShadow?: boolean;
      receiveShadow?: boolean;
      renderOrder?: number;
    } = {}
  ): THREE.InstancedMesh {
    const im = new THREE.InstancedMesh(geo, mat, capacity);
    im.count = 0;
    im.visible = false;
    im.frustumCulled = false;
    im.castShadow = opts.castShadow ?? false;
    im.receiveShadow = opts.receiveShadow ?? false;
    if (opts.renderOrder !== undefined) im.renderOrder = opts.renderOrder;
    if (opts.withColor) im.setColorAt(0, new THREE.Color(1, 1, 1));
    this.container.add(im);
    return im;
  }

  public beginFrame(dt = 1 / 60, nightFactor = 0, wetness = 0): void {
    this.frameId++;
    this.frameDt = Math.min(0.05, Math.max(0.0001, dt));

    for (const batch of this.classBatches.values()) {
      batch.shadowCount = 0;
      batch.count = 0;
      batch.trimInst.count = 0;
      batch.glassInst.count = 0;
      batch.chromeInst.count = 0;
      batch.lensCoverInst.count = 0;
      for (let ei = 0; ei < batch.extraInsts.length; ei++) {
        batch.extraInsts[ei].count = 0;
        batch.extraShadowCounts[ei] = 0;
      }
    }
    this.tireShadowCount = 0;
    this.tireCount = 0;
    this.rimCounts[0] = 0;
    this.rimCounts[1] = 0;
    this.rimCounts[2] = 0;
    this.farHubCount = 0;
    this.rotorCount = 0;
    this.caliperCount = 0;
    this.shadowCount = 0;
    this.passengerProxyCount = 0;
    this.commercialProxyCount = 0;

    this.lightsFX.beginFrame(nightFactor, wetness);
  }

  public onOriginShift(shift: THREE.Vector3): void {
    for (const state of this.suspensionStates.values()) {
      if (state.initialized) {
        state.prevWorldPos.sub(shift);
      }
    }
  }

  private updateSuspensionAndSteer(
    input: TrafficVehicleRenderInput,
    spec: NPCVehicleModelSpec
  ): ChassisSuspensionState {
    let state = this.suspensionStates.get(input.vehicleId);
    if (!state) {
      state = {
        initialized: false,
        lastFrameId: this.frameId,
        prevWorldPos: input.worldPos.clone(),
        prevFwd: this.localFwd.clone().applyQuaternion(input.roadQuat).normalize(),
        prevLatVel: 0,
        estLatAccelRight: 0,
        steerRad: 0,
        pitchRad: 0,
        pitchVel: 0,
        rollRad: 0,
        rollVel: 0,
      };
      this.suspensionStates.set(input.vehicleId, state);
    }
    state.lastFrameId = this.frameId;

    this.tmpFwd.copy(this.localFwd).applyQuaternion(input.roadQuat).normalize();
    this.tmpRight.copy(this.localRight).applyQuaternion(input.roadQuat).normalize();

    const dt = this.frameDt;
    const isTeleport =
      !state.initialized || state.prevWorldPos.distanceToSquared(input.worldPos) > TELEPORT_RESET_DIST_SQ;

    let yawRateRight = input.yawRateRadPerSec ?? 0;
    let speedMs = input.speedMs ?? 24;
    let targetLatAccelRight = 0;

    if (isTeleport) {
      state.initialized = true;
      state.prevWorldPos.copy(input.worldPos);
      state.prevFwd.copy(this.tmpFwd);
      state.prevLatVel = input.lateralVelMs ?? 0;
      state.estLatAccelRight = 0;
      state.steerRad = THREE.MathUtils.clamp(input.steerAngleRad ?? 0, -MAX_STEER_RAD, MAX_STEER_RAD);
      state.pitchRad = 0;
      state.pitchVel = 0;
      state.rollRad = 0;
      state.rollVel = 0;
    } else {
      this.tmpDispVel.subVectors(input.worldPos, state.prevWorldPos).divideScalar(dt);
      if (input.speedMs === undefined) {
        speedMs = Math.max(4, this.tmpDispVel.length());
      }

      if (input.yawRateRadPerSec === undefined) {
        this.tmpDeltaFwd.subVectors(this.tmpFwd, state.prevFwd).divideScalar(dt);
        yawRateRight = THREE.MathUtils.clamp(this.tmpDeltaFwd.dot(this.tmpRight), -0.85, 0.85);
      }

      const latVel = input.lateralVelMs ?? this.tmpDispVel.dot(this.tmpRight);
      const latVelRate = THREE.MathUtils.clamp((latVel - state.prevLatVel) / dt, -12, 12);
      state.prevLatVel = latVel;

      if (input.lateralAccelMs2 !== undefined) {
        targetLatAccelRight = input.lateralAccelMs2;
      } else if (input.lateralG !== undefined) {
        targetLatAccelRight = input.lateralG * GRAVITY_MS2;
      } else {
        const curveAccel = speedMs * yawRateRight;
        const laneAccel = input.lateralVelMs !== undefined ? latVelRate : latVelRate * 0.45;
        targetLatAccelRight = curveAccel + laneAccel;
      }

      const latSmooth = 1 - Math.exp(-10.5 * dt);
      state.estLatAccelRight = THREE.MathUtils.lerp(state.estLatAccelRight, targetLatAccelRight, latSmooth);

      state.prevWorldPos.copy(input.worldPos);
      state.prevFwd.copy(this.tmpFwd);

      // Front-wheel steering angle (+ = left turn around +Y, clamped ±22 deg)
      let targetSteer = input.steerAngleRad;
      if (targetSteer === undefined) {
        const steerFromCurvature = -Math.atan2(spec.wheelbase * yawRateRight, Math.max(4, speedMs));
        const steerFromLaneSlip = Math.atan2(-latVel * 0.35, Math.max(6, speedMs));
        targetSteer = steerFromCurvature + steerFromLaneSlip;
      }
      targetSteer = THREE.MathUtils.clamp(targetSteer, -MAX_STEER_RAD, MAX_STEER_RAD);
      state.steerRad = THREE.MathUtils.lerp(state.steerRad, targetSteer, 1 - Math.exp(-14.0 * dt));
      state.steerRad = THREE.MathUtils.clamp(state.steerRad, -MAX_STEER_RAD, MAX_STEER_RAD);
    }

    // Suspension tuning per class
    const isCommercial = input.classId === 'box_truck' || input.classId === 'semi_trailer';
    const isSport = input.classId === 'sports_fastback';
    const pitchGain = isCommercial ? 0.0038 : isSport ? 0.0042 : 0.0056;
    const rollGainRadPerG = isCommercial ? 0.056 : isSport ? 0.055 : 0.074;
    const stiffness = isCommercial ? 34 : isSport ? 54 : 44;
    const damping = isCommercial ? 9.2 : isSport ? 11.4 : 10.2;

    // Positive accelMs2 (throttle) -> +pitchRad (nose up / rear squat); negative accelMs2 (braking) -> -pitchRad (nose dive)
    const targetPitch = THREE.MathUtils.clamp(input.accelMs2 * pitchGain, -MAX_PITCH_RAD, MAX_PITCH_RAD);

    // Opposite lateral acceleration: turning right (+latAccelRight) rolls body left (+rollRad around +Z)
    const lateralG = THREE.MathUtils.clamp(state.estLatAccelRight / GRAVITY_MS2, -1.25, 1.25);
    const targetRoll = THREE.MathUtils.clamp(lateralG * rollGainRadPerG, -MAX_ROLL_RAD, MAX_ROLL_RAD);

    // 2-step spring-damper integration for frame-rate stability
    const subDt = dt * 0.5;
    for (let s = 0; s < 2; s++) {
      const pitchAcc = stiffness * (targetPitch - state.pitchRad) - damping * state.pitchVel;
      state.pitchVel += pitchAcc * subDt;
      state.pitchRad += state.pitchVel * subDt;

      const rollAcc = stiffness * (targetRoll - state.rollRad) - damping * state.rollVel;
      state.rollVel += rollAcc * subDt;
      state.rollRad += state.rollVel * subDt;
    }
    state.pitchRad = THREE.MathUtils.clamp(state.pitchRad, -MAX_PITCH_RAD, MAX_PITCH_RAD);
    state.rollRad = THREE.MathUtils.clamp(state.rollRad, -MAX_ROLL_RAD, MAX_ROLL_RAD);

    return state;
  }

  public pushVehicle(input: TrafficVehicleRenderInput): void {
    const spec = this.models[input.classId];
    if (!spec) return;

    const budget = this.mobileSimplify ? PERF_BUDGET.mobile : PERF_BUDGET.desktop;
    const fullRadiusSq = budget.npcFullDetailRadiusM * budget.npcFullDetailRadiusM;
    const lodTier: TrafficLodTier =
      input.lodTier ??
      (input.distSq > fullRadiusSq
        ? 'proxy'
        : input.distSq <= SUB_MESH_MAX_DIST_SQ
          ? 'near'
          : 'mid');

    // 1. Road-grounded transform (for wheels, contact shadow, proxy, and asphalt light pools)
    this.tmpRoadMat.compose(input.worldPos, input.roadQuat, this.unitScale);

    // 2. LOD1 low-poly silhouette proxy path (beyond npcFullDetailRadiusM)
    if (lodTier === 'proxy') {
      const isCommercial = input.classId === 'box_truck' || input.classId === 'semi_trailer';
      this.tmpPos.set(0, 0, 0);
      this.tmpQuat.identity();
      this.tmpScale.set(spec.halfWidth * 2, spec.height, spec.halfLength * 2);
      this.tmpPartMat.compose(this.tmpPos, this.tmpQuat, this.tmpScale).premultiply(this.tmpRoadMat);
      this.tmpColor.set(input.paintColor);

      if (isCommercial) {
        if (this.commercialProxyCount < this.maxTotalVehicles) {
          this.commercialProxyInst.setMatrixAt(this.commercialProxyCount, this.tmpPartMat);
          this.commercialProxyInst.setColorAt(this.commercialProxyCount, this.tmpColor);
          this.commercialProxyCount++;
        }
      } else {
        if (this.passengerProxyCount < this.maxTotalVehicles) {
          this.passengerProxyInst.setMatrixAt(this.passengerProxyCount, this.tmpPartMat);
          this.passengerProxyInst.setColorAt(this.passengerProxyCount, this.tmpColor);
          this.passengerProxyCount++;
        }
      }

      this.lightsFX.appendVehicleLights(this.tmpRoadMat, spec, {
        lightsOn: input.lightsOn,
        braking: input.braking,
        flash: input.flash,
        blinkOn: input.blinkOn,
        signalSide: input.signalSide,
        hazard: input.hazard,
        inTunnel: input.inTunnel,
        distSq: input.distSq,
        lodTier: 'proxy',
        roadTransform: this.tmpRoadMat,
      });
      return;
    }

    const batch = this.classBatches.get(input.classId);
    if (!batch || batch.count + batch.shadowCount >= this.perClassCapacity) return;

    const shadowRadiusSq = budget.npcShadowMaxRadiusM * budget.npcShadowMaxRadiusM;
    const allowShadow =
      input.allowShadow ?? (budget.npcShadowMaxRadiusM > 0 && input.distSq <= shadowRadiusSq);
    const isNear = lodTier === 'near' && !this.mobileSimplify;

    const susp = this.updateSuspensionAndSteer(input, spec);

    // 3. Sprung chassis transform pivoting around suspension height (y ≈ 0.35m)
    const pivotY = THREE.MathUtils.clamp(spec.meanWheelRadius, 0.33, 0.42);
    this.tmpEuler.set(susp.pitchRad, 0, susp.rollRad, 'ZXY');
    this.tmpSprungQuat.setFromEuler(this.tmpEuler);
    this.tmpPivot.set(0, pivotY, 0);
    this.tmpSprungOffset.copy(this.tmpPivot).applyQuaternion(this.tmpSprungQuat);
    this.tmpSprungOffset.subVectors(this.tmpPivot, this.tmpSprungOffset);
    this.tmpSprungLocalMat.compose(this.tmpSprungOffset, this.tmpSprungQuat, this.unitScale);
    this.tmpSprungWorldMat.multiplyMatrices(this.tmpRoadMat, this.tmpSprungLocalMat);

    // 4. Per-class chassis InstancedMeshes (shadow-casting split within npcShadowMaxRadiusM)
    const cIdx = batch.count;
    this.tmpColor.set(input.paintColor);
    if (allowShadow && batch.shadowCount < this.perClassCapacity) {
      batch.bodyPaintShadowInst.setMatrixAt(batch.shadowCount, this.tmpSprungWorldMat);
      batch.bodyPaintShadowInst.setColorAt(batch.shadowCount, this.tmpColor);
      batch.shadowCount++;
    } else {
      batch.bodyPaintInst.setMatrixAt(cIdx, this.tmpSprungWorldMat);
      batch.bodyPaintInst.setColorAt(cIdx, this.tmpColor);
      batch.count++;
    }

    // Wait: sub-meshes (trim, glass, chrome, lens, extra) are indexed by their own per-batch total or separate?
    // Since cIdx must align with bodyPaintInst + bodyPaintShadowInst total count, track unified subMeshIdx:
    const subIdx = cIdx + batch.shadowCount - (allowShadow ? 1 : 0);
    // Note: if allowShadow incremented shadowCount, subIdx = cIdx + shadowCount - 1; if not, subIdx = (cIdx_before + 1 - 1) + shadowCount = cIdx + shadowCount.
    // Wait: trim/glass/chrome/lens pools must stay dense [0..total-1] when pushed! Use separate dense counts or push only when near:
    void subIdx;
    if (isNear && batch.hasTrimGeo && batch.trimInst.count < this.perClassCapacity) {
      batch.trimInst.setMatrixAt(batch.trimInst.count++, this.tmpSprungWorldMat);
    }
    if (batch.hasGlassGeo && batch.glassInst.count < this.perClassCapacity) {
      batch.glassInst.setMatrixAt(batch.glassInst.count++, this.tmpSprungWorldMat);
    }
    if (isNear && batch.hasChromeGeo && batch.chromeInst.count < this.perClassCapacity) {
      batch.chromeInst.setMatrixAt(batch.chromeInst.count++, this.tmpSprungWorldMat);
    }
    if (isNear && batch.hasLensGeo && batch.lensCoverInst.count < this.perClassCapacity) {
      batch.lensCoverInst.setMatrixAt(batch.lensCoverInst.count++, this.tmpSprungWorldMat);
    }
    for (let ei = 0; ei < batch.extraInsts.length; ei++) {
      const shadowExtra = batch.extraShadowInsts[ei];
      if (allowShadow && shadowExtra && batch.extraShadowCounts[ei] < this.perClassCapacity) {
        shadowExtra.setMatrixAt(batch.extraShadowCounts[ei]++, this.tmpSprungWorldMat);
      } else {
        const extraIm = batch.extraInsts[ei];
        if (extraIm.count < this.perClassCapacity) {
          extraIm.setMatrixAt(extraIm.count++, this.tmpSprungWorldMat);
        }
      }
    }

    // 5. Pooled contact shadow firmly planted on road plane (y = +0.012)
    if (this.shadowCount < this.maxTotalVehicles) {
      this.tmpPos.set(0, TRAFFIC_CONTACT_SHADOW_PARAMS.groundYOffset, 0);
      this.tmpQuat.identity();
      this.tmpScale.set(spec.shadowWidth, 1, spec.shadowLength);
      this.tmpPartMat.compose(this.tmpPos, this.tmpQuat, this.tmpScale).premultiply(this.tmpRoadMat);
      this.contactShadowInst.setMatrixAt(this.shadowCount++, this.tmpPartMat);
    }

    // 6. Shared wheel assemblies (grounded at y = wm.radius so tire min.y === 0)
    const wheels = spec.wheels;
    for (let w = 0; w < wheels.length; w++) {
      const wm = wheels[w];
      const steerYaw = wm.isFront ? susp.steerRad : 0;
      const totalYaw = steerYaw + (wm.isLeft ? Math.PI : 0);
      const localSpin = wm.isLeft ? -input.wheelSpin : input.wheelSpin;

      this.tmpYawQuat.setFromAxisAngle(this.yAxis, totalYaw);
      this.tmpSpinQuat.setFromAxisAngle(this.xAxis, localSpin);
      this.tmpQuat.copy(this.tmpYawQuat).multiply(this.tmpSpinQuat);

      // Enforce flush tire-to-asphalt grounding: axle Y === radius
      const groundedY = wm.radius > 0.05 ? wm.radius : wm.y;
      this.tmpPos.set(wm.x, groundedY, wm.z);
      this.tmpScale.set(wm.width, wm.radius, wm.radius);

      // Spinning + Steered matrix (tire, rim, cross-drilled rotor)
      this.tmpPartMat.compose(this.tmpPos, this.tmpQuat, this.tmpScale).premultiply(this.tmpRoadMat);

      if (allowShadow && this.tireShadowCount < this.maxWheels) {
        this.tireShadowInst.setMatrixAt(this.tireShadowCount++, this.tmpPartMat);
      } else if (this.tireCount < this.maxWheels) {
        this.tireInst.setMatrixAt(this.tireCount++, this.tmpPartMat);
      }

      if (isNear) {
        const styleIdx = getRimStyleIndex(wm.rimStyle);
        const rimIm = this.rimInsts[styleIdx];
        const rimCount = this.rimCounts[styleIdx];
        if (rimIm && rimCount < this.maxWheels) {
          rimIm.setMatrixAt(rimCount, this.tmpPartMat);
          this.rimCounts[styleIdx] = rimCount + 1;
        }

        if (this.rotorCount < this.maxWheels) {
          this.rotorInst.setMatrixAt(this.rotorCount++, this.tmpPartMat);
        }

        // Stationary Steer-Only matrix for painted brake caliper (NEVER spins with wheelSpin!)
        if (this.caliperCount < this.maxWheels) {
          this.tmpPartMat.compose(this.tmpPos, this.tmpYawQuat, this.tmpScale).premultiply(this.tmpRoadMat);
          this.caliperInst.setMatrixAt(this.caliperCount, this.tmpPartMat);
          this.tmpColor.setHex(wm.caliperColorHex);
          this.caliperInst.setColorAt(this.caliperCount, this.tmpColor);
          this.caliperCount++;
        }
      } else if (this.farHubCount < this.maxWheels) {
        this.farHubInst.setMatrixAt(this.farHubCount++, this.tmpPartMat);
      }
    }

    // 7. Vehicle optics (sprung chassis matrix) & asphalt pools (road-grounded matrix)
    this.lightsFX.appendVehicleLights(this.tmpSprungWorldMat, spec, {
      lightsOn: input.lightsOn,
      braking: input.braking,
      flash: input.flash,
      blinkOn: input.blinkOn,
      signalSide: input.signalSide,
      hazard: input.hazard,
      inTunnel: input.inTunnel,
      distSq: input.distSq,
      lodTier,
      roadTransform: this.tmpRoadMat,
    });
  }

  public commitFrame(): void {
    for (const batch of this.classBatches.values()) {
      this.commitPool(batch.bodyPaintShadowInst, batch.shadowCount);
      this.commitPool(batch.bodyPaintInst, batch.count);
      this.commitPool(batch.trimInst, batch.trimInst.count);
      this.commitPool(batch.glassInst, batch.glassInst.count);
      this.commitPool(batch.chromeInst, batch.chromeInst.count);
      this.commitPool(batch.lensCoverInst, batch.lensCoverInst.count);
      for (let ei = 0; ei < batch.extraInsts.length; ei++) {
        this.commitPool(batch.extraInsts[ei], batch.extraInsts[ei].count);
        const sExtra = batch.extraShadowInsts[ei];
        if (sExtra) {
          this.commitPool(sExtra, batch.extraShadowCounts[ei]);
        }
      }
    }

    this.commitPool(this.tireShadowInst, this.tireShadowCount);
    this.commitPool(this.tireInst, this.tireCount);
    for (let i = 0; i < this.rimInsts.length; i++) {
      this.commitPool(this.rimInsts[i], this.rimCounts[i]);
    }
    this.commitPool(this.farHubInst, this.farHubCount);
    this.commitPool(this.rotorInst, this.rotorCount);
    this.commitPool(this.caliperInst, this.caliperCount);
    this.commitPool(this.contactShadowInst, this.shadowCount);
    this.commitPool(this.passengerProxyInst, this.passengerProxyCount);
    this.commitPool(this.commercialProxyInst, this.commercialProxyCount);

    this.lightsFX.commitFrame();

    // Prune stale suspension entries for despawned vehicle IDs
    if (this.suspensionStates.size > this.maxTotalVehicles * 2) {
      for (const [vid, state] of this.suspensionStates) {
        if (this.frameId - state.lastFrameId > 120) {
          this.suspensionStates.delete(vid);
        }
      }
    }
  }

  private commitPool(im: THREE.InstancedMesh, count: number): void {
    im.count = count;
    im.visible = count > 0;
    if (count > 0) {
      im.instanceMatrix.needsUpdate = true;
      if (im.instanceColor) im.instanceColor.needsUpdate = true;
    }
  }

  public getDrawCallCount(): number {
    let calls = 0;
    for (const batch of this.classBatches.values()) {
      if (batch.bodyPaintShadowInst.count > 0 && batch.bodyPaintShadowInst.visible) calls++;
      if (batch.bodyPaintInst.count > 0 && batch.bodyPaintInst.visible) calls++;
      if (batch.trimInst.count > 0 && batch.trimInst.visible) calls++;
      if (batch.glassInst.count > 0 && batch.glassInst.visible) calls++;
      if (batch.chromeInst.count > 0 && batch.chromeInst.visible) calls++;
      if (batch.lensCoverInst.count > 0 && batch.lensCoverInst.visible) calls++;
      for (let ei = 0; ei < batch.extraInsts.length; ei++) {
        if (batch.extraInsts[ei].count > 0 && batch.extraInsts[ei].visible) calls++;
        const sExtra = batch.extraShadowInsts[ei];
        if (sExtra && sExtra.count > 0 && sExtra.visible) calls++;
      }
    }
    if (this.tireShadowInst.count > 0 && this.tireShadowInst.visible) calls++;
    if (this.tireInst.count > 0 && this.tireInst.visible) calls++;
    for (let i = 0; i < this.rimInsts.length; i++) {
      const rimIm = this.rimInsts[i];
      if (rimIm.count > 0 && rimIm.visible) calls++;
    }
    if (this.farHubInst.count > 0 && this.farHubInst.visible) calls++;
    if (this.rotorInst.count > 0 && this.rotorInst.visible) calls++;
    if (this.caliperInst.count > 0 && this.caliperInst.visible) calls++;
    if (this.contactShadowInst.count > 0 && this.contactShadowInst.visible) calls++;
    if (this.passengerProxyInst.count > 0 && this.passengerProxyInst.visible) calls++;
    if (this.commercialProxyInst.count > 0 && this.commercialProxyInst.visible) calls++;
    calls += this.lightsFX.getDrawCallCount();
    return calls;
  }

  public refreshClassFromSpec(
    classId: NPCVehicleClassId,
    extraParts?: Array<{ geometry: THREE.BufferGeometry; material: THREE.Material; castShadow?: boolean }>
  ): void {
    const spec = this.models[classId];
    const batch = this.classBatches.get(classId);
    if (!spec || !batch) return;

    batch.bodyPaintShadowInst.geometry = spec.bodyPaintGeo;
    batch.bodyPaintInst.geometry = spec.bodyPaintGeo;
    batch.trimInst.geometry = spec.trimMatGeo;
    batch.glassInst.geometry = spec.glassGeo;
    batch.chromeInst.geometry = spec.chromeGeo;
    batch.lensCoverInst.geometry = spec.lensCoverGeo;

    batch.hasTrimGeo = hasRenderableGeometry(spec.trimMatGeo);
    batch.hasGlassGeo = hasRenderableGeometry(spec.glassGeo);
    batch.hasChromeGeo = hasRenderableGeometry(spec.chromeGeo);
    batch.hasLensGeo = hasRenderableGeometry(spec.lensCoverGeo);

    for (const oldExtra of batch.extraInsts) {
      oldExtra.removeFromParent();
      oldExtra.geometry.dispose();
    }
    for (const oldShadowExtra of batch.extraShadowInsts) {
      if (oldShadowExtra) {
        oldShadowExtra.removeFromParent();
        oldShadowExtra.dispose();
      }
    }
    batch.extraInsts = [];
    batch.extraShadowInsts = [];
    batch.extraShadowCounts = [];
    if (extraParts) {
      for (const ep of extraParts) {
        if (!hasRenderableGeometry(ep.geometry)) continue;
        normalizeMaterialTextureSpaces(ep.material);
        const im = this.createInstMesh(ep.geometry, ep.material, this.perClassCapacity, {
          castShadow: false,
          receiveShadow: true,
        });
        batch.extraInsts.push(im);
        const wantsShadow = ep.castShadow !== false;
        const sim = wantsShadow
          ? this.createInstMesh(ep.geometry, ep.material, this.perClassCapacity, {
              castShadow: true,
              receiveShadow: true,
            })
          : null;
        batch.extraShadowInsts.push(sim);
        batch.extraShadowCounts.push(0);
      }
    }
  }

  public dispose(): void {
    this.container.removeFromParent();
    for (const batch of this.classBatches.values()) {
      batch.bodyPaintShadowInst.dispose();
      batch.bodyPaintInst.dispose();
      batch.trimInst.dispose();
      batch.glassInst.dispose();
      batch.chromeInst.dispose();
      batch.lensCoverInst.dispose();
      for (const ex of batch.extraInsts) ex.dispose();
      for (const sex of batch.extraShadowInsts) sex?.dispose();
    }
    this.classBatches.clear();
    this.suspensionStates.clear();

    this.tireShadowInst.dispose();
    this.tireInst.dispose();
    for (let i = 0; i < this.rimInsts.length; i++) {
      this.rimInsts[i].dispose();
    }
    this.rimInsts.length = 0;
    this.farHubInst.dispose();
    this.rotorInst.dispose();
    this.caliperInst.dispose();
    this.contactShadowInst.dispose();
    this.passengerProxyInst.dispose();
    this.commercialProxyInst.dispose();

    this.sharedTireGeo.dispose();
    this.sharedRotorGeo.dispose();
    this.sharedCaliperGeo.dispose();
    this.farHubGeo.dispose();
    for (const geo of this.rimGeos.values()) {
      geo.dispose();
    }
    this.rimGeos.clear();
    this.contactShadowGeo.dispose();
    this.passengerProxyGeo.dispose();
    this.commercialProxyGeo.dispose();
    this.proxyMat.dispose();

    this.lightsFX.dispose();
  }
}
