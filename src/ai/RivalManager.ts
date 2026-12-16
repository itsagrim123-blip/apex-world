import * as THREE from 'three';
import type { RivalTelemetry } from '../types/sim';
import { ROAD_HALF_WIDTH, RoadSpline, type RoadSample } from '../world/RoadSpline';
import {
  createVehicleContactShadowGroup,
  type VehicleContactShadowHandle,
} from '../engine/materials/ContactShadowSystem';

export interface TrafficObstacleInput {
  s: number;
  laneD: number;
  speedMs: number;
  direction: 1 | -1;
}

export interface RivalUpdateInput {
  dt: number;
  simTimeSec: number;
  playerS: number;
  playerPos: THREE.Vector3;
  playerVel: THREE.Vector3;
  playerForward: THREE.Vector3;
  playerRight: THREE.Vector3;
  playerSpeedMs: number;
  spline: RoadSpline;
  traffic?: ReadonlyArray<TrafficObstacleInput>;
  isCountdown?: boolean;
  rubberBanding?: boolean;
  nightFactor?: number;
  isRaining?: boolean;
  inTunnel?: boolean;
}

export interface RivalStepResult {
  rivals: RivalTelemetry[];
  slipstreamStrength: number; // 0..1
  collisionImpulse: number;
  collisionOffset: THREE.Vector3;
  collisionVelDelta: THREE.Vector3;
  collidedRivalId: number | null;
}

export interface RivalRawState {
  id: number;
  name: string;
  color: string;
  splineS: number;
  speedMs: number;
  laneD: number;
  finished: boolean;
  finishTimeSec: number | null;
}

interface RivalProfile {
  id: number;
  name: string;
  color: string;
  finish: 'metallic' | 'matte';
  baseSkill: number;
  topSpeedMs: number;
  accelForce: number;
  preferredLane: number;
  gridOffsetS: number;
  gridLaneD: number;
}

interface RivalFlameHandle {
  mesh: THREE.Mesh;
  material: THREE.ShaderMaterial;
}

interface RivalCarInternal {
  profile: RivalProfile;
  s: number;
  laneD: number;
  targetLaneD: number;
  latVel: number;
  speedMs: number;
  brakeAmount: number;
  throttleAmount: number;
  boostAmount: number;
  pitchRad: number;
  rollRad: number;
  steerAngleRad: number;
  wheelSpinAngle: number;
  finished: boolean;
  finishTimeSec: number | null;
  knockLatOffset: number;
  knockLatVel: number;
  knockTimer: number;
  laneHoldTimer: number;
  worldPos: THREE.Vector3;
  forwardDir: THREE.Vector3;
  rightDir: THREE.Vector3;
  root: THREE.Group;
  chassisGroup: THREE.Group;
  frontSteerGroups: [THREE.Group, THREE.Group];
  wheelSpinGroups: [THREE.Group, THREE.Group, THREE.Group, THREE.Group];
  bodyMat: THREE.MeshPhysicalMaterial;
  headMat: THREE.MeshBasicMaterial;
  tailMat: THREE.MeshBasicMaterial;
  brakeMat: THREE.MeshBasicMaterial;
  flames: RivalFlameHandle[];
  shadow: VehicleContactShadowHandle;
}

interface SparkParticle {
  active: boolean;
  pos: THREE.Vector3;
  vel: THREE.Vector3;
  age: number;
  life: number;
}

interface SharedRivalGeometrySet {
  bodyGeo: THREE.BufferGeometry;
  canopyGeo: THREE.BufferGeometry;
  splitterGeo: THREE.BufferGeometry;
  skirtGeo: THREE.BufferGeometry;
  diffuserGeo: THREE.BufferGeometry;
  finGeo: THREE.BufferGeometry;
  pylonGeo: THREE.BufferGeometry;
  wingBladeGeo: THREE.BufferGeometry;
  endplateGeo: THREE.BufferGeometry;
  intakeScoopGeo: THREE.BufferGeometry;
  mirrorGeo: THREE.BufferGeometry;
  tireGeo: THREE.BufferGeometry;
  rimGeo: THREE.BufferGeometry;
  spokeGeo: THREE.BufferGeometry;
  rotorGeo: THREE.BufferGeometry;
  headlightGeo: THREE.BufferGeometry;
  drlGeo: THREE.BufferGeometry;
  taillightBarGeo: THREE.BufferGeometry;
  taillightPodGeo: THREE.BufferGeometry;
  exhaustTipGeo: THREE.BufferGeometry;
  flameGeo: THREE.BufferGeometry;
  glassMat: THREE.MeshPhysicalMaterial;
  carbonMat: THREE.MeshStandardMaterial;
  tireMat: THREE.MeshStandardMaterial;
  rimMat: THREE.MeshStandardMaterial;
  rotorMat: THREE.MeshStandardMaterial;
  titaniumMat: THREE.MeshStandardMaterial;
}

const RIVAL_PROFILES: ReadonlyArray<RivalProfile> = [
  {
    id: 0,
    name: 'K. Takahashi',
    color: '#00e5ff',
    finish: 'metallic',
    baseSkill: 1.045,
    topSpeedMs: 90.0,
    accelForce: 15.2,
    preferredLane: 2.1,
    gridOffsetS: 26,
    gridLaneD: 2.0,
  },
  {
    id: 1,
    name: 'M. Rossi',
    color: '#f59e0b',
    finish: 'metallic',
    baseSkill: 1.005,
    topSpeedMs: 87.5,
    accelForce: 14.5,
    preferredLane: -2.1,
    gridOffsetS: 19,
    gridLaneD: -2.0,
  },
  {
    id: 2,
    name: 'S. Vance',
    color: '#a855f7',
    finish: 'matte',
    baseSkill: 0.968,
    topSpeedMs: 84.8,
    accelForce: 13.8,
    preferredLane: 5.0,
    gridOffsetS: 12,
    gridLaneD: 4.9,
  },
  {
    id: 3,
    name: 'E. Lindqvist',
    color: '#10b981',
    finish: 'matte',
    baseSkill: 0.935,
    topSpeedMs: 82.0,
    accelForce: 13.2,
    preferredLane: -5.0,
    gridOffsetS: 6,
    gridLaneD: -4.9,
  },
];

const HIGHWAY_LANES: ReadonlyArray<number> = [-5.0, -2.1, 2.1, 5.0];
const RIVAL_WHEEL_RADIUS = 0.35;

function buildRivalBodyGeometry(): THREE.BufferGeometry {
  // Side-profile wedge supercar silhouette: +X in shape becomes -Z forward after rotateY(-PI/2)
  // Shape X maps to local -Z: so shape x = -2.18 is rear (+2.18z), shape x = +2.22 is nose (-2.22z)
  const shape = new THREE.Shape();
  shape.moveTo(-2.18, 0.24);
  shape.lineTo(-2.16, 0.72);
  shape.lineTo(-1.45, 0.84);
  shape.lineTo(-0.62, 0.90);
  shape.lineTo(-0.18, 1.08);
  shape.lineTo(0.42, 1.09);
  shape.lineTo(1.06, 0.74);
  shape.lineTo(1.88, 0.56);
  shape.lineTo(2.22, 0.33);
  shape.lineTo(2.18, 0.16);
  shape.lineTo(-2.08, 0.16);
  shape.closePath();

  const geo = new THREE.ExtrudeGeometry(shape, {
    depth: 1.82,
    bevelEnabled: true,
    bevelThickness: 0.10,
    bevelSize: 0.08,
    bevelSegments: 3,
  });
  geo.translate(0, 0, -0.91);
  geo.rotateY(-Math.PI / 2);
  geo.computeVertexNormals();
  return geo;
}

function buildRivalCanopyGeometry(): THREE.BufferGeometry {
  const shape = new THREE.Shape();
  shape.moveTo(-0.78, 0.78);
  shape.lineTo(-0.34, 1.11);
  shape.lineTo(0.38, 1.12);
  shape.lineTo(0.98, 0.74);
  shape.lineTo(0.92, 0.68);
  shape.lineTo(-0.74, 0.68);
  shape.closePath();

  const geo = new THREE.ExtrudeGeometry(shape, {
    depth: 1.24,
    bevelEnabled: true,
    bevelThickness: 0.06,
    bevelSize: 0.04,
    bevelSegments: 2,
  });
  geo.translate(0, 0, -0.62);
  geo.rotateY(-Math.PI / 2);
  geo.computeVertexNormals();
  return geo;
}

function createSharedRivalGeometries(): SharedRivalGeometrySet {
  const tireGeo = new THREE.CylinderGeometry(RIVAL_WHEEL_RADIUS, RIVAL_WHEEL_RADIUS, 0.28, 20);
  tireGeo.rotateZ(Math.PI / 2);

  const rimGeo = new THREE.CylinderGeometry(0.24, 0.24, 0.29, 16);
  rimGeo.rotateZ(Math.PI / 2);

  const rotorGeo = new THREE.CylinderGeometry(0.18, 0.18, 0.04, 14);
  rotorGeo.rotateZ(Math.PI / 2);

  const exhaustTipGeo = new THREE.CylinderGeometry(0.052, 0.056, 0.14, 14, 1, true);
  exhaustTipGeo.rotateX(Math.PI / 2);

  const flameGeo = new THREE.ConeGeometry(0.062, 0.62, 10, 1, true);
  flameGeo.translate(0, 0.31, 0);
  flameGeo.rotateX(Math.PI / 2);

  return {
    bodyGeo: buildRivalBodyGeometry(),
    canopyGeo: buildRivalCanopyGeometry(),
    splitterGeo: new THREE.BoxGeometry(1.98, 0.036, 0.44),
    skirtGeo: new THREE.BoxGeometry(0.16, 0.08, 2.04),
    diffuserGeo: new THREE.BoxGeometry(1.66, 0.14, 0.34),
    finGeo: new THREE.BoxGeometry(0.024, 0.18, 0.40),
    pylonGeo: new THREE.BoxGeometry(0.036, 0.28, 0.18),
    wingBladeGeo: new THREE.BoxGeometry(1.94, 0.032, 0.28),
    endplateGeo: new THREE.BoxGeometry(0.026, 0.18, 0.36),
    intakeScoopGeo: new THREE.BoxGeometry(0.10, 0.24, 0.56),
    mirrorGeo: new THREE.BoxGeometry(0.15, 0.07, 0.11),
    tireGeo,
    rimGeo,
    spokeGeo: new THREE.BoxGeometry(0.30, 0.032, 0.44),
    rotorGeo,
    headlightGeo: new THREE.BoxGeometry(0.30, 0.065, 0.08),
    drlGeo: new THREE.BoxGeometry(0.32, 0.018, 0.05),
    taillightBarGeo: new THREE.BoxGeometry(1.74, 0.028, 0.05),
    taillightPodGeo: new THREE.BoxGeometry(0.32, 0.075, 0.05),
    exhaustTipGeo,
    flameGeo,
    glassMat: new THREE.MeshPhysicalMaterial({
      color: 0x09101d,
      metalness: 0.12,
      roughness: 0.05,
      clearcoat: 1.0,
      clearcoatRoughness: 0.03,
    }),
    carbonMat: new THREE.MeshStandardMaterial({
      color: 0x11141a,
      metalness: 0.32,
      roughness: 0.44,
    }),
    tireMat: new THREE.MeshStandardMaterial({
      color: 0x15171c,
      roughness: 0.82,
      metalness: 0.05,
    }),
    rimMat: new THREE.MeshStandardMaterial({
      color: 0xcbd5e1,
      metalness: 0.9,
      roughness: 0.2,
    }),
    rotorMat: new THREE.MeshStandardMaterial({
      color: 0x475569,
      metalness: 0.85,
      roughness: 0.3,
    }),
    titaniumMat: new THREE.MeshStandardMaterial({
      color: 0x94a3b8,
      metalness: 0.94,
      roughness: 0.2,
      side: THREE.DoubleSide,
    }),
  };
}

function createRivalFlameMaterial(): THREE.ShaderMaterial {
  return new THREE.ShaderMaterial({
    transparent: true,
    depthWrite: false,
    blending: THREE.AdditiveBlending,
    side: THREE.DoubleSide,
    uniforms: {
      uTime: { value: 0 },
      uIntensity: { value: 0 },
      uBoost: { value: 0 },
    },
    vertexShader: /* glsl */ `
      varying vec2 vUv;
      uniform float uTime;
      uniform float uIntensity;
      void main() {
        vUv = uv;
        vec3 p = position;
        float flutter = sin(uTime * 58.0 + p.z * 24.0) * 0.016 * uv.y;
        p.x += flutter;
        p.y += cos(uTime * 49.0 + p.z * 21.0) * 0.012 * uv.y;
        p.z *= (0.35 + 0.95 * uIntensity);
        gl_Position = projectionMatrix * modelViewMatrix * vec4(p, 1.0);
      }
    `,
    fragmentShader: /* glsl */ `
      varying vec2 vUv;
      uniform float uIntensity;
      uniform float uBoost;
      void main() {
        float core = pow(1.0 - vUv.y, 1.45);
        vec3 fireCol = mix(vec3(1.0, 0.32, 0.04), vec3(1.0, 0.86, 0.42), core);
        vec3 blueCol = mix(vec3(0.05, 0.58, 1.0), vec3(0.68, 0.96, 1.0), core);
        vec3 col = mix(fireCol, blueCol, uBoost) * (2.4 + uBoost * 1.5);
        float alpha = core * uIntensity * 0.92;
        gl_FragColor = vec4(col, alpha);
      }
    `,
  });
}

function buildRivalCarInstance(profile: RivalProfile, shared: SharedRivalGeometrySet): RivalCarInternal {
  const root = new THREE.Group();
  const chassisGroup = new THREE.Group();
  root.add(chassisGroup);

  const isMatte = profile.finish === 'matte';
  const bodyMat = new THREE.MeshPhysicalMaterial({
    color: new THREE.Color(profile.color),
    metalness: isMatte ? 0.34 : 0.72,
    roughness: isMatte ? 0.58 : 0.16,
    clearcoat: isMatte ? 0.14 : 1.0,
    clearcoatRoughness: isMatte ? 0.42 : 0.05,
    reflectivity: isMatte ? 0.35 : 0.95,
    envMapIntensity: isMatte ? 0.45 : 0.9,
  });

  const headMat = new THREE.MeshBasicMaterial({
    color: new THREE.Color(2.4, 2.7, 3.2),
    toneMapped: false,
  });
  const tailMat = new THREE.MeshBasicMaterial({
    color: new THREE.Color(1.8, 0.08, 0.08),
    toneMapped: false,
  });
  const brakeMat = new THREE.MeshBasicMaterial({
    color: new THREE.Color(1.8, 0.08, 0.08),
    toneMapped: false,
  });

  // Main sculpted fuselage
  const bodyMesh = new THREE.Mesh(shared.bodyGeo, bodyMat);
  bodyMesh.castShadow = true;
  bodyMesh.receiveShadow = true;
  chassisGroup.add(bodyMesh);

  // Tinted canopy glasshouse
  const canopyMesh = new THREE.Mesh(shared.canopyGeo, shared.glassMat);
  canopyMesh.castShadow = true;
  chassisGroup.add(canopyMesh);

  // Front splitter & rear diffuser
  const splitter = new THREE.Mesh(shared.splitterGeo, shared.carbonMat);
  splitter.position.set(0, 0.145, -2.10);
  splitter.castShadow = true;
  chassisGroup.add(splitter);

  const diffuser = new THREE.Mesh(shared.diffuserGeo, shared.carbonMat);
  diffuser.position.set(0, 0.21, 2.08);
  chassisGroup.add(diffuser);

  for (let f = -2; f <= 2; f++) {
    const fin = new THREE.Mesh(shared.finGeo, shared.carbonMat);
    fin.position.set(f * 0.28, 0.20, 2.11);
    chassisGroup.add(fin);
  }

  for (const s of [-1, 1]) {
    const skirt = new THREE.Mesh(shared.skirtGeo, shared.carbonMat);
    skirt.position.set(s * 0.94, 0.17, 0.0);
    chassisGroup.add(skirt);

    const scoop = new THREE.Mesh(shared.intakeScoopGeo, shared.carbonMat);
    scoop.position.set(s * 0.96, 0.50, 0.45);
    scoop.rotation.y = s * -0.1;
    chassisGroup.add(scoop);

    const mirror = new THREE.Mesh(shared.mirrorGeo, shared.carbonMat);
    mirror.position.set(s * 1.03, 0.78, -0.58);
    mirror.rotation.y = s * 0.18;
    chassisGroup.add(mirror);
  }

  // Swan-neck GT Rear Wing
  for (const s of [-1, 1]) {
    const pylon = new THREE.Mesh(shared.pylonGeo, shared.carbonMat);
    pylon.position.set(s * 0.44, 0.87, 1.96);
    pylon.rotation.x = 0.22;
    chassisGroup.add(pylon);

    const endplate = new THREE.Mesh(shared.endplateGeo, shared.carbonMat);
    endplate.position.set(s * 0.96, 0.98, 2.04);
    chassisGroup.add(endplate);
  }
  const wingBlade = new THREE.Mesh(shared.wingBladeGeo, shared.carbonMat);
  wingBlade.position.set(0, 1.01, 2.03);
  wingBlade.rotation.x = 0.08;
  wingBlade.castShadow = true;
  chassisGroup.add(wingBlade);

  // Glowing Headlights + DRL blades (-Z)
  for (const s of [-1, 1]) {
    const hl = new THREE.Mesh(shared.headlightGeo, headMat);
    hl.position.set(s * 0.67, 0.45, -2.07);
    hl.rotation.y = s * -0.22;
    chassisGroup.add(hl);

    const drl = new THREE.Mesh(shared.drlGeo, headMat);
    drl.position.set(s * 0.67, 0.41, -2.10);
    drl.rotation.y = s * -0.22;
    chassisGroup.add(drl);
  }

  // Crimson LED Taillights + Brake Light Pods (+Z)
  const tailBar = new THREE.Mesh(shared.taillightBarGeo, tailMat);
  tailBar.position.set(0, 0.66, 2.24);
  chassisGroup.add(tailBar);

  for (const s of [-1, 1]) {
    const pod = new THREE.Mesh(shared.taillightPodGeo, brakeMat);
    pod.position.set(s * 0.70, 0.66, 2.25);
    chassisGroup.add(pod);
  }

  // Quad Titanium Exhaust Tips & Dynamic Exhaust Flames (+Z)
  const flames: RivalFlameHandle[] = [];
  for (const ex of [-0.36, -0.22, 0.22, 0.36]) {
    const tip = new THREE.Mesh(shared.exhaustTipGeo, shared.titaniumMat);
    tip.position.set(ex, 0.36, 2.20);
    chassisGroup.add(tip);

    const flameMat = createRivalFlameMaterial();
    const flameMesh = new THREE.Mesh(shared.flameGeo, flameMat);
    flameMesh.position.set(ex, 0.36, 2.24);
    flameMesh.visible = false;
    chassisGroup.add(flameMesh);
    flames.push({ mesh: flameMesh, material: flameMat });
  }

  // Four Wheel Assemblies (resting cleanly on y = 0 road plane)
  const wheelCoords: Array<[number, number]> = [
    [-0.87, -1.36],
    [0.87, -1.36],
    [-0.89, 1.34],
    [0.89, 1.34],
  ];
  const steerGroups: THREE.Group[] = [];
  const spinGroups: THREE.Group[] = [];

  for (let i = 0; i < 4; i++) {
    const [wx, wz] = wheelCoords[i];
    const steerGroup = new THREE.Group();
    steerGroup.position.set(wx, RIVAL_WHEEL_RADIUS, wz);
    root.add(steerGroup);
    steerGroups.push(steerGroup);

    const spinGroup = new THREE.Group();
    steerGroup.add(spinGroup);
    spinGroups.push(spinGroup);

    const tire = new THREE.Mesh(shared.tireGeo, shared.tireMat);
    tire.castShadow = true;
    spinGroup.add(tire);

    const rim = new THREE.Mesh(shared.rimGeo, shared.rimMat);
    spinGroup.add(rim);

    const spokeA = new THREE.Mesh(shared.spokeGeo, shared.rimMat);
    const spokeB = new THREE.Mesh(shared.spokeGeo, shared.rimMat);
    spokeB.rotation.x = Math.PI / 2;
    spinGroup.add(spokeA, spokeB);

    const rotor = new THREE.Mesh(shared.rotorGeo, shared.rotorMat);
    spinGroup.add(rotor);
  }

  const shadow = createVehicleContactShadowGroup({
    width: 3.1,
    length: 5.55,
    opacity: 0.80,
    includeGroundBounce: true,
    includeBarrelGlows: false,
  });
  root.add(shadow.group);

  return {
    profile,
    s: 30 + profile.gridOffsetS,
    laneD: profile.gridLaneD,
    targetLaneD: profile.gridLaneD,
    latVel: 0,
    speedMs: 0,
    brakeAmount: 0,
    throttleAmount: 0,
    boostAmount: 0,
    pitchRad: 0,
    rollRad: 0,
    steerAngleRad: 0,
    wheelSpinAngle: 0,
    finished: false,
    finishTimeSec: null,
    knockLatOffset: 0,
    knockLatVel: 0,
    knockTimer: 0,
    laneHoldTimer: 0,
    worldPos: new THREE.Vector3(),
    forwardDir: new THREE.Vector3(0, 0, -1),
    rightDir: new THREE.Vector3(1, 0, 0),
    root,
    chassisGroup,
    frontSteerGroups: [steerGroups[0], steerGroups[1]],
    wheelSpinGroups: [spinGroups[0], spinGroups[1], spinGroups[2], spinGroups[3]],
    bodyMat,
    headMat,
    tailMat,
    brakeMat,
    flames,
    shadow,
  };
}

/**
 * Manages 4 procedural AI rival supercars with curvature lookahead braking,
 * smart civilian traffic overtaking, skill variance, fair rubber-banding,
 * slipstream drafting, physical collisions + sparks, and floating-origin shifts.
 */
export class RivalManager {
  public readonly container = new THREE.Group();
  private readonly shared: SharedRivalGeometrySet;
  private readonly rivals: RivalCarInternal[] = [];
  private readonly parentScene: THREE.Scene | null;

  // Lightweight additive spark pool for rival metal-to-metal contacts
  private readonly maxSparks = 72;
  private readonly sparks: SparkParticle[] = [];
  private readonly sparkGeo: THREE.BufferGeometry;
  private readonly sparkMat: THREE.PointsMaterial;
  private readonly sparkPoints: THREE.Points;
  private readonly sparkPosAttr: THREE.BufferAttribute;
  private sparkCursor = 0;

  // Reusable scratch objects (allocation-free hot loop)
  private readonly sampleCur: RoadSample = {
    s: 0,
    pos: new THREE.Vector3(),
    tangent: new THREE.Vector3(),
    right: new THREE.Vector3(),
    normal: new THREE.Vector3(),
    bank: 0,
    isBridge: false,
    isTunnel: false,
  };
  private readonly sampleAhead: RoadSample = {
    s: 0,
    pos: new THREE.Vector3(),
    tangent: new THREE.Vector3(),
    right: new THREE.Vector3(),
    normal: new THREE.Vector3(),
    bank: 0,
    isBridge: false,
    isTunnel: false,
  };
  private readonly sampleAheadNext: RoadSample = {
    s: 0,
    pos: new THREE.Vector3(),
    tangent: new THREE.Vector3(),
    right: new THREE.Vector3(),
    normal: new THREE.Vector3(),
    bank: 0,
    isBridge: false,
    isTunnel: false,
  };
  private readonly tmpMat4 = new THREE.Matrix4();
  private readonly tmpFwd = new THREE.Vector3();
  private readonly tmpRight = new THREE.Vector3();
  private readonly tmpUp = new THREE.Vector3();
  private readonly tmpNegFwd = new THREE.Vector3();
  private readonly tmpRel = new THREE.Vector3();
  private readonly tmpPlayerSphereA = new THREE.Vector3();
  private readonly tmpPlayerSphereB = new THREE.Vector3();
  private readonly tmpRivalSphereA = new THREE.Vector3();
  private readonly tmpRivalSphereB = new THREE.Vector3();
  private readonly tmpPushDir = new THREE.Vector3();
  private readonly tmpRivalVel = new THREE.Vector3();
  private readonly tmpRelVel = new THREE.Vector3();
  private readonly tmpContactPos = new THREE.Vector3();

  constructor(scene?: THREE.Scene) {
    this.parentScene = scene ?? null;
    this.shared = createSharedRivalGeometries();

    for (const profile of RIVAL_PROFILES) {
      const rival = buildRivalCarInstance(profile, this.shared);
      this.rivals.push(rival);
      this.container.add(rival.root);
    }

    // Spark particles
    const positions = new Float32Array(this.maxSparks * 3);
    for (let i = 0; i < this.maxSparks; i++) {
      positions[i * 3 + 1] = -9999;
      this.sparks.push({
        active: false,
        pos: new THREE.Vector3(0, -9999, 0),
        vel: new THREE.Vector3(),
        age: 0,
        life: 0.35,
      });
    }
    this.sparkGeo = new THREE.BufferGeometry();
    this.sparkPosAttr = new THREE.BufferAttribute(positions, 3);
    this.sparkGeo.setAttribute('position', this.sparkPosAttr);
    this.sparkMat = new THREE.PointsMaterial({
      color: 0xffb347,
      size: 0.24,
      transparent: true,
      opacity: 0.95,
      blending: THREE.AdditiveBlending,
      depthWrite: false,
    });
    this.sparkPoints = new THREE.Points(this.sparkGeo, this.sparkMat);
    this.sparkPoints.frustumCulled = false;
    this.container.add(this.sparkPoints);

    this.container.visible = false;
    if (this.parentScene) {
      this.parentScene.add(this.container);
    }
  }

  public setVisible(visible: boolean): void {
    this.container.visible = visible;
    if (!visible) {
      for (const r of this.rivals) {
        for (const f of r.flames) f.mesh.visible = false;
      }
    }
  }

  public resetGrid(startS: number, playerLaneD = 2.0, spline?: RoadSpline): void {
    if (spline) {
      spline.ensureAhead(startS + 160);
    }
    for (let i = 0; i < this.rivals.length; i++) {
      const r = this.rivals[i];
      r.s = startS + r.profile.gridOffsetS;
      // Avoid spawning right in player's longitudinal/lateral footprint if offset small
      const laneCandidate =
        Math.abs(r.profile.gridLaneD - playerLaneD) < 1.1 && r.profile.gridOffsetS < 10
          ? -r.profile.gridLaneD
          : r.profile.gridLaneD;
      r.laneD = laneCandidate;
      r.targetLaneD = laneCandidate;
      r.latVel = 0;
      r.speedMs = 0;
      r.brakeAmount = 0.25;
      r.throttleAmount = 0;
      r.boostAmount = 0;
      r.pitchRad = 0;
      r.rollRad = 0;
      r.steerAngleRad = 0;
      r.wheelSpinAngle = 0;
      r.finished = false;
      r.finishTimeSec = null;
      r.knockLatOffset = 0;
      r.knockLatVel = 0;
      r.knockTimer = 0;
      r.laneHoldTimer = 0.8 + i * 0.25;

      if (spline) {
        this.syncRivalTransform(r, spline, 0, 0);
      }
    }

    for (let i = 0; i < this.maxSparks; i++) {
      this.sparks[i].active = false;
      this.sparks[i].pos.set(0, -9999, 0);
      this.sparkPosAttr.setXYZ(i, 0, -9999, 0);
    }
    this.sparkPosAttr.needsUpdate = true;
  }

  public markFinishedIfCrossed(finishS: number, elapsedSec: number): void {
    for (const r of this.rivals) {
      if (!r.finished && r.s >= finishS) {
        r.finished = true;
        r.finishTimeSec = elapsedSec;
      }
    }
  }

  public getRawRivals(): ReadonlyArray<RivalRawState> {
    return this.rivals.map((r) => ({
      id: r.profile.id,
      name: r.profile.name,
      color: r.profile.color,
      splineS: r.s,
      speedMs: r.speedMs,
      laneD: r.laneD,
      finished: r.finished,
      finishTimeSec: r.finishTimeSec,
    }));
  }

  public shiftOrigin(offset: THREE.Vector3): void {
    for (const r of this.rivals) {
      r.worldPos.sub(offset);
      r.root.position.sub(offset);
    }
    for (let i = 0; i < this.maxSparks; i++) {
      if (this.sparks[i].active) {
        this.sparks[i].pos.sub(offset);
        this.sparkPosAttr.setXYZ(
          i,
          this.sparks[i].pos.x,
          this.sparks[i].pos.y,
          this.sparks[i].pos.z
        );
      }
    }
    this.sparkPosAttr.needsUpdate = true;
  }

  private emitSparks(pos: THREE.Vector3, baseVel: THREE.Vector3, count: number): void {
    for (let i = 0; i < count; i++) {
      const sp = this.sparks[this.sparkCursor];
      this.sparkCursor = (this.sparkCursor + 1) % this.maxSparks;
      sp.active = true;
      sp.age = 0;
      sp.life = 0.22 + Math.random() * 0.24;
      sp.pos.copy(pos).add(
        new THREE.Vector3(
          (Math.random() - 0.5) * 0.4,
          0.3 + Math.random() * 0.4,
          (Math.random() - 0.5) * 0.4
        )
      );
      sp.vel.set(
        baseVel.x * 0.45 + (Math.random() - 0.5) * 11,
        2.5 + Math.random() * 6.5,
        baseVel.z * 0.45 + (Math.random() - 0.5) * 11
      );
    }
  }

  private updateSparks(dt: number): void {
    let dirty = false;
    for (let i = 0; i < this.maxSparks; i++) {
      const sp = this.sparks[i];
      if (!sp.active) continue;
      dirty = true;
      sp.age += dt;
      if (sp.age >= sp.life) {
        sp.active = false;
        this.sparkPosAttr.setXYZ(i, 0, -9999, 0);
        continue;
      }
      sp.vel.y -= 16.0 * dt;
      sp.pos.addScaledVector(sp.vel, dt);
      this.sparkPosAttr.setXYZ(i, sp.pos.x, sp.pos.y, sp.pos.z);
    }
    if (dirty) {
      this.sparkPosAttr.needsUpdate = true;
    }
  }

  private computeCurvatureLookaheadSpeed(
    rival: RivalCarInternal,
    spline: RoadSpline
  ): { cornerLimitMs: number; immediateKappa: number } {
    const baseS = rival.s;
    const probeOffsets = [0, 25, 48, 72, 95];
    const maxAllowedS = spline.getMaxS() - 4;

    let minCornerLimitMs = rival.profile.topSpeedMs;
    let immediateKappa = 0;

    for (let i = 0; i < probeOffsets.length - 1; i++) {
      const sA = Math.min(maxAllowedS - 2, baseS + probeOffsets[i]);
      const sB = Math.min(maxAllowedS, baseS + probeOffsets[i + 1]);
      const ds = Math.max(4, sB - sA);

      spline.sampleAtS(sA, this.sampleAhead);
      spline.sampleAtS(sB, this.sampleAheadNext);

      const ax = this.sampleAhead.tangent.x;
      const az = this.sampleAhead.tangent.z;
      const bx = this.sampleAheadNext.tangent.x;
      const bz = this.sampleAheadNext.tangent.z;

      const dot = THREE.MathUtils.clamp(ax * bx + az * bz, -1, 1);
      const crossY = ax * bz - az * bx;
      const angle = Math.atan2(Math.abs(crossY), dot);
      const kappa = angle / ds;

      if (i === 0) {
        immediateKappa = crossY / ds;
      }

      if (kappa > 0.0012) {
        const aLatMax = 21.5 + rival.profile.baseSkill * 4.5;
        const vCorner = Math.sqrt(aLatMax / kappa);
        // Apply kinematic braking envelope over distance to the curve entry
        const distToBend = Math.max(0, probeOffsets[i] - 14);
        const comfortDecel = 17.5;
        const vEntry = Math.sqrt(vCorner * vCorner + 2 * comfortDecel * distToBend);
        minCornerLimitMs = Math.min(minCornerLimitMs, Math.max(29, vEntry));
      }
    }

    return { cornerLimitMs: minCornerLimitMs, immediateKappa };
  }

  private chooseTargetLane(
    rival: RivalCarInternal,
    rivalIdx: number,
    traffic: ReadonlyArray<TrafficObstacleInput>
  ): { laneD: number; blockingSpeedMs: number | null } {
    const safeMaxD = ROAD_HALF_WIDTH - 1.6;
    let bestLane = rival.targetLaneD;
    let bestScore = -Infinity;
    let currentLaneBlockingSpeed: number | null = null;

    // Evaluate blocking vehicle (traffic or slower rival) in current active lane
    for (let t = 0; t < traffic.length; t++) {
      const tr = traffic[t];
      const latDist = Math.abs(tr.laneD - rival.laneD);
      if (latDist > 1.85) continue;
      const ahead = tr.s - rival.s;
      if (tr.direction === 1 && ahead > 1.5 && ahead < 32) {
        const cap = Math.max(12, tr.speedMs * (ahead < 14 ? 0.78 : 0.94));
        currentLaneBlockingSpeed =
          currentLaneBlockingSpeed === null ? cap : Math.min(currentLaneBlockingSpeed, cap);
      } else if (tr.direction === -1 && ahead > 0 && ahead < 55) {
        currentLaneBlockingSpeed = 18;
      }
    }

    let rivalBlockingAhead = false;
    for (let j = 0; j < this.rivals.length; j++) {
      if (j === rivalIdx) continue;
      const other = this.rivals[j];
      const ahead = other.s - rival.s;
      if (ahead > 0.5 && ahead < 14 && Math.abs(other.laneD - rival.laneD) < 1.8) {
        rivalBlockingAhead = true;
        if (ahead < 6.8) {
          const cap = Math.max(15, other.speedMs * 0.95);
          currentLaneBlockingSpeed =
            currentLaneBlockingSpeed === null ? cap : Math.min(currentLaneBlockingSpeed, cap);
        }
      }
    }

    if (rival.laneHoldTimer > 0 && currentLaneBlockingSpeed === null && !rivalBlockingAhead) {
      return { laneD: rival.targetLaneD, blockingSpeedMs: null };
    }

    for (let l = 0; l < HIGHWAY_LANES.length; l++) {
      const candLane = THREE.MathUtils.clamp(HIGHWAY_LANES[l], -safeMaxD, safeMaxD);
      let score = 0;

      // Slight natural preference for forward right-hand lanes & rival's preferred racing line
      if (candLane > 0) score += 2.2;
      if (Math.abs(candLane - rival.profile.preferredLane) < 0.8) score += 1.5;
      // Hysteresis: favor staying in current lane to avoid weaving
      if (Math.abs(candLane - rival.targetLaneD) < 0.6) score += 2.6;

      // Penalize civilian traffic obstacles in candidate lane
      for (let t = 0; t < traffic.length; t++) {
        const tr = traffic[t];
        const latGap = Math.abs(tr.laneD - candLane);
        if (latGap > 2.1) continue;
        const ahead = tr.s - rival.s;

        if (tr.direction === -1) {
          // Oncoming car hazard
          if (ahead > -8 && ahead < 165) {
            const urgency = 1 - Math.max(0, ahead) / 165;
            score -= 60 + urgency * 120;
          }
        } else {
          // Same-direction civilian traffic
          if (ahead > -5 && ahead < 95) {
            const speedDiff = Math.max(0, rival.speedMs - tr.speedMs);
            const closeness = 1 - Math.max(0, ahead) / 95;
            score -= (14 + speedDiff * 0.75) * closeness;
            if (ahead > -2 && ahead < 22) {
              score -= 35;
            }
          }
        }
      }

      // Avoid crowding other AI rivals
      for (let j = 0; j < this.rivals.length; j++) {
        if (j === rivalIdx) continue;
        const other = this.rivals[j];
        const longDist = Math.abs(other.s - rival.s);
        const latGap = Math.abs(other.laneD - candLane);
        if (longDist < 16 && latGap < 2.2) {
          score -= (1 - longDist / 16) * 28;
        }
      }

      if (score > bestScore) {
        bestScore = score;
        bestLane = candLane;
      }
    }

    return { laneD: bestLane, blockingSpeedMs: currentLaneBlockingSpeed };
  }

  private syncRivalTransform(
    rival: RivalCarInternal,
    spline: RoadSpline,
    dt: number,
    simTimeSec: number
  ): void {
    spline.sampleAtS(rival.s, this.sampleCur);
    const effectiveLaneD = THREE.MathUtils.clamp(
      rival.laneD + rival.knockLatOffset,
      -(ROAD_HALF_WIDTH - 1.15),
      ROAD_HALF_WIDTH - 1.15
    );

    rival.worldPos.copy(this.sampleCur.pos).addScaledVector(this.sampleCur.right, effectiveLaneD);
    rival.root.position.copy(rival.worldPos);

    // Orient car with road frame + subtle lane-change yaw angle
    const yawAngle = THREE.MathUtils.clamp(
      Math.atan2(rival.latVel, Math.max(10, rival.speedMs)),
      -0.22,
      0.22
    );
    this.tmpFwd
      .copy(this.sampleCur.tangent)
      .addScaledVector(this.sampleCur.right, Math.sin(yawAngle))
      .normalize();
    this.tmpUp.copy(this.sampleCur.normal);
    this.tmpRight.crossVectors(this.tmpFwd, this.tmpUp).normalize();
    this.tmpUp.crossVectors(this.tmpRight, this.tmpFwd).normalize();
    this.tmpNegFwd.copy(this.tmpFwd).negate();

    rival.forwardDir.copy(this.tmpFwd);
    rival.rightDir.copy(this.tmpRight);

    this.tmpMat4.makeBasis(this.tmpRight, this.tmpUp, this.tmpNegFwd);
    rival.root.quaternion.setFromRotationMatrix(this.tmpMat4);

    // Chassis pitch/roll dynamics
    rival.chassisGroup.rotation.x = rival.pitchRad;
    rival.chassisGroup.rotation.z = rival.rollRad;

    // Spin & steer wheels
    if (dt > 0) {
      rival.wheelSpinAngle -= (rival.speedMs / RIVAL_WHEEL_RADIUS) * dt;
    }
    for (let w = 0; w < 4; w++) {
      rival.wheelSpinGroups[w].rotation.x = rival.wheelSpinAngle;
    }
    rival.frontSteerGroups[0].rotation.y = -rival.steerAngleRad;
    rival.frontSteerGroups[1].rotation.y = -rival.steerAngleRad;

    // Update exhaust flame shader
    const flameIntensity =
      rival.boostAmount > 0.15
        ? Math.max(rival.throttleAmount, 0.85)
        : rival.throttleAmount > 0.78
          ? (rival.throttleAmount - 0.78) * 3.8
          : 0;
    const flicker = 0.8 + 0.2 * Math.sin(simTimeSec * 46 + rival.profile.id * 2.1);

    for (let f = 0; f < rival.flames.length; f++) {
      const fl = rival.flames[f];
      if (flameIntensity > 0.05) {
        fl.mesh.visible = true;
        fl.material.uniforms.uTime.value = simTimeSec + rival.profile.id * 0.7;
        fl.material.uniforms.uIntensity.value = THREE.MathUtils.clamp(flameIntensity * flicker, 0, 1.3);
        fl.material.uniforms.uBoost.value = rival.boostAmount;
      } else {
        fl.mesh.visible = false;
      }
    }
  }

  public update(input: RivalUpdateInput): RivalStepResult {
    const {
      dt,
      simTimeSec,
      playerS,
      playerPos,
      playerVel,
      playerForward,
      playerRight,
      playerSpeedMs,
      spline,
      traffic = [],
      isCountdown = false,
      rubberBanding = true,
      nightFactor = 0,
      isRaining = false,
      inTunnel = false,
    } = input;

    const maxRivalS = Math.max(playerS + 140, ...this.rivals.map((r) => r.s + 140));
    spline.ensureAhead(maxRivalS);

    let slipstreamStrength = 0;
    let collisionImpulse = 0;
    let collidedRivalId: number | null = null;
    const collisionOffset = new THREE.Vector3();
    const collisionVelDelta = new THREE.Vector3();

    const lightsBright = nightFactor > 0.25 || isRaining || inTunnel;
    const headIntensity = lightsBright ? 3.8 : 2.1;

    for (let i = 0; i < this.rivals.length; i++) {
      const r = this.rivals[i];
      r.laneHoldTimer = Math.max(0, r.laneHoldTimer - dt);

      if (r.knockTimer > 0) {
        r.knockTimer = Math.max(0, r.knockTimer - dt);
        r.knockLatOffset += r.knockLatVel * dt;
        r.knockLatVel *= Math.exp(-5.0 * dt);
        r.knockLatOffset *= Math.exp(-3.2 * dt);
      } else {
        r.knockLatOffset = THREE.MathUtils.lerp(r.knockLatOffset, 0, 1 - Math.exp(-6.0 * dt));
      }

      if (isCountdown) {
        // Countdown grid pacing: hold grid slot if player is held stationary, or match rolling pace
        if (playerSpeedMs > 3.5) {
          const desiredS = playerS + r.profile.gridOffsetS;
          const paceSpeed = THREE.MathUtils.clamp(playerSpeedMs + (desiredS - r.s) * 1.4, 15, 42);
          r.speedMs = THREE.MathUtils.lerp(r.speedMs, paceSpeed, 1 - Math.exp(-5 * dt));
          r.s += r.speedMs * dt;
          r.throttleAmount = 0.55;
          r.brakeAmount = 0;
          r.boostAmount = 0;
        } else {
          // Standing launch rev pulses on starting grid
          r.speedMs = 0;
          const revWave = 0.5 + 0.5 * Math.sin(simTimeSec * 9.5 + i * 1.3);
          r.throttleAmount = revWave > 0.72 ? 0.92 : 0.3;
          r.brakeAmount = 0.65;
          r.boostAmount = 0;
        }
        r.pitchRad = THREE.MathUtils.lerp(r.pitchRad, r.throttleAmount * -0.012, 0.25);
        r.rollRad = THREE.MathUtils.lerp(r.rollRad, 0, 0.25);
        r.steerAngleRad = 0;
      } else {
        // 1. Dynamic curvature speed calculation ahead (s + 25m .. s + 95m)
        const { cornerLimitMs, immediateKappa } = this.computeCurvatureLookaheadSpeed(r, spline);

        // 2. Smart lane switching around civilian traffic & other rivals
        const { laneD: chosenLane, blockingSpeedMs } = this.chooseTargetLane(r, i, traffic);
        if (Math.abs(chosenLane - r.targetLaneD) > 0.4) {
          r.targetLaneD = chosenLane;
          r.laneHoldTimer = 1.15;
        }

        // Smooth lateral lane transition
        const laneErr = r.targetLaneD - r.laneD;
        const desiredLatVel = THREE.MathUtils.clamp(laneErr * 2.5, -3.5, 3.5);
        r.latVel = THREE.MathUtils.lerp(r.latVel, desiredLatVel, 1 - Math.exp(-6.5 * dt));
        r.laneD = THREE.MathUtils.clamp(
          r.laneD + r.latVel * dt,
          -(ROAD_HALF_WIDTH - 1.35),
          ROAD_HALF_WIDTH - 1.35
        );

        // 3. Skill variation + subtle pace oscillation + toggleable fair rubber-banding
        const paceOsc = 1 + Math.sin(simTimeSec * 0.34 + i * 1.85) * 0.025;
        let rbSpeedMult = 1.0;
        let rbAccelMult = 1.0;
        let rbBoost = 0;

        if (rubberBanding) {
          const gapToPlayerM = playerS - r.s;
          if (gapToPlayerM > 32) {
            const catchFactor = THREE.MathUtils.clamp((gapToPlayerM - 32) / 170, 0, 1);
            rbSpeedMult = 1 + catchFactor * 0.14;
            rbAccelMult = 1 + catchFactor * 0.28;
            rbBoost = catchFactor;
          } else if (gapToPlayerM < -78) {
            const easeFactor = THREE.MathUtils.clamp((-gapToPlayerM - 78) / 220, 0, 1);
            rbSpeedMult = 1 - easeFactor * 0.10;
            rbAccelMult = 1 - easeFactor * 0.15;
          }
        }

        // Rival drafting behind another rival ahead
        let rivalDraftBonus = 0;
        for (let j = 0; j < this.rivals.length; j++) {
          if (i === j) continue;
          const other = this.rivals[j];
          const ahead = other.s - r.s;
          if (ahead > 5 && ahead < 26 && Math.abs(other.laneD - r.laneD) < 1.85) {
            rivalDraftBonus = Math.max(rivalDraftBonus, 0.06 * (1 - ahead / 26));
          }
        }

        let targetSpeedMs =
          Math.min(cornerLimitMs, r.profile.topSpeedMs * paceOsc) *
          (rbSpeedMult + rivalDraftBonus);

        // Rain slight grip moderation
        if (isRaining) {
          targetSpeedMs *= 0.94;
        }
        if (blockingSpeedMs !== null) {
          targetSpeedMs = Math.min(targetSpeedMs, blockingSpeedMs);
        }

        // Longitudinal acceleration / braking dynamics
        const speedDelta = targetSpeedMs - r.speedMs;
        if (speedDelta >= 0) {
          const highSpeedDrag = Math.max(0.28, 1 - Math.pow(r.speedMs / 102, 1.5) * 0.65);
          const accel = r.profile.accelForce * rbAccelMult * highSpeedDrag;
          const dv = Math.min(speedDelta, accel * dt);
          r.speedMs += dv;
          r.throttleAmount = THREE.MathUtils.clamp(speedDelta / 8.0, 0.35, 1.0);
          r.brakeAmount = Math.max(0, r.brakeAmount - dt * 6);
        } else {
          const decelNeeded = -speedDelta;
          const maxBrakeDecel = 21.0;
          const decel = Math.min(decelNeeded, maxBrakeDecel * dt);
          r.speedMs = Math.max(10, r.speedMs - decel);
          r.throttleAmount = 0;
          r.brakeAmount = THREE.MathUtils.clamp(decelNeeded / 6.5, 0.15, 1.0);
        }

        r.boostAmount = THREE.MathUtils.lerp(
          r.boostAmount,
          rbBoost > 0.25 && r.throttleAmount > 0.7 ? rbBoost : rivalDraftBonus > 0.03 ? 0.5 : 0,
          1 - Math.exp(-5 * dt)
        );

        r.s += r.speedMs * dt;
        r.s = Math.max(spline.getMinS() + 4, Math.min(spline.getMaxS() - 4, r.s));

        // Chassis body pitch, roll & front wheel steering
        const targetPitch =
          r.brakeAmount > 0.1
            ? THREE.MathUtils.clamp(r.brakeAmount * 0.035, 0, 0.038)
            : THREE.MathUtils.clamp(-r.throttleAmount * 0.022, -0.028, 0);
        const latAccel = r.speedMs * r.speedMs * immediateKappa + r.latVel * 1.4;
        const targetRoll = THREE.MathUtils.clamp(latAccel * 0.0022, -0.045, 0.045);
        r.pitchRad = THREE.MathUtils.lerp(r.pitchRad, targetPitch, 1 - Math.exp(-10 * dt));
        r.rollRad = THREE.MathUtils.lerp(r.rollRad, targetRoll, 1 - Math.exp(-10 * dt));
        r.steerAngleRad = THREE.MathUtils.clamp(
          immediateKappa * 18 + (r.latVel / Math.max(12, r.speedMs)) * 0.85,
          -0.32,
          0.32
        );
      }

      // Apply headlight & crimson taillight / brake-light HDR glow
      r.headMat.color.setRGB(headIntensity, headIntensity * 1.08, headIntensity * 1.24);
      const isBraking = r.brakeAmount > 0.08;
      const tailGlow = isBraking ? 7.5 : lightsBright ? 2.1 : 1.35;
      r.tailMat.color.setRGB(tailGlow, isBraking ? 0.14 : 0.04, isBraking ? 0.1 : 0.04);
      const podGlow = isBraking ? 9.4 : lightsBright ? 1.9 : 1.15;
      r.brakeMat.color.setRGB(podGlow, isBraking ? 0.16 : 0.03, isBraking ? 0.1 : 0.03);

      r.shadow.updateContactShadowAndBounce({
        brake: r.brakeAmount,
        headlightsOn: lightsBright,
        nightFactor,
        wetness: isRaining ? 0.8 : 0.0,
        inTunnel,
      });

      this.syncRivalTransform(r, spline, dt, simTimeSec);

      // 4. Two-sphere oriented chassis collision vs player car
      this.tmpPlayerSphereA.copy(playerPos).addScaledVector(playerForward, -1.12);
      this.tmpPlayerSphereB.copy(playerPos).addScaledVector(playerForward, 1.12);
      this.tmpRivalSphereA.copy(r.worldPos).addScaledVector(r.forwardDir, -1.12);
      this.tmpRivalSphereB.copy(r.worldPos).addScaledVector(r.forwardDir, 1.12);

      const playerPairs = [this.tmpPlayerSphereA, this.tmpPlayerSphereB];
      const rivalPairs = [this.tmpRivalSphereA, this.tmpRivalSphereB];
      let bestDistSq = Infinity;
      let bestP: THREE.Vector3 = this.tmpPlayerSphereA;
      let bestR: THREE.Vector3 = this.tmpRivalSphereA;

      for (let pa = 0; pa < 2; pa++) {
        for (let rb = 0; rb < 2; rb++) {
          const pPt = playerPairs[pa];
          const rPt = rivalPairs[rb];
          if (Math.abs(pPt.y - rPt.y) > 1.55) continue;
          const dx = pPt.x - rPt.x;
          const dz = pPt.z - rPt.z;
          const dSq = dx * dx + dz * dz;
          if (dSq < bestDistSq) {
            bestDistSq = dSq;
            bestP = pPt;
            bestR = rPt;
          }
        }
      }

      const contactRadius = 2.08;
      if (bestDistSq < contactRadius * contactRadius) {
        const dist = Math.max(0.15, Math.sqrt(bestDistSq));
        this.tmpPushDir.set(bestP.x - bestR.x, 0, bestP.z - bestR.z).multiplyScalar(1 / dist);
        const overlap = contactRadius - dist;
        collisionOffset.addScaledVector(this.tmpPushDir, overlap);

        this.tmpRivalVel.copy(r.forwardDir).multiplyScalar(r.speedMs);
        this.tmpRelVel.copy(playerVel).sub(this.tmpRivalVel);
        const vn = this.tmpRelVel.dot(this.tmpPushDir);

        if (vn < 0) {
          const impulse = -vn * 0.78;
          collisionImpulse = Math.max(collisionImpulse, impulse);
          collisionVelDelta.addScaledVector(this.tmpPushDir, impulse * 0.95);
          collidedRivalId = r.profile.id;

          // Knock rival laterally & scrub minor speed
          const latPush = -this.tmpPushDir.dot(r.rightDir);
          r.knockLatVel += latPush * Math.min(8.5, impulse * 0.65);
          r.knockTimer = 0.55;
          r.speedMs = Math.max(12, r.speedMs * (1 - Math.min(0.18, impulse * 0.012)));

          // Emit sparks at impact seam
          this.tmpContactPos.copy(bestP).lerp(bestR, 0.5);
          this.emitSparks(this.tmpContactPos, this.tmpRivalVel, Math.min(18, 6 + Math.round(impulse)));
        }
      }

      // 5. Slipstream drafting check when player tucks within ~28m behind rival
      if (!isCountdown && playerSpeedMs > 20) {
        const aheadM = r.s - playerS;
        if (aheadM > 4.2 && aheadM < 28.0) {
          this.tmpRel.copy(playerPos).sub(r.worldPos);
          const latGap = Math.abs(this.tmpRel.dot(r.rightDir));
          if (latGap < 1.95) {
            const strength = (1 - (aheadM - 4.2) / 23.8) * (1 - latGap / 1.95);
            slipstreamStrength = Math.max(slipstreamStrength, strength);
          }
        }
      }
    }

    this.updateSparks(dt);

    const rivals = this.getRivalSnapshots(playerS, playerPos, playerForward, playerRight, playerSpeedMs);

    return {
      rivals,
      slipstreamStrength,
      collisionImpulse,
      collisionOffset,
      collisionVelDelta,
      collidedRivalId,
    };
  }

  public getRivalSnapshots(
    playerS: number,
    playerPos: THREE.Vector3,
    playerForward: THREE.Vector3,
    playerRight: THREE.Vector3,
    playerSpeedMs: number
  ): RivalTelemetry[] {
    // Compute overall rankings (1..5) including player
    type RankItem = { isPlayer: boolean; id: number; s: number; finished: boolean; finishTimeSec: number | null };
    const entries: RankItem[] = [
      { isPlayer: true, id: -1, s: playerS, finished: false, finishTimeSec: null },
      ...this.rivals.map((r) => ({
        isPlayer: false,
        id: r.profile.id,
        s: r.s,
        finished: r.finished,
        finishTimeSec: r.finishTimeSec,
      })),
    ];

    entries.sort((a, b) => {
      if (a.finished && b.finished) {
        return (a.finishTimeSec ?? 0) - (b.finishTimeSec ?? 0);
      }
      if (a.finished !== b.finished) return a.finished ? -1 : 1;
      return b.s - a.s;
    });

    const rankById = new Map<number, number>();
    for (let idx = 0; idx < entries.length; idx++) {
      if (!entries[idx].isPlayer) {
        rankById.set(entries[idx].id, idx + 1);
      }
    }

    return this.rivals.map((r) => {
      this.tmpRel.copy(r.worldPos).sub(playerPos);
      const localRight = this.tmpRel.dot(playerRight);
      const localFwd = this.tmpRel.dot(playerForward);
      const avgSpeed = Math.max(25, (playerSpeedMs + r.speedMs) * 0.5);
      const gapSeconds = (r.s - playerS) / avgSpeed;

      return {
        id: r.profile.id,
        name: r.profile.name,
        color: r.profile.color,
        splineS: r.s,
        speedKmh: Math.round(r.speedMs * 3.6),
        rank: rankById.get(r.profile.id) ?? 5,
        gapSeconds,
        lateralX: r.laneD,
        minimapX: THREE.MathUtils.clamp(localRight / 140, -1, 1),
        minimapY: THREE.MathUtils.clamp(localFwd / 220, -1, 1),
      };
    });
  }

  public dispose(): void {
    if (this.parentScene && this.container.parent === this.parentScene) {
      this.parentScene.remove(this.container);
    }

    this.shared.bodyGeo.dispose();
    this.shared.canopyGeo.dispose();
    this.shared.splitterGeo.dispose();
    this.shared.skirtGeo.dispose();
    this.shared.diffuserGeo.dispose();
    this.shared.finGeo.dispose();
    this.shared.pylonGeo.dispose();
    this.shared.wingBladeGeo.dispose();
    this.shared.endplateGeo.dispose();
    this.shared.intakeScoopGeo.dispose();
    this.shared.mirrorGeo.dispose();
    this.shared.tireGeo.dispose();
    this.shared.rimGeo.dispose();
    this.shared.spokeGeo.dispose();
    this.shared.rotorGeo.dispose();
    this.shared.headlightGeo.dispose();
    this.shared.drlGeo.dispose();
    this.shared.taillightBarGeo.dispose();
    this.shared.taillightPodGeo.dispose();
    this.shared.exhaustTipGeo.dispose();
    this.shared.flameGeo.dispose();

    this.shared.glassMat.dispose();
    this.shared.carbonMat.dispose();
    this.shared.tireMat.dispose();
    this.shared.rimMat.dispose();
    this.shared.rotorMat.dispose();
    this.shared.titaniumMat.dispose();

    for (const r of this.rivals) {
      r.bodyMat.dispose();
      r.headMat.dispose();
      r.tailMat.dispose();
      r.brakeMat.dispose();
      for (const fl of r.flames) {
        fl.material.dispose();
      }
      r.shadow.dispose();
    }

    this.sparkGeo.dispose();
    this.sparkMat.dispose();
  }
}
