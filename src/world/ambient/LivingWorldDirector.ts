import * as THREE from 'three';
import { WorldEnvironmentState } from '../WorldEnvironmentState';
import {
  COASTAL_OCEAN_Y,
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

const BIRD_CAP = 36;
const FLOCK_COUNT = 6;
const BIRDS_PER_FLOCK = BIRD_CAP / FLOCK_COUNT;

const FIREFLY_CAP = 96;
const BUTTERFLY_CAP = 72;
const TUMBLEWEED_CAP = 24;
const DEBRIS_CAP = 104;

interface ThermalFlock {
  centerAbsX: number;
  centerAbsZ: number;
  baseAlt: number;
  climbPhase: number;
  species: 'gull' | 'hawk' | 'crow' | 'harbor';
  activeCount: number;
}

interface BirdInstanceState {
  flockIdx: number;
  angle: number;
  angularSpeed: number;
  orbitRadius: number;
  altOffset: number;
  wingPhase: number;
  scale: number;
  rollSmooth: number;
}

interface InsectState {
  active: boolean;
  anchorAbsX: number;
  anchorAbsZ: number;
  groundY: number;
  absX: number;
  absY: number;
  absZ: number;
  hoverH: number;
  phase: number;
  speed: number;
  wanderRadius: number;
  scale: number;
  yaw: number;
  seed: number;
  resampleCounter: number;
}

interface TumbleweedState {
  active: boolean;
  absX: number;
  absY: number;
  absZ: number;
  vx: number;
  vy: number;
  vz: number;
  radius: number;
  quat: THREE.Quaternion;
  seed: number;
}

interface DebrisState {
  active: boolean;
  absX: number;
  absY: number;
  absZ: number;
  vx: number;
  vy: number;
  vz: number;
  rotPhase: number;
  rotSpeed: number;
  scale: number;
  seed: number;
  isSandWisp: boolean;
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

/**
 * Builds a sculpted soaring bird geometry (beak, streamlined body, fanned tail,
 * cambered inner wings, and swept outer wingtips) facing -Z.
 */
function buildSculptedSoaringBirdGeometry(): THREE.BufferGeometry {
  const positions = new Float32Array([
    // 0: beak tip, 1: head crest, 2: chest keel, 3: tail center, 4: tail L, 5: tail R
    0.0, 0.03, -0.52,
    0.0, 0.07, -0.26,
    0.0, -0.04, 0.04,
    0.0, 0.02, 0.48,
    -0.17, 0.03, 0.44,
    0.17, 0.03, 0.44,
    // 6: L shoulder, 7: L wrist, 8: L wingtip, 9: L trailing inner
    -0.14, 0.05, -0.14,
    -0.56, 0.11, -0.08,
    -1.08, 0.16, 0.18,
    -0.44, 0.03, 0.16,
    // 10: R shoulder, 11: R wrist, 12: R wingtip, 13: R trailing inner
    0.14, 0.05, -0.14,
    0.56, 0.11, -0.08,
    1.08, 0.16, 0.18,
    0.44, 0.03, 0.16,
  ]);

  // Subtle shading per vertex: lighter underbelly/inner wing, darker outer primary tips
  const colors = new Float32Array([
    0.85, 0.80, 0.68, // beak
    0.96, 0.96, 0.96, // head
    0.88, 0.88, 0.90, // chest
    0.82, 0.82, 0.84, // tail center
    0.76, 0.76, 0.78, // tail L
    0.76, 0.76, 0.78, // tail R
    0.98, 0.98, 0.98, // L shoulder
    0.92, 0.93, 0.95, // L wrist
    0.48, 0.50, 0.54, // L primary wingtip
    0.90, 0.90, 0.92, // L trailing
    0.98, 0.98, 0.98, // R shoulder
    0.92, 0.93, 0.95, // R wrist
    0.48, 0.50, 0.54, // R primary wingtip
    0.90, 0.90, 0.92, // R trailing
  ]);

  const indices = [
    // Head & torso
    0, 6, 1,
    0, 1, 10,
    1, 6, 2,
    1, 2, 10,
    2, 9, 3,
    2, 3, 13,
    // Fan tail
    3, 4, 9,
    3, 13, 5,
    // Left wing
    6, 7, 9,
    7, 8, 9,
    // Right wing
    10, 13, 11,
    11, 13, 12,
  ];

  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.BufferAttribute(positions, 3));
  geo.setAttribute('color', new THREE.BufferAttribute(colors, 3));
  geo.setIndex(indices);
  geo.computeVertexNormals();
  return geo;
}

/**
 * Builds a 4-wing sculpted butterfly hinged along x = 0 so shader wing-folding pivots cleanly.
 */
function buildButterflyGeometry(): THREE.BufferGeometry {
  const positions = new Float32Array([
    // Body spine (0: head, 1: tail)
    0.0, 0.01, -0.055,
    0.0, 0.0, 0.055,
    // Left forewing (2: front outer tip, 3: mid outer)
    -0.095, 0.025, -0.065,
    -0.085, 0.015, 0.015,
    // Left hindwing (4: rear outer)
    -0.065, 0.01, 0.072,
    // Right forewing (5: front outer tip, 6: mid outer)
    0.095, 0.025, -0.065,
    0.085, 0.015, 0.015,
    // Right hindwing (7: rear outer)
    0.065, 0.01, 0.072,
  ]);

  const uvs = new Float32Array([
    0.0, 0.85,
    0.0, 0.15,
    1.0, 0.95,
    0.92, 0.52,
    0.78, 0.08,
    1.0, 0.95,
    0.92, 0.52,
    0.78, 0.08,
  ]);

  const indices = [
    // Left wings
    0, 2, 3,
    0, 3, 1,
    1, 3, 4,
    // Right wings
    0, 6, 5,
    0, 1, 6,
    1, 7, 6,
  ];

  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.BufferAttribute(positions, 3));
  geo.setAttribute('uv', new THREE.BufferAttribute(uvs, 2));
  geo.setIndex(indices);
  geo.computeVertexNormals();
  return geo;
}

/**
 * Builds a 3D tangled branch desert tumbleweed mesh using intersecting organic wavy hoops.
 */
function buildTumbleweedGeometry(): THREE.BufferGeometry {
  const parts: GeometryPart[] = [];
  const mat = new THREE.Matrix4();
  const quat = new THREE.Quaternion();
  const euler = new THREE.Euler();
  const pos = new THREE.Vector3();
  const scl = new THREE.Vector3(1, 1, 1);

  const ringCount = 9;
  for (let i = 0; i < ringCount; i++) {
    const r = 0.24 + (i % 3) * 0.11;
    const tube = 0.014 + (i % 2) * 0.005;
    const torus = new THREE.TorusGeometry(r, tube, 5, 14);
    const pAttr = torus.getAttribute('position');
    for (let v = 0; v < pAttr.count; v++) {
      const vx = pAttr.getX(v);
      const vy = pAttr.getY(v);
      const vz = pAttr.getZ(v);
      const wobble = 1.0 + 0.18 * Math.sin(vx * 11.0 + i * 2.1) * Math.cos(vy * 9.0 - i);
      pAttr.setXYZ(v, vx * wobble, vy * wobble, vz * (1.0 + 0.22 * Math.sin(i + vx * 7.0)));
    }
    torus.computeVertexNormals();

    euler.set(i * 0.67, i * 1.13, i * 0.49);
    quat.setFromEuler(euler);
    pos.set(
      (hash1D(i * 3.1) - 0.5) * 0.06,
      (hash1D(i * 5.7) - 0.5) * 0.06,
      (hash1D(i * 8.3) - 0.5) * 0.06
    );
    mat.compose(pos, quat, scl);
    const shade = 0.72 + hash1D(i * 9.9) * 0.28;
    parts.push({
      geo: torus,
      matrix: mat.clone(),
      color: new THREE.Color(0.62 * shade, 0.51 * shade, 0.35 * shade),
    });
  }

  // Inner dense thorny twig core
  const core = new THREE.IcosahedronGeometry(0.18, 1);
  parts.push({
    geo: core,
    color: 0x6b563a,
  });

  const merged = mergeGeometryParts(parts);
  for (const p of parts) {
    p.geo.dispose();
  }
  return merged;
}

function buildLeafWispTexture(): THREE.CanvasTexture {
  const size = 64;
  const canvas = document.createElement('canvas');
  canvas.width = size;
  canvas.height = size;
  const ctx = canvas.getContext('2d')!;
  ctx.clearRect(0, 0, size, size);

  ctx.save();
  ctx.translate(size * 0.5, size * 0.5);
  ctx.beginPath();
  ctx.moveTo(-25, 2);
  ctx.quadraticCurveTo(-6, -15, 25, -2);
  ctx.quadraticCurveTo(-4, 15, -25, 2);
  ctx.closePath();

  const grad = ctx.createRadialGradient(-2, 0, 2, 0, 0, 26);
  grad.addColorStop(0, 'rgba(255, 255, 255, 0.95)');
  grad.addColorStop(0.68, 'rgba(225, 225, 225, 0.76)');
  grad.addColorStop(1, 'rgba(180, 180, 180, 0.0)');
  ctx.fillStyle = grad;
  ctx.fill();
  ctx.restore();

  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.needsUpdate = true;
  return tex;
}

/**
 * Dynamic ecological micro-life director managing biome-reactive soaring thermal flocks,
 * nocturnal meadow/riverbank fireflies, daytime wildflower butterflies, desert tumbleweeds,
 * and wind-synchronized road debris in one draw-call-lean container.
 */
export class LivingWorldDirector {
  public readonly container = new THREE.Group();
  private readonly originSync = new OriginSync();

  // 1. Soaring Birds & Thermal Flocks
  private readonly flocks: ThermalFlock[] = [];
  private readonly birds: BirdInstanceState[] = [];
  private readonly birdGeo: THREE.BufferGeometry;
  private readonly birdPhaseAttr: THREE.InstancedBufferAttribute;
  private readonly birdMat: THREE.ShaderMaterial;
  private readonly birdInst: THREE.InstancedMesh;
  private activeBirdCount = 0;

  // 2. Nocturnal Fireflies
  private readonly fireflies: InsectState[] = [];
  private readonly fireflyGeo: THREE.PlaneGeometry;
  private readonly fireflyDataAttr: THREE.InstancedBufferAttribute;
  private readonly fireflyMat: THREE.ShaderMaterial;
  private readonly fireflyInst: THREE.InstancedMesh;
  private activeFireflyCount = 0;

  // 3. Daytime Butterflies
  private readonly butterflies: InsectState[] = [];
  private readonly butterflyGeo: THREE.BufferGeometry;
  private readonly butterflyPhaseAttr: THREE.InstancedBufferAttribute;
  private readonly butterflyMat: THREE.ShaderMaterial;
  private readonly butterflyInst: THREE.InstancedMesh;

  // 4. Wind-Swept Road Debris (Desert Tumbleweeds + Leaves/Sand Wisps)
  private readonly tumbleweeds: TumbleweedState[] = [];
  private readonly tumbleGeo: THREE.BufferGeometry;
  private readonly tumbleMat: THREE.MeshStandardMaterial;
  private readonly tumbleInst: THREE.InstancedMesh;
  private activeTumbleCount = 0;

  private readonly debris: DebrisState[] = [];
  private readonly debrisGeo: THREE.PlaneGeometry;
  private readonly debrisTex: THREE.CanvasTexture;
  private readonly debrisMat: THREE.MeshBasicMaterial;
  private readonly debrisInst: THREE.InstancedMesh;
  private activeDebrisCount = 0;

  // Pre-allocated zero-GC scratch objects
  private readonly tmpRoad = createEmptyRoadSample();
  private readonly tmpProx: RoadProximity;
  private readonly tmpTerrain = createEmptyTerrainSample();
  private readonly tmpBiome = createEmptyBiome();
  private readonly tmpMat4 = new THREE.Matrix4();
  private readonly tmpPos = new THREE.Vector3();
  private readonly tmpQuat = new THREE.Quaternion();
  private readonly tmpDeltaQuat = new THREE.Quaternion();
  private readonly tmpEuler = new THREE.Euler();
  private readonly tmpScale = new THREE.Vector3();
  private readonly tmpColor = new THREE.Color();
  private readonly tmpAxis = new THREE.Vector3();

  private frameIdx = 0;

  constructor() {
    this.container.name = 'LivingWorldDirector';
    this.tmpProx = createEmptyProximity(this.tmpRoad);

    // 1. Soaring Birds & Thermal Flocks
    this.birdGeo = buildSculptedSoaringBirdGeometry();
    this.birdPhaseAttr = new THREE.InstancedBufferAttribute(new Float32Array(BIRD_CAP), 1);
    this.birdPhaseAttr.setUsage(THREE.DynamicDrawUsage);
    this.birdGeo.setAttribute('aWingPhase', this.birdPhaseAttr);

    this.birdMat = new THREE.ShaderMaterial({
      side: THREE.DoubleSide,
      transparent: true,
      vertexColors: true,
      uniforms: {
        uTime: WorldEnvironmentState.uniforms.uTime,
        uNightFactor: WorldEnvironmentState.uniforms.uNightFactor,
        uSunColor: WorldEnvironmentState.uniforms.uSunColor,
        uSkyColor: WorldEnvironmentState.uniforms.uSkyHorizonColor,
        uFogColor: WorldEnvironmentState.uniforms.uFogColor,
        uFogDensity: WorldEnvironmentState.uniforms.uFogDensity,
      },
      vertexShader: /* glsl */ `
        attribute float aWingPhase;
        uniform float uTime;
        varying vec3 vColor;
        varying float vViewDist;

        void main() {
          #ifdef USE_INSTANCING_COLOR
            vColor = color * instanceColor;
          #else
            vColor = color;
          #endif

          vec3 p = position;
          float span = abs(p.x);
          if (span > 0.1) {
            float glideWave = sin(uTime * 0.42 + aWingPhase * 6.2831);
            float flapWeight = smoothstep(-0.15, 0.38, glideWave);
            float flapAngle = sin(uTime * 7.6 + aWingPhase * 11.7) * 0.36 * flapWeight + 0.05 * (1.0 - flapWeight);
            p.y += flapAngle * pow(span, 1.15);
            p.x *= 1.0 - abs(flapAngle) * 0.12;
          }

          vec4 mvPos = modelViewMatrix * instanceMatrix * vec4(p, 1.0);
          vViewDist = length(mvPos.xyz);
          gl_Position = projectionMatrix * mvPos;
        }
      `,
      fragmentShader: /* glsl */ `
        uniform float uNightFactor;
        uniform vec3 uSunColor;
        uniform vec3 uSkyColor;
        uniform vec3 uFogColor;
        uniform float uFogDensity;
        varying vec3 vColor;
        varying float vViewDist;

        void main() {
          float dayFade = 1.0 - smoothstep(0.60, 0.88, uNightFactor);
          float distAlpha = 1.0 - smoothstep(260.0, 480.0, vViewDist);
          float alpha = dayFade * distAlpha;
          if (alpha <= 0.02) discard;

          vec3 ambientDay = uSkyColor * 0.65 + uSunColor * 0.50;
          vec3 lit = vColor * mix(ambientDay, vec3(0.16, 0.18, 0.24), uNightFactor);
          float fogAmt = 1.0 - exp(-pow(vViewDist * uFogDensity, 2.0));
          lit = mix(lit, uFogColor, clamp(fogAmt * 0.72, 0.0, 1.0));
          gl_FragColor = vec4(lit, alpha);
        }
      `,
    });

    this.birdInst = new THREE.InstancedMesh(this.birdGeo, this.birdMat, BIRD_CAP);
    this.birdInst.frustumCulled = false;
    this.birdInst.setColorAt(0, new THREE.Color(1, 1, 1));
    this.container.add(this.birdInst);

    const wingPhases = this.birdPhaseAttr.array as Float32Array;
    for (let f = 0; f < FLOCK_COUNT; f++) {
      this.flocks.push({
        centerAbsX: 0,
        centerAbsZ: 99999,
        baseAlt: 26 + hash1D(f * 3.7) * 28,
        climbPhase: hash1D(f * 7.9) * Math.PI * 2,
        species: 'gull',
        activeCount: BIRDS_PER_FLOCK,
      });
    }
    for (let i = 0; i < BIRD_CAP; i++) {
      const fIdx = Math.floor(i / BIRDS_PER_FLOCK);
      const localIdx = i % BIRDS_PER_FLOCK;
      const phase = hash1D(i * 5.3 + 0.2);
      wingPhases[i] = phase;
      this.birds.push({
        flockIdx: fIdx,
        angle: (localIdx / BIRDS_PER_FLOCK) * Math.PI * 2 + hash1D(i * 2.1) * 0.45,
        angularSpeed: (0.26 + hash1D(i * 4.7) * 0.20) * (fIdx % 2 === 0 ? 1 : -1),
        orbitRadius: 14 + hash1D(i * 6.3) * 22,
        altOffset: (hash1D(i * 8.9) - 0.5) * 9.0,
        wingPhase: phase,
        scale: 0.72 + hash1D(i * 11.1) * 0.55,
        rollSmooth: 0,
      });
    }
    this.birdPhaseAttr.needsUpdate = true;

    // 2. Nocturnal Warm-Gold Pulsing Fireflies (view-space billboarded InstancedMesh)
    this.fireflyGeo = new THREE.PlaneGeometry(0.32, 0.32);
    this.fireflyDataAttr = new THREE.InstancedBufferAttribute(new Float32Array(FIREFLY_CAP * 4), 4);
    this.fireflyDataAttr.setUsage(THREE.DynamicDrawUsage);
    this.fireflyGeo.setAttribute('aFirefly', this.fireflyDataAttr);

    this.fireflyMat = new THREE.ShaderMaterial({
      transparent: true,
      depthWrite: false,
      blending: THREE.AdditiveBlending,
      uniforms: {
        uTime: WorldEnvironmentState.uniforms.uTime,
        uNightFactor: WorldEnvironmentState.uniforms.uNightFactor,
      },
      vertexShader: /* glsl */ `
        attribute vec4 aFirefly; // x=phase, y=freq, z=brightness, w=scale
        uniform float uTime;
        uniform float uNightFactor;
        varying vec2 vUv;
        varying float vPulse;

        void main() {
          vUv = uv;
          float wave = 0.5 + 0.5 * sin(uTime * aFirefly.y + aFirefly.x);
          float doubleBlink = pow(wave, 2.6) * (0.68 + 0.32 * sin(uTime * aFirefly.y * 2.0 + aFirefly.x));
          float nightMask = smoothstep(0.40, 0.56, uNightFactor);
          vPulse = doubleBlink * aFirefly.z * nightMask;

          vec4 mvCenter = modelViewMatrix * instanceMatrix * vec4(0.0, 0.0, 0.0, 1.0);
          float sz = aFirefly.w * (0.72 + 0.48 * doubleBlink);
          mvCenter.xy += position.xy * sz;
          gl_Position = projectionMatrix * mvCenter;
        }
      `,
      fragmentShader: /* glsl */ `
        varying vec2 vUv;
        varying float vPulse;

        void main() {
          float r = length(vUv - vec2(0.5)) * 2.0;
          if (r > 1.0 || vPulse < 0.01) discard;
          float core = exp(-r * r * 11.0);
          float halo = exp(-r * r * 3.2) * 0.55;
          vec3 col = mix(vec3(0.95, 0.72, 0.16), vec3(1.0, 0.94, 0.62), core);
          float alpha = (core + halo) * vPulse;
          gl_FragColor = vec4(col * alpha, alpha);
        }
      `,
    });

    this.fireflyInst = new THREE.InstancedMesh(this.fireflyGeo, this.fireflyMat, FIREFLY_CAP);
    this.fireflyInst.frustumCulled = false;
    this.fireflyInst.visible = false;
    this.container.add(this.fireflyInst);

    for (let i = 0; i < FIREFLY_CAP; i++) {
      this.fireflies.push(this.createInitialInsect(i, 1.7));
    }

    // 3. Daytime Wildflower Butterflies
    this.butterflyGeo = buildButterflyGeometry();
    this.butterflyPhaseAttr = new THREE.InstancedBufferAttribute(new Float32Array(BUTTERFLY_CAP), 1);
    this.butterflyPhaseAttr.setUsage(THREE.DynamicDrawUsage);
    this.butterflyGeo.setAttribute('aWingPhase', this.butterflyPhaseAttr);

    this.butterflyMat = new THREE.ShaderMaterial({
      side: THREE.DoubleSide,
      transparent: true,
      uniforms: {
        uTime: WorldEnvironmentState.uniforms.uTime,
        uNightFactor: WorldEnvironmentState.uniforms.uNightFactor,
        uSunColor: WorldEnvironmentState.uniforms.uSunColor,
      },
      vertexShader: /* glsl */ `
        attribute float aWingPhase;
        uniform float uTime;
        varying vec3 vColor;
        varying vec2 vUv;
        varying float vViewDist;

        void main() {
          vUv = uv;
          #ifdef USE_INSTANCING_COLOR
            vColor = instanceColor;
          #else
            vColor = vec3(1.0, 0.65, 0.15);
          #endif

          vec3 p = position;
          float wingSpan = abs(p.x);
          if (wingSpan > 0.005) {
            float flap = sin(uTime * 19.5 + aWingPhase * 6.2831);
            float theta = flap * 1.12;
            float sgn = sign(p.x);
            float r = wingSpan;
            p.x = sgn * cos(theta) * r;
            p.y += sin(theta) * r;
          }

          vec4 mvPos = modelViewMatrix * instanceMatrix * vec4(p, 1.0);
          vViewDist = length(mvPos.xyz);
          gl_Position = projectionMatrix * mvPos;
        }
      `,
      fragmentShader: /* glsl */ `
        uniform float uNightFactor;
        uniform vec3 uSunColor;
        varying vec3 vColor;
        varying vec2 vUv;
        varying float vViewDist;

        void main() {
          float dayMask = 1.0 - smoothstep(0.28, 0.37, uNightFactor);
          float distAlpha = 1.0 - smoothstep(55.0, 95.0, vViewDist);
          float alpha = dayMask * distAlpha;
          if (alpha <= 0.02) discard;

          float edgeDark = smoothstep(0.78, 0.98, vUv.x);
          vec3 wingCol = mix(vColor, vColor * 0.22, edgeDark * 0.72);
          vec3 lit = wingCol * (vec3(0.72) + uSunColor * 0.45);
          gl_FragColor = vec4(lit, alpha);
        }
      `,
    });

    this.butterflyInst = new THREE.InstancedMesh(this.butterflyGeo, this.butterflyMat, BUTTERFLY_CAP);
    this.butterflyInst.frustumCulled = false;
    this.butterflyInst.setColorAt(0, new THREE.Color(1, 0.7, 0.2));
    this.container.add(this.butterflyInst);

    const bflyPhases = this.butterflyPhaseAttr.array as Float32Array;
    for (let i = 0; i < BUTTERFLY_CAP; i++) {
      bflyPhases[i] = hash1D(i * 6.7 + 0.1);
      this.butterflies.push(this.createInitialInsect(i, 3.1));
    }
    this.butterflyPhaseAttr.needsUpdate = true;

    // 4A. Desert Tumbleweeds
    this.tumbleGeo = buildTumbleweedGeometry();
    this.tumbleMat = new THREE.MeshStandardMaterial({
      vertexColors: true,
      roughness: 0.92,
      metalness: 0.0,
    });
    this.tumbleInst = new THREE.InstancedMesh(this.tumbleGeo, this.tumbleMat, TUMBLEWEED_CAP);
    this.tumbleInst.frustumCulled = false;
    this.tumbleInst.castShadow = true;
    this.tumbleInst.receiveShadow = true;
    this.tumbleInst.visible = false;
    this.container.add(this.tumbleInst);

    for (let i = 0; i < TUMBLEWEED_CAP; i++) {
      this.tumbleweeds.push({
        active: false,
        absX: 0,
        absY: 0,
        absZ: 99999,
        vx: 0,
        vy: 0,
        vz: 0,
        radius: 0.36 + hash1D(i * 4.3) * 0.24,
        quat: new THREE.Quaternion(),
        seed: hash1D(i * 7.7),
      });
    }

    // 4B. Wind-Swept Leaves & Sand Wisps
    this.debrisGeo = new THREE.PlaneGeometry(0.11, 0.068);
    this.debrisTex = buildLeafWispTexture();
    this.debrisMat = new THREE.MeshBasicMaterial({
      color: 0xffffff,
      map: this.debrisTex,
      alphaTest: 0.12,
      transparent: true,
      opacity: 0.70,
      side: THREE.DoubleSide,
      depthWrite: false,
    });
    this.debrisInst = new THREE.InstancedMesh(this.debrisGeo, this.debrisMat, DEBRIS_CAP);
    this.debrisInst.frustumCulled = false;
    this.debrisInst.setColorAt(0, new THREE.Color(1, 1, 1));
    this.container.add(this.debrisInst);

    for (let i = 0; i < DEBRIS_CAP; i++) {
      this.debris.push({
        active: false,
        absX: 0,
        absY: 0,
        absZ: 99999,
        vx: 0,
        vy: 0,
        vz: 0,
        rotPhase: hash1D(i * 3.3) * Math.PI * 2,
        rotSpeed: 3.0 + hash1D(i * 5.1) * 5.5,
        scale: 0.7 + hash1D(i * 6.9) * 0.85,
        seed: hash1D(i * 8.1),
        isSandWisp: false,
      });
    }
  }

  private createInitialInsect(idx: number, salt: number): InsectState {
    return {
      active: false,
      anchorAbsX: 0,
      anchorAbsZ: 99999,
      groundY: 0,
      absX: 0,
      absY: 0,
      absZ: 99999,
      hoverH: 0.55 + hash1D(idx * salt) * 1.6,
      phase: hash1D(idx * salt * 2.1) * Math.PI * 2,
      speed: 0.7 + hash1D(idx * salt * 3.3) * 1.1,
      wanderRadius: 1.4 + hash1D(idx * salt * 4.7) * 2.6,
      scale: 0.78 + hash1D(idx * salt * 5.9) * 0.52,
      yaw: 0,
      seed: hash1D(idx * salt * 7.3),
      resampleCounter: idx % 4,
    };
  }

  public onOriginShift(offset: THREE.Vector3): void {
    this.originSync.recordOriginShift(offset);
    this.container.position.sub(offset);
  }

  public reset(): void {
    this.originSync.reset();
    this.container.position.set(0, 0, 0);
    for (let i = 0; i < this.flocks.length; i++) {
      this.flocks[i].centerAbsZ = 99999;
    }
    for (let i = 0; i < this.fireflies.length; i++) {
      this.fireflies[i].active = false;
      this.fireflies[i].absZ = 99999;
    }
    for (let i = 0; i < this.butterflies.length; i++) {
      this.butterflies[i].active = false;
      this.butterflies[i].absZ = 99999;
    }
    for (let i = 0; i < this.tumbleweeds.length; i++) {
      this.tumbleweeds[i].active = false;
      this.tumbleweeds[i].absZ = 99999;
    }
    for (let i = 0; i < this.debris.length; i++) {
      this.debris[i].active = false;
      this.debris[i].absZ = 99999;
    }
    this.activeBirdCount = 0;
    this.activeFireflyCount = 0;
    this.activeTumbleCount = 0;
    this.activeDebrisCount = 0;
    this.birdInst.count = 0;
    this.fireflyInst.count = 0;
    this.butterflyInst.count = 0;
    this.tumbleInst.count = 0;
    this.debrisInst.count = 0;
  }

  public getDebugStats(): { birds: number; fireflies: number; debris: number } {
    return {
      birds: this.activeBirdCount,
      fireflies: this.activeFireflyCount,
      debris: this.activeDebrisCount + this.activeTumbleCount,
    };
  }

  public update(
    dt: number,
    absCarPos: THREE.Vector3,
    worldOffset: THREE.Vector3,
    nightFactor: number,
    drawCapScale = 1.0
  ): void {
    this.container.position.set(0, 0, 0);
    this.frameIdx = (this.frameIdx + 1) & 1023;

    const safeDt = Math.min(0.05, Math.max(0.001, dt));
    const capScale = THREE.MathUtils.clamp(drawCapScale, 0.2, 1.0);
    const uEnv = WorldEnvironmentState.uniforms;
    const timeSec = uEnv.uTime.value;
    const windX = uEnv.uWindDirection.value.x;
    const windZ = uEnv.uWindDirection.value.y;
    const windSpeed = uEnv.uWindSpeed.value;
    const gustPhase = uEnv.uWindGustPhase.value;

    const carRoad = getRoadSampleAtZ(absCarPos.z, this.tmpRoad);
    const carBiome = getBiomeBlend(absCarPos.z, this.tmpBiome);
    const inTunnel = carRoad.isTunnel;

    this.updateThermalBirds(
      safeDt,
      timeSec,
      absCarPos,
      worldOffset,
      nightFactor,
      inTunnel,
      capScale
    );

    this.updateFireflies(
      safeDt,
      timeSec,
      absCarPos,
      worldOffset,
      nightFactor,
      inTunnel,
      capScale
    );

    this.updateButterflies(
      safeDt,
      timeSec,
      absCarPos,
      worldOffset,
      nightFactor,
      inTunnel,
      capScale
    );

    this.updateTumbleweeds(
      safeDt,
      timeSec,
      absCarPos,
      worldOffset,
      carBiome.desert,
      windX,
      windZ,
      windSpeed,
      inTunnel,
      capScale
    );

    this.updateWindDebris(
      safeDt,
      timeSec,
      gustPhase,
      absCarPos,
      worldOffset,
      carBiome,
      windX,
      windZ,
      windSpeed,
      inTunnel,
      capScale
    );
  }

  private updateThermalBirds(
    dt: number,
    timeSec: number,
    absCarPos: THREE.Vector3,
    worldOffset: THREE.Vector3,
    nightFactor: number,
    inTunnel: boolean,
    capScale: number
  ): void {
    if (nightFactor > 0.86 || inTunnel) {
      this.activeBirdCount = 0;
      this.birdInst.count = 0;
      this.birdInst.visible = false;
      return;
    }

    // Reposition thermal updraft centers ahead along highway corridor
    for (let f = 0; f < FLOCK_COUNT; f++) {
      const fl = this.flocks[f];
      const relZ = fl.centerAbsZ - absCarPos.z;
      if (relZ > 110 || relZ < -420) {
        const spawnAbsZ = absCarPos.z - (85 + hash1D(f * 7.1 + Math.floor(timeSec * 0.25) * 0.37) * 280);
        const sp = getRoadSampleAtZ(spawnAbsZ, this.tmpRoad);
        const b = getBiomeBlend(spawnAbsZ, this.tmpBiome);

        let lat = (hash1D(f * 13.7 + timeSec * 0.01) - 0.5) * 110;
        if (b.coastal > 0.25) {
          fl.species = 'gull';
          // Seagulls soar over coastal cliffs and ocean surf (+X side)
          lat = 18 + hash1D(f * 9.3 + timeSec * 0.02) * 62;
          fl.activeCount = BIRDS_PER_FLOCK;
          fl.baseAlt = 20 + hash1D(f * 4.1) * 24;
        } else if (b.alpine > 0.25) {
          fl.species = f % 2 === 0 ? 'hawk' : 'crow';
          lat = (hash1D(f * 6.9) < 0.5 ? -1 : 1) * (20 + hash1D(f * 5.1) * 65);
          fl.activeCount = BIRDS_PER_FLOCK;
          fl.baseAlt = 30 + hash1D(f * 4.1) * 30;
        } else if (b.desert > 0.25) {
          fl.species = 'hawk';
          lat = (hash1D(f * 8.3) - 0.5) * 115;
          fl.activeCount = Math.max(2, Math.floor(BIRDS_PER_FLOCK * 0.55));
          fl.baseAlt = 34 + hash1D(f * 4.1) * 28;
        } else {
          fl.species = 'harbor';
          lat = 22 + hash1D(f * 11.7) * 58;
          fl.activeCount = Math.max(2, Math.floor(BIRDS_PER_FLOCK * 0.5));
          fl.baseAlt = 28 + hash1D(f * 4.1) * 22;
        }

        fl.centerAbsX = sp.pos.x + sp.right.x * lat;
        fl.centerAbsZ = sp.pos.z + sp.right.z * lat;
      }
    }

    const maxBirds = Math.max(4, Math.floor(BIRD_CAP * capScale));
    let outIdx = 0;

    for (let i = 0; i < BIRD_CAP && outIdx < maxBirds; i++) {
      const bird = this.birds[i];
      const fl = this.flocks[bird.flockIdx];
      const localSlot = i % BIRDS_PER_FLOCK;
      if (localSlot >= fl.activeCount) continue;

      bird.angle += bird.angularSpeed * dt;
      const thermalWave = Math.sin(timeSec * 0.42 + fl.climbPhase + bird.wingPhase * 2.1);
      const climbVel = Math.cos(timeSec * 0.42 + fl.climbPhase + bird.wingPhase * 2.1) * 0.42;

      const bx = fl.centerAbsX + Math.cos(bird.angle) * bird.orbitRadius;
      const bz = fl.centerAbsZ + Math.sin(bird.angle) * bird.orbitRadius;
      const sp = getRoadSampleAtZ(bz, this.tmpRoad);
      const minSafeY = Math.max(sp.pos.y + 14.0, COASTAL_OCEAN_Y + 9.0);
      const by = minSafeY + fl.baseAlt + bird.altOffset + thermalWave * 6.5;

      // Tangent heading around circular thermal orbit
      const vx = -Math.sin(bird.angle) * bird.angularSpeed;
      const vz = Math.cos(bird.angle) * bird.angularSpeed;
      const heading = Math.atan2(-vx, -vz);
      const targetRoll = -bird.angularSpeed * 0.65;
      bird.rollSmooth = THREE.MathUtils.lerp(bird.rollSmooth, targetRoll, Math.min(1, dt * 5.0));
      const pitch = THREE.MathUtils.clamp(climbVel * 0.24, -0.18, 0.22);

      this.tmpPos.set(bx - worldOffset.x, by - worldOffset.y, bz - worldOffset.z);
      this.tmpEuler.set(pitch, heading, bird.rollSmooth, 'YXZ');
      this.tmpQuat.setFromEuler(this.tmpEuler);
      this.tmpScale.setScalar(bird.scale);
      this.tmpMat4.compose(this.tmpPos, this.tmpQuat, this.tmpScale);
      this.birdInst.setMatrixAt(outIdx, this.tmpMat4);

      if (fl.species === 'gull' || fl.species === 'harbor') {
        this.tmpColor.setHex(i % 3 === 0 ? 0xe8edf5 : 0xf7f9fc);
      } else if (fl.species === 'hawk') {
        this.tmpColor.setHex(i % 2 === 0 ? 0x5c3d28 : 0x4b3322);
      } else {
        this.tmpColor.setHex(0x232730);
      }
      this.birdInst.setColorAt(outIdx, this.tmpColor);
      outIdx++;
    }

    this.activeBirdCount = outIdx;
    this.birdInst.count = outIdx;
    this.birdInst.visible = outIdx > 0;
    if (outIdx > 0) {
      this.birdInst.instanceMatrix.needsUpdate = true;
      if (this.birdInst.instanceColor) this.birdInst.instanceColor.needsUpdate = true;
    }
  }

  private trySpawnMeadowOrRiverbankAnchor(
    ins: InsectState,
    idx: number,
    absCarPos: THREE.Vector3,
    timeSec: number,
    requireWildflowerZone: boolean
  ): boolean {
    for (let attempt = 0; attempt < 4; attempt++) {
      const rA = hash1D(idx * 17.3 + attempt * 31.7 + Math.floor(timeSec * 0.5) * 0.13);
      const rB = hash1D(idx * 29.1 + attempt * 19.3 + 0.7);
      const rC = hash1D(idx * 41.7 + attempt * 11.9 + 0.3);

      const spawnAbsZ = absCarPos.z - (-18 + rA * 112);
      const sp = getRoadSampleAtZ(spawnAbsZ, this.tmpRoad);
      if (sp.isTunnel || sp.isBridge) continue;

      const b = getBiomeBlend(spawnAbsZ, this.tmpBiome);
      if (requireWildflowerZone && b.desert > 0.65) continue;

      // Coastal has ocean on +X right side; keep meadows inland (-X) unless Cove / high ground
      const side = b.coastal > 0.35 && rC > 0.18 ? -1 : rC < 0.5 ? -1 : 1;
      const distOut = 2.4 + Math.pow(rB, 1.35) * 26.0;
      const lat = side * (sp.halfAsphaltWidth + sp.shoulderWidth + distOut);
      const candX = sp.pos.x + sp.right.x * lat;
      const candZ = sp.pos.z + sp.right.z * lat;

      const terr = getTerrainHeight(candX, candZ, this.tmpTerrain);
      if (terr.onRoad || terr.outsideAsphaltDist < 2.0) continue;
      if (terr.isBridge || terr.isTunnel) continue;
      if (terr.height <= COASTAL_OCEAN_Y + 1.4) continue;
      if (terr.slope > 0.5) continue;
      if (requireWildflowerZone && terr.moisture < 0.28) continue;
      if (!requireWildflowerZone && terr.moisture < 0.22) continue;

      ins.active = true;
      ins.anchorAbsX = candX;
      ins.anchorAbsZ = candZ;
      ins.groundY = terr.height;
      ins.absX = candX;
      ins.absZ = candZ;
      ins.absY = terr.height + ins.hoverH;
      return true;
    }
    return false;
  }

  private updateFireflies(
    dt: number,
    timeSec: number,
    absCarPos: THREE.Vector3,
    worldOffset: THREE.Vector3,
    nightFactor: number,
    inTunnel: boolean,
    capScale: number
  ): void {
    if (nightFactor <= 0.4 || inTunnel) {
      this.activeFireflyCount = 0;
      this.fireflyInst.count = 0;
      this.fireflyInst.visible = false;
      return;
    }

    const cap = Math.max(8, Math.floor(FIREFLY_CAP * capScale));
    const dataArr = this.fireflyDataAttr.array as Float32Array;
    let outIdx = 0;

    for (let i = 0; i < cap; i++) {
      const ff = this.fireflies[i];
      const dz = ff.absZ - absCarPos.z;
      const dx = ff.absX - absCarPos.x;

      if (!ff.active || dz > 36 || dz < -125 || dx * dx + dz * dz > 140 * 140) {
        if (!this.trySpawnMeadowOrRiverbankAnchor(ff, i, absCarPos, timeSec, false)) {
          ff.active = false;
          continue;
        }
      }

      // Gentle meadow/riverbank drift orbit around validated terrain anchor
      ff.phase += ff.speed * dt;
      const targetX = ff.anchorAbsX + Math.sin(ff.phase * 0.72 + ff.seed * 6.2) * ff.wanderRadius;
      const targetZ = ff.anchorAbsZ + Math.cos(ff.phase * 0.58 + ff.seed * 9.1) * ff.wanderRadius;
      ff.absX = THREE.MathUtils.lerp(ff.absX, targetX, Math.min(1, dt * 1.8));
      ff.absZ = THREE.MathUtils.lerp(ff.absZ, targetZ, Math.min(1, dt * 1.8));

      // Keep strictly off asphalt and smoothly glued above local terrain height
      const prox = getRoadSignedDistance(ff.absX, ff.absZ, this.tmpProx);
      if (prox.outsideAsphaltDist < 1.8 || prox.roadSample.isBridge || prox.roadSample.isTunnel) {
        ff.active = false;
        continue;
      }

      if ((i + this.frameIdx) % 4 === 0) {
        const terr = getTerrainHeight(ff.absX, ff.absZ, this.tmpTerrain);
        if (terr.onRoad || terr.height <= COASTAL_OCEAN_Y + 0.8) {
          ff.active = false;
          continue;
        }
        ff.groundY = terr.height;
      }

      const bob = Math.sin(ff.phase * 1.45 + ff.seed * 12.0) * 0.28;
      ff.absY = ff.groundY + ff.hoverH + bob;

      this.tmpPos.set(
        ff.absX - worldOffset.x,
        ff.absY - worldOffset.y,
        ff.absZ - worldOffset.z
      );
      this.tmpQuat.identity();
      this.tmpScale.setScalar(1.0);
      this.tmpMat4.compose(this.tmpPos, this.tmpQuat, this.tmpScale);
      this.fireflyInst.setMatrixAt(outIdx, this.tmpMat4);

      const d4 = outIdx * 4;
      dataArr[d4] = ff.seed * 24.0;
      dataArr[d4 + 1] = 1.6 + ff.seed * 2.2;
      dataArr[d4 + 2] = 0.78 + ff.seed * 0.42;
      dataArr[d4 + 3] = ff.scale;
      outIdx++;
    }

    this.activeFireflyCount = outIdx;
    this.fireflyInst.count = outIdx;
    this.fireflyInst.visible = outIdx > 0;
    if (outIdx > 0) {
      this.fireflyInst.instanceMatrix.needsUpdate = true;
      this.fireflyDataAttr.needsUpdate = true;
    }
  }

  private updateButterflies(
    dt: number,
    timeSec: number,
    absCarPos: THREE.Vector3,
    worldOffset: THREE.Vector3,
    nightFactor: number,
    inTunnel: boolean,
    capScale: number
  ): void {
    if (nightFactor > 0.35 || inTunnel) {
      this.butterflyInst.count = 0;
      this.butterflyInst.visible = false;
      return;
    }

    const cap = Math.max(6, Math.floor(BUTTERFLY_CAP * capScale));
    let outIdx = 0;

    for (let i = 0; i < cap; i++) {
      const bf = this.butterflies[i];
      const dz = bf.absZ - absCarPos.z;
      const dx = bf.absX - absCarPos.x;

      if (!bf.active || dz > 28 || dz < -96 || dx * dx + dz * dz > 110 * 110) {
        if (!this.trySpawnMeadowOrRiverbankAnchor(bf, i + 100, absCarPos, timeSec, true)) {
          bf.active = false;
          continue;
        }
      }

      bf.phase += bf.speed * 1.45 * dt;
      const nextX =
        bf.anchorAbsX +
        Math.sin(bf.phase * 1.15 + bf.seed * 8.4) * bf.wanderRadius +
        Math.cos(bf.phase * 2.7) * 0.35;
      const nextZ =
        bf.anchorAbsZ +
        Math.cos(bf.phase * 0.95 + bf.seed * 5.2) * bf.wanderRadius +
        Math.sin(bf.phase * 2.3) * 0.35;

      const vx = nextX - bf.absX;
      const vz = nextZ - bf.absZ;
      bf.absX = nextX;
      bf.absZ = nextZ;

      const prox = getRoadSignedDistance(bf.absX, bf.absZ, this.tmpProx);
      if (prox.outsideAsphaltDist < 1.5 || prox.roadSample.isBridge || prox.roadSample.isTunnel) {
        bf.active = false;
        continue;
      }

      if ((i + this.frameIdx) % 4 === 0) {
        const terr = getTerrainHeight(bf.absX, bf.absZ, this.tmpTerrain);
        if (terr.onRoad || terr.height <= COASTAL_OCEAN_Y + 0.8) {
          bf.active = false;
          continue;
        }
        bf.groundY = terr.height;
      }

      if (vx * vx + vz * vz > 1e-6) {
        bf.yaw = Math.atan2(-vx, -vz);
      }

      const flutterBob = Math.sin(bf.phase * 4.4 + bf.seed * 9.0) * 0.14;
      bf.absY = bf.groundY + Math.min(1.85, bf.hoverH * 0.82) + flutterBob;

      this.tmpPos.set(
        bf.absX - worldOffset.x,
        bf.absY - worldOffset.y,
        bf.absZ - worldOffset.z
      );
      this.tmpEuler.set(0.14, bf.yaw, Math.sin(bf.phase * 2.8) * 0.28, 'YXZ');
      this.tmpQuat.setFromEuler(this.tmpEuler);
      this.tmpScale.setScalar(bf.scale);
      this.tmpMat4.compose(this.tmpPos, this.tmpQuat, this.tmpScale);
      this.butterflyInst.setMatrixAt(outIdx, this.tmpMat4);

      if (bf.seed < 0.24) {
        this.tmpColor.setHex(0xf97316); // Monarch orange
      } else if (bf.seed < 0.48) {
        this.tmpColor.setHex(0xfacc15); // Swallowtail yellow
      } else if (bf.seed < 0.72) {
        this.tmpColor.setHex(0x38bdf8); // Lupine morpho blue
      } else if (bf.seed < 0.88) {
        this.tmpColor.setHex(0xfef3c7); // Cabbage cream
      } else {
        this.tmpColor.setHex(0xfb7185); // Painted lady coral
      }
      this.butterflyInst.setColorAt(outIdx, this.tmpColor);
      outIdx++;
    }

    this.butterflyInst.count = outIdx;
    this.butterflyInst.visible = outIdx > 0;
    if (outIdx > 0) {
      this.butterflyInst.instanceMatrix.needsUpdate = true;
      if (this.butterflyInst.instanceColor) this.butterflyInst.instanceColor.needsUpdate = true;
    }
  }

  private updateTumbleweeds(
    dt: number,
    timeSec: number,
    absCarPos: THREE.Vector3,
    worldOffset: THREE.Vector3,
    desertWeight: number,
    windX: number,
    windZ: number,
    windSpeed: number,
    inTunnel: boolean,
    capScale: number
  ): void {
    if (desertWeight <= 0.25 || inTunnel) {
      this.activeTumbleCount = 0;
      this.tumbleInst.count = 0;
      this.tumbleInst.visible = false;
      return;
    }

    const cap = Math.max(4, Math.floor(TUMBLEWEED_CAP * capScale));
    let outIdx = 0;

    for (let i = 0; i < cap; i++) {
      const tw = this.tumbleweeds[i];
      const relZ = tw.absZ - absCarPos.z;
      const relX = tw.absX - absCarPos.x;

      if (!tw.active || relZ > 48 || relZ < -210 || Math.abs(relX) > 75) {
        const spawnAbsZ = absCarPos.z - (-20 + hash1D(i * 13.1 + Math.floor(timeSec * 0.4) * 0.23) * 195);
        const sp = getRoadSampleAtZ(spawnAbsZ, this.tmpRoad);
        const spBiome = getBiomeBlend(spawnAbsZ, this.tmpBiome);
        if (spBiome.desert <= 0.25 || sp.isTunnel || sp.isBridge) {
          tw.active = false;
          continue;
        }
        const lat = (hash1D(i * 23.9 + timeSec * 0.1) - 0.5) * 34.0;
        tw.absX = sp.pos.x + sp.right.x * lat;
        tw.absZ = sp.pos.z + sp.right.z * lat;
        const terr = getTerrainHeight(tw.absX, tw.absZ, this.tmpTerrain);
        tw.absY = (terr.onRoad ? terr.roadY : terr.height) + tw.radius;
        tw.vx = windX * (4.0 + windSpeed * 7.0);
        tw.vz = windZ * (4.0 + windSpeed * 7.0);
        tw.vy = 0;
        tw.active = true;
      }

      const rollWindSpeed = 4.2 + windSpeed * 9.5;
      const gustJitter = Math.sin(timeSec * 1.9 + tw.seed * 15.0) * 1.4;
      tw.vx = THREE.MathUtils.lerp(tw.vx, windX * rollWindSpeed - windZ * gustJitter, Math.min(1, dt * 2.2));
      tw.vz = THREE.MathUtils.lerp(tw.vz, windZ * rollWindSpeed + windX * gustJitter, Math.min(1, dt * 2.2));

      // Aerodynamic car wake push when passing close
      const dxP = tw.absX - absCarPos.x;
      const dzP = tw.absZ - absCarPos.z;
      const distSq = dxP * dxP + dzP * dzP;
      if (distSq < 42) {
        const push = (1.0 - Math.sqrt(distSq) / 6.5) * 12.0;
        tw.vx += (dxP >= 0 ? 1 : -1) * push * dt * 8.0;
        tw.vy += push * 0.45 * dt * 6.0;
      }

      tw.vy -= 9.81 * dt;
      tw.absX += tw.vx * dt;
      tw.absZ += tw.vz * dt;
      tw.absY += tw.vy * dt;

      const prox = getRoadSignedDistance(tw.absX, tw.absZ, this.tmpProx);
      let groundY = prox.roadY;
      if (prox.outsideAsphaltDist > 0.25 && !prox.roadSample.isBridge) {
        const terr = getTerrainHeight(tw.absX, tw.absZ, this.tmpTerrain);
        groundY = terr.height;
      }

      const minCenterY = groundY + tw.radius * 0.92;
      if (tw.absY <= minCenterY) {
        tw.absY = minCenterY;
        const speedHoriz = Math.hypot(tw.vx, tw.vz);
        if (tw.vy < -1.0) {
          tw.vy = -tw.vy * 0.42 + hash1D(tw.seed + timeSec) * 0.65;
        } else {
          // Occasional natural bounce over highway ruts / desert stones
          tw.vy = speedHoriz > 3.5 && hash1D(tw.seed * 19.0 + Math.floor(timeSec * 4)) > 0.88 ? 1.15 : 0;
        }
      }

      // True rolling rotation matching ground velocity: axis = up x vel = (vz, 0, -vx)
      const groundSpeed = Math.hypot(tw.vx, tw.vz);
      if (groundSpeed > 0.05) {
        this.tmpAxis.set(tw.vz, 0, -tw.vx).normalize();
        const dTheta = (groundSpeed * dt) / Math.max(0.18, tw.radius);
        this.tmpDeltaQuat.setFromAxisAngle(this.tmpAxis, dTheta);
        tw.quat.premultiply(this.tmpDeltaQuat).normalize();
      }

      this.tmpPos.set(
        tw.absX - worldOffset.x,
        tw.absY - worldOffset.y,
        tw.absZ - worldOffset.z
      );
      this.tmpScale.setScalar(tw.radius / 0.42);
      this.tmpMat4.compose(this.tmpPos, tw.quat, this.tmpScale);
      this.tumbleInst.setMatrixAt(outIdx, this.tmpMat4);
      outIdx++;
    }

    this.activeTumbleCount = outIdx;
    this.tumbleInst.count = outIdx;
    this.tumbleInst.visible = outIdx > 0;
    if (outIdx > 0) {
      this.tumbleInst.instanceMatrix.needsUpdate = true;
    }
  }

  private updateWindDebris(
    dt: number,
    timeSec: number,
    gustPhase: number,
    absCarPos: THREE.Vector3,
    worldOffset: THREE.Vector3,
    carBiome: BiomeWeights,
    windX: number,
    windZ: number,
    windSpeed: number,
    inTunnel: boolean,
    capScale: number
  ): void {
    if (inTunnel) {
      this.activeDebrisCount = 0;
      this.debrisInst.count = 0;
      this.debrisInst.visible = false;
      return;
    }

    const cap = Math.max(12, Math.floor(DEBRIS_CAP * capScale));
    const playerSpeed = WorldEnvironmentState.uniforms.uPlayerSpeedMps.value;
    let outIdx = 0;

    for (let i = 0; i < cap; i++) {
      const df = this.debris[i];
      const relZ = df.absZ - absCarPos.z;
      const relX = df.absX - absCarPos.x;

      if (!df.active || relZ > 42 || relZ < -185 || Math.abs(relX) > 58) {
        const spawnZ = absCarPos.z - (-22 + hash1D(df.seed * 37.3 + timeSec * 0.17) * 185);
        const sp = getRoadSampleAtZ(spawnZ, this.tmpRoad);
        if (sp.isTunnel) {
          df.active = false;
          continue;
        }
        const spBiome = getBiomeBlend(spawnZ, this.tmpBiome);
        const isDesertOrBeach = spBiome.desert > 0.35 || spBiome.coastal > 0.45;
        df.isSandWisp = spBiome.desert > 0.32 || (spBiome.coastal > 0.45 && df.seed > 0.48);

        // Sweep across asphalt shoulders & outer edges without drifting over open ocean
        const side = spBiome.coastal > 0.35 && df.seed > 0.3 ? -1 : df.seed < 0.5 ? -1 : 1;
        const shoulderBand =
          sp.halfAsphaltWidth - 1.5 + hash1D(df.seed * 21.1 + i) * (sp.shoulderWidth + 6.5);
        const lat = isDesertOrBeach
          ? (hash1D(df.seed * 19.7 + i) - 0.5) * (sp.halfAsphaltWidth * 2.1 + 4.0)
          : side * shoulderBand;

        df.absX = sp.pos.x + sp.right.x * lat;
        df.absZ = sp.pos.z + sp.right.z * lat;
        const terr = getTerrainHeight(df.absX, df.absZ, this.tmpTerrain);
        if (!terr.onRoad && terr.height <= COASTAL_OCEAN_Y + 0.6) {
          df.active = false;
          continue;
        }
        const groundBase = terr.onRoad ? sp.pos.y : terr.height;
        df.absY = groundBase + (df.isSandWisp ? 0.08 + df.seed * 0.65 : 0.18 + df.seed * 2.2);
        df.vx = windX * (4.0 + windSpeed * 6.0);
        df.vz = windZ * (4.0 + windSpeed * 6.0);
        df.vy = 0;
        df.active = true;
      }

      const driftSpeed = (df.isSandWisp ? 9.8 : 6.2) * (0.38 + windSpeed);
      const swirl = Math.sin(gustPhase * 1.8 + df.rotPhase) * 1.65;
      df.vx = THREE.MathUtils.lerp(df.vx, windX * driftSpeed + swirl, Math.min(1, 2.5 * dt));
      df.vz = THREE.MathUtils.lerp(df.vz, windZ * driftSpeed - swirl * 0.55, Math.min(1, 2.5 * dt));
      df.vy = THREE.MathUtils.lerp(
        df.vy,
        (df.isSandWisp ? 0.06 : -0.26) + Math.sin(timeSec * 3.2 + df.rotPhase) * 0.45,
        Math.min(1, 2.0 * dt)
      );

      // Wake kick-up when player car speeds past
      const dxP = df.absX - absCarPos.x;
      const dzP = df.absZ - absCarPos.z;
      const dSq = dxP * dxP + dzP * dzP;
      if (dSq < 38 && playerSpeed > 15) {
        const kick = (1.0 - Math.sqrt(dSq) / 6.2) * Math.min(15.0, playerSpeed * 0.30);
        df.vy += kick * 0.42 * dt * 10.0;
        df.vx += (dxP >= 0 ? 1 : -1) * kick * 0.32 * dt * 10.0;
      }

      df.absX += df.vx * dt;
      df.absY += df.vy * dt;
      df.absZ += df.vz * dt;

      const prox = getRoadSignedDistance(df.absX, df.absZ, this.tmpProx);
      let floorY = prox.roadY;
      if (prox.outsideAsphaltDist > 0.2 && !prox.roadSample.isBridge) {
        const terr = getTerrainHeight(df.absX, df.absZ, this.tmpTerrain);
        if (terr.height <= COASTAL_OCEAN_Y + 0.5) {
          df.active = false;
          continue;
        }
        floorY = terr.height;
      }

      if (df.absY < floorY + 0.08) {
        df.absY = floorY + 0.08;
        df.vy = Math.abs(df.vy) * 0.32 + 0.3;
      }

      df.rotPhase += df.rotSpeed * dt;
      this.tmpPos.set(
        df.absX - worldOffset.x,
        df.absY - worldOffset.y,
        df.absZ - worldOffset.z
      );
      this.tmpEuler.set(df.rotPhase * 0.85, df.rotPhase * 1.15, Math.sin(df.rotPhase) * 0.85);
      this.tmpQuat.setFromEuler(this.tmpEuler);

      if (df.isSandWisp || carBiome.desert > 0.45) {
        this.tmpScale.set(df.scale * 1.55, df.scale * 0.48, 1);
        this.tmpColor.setHex(df.seed > 0.5 ? 0xc8ae89 : 0xb2946e);
      } else {
        this.tmpScale.set(df.scale, df.scale, 1);
        this.tmpColor.setHex(
          df.seed > 0.66 ? 0xa38554 : df.seed > 0.33 ? 0x7c7a49 : 0x5c6e3f
        );
      }

      this.tmpMat4.compose(this.tmpPos, this.tmpQuat, this.tmpScale);
      this.debrisInst.setMatrixAt(outIdx, this.tmpMat4);
      this.debrisInst.setColorAt(outIdx, this.tmpColor);
      outIdx++;
    }

    this.activeDebrisCount = outIdx;
    this.debrisInst.count = outIdx;
    this.debrisInst.visible = outIdx > 0;
    if (outIdx > 0) {
      this.debrisInst.instanceMatrix.needsUpdate = true;
      if (this.debrisInst.instanceColor) this.debrisInst.instanceColor.needsUpdate = true;
    }
  }

  public dispose(): void {
    this.container.removeFromParent();
    this.birdInst.dispose();
    this.birdGeo.dispose();
    this.birdMat.dispose();
    this.fireflyInst.dispose();
    this.fireflyGeo.dispose();
    this.fireflyMat.dispose();
    this.butterflyInst.dispose();
    this.butterflyGeo.dispose();
    this.butterflyMat.dispose();
    this.tumbleInst.dispose();
    this.tumbleGeo.dispose();
    this.tumbleMat.dispose();
    this.debrisInst.dispose();
    this.debrisGeo.dispose();
    this.debrisTex.dispose();
    this.debrisMat.dispose();
  }
}
