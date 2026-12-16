import * as THREE from 'three';
import { WorldEnvironmentState } from '../../world/WorldEnvironmentState';
import {
  getBiomeBlend,
  getRoadSignedDistance,
  getTerrainHeight,
  type BiomeWeights,
  type RoadProximity,
  type TerrainSample,
  type WorldRoadSample,
} from '../../world/WorldQuery';
import { OriginSync } from '../../world/road/OriginSync';

const DUST_CAP = 180;
const PEBBLE_CAP = 140;
const SPARK_CAP = 200;
const ROOSTER_CAP = 220;

export interface SurfaceReactionParams {
  carPos: THREE.Vector3;
  carVel: THREE.Vector3;
  carYaw: number;
  speedMs: number;
  wetness: number;
  wheelWorldPositions: THREE.Vector3[];
  wheelOffroad: boolean[];
  scrapeIntensity: number;
  scrapeContactWorld?: THREE.Vector3 | null;
  scrapeNormalWorld?: THREE.Vector3 | null;
}

interface PuffParticle {
  active: boolean;
  pos: THREE.Vector3;
  vel: THREE.Vector3;
  age: number;
  life: number;
  startSize: number;
  endSize: number;
  baseAlpha: number;
  rot: number;
  spin: number;
  floorY: number;
  color: THREE.Color;
}

interface PebbleParticle {
  active: boolean;
  pos: THREE.Vector3;
  vel: THREE.Vector3;
  age: number;
  life: number;
  rotX: number;
  rotY: number;
  rotZ: number;
  spinX: number;
  spinY: number;
  spinZ: number;
  scale: number;
  floorY: number;
  color: THREE.Color;
}

interface SparkParticle {
  active: boolean;
  pos: THREE.Vector3;
  vel: THREE.Vector3;
  age: number;
  life: number;
  scale: number;
  floorY: number;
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

function buildVolumetricPuffTexture(warmPuff: boolean): THREE.CanvasTexture {
  const size = 128;
  const canvas = document.createElement('canvas');
  canvas.width = size;
  canvas.height = size;
  const ctx = canvas.getContext('2d')!;
  const img = ctx.createImageData(size, size);
  const data = img.data;

  const lobes: ReadonlyArray<{ cx: number; cy: number; r: number; w: number }> = warmPuff
    ? [
        { cx: 0.5, cy: 0.5, r: 0.36, w: 0.70 },
        { cx: 0.38, cy: 0.44, r: 0.28, w: 0.48 },
        { cx: 0.62, cy: 0.45, r: 0.27, w: 0.45 },
        { cx: 0.47, cy: 0.62, r: 0.26, w: 0.42 },
      ]
    : [
        { cx: 0.5, cy: 0.5, r: 0.34, w: 0.66 },
        { cx: 0.40, cy: 0.40, r: 0.25, w: 0.46 },
        { cx: 0.60, cy: 0.42, r: 0.24, w: 0.44 },
        { cx: 0.48, cy: 0.62, r: 0.28, w: 0.42 },
        { cx: 0.57, cy: 0.59, r: 0.22, w: 0.36 },
      ];

  for (let y = 0; y < size; y++) {
    const ny = (y + 0.5) / size;
    for (let x = 0; x < size; x++) {
      const nx = (x + 0.5) / size;
      const radial = Math.hypot(nx - 0.5, ny - 0.5) * 2.0;
      const outerClip = THREE.MathUtils.smoothstep(1 - radial, 0.02, 0.40);

      let density = 0;
      for (let i = 0; i < lobes.length; i++) {
        const l = lobes[i];
        const dx = (nx - l.cx) / l.r;
        const dy = (ny - l.cy) / l.r;
        density += Math.exp(-(dx * dx + dy * dy) * 2.0) * l.w;
      }

      const grain =
        0.84 +
        0.16 *
          (Math.sin(nx * 31.0 + ny * 19.0) * 0.5 +
            Math.cos(nx * 47.0 - ny * 29.0) * 0.5);
      const alpha = THREE.MathUtils.clamp((density / 1.45) * outerClip * grain, 0, 1);

      const p = (y * size + x) * 4;
      data[p] = 255;
      data[p + 1] = 255;
      data[p + 2] = 255;
      data[p + 3] = Math.round(alpha * 255);
    }
  }

  ctx.putImageData(img, 0, 0);
  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.needsUpdate = true;
  return tex;
}

function buildFacetedPebbleGeometry(): THREE.BufferGeometry {
  const geo = new THREE.IcosahedronGeometry(0.044, 0);
  const p = geo.getAttribute('position');
  for (let i = 0; i < p.count; i++) {
    const x = p.getX(i);
    const y = p.getY(i);
    const z = p.getZ(i);
    const s = 0.82 + 0.34 * Math.abs(Math.sin(x * 73.1 + y * 41.7 + z * 29.3));
    p.setXYZ(i, x * s * 1.15, y * s * 0.72, z * s);
  }
  geo.computeVertexNormals();
  return geo;
}

function buildSparkStreakGeometry(): THREE.BufferGeometry {
  // Tapered 3D diamond streak extending along Z [-0.5, +0.5]
  const positions = new Float32Array([
    0.0, 0.0, 0.5, // front hot tip (+Z)
    -0.024, 0.0, 0.08,
    0.024, 0.0, 0.08,
    0.0, 0.024, 0.08,
    0.0, -0.024, 0.08,
    0.0, 0.0, -0.5, // trailing ember tail (-Z)
  ]);
  const heat = new Float32Array([1.0, 0.75, 0.75, 0.75, 0.75, 0.08]);
  const indices = [
    0, 1, 3,
    0, 3, 2,
    0, 2, 4,
    0, 4, 1,
    5, 3, 1,
    5, 2, 3,
    5, 4, 2,
    5, 1, 4,
  ];
  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.BufferAttribute(positions, 3));
  geo.setAttribute('aTipHeat', new THREE.BufferAttribute(heat, 1));
  geo.setIndex(indices);
  return geo;
}

function createBillboardPuffMaterial(tex: THREE.CanvasTexture): THREE.ShaderMaterial {
  return new THREE.ShaderMaterial({
    transparent: true,
    depthWrite: false,
    blending: THREE.NormalBlending,
    uniforms: {
      uTex: { value: tex },
      uFogColor: WorldEnvironmentState.uniforms.uFogColor,
      uFogDensity: WorldEnvironmentState.uniforms.uFogDensity,
      uNightFactor: WorldEnvironmentState.uniforms.uNightFactor,
      uSkyColor: WorldEnvironmentState.uniforms.uSkyHorizonColor,
    },
    vertexShader: /* glsl */ `
      attribute vec4 aPuff; // x=alpha, y=rotRad, z=scaleX, w=scaleY
      uniform float uNightFactor;
      varying vec2 vUv;
      varying float vAlpha;
      varying vec3 vColor;
      varying float vDist;

      void main() {
        vUv = uv;
        vAlpha = aPuff.x;
        #ifdef USE_INSTANCING_COLOR
          vColor = instanceColor;
        #else
          vColor = vec3(0.82);
        #endif

        vec4 mvCenter = modelViewMatrix * instanceMatrix * vec4(0.0, 0.0, 0.0, 1.0);
        float c = cos(aPuff.y);
        float s = sin(aPuff.y);
        vec2 r = vec2(
          position.x * c - position.y * s,
          position.x * s + position.y * c
        );
        mvCenter.xy += r * aPuff.zw;
        vDist = length(mvCenter.xyz);
        gl_Position = projectionMatrix * mvCenter;
      }
    `,
    fragmentShader: /* glsl */ `
      uniform sampler2D uTex;
      uniform vec3 uFogColor;
      uniform float uFogDensity;
      uniform float uNightFactor;
      uniform vec3 uSkyColor;
      varying vec2 vUv;
      varying float vAlpha;
      varying vec3 vColor;
      varying float vDist;

      void main() {
        if (vAlpha <= 0.004) discard;
        vec4 texel = texture2D(uTex, vUv);
        float a = texel.a * vAlpha;
        if (a <= 0.01) discard;

        vec3 dayLight = mix(vec3(0.92), uSkyColor * 0.45 + vec3(0.62), 0.45);
        vec3 lit = vColor * texel.rgb * mix(dayLight, vec3(0.28, 0.31, 0.38), uNightFactor);
        float fogAmt = 1.0 - exp(-pow(vDist * uFogDensity, 2.0));
        lit = mix(lit, uFogColor, clamp(fogAmt * 0.72, 0.0, 1.0));
        gl_FragColor = vec4(lit, a);
      }
    `,
  });
}

/**
 * Fixed-capacity InstancedMesh surface-reaction VFX system (zero per-frame allocations):
 * - Gravel shoulder dust puffs & ballistic stone pings scaled by slip & speed
 * - Guardrail metallic spark showers + dynamic warm PointLight collision flash
 * - Wet puddle tire rooster-tail spray fans (> 10 m/s, wetness > 0.25)
 */
export class SurfaceReactionFX {
  public readonly container = new THREE.Group();
  private readonly originSync = new OriginSync();

  // 1. Gravel Shoulder Dust Pool
  private readonly dustPool: PuffParticle[] = [];
  private dustCursor = 0;
  private dustEmitAccum = 0;
  private readonly dustTex: THREE.CanvasTexture;
  private readonly dustGeo: THREE.PlaneGeometry;
  private readonly dustAttr: THREE.InstancedBufferAttribute;
  private readonly dustMat: THREE.ShaderMaterial;
  private readonly dustInst: THREE.InstancedMesh;

  // 2. Stone Pings / Pebbles Pool
  private readonly pebblePool: PebbleParticle[] = [];
  private pebbleCursor = 0;
  private pebbleEmitAccum = 0;
  private readonly pebbleGeo: THREE.BufferGeometry;
  private readonly pebbleMat: THREE.MeshStandardMaterial;
  private readonly pebbleInst: THREE.InstancedMesh;

  // 3. Guardrail Metallic Sparks + Flash PointLight
  private readonly sparkPool: SparkParticle[] = [];
  private sparkCursor = 0;
  private sparkEmitAccum = 0;
  private readonly sparkGeo: THREE.BufferGeometry;
  private readonly sparkHeatAttr: THREE.InstancedBufferAttribute;
  private readonly sparkMat: THREE.ShaderMaterial;
  private readonly sparkInst: THREE.InstancedMesh;
  private readonly sparkLight: THREE.PointLight;
  private sparkLightPower = 0;

  // 4. Wet Puddle Rooster Tails Pool
  private readonly roosterPool: PuffParticle[] = [];
  private roosterCursor = 0;
  private roosterEmitAccum = 0;
  private readonly roosterTex: THREE.CanvasTexture;
  private readonly roosterGeo: THREE.PlaneGeometry;
  private readonly roosterAttr: THREE.InstancedBufferAttribute;
  private readonly roosterMat: THREE.ShaderMaterial;
  private readonly roosterInst: THREE.InstancedMesh;

  // Pre-allocated zero-allocation scratch state
  private rngSeed = 1337;
  private readonly fallbackWheels: [THREE.Vector3, THREE.Vector3, THREE.Vector3, THREE.Vector3] = [
    new THREE.Vector3(),
    new THREE.Vector3(),
    new THREE.Vector3(),
    new THREE.Vector3(),
  ];
  private readonly tmpRoad = createEmptyRoadSample();
  private readonly tmpProx: RoadProximity;
  private readonly tmpTerrain = createEmptyTerrainSample();
  private readonly tmpBiome = createEmptyBiome();
  private readonly tmpMat4 = new THREE.Matrix4();
  private readonly tmpQuat = new THREE.Quaternion();
  private readonly tmpEuler = new THREE.Euler();
  private readonly tmpScale = new THREE.Vector3();
  private readonly tmpVelDir = new THREE.Vector3();
  private readonly tmpRefl = new THREE.Vector3();
  private readonly tmpContact = new THREE.Vector3();
  private readonly tmpNormal = new THREE.Vector3();
  private readonly tmpZAxis = new THREE.Vector3(0, 0, 1);

  constructor() {
    this.container.name = 'SurfaceReactionFX';
    this.tmpProx = createEmptyProximity(this.tmpRoad);

    // 1. Dust InstancedMesh
    this.dustTex = buildVolumetricPuffTexture(true);
    this.dustGeo = new THREE.PlaneGeometry(1, 1);
    this.dustAttr = new THREE.InstancedBufferAttribute(new Float32Array(DUST_CAP * 4), 4);
    this.dustAttr.setUsage(THREE.DynamicDrawUsage);
    this.dustGeo.setAttribute('aPuff', this.dustAttr);
    this.dustMat = createBillboardPuffMaterial(this.dustTex);
    this.dustInst = new THREE.InstancedMesh(this.dustGeo, this.dustMat, DUST_CAP);
    this.dustInst.frustumCulled = false;
    this.dustInst.setColorAt(0, new THREE.Color(0xb8a384));
    this.dustInst.count = 0;
    this.dustInst.visible = false;
    this.container.add(this.dustInst);

    for (let i = 0; i < DUST_CAP; i++) {
      this.dustPool.push({
        active: false,
        pos: new THREE.Vector3(),
        vel: new THREE.Vector3(),
        age: 0,
        life: 0.8,
        startSize: 0.45,
        endSize: 2.3,
        baseAlpha: 0.5,
        rot: 0,
        spin: 0,
        floorY: -9999,
        color: new THREE.Color(0xb8a384),
      });
    }

    // 2. Pebbles InstancedMesh
    this.pebbleGeo = buildFacetedPebbleGeometry();
    this.pebbleMat = new THREE.MeshStandardMaterial({
      roughness: 0.88,
      metalness: 0.06,
    });
    this.pebbleInst = new THREE.InstancedMesh(this.pebbleGeo, this.pebbleMat, PEBBLE_CAP);
    this.pebbleInst.frustumCulled = false;
    this.pebbleInst.setColorAt(0, new THREE.Color(0x7c7368));
    this.pebbleInst.count = 0;
    this.pebbleInst.visible = false;
    this.container.add(this.pebbleInst);

    for (let i = 0; i < PEBBLE_CAP; i++) {
      this.pebblePool.push({
        active: false,
        pos: new THREE.Vector3(),
        vel: new THREE.Vector3(),
        age: 0,
        life: 0.8,
        rotX: 0,
        rotY: 0,
        rotZ: 0,
        spinX: 0,
        spinY: 0,
        spinZ: 0,
        scale: 1,
        floorY: -9999,
        color: new THREE.Color(0x7c7368),
      });
    }

    // 3. Guardrail Sparks InstancedMesh + Warm Collision PointLight
    this.sparkGeo = buildSparkStreakGeometry();
    this.sparkHeatAttr = new THREE.InstancedBufferAttribute(new Float32Array(SPARK_CAP), 1);
    this.sparkHeatAttr.setUsage(THREE.DynamicDrawUsage);
    this.sparkGeo.setAttribute('aSparkHeat', this.sparkHeatAttr);

    this.sparkMat = new THREE.ShaderMaterial({
      transparent: true,
      depthWrite: false,
      blending: THREE.AdditiveBlending,
      toneMapped: false,
      uniforms: {},
      vertexShader: /* glsl */ `
        attribute float aTipHeat;
        attribute float aSparkHeat;
        varying float vHeat;
        varying float vSparkLife;
        void main() {
          vHeat = aTipHeat;
          vSparkLife = aSparkHeat;
          gl_Position = projectionMatrix * modelViewMatrix * instanceMatrix * vec4(position, 1.0);
        }
      `,
      fragmentShader: /* glsl */ `
        varying float vHeat;
        varying float vSparkLife;
        void main() {
          if (vSparkLife <= 0.01) discard;
          vec3 hotCore = vec3(3.2, 2.85, 2.1);
          vec3 orangeArc = vec3(2.4, 0.96, 0.14);
          vec3 emberTail = vec3(1.15, 0.24, 0.04);
          vec3 col = mix(emberTail, orangeArc, smoothstep(0.08, 0.65, vHeat));
          col = mix(col, hotCore, smoothstep(0.70, 1.0, vHeat) * vSparkLife);
          float alpha = vSparkLife * (0.45 + 0.55 * vHeat);
          gl_FragColor = vec4(col * alpha, alpha);
        }
      `,
    });

    this.sparkInst = new THREE.InstancedMesh(this.sparkGeo, this.sparkMat, SPARK_CAP);
    this.sparkInst.frustumCulled = false;
    this.sparkInst.count = 0;
    this.sparkInst.visible = false;
    this.container.add(this.sparkInst);

    this.sparkLight = new THREE.PointLight(0xff9636, 0, 8.5, 2.0);
    this.sparkLight.castShadow = false;
    this.sparkLight.visible = false;
    this.container.add(this.sparkLight);

    for (let i = 0; i < SPARK_CAP; i++) {
      this.sparkPool.push({
        active: false,
        pos: new THREE.Vector3(),
        vel: new THREE.Vector3(),
        age: 0,
        life: 0.4,
        scale: 1,
        floorY: -9999,
      });
    }

    // 4. Wet Puddle Rooster Tails InstancedMesh
    this.roosterTex = buildVolumetricPuffTexture(false);
    this.roosterGeo = new THREE.PlaneGeometry(1, 1);
    this.roosterAttr = new THREE.InstancedBufferAttribute(new Float32Array(ROOSTER_CAP * 4), 4);
    this.roosterAttr.setUsage(THREE.DynamicDrawUsage);
    this.roosterGeo.setAttribute('aPuff', this.roosterAttr);
    this.roosterMat = createBillboardPuffMaterial(this.roosterTex);
    this.roosterInst = new THREE.InstancedMesh(this.roosterGeo, this.roosterMat, ROOSTER_CAP);
    this.roosterInst.frustumCulled = false;
    this.roosterInst.setColorAt(0, new THREE.Color(0xddeaf7));
    this.roosterInst.count = 0;
    this.roosterInst.visible = false;
    this.container.add(this.roosterInst);

    for (let i = 0; i < ROOSTER_CAP; i++) {
      this.roosterPool.push({
        active: false,
        pos: new THREE.Vector3(),
        vel: new THREE.Vector3(),
        age: 0,
        life: 0.65,
        startSize: 0.36,
        endSize: 1.85,
        baseAlpha: 0.45,
        rot: 0,
        spin: 0,
        floorY: -9999,
        color: new THREE.Color(0xddeaf7),
      });
    }
  }

  private nextRand(): number {
    let x = this.rngSeed | 0;
    x ^= x << 13;
    x ^= x >>> 17;
    x ^= x << 5;
    this.rngSeed = x;
    return ((x >>> 0) & 0xffffff) / 16777216;
  }

  private shiftAllActiveLocal(delta: THREE.Vector3): void {
    for (let i = 0; i < this.dustPool.length; i++) {
      const p = this.dustPool[i];
      if (p.active) {
        p.pos.sub(delta);
        p.floorY -= delta.y;
      }
    }
    for (let i = 0; i < this.pebblePool.length; i++) {
      const p = this.pebblePool[i];
      if (p.active) {
        p.pos.sub(delta);
        p.floorY -= delta.y;
      }
    }
    for (let i = 0; i < this.sparkPool.length; i++) {
      const p = this.sparkPool[i];
      if (p.active) {
        p.pos.sub(delta);
        p.floorY -= delta.y;
      }
    }
    for (let i = 0; i < this.roosterPool.length; i++) {
      const p = this.roosterPool[i];
      if (p.active) {
        p.pos.sub(delta);
        p.floorY -= delta.y;
      }
    }
    this.sparkLight.position.sub(delta);
  }

  public onOriginShift(offset: THREE.Vector3): void {
    this.originSync.recordOriginShift(offset);
    this.shiftAllActiveLocal(offset);
  }

  public reset(): void {
    this.originSync.reset();
    for (let i = 0; i < this.dustPool.length; i++) this.dustPool[i].active = false;
    for (let i = 0; i < this.pebblePool.length; i++) this.pebblePool[i].active = false;
    for (let i = 0; i < this.sparkPool.length; i++) this.sparkPool[i].active = false;
    for (let i = 0; i < this.roosterPool.length; i++) this.roosterPool[i].active = false;

    this.dustEmitAccum = 0;
    this.pebbleEmitAccum = 0;
    this.sparkEmitAccum = 0;
    this.roosterEmitAccum = 0;
    this.sparkLightPower = 0;
    this.sparkLight.intensity = 0;
    this.sparkLight.visible = false;

    this.dustInst.count = 0;
    this.dustInst.visible = false;
    this.pebbleInst.count = 0;
    this.pebbleInst.visible = false;
    this.sparkInst.count = 0;
    this.sparkInst.visible = false;
    this.roosterInst.count = 0;
    this.roosterInst.visible = false;
  }

  public update(dt: number, params: SurfaceReactionParams): void {
    this.originSync.syncWithEnvironment((residual) => {
      this.shiftAllActiveLocal(residual);
    });

    const safeDt = Math.min(0.05, Math.max(0.001, dt));
    const worldOffset = this.originSync.worldOffset;
    const uEnv = WorldEnvironmentState.uniforms;
    const windX = uEnv.uWindDirection.value.x * (2.5 + uEnv.uWindSpeed.value * 4.5);
    const windZ = uEnv.uWindDirection.value.y * (2.5 + uEnv.uWindSpeed.value * 4.5);

    const sinY = Math.sin(params.carYaw);
    const cosY = Math.cos(params.carYaw);
    const fwdX = -sinY;
    const fwdZ = -cosY;
    const rightX = cosY;
    const rightZ = -sinY;

    // Lateral slip intensity boosts gravel dust & rooster tail density
    const vLat = Math.abs(params.carVel.x * rightX + params.carVel.z * rightZ);
    const slipBoost = THREE.MathUtils.clamp(
      (vLat / Math.max(4.0, params.speedMs)) * 2.4 + params.speedMs / 52.0,
      0.18,
      2.4
    );

    // Fallback virtual wheel corners if fewer than 4 wheel positions provided
    const wheelCount = params.wheelWorldPositions.length >= 4 ? 4 : 4;
    if (params.wheelWorldPositions.length < 4) {
      this.fallbackWheels[0].set(
        params.carPos.x - rightX * 0.85 + fwdX * 1.35,
        params.carPos.y - 0.35,
        params.carPos.z - rightZ * 0.85 + fwdZ * 1.35
      );
      this.fallbackWheels[1].set(
        params.carPos.x + rightX * 0.85 + fwdX * 1.35,
        params.carPos.y - 0.35,
        params.carPos.z + rightZ * 0.85 + fwdZ * 1.35
      );
      this.fallbackWheels[2].set(
        params.carPos.x - rightX * 0.87 - fwdX * 1.35,
        params.carPos.y - 0.35,
        params.carPos.z - rightZ * 0.87 - fwdZ * 1.35
      );
      this.fallbackWheels[3].set(
        params.carPos.x + rightX * 0.87 - fwdX * 1.35,
        params.carPos.y - 0.35,
        params.carPos.z + rightZ * 0.87 - fwdZ * 1.35
      );
    }

    const absCarX = params.carPos.x + worldOffset.x;
    const absCarZ = params.carPos.z + worldOffset.z;
    const carProx = getRoadSignedDistance(absCarX, absCarZ, this.tmpProx);
    const carBiome = getBiomeBlend(absCarZ, this.tmpBiome);
    const carRoadY = carProx.roadY;

    let offroadWheelCount = 0;
    for (let i = 0; i < params.wheelOffroad.length; i++) {
      if (params.wheelOffroad[i]) offroadWheelCount++;
    }
    const carShoulderZone =
      !carProx.roadSample.isBridge &&
      !carProx.roadSample.isTunnel &&
      carProx.outsidePavementDist > 0.15;

    // 1. Emit Gravel Shoulder Dust & Stone Pings
    if ((offroadWheelCount > 0 || carShoulderZone) && params.speedMs > 2.5) {
      const dustRate =
        THREE.MathUtils.clamp((params.speedMs - 2.0) * 1.9 * slipBoost, 8, 125) * safeDt;
      const pebbleRate =
        THREE.MathUtils.clamp((params.speedMs - 3.5) * 1.3 * slipBoost, 4, 85) * safeDt;
      this.dustEmitAccum += dustRate;
      this.pebbleEmitAccum += pebbleRate;

      const emitDustMax = Math.floor(this.dustEmitAccum);
      this.dustEmitAccum -= emitDustMax;
      const emitPebbleMax = Math.floor(this.pebbleEmitAccum);
      this.pebbleEmitAccum -= emitPebbleMax;

      let dEmitted = 0;
      let pEmitted = 0;

      for (let w = 0; w < wheelCount; w++) {
        const wp =
          params.wheelWorldPositions.length >= 4
            ? params.wheelWorldPositions[w]
            : this.fallbackWheels[w];
        const wAbsX = wp.x + worldOffset.x;
        const wAbsZ = wp.z + worldOffset.z;
        const wProx = getRoadSignedDistance(wAbsX, wAbsZ, this.tmpProx);
        const wShoulder =
          !wProx.roadSample.isBridge &&
          !wProx.roadSample.isTunnel &&
          wProx.outsidePavementDist > 0.1;
        const wOff = Boolean(params.wheelOffroad[w]) || wShoulder;
        if (!wOff) continue;

        let groundY = wProx.roadY;
        if (wProx.outsideAsphaltDist > 0.15 && !wProx.roadSample.isBridge) {
          groundY = getTerrainHeight(wAbsX, wAbsZ, this.tmpTerrain).height;
        }
        const localFloorY = groundY - worldOffset.y;

        // Spawn dust puffs per offroad wheel
        const dustPerWheel = Math.max(1, Math.ceil(emitDustMax / Math.max(1, offroadWheelCount || 2)));
        for (let k = 0; k < dustPerWheel && dEmitted < emitDustMax; k++) {
          this.spawnDustPuff(
            wp.x,
            Math.max(wp.y, localFloorY) + 0.15,
            wp.z,
            params.carVel,
            fwdX,
            fwdZ,
            rightX,
            rightZ,
            params.speedMs,
            slipBoost,
            localFloorY,
            carBiome
          );
          dEmitted++;
        }

        // Spawn flying gravel stones per offroad wheel
        const pebblePerWheel = Math.max(1, Math.ceil(emitPebbleMax / Math.max(1, offroadWheelCount || 2)));
        for (let k = 0; k < pebblePerWheel && pEmitted < emitPebbleMax; k++) {
          this.spawnPebble(
            wp.x,
            Math.max(wp.y, localFloorY) + 0.08,
            wp.z,
            params.carVel,
            fwdX,
            fwdZ,
            rightX,
            rightZ,
            params.speedMs,
            localFloorY
          );
          pEmitted++;
        }
      }
    } else {
      this.dustEmitAccum = 0;
      this.pebbleEmitAccum = 0;
    }

    // 2. Emit Guardrail Metallic Sparks + Warm PointLight Flash
    if (params.scrapeIntensity > 0.05) {
      if (params.scrapeContactWorld) {
        this.tmpContact.copy(params.scrapeContactWorld);
      } else {
        const sideSign = carProx.signedLateral >= 0 ? 1 : -1;
        this.tmpContact.set(
          params.carPos.x + rightX * (sideSign * 1.02),
          params.carPos.y + 0.38,
          params.carPos.z + rightZ * (sideSign * 1.02)
        );
      }

      if (params.scrapeNormalWorld && params.scrapeNormalWorld.lengthSq() > 1e-4) {
        this.tmpNormal.copy(params.scrapeNormalWorld).normalize();
      } else {
        const sideSign = carProx.signedLateral >= 0 ? 1 : -1;
        this.tmpNormal.set(-rightX * sideSign, 0.15, -rightZ * sideSign).normalize();
      }

      // Compute reflection direction of car velocity off rail normal
      const vDotN =
        params.carVel.x * this.tmpNormal.x +
        params.carVel.y * this.tmpNormal.y +
        params.carVel.z * this.tmpNormal.z;
      this.tmpRefl
        .copy(params.carVel)
        .addScaledVector(this.tmpNormal, -2.0 * Math.min(0, vDotN));
      if (this.tmpRefl.lengthSq() < 4.0) {
        this.tmpRefl.set(-fwdX * 8.0, 2.0, -fwdZ * 8.0);
      }

      const sparkRate =
        THREE.MathUtils.clamp(params.scrapeIntensity * (45 + params.speedMs * 2.5), 14, 240) *
        safeDt;
      this.sparkEmitAccum += sparkRate;
      const emitSparks = Math.floor(this.sparkEmitAccum);
      this.sparkEmitAccum -= emitSparks;

      const localRoadFloor = carRoadY - worldOffset.y;
      for (let i = 0; i < emitSparks; i++) {
        this.spawnSpark(
          this.tmpContact,
          this.tmpRefl,
          this.tmpNormal,
          params.speedMs,
          params.scrapeIntensity,
          localRoadFloor
        );
      }

      const flicker = 0.72 + this.nextRand() * 0.56;
      this.sparkLightPower = THREE.MathUtils.clamp(
        params.scrapeIntensity * 2.4 * flicker,
        0.35,
        3.2
      );
      this.sparkLight.position.set(
        this.tmpContact.x + this.tmpNormal.x * 0.35,
        this.tmpContact.y + 0.32,
        this.tmpContact.z + this.tmpNormal.z * 0.35
      );
      this.sparkLight.intensity = this.sparkLightPower;
      this.sparkLight.visible = true;
    } else {
      this.sparkEmitAccum = 0;
      if (this.sparkLightPower > 0.01) {
        this.sparkLightPower *= Math.exp(-26.0 * safeDt);
        this.sparkLight.intensity = this.sparkLightPower;
        if (this.sparkLightPower <= 0.01) {
          this.sparkLightPower = 0;
          this.sparkLight.intensity = 0;
          this.sparkLight.visible = false;
        }
      }
    }

    // 3. Emit Wet Puddle Rooster Tails (wetness > 0.25 and speed > 10 m/s)
    if (params.wetness > 0.25 && params.speedMs > 10.0) {
      const wetFactor = THREE.MathUtils.clamp((params.wetness - 0.25) / 0.75, 0.1, 1.0);
      const speedFactor = THREE.MathUtils.clamp((params.speedMs - 10.0) / 40.0, 0.15, 1.8);
      const roosterRate = (40 + 145 * wetFactor * speedFactor) * safeDt;
      this.roosterEmitAccum += roosterRate;
      const emitRooster = Math.floor(this.roosterEmitAccum);
      this.roosterEmitAccum -= emitRooster;

      const localFloorY = carRoadY - worldOffset.y;
      for (let i = 0; i < emitRooster; i++) {
        // Rear tires (2, 3) carry ~70% of dense rooster-tail mist plume
        const wIdx = this.nextRand() < 0.72 ? (this.nextRand() < 0.5 ? 2 : 3) : this.nextRand() < 0.5 ? 0 : 1;
        const wp =
          params.wheelWorldPositions.length >= 4
            ? params.wheelWorldPositions[wIdx]
            : this.fallbackWheels[wIdx];
        const isRear = wIdx >= 2;
        const sideSign = wIdx % 2 === 0 ? -1 : 1;
        this.spawnRoosterTail(
          wp.x,
          Math.max(wp.y, localFloorY) + 0.14,
          wp.z,
          params.carVel,
          fwdX,
          fwdZ,
          rightX,
          rightZ,
          sideSign,
          isRear,
          params.speedMs,
          wetFactor,
          localFloorY
        );
      }
    } else {
      this.roosterEmitAccum = 0;
    }

    // 4. Simulate & Pack All 4 InstancedMesh Pools (Zero-Allocations)
    this.stepDustPool(safeDt, windX, windZ);
    this.stepPebblePool(safeDt);
    this.stepSparkPool(safeDt);
    this.stepRoosterPool(safeDt, windX, windZ);
  }

  private spawnDustPuff(
    x: number,
    y: number,
    z: number,
    carVel: THREE.Vector3,
    fwdX: number,
    fwdZ: number,
    rightX: number,
    rightZ: number,
    speedMs: number,
    slipBoost: number,
    floorY: number,
    biome: BiomeWeights
  ): void {
    const p = this.dustPool[this.dustCursor];
    this.dustCursor = (this.dustCursor + 1) % DUST_CAP;

    p.active = true;
    p.age = 0;
    p.life = 0.55 + this.nextRand() * 0.55;
    p.pos.set(
      x - fwdX * (0.2 + this.nextRand() * 0.35) + (this.nextRand() - 0.5) * 0.25,
      y + this.nextRand() * 0.14,
      z - fwdZ * (0.2 + this.nextRand() * 0.35) + (this.nextRand() - 0.5) * 0.25
    );
    const kickBack = Math.min(12.0, speedMs * 0.22);
    p.vel.set(
      carVel.x * 0.24 - fwdX * kickBack + rightX * (this.nextRand() - 0.5) * 3.8 * slipBoost,
      1.2 + this.nextRand() * 2.2 * Math.min(1.6, slipBoost),
      carVel.z * 0.24 - fwdZ * kickBack + rightZ * (this.nextRand() - 0.5) * 3.8 * slipBoost
    );
    p.startSize = 0.42 + this.nextRand() * 0.24;
    p.endSize = (1.75 + this.nextRand() * 1.1) * Math.min(1.4, 0.7 + slipBoost * 0.4);
    p.baseAlpha = THREE.MathUtils.clamp(0.32 + slipBoost * 0.22, 0.28, 0.65);
    p.rot = this.nextRand() * Math.PI * 2;
    p.spin = (this.nextRand() - 0.5) * 2.4;
    p.floorY = floorY;

    // Tan gravel in desert/coastal, slate-taupe in alpine/metropolis
    const warmBlend = THREE.MathUtils.clamp(biome.desert * 0.9 + biome.coastal * 0.65, 0, 1);
    const shade = 0.86 + this.nextRand() * 0.24;
    p.color.setRGB(
      THREE.MathUtils.lerp(0.55, 0.74, warmBlend) * shade,
      THREE.MathUtils.lerp(0.52, 0.63, warmBlend) * shade,
      THREE.MathUtils.lerp(0.49, 0.48, warmBlend) * shade
    );
  }

  private spawnPebble(
    x: number,
    y: number,
    z: number,
    carVel: THREE.Vector3,
    fwdX: number,
    fwdZ: number,
    rightX: number,
    rightZ: number,
    speedMs: number,
    floorY: number
  ): void {
    const p = this.pebblePool[this.pebbleCursor];
    this.pebbleCursor = (this.pebbleCursor + 1) % PEBBLE_CAP;

    p.active = true;
    p.age = 0;
    p.life = 0.55 + this.nextRand() * 0.45;
    p.pos.set(x - fwdX * 0.25, y + 0.06, z - fwdZ * 0.25);

    const launchBack = Math.min(18.0, speedMs * 0.45) * (0.7 + this.nextRand() * 0.6);
    const latSpray = (this.nextRand() - 0.5) * 5.2;
    p.vel.set(
      carVel.x * 0.2 - fwdX * launchBack + rightX * latSpray,
      2.2 + this.nextRand() * 4.2,
      carVel.z * 0.2 - fwdZ * launchBack + rightZ * latSpray
    );
    p.rotX = this.nextRand() * Math.PI * 2;
    p.rotY = this.nextRand() * Math.PI * 2;
    p.rotZ = this.nextRand() * Math.PI * 2;
    p.spinX = (this.nextRand() - 0.5) * 26.0;
    p.spinY = (this.nextRand() - 0.5) * 26.0;
    p.spinZ = (this.nextRand() - 0.5) * 26.0;
    p.scale = 0.65 + this.nextRand() * 0.9;
    p.floorY = floorY;
    const tone = 0.35 + this.nextRand() * 0.32;
    p.color.setRGB(tone * 1.06, tone, tone * 0.92);
  }

  private spawnSpark(
    contact: THREE.Vector3,
    reflVel: THREE.Vector3,
    normal: THREE.Vector3,
    speedMs: number,
    intensity: number,
    floorY: number
  ): void {
    const p = this.sparkPool[this.sparkCursor];
    this.sparkCursor = (this.sparkCursor + 1) % SPARK_CAP;

    p.active = true;
    p.age = 0;
    p.life = 0.22 + this.nextRand() * 0.34;
    p.pos.set(
      contact.x + (this.nextRand() - 0.5) * 0.22,
      contact.y + (this.nextRand() - 0.5) * 0.14,
      contact.z + (this.nextRand() - 0.5) * 0.22
    );

    const speedBoost = 0.45 + Math.min(0.65, speedMs * 0.012) + this.nextRand() * 0.45;
    const normalSpray = 1.6 + this.nextRand() * 5.4 * Math.min(1.5, intensity);
    p.vel.set(
      reflVel.x * speedBoost + normal.x * normalSpray + (this.nextRand() - 0.5) * 4.2,
      1.6 + this.nextRand() * 5.8 + intensity * 1.8,
      reflVel.z * speedBoost + normal.z * normalSpray + (this.nextRand() - 0.5) * 4.2
    );
    p.scale = 0.75 + this.nextRand() * 0.85;
    p.floorY = floorY;
  }

  private spawnRoosterTail(
    x: number,
    y: number,
    z: number,
    carVel: THREE.Vector3,
    fwdX: number,
    fwdZ: number,
    rightX: number,
    rightZ: number,
    sideSign: number,
    isRear: boolean,
    speedMs: number,
    wetFactor: number,
    floorY: number
  ): void {
    const p = this.roosterPool[this.roosterCursor];
    this.roosterCursor = (this.roosterCursor + 1) % ROOSTER_CAP;

    p.active = true;
    p.age = 0;
    p.life = (isRear ? 0.46 : 0.34) + this.nextRand() * 0.32;
    p.pos.set(
      x - fwdX * (isRear ? 0.38 : 0.18) + rightX * sideSign * 0.08,
      y + this.nextRand() * 0.12,
      z - fwdZ * (isRear ? 0.38 : 0.18) + rightZ * sideSign * 0.08
    );

    const roosterBack = Math.min(18.0, speedMs * 0.32) * (isRear ? 1.0 : 0.7);
    const outFlare = sideSign * (isRear ? 1.2 + this.nextRand() * 1.8 : 2.2 + this.nextRand() * 2.4);
    const upBoost =
      (isRear ? 2.8 + this.nextRand() * 3.8 : 1.3 + this.nextRand() * 2.0) *
      THREE.MathUtils.clamp(speedMs / 28.0, 0.5, 1.45);
    p.vel.set(
      carVel.x * 0.28 - fwdX * roosterBack + rightX * outFlare,
      upBoost,
      carVel.z * 0.28 - fwdZ * roosterBack + rightZ * outFlare
    );
    p.startSize = isRear ? 0.34 + this.nextRand() * 0.22 : 0.28 + this.nextRand() * 0.18;
    p.endSize = (isRear ? 1.95 : 1.35) + this.nextRand() * 0.75;
    p.baseAlpha = THREE.MathUtils.clamp(0.28 + wetFactor * 0.34, 0.22, 0.62);
    p.rot = this.nextRand() * Math.PI * 2;
    p.spin = (this.nextRand() - 0.5) * 3.2;
    p.floorY = floorY;
    const tone = 0.86 + this.nextRand() * 0.14;
    p.color.setRGB(0.86 * tone, 0.92 * tone, 0.98 * tone);
  }

  private stepDustPool(dt: number, windX: number, windZ: number): void {
    const puffArr = this.dustAttr.array as Float32Array;
    let outIdx = 0;

    for (let i = 0; i < DUST_CAP; i++) {
      const p = this.dustPool[i];
      if (!p.active) continue;

      p.age += dt;
      if (p.age >= p.life) {
        p.active = false;
        continue;
      }

      const t = p.age / p.life;
      p.vel.x = THREE.MathUtils.lerp(p.vel.x, windX, Math.min(1, dt * 2.4));
      p.vel.z = THREE.MathUtils.lerp(p.vel.z, windZ, Math.min(1, dt * 2.4));
      p.vel.y = p.vel.y * Math.exp(-2.2 * dt) + 0.55 * dt;
      p.pos.addScaledVector(p.vel, dt);
      p.rot += p.spin * dt;

      const size = THREE.MathUtils.lerp(p.startSize, p.endSize, Math.sqrt(t));
      const minFloor = p.floorY + size * 0.28;
      if (p.pos.y < minFloor) {
        p.pos.y = minFloor;
        p.vel.y = Math.max(0.2, p.vel.y * 0.35);
      }

      const env =
        THREE.MathUtils.smoothstep(t, 0, 0.14) * (1.0 - THREE.MathUtils.smoothstep(t, 0.45, 1.0));
      const alpha = p.baseAlpha * env;

      this.tmpQuat.identity();
      this.tmpScale.setScalar(1.0);
      this.tmpMat4.compose(p.pos, this.tmpQuat, this.tmpScale);
      this.dustInst.setMatrixAt(outIdx, this.tmpMat4);
      this.dustInst.setColorAt(outIdx, p.color);

      const d4 = outIdx * 4;
      puffArr[d4] = alpha;
      puffArr[d4 + 1] = p.rot;
      puffArr[d4 + 2] = size * 1.15;
      puffArr[d4 + 3] = size;
      outIdx++;
    }

    this.dustInst.count = outIdx;
    this.dustInst.visible = outIdx > 0;
    if (outIdx > 0) {
      this.dustInst.instanceMatrix.needsUpdate = true;
      this.dustAttr.needsUpdate = true;
      if (this.dustInst.instanceColor) this.dustInst.instanceColor.needsUpdate = true;
    }
  }

  private stepPebblePool(dt: number): void {
    let outIdx = 0;

    for (let i = 0; i < PEBBLE_CAP; i++) {
      const p = this.pebblePool[i];
      if (!p.active) continue;

      p.age += dt;
      if (p.age >= p.life) {
        p.active = false;
        continue;
      }

      p.vel.y -= 12.5 * dt;
      p.pos.addScaledVector(p.vel, dt);
      p.rotX += p.spinX * dt;
      p.rotY += p.spinY * dt;
      p.rotZ += p.spinZ * dt;

      if (p.pos.y <= p.floorY + 0.03) {
        p.pos.y = p.floorY + 0.03;
        if (p.vel.y < -0.8) {
          p.vel.y = -p.vel.y * 0.45;
          p.vel.x *= 0.72;
          p.vel.z *= 0.72;
        } else {
          p.vel.y = 0;
          p.vel.x *= 0.85;
          p.vel.z *= 0.85;
        }
      }

      const fade = 1.0 - THREE.MathUtils.smoothstep(p.age / p.life, 0.75, 1.0);
      this.tmpEuler.set(p.rotX, p.rotY, p.rotZ);
      this.tmpQuat.setFromEuler(this.tmpEuler);
      this.tmpScale.setScalar(p.scale * fade);
      this.tmpMat4.compose(p.pos, this.tmpQuat, this.tmpScale);
      this.pebbleInst.setMatrixAt(outIdx, this.tmpMat4);
      this.pebbleInst.setColorAt(outIdx, p.color);
      outIdx++;
    }

    this.pebbleInst.count = outIdx;
    this.pebbleInst.visible = outIdx > 0;
    if (outIdx > 0) {
      this.pebbleInst.instanceMatrix.needsUpdate = true;
      if (this.pebbleInst.instanceColor) this.pebbleInst.instanceColor.needsUpdate = true;
    }
  }

  private stepSparkPool(dt: number): void {
    const heatArr = this.sparkHeatAttr.array as Float32Array;
    let outIdx = 0;

    for (let i = 0; i < SPARK_CAP; i++) {
      const p = this.sparkPool[i];
      if (!p.active) continue;

      p.age += dt;
      if (p.age >= p.life) {
        p.active = false;
        continue;
      }

      p.vel.y -= 13.5 * dt;
      p.vel.x *= Math.exp(-1.4 * dt);
      p.vel.z *= Math.exp(-1.4 * dt);
      p.pos.addScaledVector(p.vel, dt);

      if (p.pos.y <= p.floorY + 0.02) {
        p.pos.y = p.floorY + 0.02;
        if (p.vel.y < -0.4) {
          p.vel.y = -p.vel.y * 0.52;
          p.vel.x *= 0.86;
          p.vel.z *= 0.86;
        }
      }

      const speed = p.vel.length();
      if (speed > 0.05) {
        this.tmpVelDir.copy(p.vel).divideScalar(speed);
        this.tmpQuat.setFromUnitVectors(this.tmpZAxis, this.tmpVelDir);
      } else {
        this.tmpQuat.identity();
      }

      const lifeFrac = 1.0 - p.age / p.life;
      const streakLen = THREE.MathUtils.clamp(speed * 0.055, 0.34, 1.85) * p.scale;
      this.tmpScale.set(p.scale * 1.15, p.scale * 1.15, streakLen);
      this.tmpMat4.compose(p.pos, this.tmpQuat, this.tmpScale);
      this.sparkInst.setMatrixAt(outIdx, this.tmpMat4);
      heatArr[outIdx] = lifeFrac;
      outIdx++;
    }

    this.sparkInst.count = outIdx;
    this.sparkInst.visible = outIdx > 0;
    if (outIdx > 0) {
      this.sparkInst.instanceMatrix.needsUpdate = true;
      this.sparkHeatAttr.needsUpdate = true;
    }
  }

  private stepRoosterPool(dt: number, windX: number, windZ: number): void {
    const puffArr = this.roosterAttr.array as Float32Array;
    let outIdx = 0;

    for (let i = 0; i < ROOSTER_CAP; i++) {
      const p = this.roosterPool[i];
      if (!p.active) continue;

      p.age += dt;
      if (p.age >= p.life) {
        p.active = false;
        continue;
      }

      const t = p.age / p.life;
      p.vel.y -= 5.8 * dt;
      p.vel.x = THREE.MathUtils.lerp(p.vel.x, windX * 0.65, Math.min(1, dt * 2.8));
      p.vel.z = THREE.MathUtils.lerp(p.vel.z, windZ * 0.65, Math.min(1, dt * 2.8));
      p.pos.addScaledVector(p.vel, dt);
      p.rot += p.spin * dt;

      const size = THREE.MathUtils.lerp(p.startSize, p.endSize, Math.pow(t, 0.65));
      if (p.pos.y < p.floorY + size * 0.2) {
        p.pos.y = p.floorY + size * 0.2;
        p.vel.y = Math.max(0.15, Math.abs(p.vel.y) * 0.2);
      }

      const env =
        THREE.MathUtils.smoothstep(t, 0, 0.10) * (1.0 - THREE.MathUtils.smoothstep(t, 0.35, 1.0));
      const alpha = p.baseAlpha * env;

      this.tmpQuat.identity();
      this.tmpScale.setScalar(1.0);
      this.tmpMat4.compose(p.pos, this.tmpQuat, this.tmpScale);
      this.roosterInst.setMatrixAt(outIdx, this.tmpMat4);
      this.roosterInst.setColorAt(outIdx, p.color);

      const d4 = outIdx * 4;
      puffArr[d4] = alpha;
      puffArr[d4 + 1] = p.rot;
      // Slightly tall vertical spray fan silhouette
      puffArr[d4 + 2] = size * 0.88;
      puffArr[d4 + 3] = size * 1.24;
      outIdx++;
    }

    this.roosterInst.count = outIdx;
    this.roosterInst.visible = outIdx > 0;
    if (outIdx > 0) {
      this.roosterInst.instanceMatrix.needsUpdate = true;
      this.roosterAttr.needsUpdate = true;
      if (this.roosterInst.instanceColor) this.roosterInst.instanceColor.needsUpdate = true;
    }
  }

  public dispose(): void {
    this.container.removeFromParent();

    this.dustInst.dispose();
    this.dustGeo.dispose();
    this.dustMat.dispose();
    this.dustTex.dispose();

    this.pebbleInst.dispose();
    this.pebbleGeo.dispose();
    this.pebbleMat.dispose();

    this.sparkInst.dispose();
    this.sparkGeo.dispose();
    this.sparkMat.dispose();
    this.sparkLight.dispose();

    this.roosterInst.dispose();
    this.roosterGeo.dispose();
    this.roosterMat.dispose();
    this.roosterTex.dispose();
  }
}
