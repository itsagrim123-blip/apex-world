import * as THREE from 'three';
import { COASTAL_OCEAN_Y, getBiomeBlend, getRoadSampleAtZ, getTerrainHeight, type BiomeWeights, type TerrainSample, type WorldRoadSample } from '../WorldQuery';
import { WorldEnvironmentState } from '../WorldEnvironmentState';
import type { LandmarkFlagAnchor } from '../landmarks/LandmarksSystem';
import { hash1D, OriginSync } from '../road/OriginSync';

const LEAF_POOL_COUNT = 160;
const BIRD_POOL_COUNT = 24;
const CONTRAIL_COUNT = 4;
const MAX_FLAGS = 20;

interface LeafParticle {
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
}

interface BirdAgent {
  centerAbsX: number;
  centerAbsZ: number;
  altitudeAboveGround: number;
  orbitRadius: number;
  angularSpeed: number;
  angle: number;
  wingPhase: number;
  scale: number;
  isGull: boolean;
}

interface ContrailTrack {
  relX: number;
  relY: number;
  relZ: number;
  headingRad: number;
  speedMs: number;
  length: number;
}

function buildSculptedBirdGeometry(): THREE.BufferGeometry {
  // Wing-spread bird silhouette in XZ plane (nose at -Z, wings along ±X, tail at +Z)
  const positions = new Float32Array([
    // Body center spine: nose(0), chest(1), tailL(2), tailR(3)
    0.0, 0.04, -0.45,
    0.0, 0.0, 0.05,
    -0.14, 0.02, 0.42,
    0.14, 0.02, 0.42,
    // Left inner wing(4), Left wingtip(5)
    -0.46, 0.08, -0.08,
    -1.0, 0.14, 0.16,
    // Right inner wing(6), Right wingtip(7)
    0.46, 0.08, -0.08,
    1.0, 0.14, 0.16,
  ]);
  const indices = [
    // Body & tail
    0, 4, 1,
    0, 1, 6,
    1, 2, 3,
    // Left wing
    0, 5, 4,
    4, 5, 1,
    // Right wing
    0, 6, 7,
    6, 7, 1,
  ];
  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.BufferAttribute(positions, 3));
  geo.setIndex(indices);
  geo.computeVertexNormals();
  return geo;
}

function buildBotanicalLeafSpriteTexture(): THREE.CanvasTexture {
  const size = 64;
  const c = document.createElement('canvas');
  c.width = size;
  c.height = size;
  const ctx = c.getContext('2d')!;
  ctx.clearRect(0, 0, size, size);

  // Soft curved natural leaf silhouette + central vein so ambient flecks never read as flat rectangles
  ctx.save();
  ctx.translate(size * 0.5, size * 0.5);
  ctx.beginPath();
  ctx.moveTo(-24, 2);
  ctx.quadraticCurveTo(-8, -16, 22, -2);
  ctx.quadraticCurveTo(-6, 15, -24, 2);
  ctx.closePath();
  const grad = ctx.createRadialGradient(-2, 0, 2, 0, 0, 24);
  grad.addColorStop(0, 'rgba(255,255,255,0.92)');
  grad.addColorStop(0.7, 'rgba(220,220,220,0.72)');
  grad.addColorStop(1, 'rgba(180,180,180,0.0)');
  ctx.fillStyle = grad;
  ctx.fill();
  ctx.restore();

  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.needsUpdate = true;
  return tex;
}

function buildContrailTexture(): THREE.CanvasTexture {
  const c = document.createElement('canvas');
  c.width = 256;
  c.height = 64;
  const ctx = c.getContext('2d')!;
  const img = ctx.createImageData(256, 64);
  for (let y = 0; y < 64; y++) {
    const ny = Math.abs((y / 64) * 2 - 1);
    // Twin jet engine contrail lines (symmetric around ny=0)
    const lobeA = Math.exp(-Math.pow((ny - 0.28) / 0.18, 2));
    const band = lobeA * THREE.MathUtils.smoothstep(1 - ny, 0.05, 0.45);
    for (let x = 0; x < 256; x++) {
      const nx = x / 256; // 0 = dissipating tail, 1 = crisp aircraft nose
      const headFade = THREE.MathUtils.smoothstep(nx, 0.0, 0.72) * (1 - THREE.MathUtils.smoothstep(nx, 0.96, 1.0));
      const puff = 0.78 + 0.22 * Math.sin(nx * 46.0 + ny * 9.0);
      const a = THREE.MathUtils.clamp(band * headFade * puff * 0.65, 0, 1);
      const p = (y * 256 + x) * 4;
      img.data[p] = 246;
      img.data[p + 1] = 248;
      img.data[p + 2] = 255;
      img.data[p + 3] = Math.round(a * 255);
    }
  }
  ctx.putImageData(img, 0, 0);
  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.needsUpdate = true;
  return tex;
}

/**
 * GPU-instanced & pooled ambient world micro-life synced strictly to WorldEnvironmentState.uniforms:
 * 1. Wind-blown leaves & desert dust wisps drifting across the road
 * 2. Soaring birds & seagulls with vertex-shader wing flapping
 * 3. High-altitude aircraft contrails drifting across the upper sky
 * 4. Vertex-animated swaying fabric flags fluttering with uWindDirection & uWindSpeed
 */
export class AmbientLifeSystem {
  public readonly container = new THREE.Group();
  private readonly originSync = new OriginSync();

  // 1. Leaves & Desert Dust Wisps
  private readonly leaves: LeafParticle[] = [];
  private readonly leafGeo: THREE.PlaneGeometry;
  private readonly leafTex: THREE.CanvasTexture;
  private readonly leafMat: THREE.MeshBasicMaterial;
  private readonly leafInst: THREE.InstancedMesh;

  // 2. Soaring Birds & Seagulls
  private readonly birds: BirdAgent[] = [];
  private readonly birdGeo: THREE.BufferGeometry;
  private readonly birdPhaseAttr: THREE.InstancedBufferAttribute;
  private readonly birdMat: THREE.ShaderMaterial;
  private readonly birdInst: THREE.InstancedMesh;

  // 3. High-Altitude Aircraft Contrails
  private readonly contrails: ContrailTrack[] = [];
  private readonly contrailGeo: THREE.PlaneGeometry;
  private readonly contrailTex: THREE.CanvasTexture;
  private readonly contrailMat: THREE.MeshBasicMaterial;
  private readonly contrailInst: THREE.InstancedMesh;

  // 4. Vertex-Animated Swaying Fabric Flags
  private readonly flagGeo: THREE.PlaneGeometry;
  private readonly flagMat: THREE.ShaderMaterial;
  private readonly flagInst: THREE.InstancedMesh;
  private readonly flagColorAttr: THREE.InstancedBufferAttribute;
  private readonly flagPhaseAttr: THREE.InstancedBufferAttribute;
  private delegatedBirdsAndLeaves = false;

  public setMicroLifeDelegated(delegated: boolean): void {
    this.delegatedBirdsAndLeaves = delegated;
    if (delegated) {
      this.leafInst.visible = false;
      this.leafInst.count = 0;
      this.birdInst.visible = false;
      this.birdInst.count = 0;
    }
  }

  private readonly tmpRoad: WorldRoadSample = {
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
  private readonly tmpTerrain: TerrainSample = {
    height: 0,
    normal: new THREE.Vector3(0, 1, 0),
    slope: 0,
    moisture: 0.5,
    onRoad: false,
    outsideAsphaltDist: 0,
    roadY: 0,
    isBridge: false,
    isTunnel: false,
  };
  private readonly tmpBiome: BiomeWeights = {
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
    curveIntensity: 1,
    elevationIntensity: 1,
  };

  private readonly tmpMat4 = new THREE.Matrix4();
  private readonly tmpPos = new THREE.Vector3();
  private readonly tmpQuat = new THREE.Quaternion();
  private readonly tmpScale = new THREE.Vector3();
  private readonly tmpEuler = new THREE.Euler();
  private readonly tmpColor = new THREE.Color();

  constructor() {
    this.container.name = 'ambientLifeSystem';

    // 1. Subtle Wind-Blown Botanical Leaves & Desert Dust Wisps (small alpha-feathered sprites)
    this.leafGeo = new THREE.PlaneGeometry(0.085, 0.052);
    this.leafTex = buildBotanicalLeafSpriteTexture();
    this.leafMat = new THREE.MeshBasicMaterial({
      color: 0xffffff,
      map: this.leafTex,
      alphaTest: 0.14,
      side: THREE.DoubleSide,
      transparent: true,
      opacity: 0.62,
      depthWrite: false,
    });
    this.leafInst = new THREE.InstancedMesh(this.leafGeo, this.leafMat, LEAF_POOL_COUNT);
    this.leafInst.frustumCulled = false;
    this.leafInst.setColorAt(0, new THREE.Color(1, 1, 1));
    this.container.add(this.leafInst);

    for (let i = 0; i < LEAF_POOL_COUNT; i++) {
      this.leaves.push({
        absX: (hash1D(i * 1.3) - 0.5) * 60,
        absY: 2.0,
        absZ: -hash1D(i * 2.7) * 200,
        vx: 0,
        vy: 0,
        vz: 0,
        rotPhase: hash1D(i * 3.1) * Math.PI * 2,
        rotSpeed: 2.5 + hash1D(i * 4.7) * 5.0,
        scale: 0.75 + hash1D(i * 5.9) * 0.9,
        seed: hash1D(i * 7.3),
      });
    }

    // 2. Soaring Birds & Seagulls (vertex shader wing flap)
    this.birdGeo = buildSculptedBirdGeometry();
    this.birdPhaseAttr = new THREE.InstancedBufferAttribute(new Float32Array(BIRD_POOL_COUNT), 1);
    this.birdGeo.setAttribute('aWingPhase', this.birdPhaseAttr);

    this.birdMat = new THREE.ShaderMaterial({
      side: THREE.DoubleSide,
      transparent: true,
      uniforms: {
        uTime: WorldEnvironmentState.uniforms.uTime,
        uNightFactor: WorldEnvironmentState.uniforms.uNightFactor,
        uSunColor: WorldEnvironmentState.uniforms.uSunColor,
        uSkyColor: WorldEnvironmentState.uniforms.uSkyHorizonColor,
      },
      vertexShader: /* glsl */ `
        attribute float aWingPhase;
        uniform float uTime;
        varying vec3 vColor;
        varying float vDistAlpha;

        void main() {
          #ifdef USE_INSTANCING_COLOR
            vColor = instanceColor;
          #else
            vColor = vec3(1.0);
          #endif
          vec3 p = position;
          float span = abs(p.x);
          if (span > 0.08) {
            // Burst flapping alternating with smooth thermal glides
            float cycle = sin(uTime * 0.45 + aWingPhase * 2.3);
            float flapAmp = smoothstep(-0.2, 0.35, cycle);
            float flap = sin(uTime * 7.8 + aWingPhase * 6.2831) * 0.34 * flapAmp + 0.06 * (1.0 - flapAmp);
            p.y += flap * span;
          }

          vec4 mvPos = modelViewMatrix * instanceMatrix * vec4(p, 1.0);
          float dist = length(mvPos.xyz);
          vDistAlpha = 1.0 - smoothstep(210.0, 420.0, dist);
          gl_Position = projectionMatrix * mvPos;
        }
      `,
      fragmentShader: /* glsl */ `
        uniform float uNightFactor;
        uniform vec3 uSunColor;
        uniform vec3 uSkyColor;
        varying vec3 vColor;
        varying float vDistAlpha;

        void main() {
          float dayFade = 1.0 - smoothstep(0.55, 0.85, uNightFactor);
          float alpha = vDistAlpha * dayFade;
          if (alpha <= 0.02) discard;
          vec3 lit = vColor * mix(uSkyColor * 0.85 + uSunColor * 0.45, vec3(0.18), uNightFactor);
          gl_FragColor = vec4(lit, alpha);
        }
      `,
    });

    this.birdInst = new THREE.InstancedMesh(this.birdGeo, this.birdMat, BIRD_POOL_COUNT);
    this.birdInst.frustumCulled = false;
    this.birdInst.setColorAt(0, new THREE.Color(1, 1, 1));
    this.container.add(this.birdInst);

    const phases = this.birdPhaseAttr.array as Float32Array;
    for (let i = 0; i < BIRD_POOL_COUNT; i++) {
      phases[i] = hash1D(i * 11.7);
      this.birds.push({
        centerAbsX: (hash1D(i * 2.3) - 0.5) * 90,
        centerAbsZ: -80 - i * 28,
        altitudeAboveGround: 22 + hash1D(i * 4.1) * 40,
        orbitRadius: 16 + hash1D(i * 6.7) * 26,
        angularSpeed: (0.28 + hash1D(i * 8.3) * 0.25) * (i % 2 === 0 ? 1 : -1),
        angle: hash1D(i * 9.1) * Math.PI * 2,
        wingPhase: phases[i],
        scale: 0.75 + hash1D(i * 13.3) * 0.55,
        isGull: i % 2 === 0,
      });
    }
    this.birdPhaseAttr.needsUpdate = true;

    // 3. High-Altitude Aircraft Contrails
    this.contrailGeo = new THREE.PlaneGeometry(420, 26);
    this.contrailGeo.rotateX(-Math.PI / 2);
    this.contrailTex = buildContrailTexture();
    this.contrailMat = new THREE.MeshBasicMaterial({
      map: this.contrailTex,
      transparent: true,
      depthWrite: false,
      opacity: 0.58,
      side: THREE.DoubleSide,
      fog: false,
    });
    this.contrailInst = new THREE.InstancedMesh(this.contrailGeo, this.contrailMat, CONTRAIL_COUNT);
    this.contrailInst.frustumCulled = false;
    this.contrailInst.renderOrder = 1;
    this.container.add(this.contrailInst);

    for (let i = 0; i < CONTRAIL_COUNT; i++) {
      this.contrails.push({
        relX: (i - 1.5) * 520 + (hash1D(i * 3.7) - 0.5) * 240,
        relY: 880 + i * 110,
        relZ: -900 - i * 480,
        headingRad: 0.35 + (hash1D(i * 5.3) - 0.5) * 1.4,
        speedMs: 14 + i * 2.5,
        length: 0.85 + hash1D(i * 9.7) * 0.5,
      });
    }

    // 4. Vertex-Animated Swaying Fabric Flags synced to uWindDirection & uWindSpeed
    // Mast is at local x=0, cloth flies out to +x=2.2
    this.flagGeo = new THREE.PlaneGeometry(2.2, 1.25, 12, 6);
    this.flagGeo.translate(1.1, 0, 0);

    this.flagColorAttr = new THREE.InstancedBufferAttribute(new Float32Array(MAX_FLAGS * 3), 3);
    this.flagPhaseAttr = new THREE.InstancedBufferAttribute(new Float32Array(MAX_FLAGS), 1);
    this.flagGeo.setAttribute('aFlagColor', this.flagColorAttr);
    this.flagGeo.setAttribute('aFlagPhase', this.flagPhaseAttr);

    this.flagMat = new THREE.ShaderMaterial({
      side: THREE.DoubleSide,
      uniforms: {
        uTime: WorldEnvironmentState.uniforms.uTime,
        uWindDirection: WorldEnvironmentState.uniforms.uWindDirection,
        uWindSpeed: WorldEnvironmentState.uniforms.uWindSpeed,
        uWindGustPhase: WorldEnvironmentState.uniforms.uWindGustPhase,
        uSunColor: WorldEnvironmentState.uniforms.uSunColor,
        uNightFactor: WorldEnvironmentState.uniforms.uNightFactor,
      },
      vertexShader: /* glsl */ `
        attribute vec3 aFlagColor;
        attribute float aFlagPhase;

        uniform float uTime;
        uniform vec2 uWindDirection;
        uniform float uWindSpeed;
        uniform float uWindGustPhase;

        varying vec2 vUv;
        varying vec3 vColor;
        varying float vShade;

        void main() {
          vUv = uv;
          vColor = aFlagColor;

          // Flag cloth pins at uv.x = 0 (x = 0) and billows downwind toward uv.x = 1
          vec2 windDir = normalize(uWindDirection + vec2(1e-5));
          float u = uv.x;
          float speedFreq = 5.5 + uWindSpeed * 9.5;
          float wave1 = sin(u * 8.5 - uTime * speedFreq + aFlagPhase * 6.2831);
          float wave2 = cos(u * 14.0 - uWindGustPhase * 3.8 + uv.y * 2.4 + aFlagPhase * 3.14);

          float flutterAmp = (0.08 + uWindSpeed * 0.24) * u;
          float lateralWave = (wave1 * 0.72 + wave2 * 0.28) * flutterAmp;
          float droop = (1.0 - clamp(uWindSpeed * 1.25, 0.2, 1.0)) * 0.35 * u * u;

          // Orient +X strictly downwind (windDir.x, windDir.y -> X, Z)
          vec3 anchorWorld = (modelMatrix * instanceMatrix * vec4(0.0, 0.0, 0.0, 1.0)).xyz;
          float scaleY = length(instanceMatrix[1].xyz);
          float scaleX = length(instanceMatrix[0].xyz);

          float distAlong = position.x * scaleX;
          vec2 perp = vec2(-windDir.y, windDir.x);

          vec3 worldPos = anchorWorld;
          worldPos.x += windDir.x * distAlong + perp.x * lateralWave;
          worldPos.z += windDir.y * distAlong + perp.y * lateralWave;
          worldPos.y += position.y * scaleY - droop + sin(u * 6.0 - uTime * 4.5 + aFlagPhase) * 0.05 * u * uWindSpeed;

          vShade = 0.78 + 0.22 * wave1;
          gl_Position = projectionMatrix * viewMatrix * vec4(worldPos, 1.0);
        }
      `,
      fragmentShader: /* glsl */ `
        uniform vec3 uSunColor;
        uniform float uNightFactor;
        varying vec2 vUv;
        varying vec3 vColor;
        varying float vShade;

        void main() {
          // Subtle horizontal stripe detail on flags
          float stripe = step(0.18, vUv.y) * step(vUv.y, 0.82);
          vec3 col = mix(vColor * 0.72, vColor, stripe);
          vec3 lit = col * vShade * mix(vec3(0.82) + uSunColor * 0.35, vec3(0.24), uNightFactor);
          gl_FragColor = vec4(lit, 1.0);
        }
      `,
    });

    this.flagInst = new THREE.InstancedMesh(this.flagGeo, this.flagMat, MAX_FLAGS);
    this.flagInst.count = 0;
    this.flagInst.frustumCulled = false;
    this.container.add(this.flagInst);
  }

  public onOriginShift(shift: THREE.Vector3): void {
    this.originSync.recordOriginShift(shift);
  }

  public reset(): void {
    this.originSync.reset();
    for (let i = 0; i < this.leaves.length; i++) {
      this.leaves[i].absZ = 99999; // Force instant scatter around camera on next update
    }
    for (let i = 0; i < this.birds.length; i++) {
      this.birds[i].centerAbsZ = 99999;
    }
  }

  public getDrawCallCount(): number {
    let calls = 0;
    if (this.leafInst.visible && this.leafInst.count > 0) calls++;
    if (this.birdInst.visible && this.birdInst.count > 0) calls++;
    if (this.contrailInst.visible && this.contrailInst.count > 0) calls++;
    if (this.flagInst.visible && this.flagInst.count > 0) calls++;
    return calls;
  }

  public update(
    dt: number,
    cameraPosLocal: THREE.Vector3,
    landmarkFlags: ReadonlyArray<LandmarkFlagAnchor> = []
  ): void {
    this.originSync.syncWithEnvironment(() => {});

    const safeDt = Math.min(0.05, Math.max(0.001, dt));
    const uEnv = WorldEnvironmentState.uniforms;
    const worldOffset = this.originSync.worldOffset;
    const camAbsX = cameraPosLocal.x + worldOffset.x;
    const camAbsZ = cameraPosLocal.z + worldOffset.z;
    const windX = uEnv.uWindDirection.value.x;
    const windZ = uEnv.uWindDirection.value.y;
    const windSpeed = uEnv.uWindSpeed.value;
    const timeSec = uEnv.uTime.value;
    const night = uEnv.uNightFactor.value;

    const camRoad = getRoadSampleAtZ(camAbsZ, this.tmpRoad);
    const camBiome = getBiomeBlend(camAbsZ, this.tmpBiome);

    // 1. Update Wind-Blown Leaves & Desert Dust Wisps
    const inTunnel = camRoad.isTunnel;
    const leafVis = !inTunnel && !this.delegatedBirdsAndLeaves;
    this.leafInst.visible = leafVis;
    if (leafVis) {
      const playerAbsX = uEnv.uPlayerPosition.value.x + worldOffset.x;
      const playerAbsZ = uEnv.uPlayerPosition.value.z + worldOffset.z;
      const playerSpeed = uEnv.uPlayerSpeedMps.value;

      for (let i = 0; i < LEAF_POOL_COUNT; i++) {
        const lf = this.leaves[i];
        const relZ = lf.absZ - camAbsZ;
        const relX = lf.absX - camAbsX;

        if (relZ > 45 || relZ < -230 || Math.abs(relX) > 65) {
          // Respawn ahead of camera along road corridor
          const spawnZ = camAbsZ - (-25 + hash1D(lf.seed * 31.7 + timeSec * 0.13) * 235);
          const sp = getRoadSampleAtZ(spawnZ, this.tmpRoad);
          const spBiome = getBiomeBlend(spawnZ, this.tmpBiome);
          // Keep wind leaves near shoulder/trees (never floating above open coastal ocean!)
          const latMin = spBiome.coastal > 0.35 ? -16 : -15;
          const latMax = spBiome.coastal > 0.35 ? 2.5 : 15;
          const lat = latMin + hash1D(lf.seed * 19.3 + i) * (latMax - latMin);
          lf.absX = sp.pos.x + sp.right.x * lat;
          lf.absZ = sp.pos.z + sp.right.z * lat;
          const terrSpawn = getTerrainHeight(lf.absX, lf.absZ, this.tmpTerrain);
          const groundBase = terrSpawn.onRoad ? sp.pos.y : Math.max(COASTAL_OCEAN_Y + 2.0, terrSpawn.height);
          lf.absY = groundBase + 0.18 + hash1D(lf.seed * 7.1 + i) * 2.4;
          lf.vx = 0;
          lf.vy = 0;
          lf.vz = 0;
        }

        const isDesert = camBiome.desert > 0.45;
        const driftSpeed = (isDesert ? 10.5 : 6.0) * (0.4 + windSpeed);
        const swirl = Math.sin(timeSec * 2.2 + lf.rotPhase) * 1.6;

        lf.vx = THREE.MathUtils.lerp(lf.vx, windX * driftSpeed + swirl, 2.4 * safeDt);
        lf.vz = THREE.MathUtils.lerp(lf.vz, windZ * driftSpeed - swirl * 0.5, 2.4 * safeDt);
        lf.vy = THREE.MathUtils.lerp(
          lf.vy,
          (isDesert ? 0.12 : -0.32) + Math.sin(timeSec * 3.1 + lf.rotPhase) * 0.55,
          2.0 * safeDt
        );

        // Player aerodynamic wake kick-up when passing close at high speed
        const dxP = lf.absX - playerAbsX;
        const dzP = lf.absZ - playerAbsZ;
        const distPSq = dxP * dxP + dzP * dzP;
        if (distPSq < 36 && playerSpeed > 18) {
          const kick = (1 - Math.sqrt(distPSq) / 6.0) * Math.min(16, playerSpeed * 0.32);
          lf.vy += kick * 0.45 * safeDt * 10;
          lf.vx += (dxP >= 0 ? 1 : -1) * kick * 0.35 * safeDt * 10;
        }

        lf.absX += lf.vx * safeDt;
        lf.absY += lf.vy * safeDt;
        lf.absZ += lf.vz * safeDt;

        // Keep strictly over ground/shoulder (never hovering over open ocean void)
        const spLocal = getRoadSampleAtZ(lf.absZ, this.tmpRoad);
        const terr = getTerrainHeight(lf.absX, lf.absZ, this.tmpTerrain);
        const minY = (terr.onRoad ? spLocal.pos.y : terr.height) + 0.12;
        if (lf.absY < minY) {
          lf.absY = minY;
          lf.vy = Math.abs(lf.vy) * 0.35 + 0.35;
        }
        if (!terr.onRoad && terr.height <= COASTAL_OCEAN_Y + 0.6) {
          // Force quick respawn cleanly back along inland shoulder
          lf.absZ = camAbsZ + 999;
        }

        lf.rotPhase += lf.rotSpeed * safeDt;
        this.tmpPos.set(lf.absX - worldOffset.x, lf.absY - worldOffset.y, lf.absZ - worldOffset.z);
        this.tmpEuler.set(
          lf.rotPhase * 0.8,
          lf.rotPhase * 1.1,
          Math.sin(lf.rotPhase) * 0.9
        );
        this.tmpQuat.setFromEuler(this.tmpEuler);
        if (isDesert) {
          this.tmpScale.set(lf.scale * 1.6, lf.scale * 0.6, 1);
          this.tmpColor.setHex(lf.seed > 0.5 ? 0xbaa080 : 0xa68964);
        } else {
          this.tmpScale.set(lf.scale, lf.scale, 1);
          this.tmpColor.setHex(
            lf.seed > 0.66 ? 0x9c8254 : lf.seed > 0.33 ? 0x7a764a : 0x5c6e41
          );
        }
        this.tmpMat4.compose(this.tmpPos, this.tmpQuat, this.tmpScale);
        this.leafInst.setMatrixAt(i, this.tmpMat4);
        this.leafInst.setColorAt(i, this.tmpColor);
      }

      this.leafInst.count = LEAF_POOL_COUNT;
      this.leafInst.instanceMatrix.needsUpdate = true;
      if (this.leafInst.instanceColor) this.leafInst.instanceColor.needsUpdate = true;
    }

    // 2. Update Soaring Birds & Seagulls
    const birdVis = night < 0.82 && !inTunnel && !this.delegatedBirdsAndLeaves;
    this.birdInst.visible = birdVis;
    if (birdVis) {
      for (let i = 0; i < BIRD_POOL_COUNT; i++) {
        const b = this.birds[i];
        if (b.centerAbsZ - camAbsZ > 110 || b.centerAbsZ - camAbsZ < -420) {
          const spawnZ = camAbsZ - (90 + hash1D(i * 5.7 + timeSec * 0.03) * 280);
          const sp = getRoadSampleAtZ(spawnZ, this.tmpRoad);
          const biome = getBiomeBlend(spawnZ, this.tmpBiome);
          const lat =
            biome.coastal > 0.35
              ? 18 + hash1D(i * 8.1) * 55 // Coastline cliff & ocean thermals
              : (hash1D(i * 8.1) - 0.5) * 95;
          b.centerAbsX = sp.pos.x + sp.right.x * lat;
          b.centerAbsZ = sp.pos.z + sp.right.z * lat;
          b.isGull = biome.coastal + biome.metropolis * 0.5 > 0.4;
        }

        b.angle += b.angularSpeed * safeDt;
        const bx = b.centerAbsX + Math.cos(b.angle) * b.orbitRadius;
        const bz = b.centerAbsZ + Math.sin(b.angle) * b.orbitRadius;
        const sp = getRoadSampleAtZ(bz, this.tmpRoad);
        const by = sp.pos.y + b.altitudeAboveGround + Math.sin(timeSec * 0.8 + b.wingPhase * 6) * 2.4;

        // Tangent heading around circular thermal orbit
        const vx = -Math.sin(b.angle) * b.angularSpeed;
        const vz = Math.cos(b.angle) * b.angularSpeed;
        const heading = Math.atan2(vx, -vz);
        const bankRoll = -b.angularSpeed * 0.55;

        this.tmpPos.set(bx - worldOffset.x, by - worldOffset.y, bz - worldOffset.z);
        this.tmpEuler.set(0, -heading, bankRoll);
        this.tmpQuat.setFromEuler(this.tmpEuler);
        this.tmpScale.setScalar(b.scale);
        this.tmpMat4.compose(this.tmpPos, this.tmpQuat, this.tmpScale);
        this.birdInst.setMatrixAt(i, this.tmpMat4);

        this.tmpColor.setHex(b.isGull ? 0xf1f5f9 : 0x3b332c);
        this.birdInst.setColorAt(i, this.tmpColor);
      }

      this.birdInst.count = BIRD_POOL_COUNT;
      this.birdInst.instanceMatrix.needsUpdate = true;
      if (this.birdInst.instanceColor) this.birdInst.instanceColor.needsUpdate = true;
    }

    // 3. Update High-Altitude Aircraft Contrails (drifting calmly across upper sky relative to camera)
    const contrailOpacity = THREE.MathUtils.clamp((1 - night * 0.78) * 0.55, 0.08, 0.58);
    this.contrailMat.opacity = contrailOpacity;
    this.contrailMat.color.copy(uEnv.uSkyHorizonColor.value).lerp(new THREE.Color(0xffffff), 0.55);

    for (let i = 0; i < CONTRAIL_COUNT; i++) {
      const ct = this.contrails[i];
      ct.relX += Math.sin(ct.headingRad) * ct.speedMs * safeDt;
      ct.relZ -= Math.cos(ct.headingRad) * ct.speedMs * safeDt;
      if (ct.relZ < -2600 || Math.abs(ct.relX) > 2200) {
        ct.relZ = -850 - hash1D(i * 4.3 + timeSec) * 600;
        ct.relX = (hash1D(i * 7.9 + timeSec) - 0.5) * 1800;
      }

      this.tmpPos.set(
        cameraPosLocal.x + ct.relX,
        cameraPosLocal.y + ct.relY,
        cameraPosLocal.z + ct.relZ
      );
      this.tmpEuler.set(0, ct.headingRad - Math.PI * 0.5, 0);
      this.tmpQuat.setFromEuler(this.tmpEuler);
      this.tmpScale.set(ct.length, 1, 1);
      this.tmpMat4.compose(this.tmpPos, this.tmpQuat, this.tmpScale);
      this.contrailInst.setMatrixAt(i, this.tmpMat4);
    }
    this.contrailInst.count = CONTRAIL_COUNT;
    this.contrailInst.instanceMatrix.needsUpdate = true;

    // 4. Update Vertex-Animated Swaying Fabric Flags from LandmarksSystem Anchors
    const flagCols = this.flagColorAttr.array as Float32Array;
    const flagPhases = this.flagPhaseAttr.array as Float32Array;
    let flagCount = 0;

    for (let i = 0; i < landmarkFlags.length && flagCount < MAX_FLAGS; i++) {
      const anchor = landmarkFlags[i];
      const idx = flagCount++;
      this.tmpPos.copy(anchor.absPos).sub(worldOffset);
      this.tmpQuat.identity();
      const s = anchor.heightM / 1.25;
      this.tmpScale.set(s, s, 1);
      this.tmpMat4.compose(this.tmpPos, this.tmpQuat, this.tmpScale);
      this.flagInst.setMatrixAt(idx, this.tmpMat4);

      this.tmpColor.setHex(anchor.tintHex);
      flagCols[idx * 3] = this.tmpColor.r;
      flagCols[idx * 3 + 1] = this.tmpColor.g;
      flagCols[idx * 3 + 2] = this.tmpColor.b;
      flagPhases[idx] = hash1D(i * 3.7 + 0.5);
    }

    this.flagInst.count = flagCount;
    this.flagInst.visible = flagCount > 0;
    if (flagCount > 0) {
      this.flagInst.instanceMatrix.needsUpdate = true;
      this.flagColorAttr.needsUpdate = true;
      this.flagPhaseAttr.needsUpdate = true;
    }
  }

  public dispose(): void {
    this.container.removeFromParent();
    this.leafInst.dispose();
    this.leafGeo.dispose();
    this.leafTex.dispose();
    this.leafMat.dispose();
    this.birdInst.dispose();
    this.birdGeo.dispose();
    this.birdMat.dispose();
    this.contrailInst.dispose();
    this.contrailGeo.dispose();
    this.contrailTex.dispose();
    this.contrailMat.dispose();
    this.flagInst.dispose();
    this.flagGeo.dispose();
    this.flagMat.dispose();
  }
}
