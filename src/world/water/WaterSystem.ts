import * as THREE from 'three';
import { WorldEnvironmentState } from '../WorldEnvironmentState';
import {
  COASTAL_OCEAN_Y,
  getBiomeBlend,
  getRoadSampleAtZ,
  getTerrainHeight,
  type BiomeWeights,
  type TerrainSample,
  type WorldRoadSample,
} from '../WorldQuery';

const OCEAN_STEP_Z_M = 80;
const OCEAN_AHEAD_M = 1200;
const OCEAN_BEHIND_M = 320;
const OCEAN_GRID_Z = 48;

// Adaptive lateral offsets relative to highway centerline (dense near cliff/beach shoreline, vast out to horizon)
const OCEAN_LAT_OFFSETS: readonly number[] = [
  -40, -10, 4, 12, 20, 28, 36, 46, 58, 72, 90, 115, 145, 185, 240, 320, 440, 620, 880, 1250, 1800,
];

function clampByte(v: number): number {
  const n = Math.round(v);
  return n < 0 ? 0 : n > 255 ? 255 : n;
}

/**
 * Generates a tileable 256x256 procedural water wave normal map.
 */
function createWaterNormalTexture(): THREE.DataTexture {
  const size = 256;
  const h = new Float32Array(size * size);
  for (let y = 0; y < size; y++) {
    const v = (y / size) * Math.PI * 2;
    for (let x = 0; x < size; x++) {
      const u = (x / size) * Math.PI * 2;
      const w1 = Math.sin(u * 2 + v * 3) * 0.35 + Math.cos(u * 5 - v * 2) * 0.25;
      const w2 = Math.sin(u * 7 + v * 9 + 1.1) * 0.16 + Math.cos(u * 11 - v * 8) * 0.12;
      const w3 = Math.sin(u * 17 + v * 13) * 0.07 + Math.cos(u * 21 - v * 19) * 0.05;
      h[y * size + x] = w1 + w2 + w3;
    }
  }

  const data = new Uint8Array(size * size * 4);
  const strength = 1.9;
  for (let y = 0; y < size; y++) {
    const ym = (y - 1 + size) % size;
    const yp = (y + 1) % size;
    for (let x = 0; x < size; x++) {
      const xm = (x - 1 + size) % size;
      const xp = (x + 1) % size;
      const dx = (h[y * size + xm] - h[y * size + xp]) * strength;
      const dy = (h[ym * size + x] - h[yp * size + x]) * strength;
      const inv = 1 / Math.sqrt(dx * dx + dy * dy + 1);
      const p = (y * size + x) * 4;
      data[p] = clampByte((dx * inv * 0.5 + 0.5) * 255);
      data[p + 1] = clampByte((dy * inv * 0.5 + 0.5) * 255);
      data[p + 2] = clampByte((inv * 0.5 + 0.5) * 255);
      data[p + 3] = 255;
    }
  }

  const tex = new THREE.DataTexture(data, size, size, THREE.RGBAFormat, THREE.UnsignedByteType);
  tex.wrapS = THREE.RepeatWrapping;
  tex.wrapT = THREE.RepeatWrapping;
  tex.magFilter = THREE.LinearFilter;
  tex.minFilter = THREE.LinearMipmapLinearFilter;
  tex.generateMipmaps = true;
  tex.colorSpace = THREE.NoColorSpace;
  tex.needsUpdate = true;
  return tex;
}

const WATER_VERTEX_SHADER = /* glsl */ `
  uniform float uTime;
  uniform vec3 uWorldOffset;
  uniform vec2 uWindDirection;
  uniform float uWindSpeed;
  uniform float uWaveScale;

  attribute float aTerrainDelta; // terrainHeight - waterY (negative = deep water, ~0 = shoreline)

  varying vec3 vLocalWorldPos;
  varying vec3 vAbsWorldPos;
  varying float vTerrainDelta;
  varying float vViewDist;

  void main() {
    vec4 baseWorld = modelMatrix * vec4(position, 1.0);
    vec2 absXZ = baseWorld.xz + uWorldOffset.xz;

    // Gentle swell damped near shoreline so waves don't clip sharply through sand
    float shoreDamp = clamp((-aTerrainDelta) * 0.35, 0.0, 1.0);
    float swellA = sin(absXZ.x * 0.032 + absXZ.y * 0.018 - uTime * 1.45);
    float swellB = cos(absXZ.x * 0.055 - absXZ.y * 0.042 + uTime * 1.9);
    float waveY = (swellA * 0.22 + swellB * 0.11) * uWaveScale * shoreDamp * (0.65 + uWindSpeed * 0.65);

    vec3 dispPos = vec3(position.x, position.y + waveY, position.z);
    vec4 wp = modelMatrix * vec4(dispPos, 1.0);
    vLocalWorldPos = wp.xyz;
    vAbsWorldPos = wp.xyz + uWorldOffset;
    vTerrainDelta = aTerrainDelta;

    vec4 mvPos = viewMatrix * wp;
    vViewDist = length(mvPos.xyz);
    gl_Position = projectionMatrix * mvPos;
  }
`;

const WATER_FRAGMENT_SHADER = /* glsl */ `
  uniform float uTime;
  uniform vec3 uWorldOffset;
  uniform vec2 uWindDirection;
  uniform float uWindSpeed;
  uniform vec3 uSunDirection;
  uniform vec3 uSunColor;
  uniform vec3 uSkyZenithColor;
  uniform vec3 uSkyHorizonColor;
  uniform vec3 uFogColor;
  uniform float uFogDensity;
  uniform float uNightFactor;
  uniform float uWaterOpacity;
  uniform float uIsRiver;
  uniform vec2 uFlowDir;
  uniform sampler2D uWaveNormalMap;

  varying vec3 vLocalWorldPos;
  varying vec3 vAbsWorldPos;
  varying float vTerrainDelta;
  varying float vViewDist;

  float wHash12(vec2 p) {
    vec3 p3 = fract(vec3(p.xyx) * 0.1031);
    p3 += dot(p3, p3.yzx + 33.33);
    return fract((p3.x + p3.y) * p3.z);
  }

  float wNoise(vec2 p) {
    vec2 i = floor(p);
    vec2 f = fract(p);
    vec2 u = f * f * (3.0 - 2.0 * f);
    return mix(
      mix(wHash12(i), wHash12(i + vec2(1.0, 0.0)), u.x),
      mix(wHash12(i + vec2(0.0, 1.0)), wHash12(i + vec2(1.0, 1.0)), u.x),
      u.y
    );
  }

  vec3 srgbLin(vec3 c) {
    return pow(max(c, vec3(0.0)), vec3(2.2));
  }

  void main() {
    if (uWaterOpacity <= 0.01) discard;

    // Feather water softly right up to dry sand / riverbank contour
    float edgeAlpha = smoothstep(0.42, -0.35, vTerrainDelta) * uWaterOpacity;
    if (edgeAlpha <= 0.01) discard;

    vec2 absXZ = vLocalWorldPos.xz + uWorldOffset.xz;
    vec2 flow = uIsRiver > 0.5 ? uFlowDir * 0.08 : uWindDirection * (0.014 + uWindSpeed * 0.018);

    // Dual scrolling normal waves
    vec2 uvA = absXZ * 0.036 + flow * uTime;
    vec2 uvB = absXZ * 0.082 - vec2(flow.y, -flow.x) * uTime * 1.15 + vec2(0.37, 0.71);
    vec3 nA = texture2D(uWaveNormalMap, uvA).xyz * 2.0 - 1.0;
    vec3 nB = texture2D(uWaveNormalMap, uvB).xyz * 2.0 - 1.0;

    float normalStrength = uIsRiver > 0.5 ? 0.52 : 0.38;
    vec3 N = normalize(vec3(
      (nA.x + nB.x) * normalStrength,
      1.0,
      (nA.y + nB.y) * normalStrength
    ));

    vec3 V = normalize(cameraPosition - vLocalWorldPos);
    vec3 L = normalize(uSunDirection);
    vec3 R = reflect(-V, N);

    // Fresnel sky reflection (Schlick)
    float ndotv = max(0.0, dot(N, V));
    float fresnel = 0.02 + 0.98 * pow(1.0 - ndotv, 5.0);
    fresnel = clamp(fresnel * 1.05, 0.04, 0.94);

    vec3 skyReflect = mix(uSkyHorizonColor, uSkyZenithColor, pow(clamp(R.y, 0.0, 1.0), 0.55));
    // Solar / lunar crisp specular glitter path
    float specPow = mix(140.0, 260.0, 1.0 - uNightFactor * 0.5);
    float spec = pow(max(0.0, dot(R, L)), specPow) * (uIsRiver > 0.5 ? 1.4 : 2.6);
    vec3 specCol = uSunColor * spec * (1.0 - uNightFactor * 0.65);

    // Deep water color #0B2E38 -> coastal turquoise shallows
    vec3 deepWater = srgbLin(vec3(0.043, 0.180, 0.220)); // #0B2E38
    vec3 shallowWater = uIsRiver > 0.5
      ? srgbLin(vec3(0.095, 0.285, 0.305))
      : srgbLin(vec3(0.110, 0.385, 0.425));

    float depth = max(0.0, -vTerrainDelta);
    float shallowMix = exp(-depth * 0.32);
    vec3 waterBody = mix(deepWater, shallowWater, shallowMix);
    waterBody *= mix(0.28, 1.0, 1.0 - uNightFactor * 0.72) + uSunColor * 0.12 * max(0.0, dot(N, L));

    vec3 surfaceCol = mix(waterBody, skyReflect, fresnel) + specCol;

    // Shoreline white surf foam near terrain contours: abs(terrainHeight - waterY)
    float shoreContour = abs(vTerrainDelta);
    float foamNoise = wNoise(absXZ * 0.24 + flow * uTime * 1.4) * 0.6 + wNoise(absXZ * 0.65 - uTime * 0.35) * 0.4;

    float surfBand = 0.0;
    if (shoreContour < 2.6) {
      float waveCrest = 0.5 + 0.5 * sin(shoreContour * 3.8 - uTime * 2.9 + foamNoise * 3.2);
      float nearContact = smoothstep(1.35, 0.05, shoreContour);
      float outerCrest = smoothstep(2.6, 0.6, shoreContour) * smoothstep(0.56, 0.92, waveCrest);
      surfBand = clamp((nearContact * 0.85 + outerCrest * 0.72) * smoothstep(0.32, 0.74, foamNoise), 0.0, 1.0);
    }

    // Extra whitewater rapids on fast canyon rivers
    if (uIsRiver > 0.5) {
      float rapidMask = smoothstep(0.68, 0.92, wNoise(absXZ * 0.19 - uFlowDir * uTime * 2.2));
      surfBand = max(surfBand, rapidMask * 0.52);
    }

    vec3 foamColor = mix(srgbLin(vec3(0.86, 0.91, 0.95)), uSunColor * 0.95 + vec3(0.25), 0.22 * (1.0 - uNightFactor));
    foamColor *= mix(1.0, 0.32, uNightFactor);
    surfaceCol = mix(surfaceCol, foamColor, surfBand * 0.92);

    // Exponential distance atmospheric fog matching Three.js FogExp2
    float fogFactor = 1.0 - exp(-uFogDensity * uFogDensity * vViewDist * vViewDist);
    surfaceCol = mix(surfaceCol, uFogColor, clamp(fogFactor, 0.0, 1.0));

    gl_FragColor = vec4(surfaceCol, clamp(edgeAlpha + surfBand * 0.5, 0.0, 1.0));
    #include <tonemapping_fragment>
    #include <colorspace_fragment>
  }
`;

const tmpBiome: BiomeWeights = {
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

const tmpAheadBiome: BiomeWeights = { ...tmpBiome };

const tmpRoad: WorldRoadSample = {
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

const tmpSample: TerrainSample = {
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

interface ActiveBridgeZone {
  centerAbsZ: number;
  centerAbsX: number;
  riverY: number;
  flowDirX: number;
  flowDirZ: number;
}

export class WaterSystem {
  public readonly container = new THREE.Group();

  private readonly waveNormalTex: THREE.DataTexture;
  private readonly oceanGeo: THREE.BufferGeometry;
  private readonly oceanMat: THREE.ShaderMaterial;
  private readonly oceanMesh: THREE.Mesh;

  private readonly riverGeos: THREE.BufferGeometry[] = [];
  private readonly riverMats: THREE.ShaderMaterial[] = [];
  private readonly riverMeshes: THREE.Mesh[] = [];

  private lastOceanStepZ = Number.NaN;
  private lastRiverKey = '';
  private activeRiverCount = 0;

  constructor() {
    this.container.name = 'WaterSystem';
    this.waveNormalTex = createWaterNormalTexture();

    // 1. Coastal Ocean Mesh
    this.oceanGeo = new THREE.BufferGeometry();
    this.oceanMat = new THREE.ShaderMaterial({
      transparent: true,
      depthWrite: true,
      side: THREE.FrontSide,
      fog: false,
      uniforms: {
        uTime: WorldEnvironmentState.uniforms.uTime,
        uWorldOffset: WorldEnvironmentState.uniforms.uWorldOffset,
        uWindDirection: WorldEnvironmentState.uniforms.uWindDirection,
        uWindSpeed: WorldEnvironmentState.uniforms.uWindSpeed,
        uSunDirection: WorldEnvironmentState.uniforms.uSunDirection,
        uSunColor: WorldEnvironmentState.uniforms.uSunColor,
        uSkyZenithColor: WorldEnvironmentState.uniforms.uSkyZenithColor,
        uSkyHorizonColor: WorldEnvironmentState.uniforms.uSkyHorizonColor,
        uFogColor: WorldEnvironmentState.uniforms.uFogColor,
        uFogDensity: WorldEnvironmentState.uniforms.uFogDensity,
        uNightFactor: WorldEnvironmentState.uniforms.uNightFactor,
        uWaveNormalMap: { value: this.waveNormalTex },
        uWaveScale: { value: 1.0 },
        uWaterOpacity: { value: 1.0 },
        uIsRiver: { value: 0.0 },
        uFlowDir: { value: new THREE.Vector2(1, 0) },
      },
      vertexShader: WATER_VERTEX_SHADER,
      fragmentShader: WATER_FRAGMENT_SHADER,
    });
    this.oceanMesh = new THREE.Mesh(this.oceanGeo, this.oceanMat);
    this.oceanMesh.frustumCulled = false;
    this.oceanMesh.renderOrder = 2;
    this.container.add(this.oceanMesh);

    // 2. Two Pooled Canyon/Gorge River Meshes for Bridge Zones
    for (let i = 0; i < 2; i++) {
      const geo = new THREE.BufferGeometry();
      const mat = new THREE.ShaderMaterial({
        transparent: true,
        depthWrite: true,
        side: THREE.FrontSide,
        fog: false,
        uniforms: {
          uTime: WorldEnvironmentState.uniforms.uTime,
          uWorldOffset: WorldEnvironmentState.uniforms.uWorldOffset,
          uWindDirection: WorldEnvironmentState.uniforms.uWindDirection,
          uWindSpeed: WorldEnvironmentState.uniforms.uWindSpeed,
          uSunDirection: WorldEnvironmentState.uniforms.uSunDirection,
          uSunColor: WorldEnvironmentState.uniforms.uSunColor,
          uSkyZenithColor: WorldEnvironmentState.uniforms.uSkyZenithColor,
          uSkyHorizonColor: WorldEnvironmentState.uniforms.uSkyHorizonColor,
          uFogColor: WorldEnvironmentState.uniforms.uFogColor,
          uFogDensity: WorldEnvironmentState.uniforms.uFogDensity,
          uNightFactor: WorldEnvironmentState.uniforms.uNightFactor,
          uWaveNormalMap: { value: this.waveNormalTex },
          uWaveScale: { value: 0.25 },
          uWaterOpacity: { value: 1.0 },
          uIsRiver: { value: 1.0 },
          uFlowDir: { value: new THREE.Vector2(1, 0) },
        },
        vertexShader: WATER_VERTEX_SHADER,
        fragmentShader: WATER_FRAGMENT_SHADER,
      });
      const mesh = new THREE.Mesh(geo, mat);
      mesh.visible = false;
      mesh.frustumCulled = false;
      mesh.renderOrder = 2;
      this.container.add(mesh);
      this.riverGeos.push(geo);
      this.riverMats.push(mat);
      this.riverMeshes.push(mesh);
    }
  }

  public update(cameraPos: THREE.Vector3): void {
    const worldOffset = WorldEnvironmentState.uniforms.uWorldOffset.value;
    const camAbsZ = cameraPos.z + worldOffset.z;
    const w = getBiomeBlend(camAbsZ, tmpBiome);

    // Check ocean factor across visible corridor (ahead + current)
    const aheadBiome = getBiomeBlend(camAbsZ - 650, tmpAheadBiome);
    const maxOceanFactor = Math.max(w.oceanFactor, aheadBiome.oceanFactor);

    if (maxOceanFactor > 0.02) {
      this.oceanMesh.visible = true;
      this.oceanMat.uniforms.uWaterOpacity.value = THREE.MathUtils.smoothstep(maxOceanFactor, 0.02, 0.22);

      const snappedZ = Math.round(camAbsZ / OCEAN_STEP_Z_M) * OCEAN_STEP_Z_M;
      if (snappedZ !== this.lastOceanStepZ) {
        this.lastOceanStepZ = snappedZ;
        this.rebuildOceanGeometry(snappedZ, worldOffset);
      }
    } else {
      this.oceanMesh.visible = false;
    }

    this.updateBridgeRivers(camAbsZ, worldOffset);
  }

  private rebuildOceanGeometry(anchorAbsZ: number, worldOffset: THREE.Vector3): void {
    const cols = OCEAN_LAT_OFFSETS.length;
    const rows = OCEAN_GRID_Z + 1;
    const totalVerts = cols * rows;

    const positions = new Float32Array(totalVerts * 3);
    const deltas = new Float32Array(totalVerts);
    const indices: number[] = [];

    const startAbsZ = anchorAbsZ + OCEAN_BEHIND_M;
    const totalSpanZ = OCEAN_AHEAD_M + OCEAN_BEHIND_M;
    const dz = totalSpanZ / OCEAN_GRID_Z;

    const anchorRoad = getRoadSampleAtZ(anchorAbsZ, tmpRoad);
    const anchorAbsX = anchorRoad.pos.x;

    for (let r = 0; r < rows; r++) {
      const absZ = startAbsZ - r * dz;
      const sp = getRoadSampleAtZ(absZ, tmpRoad);
      const localZ = absZ - anchorAbsZ;

      for (let c = 0; c < cols; c++) {
        const lat = OCEAN_LAT_OFFSETS[c];
        const absX = sp.pos.x + sp.right.x * lat;
        const localX = absX - anchorAbsX;
        const vi = r * cols + c;

        positions[vi * 3] = localX;
        positions[vi * 3 + 1] = COASTAL_OCEAN_Y;
        positions[vi * 3 + 2] = localZ;

        // Sample exact terrain contour near shoreline for white surf foam; deep sea stays -32m
        if (lat < 250) {
          const ts = getTerrainHeight(absX, absZ, tmpSample);
          deltas[vi] = ts.height - COASTAL_OCEAN_Y;
        } else {
          deltas[vi] = -32.0;
        }
      }
    }

    for (let r = 0; r < OCEAN_GRID_Z; r++) {
      for (let c = 0; c < cols - 1; c++) {
        const a = r * cols + c;
        const b = a + 1;
        const d = (r + 1) * cols + c;
        const e = d + 1;
        indices.push(a, b, d, b, e, d);
      }
    }

    this.oceanGeo.setAttribute('position', new THREE.BufferAttribute(positions, 3));
    this.oceanGeo.setAttribute('aTerrainDelta', new THREE.BufferAttribute(deltas, 1));
    this.oceanGeo.setIndex(indices);
    this.oceanGeo.computeBoundingSphere();

    this.oceanMesh.position.set(anchorAbsX - worldOffset.x, 0, anchorAbsZ - worldOffset.z);
  }

  private updateBridgeRivers(camAbsZ: number, worldOffset: THREE.Vector3): void {
    // Scan [-300m .. +1100m] for active WorldQuery bridge gorges (spaced every ~1,450m)
    const minAbsZ = camAbsZ - 1100;
    const maxAbsZ = camAbsZ + 300;
    const zones: ActiveBridgeZone[] = [];

    const step = 40;
    const scanStart = Math.floor(minAbsZ / step) * step;
    let inZone = false;
    let bestDepth = 0;
    let bestZ = 0;

    for (let z = scanStart; z <= maxAbsZ; z += step) {
      const sp = getRoadSampleAtZ(z, tmpRoad);
      if (sp.isBridge && sp.bridgeGorgeDepth > 0.45) {
        if (!inZone || sp.bridgeGorgeDepth > bestDepth) {
          inZone = true;
          bestDepth = sp.bridgeGorgeDepth;
          bestZ = z;
        }
      } else if (inZone) {
        const peak = getRoadSampleAtZ(bestZ, tmpRoad);
        zones.push({
          centerAbsZ: bestZ,
          centerAbsX: peak.pos.x,
          riverY: peak.pos.y - 16.8 * peak.bridgeGorgeDepth,
          flowDirX: peak.right.x,
          flowDirZ: peak.right.z,
        });
        inZone = false;
        bestDepth = 0;
      }
    }
    if (inZone) {
      const peak = getRoadSampleAtZ(bestZ, tmpRoad);
      zones.push({
        centerAbsZ: bestZ,
        centerAbsX: peak.pos.x,
        riverY: peak.pos.y - 16.8 * peak.bridgeGorgeDepth,
        flowDirX: peak.right.x,
        flowDirZ: peak.right.z,
      });
    }

    const riverKey = zones.map((z) => Math.round(z.centerAbsZ / 40)).join(',');
    this.activeRiverCount = Math.min(zones.length, this.riverMeshes.length);

    if (riverKey === this.lastRiverKey) return;
    this.lastRiverKey = riverKey;

    for (let i = 0; i < this.riverMeshes.length; i++) {
      const mesh = this.riverMeshes[i];
      if (i >= zones.length) {
        mesh.visible = false;
        continue;
      }

      const z = zones[i];
      const geo = this.riverGeos[i];
      const segsW = 24;
      const segsL = 16;
      const halfSpanW = 140; // across canyon laterally
      const halfSpanL = 62; // along highway Z inside gorge

      const cols = segsW + 1;
      const rows = segsL + 1;
      const verts = cols * rows;
      const pos = new Float32Array(verts * 3);
      const delta = new Float32Array(verts);
      const idx: number[] = [];

      for (let r = 0; r < rows; r++) {
        const fz = (r / segsL) * 2 - 1;
        const dz = fz * halfSpanL;
        for (let c = 0; c < cols; c++) {
          const fx = (c / segsW) * 2 - 1;
          const dx = fx * halfSpanW;
          const vi = r * cols + c;
          const absX = z.centerAbsX + z.flowDirX * dx - z.flowDirZ * dz;
          const absZ = z.centerAbsZ + z.flowDirZ * dx + z.flowDirX * dz;
          const ts = getTerrainHeight(absX, absZ, tmpSample);

          pos[vi * 3] = absX - z.centerAbsX;
          pos[vi * 3 + 1] = z.riverY;
          pos[vi * 3 + 2] = absZ - z.centerAbsZ;
          delta[vi] = ts.height - z.riverY;
        }
      }

      for (let r = 0; r < segsL; r++) {
        for (let c = 0; c < segsW; c++) {
          const a = r * cols + c;
          const b = a + 1;
          const d = (r + 1) * cols + c;
          const e = d + 1;
          idx.push(a, d, b, b, d, e);
        }
      }

      geo.setAttribute('position', new THREE.BufferAttribute(pos, 3));
      geo.setAttribute('aTerrainDelta', new THREE.BufferAttribute(delta, 1));
      geo.setIndex(idx);
      geo.computeBoundingSphere();

      (this.riverMats[i].uniforms.uFlowDir.value as THREE.Vector2)
        .set(z.flowDirX, z.flowDirZ)
        .normalize();
      mesh.position.set(z.centerAbsX - worldOffset.x, 0, z.centerAbsZ - worldOffset.z);
      mesh.visible = true;
    }
  }

  public onOriginShift(shift: THREE.Vector3): void {
    this.oceanMesh.position.sub(shift);
    for (let i = 0; i < this.riverMeshes.length; i++) {
      if (this.riverMeshes[i].visible) {
        this.riverMeshes[i].position.sub(shift);
      }
    }
  }

  public reset(): void {
    this.lastOceanStepZ = Number.NaN;
    this.lastRiverKey = '';
    this.oceanMesh.visible = false;
    for (let i = 0; i < this.riverMeshes.length; i++) {
      this.riverMeshes[i].visible = false;
    }
    this.activeRiverCount = 0;
  }

  public getStats(): { oceanActive: boolean; riverCount: number; drawCalls: number } {
    const dc = (this.oceanMesh.visible ? 1 : 0) + this.activeRiverCount;
    return {
      oceanActive: this.oceanMesh.visible,
      riverCount: this.activeRiverCount,
      drawCalls: dc,
    };
  }

  public dispose(): void {
    this.reset();
    this.container.removeFromParent();
    this.oceanGeo.dispose();
    this.oceanMat.dispose();
    for (let i = 0; i < this.riverGeos.length; i++) {
      this.riverGeos[i].dispose();
      this.riverMats[i].dispose();
    }
    this.waveNormalTex.dispose();
  }
}
