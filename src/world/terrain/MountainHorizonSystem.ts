import * as THREE from 'three';
import { WorldEnvironmentState } from '../WorldEnvironmentState';

export interface MountainRingConfig {
  radius: number;
  baseElevation: number;
  heightScale: number;
  radialDepth: number;
  fogBias: number;
}

const RING_CONFIGS: readonly MountainRingConfig[] = [
  { radius: 1200, baseElevation: -65, heightScale: 1.0, radialDepth: 280, fogBias: 0.72 },
  { radius: 2400, baseElevation: -75, heightScale: 1.48, radialDepth: 420, fogBias: 0.96 },
  { radius: 3800, baseElevation: -90, heightScale: 1.95, radialDepth: 560, fogBias: 1.24 },
];

const MOUNTAIN_VERTEX_SHADER = /* glsl */ `
  uniform vec3 uWorldOffset;
  uniform float uRingRadius;
  uniform float uHeightScale;
  uniform float uBaseElevation;

  attribute float aProfileWeight; // 0 at base skirt, 0.55 mid-slope, 1.0 crest, 0.45 outer slope

  varying vec3 vAbsWorldPos;
  varying vec3 vMtnNormal;
  varying vec4 vBiomeW;
  varying float vRidgeFrac;
  varying float vViewDist;

  float mHash12(vec2 p) {
    vec3 p3 = fract(vec3(p.xyx) * 0.1031);
    p3 += dot(p3, p3.yzx + 33.33);
    return fract((p3.x + p3.y) * p3.z);
  }

  float mNoise(vec2 p) {
    vec2 i = floor(p);
    vec2 f = fract(p);
    vec2 u = f * f * (3.0 - 2.0 * f);
    return mix(
      mix(mHash12(i), mHash12(i + vec2(1.0, 0.0)), u.x),
      mix(mHash12(i + vec2(0.0, 1.0)), mHash12(i + vec2(1.0, 1.0)), u.x),
      u.y
    );
  }

  float mFbm4(vec2 p) {
    float v = 0.0;
    float a = 0.52;
    mat2 rot = mat2(0.8, 0.6, -0.6, 0.8);
    for (int i = 0; i < 4; i++) {
      v += a * mNoise(p);
      p = rot * p * 2.05 + vec2(11.3, 19.7);
      a *= 0.5;
    }
    return v;
  }

  float mRidged3(vec2 p) {
    float v = 0.0;
    float a = 0.55;
    mat2 rot = mat2(0.8, -0.6, 0.6, 0.8);
    for (int i = 0; i < 3; i++) {
      float n = 1.0 - abs(mNoise(p) * 2.0 - 1.0);
      v += n * n * a;
      p = rot * p * 2.13 + vec2(7.1, 13.9);
      a *= 0.5;
    }
    return v;
  }

  vec4 evalBiomeWeights(float absZ) {
    float dist = max(0.0, -absZ);
    float idxF = floor(dist / 3500.0);
    float localDist = dist - idxF * 3500.0;
    float blendT = localDist > 2900.0 ? smoothstep(2900.0, 3500.0, localDist) : 0.0;

    int i0 = int(mod(idxF, 4.0));
    int i1 = int(mod(idxF + 1.0, 4.0));

    vec4 w = vec4(0.0);
    if (i0 == 0) w.x += 1.0 - blendT;
    else if (i0 == 1) w.y += 1.0 - blendT;
    else if (i0 == 2) w.z += 1.0 - blendT;
    else w.w += 1.0 - blendT;

    if (i1 == 0) w.x += blendT;
    else if (i1 == 1) w.y += blendT;
    else if (i1 == 2) w.z += blendT;
    else w.w += blendT;
    return w;
  }

  float approxRoadX(float absZ) {
    float u = max(0.0, -absZ);
    float ramp = smoothstep(90.0, 320.0, u);
    return (sin(u * 0.0026) * 84.0 + sin(u * 0.0062 + 1.1) * 32.0) * ramp;
  }

  float evalRidgeElevation(vec2 absXZ, out vec4 outBiomes, out float outOceanCut) {
    outBiomes = evalBiomeWeights(absXZ.y);
    float roadX = approxRoadX(absXZ.y);
    float latFromRoad = absXZ.x - roadX;

    // Carve smooth valley pass along highway corridor so the road winds cleanly through ridges
    float passMask = smoothstep(145.0, 420.0, abs(latFromRoad));

    // Coastal ocean side (+X east of highway) stays open to the sea horizon except rare distant islands
    float rightSideOcean = smoothstep(45.0, 260.0, latFromRoad);
    outOceanCut = outBiomes.x * rightSideOcean;

    vec2 p = absXZ * 0.00085;
    float baseFbm = mFbm4(p);
    float ridge = mRidged3(p * 1.35 + vec2(3.1, -2.4));
    float detail = mFbm4(absXZ * 0.0032);

    // 1. Coastal headlands (lush coastal bluffs inland, open sea east)
    float coastH = (48.0 + baseFbm * 110.0 + ridge * 95.0) * (1.0 - outOceanCut * 0.96);

    // 2. Alpine jagged granite peaks
    float alpinePeak = pow(clamp(ridge, 0.0, 1.0), 1.35) * 310.0 + baseFbm * 130.0 + detail * 45.0;

    // 3. Metropolis skyline basin rim hills
    float metroH = 38.0 + baseFbm * 72.0 + ridge * 35.0;

    // 4. Desert flat-topped red sandstone mesas & monumental buttes
    float mesaRaw = mFbm4(absXZ * 0.0011 + vec2(9.2, 4.7)) * 0.65 + ridge * 0.35;
    float butteMask = smoothstep(0.46, 0.58, mesaRaw);
    float secondTier = smoothstep(0.66, 0.76, mesaRaw);
    float desertH = 32.0 + baseFbm * 42.0 + butteMask * 125.0 + secondTier * 68.0;

    float biomeH =
      coastH * outBiomes.x +
      alpinePeak * outBiomes.y +
      metroH * outBiomes.z +
      desertH * outBiomes.w;

    float finalH = (biomeH * uHeightScale * passMask) - outOceanCut * 85.0;
    return max(-110.0, finalH);
  }

  void main() {
    vec4 baseLocal = modelMatrix * vec4(position, 1.0);
    vec2 absXZ = baseLocal.xz + uWorldOffset.xz;

    vec4 bw;
    float oceanCut;
    float peakElev = evalRidgeElevation(absXZ, bw, oceanCut);

    // Profile blends from deep base skirt (-70m) up to peak ridge elevation
    float elev = mix(uBaseElevation, peakElev, aProfileWeight);

    // Finite-difference slope normal across ridge face
    float eps = max(24.0, uRingRadius * 0.015);
    vec4 bwTmp;
    float ocTmp;
    float hR = evalRidgeElevation(absXZ + vec2(eps, 0.0), bwTmp, ocTmp);
    float hF = evalRidgeElevation(absXZ + vec2(0.0, eps), bwTmp, ocTmp);
    vec3 slopeN = normalize(vec3(peakElev - hR, eps * 0.85, peakElev - hF));

    // Blend radial ring normal on sloped skirt with surface normal
    vec3 radialInward = normalize(vec3(-position.x, 0.45, -position.z));
    vMtnNormal = normalize(mix(radialInward, slopeN, 0.68));

    vec3 displacedLocal = vec3(position.x, elev, position.z);
    vec4 worldPos4 = modelMatrix * vec4(displacedLocal, 1.0);
    vAbsWorldPos = worldPos4.xyz + uWorldOffset;
    vBiomeW = bw;
    vRidgeFrac = clamp((elev + 10.0) / (260.0 * uHeightScale), 0.0, 1.0);

    vec4 mvPos = viewMatrix * worldPos4;
    vViewDist = length(mvPos.xyz);
    gl_Position = projectionMatrix * mvPos;
  }
`;

const MOUNTAIN_FRAGMENT_SHADER = /* glsl */ `
  uniform float uTime;
  uniform vec2 uWindDirection;
  uniform float uWindSpeed;
  uniform float uCloudCoverage;
  uniform float uCloudDensity;
  uniform float uCloudAltitudeMin;
  uniform float uCloudAltitudeMax;
  uniform vec3 uSunDirection;
  uniform vec3 uSunColor;
  uniform vec3 uSkyZenithColor;
  uniform vec3 uSkyHorizonColor;
  uniform vec3 uFogColor;
  uniform float uFogDensity;
  uniform float uNightFactor;
  uniform float uFogBias;

  varying vec3 vAbsWorldPos;
  varying vec3 vMtnNormal;
  varying vec4 vBiomeW;
  varying float vRidgeFrac;
  varying float vViewDist;

  float fHash12(vec2 p) {
    vec3 p3 = fract(vec3(p.xyx) * 0.1031);
    p3 += dot(p3, p3.yzx + 33.33);
    return fract((p3.x + p3.y) * p3.z);
  }

  float fNoise(vec2 p) {
    vec2 i = floor(p);
    vec2 f = fract(p);
    vec2 u = f * f * (3.0 - 2.0 * f);
    return mix(
      mix(fHash12(i), fHash12(i + vec2(1.0, 0.0)), u.x),
      mix(fHash12(i + vec2(0.0, 1.0)), fHash12(i + vec2(1.0, 1.0)), u.x),
      u.y
    );
  }

  vec3 srgbLin(vec3 c) {
    return pow(max(c, vec3(0.0)), vec3(2.2));
  }

  float fFbm3(vec2 p) {
    return fNoise(p) * 0.57 + fNoise(p * 2.03 + vec2(13.7, -9.2)) * 0.29 + fNoise(p * 4.11 + vec2(-5.1, 17.3)) * 0.14;
  }

  float mtnCloudTrans(vec2 absXZ, vec3 L) {
    if (uCloudCoverage <= 0.03 || uNightFactor >= 0.92) return 1.0;
    float midAlt = 0.5 * (uCloudAltitudeMin + uCloudAltitudeMax);
    float invSunY = 1.0 / max(0.18, abs(L.y));
    vec2 hitXZ = absXZ + L.xz * invSunY * midAlt;
    float advect = uTime * (22.0 + uWindSpeed * 42.0);
    vec2 sampleXZ = (hitXZ - uWindDirection * advect) * 0.00052;
    float weatherMap = fFbm3(sampleXZ);
    float anvilCell = fFbm3(sampleXZ * 2.15 + vec2(uTime * 0.012, -uTime * 0.009));
    float rawCloud = weatherMap * 0.72 + anvilCell * 0.28;
    float threshold = 1.0 - clamp(uCloudCoverage, 0.05, 0.96) * 0.88;
    float cov = clamp(smoothstep(threshold - 0.14, threshold + 0.22, rawCloud) * uCloudDensity, 0.0, 1.0);
    return 1.0 - cov * 0.58 * (1.0 - smoothstep(0.45, 0.92, uNightFactor));
  }

  void main() {
    // Discard below ocean plane when coastal ocean gap dips far down
    if (vAbsWorldPos.y < -95.0) discard;

    vec3 N = normalize(vMtnNormal);
    vec3 L = normalize(uSunDirection);
    float nDotL = max(0.0, dot(N, L));

    float rockNoise = fNoise(vAbsWorldPos.xz * 0.014);
    float slope = clamp(1.0 - N.y, 0.0, 1.0);

    // Biome ridge palettes (linear RGB)
    vec3 coastalCol = mix(srgbLin(vec3(0.28, 0.34, 0.25)), srgbLin(vec3(0.38, 0.36, 0.33)), slope);
    vec3 alpineRock = mix(srgbLin(vec3(0.30, 0.34, 0.40)), srgbLin(vec3(0.45, 0.49, 0.54)), rockNoise);
    float snowMask = smoothstep(0.46, 0.72, vRidgeFrac + (rockNoise - 0.5) * 0.15) * (1.0 - smoothstep(0.48, 0.78, slope));
    vec3 alpineCol = mix(alpineRock, srgbLin(vec3(0.84, 0.89, 0.94)), snowMask);

    vec3 metroCol = mix(srgbLin(vec3(0.20, 0.24, 0.28)), srgbLin(vec3(0.27, 0.30, 0.34)), rockNoise);

    // Desert stratified Navajo sandstone bands (#9E472A & #C26B43)
    float strata = 0.5 + 0.5 * sin(vAbsWorldPos.y * 0.28 + rockNoise * 3.0);
    vec3 desertCol = mix(srgbLin(vec3(0.620, 0.278, 0.165)), srgbLin(vec3(0.761, 0.420, 0.263)), strata);

    vec3 baseAlbedo =
      coastalCol * vBiomeW.x +
      alpineCol * vBiomeW.y +
      metroCol * vBiomeW.z +
      desertCol * vBiomeW.w;

    // Atmospheric directional (with moving cloud shadow modulation) + hemisphere sky lighting
    float cloudTrans = mtnCloudTrans(vAbsWorldPos.xz, L);
    vec3 directLit = uSunColor * nDotL * cloudTrans * (1.0 - uNightFactor * 0.82) * 1.15;
    vec3 shadowFill = mix(uSkyZenithColor * 0.45, uSkyHorizonColor * 0.38, 0.5 + 0.5 * N.y);
    shadowFill *= mix(1.0, 0.26, uNightFactor);
    vec3 litCol = baseAlbedo * (directLit + shadowFill);

    // Exponential height + distance Aerial Perspective Fog blending into uFogColor & uSkyHorizonColor
    float distFactor = 1.0 - exp(-vViewDist * max(0.00035, uFogDensity * 0.72) * uFogBias);
    float valleyMist = exp(-max(0.0, vAbsWorldPos.y + 15.0) * 0.013);
    float aerialMix = clamp(distFactor * (0.72 + 0.34 * valleyMist), 0.18, 0.96);

    vec3 hazeTarget = mix(uFogColor, uSkyHorizonColor, clamp(vRidgeFrac * 0.65, 0.0, 0.85));
    vec3 finalCol = mix(litCol, hazeTarget, aerialMix);

    gl_FragColor = vec4(finalCol, 1.0);
    #include <tonemapping_fragment>
    #include <colorspace_fragment>
  }
`;

function buildMountainRingGeometry(cfg: MountainRingConfig, radialSegments = 240): THREE.BufferGeometry {
  // 4-point cross-section profile per radial slice: inner skirt -> mid-inner slope -> crest -> outer slope
  const profileRadii = [
    cfg.radius - cfg.radialDepth * 0.75,
    cfg.radius - cfg.radialDepth * 0.34,
    cfg.radius,
    cfg.radius + cfg.radialDepth * 0.6,
  ];
  const profileWeights = [0.0, 0.56, 1.0, 0.35];

  const cols = profileRadii.length;
  const ringVerts = (radialSegments + 1) * cols;
  const positions = new Float32Array(ringVerts * 3);
  const weights = new Float32Array(ringVerts);
  const indices: number[] = [];

  for (let i = 0; i <= radialSegments; i++) {
    const theta = (i / radialSegments) * Math.PI * 2;
    const cosT = Math.cos(theta);
    const sinT = Math.sin(theta);

    for (let c = 0; c < cols; c++) {
      const r = profileRadii[c];
      const vi = i * cols + c;
      positions[vi * 3] = cosT * r;
      positions[vi * 3 + 1] = 0;
      positions[vi * 3 + 2] = sinT * r;
      weights[vi] = profileWeights[c];
    }
  }

  for (let i = 0; i < radialSegments; i++) {
    for (let c = 0; c < cols - 1; c++) {
      const a = i * cols + c;
      const b = a + 1;
      const d = (i + 1) * cols + c;
      const e = d + 1;
      // Inward-facing triangles (camera sits inside ring)
      indices.push(a, d, b, b, d, e);
    }
  }

  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.BufferAttribute(positions, 3));
  geo.setAttribute('aProfileWeight', new THREE.BufferAttribute(weights, 1));
  geo.setIndex(indices);
  geo.computeBoundingSphere();
  return geo;
}

export class MountainHorizonSystem {
  public readonly container = new THREE.Group();
  private readonly meshes: THREE.Mesh[] = [];
  private readonly geos: THREE.BufferGeometry[] = [];
  private readonly mats: THREE.ShaderMaterial[] = [];

  constructor() {
    this.container.name = 'MountainHorizonSystem';

    for (let i = 0; i < RING_CONFIGS.length; i++) {
      const cfg = RING_CONFIGS[i];
      const geo = buildMountainRingGeometry(cfg, i === 0 ? 256 : 220);
      const mat = new THREE.ShaderMaterial({
        side: THREE.DoubleSide,
        depthWrite: true,
        fog: false,
        uniforms: {
          uTime: WorldEnvironmentState.uniforms.uTime,
          uWorldOffset: WorldEnvironmentState.uniforms.uWorldOffset,
          uWindDirection: WorldEnvironmentState.uniforms.uWindDirection,
          uWindSpeed: WorldEnvironmentState.uniforms.uWindSpeed,
          uCloudCoverage: WorldEnvironmentState.uniforms.uCloudCoverage,
          uCloudDensity: WorldEnvironmentState.uniforms.uCloudDensity,
          uCloudAltitudeMin: WorldEnvironmentState.uniforms.uCloudAltitudeMin,
          uCloudAltitudeMax: WorldEnvironmentState.uniforms.uCloudAltitudeMax,
          uSunDirection: WorldEnvironmentState.uniforms.uSunDirection,
          uSunColor: WorldEnvironmentState.uniforms.uSunColor,
          uSkyZenithColor: WorldEnvironmentState.uniforms.uSkyZenithColor,
          uSkyHorizonColor: WorldEnvironmentState.uniforms.uSkyHorizonColor,
          uFogColor: WorldEnvironmentState.uniforms.uFogColor,
          uFogDensity: WorldEnvironmentState.uniforms.uFogDensity,
          uNightFactor: WorldEnvironmentState.uniforms.uNightFactor,
          uRingRadius: { value: cfg.radius },
          uHeightScale: { value: cfg.heightScale },
          uBaseElevation: { value: cfg.baseElevation },
          uFogBias: { value: cfg.fogBias },
        },
        vertexShader: MOUNTAIN_VERTEX_SHADER,
        fragmentShader: MOUNTAIN_FRAGMENT_SHADER,
      });

      const mesh = new THREE.Mesh(geo, mat);
      mesh.castShadow = false;
      mesh.receiveShadow = true;
      mesh.frustumCulled = false;
      mesh.renderOrder = -2 + i * 0.1;
      this.container.add(mesh);
      this.meshes.push(mesh);
      this.geos.push(geo);
      this.mats.push(mat);
    }
  }

  public update(cameraPos: THREE.Vector3): void {
    for (let i = 0; i < this.meshes.length; i++) {
      this.meshes[i].position.set(cameraPos.x, 0, cameraPos.z);
    }
  }

  public onOriginShift(_shift: THREE.Vector3): void {
    // Rings follow cameraPos XZ & evaluate heights in (worldXZ + uWorldOffset.xz) so rebases are 100% seamless
  }

  public getDrawCalls(): number {
    return this.meshes.length;
  }

  public dispose(): void {
    this.container.removeFromParent();
    for (let i = 0; i < this.geos.length; i++) {
      this.geos[i].dispose();
      this.mats[i].dispose();
    }
    this.meshes.length = 0;
    this.geos.length = 0;
    this.mats.length = 0;
  }
}
