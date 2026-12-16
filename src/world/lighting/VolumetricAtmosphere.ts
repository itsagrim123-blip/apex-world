import * as THREE from 'three';
import { sampleBiomeBlend } from '../Biomes';
import { HIGHWAY_CHUNK_LENGTH_M as CHUNK_LENGTH_M } from '../road/HighwayRoadSystem';
import type { RoadSample, RoadSpline } from '../RoadSpline';

export interface VolumetricAtmosphereUpdateParams {
  timeSec: number;
  playerS: number;
  playerPos: THREE.Vector3;
  cameraPos: THREE.Vector3;
  spline: RoadSpline;
  sunDirection: THREE.Vector3;
  sunColor: THREE.Color;
  fogColor: THREE.Color;
  nightFactor: number;
  rainFactor: number;
  inTunnel: boolean;
  /** Driven by GraphicsSettings.volumetricFog. */
  enabled: boolean;
  /** Optional scene FogExp2 to apply subtle height-based aerial perspective density modulation. */
  sceneFog?: THREE.FogExp2;
  /** Optional baseline fog density (defaults to current sceneFog.density if omitted). */
  baseFogDensity?: number;
}

const MAX_SHAFTS = 28;
const SLOT_STEP_M = 55;

function deterministicHash(n: number): number {
  const s = Math.sin(n * 12.9898 + 78.233) * 43758.5453;
  return s - Math.floor(s);
}

/**
 * Renders subtle additive volumetric Crepuscular God-Ray Light Shafts (near tunnel portals,
 * alpine cliff gaps, and midnight highway gantries) and height-based atmospheric aerial
 * perspective scattering with full Floating-Origin rebase support.
 */
export class VolumetricAtmosphere {
  public readonly container = new THREE.Group();

  private readonly shaftGeo: THREE.BufferGeometry;
  private readonly shaftMat: THREE.ShaderMaterial;
  private readonly shaftMesh: THREE.InstancedMesh;
  private readonly shaftColors = new Float32Array(MAX_SHAFTS * 3);
  private readonly shaftIntensities = new Float32Array(MAX_SHAFTS);
  private readonly shaftColorAttr: THREE.InstancedBufferAttribute;
  private readonly shaftIntensityAttr: THREE.InstancedBufferAttribute;

  private readonly aerialGeo: THREE.BufferGeometry;
  private readonly aerialMat: THREE.ShaderMaterial;
  private readonly aerialMesh: THREE.Mesh;

  private activeShaftCount = 0;
  private smoothedTunnelFade = 1.0;
  private currentAltitudeAtten = 1.0;

  private readonly tmpSample: RoadSample = {
    s: 0,
    pos: new THREE.Vector3(),
    tangent: new THREE.Vector3(),
    right: new THREE.Vector3(),
    normal: new THREE.Vector3(),
    bank: 0,
    isBridge: false,
    isTunnel: false,
  };
  private readonly tmpPrevSample: RoadSample = {
    s: 0,
    pos: new THREE.Vector3(),
    tangent: new THREE.Vector3(),
    right: new THREE.Vector3(),
    normal: new THREE.Vector3(),
    bank: 0,
    isBridge: false,
    isTunnel: false,
  };

  private readonly tmpPos = new THREE.Vector3();
  private readonly tmpDir = new THREE.Vector3();
  private readonly tmpSunShaftDir = new THREE.Vector3();
  private readonly tmpPortalAxis = new THREE.Vector3();
  private readonly tmpGantryAxis = new THREE.Vector3();
  private readonly tmpQuat = new THREE.Quaternion();
  private readonly tmpScale = new THREE.Vector3();
  private readonly tmpMat4 = new THREE.Matrix4();
  private readonly tmpUp = new THREE.Vector3(0, 1, 0);
  private readonly tmpColor = new THREE.Color();
  private readonly tmpCyan = new THREE.Color(0x22d3ee);
  private readonly tmpLampWarm = new THREE.Color(0xffb454);
  private readonly tmpSunTint = new THREE.Color();
  private readonly tmpSkyHaze = new THREE.Color();

  constructor(private readonly scene: THREE.Scene) {
    this.container.name = 'volumetricAtmosphereGroup';

    // 1. Volumetric God-Ray Shaft InstancedMesh
    // Tapered open cone: narrow near top source (0.38), wider toward ground (1.0), y in [0, 1]
    this.shaftGeo = new THREE.CylinderGeometry(0.38, 1.0, 1.0, 20, 1, true);
    this.shaftGeo.translate(0, 0.5, 0);

    this.shaftColorAttr = new THREE.InstancedBufferAttribute(this.shaftColors, 3);
    this.shaftIntensityAttr = new THREE.InstancedBufferAttribute(this.shaftIntensities, 1);
    this.shaftGeo.setAttribute('aShaftColor', this.shaftColorAttr);
    this.shaftGeo.setAttribute('aShaftIntensity', this.shaftIntensityAttr);

    this.shaftMat = new THREE.ShaderMaterial({
      transparent: true,
      depthWrite: false,
      blending: THREE.AdditiveBlending,
      side: THREE.FrontSide,
      fog: false,
      uniforms: {
        uTime: { value: 0 },
        uGlobalGain: { value: 1.0 },
      },
      vertexShader: /* glsl */ `
        attribute vec3 aShaftColor;
        attribute float aShaftIntensity;

        varying vec3 vShaftColor;
        varying float vShaftIntensity;
        varying vec2 vUv;
        varying vec3 vViewPos;
        varying vec3 vViewNormal;

        void main() {
          vUv = uv;
          vShaftColor = aShaftColor;
          vShaftIntensity = aShaftIntensity;

          vec4 localPos = vec4(position, 1.0);
          #ifdef USE_INSTANCING
            localPos = instanceMatrix * localPos;
          #endif
          vec4 mvPos = modelViewMatrix * localPos;
          vViewPos = mvPos.xyz;

          mat3 nMat = mat3(modelViewMatrix);
          #ifdef USE_INSTANCING
            // Normalize columns to remove non-uniform radial vs axial scale distortion
            mat3 im = mat3(instanceMatrix);
            vec3 c0 = normalize(im[0]);
            vec3 c1 = normalize(im[1]);
            vec3 c2 = normalize(im[2]);
            nMat = nMat * mat3(c0, c1, c2);
          #endif
          vViewNormal = normalize(nMat * normal);

          gl_Position = projectionMatrix * mvPos;
        }
      `,
      fragmentShader: /* glsl */ `
        uniform float uTime;
        uniform float uGlobalGain;

        varying vec3 vShaftColor;
        varying float vShaftIntensity;
        varying vec2 vUv;
        varying vec3 vViewPos;
        varying vec3 vViewNormal;

        void main() {
          if (vShaftIntensity <= 0.001 || uGlobalGain <= 0.001) discard;

          vec3 N = normalize(vViewNormal);
          vec3 V = normalize(-vViewPos);

          // Smooth Fresnel edge falloff removes hard cylindrical silhouette
          float ndotv = abs(dot(N, V));
          float fresnelEdge = pow(ndotv, 2.55);

          // Soft depth fade near road/ground (vUv.y -> 0) and gentle entry at source (vUv.y -> 1)
          float groundFade = smoothstep(0.0, 0.24, vUv.y);
          float sourceFade = smoothstep(1.0, 0.68, vUv.y);

          // Fade smoothly before camera drives directly through the shaft
          float camDist = length(vViewPos);
          float camFade = smoothstep(4.5, 22.0, camDist) * smoothstep(380.0, 180.0, camDist);

          // Subtle animated dusty ray striations along shaft circumference
          float rayA = sin(vUv.x * 6.2831853 * 5.0 + uTime * 0.28) * 0.5 + 0.5;
          float rayB = cos(vUv.x * 6.2831853 * 9.0 - uTime * 0.19) * 0.5 + 0.5;
          float striations = 0.68 + 0.32 * (rayA * 0.6 + rayB * 0.4);

          float alpha = fresnelEdge * groundFade * sourceFade * camFade * striations * vShaftIntensity * uGlobalGain;
          if (alpha <= 0.002) discard;

          vec3 col = vShaftColor * alpha;
          gl_FragColor = vec4(col, alpha);
        }
      `,
    });

    this.shaftMesh = new THREE.InstancedMesh(this.shaftGeo, this.shaftMat, MAX_SHAFTS);
    this.shaftMesh.count = 0;
    this.shaftMesh.frustumCulled = false;
    this.shaftMesh.renderOrder = 6;
    this.container.add(this.shaftMesh);

    // 2. Height-Based Atmospheric Aerial Perspective Scattering Dome
    this.aerialGeo = new THREE.SphereGeometry(2600, 32, 16);
    this.aerialMat = new THREE.ShaderMaterial({
      transparent: true,
      depthWrite: false,
      blending: THREE.AdditiveBlending,
      side: THREE.BackSide,
      fog: false,
      uniforms: {
        uSunDir: { value: new THREE.Vector3(0, 0.2, -1) },
        uSunColor: { value: new THREE.Color(0xff9d4d) },
        uHazeColor: { value: new THREE.Color(0xd9986c) },
        uIntensity: { value: 0.18 },
        uMieStrength: { value: 0.35 },
        uAltitudeAtten: { value: 1.0 },
      },
      vertexShader: /* glsl */ `
        varying vec3 vWorldDir;

        void main() {
          vec4 wp = modelMatrix * vec4(position, 1.0);
          vWorldDir = normalize(position);
          gl_Position = projectionMatrix * viewMatrix * wp;
        }
      `,
      fragmentShader: /* glsl */ `
        uniform vec3 uSunDir;
        uniform vec3 uSunColor;
        uniform vec3 uHazeColor;
        uniform float uIntensity;
        uniform float uMieStrength;
        uniform float uAltitudeAtten;

        varying vec3 vWorldDir;

        void main() {
          if (uIntensity <= 0.002) discard;

          vec3 dir = normalize(vWorldDir);
          vec3 sunD = normalize(uSunDir);

          // Concentrate aerial perspective smoothly along distant horizon & valley bands
          float elev = dir.y;
          float horizonBand = exp(-pow((elev - 0.035) / 0.14, 2.0)) * smoothstep(-0.18, 0.02, elev);

          // Mie forward-scattering warm halo toward sun direction
          float sunAlign = max(0.0, dot(dir, sunD));
          float mieHalo = pow(sunAlign, 6.0) * uMieStrength;

          vec3 scatterCol = uHazeColor * (0.45 * uAltitudeAtten) + uSunColor * mieHalo;
          float alpha = clamp(horizonBand * uIntensity * (0.55 + 0.45 * uAltitudeAtten), 0.0, 0.45);
          if (alpha <= 0.002) discard;

          gl_FragColor = vec4(scatterCol * alpha, alpha);
        }
      `,
    });

    this.aerialMesh = new THREE.Mesh(this.aerialGeo, this.aerialMat);
    this.aerialMesh.frustumCulled = false;
    this.aerialMesh.renderOrder = 1;
    this.container.add(this.aerialMesh);

    this.scene.add(this.container);
  }

  /**
   * Returns height-based atmospheric density attenuation factor for a given altitude Y (meters).
   * Lowland coastal/canyon valleys carry richer mist; high alpine altitudes become crisper.
   */
  public getAerialPerspectiveFactor(altitudeY: number): number {
    return Math.exp(-Math.max(0, altitudeY - 3.0) * 0.014);
  }

  private pushShaft(
    pos: THREE.Vector3,
    upAxis: THREE.Vector3,
    radius: number,
    length: number,
    color: THREE.Color,
    intensity: number
  ): void {
    if (this.activeShaftCount >= MAX_SHAFTS || intensity <= 0.005) return;
    const idx = this.activeShaftCount;
    this.activeShaftCount++;

    this.tmpDir.copy(upAxis).normalize();
    this.tmpQuat.setFromUnitVectors(this.tmpUp, this.tmpDir);
    this.tmpScale.set(radius, length, radius);
    this.tmpMat4.compose(pos, this.tmpQuat, this.tmpScale);
    this.shaftMesh.setMatrixAt(idx, this.tmpMat4);

    this.shaftColors[idx * 3] = color.r;
    this.shaftColors[idx * 3 + 1] = color.g;
    this.shaftColors[idx * 3 + 2] = color.b;
    this.shaftIntensities[idx] = intensity;
  }

  public onOriginShift(shift: THREE.Vector3): void {
    this.aerialMesh.position.sub(shift);
    for (let i = 0; i < this.activeShaftCount; i++) {
      this.shaftMesh.getMatrixAt(i, this.tmpMat4);
      this.tmpMat4.elements[12] -= shift.x;
      this.tmpMat4.elements[13] -= shift.y;
      this.tmpMat4.elements[14] -= shift.z;
      this.shaftMesh.setMatrixAt(i, this.tmpMat4);
    }
    if (this.activeShaftCount > 0) {
      this.shaftMesh.instanceMatrix.needsUpdate = true;
    }
  }

  public update(params: VolumetricAtmosphereUpdateParams): void {
    const {
      timeSec,
      playerS,
      playerPos,
      cameraPos,
      spline,
      sunDirection,
      sunColor,
      fogColor,
      nightFactor,
      rainFactor,
      inTunnel,
      enabled,
      sceneFog,
      baseFogDensity,
    } = params;

    this.container.visible = enabled;
    this.currentAltitudeAtten = this.getAerialPerspectiveFactor(playerPos.y);

    // Optional height-based fog density modulation (subtle & non-destructive)
    if (sceneFog && enabled) {
      const refDensity = baseFogDensity ?? sceneFog.density;
      const heightDensityScale = THREE.MathUtils.lerp(0.86, 1.12, this.currentAltitudeAtten);
      sceneFog.density = refDensity * heightDensityScale;
    }

    if (!enabled) {
      this.shaftMesh.count = 0;
      return;
    }

    this.smoothedTunnelFade = THREE.MathUtils.lerp(
      this.smoothedTunnelFade,
      inTunnel ? 0.15 : 1.0,
      0.12
    );

    // Update height-based aerial perspective dome centered at current player XZ
    this.aerialMesh.position.set(playerPos.x, playerPos.y * 0.35, playerPos.z);
    this.aerialMat.uniforms.uSunDir.value.copy(sunDirection);
    (this.aerialMat.uniforms.uSunColor.value as THREE.Color).copy(sunColor);
    (this.aerialMat.uniforms.uHazeColor.value as THREE.Color).copy(fogColor);
    this.aerialMat.uniforms.uAltitudeAtten.value = this.currentAltitudeAtten;
    this.aerialMat.uniforms.uMieStrength.value =
      THREE.MathUtils.lerp(0.45, 0.08, nightFactor) * (1 - rainFactor * 0.45);
    this.aerialMat.uniforms.uIntensity.value =
      THREE.MathUtils.lerp(0.24, 0.06, nightFactor) *
      (1 + rainFactor * 0.35) *
      this.smoothedTunnelFade;

    // Rebuild active god-ray shafts deterministically along visible highway corridor
    this.shaftMat.uniforms.uTime.value = timeSec;
    this.shaftMat.uniforms.uGlobalGain.value = 1.0;
    this.activeShaftCount = 0;

    const minS = Math.max(spline.getMinS() + 20, playerS - 30);
    const maxS = Math.min(spline.getMaxS() - 25, playerS + 320);

    // Shaft light direction for crepuscular sun rays (clamp minimum vertical slope so rays slice gracefully)
    const sunShaftDir = this.tmpSunShaftDir.copy(sunDirection);
    if (sunShaftDir.y < 0.22) {
      sunShaftDir.y = 0.22;
      sunShaftDir.normalize();
    }
    const sunAngleBias = 1 - Math.abs(sunDirection.y) * 0.45;
    const sunShaftStrength =
      THREE.MathUtils.clamp((1 - nightFactor * 0.88) * (1 - rainFactor * 0.55), 0, 1) *
      sunAngleBias *
      this.currentAltitudeAtten;

    this.tmpSunTint.copy(sunColor).lerp(fogColor, 0.25);

    // A. Tunnel entrance & exit god-ray shafts (20m step scan across visible corridor)
    const tunnelStep = 20;
    const startTunnelS = Math.floor(minS / tunnelStep) * tunnelStep;
    for (let s = startTunnelS; s <= maxS; s += tunnelStep) {
      if (this.activeShaftCount >= MAX_SHAFTS) break;
      spline.sampleAtS(s, this.tmpSample);
      spline.sampleAtS(Math.max(spline.getMinS(), s - tunnelStep), this.tmpPrevSample);

      const isPortal = this.tmpSample.isTunnel !== this.tmpPrevSample.isTunnel;
      if (!isPortal) continue;

      const distFade = THREE.MathUtils.smoothstep(
        320,
        160,
        this.tmpSample.pos.distanceTo(cameraPos)
      );
      if (distFade <= 0.02) continue;

      const isEntering = this.tmpSample.isTunnel && !this.tmpPrevSample.isTunnel;
      const portalAxis = this.tmpPortalAxis
        .copy(this.tmpSample.tangent)
        .multiplyScalar(isEntering ? -0.55 : 0.55)
        .addScaledVector(this.tmpUp, 0.85)
        .addScaledVector(sunShaftDir, 0.35)
        .normalize();

      this.tmpPos.copy(this.tmpSample.pos).addScaledVector(this.tmpUp, -0.4);
      const portalColor = this.tmpColor
        .copy(this.tmpSunTint)
        .lerp(this.tmpSkyHaze.set(0xcbe4ff), nightFactor * 0.65);

      this.pushShaft(
        this.tmpPos,
        portalAxis,
        5.8,
        24.0,
        portalColor,
        (0.16 + 0.14 * (1 - nightFactor * 0.6)) * distFade
      );
    }

    // B. Midnight highway gantry volumetric neon curtains (matches SceneryManager 200m chunks / 62.5m gantry intervals)
    const startChunk = Math.max(0, Math.floor(minS / CHUNK_LENGTH_M));
    const endChunk = Math.floor(maxS / CHUNK_LENGTH_M);
    const gantryOffsets = [0, 62.5, 125, 187.5];

    for (let c = startChunk; c <= endChunk; c++) {
      if (this.activeShaftCount >= MAX_SHAFTS) break;
      for (let g = 0; g < gantryOffsets.length; g++) {
        const gs = c * CHUNK_LENGTH_M + gantryOffsets[g];
        if (gs < minS || gs > maxS) continue;

        spline.sampleAtS(gs, this.tmpSample);
        if (this.tmpSample.isTunnel || this.tmpSample.isBridge) continue;

        const biome = sampleBiomeBlend(gs);
        if (biome.primary.id !== 'metropolis' && biome.neonFactor < 0.25) continue;

        const distFade = THREE.MathUtils.smoothstep(
          290,
          140,
          this.tmpSample.pos.distanceTo(cameraPos)
        );
        if (distFade <= 0.02) continue;

        // Twin subtle angled cyan light shafts descending from gantry overhead strip (y = 8.35m)
        const gantryIntensity =
          (0.11 + nightFactor * 0.13 + rainFactor * 0.08) *
          Math.max(biome.neonFactor, 0.35) *
          distFade;

        for (const lat of [-3.6, 3.6]) {
          this.tmpPos
            .copy(this.tmpSample.pos)
            .addScaledVector(this.tmpSample.right, lat)
            .addScaledVector(this.tmpUp, -0.1);
          const gantryUp = this.tmpGantryAxis
            .set(-this.tmpSample.right.x * 0.08, 1.0, -this.tmpSample.right.z * 0.08)
            .normalize();
          this.pushShaft(this.tmpPos, gantryUp, 3.2, 8.6, this.tmpCyan, gantryIntensity);
        }
      }
    }

    // C. Alpine cliff gaps & scenic crepuscular sun shafts + warm night roadside lamp cones
    const firstSlot = Math.floor(minS / SLOT_STEP_M) * SLOT_STEP_M;
    for (let s = firstSlot; s <= maxS; s += SLOT_STEP_M) {
      if (this.activeShaftCount >= MAX_SHAFTS) break;
      const slotIdx = Math.round(s / SLOT_STEP_M);
      const h = deterministicHash(slotIdx);

      spline.sampleAtS(s, this.tmpSample);
      if (this.tmpSample.isTunnel) continue;

      const distFade = THREE.MathUtils.smoothstep(
        310,
        150,
        this.tmpSample.pos.distanceTo(cameraPos)
      );
      if (distFade <= 0.02) continue;

      const biome = sampleBiomeBlend(s);
      const isAlpine = biome.primary.id === 'alpine';

      if (sunShaftStrength > 0.05 && (isAlpine ? h > 0.28 : h > 0.56)) {
        // Crepuscular sun beam slicing across cliff gap / coastal bluff / canyon mesa
        const latSide = h > 0.5 ? -1 : 1;
        this.tmpPos
          .copy(this.tmpSample.pos)
          .addScaledVector(this.tmpSample.right, latSide * (2.5 + h * 5.0))
          .addScaledVector(this.tmpUp, -0.5);

        const shaftWidth = isAlpine ? 6.4 : 7.5;
        const shaftHeight = isAlpine ? 36.0 : 32.0;
        const alpineBoost = isAlpine ? 1.35 : 0.85;
        this.pushShaft(
          this.tmpPos,
          sunShaftDir,
          shaftWidth,
          shaftHeight,
          this.tmpSunTint,
          0.16 * sunShaftStrength * alpineBoost * distFade
        );
      } else if (nightFactor > 0.38 && h > 0.45 && biome.primary.id !== 'metropolis') {
        // Subtle warm atmospheric mist cone beneath highway roadside lampposts at night/rain
        const side = slotIdx % 2 === 0 ? -1 : 1;
        this.tmpPos
          .copy(this.tmpSample.pos)
          .addScaledVector(this.tmpSample.right, side * 8.2)
          .addScaledVector(this.tmpUp, -0.05);
        this.pushShaft(
          this.tmpPos,
          this.tmpUp,
          3.1,
          7.3,
          this.tmpLampWarm,
          (0.08 + rainFactor * 0.09) * nightFactor * distFade
        );
      }
    }

    this.shaftMesh.count = this.activeShaftCount;
    if (this.activeShaftCount > 0) {
      this.shaftMesh.instanceMatrix.needsUpdate = true;
      this.shaftColorAttr.needsUpdate = true;
      this.shaftIntensityAttr.needsUpdate = true;
    }
  }

  public dispose(): void {
    this.container.removeFromParent();
    this.shaftGeo.dispose();
    this.shaftMat.dispose();
    this.aerialGeo.dispose();
    this.aerialMat.dispose();
  }
}
