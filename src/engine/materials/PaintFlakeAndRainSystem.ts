import * as THREE from 'three';
import {
  WINDSHIELD_RAIN_GLSL_COMMON,
  applyPaintFlakeAndRainShader,
  applyWindshieldRainShader,
  type PaintFlakeAndRainHandle,
  type WindshieldRainHandle,
} from '../../shaders/CarSurfaceShader';
import type { CameraMode, PaintFinish } from '../../types/sim';

export interface InteriorWindshieldRainOptions {
  /** Optional vertical offset (use -0.265 if attaching directly to chassisGroup instead of proceduralBodyGroup). */
  yOffset?: number;
}

export interface InteriorWindshieldRainHandle {
  group: THREE.Group;
  mesh: THREE.Mesh;
  material: THREE.ShaderMaterial;
  setParams: (params: {
    timeSec: number;
    speedMs: number;
    rainIntensity: number;
    beadingEnabled: boolean;
    nightFactor?: number;
    sunColor?: THREE.ColorRepresentation;
    visible?: boolean;
  }) => void;
  dispose: () => void;
}

export interface PaintFlakeAndRainSystemParams {
  timeSec: number;
  speedMs: number;
  isRaining: boolean;
  rainIntensity: number;
  rainBeading: boolean;
  paintFinish?: PaintFinish;
  nightFactor?: number;
  sunColor?: THREE.ColorRepresentation;
  cameraMode?: CameraMode;
  /** Optional custom flake intensity override (defaults based on paintFinish). */
  flakeStrength?: number;
}

function buildInteriorWindshieldGeometry(yOffset = 0): THREE.BufferGeometry {
  // Mirrors the front windshield portion (v = 0..0.54) of SupercarBuilder.createTeardropCanopyGeometry
  // inset 3mm inward so there is zero Z-fighting with exterior glass.
  const vSteps = 14;
  const uSteps = 20;
  const pos: number[] = [];
  const uvs: number[] = [];
  const idx: number[] = [];

  const zStart = -0.94;
  const zEnd = 0.92;
  const maxV = 0.56;

  for (let iv = 0; iv <= vSteps; iv++) {
    const t = iv / vSteps;
    const v = t * maxV;
    const z = THREE.MathUtils.lerp(zStart, zEnd, v);
    const arch =
      v < 0.54
        ? Math.sin((v / 0.54) * (Math.PI * 0.5))
        : Math.cos(((v - 0.54) / 0.46) * (Math.PI * 0.5));
    const halfW =
      THREE.MathUtils.lerp(0.60, 0.36, Math.pow(v, 1.35)) *
      (0.9 + 0.14 * Math.sin(v * Math.PI)) *
      0.994;
    const baseEdgeY = THREE.MathUtils.lerp(0.69, 0.77, v);
    const topY = baseEdgeY + arch * 0.44;

    for (let iu = 0; iu <= uSteps; iu++) {
      const u = iu / uSteps;
      const angle = (u - 0.5) * Math.PI;
      const x = Math.sin(angle) * halfW;
      const y = THREE.MathUtils.lerp(baseEdgeY, topY, Math.pow(Math.cos(angle), 0.78)) - 0.003 + yOffset;
      pos.push(x, y, z);
      uvs.push(u, t);
    }
  }

  const stride = uSteps + 1;
  for (let iv = 0; iv < vSteps; iv++) {
    for (let iu = 0; iu < uSteps; iu++) {
      const a = iv * stride + iu;
      const b = a + stride;
      const c = b + 1;
      const d = a + 1;
      // Inward-facing winding so FrontSide is visible ONLY from inside the cockpit
      idx.push(a, d, b);
      idx.push(b, d, c);
    }
  }

  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3));
  geo.setAttribute('uv', new THREE.Float32BufferAttribute(uvs, 2));
  geo.setIndex(idx);
  geo.computeVertexNormals();
  return geo;
}

/**
 * Builds an inward-facing curved cockpit windshield overlay that renders glistening
 * wind-sheared raindrop beads and upward-racing water streaks visible in Cockpit Cam
 * without tinting or fogging forward visibility.
 */
export function createInteriorWindshieldRainGroup(
  options: InteriorWindshieldRainOptions = {}
): InteriorWindshieldRainHandle {
  const group = new THREE.Group();
  group.name = 'interiorWindshieldRainGroup';

  const geometry = buildInteriorWindshieldGeometry(options.yOffset ?? 0);
  const material = new THREE.ShaderMaterial({
    transparent: true,
    depthWrite: false,
    side: THREE.FrontSide,
    uniforms: {
      uTime: { value: 0 },
      uSpeedMs: { value: 0 },
      uRainIntensity: { value: 0 },
      uBeadingEnabled: { value: 1 },
      uNightFactor: { value: 0 },
      uLightColor: { value: new THREE.Color(0xdbeafe) },
    },
    vertexShader: /* glsl */ `
      varying vec3 vLocalPos;
      varying vec3 vViewPos;
      varying vec3 vViewNormal;

      void main() {
        vLocalPos = position;
        vec4 mvPos = modelViewMatrix * vec4(position, 1.0);
        vViewPos = mvPos.xyz;
        vViewNormal = normalize(normalMatrix * normal);
        gl_Position = projectionMatrix * mvPos;
      }
    `,
    fragmentShader: /* glsl */ `
      uniform float uTime;
      uniform float uSpeedMs;
      uniform float uRainIntensity;
      uniform float uBeadingEnabled;
      uniform float uNightFactor;
      uniform vec3 uLightColor;

      varying vec3 vLocalPos;
      varying vec3 vViewPos;
      varying vec3 vViewNormal;

      ${WINDSHIELD_RAIN_GLSL_COMMON}

      void main() {
        float effRain = uRainIntensity * step(0.1, uBeadingEnabled);
        if (effRain <= 0.008) discard;

        // Flow along windshield upward toward roofline (+Z / +Y)
        vec2 glassCoord = vec2(vLocalPos.x * 1.15, vLocalPos.z + (vLocalPos.y - 0.7) * 0.55);
        vec4 rain = evaluateWindshieldRain(glassCoord, uSpeedMs, effRain, uTime);

        float bead = rain.z;
        float trail = rain.w;
        float alpha = clamp(bead * 0.52 + trail * 0.24, 0.0, 0.65);
        if (alpha <= 0.01) discard;

        vec3 N = normalize(vViewNormal);
        vec3 V = normalize(-vViewPos);
        vec3 perturbedN = normalize(N + vec3(rain.x, rain.y, 0.0) * 0.55);
        float rim = pow(1.0 - abs(dot(perturbedN, V)), 2.2);
        float specGlint = pow(max(0.0, dot(reflect(-V, perturbedN), normalize(vec3(0.15, 0.85, -0.45)))), 14.0);

        vec3 baseWater = mix(vec3(0.55, 0.66, 0.78), vec3(0.18, 0.26, 0.38), uNightFactor);
        vec3 highlight = uLightColor * (0.45 + 0.9 * rim + 1.4 * specGlint);
        vec3 col = baseWater * 0.55 + highlight * (bead * 0.85 + trail * 0.45);

        gl_FragColor = vec4(col, alpha);
      }
    `,
  });

  const mesh = new THREE.Mesh(geometry, material);
  mesh.renderOrder = 5;
  group.add(mesh);

  const setParams: InteriorWindshieldRainHandle['setParams'] = ({
    timeSec,
    speedMs,
    rainIntensity,
    beadingEnabled,
    nightFactor = 0,
    sunColor,
    visible,
  }) => {
    material.uniforms.uTime.value = timeSec;
    material.uniforms.uSpeedMs.value = Math.max(0, speedMs);
    material.uniforms.uRainIntensity.value = THREE.MathUtils.clamp(rainIntensity, 0, 1);
    material.uniforms.uBeadingEnabled.value = beadingEnabled ? 1.0 : 0.0;
    material.uniforms.uNightFactor.value = THREE.MathUtils.clamp(nightFactor, 0, 1);
    if (sunColor !== undefined) {
      (material.uniforms.uLightColor.value as THREE.Color).set(sunColor);
    }
    if (visible !== undefined) {
      group.visible = visible;
    } else {
      group.visible = beadingEnabled && rainIntensity > 0.01;
    }
  };

  const dispose = (): void => {
    group.removeFromParent();
    geometry.dispose();
    material.dispose();
  };

  return { group, mesh, material, setParams, dispose };
}

/**
 * Coordinates car paint micro-flake sparkle, body raindrop beading, exterior windshield
 * wind-sheared streaks, and optional Cockpit interior windshield rain droplets with
 * zero per-frame material recompilations (`needsUpdate = true` is never called in `setParams`).
 */
export class PaintFlakeAndRainSystem {
  public paintHandle: PaintFlakeAndRainHandle | null = null;
  public windshieldHandle: WindshieldRainHandle | null = null;
  public readonly interiorRain: InteriorWindshieldRainHandle;

  private wetnessResidual = 0;

  constructor(options?: {
    paintMat?: THREE.MeshPhysicalMaterial;
    glassMat?: THREE.MeshPhysicalMaterial;
    interiorRainParent?: THREE.Object3D;
    interiorYOffset?: number;
  }) {
    this.interiorRain = createInteriorWindshieldRainGroup({
      yOffset: options?.interiorYOffset ?? 0,
    });
    if (options?.interiorRainParent) {
      options.interiorRainParent.add(this.interiorRain.group);
    }
    if (options?.paintMat) {
      this.paintHandle = applyPaintFlakeAndRainShader(options.paintMat);
    }
    if (options?.glassMat) {
      this.windshieldHandle = applyWindshieldRainShader(options.glassMat);
    }
  }

  public hookPaintMaterial(paintMat: THREE.MeshPhysicalMaterial): PaintFlakeAndRainHandle {
    this.paintHandle = applyPaintFlakeAndRainShader(paintMat);
    return this.paintHandle;
  }

  public hookGlassMaterial(glassMat: THREE.MeshPhysicalMaterial): WindshieldRainHandle {
    this.windshieldHandle = applyWindshieldRainShader(glassMat);
    return this.windshieldHandle;
  }

  /**
   * Updates all shader uniforms smoothly every frame without ever setting `needsUpdate = true`.
   */
  public setParams(params: PaintFlakeAndRainSystemParams): void {
    const targetRain = params.isRaining ? THREE.MathUtils.clamp(params.rainIntensity, 0, 1) : 0;
    // Slight gradual drying hysteresis when rain toggles off
    const rate = targetRain >= this.wetnessResidual ? 0.16 : 0.045;
    this.wetnessResidual = THREE.MathUtils.lerp(this.wetnessResidual, targetRain, rate);
    if (targetRain === 0 && this.wetnessResidual < 0.008) {
      this.wetnessResidual = 0;
    }

    const effectiveRain = params.rainBeading ? this.wetnessResidual : 0;
    const defaultFlake =
      params.paintFinish === 'matte'
        ? 0.25
        : params.paintFinish === 'satin'
          ? 0.65
          : params.paintFinish === 'iridescent'
            ? 1.2
            : 1.0;
    const flakeStrength = params.flakeStrength ?? defaultFlake;

    this.paintHandle?.setParams({
      timeSec: params.timeSec,
      speedMs: params.speedMs,
      rainBeading: effectiveRain,
      flakeStrength,
    });

    this.windshieldHandle?.setParams({
      timeSec: params.timeSec,
      speedMs: params.speedMs,
      rainIntensity: effectiveRain,
      beadingEnabled: params.rainBeading,
    });

    const isCockpit = params.cameraMode === undefined || params.cameraMode === 'cockpit';
    this.interiorRain.setParams({
      timeSec: params.timeSec,
      speedMs: params.speedMs,
      rainIntensity: effectiveRain,
      beadingEnabled: params.rainBeading,
      nightFactor: params.nightFactor,
      sunColor: params.sunColor,
      visible: isCockpit && params.rainBeading && effectiveRain > 0.008,
    });
  }

  public dispose(): void {
    this.interiorRain.dispose();
  }
}
