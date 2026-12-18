import * as THREE from 'three';
import { LOOK_SPEC, PERF_BUDGET } from '../core/PerfAndLookSpec';
import type { GraphicsPreset, ShadowResolution, TimeOfDayPreset, WeatherMode } from '../types/sim';
import { evaluateSunCloudTransmission } from '../world/clouds/CloudWorldCoupling';
import { WorldEnvironmentState } from '../world/WorldEnvironmentState';
import { getBiomeBlend, type BiomeWeights } from '../world/WorldQuery';
import {
  computeAtmosphereState,
  ProceduralSkySystem,
  type AtmosphereState,
} from '../world/sky/ProceduralSkySystem';

const tmpBiomeWeights: BiomeWeights = {
  coastal: 1,
  alpine: 0,
  metropolis: 0,
  desert: 0,
  primaryId: 'coastal',
  secondaryId: 'alpine',
  primaryName: 'Golden Coastal Highway',
  blendT: 0,
  biomeProgress: 0,
  oceanFactor: 1,
  neonFactor: 0,
  curveIntensity: 0.78,
  elevationIntensity: 0.72,
};

const tmpEvalBiome: BiomeWeights = { ...tmpBiomeWeights };

/**
 * Scene atmosphere coordinator delegating sky dome, Rayleigh/Mie scattering,
 * solar/lunar discs, twinkling stars, two-layer FBM self-shadowed clouds,
 * key directional shadow frustum, hemisphere fill, FogExp2, and throttled PMREM
 * environment reflection baking to ProceduralSkySystem.
 */
export class SkyAtmosphere {
  public readonly procedural: ProceduralSkySystem;
  public readonly sunLight: THREE.DirectionalLight;
  public readonly hemiLight: THREE.HemisphereLight;
  public readonly fog: THREE.FogExp2;
  public readonly sunDirection = new THREE.Vector3(0.45, 0.2, -0.87).normalize();

  private nightFactor = 0.08;
  private lastState: AtmosphereState;

  constructor(
    private readonly renderer: THREE.WebGLRenderer,
    private readonly scene: THREE.Scene
  ) {
    this.procedural = new ProceduralSkySystem(this.renderer, this.scene);
    this.scene.add(this.procedural.container);

    this.sunLight = this.procedural.sunLight;
    this.hemiLight = this.procedural.hemiLight;
    this.fog = this.procedural.fog;
    this.scene.fog = this.fog;

    this.lastState = computeAtmosphereState('golden_hour', 0, tmpBiomeWeights);
    this.nightFactor = this.lastState.nightFactor;
    this.setShadowQuality(LOOK_SPEC.shadows.mapSizeDesktop as ShadowResolution, 'high');
  }

  public getNightFactor(): number {
    return this.nightFactor;
  }

  public getLastAtmosphereState(): AtmosphereState {
    return this.lastState;
  }

  public getTargetExposure(timePreset: TimeOfDayPreset): number {
    return computeAtmosphereState(timePreset, 0, tmpEvalBiome).exposureTarget;
  }

  public applyQuality(preset: GraphicsPreset): void {
    const isMobile = preset === 'performance' || preset === 'balanced';
    const mapSize = (isMobile
      ? LOOK_SPEC.shadows.mapSizeMobile
      : LOOK_SPEC.shadows.mapSizeDesktop) as ShadowResolution;
    this.setShadowQuality(mapSize, preset);
  }

  public setShadowQuality(mapSize: ShadowResolution, preset: GraphicsPreset = 'high'): void {
    const isMobile = preset === 'performance' || preset === 'balanced';
    const frustumHalf = isMobile
      ? PERF_BUDGET.mobile.shadowFrustumHalfM
      : LOOK_SPEC.shadows.frustumHalfM;
    const clampedMapSize = THREE.MathUtils.clamp(
      mapSize,
      LOOK_SPEC.shadows.mapSizeMobile,
      LOOK_SPEC.shadows.mapSizeDesktop
    ) as ShadowResolution;
    this.procedural.setShadowQuality(clampedMapSize, frustumHalf);
  }

  public onOriginShift(shift: THREE.Vector3): void {
    this.procedural.onOriginShift(shift);
  }

  public update(
    dt: number,
    playerPos: THREE.Vector3,
    timePreset: TimeOfDayPreset,
    weather: WeatherMode,
    rainIntensity: number,
    _biomeFogHex: string,
    _biomeGroundHex: string,
    inTunnel: boolean,
    applyExposure = true,
    cameraPos?: THREE.Vector3
  ): AtmosphereState {
    const rainFactor = weather === 'rain' ? THREE.MathUtils.clamp(rainIntensity, 0, 1) : 0;
    const focusPos = cameraPos ?? playerPos;
    const absZ = focusPos.z + WorldEnvironmentState.uniforms.uWorldOffset.value.z;
    const biome = getBiomeBlend(absZ, tmpBiomeWeights);

    const state = this.procedural.update(
      dt,
      focusPos,
      timePreset,
      rainFactor,
      biome,
      inTunnel
    );

    this.lastState = state;
    this.sunDirection.copy(state.sunDir);
    this.nightFactor = state.nightFactor;

    // Subtle overhead cloud transmission modulation on directional sun light
    const worldOff = WorldEnvironmentState.uniforms.uWorldOffset.value;
    const timeSec = WorldEnvironmentState.uniforms.uTime.value;
    const sunCloudTrans = evaluateSunCloudTransmission(
      playerPos.x + worldOff.x,
      playerPos.z + worldOff.z,
      timeSec
    );
    const tunnelAtten = inTunnel ? 0.08 : 1.0;
    this.sunLight.intensity = state.sunIntensity * tunnelAtten * THREE.MathUtils.lerp(0.62, 1.0, sunCloudTrans);

    if (applyExposure) {
      this.renderer.toneMappingExposure = state.exposureTarget;
    }

    return state;
  }

  public dispose(): void {
    this.procedural.dispose();
  }
}
