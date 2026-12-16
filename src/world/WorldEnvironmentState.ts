import * as THREE from 'three';

let fallbackWaveTex: THREE.DataTexture | null = null;
function getFallbackWaveTexture(): THREE.DataTexture {
  if (!fallbackWaveTex) {
    const data = new Float32Array([0, 0, 1, 1]);
    fallbackWaveTex = new THREE.DataTexture(data, 1, 1, THREE.RGBAFormat, THREE.FloatType);
    fallbackWaveTex.minFilter = THREE.NearestFilter;
    fallbackWaveTex.magFilter = THREE.NearestFilter;
    fallbackWaveTex.needsUpdate = true;
  }
  return fallbackWaveTex;
}

/**
 * Shared singleton atmospheric, volumetric cloud, hydrodynamic water, wind, wake,
 * and Floating-Origin uniform store.
 */
export interface WorldEnvironmentUniforms {
  uTime: { value: number };
  uWorldOffset: { value: THREE.Vector3 };
  uWindDirection: { value: THREE.Vector2 };
  uWindSpeed: { value: number };
  uWindGustPhase: { value: number };
  uPlayerPosition: { value: THREE.Vector3 };
  uPlayerVelocity: { value: THREE.Vector3 };
  uPlayerSpeedMps: { value: number };
  uSunDirection: { value: THREE.Vector3 };
  uSunColor: { value: THREE.Color };
  uSkyZenithColor: { value: THREE.Color };
  uSkyHorizonColor: { value: THREE.Color };
  uFogColor: { value: THREE.Color };
  uFogDensity: { value: number };
  uNightFactor: { value: number };
  uWetness: { value: number };
  // Volumetric Cloud & Physical Water Hydrodynamics hooks (Step 0 Contract)
  uCloudCoverage: { value: number };
  uCloudDensity: { value: number };
  uCloudAltitudeMin: { value: number };
  uCloudAltitudeMax: { value: number };
  uWaterChoppiness: { value: number };
  uWaterClarity: { value: number };
  uInteractiveWaveTex: { value: THREE.Texture };
}

class WorldEnvironmentStore {
  public readonly uniforms: WorldEnvironmentUniforms = {
    uTime: { value: 0 },
    uWorldOffset: { value: new THREE.Vector3(0, 0, 0) },
    uWindDirection: { value: new THREE.Vector2(0.76, -0.65).normalize() },
    uWindSpeed: { value: 0.42 },
    uWindGustPhase: { value: 0 },
    uPlayerPosition: { value: new THREE.Vector3(0, 0, 0) },
    uPlayerVelocity: { value: new THREE.Vector3(0, 0, 0) },
    uPlayerSpeedMps: { value: 0 },
    uSunDirection: { value: new THREE.Vector3(0.45, 0.2, -0.87).normalize() },
    uSunColor: { value: new THREE.Color('#ffb86c') },
    uSkyZenithColor: { value: new THREE.Color('#1e3a5f') },
    uSkyHorizonColor: { value: new THREE.Color('#f4a261') },
    uFogColor: { value: new THREE.Color('#dfa67c') },
    uFogDensity: { value: 0.00125 },
    uNightFactor: { value: 0.08 },
    uWetness: { value: 0.0 },
    uCloudCoverage: { value: 0.44 },
    uCloudDensity: { value: 0.85 },
    uCloudAltitudeMin: { value: 1400.0 },
    uCloudAltitudeMax: { value: 3200.0 },
    uWaterChoppiness: { value: 0.78 },
    uWaterClarity: { value: 0.84 },
    uInteractiveWaveTex: { value: getFallbackWaveTexture() },
  };

  public updateFrame(params: {
    timeSec: number;
    worldOffset: THREE.Vector3;
    playerPos: THREE.Vector3;
    playerVel: THREE.Vector3;
    playerSpeedMps: number;
    windSpeedBase?: number;
    nightFactor: number;
    wetness: number;
    sunDirection: THREE.Vector3;
    sunColor: THREE.Color;
    skyZenithColor?: THREE.Color;
    skyHorizonColor?: THREE.Color;
    fogColor: THREE.Color;
    fogDensity: number;
    cloudCoverage?: number;
    cloudDensity?: number;
    waterChoppiness?: number;
    waterClarity?: number;
  }): void {
    const u = this.uniforms;
    u.uTime.value = params.timeSec;
    u.uWorldOffset.value.copy(params.worldOffset);

    const windAngle = 0.68 + Math.sin(params.timeSec * 0.028) * 0.34;
    u.uWindDirection.value.set(Math.cos(windAngle), Math.sin(windAngle)).normalize();

    const gustMod =
      0.5 +
      0.32 * Math.sin(params.timeSec * 0.41) +
      0.18 * Math.cos(params.timeSec * 0.89 + 1.2);
    const baseWind = params.windSpeedBase ?? 0.42;
    u.uWindSpeed.value = THREE.MathUtils.clamp(
      baseWind * (0.72 + 0.56 * gustMod) + params.wetness * 0.22,
      0.18,
      1.0
    );
    u.uWindGustPhase.value = params.timeSec * (0.95 + u.uWindSpeed.value * 0.65);

    u.uPlayerPosition.value.copy(params.playerPos);
    u.uPlayerVelocity.value.copy(params.playerVel);
    u.uPlayerSpeedMps.value = params.playerSpeedMps;

    u.uSunDirection.value.copy(params.sunDirection).normalize();
    u.uSunColor.value.copy(params.sunColor);
    if (params.skyZenithColor) u.uSkyZenithColor.value.copy(params.skyZenithColor);
    if (params.skyHorizonColor) u.uSkyHorizonColor.value.copy(params.skyHorizonColor);
    u.uFogColor.value.copy(params.fogColor);
    u.uFogDensity.value = params.fogDensity;
    u.uNightFactor.value = params.nightFactor;
    u.uWetness.value = params.wetness;

    if (params.cloudCoverage !== undefined) u.uCloudCoverage.value = params.cloudCoverage;
    if (params.cloudDensity !== undefined) u.uCloudDensity.value = params.cloudDensity;
    u.uWaterChoppiness.value =
      params.waterChoppiness ?? THREE.MathUtils.clamp(0.62 + u.uWindSpeed.value * 0.55 + params.wetness * 0.35, 0.3, 1.35);
    u.uWaterClarity.value =
      params.waterClarity ?? THREE.MathUtils.clamp(0.88 - params.wetness * 0.24, 0.35, 1.0);
  }

  public bindUniforms(target: Record<string, THREE.IUniform<unknown>>): void {
    const src = this.uniforms;
    target.uTime = src.uTime;
    target.uWorldOffset = src.uWorldOffset;
    target.uWindDirection = src.uWindDirection;
    target.uWindSpeed = src.uWindSpeed;
    target.uWindGustPhase = src.uWindGustPhase;
    target.uPlayerPosition = src.uPlayerPosition;
    target.uPlayerVelocity = src.uPlayerVelocity;
    target.uPlayerSpeedMps = src.uPlayerSpeedMps;
    target.uSunDirection = src.uSunDirection;
    target.uSunColor = src.uSunColor;
    target.uSkyZenithColor = src.uSkyZenithColor;
    target.uSkyHorizonColor = src.uSkyHorizonColor;
    target.uFogColor = src.uFogColor;
    target.uFogDensity = src.uFogDensity;
    target.uNightFactor = src.uNightFactor;
    target.uWetness = src.uWetness;
    target.uCloudCoverage = src.uCloudCoverage;
    target.uCloudDensity = src.uCloudDensity;
    target.uCloudAltitudeMin = src.uCloudAltitudeMin;
    target.uCloudAltitudeMax = src.uCloudAltitudeMax;
    target.uWaterChoppiness = src.uWaterChoppiness;
    target.uWaterClarity = src.uWaterClarity;
    target.uInteractiveWaveTex = src.uInteractiveWaveTex;
  }
}

export const WorldEnvironmentState = new WorldEnvironmentStore();
