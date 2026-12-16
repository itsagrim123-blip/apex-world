import * as THREE from 'three';
import type { BiomeId } from '../types/sim';
import { WORLD_BIOME_BLEND_M, WORLD_BIOME_LENGTH_M } from './WorldQuery';

export interface BiomeSpec {
  id: BiomeId;
  name: string;
  groundColor: string;
  cliffColor: string;
  fogColor: string;
  curveIntensity: number;
  elevationIntensity: number;
  hasOcean: boolean;
  nightAccentBias: number;
}

export const BIOME_LENGTH_M = WORLD_BIOME_LENGTH_M;
export const BIOME_BLEND_M = WORLD_BIOME_BLEND_M;

export const BIOME_ORDER: BiomeId[] = ['coastal', 'alpine', 'metropolis', 'desert'];

export const BIOME_SPECS: Record<BiomeId, BiomeSpec> = {
  coastal: {
    id: 'coastal',
    name: 'Pacific Coastal Highway',
    groundColor: '#7a7257',
    cliffColor: '#696259',
    fogColor: '#dfa67c',
    curveIntensity: 0.78,
    elevationIntensity: 0.72,
    hasOcean: true,
    nightAccentBias: 0.08,
  },
  alpine: {
    id: 'alpine',
    name: 'High Alpine Timberline Pass',
    groundColor: '#3d523a',
    cliffColor: '#56606b',
    fogColor: '#8ba4bc',
    curveIntensity: 1.26,
    elevationIntensity: 1.32,
    hasOcean: false,
    nightAccentBias: 0.12,
  },
  metropolis: {
    id: 'metropolis',
    name: 'Metropolitan Expressway & Harbor',
    groundColor: '#2c313b',
    cliffColor: '#363d4a',
    fogColor: '#131f3b',
    curveIntensity: 0.62,
    elevationIntensity: 0.48,
    hasOcean: false,
    nightAccentBias: 1.0,
  },
  desert: {
    id: 'desert',
    name: 'Red Rock Desert Canyon',
    groundColor: '#9e5338',
    cliffColor: '#833721',
    fogColor: '#d9845b',
    curveIntensity: 0.94,
    elevationIntensity: 0.86,
    hasOcean: false,
    nightAccentBias: 0.15,
  },
};

export interface BiomeBlendResult {
  primary: BiomeSpec;
  secondary: BiomeSpec;
  blendT: number; // 0 = pure primary, 1 = pure secondary
  biomeProgress: number; // 0..1 within 3km biome
  groundColor: THREE.Color;
  cliffColor: THREE.Color;
  fogColor: THREE.Color;
  curveIntensity: number;
  elevationIntensity: number;
  oceanFactor: number;
  neonFactor: number;
}

function smoothstep(edge0: number, edge1: number, x: number): number {
  const t = Math.max(0, Math.min(1, (x - edge0) / (edge1 - edge0)));
  return t * t * (3 - 2 * t);
}

export function sampleBiomeBlend(sMeters: number): BiomeBlendResult {
  const clampedS = Math.max(0, sMeters);
  const idx = Math.floor(clampedS / BIOME_LENGTH_M);
  const localS = clampedS - idx * BIOME_LENGTH_M;

  const primaryId = BIOME_ORDER[idx % BIOME_ORDER.length];
  const secondaryId = BIOME_ORDER[(idx + 1) % BIOME_ORDER.length];
  const primary = BIOME_SPECS[primaryId];
  const secondary = BIOME_SPECS[secondaryId];

  const blendStart = BIOME_LENGTH_M - BIOME_BLEND_M;
  const blendT = localS > blendStart ? smoothstep(blendStart, BIOME_LENGTH_M, localS) : 0;

  const groundColor = new THREE.Color(primary.groundColor).lerp(
    new THREE.Color(secondary.groundColor),
    blendT
  );
  const cliffColor = new THREE.Color(primary.cliffColor).lerp(
    new THREE.Color(secondary.cliffColor),
    blendT
  );
  const fogColor = new THREE.Color(primary.fogColor).lerp(
    new THREE.Color(secondary.fogColor),
    blendT
  );

  return {
    primary,
    secondary,
    blendT,
    biomeProgress: localS / BIOME_LENGTH_M,
    groundColor,
    cliffColor,
    fogColor,
    curveIntensity: THREE.MathUtils.lerp(primary.curveIntensity, secondary.curveIntensity, blendT),
    elevationIntensity: THREE.MathUtils.lerp(
      primary.elevationIntensity,
      secondary.elevationIntensity,
      blendT
    ),
    oceanFactor: THREE.MathUtils.lerp(primary.hasOcean ? 1 : 0, secondary.hasOcean ? 1 : 0, blendT),
    neonFactor: THREE.MathUtils.lerp(primary.nightAccentBias, secondary.nightAccentBias, blendT),
  };
}
