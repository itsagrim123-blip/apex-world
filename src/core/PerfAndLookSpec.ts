/**
 * PerfAndLookSpec.ts — Single Source of Truth for APEX INFINITE Rescue & Photorealism Overhaul.
 * Imported by renderer, post-processing, physics, vehicles, terrain, foliage, atmosphere, props, and UI.
 */
import * as THREE from 'three';

export interface PlatformPerfBudget {
  readonly maxDrawCalls: number;
  readonly maxTriangles: number;
  readonly targetFps: number;
  readonly maxFrameMs: number;
  readonly maxDpr: number;
  readonly shadowMapSize: number;
  readonly shadowFrustumHalfM: number;
  readonly terrainAheadM: number;
  readonly terrainBehindM: number;
  readonly terrainDenseRadiusM: number;
  readonly terrainDenseStepM: number;
  readonly terrainOuterStepM: number;
  readonly treeMaxDistanceM: number;
  readonly treeShadowMaxDistanceM: number;
  readonly grassMaxInstances: number;
  readonly grassFadeStartM: number;
  readonly grassFadeEndM: number;
  readonly npcMaxFullDetail: number;
  readonly npcFullDetailRadiusM: number;
  readonly npcShadowMaxRadiusM: number;
  readonly npcMaxTotalActive: number;
  readonly cloudFboScale: number;
  readonly cloudMaxSteps: number;
  readonly propMaxDistanceM: number;
  readonly useSmaa: boolean;
  readonly useHalfResBloom: boolean;
  readonly usePlanarSceneRerender: boolean;
}

export const PERF_BUDGET: Readonly<Record<'desktop' | 'mobile', PlatformPerfBudget>> = {
  desktop: {
    maxDrawCalls: 120,
    maxTriangles: 650_000,
    targetFps: 60,
    maxFrameMs: 16.6,
    maxDpr: 1.5,
    shadowMapSize: 2048,
    shadowFrustumHalfM: 28, // 56m x 56m tight frustum around player car
    terrainAheadM: 640,
    terrainBehindM: 140,
    terrainDenseRadiusM: 50,
    terrainDenseStepM: 2.5,
    terrainOuterStepM: 14,
    treeMaxDistanceM: 210,
    treeShadowMaxDistanceM: 48,
    grassMaxInstances: 38_000,
    grassFadeStartM: 42,
    grassFadeEndM: 58,
    npcMaxFullDetail: 12,
    npcFullDetailRadiusM: 135,
    npcShadowMaxRadiusM: 65,
    npcMaxTotalActive: 18,
    cloudFboScale: 0.42,
    cloudMaxSteps: 22,
    propMaxDistanceM: 220,
    useSmaa: true,
    useHalfResBloom: true,
    usePlanarSceneRerender: false,
  },
  mobile: {
    maxDrawCalls: 60,
    maxTriangles: 250_000,
    targetFps: 45,
    maxFrameMs: 22.0,
    maxDpr: 1.2,
    shadowMapSize: 1024,
    shadowFrustumHalfM: 22,
    terrainAheadM: 420,
    terrainBehindM: 100,
    terrainDenseRadiusM: 36,
    terrainDenseStepM: 3.5,
    terrainOuterStepM: 18,
    treeMaxDistanceM: 135,
    treeShadowMaxDistanceM: 0, // Contact shadows / vertex lighting only on mobile
    grassMaxInstances: 14_000,
    grassFadeStartM: 28,
    grassFadeEndM: 40,
    npcMaxFullDetail: 6,
    npcFullDetailRadiusM: 95,
    npcShadowMaxRadiusM: 0,
    npcMaxTotalActive: 10,
    cloudFboScale: 0.32,
    cloudMaxSteps: 16,
    propMaxDistanceM: 145,
    useSmaa: false,
    useHalfResBloom: true,
    usePlanarSceneRerender: false,
  },
} as const;

/**
 * Unified Photorealistic Look Targets — Crisp Golden Hour default & surface calibration.
 * Eliminates washed-out brown fog, chalky carbon, pitch-black glass, and neon bloom blowout.
 */
export const LOOK_SPEC = {
  goldenHour: {
    sunElevationDeg: 14.0,
    sunAzimuthDeg: 28.0,
    sunColorHex: '#FFD09A',
    sunIntensity: 3.4,
    hemiSkyHex: '#6E94C4',
    hemiGroundHex: '#4A433B',
    hemiIntensity: 0.85,
    skyZenithHex: '#25538E',
    skyHorizonHex: '#F3B47C',
    fogColorHex: '#C79B74',
    fogDensity: 0.00052, // Restrained horizon haze — preserves deep asphalt blacks
    cloudUnderColorHex: '#6E88AC',
    cloudSilverColorHex: '#FFE0B5',
  },
  shadows: {
    bias: -0.00035,
    normalBias: 0.025,
    mapSizeDesktop: 2048,
    mapSizeMobile: 1024,
    frustumHalfM: 28,
    near: 1.0,
    far: 180.0,
  },
  postProcessing: {
    toneMapping: THREE.ACESFilmicToneMapping,
    toneMappingExposure: 0.98,
    gradeContrast: 1.06,
    gradeSaturation: 1.04,
    bloomLuminanceThreshold: 1.18,
    bloomIntensity: 0.32,
    bloomRadius: 0.40,
    vignetteDarkness: 0.18,
    vignetteOffset: 0.34,
  },
  roadSurface: {
    asphaltBaseHex: '#22252A',
    asphaltTrackHex: '#191C21',
    asphaltDryRoughness: 0.76,
    asphaltTireTrackRoughness: 0.52,
    asphaltWetRoughness: 0.16,
    asphaltNormalScale: 0.48,
  },
  vehicleMaterials: {
    paintMetalness: 0.72,
    paintRoughness: 0.16,
    paintClearcoat: 1.0,
    paintClearcoatRoughness: 0.045,
    paintEnvMapIntensity: 1.35,
    carbonColorHex: '#181A1F',
    carbonMetalness: 0.08,
    carbonRoughness: 0.48,
    carbonClearcoat: 0.28,
    glassColorHex: '#1B2834',
    glassOpacity: 0.58,
    glassRoughness: 0.06,
    glassMetalness: 0.12,
    glassEnvMapIntensity: 1.55,
    tireRubberHex: '#1C1E22',
    tireRoughness: 0.78,
  },
  foliage: {
    canopyAlphaTest: 0.45,
    trunkBarkHex: '#4E3F33',
    foliageBacklitStrength: 0.38,
  },
  ui: {
    telemetryRateHz: 15, // 66.7ms throttle prevents React reconciliation thrash
  },
} as const;

/**
 * Mandatory Texture Color-Space Discipline:
 * - Color-carrying maps (albedo/map, emissiveMap) -> THREE.SRGBColorSpace
 * - Data maps (normalMap, roughnessMap, metalnessMap, aoMap, bumpMap) -> THREE.NoColorSpace
 */
export const TEXTURE_COLORSPACE_RULES = {
  colorMaps: ['map', 'emissiveMap'] as const,
  linearDataMaps: ['normalMap', 'roughnessMap', 'metalnessMap', 'aoMap', 'bumpMap'] as const,
} as const;

export function enforceTextureColorSpace(
  tex: THREE.Texture | null | undefined,
  kind: 'color' | 'data',
): void {
  if (!tex) return;
  const target = kind === 'color' ? THREE.SRGBColorSpace : THREE.NoColorSpace;
  if (tex.colorSpace !== target) {
    tex.colorSpace = target;
    tex.needsUpdate = true;
  }
}

export function normalizeMaterialTextureSpaces(mat: THREE.Material): void {
  const m = mat as unknown as Record<string, unknown>;
  for (const key of TEXTURE_COLORSPACE_RULES.colorMaps) {
    const tex = m[key];
    if (tex && typeof tex === 'object' && 'isTexture' in tex) {
      enforceTextureColorSpace(tex as THREE.Texture, 'color');
    }
  }
  for (const key of TEXTURE_COLORSPACE_RULES.linearDataMaps) {
    const tex = m[key];
    if (tex && typeof tex === 'object' && 'isTexture' in tex) {
      enforceTextureColorSpace(tex as THREE.Texture, 'data');
    }
  }
}

/**
 * Verified Forward Axis & Exact Ground/Axle Spec from player-apex-supercar.glb & WorldQuery.
 */
export const VEHICLE_AXIS_GROUND_RULE = {
  playerGlbPath: '/models/player/player-apex-supercar.glb',
  forwardAxis: '-Z' as const,
  chassisBoundsMinY: 0.0,
  chassisBoundsMaxY: 1.1487,
  roadSurfaceOffsetY: 0.0,
  frontWheelRadiusM: 0.345,
  rearWheelRadiusM: 0.36,
  wheelCenters: {
    fl: [-0.85, 0.3464, -1.3601] as const,
    fr: [0.85, 0.3464, -1.3601] as const,
    rl: [-0.87, 0.3614, 1.3399] as const,
    rr: [0.87, 0.3614, 1.3399] as const,
  },
} as const;
