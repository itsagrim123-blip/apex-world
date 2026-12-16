export type TimeOfDayPreset =
  | 'golden_hour'
  | 'high_noon'
  | 'retro_sunset'
  | 'overcast_mist'
  | 'deep_dusk'
  | 'midnight_neon';
export type WeatherMode = 'clear' | 'rain';
export type GraphicsPreset = 'ultra' | 'high' | 'balanced' | 'performance';
export type ColorLutPreset = 'natural_filmic' | 'golden_kodak' | 'midnight_rain' | 'motorsport_broadcast';
export type ShadowResolution = 1024 | 2048 | 4096;
export type DrivetrainMode = 'RWD' | 'AWD' | 'FWD';
export type TransmissionMode = 'AUTO' | 'MANUAL';
export type CameraMode = 'chase' | 'hood' | 'cockpit' | 'photo';
export type PaintFinish = 'metallic' | 'matte' | 'satin' | 'iridescent';
export type BiomeId = 'coastal' | 'alpine' | 'metropolis' | 'desert';
export type SurfaceType = 'dry_asphalt' | 'wet_asphalt' | 'rumble_strip' | 'offroad';
export type SpeedUnit = 'KMH' | 'MPH';

// Phase 3: Competitive Modes & Ghost Replay
export type GameModeId = 'freeroam' | 'race' | 'time_attack';
export type RaceStatus = 'countdown' | 'racing' | 'finished';

export interface RivalTelemetry {
  id: number;
  name: string;
  color: string;
  splineS: number;
  speedKmh: number;
  rank: number;
  gapSeconds: number;
  lateralX: number;
  minimapX: number;
  minimapY: number;
}

export interface PostRunResults {
  finished: boolean;
  won: boolean;
  mode: GameModeId;
  finalPosition: number;
  totalRacers: number;
  checkpointsCleared: number;
  totalCheckpoints: number;
  elapsedSec: number;
  bestTimeSec: number | null;
  topSpeedKmh: number;
  bestDriftScore: number;
  cleanOvertakes: number;
  isNewRecord: boolean;
}

export interface ModeStateSnapshot {
  mode: GameModeId;
  status: RaceStatus;
  countdownSec: number;
  position: number;
  totalRacers: number;
  gapToLeaderSec: number;
  gapToNextRivalSec: number | null;
  raceTargetMeters: number;
  raceProgressPct: number;
  rubberBanding: boolean;
  checkpointsCleared: number;
  totalCheckpoints: number;
  timeRemainingSec: number;
  elapsedSec: number;
  lastSpeedTrapKmh: number | null;
  ghostEnabled: boolean;
  ghostActive: boolean;
  ghostDeltaSec: number | null;
  rivals: RivalTelemetry[];
  resultsSummary: PostRunResults | null;
}

// Phase 3: 3D Showroom & Modular Body Kits
export type BodyKitId = 'factory' | 'gt3_widebody' | 'street_aero';
export type RearWingId = 'active_flush' | 'swan_neck_gt' | 'ducktail';
export type WheelStyleId = 'five_spoke' | 'multi_mesh' | 'turbofan' | 'deep_dish';
export type ShowroomCameraPreset = 'hero' | 'rear_diffuser' | 'wheel_brake' | 'cockpit';

export interface CustomizationConfig {
  bodyKit: BodyKitId;
  rearWing: RearWingId;
  wheelStyle: WheelStyleId;
  caliperColor: string;
  paintColor: string;
  paintFinish: PaintFinish;
  carbonHood: boolean;
  windowTint: number; // 0.25..0.90
  underglowEnabled: boolean;
  underglowColor: string;
  camberDeg: number; // -6.0..0.0 (negative top-inward camber)
}

export interface SavedCarBuild {
  slot: 0 | 1 | 2;
  name: string;
  customization: CustomizationConfig;
  rideHeightOffset: number;
  updatedAt: number;
}

export interface TuningConfig {
  rideHeightOffset: number; // -0.05 to +0.05 m
  suspensionStiffness: number; // 0.65 to 1.55
  downforceMultiplier: number; // 0.5 to 1.8
  brakeBias: number; // 0.48 to 0.78 (front fraction)
  drivetrain: DrivetrainMode;
  transmission: TransmissionMode;
  abs: boolean;
  tcs: boolean;
  esc: boolean;
  driftAssist: boolean;
  mechanicalWear: boolean;
  paintColor: string;
  paintFinish: PaintFinish;
}

export interface WorldSettings {
  timeOfDay: TimeOfDayPreset;
  weather: WeatherMode;
  rainIntensity: number; // 0 to 1
  graphics: GraphicsPreset;
  speedUnit: SpeedUnit;
  soundMuted: boolean;
  masterVolume: number;
  colorLut?: ColorLutPreset;
}

// Phase 4: Pro Graphics Settings & Optical Photo Mode
export interface GraphicsSettings {
  preset: GraphicsPreset;
  planarReflections: boolean;
  rainBeading: boolean;
  bokehDof: boolean;
  volumetricFog: boolean;
  motionBlur: boolean;
  anamorphicGlare: boolean;
  eyeAdaptation: boolean;
  auto60FpsScaler: boolean;
  shadowQuality: ShadowResolution;
  renderScale: number; // 0.75..2.0
  colorLut: ColorLutPreset;
}

export interface PhotoModeSettings {
  apertureFStop: number; // 1.4..16.0
  focalLengthMm: number; // 24..135
  shutterSpeedRecip: number; // 30..2000 (1/Ns; low values smear wheels & background)
  exposureBias: number; // -2.0..+2.0 EV
  contrast: number; // 0.75..1.35
  colorLut: ColorLutPreset;
  steerAngleDeg: number; // -32..+32 hero wheel turn
  headlightsOn: boolean;
  hazardsOn: boolean;
  focusDistanceM: number; // meters
  autoFocus: boolean;
  cameraRollDeg: number; // -35..+35
}

export interface WheelTelemetry {
  id: 'FL' | 'FR' | 'RL' | 'RR';
  grounded: boolean;
  compression: number; // 0..1
  slipRatio: number;
  slipAngleDeg: number;
  tireTempC: number;
  brakeTempC: number;
  tireWear: number; // 1 = fresh, 0 = worn
  angularVelocity: number;
  steerAngleRad: number;
  spinAngle: number;
  hubOffsetY: number;
  surface: SurfaceType;
  loadN: number;
  contactX: number;
  contactY: number;
  contactZ: number;
  normalX: number;
  normalY: number;
  normalZ: number;
}

export interface ScoreEventItem {
  id: number;
  label: string;
  points: number;
  tone: 'drift' | 'nearmiss' | 'slipstream' | 'speed';
  timestamp: number;
}

export interface MinimapSample {
  x: number; // normalized -1..1 relative to car forward/right
  y: number;
}

export interface MinimapTrafficDot {
  x: number;
  y: number;
  oncoming: boolean;
}

export interface TelemetrySnapshot {
  speedMs: number;
  speedKmh: number;
  speedMph: number;
  rpm: number;
  maxRpm: number;
  gear: number; // -1 = R, 0 = N, 1..6
  gearLabel: string;
  throttle: number;
  brake: number;
  handbrake: boolean;
  steering: number;
  turboPsi: number;
  nitrousPct: number;
  nitrousActive: boolean;
  backfirePulse: number; // 0..1 decays fast
  bovPulse: number; // 0..1 decays fast
  gLat: number;
  gLong: number;
  pitchRad: number;
  rollRad: number;
  yawRate: number;
  driftAngleDeg: number;
  isDrifting: boolean;
  drsActive: boolean;
  airbrakeActive: boolean;
  inTunnel: boolean;
  slipstreaming: boolean;
  absActive: boolean;
  tcsActive: boolean;
  escActive: boolean;
  wheels: [WheelTelemetry, WheelTelemetry, WheelTelemetry, WheelTelemetry];
  distanceKm: number;
  splineS: number;
  biome: BiomeId;
  biomeName: string;
  biomeProgress: number;
  score: number;
  comboMultiplier: number;
  activeDriftScore: number;
  nearMissCount: number;
  topSpeedKmh: number;
  biomeBanner: string | null;
  eventFeed: ScoreEventItem[];
  minimapPoints: MinimapSample[];
  minimapTraffic: MinimapTrafficDot[];
  fps: number;
  mechanicalHealth: number;
  headlightsOn: boolean;
  cameraMode: CameraMode;
  isPhotoMode: boolean;
  customModelName: string | null;
  waterDepthM?: number;
  aquaplaneFactor?: number;
  isSubmerged?: boolean;
  isHydroLocked?: boolean;
  waterAlert?: string | null;
  modeState?: ModeStateSnapshot;
  customization?: CustomizationConfig;
  inShowroom?: boolean;
  graphicsSettings?: GraphicsSettings;
  effectiveRenderScale?: number;
  currentExposure?: number;
}

export const DEFAULT_TUNING: TuningConfig = {
  rideHeightOffset: 0,
  suspensionStiffness: 1.0,
  downforceMultiplier: 1.0,
  brakeBias: 0.62,
  drivetrain: 'RWD',
  transmission: 'AUTO',
  abs: true,
  tcs: true,
  esc: false,
  driftAssist: true,
  mechanicalWear: false,
  paintColor: '#c8102e',
  paintFinish: 'metallic',
};

export const DEFAULT_WORLD_SETTINGS: WorldSettings = {
  timeOfDay: 'golden_hour',
  weather: 'clear',
  rainIntensity: 0.8,
  graphics: 'high',
  speedUnit: 'KMH',
  soundMuted: false,
  masterVolume: 0.65,
};

export const DEFAULT_CUSTOMIZATION: CustomizationConfig = {
  bodyKit: 'factory',
  rearWing: 'active_flush',
  wheelStyle: 'multi_mesh',
  caliperColor: '#e11d48',
  paintColor: '#c8102e',
  paintFinish: 'metallic',
  carbonHood: false,
  windowTint: 0.48,
  underglowEnabled: false,
  underglowColor: '#22d3ee',
  camberDeg: -1.5,
};

export const DEFAULT_GRAPHICS_SETTINGS: GraphicsSettings = {
  preset: 'high',
  planarReflections: true,
  rainBeading: true,
  bokehDof: true,
  volumetricFog: true,
  motionBlur: true,
  anamorphicGlare: true,
  eyeAdaptation: true,
  auto60FpsScaler: true,
  shadowQuality: 2048,
  renderScale: 1.25,
  colorLut: 'natural_filmic',
};

export const DEFAULT_PHOTO_MODE_SETTINGS: PhotoModeSettings = {
  apertureFStop: 2.2,
  focalLengthMm: 50,
  shutterSpeedRecip: 500,
  exposureBias: 0.0,
  contrast: 1.04,
  colorLut: 'natural_filmic',
  steerAngleDeg: 18,
  headlightsOn: true,
  hazardsOn: false,
  focusDistanceM: 5.8,
  autoFocus: true,
  cameraRollDeg: 0,
};
