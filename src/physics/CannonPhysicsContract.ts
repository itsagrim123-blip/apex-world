import type * as THREE from 'three';
import { VEHICLE_AXIS_GROUND_RULE } from '../core/PerfAndLookSpec';
import type { SurfaceType } from '../types/sim';

/**
 * Exact baseline parameters extracted from cconsta1/threejs_car_demo
 * (`src/Car.js`, `src/ChaseCamera.js`, `src/Floor.js`, `src/script.js`),
 * paired with supercar scaling targets for APEX INFINITE.
 */
export const CANNON_DEMO_REFERENCE_PARAMS = {
  gravityY: -9.82,
  solverIterations: 20,
  fixedTimeStep: 1 / 90,
  maxSubSteps: 3,
  // Reference demo body/wheel baseline
  demoChassisMassKg: 4,
  demoWheelMassKg: 1,
  demoChassisOffsetY: 0.3,
  demoMaxForce: 10,
  demoMaxSpeedMs: 15,
  demoMaxSteerRad: Math.PI / 8,
  demoMaxSideAccel: 4,
  demoWheelBaseM: 2.4,
  demoSteerSpeed: 8,
  demoSteeringWheelTurns: 3,
  demoWheelFriction: 0.8,
  demoChasePivotLocal: [0, 2.0, 6.0] as const, // rotated (-Z forward) equivalent of demo (0, -6, 2)
  demoChaseLerpRate: 21, // 1 - Math.exp(-21 * dt) (~0.3 per frame @ 60fps)
  // APEX INFINITE supercar scaled RigidVehicle parameters
  supercarMassKg: 1350,
  supercarWheelMassKg: 26,
  supercarChassisHalfExtents: [0.98, 0.36, 2.18] as const,
  supercarChassisOffsetY: 0.34, // box collider raised above COM -> lowers CG for planted cornering
  supercarWheelBaseM: 2.7,
  supercarFrontRadiusM: VEHICLE_AXIS_GROUND_RULE.frontWheelRadiusM,
  supercarFrontWidthM: 0.265,
  supercarRearRadiusM: VEHICLE_AXIS_GROUND_RULE.rearWheelRadiusM,
  supercarRearWidthM: 0.315,
  supercarFrontAxleZ: -1.36,
  supercarRearAxleZ: 1.34,
  supercarFrontHalfTrackM: Math.abs(VEHICLE_AXIS_GROUND_RULE.wheelCenters.fl[0]),
  supercarRearHalfTrackM: Math.abs(VEHICLE_AXIS_GROUND_RULE.wheelCenters.rl[0]),
  supercarMaxSpeedMs: 92, // ~331 km/h
  supercarMaxSteerRad: Math.PI / 7, // ~25.7 deg low-speed lock
  supercarMaxSideAccel: 26.0, // high-speed lateral acceleration cap for RigidVehicle cylinder tires
  supercarSteerSpeed: 9.0,
  contactFriction: 0.85,
  contactRestitution: 0.05,
  contactStiffness: 1e7,
} as const;

export type InputAction =
  | 'shiftUp'
  | 'shiftDown'
  | 'cycleCamera'
  | 'toggleLights'
  | 'cycleTimeWeather'
  | 'togglePhoto'
  | 'toggleGarage'
  | 'toggleModeMenu'
  | 'resetCar';

/**
 * Mobile / legacy input payload accepted by VehicleInputRouter.
 * Steering convention: -1 = left, +1 = right.
 */
export interface ControlInputs {
  throttle: number; // 0..1
  brake: number; // 0..1
  steer: number; // -1 = left, +1 = right
  handbrake: boolean;
  nitrous: boolean;
  reset?: boolean;
  isGamepadActive?: boolean;
}

/**
 * Unified input contract consumed by CannonCarPhysics every fixed sub-step.
 * Steering convention: -1 = left, +1 = right.
 */
export interface VehicleControlInput {
  throttle: number;
  brake: number;
  steer: number;
  handbrake: boolean;
  nitro: boolean;
  reset: boolean;
}

export interface WheelTransformSample {
  position: THREE.Vector3;
  quaternion: THREE.Quaternion;
  isGrounded: boolean;
  slipRatio: number;
  contactPoint?: THREE.Vector3;
  contactNormal?: THREE.Vector3;
  surface?: SurfaceType;
  spinAngle?: number;
  steerAngleRad?: number;
  angularSpeed?: number;
  brakeTempC?: number;
  tireTempC?: number;
}

export interface WaterSprayImpulseEvent {
  pos: THREE.Vector3;
  vel: THREE.Vector3;
  intensity: number;
}

export interface WaterWakeImpulseEvent {
  absX: number;
  absZ: number;
  radiusM: number;
  strength: number;
}

/**
 * Unified physics state & powertrain telemetry snapshot shared by visual rig sync,
 * chase/hood/cockpit cameras, HUDs, Web Audio synthesizer, VFX, and hydrodynamics.
 */
export interface VehicleTelemetry {
  position: THREE.Vector3;
  quaternion: THREE.Quaternion;
  velocity: THREE.Vector3;
  speedMps: number;
  speedKmh: number;
  rpm: number;
  gear: number;
  steerAngle: number;
  wheelWorldTransforms: WheelTransformSample[];
  driftAngleDeg: number;
  isGrounded: boolean;
  nitroCharge: number;

  // Extended telemetry for HUD, Audio, Water, and Surface Reaction VFX
  gearLabel: string;
  forwardSpeedMs: number;
  maxRpm: number;
  turboPsi: number;
  nitrousActive: boolean;
  backfire: boolean;
  bov: boolean;
  isDrifting: boolean;
  drsActive: boolean;
  airbrakeActive: boolean;
  activeWingAngleRad: number;
  pitchRad: number;
  rollRad: number;
  gLat: number;
  gLong: number;
  splineS: number;
  distanceMeters: number;
  inTunnel: boolean;
  primarySurface: SurfaceType;
  waterDepthM: number;
  aquaplaneFactor: number;
  isWaterSubmerged: boolean;
  isHydroLocked: boolean;
  waterAlert: string | null;
  collisionImpulse: number;
  scrapeIntensity: number;
  hasScrapeContact: boolean;
  scrapeContactWorld: THREE.Vector3;
  scrapeNormalWorld: THREE.Vector3;
}
