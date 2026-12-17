import type { AudioFrameInput } from '../audio/SoundEngine';
import type {
  DrivetrainMode,
  SurfaceType,
  TransmissionMode,
  TuningConfig,
  WorldSettings,
} from '../types/sim';
import {
  CANNON_DEMO_REFERENCE_PARAMS,
  type VehicleTelemetry,
} from './CannonPhysicsContract';

export const POWERTRAIN_IDLE_RPM = 900;
export const POWERTRAIN_REDLINE_RPM = 8400;
export const POWERTRAIN_REV_LIMIT_BOUNCE_RPM = 8190;
export const POWERTRAIN_MAX_BOOST_PSI = 18.8;
export const POWERTRAIN_NITRO_BOOST_PSI = 21.4;
export const POWERTRAIN_FINAL_DRIVE = 3.42;

// Indexed by (gear + 1): [-1 = R, 0 = N, 1..6]
const GEAR_RATIOS: readonly number[] = [-3.3, 0, 3.18, 2.18, 1.6, 1.24, 1.02, 0.88];
const GEAR_LABELS: readonly string[] = ['R', 'N', '1', '2', '3', '4', '5', '6'];

const GRAVITY_MS2 = Math.abs(CANNON_DEMO_REFERENCE_PARAMS.gravityY);
const RAD_S_TO_RPM = 60 / (Math.PI * 2);

function clamp(v: number, min: number, max: number): number {
  return v < min ? min : v > max ? max : v;
}

function clamp01(v: number): number {
  return v < 0 ? 0 : v > 1 ? 1 : v;
}

export interface PowertrainTelemetryOptions {
  idleRpm?: number;
  redlineRpm?: number;
  finalDrive?: number;
  frontWheelRadiusM?: number;
  rearWheelRadiusM?: number;
  maxBoostPsi?: number;
}

export interface PowertrainStepInput {
  dt: number;
  throttle: number; // 0..1
  brake: number; // 0..1
  forwardSpeedMs: number; // signed speed along chassis forward (-Z)
  lateralSpeedMs?: number; // signed speed along chassis right (+X)
  speedMs?: number; // scalar speed magnitude
  /** Wheel angular speeds in rad/s [FL, FR, RL, RR] from cannon-es wheel bodies */
  wheelAngularSpeeds?: ReadonlyArray<number>;
  /** Optional per-wheel longitudinal slip ratios [FL, FR, RL, RR] */
  wheelSlipRatios?: ReadonlyArray<number>;
  drivetrain?: DrivetrainMode;
  transmission?: TransmissionMode;
  nitrousActive?: boolean;
  isHydroLocked?: boolean;
  yawRateRad?: number;
  gLong?: number;
  gLat?: number;
  accelLongMs2?: number;
  accelLatMs2?: number;
}

export interface PowertrainOutput {
  rpm: number;
  maxRpm: number;
  idleRpm: number;
  gear: number; // -1 = R, 0 = N, 1..6
  gearLabel: string; // 'R' | 'N' | '1'..'6'
  turboPsi: number;
  bovPulse: number; // 0..1 decaying pulse
  backfirePulse: number; // 0..1 decaying pulse
  bovTriggered: boolean;
  backfireTriggered: boolean;
  revLimiting: boolean;
  shiftProgress: number; // 0..1 during shift transient
  wheelspinFactor: number; // 0..1
  gLat: number;
  gLong: number;
  driveTorqueScale: number;
}

export interface PowertrainTelemetryFields {
  rpm: number;
  maxRpm: number;
  gear: number;
  gearLabel: string;
  turboPsi: number;
  backfirePulse: number;
  bovPulse: number;
  gLat: number;
  gLong: number;
}

export interface PowertrainAudioContext {
  throttle: number;
  tuning?: Pick<TuningConfig, 'transmission' | 'drivetrain'>;
  world?: Pick<WorldSettings, 'weather' | 'rainIntensity'>;
  isRaining?: boolean;
  rainIntensity?: number;
  isWet?: boolean;
  paused?: boolean;
  nitrousActive?: boolean;
  maxTireSlip?: number;
  surface?: SurfaceType;
}

const SHARED_AUDIO_FRAME_SCRATCH: AudioFrameInput = {
  rpm: POWERTRAIN_IDLE_RPM,
  maxRpm: POWERTRAIN_REDLINE_RPM,
  throttle: 0,
  gear: 1,
  speedMs: 0,
  turboPsi: 0,
  nitrousActive: false,
  maxTireSlip: 0,
  isWet: false,
  inTunnel: false,
  isRaining: false,
  rainIntensity: 0,
  paused: false,
  surface: 'dry_asphalt',
};

const SHARED_FIELDS_SCRATCH: PowertrainTelemetryFields = {
  rpm: POWERTRAIN_IDLE_RPM,
  maxRpm: POWERTRAIN_REDLINE_RPM,
  gear: 1,
  gearLabel: '1',
  turboPsi: 0,
  backfirePulse: 0,
  bovPulse: 0,
  gLat: 0,
  gLong: 0,
};

/**
 * Zero-allocation converter combining `VehicleTelemetry`, powertrain state, and tuning/world
 * context into a reusable `AudioFrameInput` payload for `SoundEngine.update(...)`.
 */
export function buildAudioFrameInput(
  telemetry: VehicleTelemetry,
  powertrain: Pick<PowertrainOutput, 'rpm' | 'maxRpm' | 'gear' | 'turboPsi'> | null,
  context: PowertrainAudioContext,
  out: AudioFrameInput = SHARED_AUDIO_FRAME_SCRATCH
): AudioFrameInput {
  let maxTireSlip = context.maxTireSlip;
  if (maxTireSlip === undefined) {
    maxTireSlip = 0;
    const wheels = telemetry.wheelWorldTransforms;
    for (let i = 0; i < wheels.length; i++) {
      const s = Math.abs(wheels[i].slipRatio);
      if (s > maxTireSlip) maxTireSlip = s;
    }
    const driftSlip = Math.abs(telemetry.driftAngleDeg) / 38;
    if (driftSlip > maxTireSlip) maxTireSlip = driftSlip;
  }

  const isRaining =
    context.isRaining !== undefined
      ? context.isRaining
      : context.world?.weather === 'rain';
  const rainIntensity =
    context.rainIntensity !== undefined
      ? context.rainIntensity
      : (context.world?.rainIntensity ?? 0);
  const isWet =
    context.isWet !== undefined
      ? context.isWet
      : (isRaining && !telemetry.inTunnel) || telemetry.aquaplaneFactor > 0.06;

  out.rpm = powertrain ? powertrain.rpm : telemetry.rpm;
  out.maxRpm = powertrain ? powertrain.maxRpm : telemetry.maxRpm;
  out.throttle = clamp01(context.throttle);
  out.gear = powertrain ? powertrain.gear : telemetry.gear;
  out.speedMs = telemetry.speedMps;
  out.turboPsi = powertrain ? powertrain.turboPsi : telemetry.turboPsi;
  out.nitrousActive = context.nitrousActive ?? telemetry.nitrousActive;
  out.maxTireSlip = maxTireSlip;
  out.isWet = isWet;
  out.inTunnel = telemetry.inTunnel;
  out.isRaining = isRaining;
  out.rainIntensity = clamp01(rainIntensity);
  out.paused = context.paused ?? false;
  out.surface = context.surface ?? telemetry.primarySurface;
  return out;
}

/**
 * 6-speed + Neutral + Reverse sequential/automatic supercar powertrain synthesizer.
 * Models cannon-es wheel angular speeds, wheelspin RPM flare, rev-limiter bounce,
 * twin-turbo boost spool, blow-off valve flutter (`bovPulse`), exhaust `backfirePulse`,
 * and longitudinal/lateral G-forces with zero per-frame heap allocations.
 */
export class PowertrainTelemetry {
  public readonly idleRpm: number;
  public readonly redlineRpm: number;
  public readonly finalDrive: number;
  public readonly frontWheelRadiusM: number;
  public readonly rearWheelRadiusM: number;
  public readonly maxBoostPsi: number;

  private gear = 1;
  private rpm: number;
  private turboPsi = 0;
  private bovPulse = 0;
  private backfirePulse = 0;
  private wheelspinFactor = 0;
  private gLat = 0;
  private gLong = 0;

  private lastForwardSpeedMs = 0;
  private lastLateralSpeedMs = 0;
  private hasPrevVelocity = false;
  private lastThrottle = 0;
  private recentThrottlePeak = 0;
  private lastNitrousActive = false;

  private shiftTimer = 0;
  private shiftCooldown = 0;
  private shiftDirection = 0;
  private pendingDownshiftBackfire = false;
  private pendingUpshiftBov = false;
  private bovCooldown = 0;
  private backfireCooldown = 0;
  private overrunBackfireCooldown = 0;
  private revLimiterPhase = 0;
  private idleJitterPhase = 0;

  private readonly output: PowertrainOutput;
  private readonly audioScratch: AudioFrameInput;

  constructor(options: PowertrainTelemetryOptions = {}) {
    this.idleRpm = options.idleRpm ?? POWERTRAIN_IDLE_RPM;
    this.redlineRpm = options.redlineRpm ?? POWERTRAIN_REDLINE_RPM;
    this.finalDrive = options.finalDrive ?? POWERTRAIN_FINAL_DRIVE;
    this.frontWheelRadiusM =
      options.frontWheelRadiusM ?? CANNON_DEMO_REFERENCE_PARAMS.supercarFrontRadiusM;
    this.rearWheelRadiusM =
      options.rearWheelRadiusM ?? CANNON_DEMO_REFERENCE_PARAMS.supercarRearRadiusM;
    this.maxBoostPsi = options.maxBoostPsi ?? POWERTRAIN_MAX_BOOST_PSI;
    this.rpm = this.idleRpm;

    this.output = {
      rpm: this.rpm,
      maxRpm: this.redlineRpm,
      idleRpm: this.idleRpm,
      gear: this.gear,
      gearLabel: GEAR_LABELS[this.gear + 1],
      turboPsi: 0,
      bovPulse: 0,
      backfirePulse: 0,
      bovTriggered: false,
      backfireTriggered: false,
      revLimiting: false,
      shiftProgress: 0,
      wheelspinFactor: 0,
      gLat: 0,
      gLong: 0,
      driveTorqueScale: 1,
    };

    this.audioScratch = { ...SHARED_AUDIO_FRAME_SCRATCH, rpm: this.rpm, maxRpm: this.redlineRpm };
  }

  public reset(): void {
    this.gear = 1;
    this.rpm = this.idleRpm;
    this.turboPsi = 0;
    this.bovPulse = 0;
    this.backfirePulse = 0;
    this.wheelspinFactor = 0;
    this.gLat = 0;
    this.gLong = 0;
    this.lastForwardSpeedMs = 0;
    this.lastLateralSpeedMs = 0;
    this.hasPrevVelocity = false;
    this.lastThrottle = 0;
    this.recentThrottlePeak = 0;
    this.lastNitrousActive = false;
    this.shiftTimer = 0;
    this.shiftCooldown = 0;
    this.shiftDirection = 0;
    this.pendingDownshiftBackfire = false;
    this.pendingUpshiftBov = false;
    this.bovCooldown = 0;
    this.backfireCooldown = 0;
    this.overrunBackfireCooldown = 0;
    this.revLimiterPhase = 0;
    this.idleJitterPhase = 0;
    this.syncOutput(false, false, false, 1);
  }

  public shiftUp(): boolean {
    if (this.gear >= 6) return false;
    return this.executeShift(this.gear + 1);
  }

  public shiftDown(): boolean {
    if (this.gear <= -1) return false;
    const nextGear = this.gear - 1;
    // Prevent engaging Reverse while rolling forward at highway speeds
    if (nextGear === -1 && this.lastForwardSpeedMs > 8.0) {
      return false;
    }
    return this.executeShift(nextGear);
  }

  public requestShift(delta: -1 | 1, _mode?: TransmissionMode): boolean {
    return delta > 0 ? this.shiftUp() : this.shiftDown();
  }

  public getGear(): number {
    return this.gear;
  }

  public getGearLabel(): string {
    return GEAR_LABELS[this.gear + 1];
  }

  public getState(): PowertrainOutput {
    return this.output;
  }

  public step(input: PowertrainStepInput): PowertrainOutput {
    const dt = clamp(input.dt, 1e-4, 0.05);
    const throttle = clamp01(input.throttle);
    const brake = clamp01(input.brake);
    const fwdMs = Number.isFinite(input.forwardSpeedMs) ? input.forwardSpeedMs : 0;
    const latMs = Number.isFinite(input.lateralSpeedMs) ? (input.lateralSpeedMs as number) : 0;
    const transmission: TransmissionMode = input.transmission ?? 'AUTO';
    const drivetrain: DrivetrainMode = input.drivetrain ?? 'RWD';
    const nitrousActive = Boolean(input.nitrousActive) && !input.isHydroLocked;
    const hydroLocked = Boolean(input.isHydroLocked);

    this.shiftCooldown = Math.max(0, this.shiftCooldown - dt);
    this.shiftTimer = Math.max(0, this.shiftTimer - dt);
    this.bovCooldown = Math.max(0, this.bovCooldown - dt);
    this.backfireCooldown = Math.max(0, this.backfireCooldown - dt);
    this.overrunBackfireCooldown = Math.max(0, this.overrunBackfireCooldown - dt);
    this.bovPulse = Math.max(0, this.bovPulse - dt * 6.0);
    this.backfirePulse = Math.max(0, this.backfirePulse - dt * 11.5);
    this.idleJitterPhase += dt * 7.2;

    let bovTriggered = false;
    let backfireTriggered = false;

    // 1. Update longitudinal & lateral G-forces smoothly
    this.updateGForces(dt, input, fwdMs, latMs);

    // 2. Compute driven wheel tangential speed & wheelspin flare factor
    const drivenRadius =
      drivetrain === 'FWD' ? this.frontWheelRadiusM : this.rearWheelRadiusM;
    const wheelLinearMs = this.computeDrivenWheelSpeedMs(
      input.wheelAngularSpeeds,
      drivetrain
    );
    const absFwdMs = Math.abs(fwdMs);
    const maxDrivenSlip = this.computeMaxDrivenSlip(input.wheelSlipRatios, drivetrain);
    const excessWheelMs = Math.max(0, wheelLinearMs - absFwdMs);
    const rawSpin = clamp01(
      Math.max(excessWheelMs / 13.5, (maxDrivenSlip - 0.14) / 0.65)
    );
    this.wheelspinFactor += (rawSpin - this.wheelspinFactor) * (1 - Math.exp(-14 * dt));

    // 3. Automatic gearbox selection (with hysteresis & kickdown)
    const prevGear = this.gear;
    if (transmission === 'AUTO' && !hydroLocked && this.shiftCooldown <= 0) {
      this.stepAutomaticShift(throttle, brake, fwdMs, nitrousActive);
    }

    // Detect if a manual/auto shift occurred on this step or queued between steps
    const gearChanged = this.gear !== prevGear;
    if (gearChanged || this.pendingUpshiftBov) {
      const delta = this.gear - prevGear;
      if (
        (delta > 0 || this.pendingUpshiftBov) &&
        this.turboPsi >= 6.0 &&
        this.bovCooldown <= 0 &&
        throttle > 0.45
      ) {
        bovTriggered = true;
        this.bovPulse = 1.0;
        this.bovCooldown = 0.22;
      }
      this.pendingUpshiftBov = false;
    }
    if (gearChanged || this.pendingDownshiftBackfire) {
      const delta = this.gear - prevGear;
      if (
        (delta < 0 || this.pendingDownshiftBackfire) &&
        this.gear >= 1 &&
        this.rpm > 4500 &&
        this.backfireCooldown <= 0
      ) {
        backfireTriggered = true;
        this.backfirePulse = 1.0;
        this.backfireCooldown = 0.22;
      }
      this.pendingDownshiftBackfire = false;
    }

    // 4. Nitrous ignition crackle
    if (nitrousActive && !this.lastNitrousActive && this.backfireCooldown <= 0) {
      backfireTriggered = true;
      this.backfirePulse = 1.0;
      this.backfireCooldown = 0.25;
    }

    // 5. Engine RPM calculation from cannon-es wheel speeds + longitudinal speed + wheelspin + limiter
    let revLimiting = false;
    let torqueScale = 1.0;

    if (hydroLocked) {
      this.rpm += (0 - this.rpm) * (1 - Math.exp(-8.5 * dt));
      if (this.rpm < 10) this.rpm = 0;
      this.turboPsi += (0 - this.turboPsi) * (1 - Math.exp(-10 * dt));
      torqueScale = 0;
    } else if (this.gear === 0) {
      // Neutral free-revving with flywheel inertia
      if (throttle > 0.04) {
        this.rpm += throttle * 11400 * dt;
      } else {
        const idleTarget = this.idleRpm + Math.sin(this.idleJitterPhase) * 14;
        this.rpm += (idleTarget - this.rpm) * (1 - Math.exp(-3.8 * dt));
      }

      if (this.rpm >= this.redlineRpm && throttle > 0.25) {
        revLimiting = true;
        this.revLimiterPhase += dt * 16.5;
        const bounceWave = 0.5 + 0.5 * Math.sin(this.revLimiterPhase * Math.PI * 2);
        this.rpm =
          POWERTRAIN_REV_LIMIT_BOUNCE_RPM +
          bounceWave * (this.redlineRpm - POWERTRAIN_REV_LIMIT_BOUNCE_RPM);
        if (bounceWave < 0.2 && this.overrunBackfireCooldown <= 0) {
          backfireTriggered = true;
          this.backfirePulse = 1.0;
          this.overrunBackfireCooldown = 0.34;
        }
      } else {
        this.revLimiterPhase = 0;
      }
      this.rpm = clamp(this.rpm, this.idleRpm * 0.9, this.redlineRpm);
      torqueScale = 0;
    } else {
      const ratio = Math.abs(GEAR_RATIOS[this.gear + 1]) * this.finalDrive;
      const effectiveSpeedMs =
        throttle > 0.05
          ? Math.max(absFwdMs, wheelLinearMs)
          : absFwdMs * 0.65 + Math.max(absFwdMs, wheelLinearMs) * 0.35;
      const wheelOmega = effectiveSpeedMs / Math.max(0.2, drivenRadius);
      const coupledRpm = wheelOmega * RAD_S_TO_RPM * ratio;

      // Smooth launch clutch slip at low vehicle speeds
      const clutchFloor =
        throttle > 0.04
          ? this.idleRpm + throttle * 2650
          : this.idleRpm + Math.sin(this.idleJitterPhase) * 12;
      const spinFlare = this.wheelspinFactor * throttle * 950;
      const shiftBlip =
        this.shiftTimer > 0 && this.shiftDirection < 0
          ? 850 * (this.shiftTimer / 0.14)
          : 0;
      const rawTargetRpm = Math.max(clutchFloor, coupledRpm) + spinFlare + shiftBlip;

      if (rawTargetRpm >= this.redlineRpm && throttle > 0.25) {
        revLimiting = true;
        this.revLimiterPhase += dt * 16.5;
        const bounceWave = 0.5 + 0.5 * Math.sin(this.revLimiterPhase * Math.PI * 2);
        const limiterTarget =
          POWERTRAIN_REV_LIMIT_BOUNCE_RPM +
          bounceWave * (this.redlineRpm - POWERTRAIN_REV_LIMIT_BOUNCE_RPM);
        this.rpm += (limiterTarget - this.rpm) * (1 - Math.exp(-32 * dt));
        if (bounceWave < 0.18 && this.overrunBackfireCooldown <= 0) {
          backfireTriggered = true;
          this.backfirePulse = 1.0;
          this.overrunBackfireCooldown = 0.35;
        }
        torqueScale = bounceWave > 0.35 ? 0.92 : 0.0;
      } else {
        this.revLimiterPhase = 0;
        const responseRate = rawTargetRpm > this.rpm ? 18.0 : 12.5;
        this.rpm += (Math.min(this.redlineRpm, rawTargetRpm) - this.rpm) * (1 - Math.exp(-responseRate * dt));
        torqueScale = this.computeTorqueCurve(this.rpm, nitrousActive);
      }

      this.rpm = clamp(this.rpm, this.idleRpm * 0.92, this.redlineRpm);
    }

    // 6. Turbocharger spool PSI, BOV flutter on sharp throttle lift, & overrun backfire
    this.recentThrottlePeak = Math.max(
      throttle,
      this.recentThrottlePeak - dt * 1.45
    );

    if (!hydroLocked) {
      const rpmSpool = clamp01((this.rpm - 2000) / 4100);
      const gearLoad = this.gear === 0 ? 0.34 : 1.0;
      const maxPsi = nitrousActive ? POWERTRAIN_NITRO_BOOST_PSI : this.maxBoostPsi;
      const targetPsi =
        throttle > 0.12
          ? maxPsi * Math.pow(throttle, 0.85) * Math.pow(rpmSpool, 0.9) * gearLoad
          : 0;
      const spoolRate = targetPsi >= this.turboPsi ? 4.4 + rpmSpool * 3.8 : 7.5;
      this.turboPsi += (targetPsi - this.turboPsi) * (1 - Math.exp(-spoolRate * dt));

      const sharpLift =
        this.recentThrottlePeak - throttle > 0.42 &&
        throttle < 0.22 &&
        this.lastThrottle >= throttle;
      if (sharpLift && this.turboPsi >= 5.5 && this.bovCooldown <= 0) {
        bovTriggered = true;
        this.bovPulse = 1.0;
        this.bovCooldown = 0.28;
        this.recentThrottlePeak = throttle;
        if (this.rpm > 5400 && this.overrunBackfireCooldown <= 0) {
          backfireTriggered = true;
          this.backfirePulse = 1.0;
          this.overrunBackfireCooldown = 0.42;
        }
      }
    }

    this.lastThrottle = throttle;
    this.lastNitrousActive = nitrousActive;
    this.lastForwardSpeedMs = fwdMs;
    this.lastLateralSpeedMs = latMs;

    this.syncOutput(bovTriggered, backfireTriggered, revLimiting, torqueScale);
    return this.output;
  }

  /**
   * Populates a preallocated `AudioFrameInput` using current powertrain state + optional `VehicleTelemetry`.
   */
  public toAudioFrameInput(
    telemetry: VehicleTelemetry,
    context: PowertrainAudioContext,
    out: AudioFrameInput = this.audioScratch
  ): AudioFrameInput {
    return buildAudioFrameInput(telemetry, this.output, context, out);
  }

  /**
   * Populates a preallocated `AudioFrameInput` directly from powertrain state + scalar world context
   * when a full `VehicleTelemetry` snapshot isn't available.
   */
  public getAudioFrameInput(
    context: PowertrainAudioContext & {
      speedMs: number;
      inTunnel?: boolean;
    },
    out: AudioFrameInput = this.audioScratch
  ): AudioFrameInput {
    const isRaining =
      context.isRaining !== undefined
        ? context.isRaining
        : context.world?.weather === 'rain';
    const rainIntensity =
      context.rainIntensity !== undefined
        ? context.rainIntensity
        : (context.world?.rainIntensity ?? 0);
    const inTunnel = context.inTunnel ?? false;

    out.rpm = this.rpm;
    out.maxRpm = this.redlineRpm;
    out.throttle = clamp01(context.throttle);
    out.gear = this.gear;
    out.speedMs = Math.max(0, context.speedMs);
    out.turboPsi = this.turboPsi;
    out.nitrousActive = Boolean(context.nitrousActive);
    out.maxTireSlip = context.maxTireSlip ?? this.wheelspinFactor;
    out.isWet = context.isWet ?? (isRaining && !inTunnel);
    out.inTunnel = inTunnel;
    out.isRaining = isRaining;
    out.rainIntensity = clamp01(rainIntensity);
    out.paused = context.paused ?? false;
    out.surface = context.surface ?? 'dry_asphalt';
    return out;
  }

  /**
   * Copies powertrain telemetry fields (`rpm`, `maxRpm`, `gear`, `gearLabel`, `turboPsi`,
   * `backfirePulse`, `bovPulse`, `gLat`, `gLong`) into `out` with zero allocations.
   */
  public getTelemetryFields(
    out: PowertrainTelemetryFields = SHARED_FIELDS_SCRATCH
  ): PowertrainTelemetryFields {
    out.rpm = this.rpm;
    out.maxRpm = this.redlineRpm;
    out.gear = this.gear;
    out.gearLabel = GEAR_LABELS[this.gear + 1];
    out.turboPsi = this.turboPsi;
    out.backfirePulse = this.backfirePulse;
    out.bovPulse = this.bovPulse;
    out.gLat = this.gLat;
    out.gLong = this.gLong;
    return out;
  }

  /**
   * Stamps powertrain telemetry fields onto a `VehicleTelemetry` instance in-place.
   */
  public applyToVehicleTelemetry(telemetry: VehicleTelemetry): VehicleTelemetry {
    telemetry.rpm = this.rpm;
    telemetry.maxRpm = this.redlineRpm;
    telemetry.gear = this.gear;
    telemetry.gearLabel = GEAR_LABELS[this.gear + 1];
    telemetry.turboPsi = this.turboPsi;
    telemetry.backfire = this.output.backfireTriggered;
    telemetry.bov = this.output.bovTriggered;
    telemetry.gLat = this.gLat;
    telemetry.gLong = this.gLong;
    return telemetry;
  }

  private executeShift(nextGear: number): boolean {
    const clamped = clamp(nextGear, -1, 6);
    if (clamped === this.gear) return false;

    const prev = this.gear;
    this.gear = clamped;
    this.shiftDirection = clamped > prev ? 1 : -1;
    this.shiftTimer = 0.14;
    this.shiftCooldown = 0.24;

    if (this.shiftDirection > 0 && this.turboPsi >= 6.0 && this.bovCooldown <= 0) {
      this.pendingUpshiftBov = true;
    }
    if (this.shiftDirection < 0 && clamped >= 1 && this.rpm > 4500 && this.backfireCooldown <= 0) {
      this.backfirePulse = 1.0;
      this.pendingDownshiftBackfire = true;
      this.output.backfireTriggered = true;
    }

    this.output.gear = this.gear;
    this.output.gearLabel = GEAR_LABELS[this.gear + 1];
    this.output.backfirePulse = this.backfirePulse;
    return true;
  }

  private stepAutomaticShift(
    throttle: number,
    brake: number,
    fwdMs: number,
    nitrousActive: boolean
  ): void {
    // Reverse / Neutral / Drive engagement
    if (this.gear === -1) {
      if (throttle > 0.08 && fwdMs > -1.5) {
        this.executeShift(1);
      }
      return;
    }

    if (brake > 0.18 && throttle < 0.05 && fwdMs <= 0.85) {
      this.executeShift(-1);
      return;
    }

    if (this.gear === 0) {
      if (throttle > 0.08) {
        this.executeShift(1);
      }
      return;
    }

    // Forward 1..6 automatic shift schedule
    const upshiftRpm = clamp(
      4300 + throttle * 3800 + (nitrousActive ? 220 : 0),
      4200,
      8260
    );
    const holdForWheelspin = this.wheelspinFactor > 0.55 && this.rpm < 8150;
    if (this.gear < 6 && this.rpm >= upshiftRpm && !holdForWheelspin) {
      this.executeShift(this.gear + 1);
      return;
    }

    const downshiftRpm = 2400 + throttle * 1950;
    if (this.gear > 1 && this.rpm <= downshiftRpm) {
      const curRatio = GEAR_RATIOS[this.gear + 1];
      const lowerRatio = GEAR_RATIOS[this.gear];
      const projectedRpm = this.rpm * (lowerRatio / curRatio);
      const maxSafeDownshiftRpm = throttle > 0.78 ? 7650 : 6950;
      if (projectedRpm <= maxSafeDownshiftRpm) {
        this.executeShift(this.gear - 1);
      }
    }
  }

  private computeDrivenWheelSpeedMs(
    wheelAngularSpeeds: ReadonlyArray<number> | undefined,
    drivetrain: DrivetrainMode
  ): number {
    if (!wheelAngularSpeeds || wheelAngularSpeeds.length < 4) {
      return 0;
    }

    const fl = Math.abs(wheelAngularSpeeds[0] || 0) * this.frontWheelRadiusM;
    const fr = Math.abs(wheelAngularSpeeds[1] || 0) * this.frontWheelRadiusM;
    const rl = Math.abs(wheelAngularSpeeds[2] || 0) * this.rearWheelRadiusM;
    const rr = Math.abs(wheelAngularSpeeds[3] || 0) * this.rearWheelRadiusM;

    if (drivetrain === 'FWD') {
      const avg = 0.5 * (fl + fr);
      const mx = fl > fr ? fl : fr;
      return 0.65 * avg + 0.35 * mx;
    }
    if (drivetrain === 'AWD') {
      const avg = 0.25 * (fl + fr + rl + rr);
      const mx = Math.max(fl, fr, rl, rr);
      return 0.65 * avg + 0.35 * mx;
    }
    const avg = 0.5 * (rl + rr);
    const mx = rl > rr ? rl : rr;
    return 0.65 * avg + 0.35 * mx;
  }

  private computeMaxDrivenSlip(
    wheelSlipRatios: ReadonlyArray<number> | undefined,
    drivetrain: DrivetrainMode
  ): number {
    if (!wheelSlipRatios || wheelSlipRatios.length < 4) {
      return 0;
    }
    if (drivetrain === 'FWD') {
      return Math.max(Math.abs(wheelSlipRatios[0] || 0), Math.abs(wheelSlipRatios[1] || 0));
    }
    if (drivetrain === 'AWD') {
      return Math.max(
        Math.abs(wheelSlipRatios[0] || 0),
        Math.abs(wheelSlipRatios[1] || 0),
        Math.abs(wheelSlipRatios[2] || 0),
        Math.abs(wheelSlipRatios[3] || 0)
      );
    }
    return Math.max(Math.abs(wheelSlipRatios[2] || 0), Math.abs(wheelSlipRatios[3] || 0));
  }

  private computeTorqueCurve(rpm: number, nitrousActive: boolean): number {
    const norm = clamp01((rpm - this.idleRpm) / Math.max(100, this.redlineRpm - this.idleRpm));
    // Broad twin-turbo plateau peaking in mid-high band
    const baseCurve = 0.68 + 0.42 * Math.sin(clamp01(norm * 1.15) * Math.PI * 0.68);
    const boostAdd = (this.turboPsi / this.maxBoostPsi) * 0.16;
    const nitroAdd = nitrousActive ? 0.22 : 0;
    return clamp(baseCurve + boostAdd + nitroAdd, 0.45, 1.4);
  }

  private updateGForces(
    dt: number,
    input: PowertrainStepInput,
    fwdMs: number,
    latMs: number
  ): void {
    let rawLongG: number;
    let rawLatG: number;

    if (input.gLong !== undefined && Number.isFinite(input.gLong)) {
      rawLongG = input.gLong;
    } else if (input.accelLongMs2 !== undefined && Number.isFinite(input.accelLongMs2)) {
      rawLongG = input.accelLongMs2 / GRAVITY_MS2;
    } else if (this.hasPrevVelocity) {
      rawLongG = (fwdMs - this.lastForwardSpeedMs) / (dt * GRAVITY_MS2);
    } else {
      rawLongG = 0;
    }

    if (input.gLat !== undefined && Number.isFinite(input.gLat)) {
      rawLatG = input.gLat;
    } else if (input.accelLatMs2 !== undefined && Number.isFinite(input.accelLatMs2)) {
      rawLatG = input.accelLatMs2 / GRAVITY_MS2;
    } else if (input.yawRateRad !== undefined && Number.isFinite(input.yawRateRad)) {
      const centrip = fwdMs * input.yawRateRad;
      const latDeriv = this.hasPrevVelocity ? (latMs - this.lastLateralSpeedMs) / dt : 0;
      rawLatG = (centrip + latDeriv) / GRAVITY_MS2;
    } else if (this.hasPrevVelocity) {
      rawLatG = (latMs - this.lastLateralSpeedMs) / (dt * GRAVITY_MS2);
    } else {
      rawLatG = 0;
    }

    this.hasPrevVelocity = true;
    const alpha = 1 - Math.exp(-12 * dt);
    this.gLong += (clamp(rawLongG, -3.5, 3.5) - this.gLong) * alpha;
    this.gLat += (clamp(rawLatG, -3.5, 3.5) - this.gLat) * alpha;
  }

  private syncOutput(
    bovTriggered: boolean,
    backfireTriggered: boolean,
    revLimiting: boolean,
    driveTorqueScale: number
  ): void {
    this.output.rpm = this.rpm;
    this.output.maxRpm = this.redlineRpm;
    this.output.idleRpm = this.idleRpm;
    this.output.gear = this.gear;
    this.output.gearLabel = GEAR_LABELS[this.gear + 1];
    this.output.turboPsi = this.turboPsi;
    this.output.bovPulse = this.bovPulse;
    this.output.backfirePulse = this.backfirePulse;
    this.output.bovTriggered = bovTriggered;
    this.output.backfireTriggered = backfireTriggered;
    this.output.revLimiting = revLimiting;
    this.output.shiftProgress = this.shiftTimer > 0 ? clamp01(this.shiftTimer / 0.14) : 0;
    this.output.wheelspinFactor = this.wheelspinFactor;
    this.output.gLat = this.gLat;
    this.output.gLong = this.gLong;
    this.output.driveTorqueScale = driveTorqueScale;
  }
}
