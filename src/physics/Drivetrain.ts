import type { DrivetrainMode, TransmissionMode } from '../types/sim';

const GEAR_RATIOS: Record<number, number> = {
  [-1]: -2.95,
  0: 0,
  1: 2.74,
  2: 1.96,
  3: 1.48,
  4: 1.17,
  5: 0.95,
  6: 0.80,
};

const FINAL_DRIVE = 3.52;

// Engine torque curve (RPM -> Nm) for twin-turbo V8/V10 hypercar
// Tuned for explosive 0-100 km/h (<3.0s) in gear 1 and 355+ km/h natural / 385+ km/h N2O top end
const TORQUE_CURVE: ReadonlyArray<[number, number]> = [
  [800, 450],
  [1800, 580],
  [3000, 680],
  [4500, 725],
  [6000, 705],
  [7000, 625],
  [7600, 555],
  [8150, 495],
  [8500, 405],
  [8750, 110],
];

export interface DrivetrainOutput {
  driveTorqueTotalNm: number;
  engineBrakingTorqueNm: number;
  rpm: number;
  gear: number;
  gearLabel: string;
  turboPsi: number;
  nitrousPct: number;
  nitrousActive: boolean;
  backfireTriggered: boolean;
  bovTriggered: boolean;
  frontTorqueFraction: number;
  rearTorqueFraction: number;
}

export class Drivetrain {
  public readonly idleRpm = 850;
  public readonly redlineRpm = 8500;

  public gear = 1; // -1 = R, 0 = N, 1..6
  public rpm = 850;
  public turboPsi = 0; // 0..19 PSI
  public nitrousPct = 100; // 0..100
  public nitrousActive = false;

  private prevThrottle = 0;
  private shiftLockTimer = 0;
  private revLimiterPhase = 0;
  private bovCooldown = 0;
  private backfireCooldown = 0;
  private pendingManualBackfire = false;
  private pendingShiftBov = false;

  public reset(): void {
    this.gear = 1;
    this.rpm = this.idleRpm;
    this.turboPsi = 0;
    this.nitrousPct = 100;
    this.nitrousActive = false;
    this.prevThrottle = 0;
    this.shiftLockTimer = 0;
    this.revLimiterPhase = 0;
    this.bovCooldown = 0;
    this.backfireCooldown = 0;
    this.pendingManualBackfire = false;
    this.pendingShiftBov = false;
  }

  public requestShift(delta: 1 | -1, mode: TransmissionMode): boolean {
    if (mode !== 'MANUAL' && delta !== 1 && delta !== -1) return false;
    const next = Math.max(-1, Math.min(6, this.gear + delta));
    if (next === this.gear) return false;
    if (delta === -1 && this.rpm > 3800 && next >= 1) {
      this.pendingManualBackfire = true;
    } else if (delta === 1 && this.turboPsi > 10.5) {
      this.pendingShiftBov = true;
    }
    this.gear = next;
    this.shiftLockTimer = mode === 'MANUAL' ? 0.08 : 0.45;
    return true;
  }

  public addNitrous(amountPct: number): void {
    this.nitrousPct = Math.min(100, Math.max(0, this.nitrousPct + amountPct));
  }

  private sampleBaseTorqueNm(rpm: number): number {
    if (rpm <= TORQUE_CURVE[0][0]) return TORQUE_CURVE[0][1];
    for (let i = 1; i < TORQUE_CURVE.length; i++) {
      const [r1, t1] = TORQUE_CURVE[i];
      if (rpm <= r1) {
        const [r0, t0] = TORQUE_CURVE[i - 1];
        const f = (rpm - r0) / (r1 - r0);
        return t0 + (t1 - t0) * f;
      }
    }
    return 80;
  }

  public step(params: {
    dt: number;
    throttle: number;
    brake: number;
    useNitrous: boolean;
    drivenWheelAvgOmega: number;
    forwardSpeedMs: number;
    transmission: TransmissionMode;
    drivetrain: DrivetrainMode;
    tcsScale: number;
    mechanicalHealth: number; // 0..1
  }): DrivetrainOutput {
    const { dt, throttle, brake, useNitrous, drivenWheelAvgOmega, forwardSpeedMs, transmission, drivetrain, tcsScale } =
      params;

    let backfireTriggered = false;
    let bovTriggered = false;
    this.shiftLockTimer = Math.max(0, this.shiftLockTimer - dt);
    this.bovCooldown = Math.max(0, this.bovCooldown - dt);
    this.backfireCooldown = Math.max(0, this.backfireCooldown - dt);

    if (this.pendingManualBackfire) {
      this.pendingManualBackfire = false;
      if (this.backfireCooldown <= 0) {
        backfireTriggered = true;
        this.backfireCooldown = 0.12;
      }
    }
    if (this.pendingShiftBov) {
      this.pendingShiftBov = false;
      if (this.bovCooldown <= 0) {
        bovTriggered = true;
        this.bovCooldown = 0.22;
      }
    }

    // Automatic transmission logic (including clean Auto-Reverse <-> Drive)
    if (transmission === 'AUTO' && this.shiftLockTimer <= 0) {
      if (this.gear >= 1) {
        // Switch to reverse if stopped and holding brake
        if (forwardSpeedMs < 0.8 && brake > 0.35 && throttle < 0.1) {
          this.gear = -1;
          this.shiftLockTimer = 0.28;
        } else {
          // Gate upshifts by real road speed AND prevent upshifting mid-wheelspin
          const minUpshiftSpeedMs = [0, 29.0, 40.5, 53.0, 67.0, 83.0, 999];
          const wheelLinearMs = Math.abs(drivenWheelAvgOmega) * 0.355;
          const notSpinning = Math.abs(wheelLinearMs - forwardSpeedMs) < 12.0;
          const upshiftRpm = throttle > 0.72 ? 8160 : 5300 + throttle * 2600;
          const downshiftRpm = throttle > 0.65 ? 5650 : brake > 0.25 ? 3600 : 2950;
          if (
            this.rpm > upshiftRpm &&
            this.gear < 6 &&
            forwardSpeedMs >= minUpshiftSpeedMs[this.gear] &&
            notSpinning
          ) {
            if (this.turboPsi > 11.5 && this.bovCooldown <= 0) {
              bovTriggered = true;
              this.bovCooldown = 0.22;
            }
            this.gear += 1;
            this.shiftLockTimer = 0.16;
          } else if (this.rpm < downshiftRpm && this.gear > 1) {
            const nextRatio = Math.abs(GEAR_RATIOS[this.gear - 1]) * FINAL_DRIVE;
            const projectedRpm = (Math.abs(forwardSpeedMs / 0.355) * nextRatio * 60) / (Math.PI * 2);
            if (projectedRpm < 7700) {
              this.gear -= 1;
              this.shiftLockTimer = 0.20;
              if (projectedRpm > 4300 && this.backfireCooldown <= 0) {
                backfireTriggered = true;
                this.backfireCooldown = 0.12;
              }
            }
          }
        }
      } else if (this.gear === -1) {
        if (forwardSpeedMs > -0.8 && throttle > 0.2 && brake < 0.15) {
          this.gear = 1;
          this.shiftLockTimer = 0.25;
        }
      } else if (this.gear === 0 && throttle > 0.2) {
        this.gear = 1;
      }
    }

    const ratio = GEAR_RATIOS[this.gear] ?? 0;
    const totalRatio = ratio * FINAL_DRIVE;

    // Wheel-coupled RPM vs free-revving RPM
    const wheelRpm = (drivenWheelAvgOmega * totalRatio * 60) / (Math.PI * 2);
    if (this.gear === 0) {
      // Neutral free rev
      const targetRev = this.idleRpm + throttle * (this.redlineRpm - this.idleRpm);
      this.rpm += (targetRev - this.rpm) * (1 - Math.exp(-(throttle > 0.1 ? 7.5 : 4.2) * dt));
    } else {
      const clutchSlipRpm =
        this.idleRpm + throttle * 2700 + (Math.abs(forwardSpeedMs) < 4 && throttle > 0.5 ? 1250 : 0);
      const coupledRpm = Math.max(clutchSlipRpm, Math.abs(wheelRpm));
      const lerpRate = this.shiftLockTimer > 0 ? 15 : 24;
      this.rpm += (coupledRpm - this.rpm) * (1 - Math.exp(-lerpRate * dt));
    }

    // Crisp rev-limiter bounce with rhythmic exhaust pops
    let limiterCut = 1.0;
    if (this.rpm >= this.redlineRpm) {
      this.revLimiterPhase += dt * 42;
      const bounce = Math.sin(this.revLimiterPhase);
      if (bounce > 0.1) {
        limiterCut = 0.05;
        this.rpm = this.redlineRpm - 210;
        if (this.backfireCooldown <= 0 && Math.random() < 0.55) {
          backfireTriggered = true;
          this.backfireCooldown = 0.11;
        }
      }
    }

    this.rpm = Math.max(this.idleRpm, Math.min(this.redlineRpm + 160, this.rpm));

    // Twin-turbocharger boost spool & blow-off flutter
    const loadRpmFactor = Math.max(0, (this.rpm - 1350) / (this.redlineRpm - 1350));
    const maxPsi = 18.8;
    const targetPsi =
      this.gear !== 0 && throttle > 0.14
        ? maxPsi * Math.pow(throttle, 0.80) * Math.min(1, loadRpmFactor * 1.38)
        : 0;
    const spoolRate = targetPsi > this.turboPsi ? 5.4 + throttle * 2.4 : 9.2;
    this.turboPsi += (targetPsi - this.turboPsi) * (1 - Math.exp(-spoolRate * dt));

    const throttleDrop = this.prevThrottle - throttle;
    if (throttleDrop > 0.18 && this.turboPsi > 3.6 && this.bovCooldown <= 0) {
      bovTriggered = true;
      this.bovCooldown = 0.22;
      if (this.rpm > 4200 && this.backfireCooldown <= 0 && Math.random() < 0.72) {
        backfireTriggered = true;
        this.backfireCooldown = 0.12;
      }
    }
    this.prevThrottle = throttle;

    // Nitrous Oxide system
    const wantsNitro = useNitrous && throttle > 0.25 && this.gear >= 1 && this.nitrousPct > 0.5;
    if (wantsNitro && !this.nitrousActive && this.backfireCooldown <= 0) {
      backfireTriggered = true;
      this.backfireCooldown = 0.12;
    }
    this.nitrousActive = wantsNitro;
    if (this.nitrousActive) {
      this.nitrousPct = Math.max(0, this.nitrousPct - dt * 13.5);
    } else {
      // Passive trickling regeneration at speed so player isn't stranded
      this.nitrousPct = Math.min(100, this.nitrousPct + dt * 0.8);
    }

    // Torque calculation
    const baseNm = this.sampleBaseTorqueNm(this.rpm);
    const boostMult = 1 + (this.turboPsi / maxPsi) * 0.30;
    const nitroMult = this.nitrousActive ? 1.42 : 1.0;
    const healthMult = 0.68 + 0.32 * params.mechanicalHealth;

    // In reverse gear, throttle drives backward, or holding brake with gear=-1 in auto mode
    const effectiveThrottle = this.gear === -1 && transmission === 'AUTO' ? Math.max(throttle, brake) : throttle;

    const engineTorque =
      this.gear === 0
        ? 0
        : baseNm * effectiveThrottle * boostMult * nitroMult * limiterCut * tcsScale * healthMult;

    const driveTorqueTotalNm =
      this.shiftLockTimer > 0.05 ? engineTorque * Math.abs(totalRatio) * 0.25 : engineTorque * totalRatio;

    // Engine braking when off throttle in gear
    const engineBrakingTorqueNm =
      this.gear !== 0 && effectiveThrottle < 0.08
        ? (38 + (this.rpm / this.redlineRpm) * 78) * Math.abs(totalRatio) * 0.36
        : 0;

    // Drivetrain split
    let frontTorqueFraction = 0;
    let rearTorqueFraction = 1;
    if (drivetrain === 'AWD') {
      frontTorqueFraction = 0.34;
      rearTorqueFraction = 0.66;
    } else if (drivetrain === 'FWD') {
      frontTorqueFraction = 1;
      rearTorqueFraction = 0;
    }

    const gearLabel = this.gear === -1 ? 'R' : this.gear === 0 ? 'N' : String(this.gear);

    return {
      driveTorqueTotalNm,
      engineBrakingTorqueNm,
      rpm: this.rpm,
      gear: this.gear,
      gearLabel,
      turboPsi: this.turboPsi,
      nitrousPct: this.nitrousPct,
      nitrousActive: this.nitrousActive,
      backfireTriggered,
      bovTriggered,
      frontTorqueFraction,
      rearTorqueFraction,
    };
  }
}
