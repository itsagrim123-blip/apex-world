import * as THREE from 'three';
import type { SurfaceType, TuningConfig, WheelTelemetry } from '../types/sim';
import { WorldEnvironmentState } from '../world/WorldEnvironmentState';
import type { WaveImpulse } from '../world/water/InteractiveWaveSim';
import { Drivetrain, type DrivetrainOutput } from './Drivetrain';
import { computePacejkaTire } from './PacejkaTire';
import type { ControlInputs } from './InputManager';
import { WaterPhysics, type WaterSprayEvent } from './WaterPhysics';

export interface SurfaceHit {
  hit: boolean;
  point: THREE.Vector3;
  normal: THREE.Vector3;
  surface: SurfaceType;
  roadHalfWidth: number;
  signedLateralOffset: number;
  splineS: number;
  inTunnel: boolean;
  roadTangent: THREE.Vector3;
}

export interface WorldSurfaceSampler {
  sampleBelow(worldX: number, worldY: number, worldZ: number, hintS: number): SurfaceHit;
  sampleGuardrailContact(
    worldX: number,
    worldY: number,
    worldZ: number,
    hintS: number,
    radialMargin?: number
  ): {
    collided: boolean;
    pushNormal: THREE.Vector3;
    penetration: number;
    roadTangent: THREE.Vector3;
    splineS: number;
  };
}

interface WheelInternal {
  id: 'FL' | 'FR' | 'RL' | 'RR';
  isFront: boolean;
  isLeft: boolean;
  hardpointLocal: THREE.Vector3;
  radius: number;
  omega: number; // rad/s (+ forward)
  steerAngleRad: number; // + right, - left
  compression: number; // 0..1
  prevCompressionLength: number;
  grounded: boolean;
  surface: SurfaceType;
  tireTempC: number;
  brakeTempC: number;
  tireWear: number;
  slipRatio: number;
  slipAngleDeg: number;
  loadN: number;
  spinAngle: number;
  worldContact: THREE.Vector3;
  worldNormal: THREE.Vector3;
  hubOffsetY: number;
}

export interface VehicleStepEvents {
  collisionImpulse: number;
  backfire: boolean;
  bov: boolean;
  scrapeIntensity: number;
  hasScrapeContact: boolean;
  scrapeContactWorld: THREE.Vector3;
  scrapeNormalWorld: THREE.Vector3;
}

export class VehiclePhysics {
  public readonly position = new THREE.Vector3(0, 0.72, 0);
  public readonly velocity = new THREE.Vector3();
  public readonly quaternion = new THREE.Quaternion();
  public readonly angularVelocity = new THREE.Vector3(); // world frame rad/s

  public readonly drivetrain = new Drivetrain();
  public readonly wheels: [WheelInternal, WheelInternal, WheelInternal, WheelInternal];

  // Physical constants (mid-engine carbon supercar)
  public readonly massKg = 1420;
  private readonly invMass = 1 / 1420;
  // Diagonal inertia tensor in local car space (I_xx pitch, I_yy yaw, I_zz roll)
  private readonly invInertiaLocal = new THREE.Vector3(1 / 2150, 1 / 2650, 1 / 620);
  private readonly gravity = 9.81;

  // Suspension geometry (tuned for 13cm supercar ground clearance & planted travel)
  private readonly restLength = 0.32;
  private readonly wheelRadiusFront = 0.345;
  private readonly wheelRadiusRear = 0.36;
  private readonly baseSpringK = 26000; // N/m
  private readonly bumpDamperC = 2850; // N*s/m (compliant compression for squat/dive & bumps)
  private readonly reboundDamperC = 4350; // N*s/m (firm rebound prevents bounce)
  private readonly frontAntiRollK = 13200;
  private readonly rearAntiRollK = 10400;

  // Dynamic telemetry state
  public speedMs = 0;
  public forwardSpeedMs = 0;
  public gLat = 0;
  public gLong = 0;
  public pitchRad = 0;
  public rollRad = 0;
  public driftAngleDeg = 0;
  public isDrifting = false;
  public drsActive = false;
  public airbrakeActive = false;
  public activeWingAngleRad = 0.08;
  public inTunnel = false;
  public primarySurface: SurfaceType = 'dry_asphalt';
  public splineS = 20;
  public distanceMeters = 0;
  public mechanicalHealth = 1.0;

  public absActive = false;
  public tcsActive = false;
  public escActive = false;
  public slipstreamBoost = 0; // 0..1

  // Hydrodynamics, aquaplaning & buoyancy telemetry
  private readonly waterPhysics = new WaterPhysics();
  public waterDepthM = 0;
  public aquaplaneFactor = 0;
  public isWaterSubmerged = false;
  public isHydroLocked = false;
  public waterAlert: string | null = null;
  private simTimeSec = 0;
  private readonly pendingWakeImpulses: WaveImpulse[] = [];
  private readonly pendingWaterSpray: WaterSprayEvent[] = [];

  private prevLocalVel = new THREE.Vector3();
  private prevAbsDriftDeg = 0;
  private lastDrivetrainOut: DrivetrainOutput;

  // Reusable scratch objects to keep 120Hz step allocation-free
  private readonly tmpForce = new THREE.Vector3();
  private readonly tmpTorque = new THREE.Vector3();
  private readonly tmpForward = new THREE.Vector3();
  private readonly tmpRight = new THREE.Vector3();
  private readonly tmpUp = new THREE.Vector3();
  private readonly tmpR = new THREE.Vector3();
  private readonly tmpWheelWorld = new THREE.Vector3();
  private readonly tmpPointVel = new THREE.Vector3();
  private readonly tmpCross = new THREE.Vector3();
  private readonly tmpQuatDelta = new THREE.Quaternion();
  private readonly tmpAngLocal = new THREE.Vector3();
  private readonly tmpAngWorld = new THREE.Vector3();
  private readonly tmpQuatInv = new THREE.Quaternion();
  private readonly tmpTorqueLocal = new THREE.Vector3();
  private readonly tmpAngAxis = new THREE.Vector3();
  private readonly tmpCornerWorld = new THREE.Vector3();
  private readonly tmpTargetDir = new THREE.Vector3();
  private readonly tmpCrossRail = new THREE.Vector3();
  private readonly tmpLocalVel = new THREE.Vector3();
  private readonly tmpDvLocal = new THREE.Vector3();
  private readonly tmpScrapeContact = new THREE.Vector3();
  private readonly tmpScrapeNormal = new THREE.Vector3();
  private readonly railCornerOffsets: readonly [THREE.Vector3, THREE.Vector3, THREE.Vector3, THREE.Vector3] = [
    new THREE.Vector3(-1.08, 0, -2.14),
    new THREE.Vector3(1.08, 0, -2.14),
    new THREE.Vector3(-1.10, 0, 2.08),
    new THREE.Vector3(1.10, 0, 2.08),
  ];

  constructor() {
    this.wheels = [
      this.makeWheel('FL', true, true, -0.85, 0.16, -1.36, this.wheelRadiusFront),
      this.makeWheel('FR', true, false, 0.85, 0.16, -1.36, this.wheelRadiusFront),
      this.makeWheel('RL', false, true, -0.87, 0.16, 1.34, this.wheelRadiusRear),
      this.makeWheel('RR', false, false, 0.87, 0.16, 1.34, this.wheelRadiusRear),
    ];
    this.lastDrivetrainOut = this.drivetrain.step({
      dt: 1 / 120,
      throttle: 0,
      brake: 0,
      useNitrous: false,
      drivenWheelAvgOmega: 0,
      forwardSpeedMs: 0,
      transmission: 'AUTO',
      drivetrain: 'RWD',
      tcsScale: 1,
      mechanicalHealth: 1,
    });
  }

  private makeWheel(
    id: 'FL' | 'FR' | 'RL' | 'RR',
    isFront: boolean,
    isLeft: boolean,
    x: number,
    y: number,
    z: number,
    radius: number
  ): WheelInternal {
    return {
      id,
      isFront,
      isLeft,
      hardpointLocal: new THREE.Vector3(x, y, z),
      radius,
      omega: 0,
      steerAngleRad: 0,
      compression: 0.45,
      prevCompressionLength: 0.16,
      grounded: true,
      surface: 'dry_asphalt',
      tireTempC: 78,
      brakeTempC: 65,
      tireWear: 1,
      slipRatio: 0,
      slipAngleDeg: 0,
      loadN: 3400,
      spinAngle: 0,
      worldContact: new THREE.Vector3(),
      worldNormal: new THREE.Vector3(0, 1, 0),
      hubOffsetY: -0.32,
    };
  }

  public resetAt(pos: THREE.Vector3, forwardTangent: THREE.Vector3, normal: THREE.Vector3, splineS: number): void {
    this.position.copy(pos).addScaledVector(normal, 0.42);
    this.velocity.set(0, 0, 0);
    this.angularVelocity.set(0, 0, 0);
    this.prevLocalVel.set(0, 0, 0);
    this.prevAbsDriftDeg = 0;
    this.pitchRad = 0;
    this.rollRad = 0;
    this.primarySurface = 'dry_asphalt';
    this.splineS = splineS;
    this.mechanicalHealth = 1.0;

    // Build orthonormal basis where -Z aligns with forwardTangent and +Y with normal
    const f = forwardTangent.clone().normalize();
    const u = normal.clone().normalize();
    const r = new THREE.Vector3().crossVectors(f, u).normalize();
    const orthoU = new THREE.Vector3().crossVectors(r, f).normalize();
    const m = new THREE.Matrix4().makeBasis(r, orthoU, f.clone().negate());
    this.quaternion.setFromRotationMatrix(m);

    this.drivetrain.reset();
    this.waterPhysics.reset();
    this.waterDepthM = 0;
    this.aquaplaneFactor = 0;
    this.isWaterSubmerged = false;
    this.isHydroLocked = false;
    this.waterAlert = null;
    this.pendingWakeImpulses.length = 0;
    this.pendingWaterSpray.length = 0;
    for (const w of this.wheels) {
      w.omega = 0;
      w.steerAngleRad = 0;
      w.compression = 0.45;
      w.prevCompressionLength = this.restLength * 0.45;
      w.tireTempC = 62;
      w.brakeTempC = 65;
      w.tireWear = 1;
      w.slipRatio = 0;
      w.slipAngleDeg = 0;
    }
  }

  public onOriginShift(shift: THREE.Vector3): void {
    this.position.sub(shift);
    for (const w of this.wheels) {
      w.worldContact.sub(shift);
    }
  }

  public step(
    dt: number,
    inputs: ControlInputs,
    tuning: TuningConfig,
    world: WorldSurfaceSampler,
    isRaining: boolean,
    rainIntensity: number,
    externalSimTimeSec?: number
  ): VehicleStepEvents {
    const evalTimeSec = externalSimTimeSec !== undefined ? externalSimTimeSec : (this.simTimeSec += dt);
    const waterStep = this.waterPhysics.step({
      position: this.position,
      velocity: this.velocity,
      quaternion: this.quaternion,
      angularVelocity: this.angularVelocity,
      simTimeSec: evalTimeSec,
      dt,
      worldOffset: WorldEnvironmentState.uniforms.uWorldOffset.value,
      massKg: this.massKg,
      wheels: this.wheels,
    });
    this.waterDepthM = waterStep.maxSubmergenceM;
    this.aquaplaneFactor = waterStep.aquaplaneFactor;
    this.isWaterSubmerged = waterStep.isSubmerged;
    this.isHydroLocked = waterStep.isHydroLocked;
    this.waterAlert = waterStep.alertMessage;

    for (let k = 0; k < waterStep.wakeImpulses.length && this.pendingWakeImpulses.length < 24; k++) {
      this.pendingWakeImpulses.push({ ...waterStep.wakeImpulses[k] });
    }
    for (let k = 0; k < waterStep.sprayEvents.length && this.pendingWaterSpray.length < 16; k++) {
      const s = waterStep.sprayEvents[k];
      this.pendingWaterSpray.push({ pos: s.pos.clone(), vel: s.vel.clone(), intensity: s.intensity });
    }

    const effThrottle = this.isHydroLocked ? 0 : inputs.throttle;
    const effNitrous = this.isHydroLocked ? false : inputs.nitrous;

    let collisionImpulse = 0;
    let scrapeIntensity = 0;

    this.tmpForward.set(0, 0, -1).applyQuaternion(this.quaternion).normalize();
    this.tmpRight.set(1, 0, 0).applyQuaternion(this.quaternion).normalize();
    this.tmpUp.set(0, 1, 0).applyQuaternion(this.quaternion).normalize();

    this.speedMs = this.velocity.length();
    this.forwardSpeedMs = this.velocity.dot(this.tmpForward);
    const lateralSpeedMs = this.velocity.dot(this.tmpRight);

    // Slip / drift angle (positive when tail swings right / drifting left; negative when drifting right)
    if (this.speedMs > 2.5) {
      const signedDrift = THREE.MathUtils.radToDeg(
        Math.atan2(lateralSpeedMs, Math.max(1.5, Math.abs(this.forwardSpeedMs)))
      );
      this.driftAngleDeg = this.forwardSpeedMs >= -0.5 ? signedDrift : 0;
    } else {
      this.driftAngleDeg = 0;
    }

    const absDriftDeg = Math.abs(this.driftAngleDeg);
    const driftGrowthRateDeg = (absDriftDeg - this.prevAbsDriftDeg) / dt;
    this.prevAbsDriftDeg = absDriftDeg;

    // Track distance
    this.distanceMeters += Math.max(0, this.forwardSpeedMs) * dt;

    // Speed-sensitive Ackermann steering + keyboard counter-steer drift assist (gamepad kept raw/direct)
    const speedKmh = this.speedMs * 3.6;
    const maxSteerDeg = THREE.MathUtils.lerp(34, 8.5, Math.pow(Math.min(1, speedKmh / 310), 0.72));
    const rawTargetSteerRad = THREE.MathUtils.degToRad(maxSteerDeg) * inputs.steer;
    let targetSteerRad = rawTargetSteerRad;
    let driftAssistEngage = 0;

    if (tuning.driftAssist && !inputs.isGamepadActive && absDriftDeg > 7 && this.forwardSpeedMs > 6.5) {
      driftAssistEngage = THREE.MathUtils.smoothstep(absDriftDeg, 7, 16);
      const driftRad = THREE.MathUtils.degToRad(this.driftAngleDeg);
      const driftSign = Math.sign(driftRad);
      const localYaw = this.angularVelocity.dot(this.tmpUp);
      const intoDrift = inputs.steer * driftSign < -0.05;

      let assistedRad: number;
      if (intoDrift) {
        // PD drift controller: catches snap yaw velocity early and holds smooth 30-45 deg sweeping slides
        const desiredDeg = 38 * (0.58 + 0.42 * Math.abs(inputs.steer));
        const desiredDriftRad = driftSign * THREE.MathUtils.degToRad(desiredDeg);
        const angleErr = driftRad - desiredDriftRad;
        assistedRad = THREE.MathUtils.clamp(
          driftRad * 0.72 + angleErr * 1.05 + localYaw * 0.22 - driftSign * 0.08 * Math.abs(inputs.steer),
          -0.68,
          0.68
        );
      } else if (Math.abs(inputs.steer) <= 0.05) {
        // Neutral steering: catch slide cleanly and unwind smoothly down the exit
        assistedRad = THREE.MathUtils.clamp(driftRad * 0.94 + localYaw * 0.18, -0.68, 0.68);
      } else {
        // Steering with counter-steer: snappy straightening & left-to-right drift transitions
        assistedRad = THREE.MathUtils.clamp(driftRad * 0.78 + inputs.steer * 0.36, -0.68, 0.68);
      }

      targetSteerRad = THREE.MathUtils.clamp(
        THREE.MathUtils.lerp(rawTargetSteerRad, assistedRad, driftAssistEngage),
        -0.68,
        0.68
      );
    }

    // Ackermann wheel angles
    const wheelbase = 2.7;
    const trackHalf = 0.83;
    for (const w of this.wheels) {
      if (!w.isFront) {
        w.steerAngleRad = 0;
        continue;
      }
      if (Math.abs(targetSteerRad) > 0.002) {
        const turnR = wheelbase / Math.tan(Math.abs(targetSteerRad));
        const isInner = (targetSteerRad > 0 && !w.isLeft) || (targetSteerRad < 0 && w.isLeft);
        const ack = Math.atan(wheelbase / Math.max(1.2, isInner ? turnR - trackHalf : turnR + trackHalf));
        w.steerAngleRad = Math.sign(targetSteerRad) * ack;
      } else {
        w.steerAngleRad = 0;
      }
    }

    // Compute TCS throttle cut: holds straight-line launch slip right near Pacejka peak (~0.14),
    // while yielding smoothly during active drifts when Drift Assist is enabled
    let maxDrivenSpin = 0;
    for (const w of this.wheels) {
      const driven =
        tuning.drivetrain === 'AWD' ||
        (tuning.drivetrain === 'RWD' && !w.isFront) ||
        (tuning.drivetrain === 'FWD' && w.isFront);
      if (driven) {
        maxDrivenSpin = Math.max(maxDrivenSpin, w.slipRatio);
      }
    }
    this.tcsActive = false;
    let tcsScale = 1.0;
    const driftSlipAllowance =
      tuning.driftAssist && absDriftDeg > 11 && inputs.throttle > 0.35
        ? THREE.MathUtils.smoothstep(absDriftDeg, 11, 24) * 0.48
        : 0;
    const tcsThreshold = (this.forwardSpeedMs < 30 ? 0.14 : 0.16) + driftSlipAllowance;
    if (tuning.tcs && !inputs.handbrake && maxDrivenSpin > tcsThreshold) {
      this.tcsActive = true;
      const minScale = this.forwardSpeedMs < 30 ? 0.42 : 0.34;
      tcsScale = Math.max(minScale, 1.0 - (maxDrivenSpin - tcsThreshold) * 2.2);
    }

    // Average driven wheel speed for drivetrain coupling
    let drivenOmegaSum = 0;
    let drivenCount = 0;
    for (const w of this.wheels) {
      const driven =
        tuning.drivetrain === 'AWD' ||
        (tuning.drivetrain === 'RWD' && !w.isFront) ||
        (tuning.drivetrain === 'FWD' && w.isFront);
      if (driven) {
        drivenOmegaSum += w.omega;
        drivenCount += 1;
      }
    }
    const avgDrivenOmega = drivenCount > 0 ? drivenOmegaSum / drivenCount : 0;

    const dtOut = this.drivetrain.step({
      dt,
      throttle: effThrottle,
      brake: inputs.brake,
      useNitrous: effNitrous,
      drivenWheelAvgOmega: avgDrivenOmega,
      forwardSpeedMs: this.forwardSpeedMs,
      transmission: tuning.transmission,
      drivetrain: tuning.drivetrain,
      tcsScale,
      mechanicalHealth: this.isHydroLocked ? 0 : this.mechanicalHealth,
    });
    this.lastDrivetrainOut = dtOut;

    // Active Aero (Airbrake under heavy braking vs DRS low-drag at high speed)
    this.airbrakeActive = inputs.brake > 0.45 && this.forwardSpeedMs > 18;
    this.drsActive = !this.airbrakeActive && this.forwardSpeedMs > 48 && Math.abs(inputs.steer) < 0.28;
    const targetWing = this.airbrakeActive ? 0.62 : this.drsActive ? -0.04 : 0.14;
    this.activeWingAngleRad += (targetWing - this.activeWingAngleRad) * (1 - Math.exp(-11 * dt));

    // Aerodynamics: Drag, Slipstream & Velocity-squared Downforce
    const effectiveRho = 1.225;
    const slipstreamDragReduction = 1 - this.slipstreamBoost * 0.34;
    const cdA = (this.drsActive ? 0.72 : this.airbrakeActive ? 1.12 : 0.82) * slipstreamDragReduction;
    const dragMag = 0.5 * effectiveRho * cdA * this.speedMs * this.speedMs;

    const clA =
      (this.airbrakeActive ? 2.6 : this.drsActive ? 1.45 : 2.15) * tuning.downforceMultiplier;
    const downforceN = 0.5 * effectiveRho * clA * this.forwardSpeedMs * Math.max(0, this.forwardSpeedMs);

    // Initialize total forces & torques
    this.tmpForce.set(0, -this.massKg * this.gravity, 0);
    // Add downforce along car -Y (local down)
    this.tmpForce.addScaledVector(this.tmpUp, -downforceN);
    // Add aerodynamic drag opposite velocity
    if (this.speedMs > 0.1) {
      this.tmpForce.addScaledVector(this.velocity, -dragMag / this.speedMs);
    }
    // Slipstream extra acceleration pull when tucked behind traffic
    if (this.slipstreamBoost > 0.02 && effThrottle > 0.4) {
      this.tmpForce.addScaledVector(this.tmpForward, this.slipstreamBoost * 1650);
    }
    this.tmpTorque.set(0, 0, 0);

    // Add 4-corner Archimedes buoyancy, Gerstner wave pitching/bobbing & hydrodynamic puddle drag
    this.tmpForce.add(waterStep.forceWorld);
    this.tmpTorque.add(waterStep.torqueWorld);

    // Suspension spring & asymmetric bump/rebound damper + raycast against road spline
    const springK = this.baseSpringK * tuning.suspensionStiffness;
    const stiffSqrt = Math.sqrt(tuning.suspensionStiffness);
    const bumpC = this.bumpDamperC * stiffSqrt;
    const reboundC = this.reboundDamperC * stiffSqrt;
    const effectiveRest = Math.max(0.2, this.restLength + tuning.rideHeightOffset);

    const suspForces: number[] = [0, 0, 0, 0];
    const compressionLengths: number[] = [0, 0, 0, 0];
    let tunnelCount = 0;
    let absTriggeredAny = false;
    let groundedCount = 0;
    let offroadCount = 0;
    let rumbleCount = 0;
    let wetCount = 0;

    for (let i = 0; i < 4; i++) {
      const w = this.wheels[i];
      // Hardpoint in world space
      this.tmpWheelWorld.copy(w.hardpointLocal).applyQuaternion(this.quaternion).add(this.position);

      const hit = world.sampleBelow(
        this.tmpWheelWorld.x,
        this.tmpWheelWorld.y,
        this.tmpWheelWorld.z,
        this.splineS
      );

      if (hit.hit) {
        this.splineS = hit.splineS;
        if (hit.inTunnel) tunnelCount++;
      }

      // Vertical distance along surface normal from hardpoint to surface minus wheel radius
      const rel = this.tmpWheelWorld.clone().sub(hit.point);
      const distToSurface = rel.dot(hit.normal);
      let rayLength = distToSurface - w.radius;

      // Subtle micro-bump profile on rumble strips & offroad shoulders
      if (hit.hit && this.speedMs > 4) {
        const bumpMask = Math.min(1, this.speedMs / 16);
        if (hit.surface === 'rumble_strip') {
          rayLength += 0.008 * Math.sin(this.distanceMeters * 6.8 + i * 1.7) * bumpMask;
        } else if (hit.surface === 'offroad') {
          rayLength +=
            0.014 *
            (Math.sin(this.distanceMeters * 3.1 + i * 2.1) + 0.5 * Math.cos(this.distanceMeters * 6.4 + i)) *
            bumpMask;
        }
      }

      if (hit.hit && rayLength <= effectiveRest && rayLength > -0.45) {
        w.grounded = true;
        groundedCount++;
        const compLen = Math.max(0, Math.min(effectiveRest + 0.12, effectiveRest - rayLength));
        compressionLengths[i] = compLen;
        w.compression = Math.min(1, compLen / effectiveRest);
        const compVel = (compLen - w.prevCompressionLength) / dt;
        w.prevCompressionLength = compLen;

        // Asymmetric bump/rebound damping keeps launches & braking responsive without pogoing
        const damperC = compVel >= 0 ? bumpC : reboundC;

        // Progressive bump stop protects ride height under 350+ km/h downforce & hard braking
        let bumpStop = 0;
        const bumpStart = effectiveRest * 0.70;
        if (compLen > bumpStart) {
          const excess = compLen - bumpStart;
          bumpStop = excess * springK * 2.1 + excess * excess * 95000;
        }
        const fSusp = Math.max(0, compLen * springK + compVel * damperC + bumpStop);
        suspForces[i] = fSusp;

        w.worldContact.copy(this.tmpWheelWorld).addScaledVector(this.tmpUp, -(effectiveRest - compLen + w.radius));
        w.worldNormal.copy(hit.normal);
        w.hubOffsetY = -(effectiveRest - compLen) + w.hardpointLocal.y;

        // Wet asphalt transition when raining outside tunnels or standing puddle water
        if (
          waterStep.wheelWaterDepths[i] > 0.012 &&
          hit.surface === 'dry_asphalt'
        ) {
          w.surface = 'wet_asphalt';
        } else if (isRaining && !hit.inTunnel && hit.surface === 'dry_asphalt' && rainIntensity > 0.15) {
          w.surface = 'wet_asphalt';
        } else {
          w.surface = hit.surface;
        }

        if (w.surface === 'offroad') offroadCount++;
        else if (w.surface === 'rumble_strip') rumbleCount++;
        else if (w.surface === 'wet_asphalt') wetCount++;
      } else {
        w.grounded = false;
        w.compression = 0;
        w.prevCompressionLength = 0;
        suspForces[i] = 0;
        w.loadN = 0;
        w.hubOffsetY = -effectiveRest + w.hardpointLocal.y;
        w.surface = 'dry_asphalt';
      }
    }

    this.inTunnel = tunnelCount >= 2;
    if (groundedCount === 0) {
      this.primarySurface = 'dry_asphalt';
    } else if (offroadCount >= 2 || (offroadCount === 1 && rumbleCount === 0)) {
      this.primarySurface = 'offroad';
    } else if (rumbleCount >= 1 || offroadCount === 1) {
      this.primarySurface = 'rumble_strip';
    } else if (wetCount >= 1) {
      this.primarySurface = 'wet_asphalt';
    } else {
      this.primarySurface = 'dry_asphalt';
    }

    // Anti-roll bars (front/rear tuned independently for planted high-speed stability & throttle oversteer)
    for (let axle = 0; axle < 2; axle++) {
      const iL = axle * 2;
      const iR = axle * 2 + 1;
      if (this.wheels[iL].grounded && this.wheels[iR].grounded) {
        const diff = compressionLengths[iL] - compressionLengths[iR];
        const arbK = (axle === 0 ? this.frontAntiRollK : this.rearAntiRollK) * tuning.suspensionStiffness;
        const arbForce = diff * arbK;
        suspForces[iL] = Math.max(0, suspForces[iL] + arbForce);
        suspForces[iR] = Math.max(0, suspForces[iR] - arbForce);
      }
    }

    // Apply suspension & tire forces per wheel
    const brakeInputForBrakes =
      this.lastDrivetrainOut.gear === -1 && tuning.transmission === 'AUTO'
        ? inputs.throttle * (this.forwardSpeedMs < -0.5 ? 1 : 0)
        : this.forwardSpeedMs < -0.5 && inputs.throttle > 0.2
          ? inputs.throttle
          : inputs.brake * (this.forwardSpeedMs > -0.4 ? 1 : 0);

    const maxTotalBrakeTorque = 10400; // Nm across all 4 rotors

    for (let i = 0; i < 4; i++) {
      const w = this.wheels[i];
      if (!w.grounded) {
        // Free-spin decay in air
        w.omega *= Math.exp(-1.5 * dt);
        w.spinAngle -= w.omega * dt;
        w.brakeTempC += (45 - w.brakeTempC) * dt * 0.12;
        continue;
      }

      const normalForce = suspForces[i];
      w.loadN = normalForce;

      // Apply normal suspension force at wheel hardpoint
      this.tmpR.copy(w.hardpointLocal).applyQuaternion(this.quaternion);
      this.tmpForce.addScaledVector(w.worldNormal, normalForce);
      this.tmpCross.crossVectors(this.tmpR, w.worldNormal).multiplyScalar(normalForce);
      this.tmpTorque.add(this.tmpCross);

      // Local wheel frame vectors projected onto surface plane
      const wheelFwd = this.tmpForward
        .clone()
        .applyAxisAngle(this.tmpUp, -w.steerAngleRad);
      // Project onto contact normal plane
      wheelFwd.addScaledVector(w.worldNormal, -wheelFwd.dot(w.worldNormal)).normalize();
      const wheelRight = new THREE.Vector3().crossVectors(wheelFwd, w.worldNormal).normalize();

      // Contact patch velocity: v_cg + angVel x r
      this.tmpPointVel.crossVectors(this.angularVelocity, this.tmpR).add(this.velocity);
      const vLong = this.tmpPointVel.dot(wheelFwd);
      const vLat = this.tmpPointVel.dot(wheelRight);

      // Drive torque on this wheel
      const driveShare = w.isFront
        ? dtOut.frontTorqueFraction * 0.5
        : dtOut.rearTorqueFraction * 0.5;
      // In reverse gear, driveTorqueTotalNm is already negative (since gear ratio < 0)
      const driveTorque = dtOut.driveTorqueTotalNm * driveShare;
      const engBrake =
        Math.sign(w.omega || this.forwardSpeedMs) * dtOut.engineBrakingTorqueNm * driveShare;

      // Brake torque + heat fade + ABS
      const biasShare = w.isFront ? tuning.brakeBias * 0.5 : (1 - tuning.brakeBias) * 0.5;
      // Brake fade above 680 C reduces effectiveness slightly unless cool
      const heatFade = w.brakeTempC > 680 ? Math.max(0.68, 1 - (w.brakeTempC - 680) * 0.0009) : 1.0;
      let brakeTorque = brakeInputForBrakes * maxTotalBrakeTorque * biasShare * heatFade;

      if (inputs.handbrake && !w.isFront) {
        brakeTorque = Math.max(brakeTorque, 7200);
      }

      // Compute current longitudinal slip & slip angle
      const wheelSurfaceSpeed = w.omega * w.radius;
      const denomLong = Math.max(1.4, Math.abs(vLong), Math.abs(wheelSurfaceSpeed));
      const rawSlipRatio = (wheelSurfaceSpeed - vLong) / denomLong;
      const slipAngleRad = Math.atan2(vLat, Math.max(1.0, Math.abs(vLong)));

      // ABS pulsing if wheel is locking under service braking (not handbrake)
      if (tuning.abs && brakeInputForBrakes > 0.25 && !(inputs.handbrake && !w.isFront)) {
        if (rawSlipRatio < -0.17 && Math.abs(vLong) > 3.5) {
          absTriggeredAny = true;
          const pulse = 0.25 + 0.35 * Math.sin(performance.now() * 0.085);
          brakeTorque *= Math.max(0.12, pulse);
        }
      }

      w.slipRatio = rawSlipRatio;
      w.slipAngleDeg = THREE.MathUtils.radToDeg(slipAngleRad);

      const tire = computePacejkaTire({
        normalLoadN: normalForce,
        longitudinalSlip: rawSlipRatio,
        slipAngleRad,
        surface: w.surface,
        tireTempC: w.tireTempC,
        tireWear: w.tireWear,
        isRear: !w.isFront,
        speedMs: this.speedMs,
        dt,
      });

      w.tireTempC = tire.nextTempC;
      if (tuning.mechanicalWear) {
        w.tireWear = tire.nextWear;
      }

      // Brake disc heating & airflow cooling (glows orange-red above ~420C!)
      const brakeHeatGen = brakeTorque * Math.abs(w.omega) * 0.00018;
      const ambientTemp = 45;
      const brakeCool = (0.16 + Math.min(80, this.speedMs) * 0.0065) * (w.surface === 'wet_asphalt' ? 1.45 : 1.0);
      w.brakeTempC = Math.max(
        ambientTemp,
        Math.min(920, w.brakeTempC + (brakeHeatGen - (w.brakeTempC - ambientTemp) * brakeCool) * dt)
      );

      // Rolling resistance
      const rollDrag =
        w.surface === 'offroad' ? -Math.sign(vLong) * normalForce * 0.075 : -Math.sign(vLong) * normalForce * 0.012;

      const tireSubFade = 1 - THREE.MathUtils.smoothstep(waterStep.wheelWaterDepths[i], 0.35, 0.72);
      const effGripMult = waterStep.wheelGripMults[i] * tireSubFade;
      const fxTotal = tire.fx * effGripMult + rollDrag;
      const fyTotal = tire.fy * effGripMult;

      // Apply tire ground reaction force to chassis
      this.tmpForce.addScaledVector(wheelFwd, fxTotal);
      this.tmpForce.addScaledVector(wheelRight, fyTotal);

      // Apply at actual tire contact point for genuine weight transfer (pitch + roll)
      const contactR = this.tmpR.clone().addScaledVector(this.tmpUp, -(effectiveRest - compressionLengths[i] + w.radius));
      const tireForceWorld = wheelFwd.clone().multiplyScalar(fxTotal).addScaledVector(wheelRight, fyTotal);
      this.tmpCross.crossVectors(contactR, tireForceWorld);
      this.tmpTorque.add(this.tmpCross);

      // Update wheel angular velocity: (driveTorque - roadReactionTorque - brakeTorque) / I_wheel
      const wheelInertia = 2.45;
      const roadReactionTorque = tire.fx * w.radius;
      const netWheelTorque = driveTorque - roadReactionTorque - engBrake;
      w.omega += (netWheelTorque / wheelInertia) * dt;

      // Apply brake torque opposing wheel rotation without reversing direction artificially
      if (brakeTorque > 0) {
        const brakeDelta = (brakeTorque / wheelInertia) * dt;
        if (Math.abs(w.omega) <= brakeDelta) {
          w.omega = 0;
        } else {
          w.omega -= Math.sign(w.omega) * brakeDelta;
        }
      }

      w.spinAngle -= w.omega * dt;
    }

    this.absActive = absTriggeredAny;

    // Electronic Stability Control (ESC): gently damps excessive yaw rate if not handbraking
    this.escActive = false;
    if (tuning.esc && !inputs.handbrake && this.forwardSpeedMs > 12) {
      const expectedYaw = -(this.forwardSpeedMs / wheelbase) * Math.tan(targetSteerRad);
      const localYaw = this.angularVelocity.dot(this.tmpUp);
      const yawErr = localYaw - expectedYaw;
      if (Math.abs(yawErr) > 0.32) {
        this.escActive = true;
        this.tmpTorque.addScaledVector(this.tmpUp, -yawErr * 3200);
      }
    }

    // Drift Assist Yaw Spin Guard (only damps over-rotation past ~45 deg or rapid snap spikes)
    if (driftAssistEngage > 0.25 && !inputs.handbrake && this.forwardSpeedMs > 8) {
      const localYaw = this.angularVelocity.dot(this.tmpUp);
      // Right drift has driftAngleDeg < 0 and yawing further right is localYaw < 0 (same sign!)
      const yawIntoSpin = localYaw * Math.sign(this.driftAngleDeg) > 0;
      if (yawIntoSpin && (absDriftDeg > 44 || driftGrowthRateDeg > 45)) {
        const overFactor = Math.max(
          THREE.MathUtils.clamp((absDriftDeg - 44) / 14, 0, 1),
          THREE.MathUtils.clamp((driftGrowthRateDeg - 45) / 55, 0, 1)
        );
        this.tmpTorque.addScaledVector(this.tmpUp, -localYaw * 2400 * overFactor * driftAssistEngage);
      }
    }

    // Track drift state cleanly for scoring, smoke, and camera swing
    this.isDrifting =
      this.speedMs > 9.5 &&
      (Math.abs(this.driftAngleDeg) > 10.5 ||
        (inputs.handbrake && Math.abs(this.driftAngleDeg) > 6.5));

    // Integrate linear velocity & position
    this.velocity.addScaledVector(this.tmpForce, this.invMass * dt);

    // Clean stationary hold when parked on slight grades / camber
    if (
      this.speedMs < 1.8 &&
      inputs.throttle < 0.04 &&
      !inputs.nitrous &&
      (inputs.brake > 0.05 || inputs.handbrake || this.speedMs < 1.3)
    ) {
      this.velocity.multiplyScalar(Math.exp(-14 * dt));
    }

    // Integrate angular velocity in local space via inertia tensor (zero allocation)
    this.tmpQuatInv.copy(this.quaternion).invert();
    this.tmpAngLocal.copy(this.angularVelocity).applyQuaternion(this.tmpQuatInv);
    this.tmpTorqueLocal.copy(this.tmpTorque).applyQuaternion(this.tmpQuatInv);
    this.tmpAngLocal.x += this.tmpTorqueLocal.x * this.invInertiaLocal.x * dt;
    this.tmpAngLocal.y += this.tmpTorqueLocal.y * this.invInertiaLocal.y * dt;
    this.tmpAngLocal.z += this.tmpTorqueLocal.z * this.invInertiaLocal.z * dt;

    // Aerodynamic & chassis pitch/roll/yaw stability damping
    this.tmpAngLocal.x *= Math.exp(-2.8 * dt);
    this.tmpAngLocal.z *= Math.exp(-3.4 * dt);
    this.tmpAngLocal.y *= Math.exp(-0.45 * dt);

    this.tmpAngWorld.copy(this.tmpAngLocal).applyQuaternion(this.quaternion);
    this.angularVelocity.copy(this.tmpAngWorld);

    // Advance position & quaternion
    this.position.addScaledVector(this.velocity, dt);
    const angSpeed = this.angularVelocity.length();
    if (angSpeed > 1e-6) {
      this.tmpAngAxis.copy(this.angularVelocity).multiplyScalar(1 / angSpeed);
      this.tmpQuatDelta.setFromAxisAngle(this.tmpAngAxis, angSpeed * dt);
      this.quaternion.premultiply(this.tmpQuatDelta).normalize();
    }

    // Guardrail collision boundary across widebody corners & chassis center (zero allocation)
    let worstRail = world.sampleGuardrailContact(
      this.position.x,
      this.position.y,
      this.position.z,
      this.splineS,
      1.18
    );
    this.tmpScrapeContact.copy(this.position);
    let hasScrapeContact = false;

    for (let c = 0; c < 4; c++) {
      this.tmpCornerWorld
        .copy(this.railCornerOffsets[c])
        .applyQuaternion(this.quaternion)
        .add(this.position);
      const r = world.sampleGuardrailContact(
        this.tmpCornerWorld.x,
        this.tmpCornerWorld.y,
        this.tmpCornerWorld.z,
        this.splineS,
        0.34
      );
      if (r.collided && (!worstRail.collided || r.penetration > worstRail.penetration)) {
        worstRail = r;
        this.tmpScrapeContact.copy(this.tmpCornerWorld);
      }
    }
    if (worstRail.collided) {
      this.position.addScaledVector(worstRail.pushNormal, worstRail.penetration);
      const vn = this.velocity.dot(worstRail.pushNormal);
      if (vn < 0) {
        const impactSpeed = -vn;
        collisionImpulse = Math.max(collisionImpulse, impactSpeed * 0.9);
        // Smooth rail-brush deflection (gentle restitution 0.22 avoids violent spikes on drift contacts)
        this.velocity.addScaledVector(worstRail.pushNormal, -(1 + 0.22) * vn);
        this.velocity.multiplyScalar(0.97);

        // Gently realign nose slightly toward road tangent so wall scrapes feel playable, not sticky
        const forwardSign = this.tmpForward.dot(worstRail.roadTangent) >= 0 ? 1 : -1;
        this.tmpTargetDir.copy(worstRail.roadTangent).multiplyScalar(forwardSign);
        const crossY = this.tmpCrossRail.copy(this.tmpForward).cross(this.tmpTargetDir).y;
        this.angularVelocity.y += crossY * 1.65;

        if (tuning.mechanicalWear && impactSpeed > 3) {
          this.mechanicalHealth = Math.max(0.2, this.mechanicalHealth - impactSpeed * 0.004);
        }
      }
      scrapeIntensity = Math.min(1, this.speedMs / 25);
      hasScrapeContact = true;
      this.tmpScrapeNormal.copy(worstRail.pushNormal);
    }

    // Safety floor clamp prevents splitter/chassis road clipping while allowing full suspension travel
    const centerHit = world.sampleBelow(this.position.x, this.position.y + 1.5, this.position.z, this.splineS);
    if (centerHit.hit && this.position.y < centerHit.point.y + 0.255) {
      this.position.y = centerHit.point.y + 0.255;
      if (this.velocity.y < 0) this.velocity.y = 0;
    }

    // Compute G-forces & suspension pitch/roll for HUD & cockpit (zero allocation)
    this.tmpQuatInv.copy(this.quaternion).invert();
    this.tmpLocalVel.copy(this.velocity).applyQuaternion(this.tmpQuatInv);
    this.tmpDvLocal.copy(this.tmpLocalVel).sub(this.prevLocalVel).divideScalar(dt);
    this.prevLocalVel.copy(this.tmpLocalVel);

    this.gLat = THREE.MathUtils.lerp(this.gLat, this.tmpDvLocal.x / 9.81, 1 - Math.exp(-16 * dt));
    this.gLong = THREE.MathUtils.lerp(this.gLong, -this.tmpDvLocal.z / 9.81, 1 - Math.exp(-16 * dt));

    const frontComp = (this.wheels[0].compression + this.wheels[1].compression) * 0.5;
    const rearComp = (this.wheels[2].compression + this.wheels[3].compression) * 0.5;
    const leftComp = (this.wheels[0].compression + this.wheels[2].compression) * 0.5;
    const rightComp = (this.wheels[1].compression + this.wheels[3].compression) * 0.5;
    const targetPitch = THREE.MathUtils.clamp((rearComp - frontComp) * 0.11 + this.gLong * 0.014, -0.048, 0.042);
    const targetRoll = THREE.MathUtils.clamp((leftComp - rightComp) * 0.12 + this.gLat * 0.014, -0.055, 0.055);
    this.pitchRad = THREE.MathUtils.lerp(this.pitchRad, targetPitch, 1 - Math.exp(-14 * dt));
    this.rollRad = THREE.MathUtils.lerp(this.rollRad, targetRoll, 1 - Math.exp(-14 * dt));

    return {
      collisionImpulse,
      backfire: dtOut.backfireTriggered,
      bov: dtOut.bovTriggered,
      scrapeIntensity,
      hasScrapeContact,
      scrapeContactWorld: this.tmpScrapeContact,
      scrapeNormalWorld: this.tmpScrapeNormal,
    };
  }

  public getLastDrivetrainOutput(): DrivetrainOutput {
    return this.lastDrivetrainOut;
  }

  public drainWaterEffects(outImpulses: WaveImpulse[], outSpray: WaterSprayEvent[]): void {
    for (let i = 0; i < this.pendingWakeImpulses.length; i++) {
      outImpulses.push(this.pendingWakeImpulses[i]);
    }
    this.pendingWakeImpulses.length = 0;

    for (let i = 0; i < this.pendingWaterSpray.length; i++) {
      outSpray.push(this.pendingWaterSpray[i]);
    }
    this.pendingWaterSpray.length = 0;
  }

  public getWheelTelemetry(): [WheelTelemetry, WheelTelemetry, WheelTelemetry, WheelTelemetry] {
    return this.wheels.map((w) => ({
      id: w.id,
      grounded: w.grounded,
      compression: w.compression,
      slipRatio: w.slipRatio,
      slipAngleDeg: w.slipAngleDeg,
      tireTempC: w.tireTempC,
      brakeTempC: w.brakeTempC,
      tireWear: w.tireWear,
      angularVelocity: w.omega,
      steerAngleRad: w.steerAngleRad,
      spinAngle: w.spinAngle,
      hubOffsetY: w.hubOffsetY,
      surface: w.surface,
      loadN: w.loadN,
      contactX: w.worldContact.x,
      contactY: w.worldContact.y,
      contactZ: w.worldContact.z,
      normalX: w.worldNormal.x,
      normalY: w.worldNormal.y,
      normalZ: w.worldNormal.z,
    })) as [WheelTelemetry, WheelTelemetry, WheelTelemetry, WheelTelemetry];
  }
}
