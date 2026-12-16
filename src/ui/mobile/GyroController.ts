export type GyroPermissionState = 'unknown' | 'granted' | 'denied' | 'unsupported';
export type GyroPermissionResult = 'granted' | 'denied' | 'unsupported';

export interface GyroControllerOptions {
  deadzoneDeg?: number;
  maxTiltDeg?: number;
  timeConstantSec?: number;
}

export interface GyroReadout {
  steer: number;
  targetSteer: number;
  rawDeltaDeg: number;
  neutralDeg: number;
  permission: GyroPermissionState;
  active: boolean;
  hasReading: boolean;
  screenAngle: number;
}

interface DeviceOrientationWithPermission {
  requestPermission?: () => Promise<'granted' | 'denied' | string>;
}

function wrapDeg180(deg: number): number {
  return ((((deg + 180) % 360) + 360) % 360) - 180;
}

function getNormalizedScreenAngle(): number {
  if (typeof window === 'undefined') return 90;

  const screenAngle = window.screen?.orientation?.angle;
  if (typeof screenAngle === 'number' && Number.isFinite(screenAngle)) {
    return (((Math.round(screenAngle / 90) * 90) % 360) + 360) % 360;
  }

  const winOrient = (window as unknown as { orientation?: number }).orientation;
  if (typeof winOrient === 'number' && Number.isFinite(winOrient)) {
    return (((Math.round(winOrient / 90) * 90) % 360) + 360) % 360;
  }

  return window.innerWidth >= window.innerHeight ? 90 : 0;
}

function requiresExplicitPermission(): boolean {
  if (typeof window === 'undefined' || typeof DeviceOrientationEvent === 'undefined') {
    return false;
  }
  const ctor = DeviceOrientationEvent as unknown as DeviceOrientationWithPermission;
  return typeof ctor.requestPermission === 'function';
}

/**
 * Standalone mobile tilt steering controller supporting standard DeviceOrientationEvent,
 * iOS 13+ tap-triggered permission requests, ±4° deadzone, ±30° sensitivity range,
 * 0.12s exponential low-pass filtering, and live neutral-angle calibration.
 */
export class GyroController {
  private readonly deadzoneDeg: number;
  private readonly maxTiltDeg: number;
  private readonly timeConstantSec: number;

  private permission: GyroPermissionState;
  private active = false;
  private disposed = false;
  private hasReading = false;
  private needsAutoCalibrate = true;

  private screenAngle: number;
  private rawSignedDeg = 0;
  private neutralDeg = 0;
  private rawDeltaDeg = 0;
  private targetSteer = 0;
  private filteredSteer = 0;

  private readonly statusListeners = new Set<() => void>();

  constructor(options: GyroControllerOptions = {}) {
    this.deadzoneDeg = Math.max(0, options.deadzoneDeg ?? 4);
    this.maxTiltDeg = Math.max(this.deadzoneDeg + 4, options.maxTiltDeg ?? 30);
    this.timeConstantSec = Math.max(0.01, options.timeConstantSec ?? 0.12);
    this.screenAngle = getNormalizedScreenAngle();

    if (typeof window === 'undefined' || typeof DeviceOrientationEvent === 'undefined') {
      this.permission = 'unsupported';
    } else if (requiresExplicitPermission()) {
      this.permission = 'unknown';
    } else {
      this.permission = 'granted';
    }
  }

  /**
   * Must be invoked inside a user click/tap gesture on iOS 13+ Safari.
   */
  public async requestPermission(): Promise<GyroPermissionResult> {
    if (this.disposed) return 'unsupported';
    if (typeof window === 'undefined' || typeof DeviceOrientationEvent === 'undefined') {
      this.setPermission('unsupported');
      return 'unsupported';
    }

    const ctor = DeviceOrientationEvent as unknown as DeviceOrientationWithPermission;
    if (typeof ctor.requestPermission !== 'function') {
      this.setPermission('granted');
      return 'granted';
    }

    try {
      const response = await ctor.requestPermission();
      const result: GyroPermissionResult = response === 'granted' ? 'granted' : 'denied';
      this.setPermission(result);
      return result;
    } catch {
      this.setPermission('denied');
      return 'denied';
    }
  }

  public start(): boolean {
    if (this.disposed) return false;
    if (this.permission === 'unsupported' || this.permission === 'denied') {
      return false;
    }
    if (this.permission === 'unknown') {
      // Waiting for explicit user-gesture permission prompt on iOS 13+
      return false;
    }
    if (this.active) return true;

    this.screenAngle = getNormalizedScreenAngle();
    this.needsAutoCalibrate = true;
    this.hasReading = false;
    this.targetSteer = 0;
    this.filteredSteer = 0;

    if (typeof window !== 'undefined') {
      window.addEventListener('deviceorientation', this.handleDeviceOrientation);
      window.addEventListener('orientationchange', this.handleOrientationChange);
      window.screen?.orientation?.addEventListener?.('change', this.handleOrientationChange);
    }

    this.active = true;
    this.emitStatus();
    return true;
  }

  public stop(): void {
    if (!this.active) return;

    if (typeof window !== 'undefined') {
      window.removeEventListener('deviceorientation', this.handleDeviceOrientation);
      window.removeEventListener('orientationchange', this.handleOrientationChange);
      window.screen?.orientation?.removeEventListener?.('change', this.handleOrientationChange);
    }

    this.active = false;
    this.targetSteer = 0;
    this.filteredSteer = 0;
    this.rawDeltaDeg = 0;
    this.emitStatus();
  }

  /**
   * Captures the current phone hold angle as 0° steering center.
   */
  public calibrateNeutral(): void {
    this.neutralDeg = this.rawSignedDeg;
    this.rawDeltaDeg = 0;
    this.targetSteer = 0;
    this.filteredSteer = 0;
    this.needsAutoCalibrate = false;
    this.emitStatus();
  }

  /**
   * Advances the 0.12s exponential low-pass filter and returns steering in [-1, 1].
   */
  public sample(dtSec: number): number {
    if (!this.active || !this.hasReading) {
      this.filteredSteer = 0;
      return 0;
    }

    const dt = Math.max(0.001, Math.min(0.1, dtSec));
    const alpha = 1 - Math.exp(-dt / this.timeConstantSec);
    this.filteredSteer += (this.targetSteer - this.filteredSteer) * alpha;

    if (this.targetSteer === 0 && Math.abs(this.filteredSteer) < 0.002) {
      this.filteredSteer = 0;
    }
    return Math.max(-1, Math.min(1, this.filteredSteer));
  }

  public getSteer(): number {
    return Math.max(-1, Math.min(1, this.filteredSteer));
  }

  public getPermission(): GyroPermissionState {
    return this.permission;
  }

  public getReadout(): GyroReadout {
    return {
      steer: this.getSteer(),
      targetSteer: this.targetSteer,
      rawDeltaDeg: this.rawDeltaDeg,
      neutralDeg: this.neutralDeg,
      permission: this.permission,
      active: this.active,
      hasReading: this.hasReading,
      screenAngle: this.screenAngle,
    };
  }

  public subscribe(listener: () => void): () => void {
    this.statusListeners.add(listener);
    return () => {
      this.statusListeners.delete(listener);
    };
  }

  public dispose(): void {
    if (this.disposed) return;
    this.stop();
    this.disposed = true;
    this.statusListeners.clear();
  }

  private setPermission(next: GyroPermissionState): void {
    if (this.permission === next) return;
    this.permission = next;
    this.emitStatus();
  }

  private emitStatus(): void {
    for (const fn of this.statusListeners) {
      fn();
    }
  }

  private readonly handleOrientationChange = (): void => {
    const nextAngle = getNormalizedScreenAngle();
    if (nextAngle !== this.screenAngle) {
      this.screenAngle = nextAngle;
      // Re-zero center automatically when landscape flips 90 <-> 270 or rotates to portrait
      this.needsAutoCalibrate = true;
      this.targetSteer = 0;
      this.filteredSteer = 0;
      this.emitStatus();
    }
  };

  private readonly handleDeviceOrientation = (e: DeviceOrientationEvent): void => {
    this.screenAngle = getNormalizedScreenAngle();

    let signedDeg: number | null = null;
    if (this.screenAngle === 90) {
      if (typeof e.beta === 'number' && Number.isFinite(e.beta)) {
        signedDeg = e.beta;
      }
    } else if (this.screenAngle === 270) {
      if (typeof e.beta === 'number' && Number.isFinite(e.beta)) {
        signedDeg = -e.beta;
      }
    } else if (this.screenAngle === 180) {
      if (typeof e.gamma === 'number' && Number.isFinite(e.gamma)) {
        signedDeg = -e.gamma;
      }
    } else {
      if (typeof e.gamma === 'number' && Number.isFinite(e.gamma)) {
        signedDeg = e.gamma;
      }
    }

    if (signedDeg === null) return;

    const firstReading = !this.hasReading;
    this.hasReading = true;
    this.rawSignedDeg = signedDeg;

    if (this.needsAutoCalibrate) {
      this.neutralDeg = signedDeg;
      this.needsAutoCalibrate = false;
    }

    const deltaDeg = wrapDeg180(signedDeg - this.neutralDeg);
    this.rawDeltaDeg = deltaDeg;

    const absDelta = Math.abs(deltaDeg);
    if (absDelta <= this.deadzoneDeg) {
      this.targetSteer = 0;
    } else {
      const span = this.maxTiltDeg - this.deadzoneDeg;
      const norm = Math.min(1, Math.max(0, (absDelta - this.deadzoneDeg) / span));
      this.targetSteer = Math.sign(deltaDeg) * norm;
    }

    if (firstReading) {
      this.emitStatus();
    }
  };
}
