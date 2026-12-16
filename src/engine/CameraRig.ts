import * as THREE from 'three';
import type { CameraMode, SurfaceType } from '../types/sim';

export interface CameraTargetState {
  position: THREE.Vector3;
  quaternion: THREE.Quaternion;
  velocity: THREE.Vector3;
  speedMs: number;
  rpmNorm: number;
  driftAngleDeg: number;
  steering: number;
  nitrousActive: boolean;
  pitchRad: number;
  rollRad: number;
  cockpitAnchorLocal: THREE.Vector3;
  hoodAnchorLocal: THREE.Vector3;
  surface?: SurfaceType;
  gLong?: number;
}

export class CameraRig {
  public readonly camera: THREE.PerspectiveCamera;
  public mode: CameraMode = 'chase';
  private prevNonPhotoMode: CameraMode = 'chase';

  // Smooth chase state
  private readonly currentPos = new THREE.Vector3(0, 2.2, 6.2);
  private readonly currentLook = new THREE.Vector3(0, 0.8, -8);
  private smoothedYawDrift = 0;
  private prevSpeedMs = 0;
  private smoothedAccelG = 0;

  // Photo / orbit state
  private orbitYaw = 0.55;
  private orbitPitch = 0.22;
  private orbitDistance = 6.0;
  private isDragging = false;
  private lastPointerX = 0;
  private lastPointerY = 0;
  private externalPhotoControl = false;
  private dragCleanup: (() => void) | null = null;

  private readonly tmpForward = new THREE.Vector3();
  private readonly tmpUp = new THREE.Vector3();
  private readonly tmpRight = new THREE.Vector3();
  private readonly tmpDesiredPos = new THREE.Vector3();
  private readonly tmpDesiredLook = new THREE.Vector3();
  private readonly tmpFollowDir = new THREE.Vector3();
  private readonly tmpLookDir = new THREE.Vector3();
  private readonly tmpEye = new THREE.Vector3();
  private readonly tmpWorldUp = new THREE.Vector3(0, 1, 0);

  constructor(aspect: number, domElement: HTMLElement) {
    this.camera = new THREE.PerspectiveCamera(58, aspect, 0.15, 16000);
    this.bindPointerOrbit(domElement);
  }

  private bindPointerOrbit(domElement: HTMLElement): void {
    const onDown = (e: PointerEvent) => {
      if (this.mode !== 'photo' || this.externalPhotoControl) return;
      this.isDragging = true;
      this.lastPointerX = e.clientX;
      this.lastPointerY = e.clientY;
    };
    const onMove = (e: PointerEvent) => {
      if (!this.isDragging || this.mode !== 'photo' || this.externalPhotoControl) return;
      const dx = e.clientX - this.lastPointerX;
      const dy = e.clientY - this.lastPointerY;
      this.lastPointerX = e.clientX;
      this.lastPointerY = e.clientY;
      this.orbitYaw -= dx * 0.0065;
      this.orbitPitch = THREE.MathUtils.clamp(this.orbitPitch + dy * 0.0055, -0.05, 1.25);
    };
    const onUp = () => {
      this.isDragging = false;
    };
    const onWheel = (e: WheelEvent) => {
      if (this.mode !== 'photo' || this.externalPhotoControl) return;
      this.orbitDistance = THREE.MathUtils.clamp(this.orbitDistance + e.deltaY * 0.004, 2.8, 16.0);
    };

    domElement.addEventListener('pointerdown', onDown);
    window.addEventListener('pointermove', onMove);
    window.addEventListener('pointerup', onUp);
    domElement.addEventListener('wheel', onWheel, { passive: true });

    this.dragCleanup = () => {
      domElement.removeEventListener('pointerdown', onDown);
      window.removeEventListener('pointermove', onMove);
      window.removeEventListener('pointerup', onUp);
      domElement.removeEventListener('wheel', onWheel);
    };
  }

  public cycleDriveCamera(): CameraMode {
    const order: CameraMode[] = ['chase', 'hood', 'cockpit'];
    const base = this.mode === 'photo' ? this.prevNonPhotoMode : this.mode;
    const next = order[(order.indexOf(base) + 1) % order.length];
    this.mode = next;
    this.prevNonPhotoMode = next;
    return next;
  }

  public setExternalPhotoControl(enabled: boolean): void {
    this.externalPhotoControl = enabled;
    if (enabled) {
      this.isDragging = false;
    }
  }

  public togglePhotoMode(): boolean {
    if (this.mode === 'photo') {
      this.mode = this.prevNonPhotoMode;
      return false;
    }
    this.prevNonPhotoMode = this.mode;
    this.mode = 'photo';
    this.orbitYaw = 0.55;
    this.orbitPitch = 0.22;
    this.orbitDistance = 6.2;
    return true;
  }

  public onOriginShift(shift: THREE.Vector3): void {
    this.currentPos.sub(shift);
    this.currentLook.sub(shift);
    this.camera.position.sub(shift);
  }

  public snapToTarget(target: CameraTargetState): void {
    this.tmpForward.set(0, 0, -1).applyQuaternion(target.quaternion);
    this.tmpUp.set(0, 1, 0).applyQuaternion(target.quaternion);
    this.currentPos
      .copy(target.position)
      .addScaledVector(this.tmpForward, -5.6)
      .addScaledVector(this.tmpUp, 1.85);
    this.currentLook.copy(target.position).addScaledVector(this.tmpForward, 12);
    this.smoothedYawDrift = 0;
    this.prevSpeedMs = target.speedMs;
    this.smoothedAccelG = 0;
    this.camera.position.copy(this.currentPos);
    this.camera.lookAt(this.currentLook);
  }

  public update(dt: number, target: CameraTargetState, timeSeconds: number): void {
    const safeDt = Math.max(0.0005, dt);
    const speedKmh = target.speedMs * 3.6;
    const speedNorm = THREE.MathUtils.clamp(speedKmh / 330, 0, 1);
    const surface: SurfaceType = target.surface ?? 'dry_asphalt';

    // Longitudinal acceleration (in G) for dynamic pull-back & FOV surge
    const rawAccelG =
      target.gLong !== undefined
        ? target.gLong
        : (target.speedMs - this.prevSpeedMs) / (safeDt * 9.81);
    this.prevSpeedMs = target.speedMs;
    const clampedAccelG = THREE.MathUtils.clamp(rawAccelG, -2.5, 2.5);
    this.smoothedAccelG = THREE.MathUtils.lerp(
      this.smoothedAccelG,
      clampedAccelG,
      1 - Math.exp(-7.5 * safeDt)
    );

    // Road-surface micro-vibration offsets
    let surfShakeX = 0;
    let surfShakeY = 0;
    if (surface === 'rumble_strip' && speedKmh > 10) {
      const rumbleScale = THREE.MathUtils.clamp(speedKmh / 100, 0.15, 1.0);
      surfShakeY = Math.sin(timeSeconds * 64.0) * 0.024 * rumbleScale;
      surfShakeX = Math.cos(timeSeconds * 38.0) * 0.011 * rumbleScale;
    } else if (surface === 'offroad' && speedKmh > 8) {
      const offScale = THREE.MathUtils.clamp(speedKmh / 85, 0.2, 1.0);
      surfShakeY =
        (Math.sin(timeSeconds * 25.0) * 0.65 + Math.cos(timeSeconds * 51.0) * 0.35) *
        0.045 *
        offScale;
      surfShakeX = Math.sin(timeSeconds * 31.0) * 0.024 * offScale;
    }

    this.tmpForward.set(0, 0, -1).applyQuaternion(target.quaternion).normalize();
    this.tmpUp.set(0, 1, 0).applyQuaternion(target.quaternion).normalize();
    this.tmpRight.set(1, 0, 0).applyQuaternion(target.quaternion).normalize();

    if (this.mode === 'photo') {
      if (this.externalPhotoControl) return;
      const horiz = Math.cos(this.orbitPitch) * this.orbitDistance;
      const vert = Math.sin(this.orbitPitch) * this.orbitDistance + 0.7;
      // Orbit relative to car yaw
      const carYaw = Math.atan2(-this.tmpForward.x, -this.tmpForward.z);
      const worldAngle = carYaw + this.orbitYaw;
      this.tmpDesiredPos.set(
        target.position.x + Math.sin(worldAngle) * horiz,
        target.position.y + vert,
        target.position.z + Math.cos(worldAngle) * horiz
      );
      this.camera.position.lerp(this.tmpDesiredPos, 0.22);
      this.tmpDesiredLook.copy(target.position);
      this.tmpDesiredLook.y += 0.65;
      this.camera.lookAt(this.tmpDesiredLook);
      this.camera.fov = THREE.MathUtils.lerp(this.camera.fov, 44, 0.15);
      this.camera.updateProjectionMatrix();
      return;
    }

    if (this.mode === 'cockpit') {
      this.tmpEye
        .copy(target.cockpitAnchorLocal)
        .applyQuaternion(target.quaternion)
        .add(target.position);
      this.tmpEye.y += surfShakeY * 0.32;
      this.tmpEye.x += surfShakeX * 0.25;

      this.tmpDesiredLook
        .copy(this.tmpEye)
        .addScaledVector(this.tmpForward, 25)
        .addScaledVector(this.tmpRight, target.steering * 1.4 - THREE.MathUtils.degToRad(target.driftAngleDeg) * 5.0)
        .addScaledVector(this.tmpUp, -0.35);

      this.camera.position.copy(this.tmpEye);
      this.camera.up.copy(this.tmpUp);
      this.camera.lookAt(this.tmpDesiredLook);

      const accelFov = THREE.MathUtils.clamp(this.smoothedAccelG * 1.8, -1.0, 2.8);
      const targetFov = 66 + speedNorm * 10 + accelFov + (target.nitrousActive ? 5.5 : 0);
      this.camera.fov = THREE.MathUtils.lerp(this.camera.fov, targetFov, 1 - Math.exp(-8 * safeDt));
      this.camera.updateProjectionMatrix();
      return;
    }

    if (this.mode === 'hood') {
      this.tmpEye
        .copy(target.hoodAnchorLocal)
        .applyQuaternion(target.quaternion)
        .add(target.position);
      this.tmpDesiredLook
        .copy(this.tmpEye)
        .addScaledVector(this.tmpForward, 26)
        .addScaledVector(this.tmpUp, -0.2);

      // Subtle speed + surface micro-vibration
      const vibe = (speedNorm * 0.012 + target.rpmNorm * 0.005) * Math.sin(timeSeconds * 48);
      this.tmpEye.y += vibe + surfShakeY * 0.55;
      this.tmpEye.x += surfShakeX * 0.45;

      this.camera.position.copy(this.tmpEye);
      this.camera.up.set(0, 1, 0).lerp(this.tmpUp, 0.55).normalize();
      this.camera.lookAt(this.tmpDesiredLook);

      const accelFov = THREE.MathUtils.clamp(this.smoothedAccelG * 2.2, -1.2, 3.4);
      const targetFov = 68 + speedNorm * 16 + accelFov + (target.nitrousActive ? 7.5 : 0);
      this.camera.fov = THREE.MathUtils.lerp(this.camera.fov, targetFov, 1 - Math.exp(-10 * safeDt));
      this.camera.updateProjectionMatrix();
      return;
    }

    // Dynamic Spring Chase Cam: horizontal drift lag swings camera outside apex to look down corner
    const driftRad = THREE.MathUtils.degToRad(THREE.MathUtils.clamp(target.driftAngleDeg, -58, 58));
    const desiredYawLag = driftRad * 0.54 - target.steering * 0.04;
    this.smoothedYawDrift = THREE.MathUtils.lerp(
      this.smoothedYawDrift,
      desiredYawLag,
      1 - Math.exp(-5.2 * safeDt)
    );

    this.tmpFollowDir
      .copy(this.tmpForward)
      .applyAxisAngle(this.tmpWorldUp, -this.smoothedYawDrift);
    this.tmpFollowDir.y = THREE.MathUtils.clamp(this.tmpFollowDir.y * 0.35, -0.25, 0.25);
    this.tmpFollowDir.normalize();

    // Longitudinal acceleration pull-back & Nitrous boost surge
    const accelPull =
      THREE.MathUtils.clamp(this.smoothedAccelG * 0.34, -0.22, 0.48) +
      (target.nitrousActive ? 0.45 : 0);
    const dist = 5.45 + speedNorm * 0.65 + accelPull;
    const height =
      1.80 - speedNorm * 0.14 - THREE.MathUtils.clamp(this.smoothedAccelG * 0.04, -0.04, 0.06);

    // Subtle lateral swing outside the apex during high-angle drifts
    const apexSwing = -Math.sin(this.smoothedYawDrift) * 0.72;

    this.tmpDesiredPos
      .copy(target.position)
      .addScaledVector(this.tmpFollowDir, -dist)
      .addScaledVector(this.tmpRight, apexSwing);
    this.tmpDesiredPos.y += height;

    // High-speed / high-RPM + road-surface micro-shake
    const shakeAmp = speedNorm * speedNorm * 0.026 + (target.nitrousActive ? 0.022 : 0);
    this.tmpDesiredPos.x += Math.sin(timeSeconds * 43.7) * shakeAmp + surfShakeX;
    this.tmpDesiredPos.y += Math.cos(timeSeconds * 57.1) * shakeAmp * 0.7 + surfShakeY;

    // Keep camera above road plane near car
    const minY = target.position.y + 0.75;
    if (this.tmpDesiredPos.y < minY) {
      this.tmpDesiredPos.y = minY;
    }

    const posLerp = 1 - Math.exp(-15.5 * safeDt);
    this.currentPos.lerp(this.tmpDesiredPos, posLerp);
    if (this.currentPos.y < target.position.y + 0.65) {
      this.currentPos.y = THREE.MathUtils.lerp(this.currentPos.y, target.position.y + 0.95, 0.35);
    }

    // Look ahead toward velocity/apex direction during drift & cornering
    const lookYaw = driftRad * 0.36 - target.steering * 0.07;
    this.tmpLookDir.copy(this.tmpForward).applyAxisAngle(this.tmpWorldUp, -lookYaw).normalize();
    this.tmpDesiredLook.copy(target.position).addScaledVector(this.tmpLookDir, 10.0);
    this.tmpDesiredLook.y += 0.92 + surfShakeY * 0.35;

    const lookLerp = 1 - Math.exp(-16.5 * safeDt);
    this.currentLook.lerp(this.tmpDesiredLook, lookLerp);

    this.camera.position.copy(this.currentPos);
    this.camera.up.set(0, 1, 0);
    this.camera.lookAt(this.currentLook);

    const accelFov = THREE.MathUtils.clamp(this.smoothedAccelG * 2.8, -1.5, 4.2);
    const targetFov = 56 + speedNorm * 18.5 + accelFov + (target.nitrousActive ? 8.0 : 0);
    this.camera.fov = THREE.MathUtils.lerp(this.camera.fov, targetFov, 1 - Math.exp(-7 * safeDt));
    this.camera.updateProjectionMatrix();
  }

  public setAspect(aspect: number): void {
    this.camera.aspect = aspect;
    this.camera.updateProjectionMatrix();
  }

  public dispose(): void {
    this.dragCleanup?.();
  }
}
