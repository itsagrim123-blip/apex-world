import * as THREE from 'three';
import {
  DEFAULT_PHOTO_MODE_SETTINGS,
  type ColorLutPreset,
  type PhotoModeSettings,
} from '../../types/sim';

export const MIN_FOCAL_LENGTH_MM = 24;
export const MAX_FOCAL_LENGTH_MM = 135;
export const MIN_APERTURE_FSTOP = 1.4;
export const MAX_APERTURE_FSTOP = 16.0;
export const MIN_SHUTTER_RECIP = 30;
export const MAX_SHUTTER_RECIP = 2000;
export const MIN_CAMERA_ROLL_DEG = -35;
export const MAX_CAMERA_ROLL_DEG = 35;
export const MIN_STEER_ANGLE_DEG = -32;
export const MAX_STEER_ANGLE_DEG = 32;
export const MIN_FOCUS_DISTANCE_M = 0.8;
export const MAX_FOCUS_DISTANCE_M = 250;

const SENSOR_HEIGHT_35MM = 24;
const MIN_SURFACE_CLEARANCE_M = 0.28;
const MAX_TETHER_RADIUS_M = 75;

/**
 * Converts a 35mm full-frame focal length (24–135mm) into exact vertical FOV in degrees.
 */
export function focalLengthToVerticalFovDeg(focalLengthMm: number): number {
  const safeFocal = THREE.MathUtils.clamp(
    focalLengthMm,
    MIN_FOCAL_LENGTH_MM,
    MAX_FOCAL_LENGTH_MM
  );
  const rad = 2 * Math.atan(SENSOR_HEIGHT_35MM / (2 * safeFocal));
  return THREE.MathUtils.radToDeg(rad);
}

/**
 * Computes normalized shutter motion streak factor (0 = frozen crisp, 1 = heavy 1/30s kinetic blur).
 */
export function computeShutterBlurFactor(shutterSpeedRecip: number): number {
  const safe = THREE.MathUtils.clamp(shutterSpeedRecip, MIN_SHUTTER_RECIP, MAX_SHUTTER_RECIP);
  if (safe > 160) return 0;
  const t = THREE.MathUtils.clamp((160 - safe) / (160 - MIN_SHUTTER_RECIP), 0, 1);
  return t * t * (3 - 2 * t);
}

export function clampPhotoModeSettings(
  input: Partial<PhotoModeSettings>,
  base: PhotoModeSettings = DEFAULT_PHOTO_MODE_SETTINGS
): PhotoModeSettings {
  const merged = { ...base, ...input };
  const validLuts: ColorLutPreset[] = [
    'natural_filmic',
    'golden_kodak',
    'midnight_rain',
    'motorsport_broadcast',
  ];
  return {
    apertureFStop: THREE.MathUtils.clamp(
      merged.apertureFStop,
      MIN_APERTURE_FSTOP,
      MAX_APERTURE_FSTOP
    ),
    focalLengthMm: THREE.MathUtils.clamp(
      merged.focalLengthMm,
      MIN_FOCAL_LENGTH_MM,
      MAX_FOCAL_LENGTH_MM
    ),
    shutterSpeedRecip: THREE.MathUtils.clamp(
      merged.shutterSpeedRecip,
      MIN_SHUTTER_RECIP,
      MAX_SHUTTER_RECIP
    ),
    exposureBias: THREE.MathUtils.clamp(merged.exposureBias, -2.0, 2.0),
    contrast: THREE.MathUtils.clamp(merged.contrast, 0.75, 1.35),
    colorLut: validLuts.includes(merged.colorLut) ? merged.colorLut : 'natural_filmic',
    steerAngleDeg: THREE.MathUtils.clamp(
      merged.steerAngleDeg,
      MIN_STEER_ANGLE_DEG,
      MAX_STEER_ANGLE_DEG
    ),
    headlightsOn: Boolean(merged.headlightsOn),
    hazardsOn: Boolean(merged.hazardsOn),
    focusDistanceM: THREE.MathUtils.clamp(
      merged.focusDistanceM,
      MIN_FOCUS_DISTANCE_M,
      MAX_FOCUS_DISTANCE_M
    ),
    autoFocus: Boolean(merged.autoFocus),
    cameraRollDeg: THREE.MathUtils.clamp(
      merged.cameraRollDeg,
      MIN_CAMERA_ROLL_DEG,
      MAX_CAMERA_ROLL_DEG
    ),
  };
}

export interface PhotoCarPoseState {
  steerAngleDeg: number;
  steerAngleRad: number;
  headlightsOn: boolean;
  hazardsOn: boolean;
  hazardBlinkOn: boolean;
  shutterBlurFactor: number;
}

export interface PhotoModeControllerOptions {
  camera: THREE.PerspectiveCamera;
  domElement: HTMLElement;
  getSurfaceHeightAt?: (x: number, z: number) => number;
  getRaycastTargets?: () => THREE.Object3D[];
  onSettingsChange?: (settings: PhotoModeSettings) => void;
  initialSettings?: Partial<PhotoModeSettings>;
}

/**
 * Pro Automotive Photo Mode Controller:
 * - Free-fly + Target Orbit hybrid camera (pointer drag orbit, WASD dolly/truck, Q/E roll, Z/X elevate, wheel zoom)
 * - Terrain / asphalt floor collision clamping via getSurfaceHeightAt(x, z)
 * - 35mm full-frame focal length -> vertical FOV + smooth roll
 * - Click-to-Focus Raycaster (pickFocusDistance)
 * - Car pose synchronization (front wheel steer angle, headlights, hazard flashers) & shutter blur factor
 */
export class PhotoModeController {
  public readonly camera: THREE.PerspectiveCamera;
  private readonly domElement: HTMLElement;
  private getSurfaceHeightAt?: (x: number, z: number) => number;
  private getRaycastTargets?: () => THREE.Object3D[];
  private onSettingsChange?: (settings: PhotoModeSettings) => void;

  private settings: PhotoModeSettings;
  private active = false;
  private disposed = false;

  // Target car reference
  private readonly carPosition = new THREE.Vector3();
  private readonly carQuaternion = new THREE.Quaternion();
  private readonly carForward = new THREE.Vector3(0, 0, -1);

  // Hybrid orbit + free-fly camera state
  private readonly anchorOffset = new THREE.Vector3(0, 0.72, 0);
  private orbitYaw = 0.56;
  private orbitPitch = 0.2;
  private orbitDistance = 5.8;

  private readonly currentPos = new THREE.Vector3(0, 2.0, 5.8);
  private readonly currentLook = new THREE.Vector3(0, 0.72, 0);
  private smoothedRollDeg = 0;
  private smoothedSteerDeg: number;
  private elapsedPhotoSec = 0;

  // Pointer & keyboard input state
  private isDragging = false;
  private activePointerId: number | null = null;
  private lastPointerX = 0;
  private lastPointerY = 0;
  private pointerTravelPx = 0;
  private readonly pressedKeys = new Set<string>();

  // Reusable math helpers
  private readonly raycaster = new THREE.Raycaster();
  private readonly tmpNdc = new THREE.Vector2();
  private readonly tmpDesiredPos = new THREE.Vector3();
  private readonly tmpDesiredLook = new THREE.Vector3();
  private readonly tmpCamForward = new THREE.Vector3();
  private readonly tmpCamRight = new THREE.Vector3();
  private readonly tmpWorldUp = new THREE.Vector3(0, 1, 0);
  private readonly tmpMoveVec = new THREE.Vector3();

  private readonly handlePointerDown: (e: PointerEvent) => void;
  private readonly handlePointerMove: (e: PointerEvent) => void;
  private readonly handlePointerUp: (e: PointerEvent) => void;
  private readonly handleWheel: (e: WheelEvent) => void;
  private readonly handleKeyDown: (e: KeyboardEvent) => void;
  private readonly handleKeyUp: (e: KeyboardEvent) => void;
  private readonly handleBlur: () => void;

  constructor(options: PhotoModeControllerOptions) {
    this.camera = options.camera;
    this.domElement = options.domElement;
    this.getSurfaceHeightAt = options.getSurfaceHeightAt;
    this.getRaycastTargets = options.getRaycastTargets;
    this.onSettingsChange = options.onSettingsChange;

    this.settings = clampPhotoModeSettings(options.initialSettings ?? {});
    this.smoothedSteerDeg = this.settings.steerAngleDeg;
    this.smoothedRollDeg = this.settings.cameraRollDeg;

    this.handlePointerDown = (e: PointerEvent) => {
      if (!this.active || this.disposed || e.button !== 0) return;
      this.isDragging = true;
      this.activePointerId = e.pointerId;
      this.lastPointerX = e.clientX;
      this.lastPointerY = e.clientY;
      this.pointerTravelPx = 0;
      try {
        this.domElement.setPointerCapture(e.pointerId);
      } catch {
        // Ignore if pointer capture unavailable
      }
    };

    this.handlePointerMove = (e: PointerEvent) => {
      if (
        !this.active ||
        !this.isDragging ||
        (this.activePointerId !== null && e.pointerId !== this.activePointerId)
      ) {
        return;
      }
      const dx = e.clientX - this.lastPointerX;
      const dy = e.clientY - this.lastPointerY;
      this.lastPointerX = e.clientX;
      this.lastPointerY = e.clientY;
      this.pointerTravelPx += Math.hypot(dx, dy);

      this.orbitYaw -= dx * 0.0062;
      this.orbitPitch = THREE.MathUtils.clamp(this.orbitPitch + dy * 0.0052, -0.22, 1.32);
    };

    this.handlePointerUp = (e: PointerEvent) => {
      if (this.activePointerId !== null && e.pointerId !== this.activePointerId) return;
      const wasClick = this.active && this.isDragging && this.pointerTravelPx < 5;
      this.isDragging = false;
      if (this.activePointerId !== null) {
        try {
          this.domElement.releasePointerCapture(this.activePointerId);
        } catch {
          // Ignore if already released
        }
      }
      this.activePointerId = null;

      if (wasClick) {
        const targets = this.getRaycastTargets?.() ?? [];
        if (targets.length > 0) {
          this.pickFocusDistance(e.clientX, e.clientY, this.camera, targets);
        }
      }
    };

    this.handleWheel = (e: WheelEvent) => {
      if (!this.active || this.disposed) return;
      e.preventDefault();
      const delta = THREE.MathUtils.clamp(e.deltaY, -240, 240);
      const factor = 1 + delta * 0.0012;
      this.orbitDistance = THREE.MathUtils.clamp(this.orbitDistance * factor, 1.4, 42.0);
    };

    this.handleKeyDown = (e: KeyboardEvent) => {
      if (!this.active || this.disposed) return;
      if (this.isEditableTarget(e.target)) return;
      this.pressedKeys.add(e.code);
    };

    this.handleKeyUp = (e: KeyboardEvent) => {
      this.pressedKeys.delete(e.code);
    };

    this.handleBlur = () => {
      this.pressedKeys.clear();
      this.isDragging = false;
      this.activePointerId = null;
    };

    this.domElement.addEventListener('pointerdown', this.handlePointerDown);
    window.addEventListener('pointermove', this.handlePointerMove);
    window.addEventListener('pointerup', this.handlePointerUp);
    window.addEventListener('pointercancel', this.handlePointerUp);
    this.domElement.addEventListener('wheel', this.handleWheel, { passive: false });
    window.addEventListener('keydown', this.handleKeyDown);
    window.addEventListener('keyup', this.handleKeyUp);
    window.addEventListener('blur', this.handleBlur);
  }

  private isEditableTarget(target: EventTarget | null): boolean {
    if (!(target instanceof HTMLElement)) return false;
    const tag = target.tagName;
    return (
      tag === 'INPUT' ||
      tag === 'TEXTAREA' ||
      tag === 'SELECT' ||
      target.isContentEditable
    );
  }

  public setCallbacks(callbacks: {
    getSurfaceHeightAt?: (x: number, z: number) => number;
    getRaycastTargets?: () => THREE.Object3D[];
    onSettingsChange?: (settings: PhotoModeSettings) => void;
  }): void {
    if (callbacks.getSurfaceHeightAt !== undefined) {
      this.getSurfaceHeightAt = callbacks.getSurfaceHeightAt;
    }
    if (callbacks.getRaycastTargets !== undefined) {
      this.getRaycastTargets = callbacks.getRaycastTargets;
    }
    if (callbacks.onSettingsChange !== undefined) {
      this.onSettingsChange = callbacks.onSettingsChange;
    }
  }

  public isActive(): boolean {
    return this.active;
  }

  public getSettings(): PhotoModeSettings {
    return { ...this.settings };
  }

  public updateSettings(partial: Partial<PhotoModeSettings>): void {
    this.settings = clampPhotoModeSettings(partial, this.settings);
    this.onSettingsChange?.({ ...this.settings });
  }

  public resetSettings(): void {
    this.settings = { ...DEFAULT_PHOTO_MODE_SETTINGS };
    this.onSettingsChange?.({ ...this.settings });
  }

  public enter(
    carPosition: THREE.Vector3,
    carQuaternion: THREE.Quaternion,
    currentHeadlightsOn = true
  ): void {
    this.active = true;
    this.elapsedPhotoSec = 0;
    this.pressedKeys.clear();
    this.carPosition.copy(carPosition);
    this.carQuaternion.copy(carQuaternion);

    this.settings = clampPhotoModeSettings(
      { headlightsOn: currentHeadlightsOn },
      this.settings
    );
    this.smoothedSteerDeg = this.settings.steerAngleDeg;
    this.smoothedRollDeg = this.settings.cameraRollDeg;

    this.resetCameraPose();
    this.onSettingsChange?.({ ...this.settings });
  }

  public exit(): void {
    this.active = false;
    this.isDragging = false;
    this.activePointerId = null;
    this.pressedKeys.clear();
  }

  public resetCameraPose(): void {
    this.anchorOffset.set(0, 0.72, 0);
    this.carForward.set(0, 0, -1).applyQuaternion(this.carQuaternion).normalize();
    const carYaw = Math.atan2(-this.carForward.x, -this.carForward.z);
    this.orbitYaw = carYaw + 0.56;
    this.orbitPitch = 0.2;
    this.orbitDistance = 5.8;

    this.computeDesiredCameraVectors();
    this.currentPos.copy(this.tmpDesiredPos);
    this.currentLook.copy(this.tmpDesiredLook);
    this.applyToCameraImmediate();
  }

  public updateTargetPose(
    carPosition: THREE.Vector3,
    carQuaternion: THREE.Quaternion
  ): void {
    this.carPosition.copy(carPosition);
    this.carQuaternion.copy(carQuaternion);
  }

  private computeDesiredCameraVectors(): void {
    this.tmpDesiredLook.copy(this.carPosition).add(this.anchorOffset);

    const horiz = Math.cos(this.orbitPitch) * this.orbitDistance;
    const vert = Math.sin(this.orbitPitch) * this.orbitDistance;

    this.tmpDesiredPos.set(
      this.tmpDesiredLook.x + Math.sin(this.orbitYaw) * horiz,
      this.tmpDesiredLook.y + vert,
      this.tmpDesiredLook.z + Math.cos(this.orbitYaw) * horiz
    );

    // Clamp camera height safely above road/terrain asphalt surface
    if (this.getSurfaceHeightAt) {
      const floorY = this.getSurfaceHeightAt(this.tmpDesiredPos.x, this.tmpDesiredPos.z);
      const minY = floorY + MIN_SURFACE_CLEARANCE_M;
      if (this.tmpDesiredPos.y < minY) {
        this.tmpDesiredPos.y = minY;
      }
    }
  }

  private applyToCameraImmediate(): void {
    const targetFov = focalLengthToVerticalFovDeg(this.settings.focalLengthMm);
    if (Math.abs(this.camera.fov - targetFov) > 0.01) {
      this.camera.fov = targetFov;
      this.camera.updateProjectionMatrix();
    }

    this.camera.position.copy(this.currentPos);
    this.camera.up.set(0, 1, 0);
    this.camera.lookAt(this.currentLook);
    if (Math.abs(this.smoothedRollDeg) > 0.005) {
      this.camera.rotateZ(THREE.MathUtils.degToRad(this.smoothedRollDeg));
    }
    this.camera.updateMatrixWorld();
  }

  public update(
    dt: number,
    carPosition?: THREE.Vector3,
    carQuaternion?: THREE.Quaternion
  ): void {
    if (!this.active || this.disposed) return;

    const safeDt = THREE.MathUtils.clamp(dt, 0.001, 0.05);
    this.elapsedPhotoSec += safeDt;

    if (carPosition) this.carPosition.copy(carPosition);
    if (carQuaternion) this.carQuaternion.copy(carQuaternion);

    // Free-fly WASD pan/dolly/truck + Z/X elevation + Q/E camera roll
    const fastMul =
      this.pressedKeys.has('ShiftLeft') || this.pressedKeys.has('ShiftRight') ? 2.2 : 1.0;
    const moveSpeed = 7.5 * fastMul;
    const elevSpeed = 5.2 * fastMul;

    this.tmpCamForward
      .subVectors(this.currentLook, this.currentPos)
      .setY(0);
    if (this.tmpCamForward.lengthSq() < 1e-5) {
      this.tmpCamForward.set(-Math.sin(this.orbitYaw), 0, -Math.cos(this.orbitYaw));
    }
    this.tmpCamForward.normalize();
    this.tmpCamRight.crossVectors(this.tmpCamForward, this.tmpWorldUp).normalize();

    this.tmpMoveVec.set(0, 0, 0);
    if (this.pressedKeys.has('KeyW') || this.pressedKeys.has('ArrowUp')) {
      this.tmpMoveVec.addScaledVector(this.tmpCamForward, moveSpeed * safeDt);
    }
    if (this.pressedKeys.has('KeyS') || this.pressedKeys.has('ArrowDown')) {
      this.tmpMoveVec.addScaledVector(this.tmpCamForward, -moveSpeed * safeDt);
    }
    if (this.pressedKeys.has('KeyD') || this.pressedKeys.has('ArrowRight')) {
      this.tmpMoveVec.addScaledVector(this.tmpCamRight, moveSpeed * safeDt);
    }
    if (this.pressedKeys.has('KeyA') || this.pressedKeys.has('ArrowLeft')) {
      this.tmpMoveVec.addScaledVector(this.tmpCamRight, -moveSpeed * safeDt);
    }
    if (this.pressedKeys.has('KeyZ')) {
      this.tmpMoveVec.y += elevSpeed * safeDt;
    }
    if (this.pressedKeys.has('KeyX')) {
      this.tmpMoveVec.y -= elevSpeed * safeDt;
    }

    if (this.tmpMoveVec.lengthSq() > 0) {
      this.anchorOffset.add(this.tmpMoveVec);
      this.anchorOffset.y = THREE.MathUtils.clamp(this.anchorOffset.y, -1.5, 24.0);
      const horizLen = Math.hypot(this.anchorOffset.x, this.anchorOffset.z);
      if (horizLen > MAX_TETHER_RADIUS_M) {
        const s = MAX_TETHER_RADIUS_M / horizLen;
        this.anchorOffset.x *= s;
        this.anchorOffset.z *= s;
      }
    }

    // Q/E camera roll (-35..+35 degrees)
    let rollDelta = 0;
    if (this.pressedKeys.has('KeyQ')) rollDelta -= 42 * safeDt;
    if (this.pressedKeys.has('KeyE')) rollDelta += 42 * safeDt;
    if (rollDelta !== 0) {
      const nextRoll = THREE.MathUtils.clamp(
        this.settings.cameraRollDeg + rollDelta,
        MIN_CAMERA_ROLL_DEG,
        MAX_CAMERA_ROLL_DEG
      );
      if (Math.abs(nextRoll - this.settings.cameraRollDeg) > 0.001) {
        this.settings = { ...this.settings, cameraRollDeg: nextRoll };
        this.onSettingsChange?.({ ...this.settings });
      }
    }

    // Compute desired vectors & asphalt floor clamp
    this.computeDesiredCameraVectors();

    const camAlpha = 1 - Math.exp(-14 * safeDt);
    this.currentPos.lerp(this.tmpDesiredPos, camAlpha);
    this.currentLook.lerp(this.tmpDesiredLook, camAlpha);

    if (this.getSurfaceHeightAt) {
      const floorY = this.getSurfaceHeightAt(this.currentPos.x, this.currentPos.z);
      const minY = floorY + MIN_SURFACE_CLEARANCE_M;
      if (this.currentPos.y < minY) {
        this.currentPos.y = minY;
      }
    }

    // Smooth focal-length vertical FOV + smooth camera roll
    const targetFov = focalLengthToVerticalFovDeg(this.settings.focalLengthMm);
    const fovAlpha = 1 - Math.exp(-12 * safeDt);
    if (Math.abs(this.camera.fov - targetFov) > 0.005) {
      this.camera.fov = THREE.MathUtils.lerp(this.camera.fov, targetFov, fovAlpha);
      this.camera.updateProjectionMatrix();
    }

    this.smoothedRollDeg = THREE.MathUtils.lerp(
      this.smoothedRollDeg,
      this.settings.cameraRollDeg,
      1 - Math.exp(-14 * safeDt)
    );

    this.camera.position.copy(this.currentPos);
    this.camera.up.set(0, 1, 0);
    this.camera.lookAt(this.currentLook);
    if (Math.abs(this.smoothedRollDeg) > 0.005) {
      this.camera.rotateZ(THREE.MathUtils.degToRad(this.smoothedRollDeg));
    }
    this.camera.updateMatrixWorld();

    // Smooth front wheel steer angle
    this.smoothedSteerDeg = THREE.MathUtils.lerp(
      this.smoothedSteerDeg,
      this.settings.steerAngleDeg,
      1 - Math.exp(-12 * safeDt)
    );

    // Auto-Focus tracks distance from camera to vehicle focal anchor
    if (this.settings.autoFocus) {
      const carAnchorY = this.carPosition.y + 0.65;
      const dist = THREE.MathUtils.clamp(
        Math.hypot(
          this.currentPos.x - this.carPosition.x,
          this.currentPos.y - carAnchorY,
          this.currentPos.z - this.carPosition.z
        ),
        MIN_FOCUS_DISTANCE_M,
        MAX_FOCUS_DISTANCE_M
      );
      if (Math.abs(dist - this.settings.focusDistanceM) > 0.03) {
        this.settings = {
          ...this.settings,
          focusDistanceM: Number(dist.toFixed(2)),
        };
      }
    }
  }

  /**
   * Click-to-Focus Raycaster: casts a ray from pointer coordinates into raycastTargets,
   * computes exact camera-to-hit distance in meters (clamped 0.8..250m), disables autoFocus,
   * and updates focusDistanceM cleanly.
   */
  public pickFocusDistance(
    clientX: number,
    clientY: number,
    camera: THREE.Camera = this.camera,
    raycastTargets: THREE.Object3D[] = this.getRaycastTargets?.() ?? []
  ): number | null {
    if (raycastTargets.length === 0) return null;

    const rect = this.domElement.getBoundingClientRect();
    const width = Math.max(1, rect.width);
    const height = Math.max(1, rect.height);

    this.tmpNdc.set(
      ((clientX - rect.left) / width) * 2 - 1,
      -((clientY - rect.top) / height) * 2 + 1
    );

    camera.updateMatrixWorld();
    this.raycaster.setFromCamera(this.tmpNdc, camera);

    const hits = this.raycaster.intersectObjects(raycastTargets, true);
    const validHit = hits.find((h) => h.object.visible && h.distance >= 0.35);
    if (!validHit) return null;

    const clampedDist = Number(
      THREE.MathUtils.clamp(
        validHit.distance,
        MIN_FOCUS_DISTANCE_M,
        MAX_FOCUS_DISTANCE_M
      ).toFixed(2)
    );

    this.settings = {
      ...this.settings,
      autoFocus: false,
      focusDistanceM: clampedDist,
    };
    this.onSettingsChange?.({ ...this.settings });
    return clampedDist;
  }

  public getSmoothedSteerDeg(): number {
    return this.smoothedSteerDeg;
  }

  public getSmoothedSteerRad(): number {
    return THREE.MathUtils.degToRad(this.smoothedSteerDeg);
  }

  public getShutterBlurFactor(): number {
    return computeShutterBlurFactor(this.settings.shutterSpeedRecip);
  }

  public getCarPoseState(timeSeconds = this.elapsedPhotoSec): PhotoCarPoseState {
    const hazardBlinkOn =
      this.settings.hazardsOn && Math.sin(timeSeconds * Math.PI * 2 * 1.45) > 0;
    return {
      steerAngleDeg: this.smoothedSteerDeg,
      steerAngleRad: this.getSmoothedSteerRad(),
      headlightsOn: this.settings.headlightsOn,
      hazardsOn: this.settings.hazardsOn,
      hazardBlinkOn,
      shutterBlurFactor: this.getShutterBlurFactor(),
    };
  }

  public onOriginShift(shift: THREE.Vector3): void {
    this.carPosition.sub(shift);
    this.currentPos.sub(shift);
    this.currentLook.sub(shift);
    this.tmpDesiredPos.sub(shift);
    this.tmpDesiredLook.sub(shift);
    this.camera.position.sub(shift);
  }

  public dispose(): void {
    if (this.disposed) return;
    this.disposed = true;
    this.active = false;
    this.pressedKeys.clear();
    this.domElement.removeEventListener('pointerdown', this.handlePointerDown);
    window.removeEventListener('pointermove', this.handlePointerMove);
    window.removeEventListener('pointerup', this.handlePointerUp);
    window.removeEventListener('pointercancel', this.handlePointerUp);
    this.domElement.removeEventListener('wheel', this.handleWheel);
    window.removeEventListener('keydown', this.handleKeyDown);
    window.removeEventListener('keyup', this.handleKeyUp);
    window.removeEventListener('blur', this.handleBlur);
  }
}
