import * as THREE from 'three';
import {
  CANNON_DEMO_REFERENCE_PARAMS,
  type VehicleTelemetry,
} from '../../physics/CannonPhysicsContract';
import type { CameraMode, SurfaceType } from '../../types/sim';
import type { CameraRig, CameraTargetState } from '../CameraRig';
import { WorldEnvironmentState } from '../../world/WorldEnvironmentState';
import {
  getRoadSignedDistance,
  getTerrainHeight,
  type RoadProximity,
  type TerrainSample,
  type WorldRoadSample,
} from '../../world/WorldQuery';

export type ChaseCameraMode = CameraMode | 'orbit';

export interface ChaseCameraOptions {
  camera?: THREE.PerspectiveCamera;
  aspect?: number;
  domElement?: HTMLElement | null;
  cameraRig?: CameraRig | null;
  initialMode?: ChaseCameraMode;
  cockpitAnchorLocal?: THREE.Vector3;
  hoodAnchorLocal?: THREE.Vector3;
  getSurfaceHeightAt?: (localX: number, localZ: number) => number;
  followDistanceM?: number;
  followHeightM?: number;
  lerpRate?: number;
}

export interface ChaseCameraUpdateInput {
  telemetry: VehicleTelemetry;
  cockpitAnchorLocal?: THREE.Vector3;
  hoodAnchorLocal?: THREE.Vector3;
  steerInput?: number;
  surface?: SurfaceType;
}

const DEFAULT_COCKPIT_ANCHOR = new THREE.Vector3(-0.25, 0.635, -0.15);
const DEFAULT_HOOD_ANCHOR = new THREE.Vector3(0, 0.56, -1.15);
const MIN_SURFACE_CLEARANCE_M = 0.48;
const TRANSITION_DURATION_S = 0.2;

function smoothstepRange(edge0: number, edge1: number, x: number): number {
  const t = THREE.MathUtils.clamp((x - edge0) / Math.max(1e-5, edge1 - edge0), 0, 1);
  return t * t * (3 - 2 * t);
}

function createEmptyRoadSample(): WorldRoadSample {
  return {
    absZ: 0,
    splineS: 0,
    pos: new THREE.Vector3(),
    tangent: new THREE.Vector3(0, 0, -1),
    right: new THREE.Vector3(1, 0, 0),
    normal: new THREE.Vector3(0, 1, 0),
    bankAngleRad: 0,
    asphaltWidth: 14.0,
    halfAsphaltWidth: 7.0,
    shoulderWidth: 2.2,
    vergeWidth: 1.8,
    isBridge: false,
    isTunnel: false,
    bridgeGorgeDepth: 0,
    tunnelBlend: 0,
  };
}

function createEmptyRoadProximity(roadSample: WorldRoadSample): RoadProximity {
  return {
    signedLateral: 0,
    absLateral: 0,
    outsideAsphaltDist: 0,
    outsidePavementDist: 0,
    roadY: 0,
    bankAngleRad: 0,
    closestZ: 0,
    roadSample,
  };
}

function createEmptyTerrainSample(): TerrainSample {
  return {
    height: 0,
    normal: new THREE.Vector3(0, 1, 0),
    slope: 0,
    moisture: 0.5,
    onRoad: false,
    outsideAsphaltDist: 100,
    roadY: 0,
    isBridge: false,
    isTunnel: false,
  };
}

function isVehicleTelemetry(value: unknown): value is VehicleTelemetry {
  return (
    typeof value === 'object' &&
    value !== null &&
    'wheelWorldTransforms' in value &&
    'speedMps' in value
  );
}

function isChaseUpdateInput(value: unknown): value is ChaseCameraUpdateInput {
  return (
    typeof value === 'object' &&
    value !== null &&
    'telemetry' in value
  );
}

/**
 * Eased target-point Chase Camera ported from cconsta1/threejs_car_demo (`1 - Math.exp(-21 * dt)`),
 * adapted for APEX INFINITE supercar scaling with drift-angle visibility, WorldQuery ground clamping,
 * speed/nitro FOV surge, seamless multi-mode transitions, Floating-Origin rebasing, and Photo Mode detachment.
 */
export class ChaseCameraController {
  public readonly camera: THREE.PerspectiveCamera;
  private readonly wrappedRig: CameraRig | null;
  private readonly getSurfaceHeightAt?: (localX: number, localZ: number) => number;

  private activeMode: ChaseCameraMode;
  private prevNonPhotoMode: ChaseCameraMode = 'chase';
  private photoModeDetached = false;
  private initialized = false;

  // Tuned cconsta1/threejs_car_demo chase parameters
  private readonly baseFollowDistanceM: number;
  private readonly baseFollowHeightM: number;
  private readonly lerpRate: number;

  // Default cockpit/hood local mounts (overridable per update from SupercarVisuals)
  private readonly defaultCockpitAnchor = DEFAULT_COCKPIT_ANCHOR.clone();
  private readonly defaultHoodAnchor = DEFAULT_HOOD_ANCHOR.clone();

  // Eased world-space & state smoothing variables
  private readonly currentPos = new THREE.Vector3(
    CANNON_DEMO_REFERENCE_PARAMS.demoChasePivotLocal[0],
    CANNON_DEMO_REFERENCE_PARAMS.demoChasePivotLocal[1],
    CANNON_DEMO_REFERENCE_PARAMS.demoChasePivotLocal[2]
  );
  private readonly currentLook = new THREE.Vector3(0, 0.85, -10);
  private smoothedYawDrift = 0;
  private smoothedGLong = 0;
  private prevSpeedMs = 0;
  private transitionTimeS = TRANSITION_DURATION_S;
  private readonly transitionFromLocalPos = new THREE.Vector3();
  private readonly transitionFromLocalLook = new THREE.Vector3();
  private readonly lastCarPos = new THREE.Vector3();
  private readonly lastCarForward = new THREE.Vector3(0, 0, -1);
  private wasCockpitOrHood = false;

  // Orbit mode state
  private orbitYaw = 0.55;
  private orbitPitch = 0.22;
  private orbitDistance = 6.0;
  private isDragging = false;
  private lastPointerX = 0;
  private lastPointerY = 0;
  private orbitCleanup: (() => void) | null = null;

  // Pre-allocated zero-allocation scratch state
  private readonly tmpForward = new THREE.Vector3();
  private readonly tmpUp = new THREE.Vector3();
  private readonly tmpRight = new THREE.Vector3();
  private readonly tmpFollowDir = new THREE.Vector3();
  private readonly tmpLookDir = new THREE.Vector3();
  private readonly tmpDesiredPos = new THREE.Vector3();
  private readonly tmpDesiredLook = new THREE.Vector3();
  private readonly tmpDesiredUp = new THREE.Vector3(0, 1, 0);
  private readonly tmpEye = new THREE.Vector3();
  private readonly tmpBlendLook = new THREE.Vector3();
  private readonly tmpInvQuat = new THREE.Quaternion();
  private readonly tmpWorldUp = new THREE.Vector3(0, 1, 0);
  private readonly tmpRoadSample = createEmptyRoadSample();
  private readonly tmpRoadProx: RoadProximity;
  private readonly tmpTerrainSample = createEmptyTerrainSample();

  constructor(options: ChaseCameraOptions = {}) {
    this.wrappedRig = options.cameraRig ?? null;
    this.camera =
      options.camera ??
      this.wrappedRig?.camera ??
      new THREE.PerspectiveCamera(58, options.aspect ?? 16 / 9, 0.15, 16000);
    this.getSurfaceHeightAt = options.getSurfaceHeightAt;

    this.baseFollowDistanceM = THREE.MathUtils.clamp(
      options.followDistanceM ?? 5.9,
      5.6,
      6.4
    );
    this.baseFollowHeightM = THREE.MathUtils.clamp(
      options.followHeightM ?? 1.88,
      1.75,
      2.0
    );
    this.lerpRate = options.lerpRate ?? CANNON_DEMO_REFERENCE_PARAMS.demoChaseLerpRate;

    if (options.cockpitAnchorLocal) {
      this.defaultCockpitAnchor.copy(options.cockpitAnchorLocal);
    }
    if (options.hoodAnchorLocal) {
      this.defaultHoodAnchor.copy(options.hoodAnchorLocal);
    }

    this.activeMode = options.initialMode ?? this.wrappedRig?.mode ?? 'chase';
    if (this.activeMode !== 'photo') {
      this.prevNonPhotoMode = this.activeMode;
    }

    this.tmpRoadProx = createEmptyRoadProximity(this.tmpRoadSample);

    if (options.domElement) {
      this.bindOrbitControls(options.domElement);
    }
  }

  public get mode(): ChaseCameraMode {
    return this.activeMode;
  }

  public set mode(next: ChaseCameraMode) {
    this.setMode(next);
  }

  public getCameraModeForTelemetry(): CameraMode {
    return this.activeMode === 'orbit' ? 'photo' : this.activeMode;
  }

  private bindOrbitControls(domElement: HTMLElement): void {
    const isOrbitActive = () =>
      !this.photoModeDetached &&
      (this.activeMode === 'orbit' || this.activeMode === 'photo');

    const onDown = (e: PointerEvent) => {
      if (!isOrbitActive() || e.button !== 0) return;
      this.isDragging = true;
      this.lastPointerX = e.clientX;
      this.lastPointerY = e.clientY;
    };
    const onMove = (e: PointerEvent) => {
      if (!this.isDragging || !isOrbitActive()) return;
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
      if (!isOrbitActive()) return;
      this.orbitDistance = THREE.MathUtils.clamp(
        this.orbitDistance + e.deltaY * 0.004,
        2.8,
        16.0
      );
    };

    domElement.addEventListener('pointerdown', onDown);
    window.addEventListener('pointermove', onMove);
    window.addEventListener('pointerup', onUp);
    domElement.addEventListener('wheel', onWheel, { passive: true });

    this.orbitCleanup = () => {
      domElement.removeEventListener('pointerdown', onDown);
      window.removeEventListener('pointermove', onMove);
      window.removeEventListener('pointerup', onUp);
      domElement.removeEventListener('wheel', onWheel);
    };
  }

  public setMode(next: ChaseCameraMode, immediate = false): ChaseCameraMode {
    if (next === this.activeMode && !immediate) {
      return this.activeMode;
    }

    const prevMode = this.activeMode;
    this.activeMode = next;
    if (next !== 'photo') {
      this.prevNonPhotoMode = next;
    }

    if (this.wrappedRig) {
      this.wrappedRig.mode = next === 'orbit' ? 'photo' : next;
    }

    if (immediate) {
      this.transitionTimeS = TRANSITION_DURATION_S;
    } else {
      this.transitionTimeS = 0;
      this.wasCockpitOrHood = prevMode === 'cockpit' || prevMode === 'hood';

      if (next === 'orbit' || next === 'photo') {
        // Seed orbit angles from current camera offset around car for zero visual jump
        if (this.initialized) {
          const dx = this.currentPos.x - this.lastCarPos.x;
          const dy = this.currentPos.y - this.lastCarPos.y - 0.7;
          const dz = this.currentPos.z - this.lastCarPos.z;
          const horizLen = Math.hypot(dx, dz);
          const totalLen = Math.hypot(horizLen, dy);
          if (totalLen > 1.2) {
            const carYaw = Math.atan2(-this.lastCarForward.x, -this.lastCarForward.z);
            const camAngle = Math.atan2(dx, dz);
            this.orbitYaw = camAngle - carYaw;
            this.orbitPitch = THREE.MathUtils.clamp(
              Math.atan2(dy, Math.max(0.2, horizLen)),
              -0.02,
              1.2
            );
            this.orbitDistance = THREE.MathUtils.clamp(totalLen, 3.0, 14.0);
          } else {
            this.orbitYaw = 0.55;
            this.orbitPitch = 0.22;
            this.orbitDistance = this.baseFollowDistanceM;
          }
        }
      }
    }

    return this.activeMode;
  }

  public cycleDriveCamera(includeOrbit = false): ChaseCameraMode {
    const order: readonly ChaseCameraMode[] = includeOrbit
      ? ['chase', 'hood', 'cockpit', 'orbit']
      : ['chase', 'hood', 'cockpit'];
    const base =
      this.activeMode === 'photo' ? this.prevNonPhotoMode : this.activeMode;
    const idx = order.indexOf(base);
    const next = order[(idx >= 0 ? idx + 1 : 0) % order.length];
    return this.setMode(next);
  }

  public setPhotoModeDetached(detached: boolean): void {
    this.photoModeDetached = detached;
    if (detached) {
      this.isDragging = false;
    } else {
      // Seed chase position cleanly from current Photo Mode camera for seamless resume
      this.currentPos.copy(this.camera.position);
      this.transitionTimeS = 0;
    }
    this.wrappedRig?.setExternalPhotoControl(detached);
  }

  public setExternalPhotoControl(enabled: boolean): void {
    this.setPhotoModeDetached(enabled);
  }

  public isPhotoModeDetached(): boolean {
    return this.photoModeDetached;
  }

  public togglePhotoMode(): boolean {
    if (this.activeMode === 'photo') {
      this.setMode(this.prevNonPhotoMode);
      return false;
    }
    this.prevNonPhotoMode =
      this.activeMode === 'orbit' ? 'chase' : this.activeMode;
    this.setMode('photo');
    this.orbitYaw = 0.55;
    this.orbitPitch = 0.22;
    this.orbitDistance = 6.2;
    return true;
  }

  public onOriginShift(shift: THREE.Vector3): void {
    const cameraAlreadyShifted =
      this.camera.position.distanceToSquared(this.currentPos) > 1e-4;

    this.currentPos.sub(shift);
    this.currentLook.sub(shift);
    this.tmpDesiredPos.sub(shift);
    this.tmpDesiredLook.sub(shift);
    this.lastCarPos.sub(shift);

    if (!this.photoModeDetached && !cameraAlreadyShifted) {
      if (this.wrappedRig) {
        this.wrappedRig.onOriginShift(shift);
      } else {
        this.camera.position.sub(shift);
      }
    }
  }

  public snapToTelemetry(
    telemetry: VehicleTelemetry,
    anchors?: {
      cockpitAnchorLocal?: THREE.Vector3;
      hoodAnchorLocal?: THREE.Vector3;
    }
  ): void {
    if (anchors?.cockpitAnchorLocal) {
      this.defaultCockpitAnchor.copy(anchors.cockpitAnchorLocal);
    }
    if (anchors?.hoodAnchorLocal) {
      this.defaultHoodAnchor.copy(anchors.hoodAnchorLocal);
    }

    this.tmpForward.set(0, 0, -1).applyQuaternion(telemetry.quaternion).normalize();
    this.tmpUp.set(0, 1, 0).applyQuaternion(telemetry.quaternion).normalize();

    this.currentPos
      .copy(telemetry.position)
      .addScaledVector(this.tmpForward, -this.baseFollowDistanceM)
      .addScaledVector(this.tmpUp, this.baseFollowHeightM);

    const minFloorY = this.sampleLocalFloorY(this.currentPos.x, this.currentPos.z) + MIN_SURFACE_CLEARANCE_M;
    if (this.currentPos.y < minFloorY) {
      this.currentPos.y = minFloorY;
    }

    this.currentLook
      .copy(telemetry.position)
      .addScaledVector(this.tmpForward, 10.5);
    this.currentLook.y += 0.9;

    this.smoothedYawDrift = 0;
    this.smoothedGLong = telemetry.gLong;
    this.prevSpeedMs = telemetry.speedMps;
    this.transitionTimeS = TRANSITION_DURATION_S;
    this.lastCarPos.copy(telemetry.position);
    this.lastCarForward.copy(this.tmpForward);
    this.initialized = true;

    this.camera.position.copy(this.currentPos);
    this.camera.up.set(0, 1, 0);
    this.camera.lookAt(this.currentLook);
  }

  public snapToTarget(target: CameraTargetState): void {
    this.defaultCockpitAnchor.copy(target.cockpitAnchorLocal);
    this.defaultHoodAnchor.copy(target.hoodAnchorLocal);
    this.tmpForward.set(0, 0, -1).applyQuaternion(target.quaternion).normalize();
    this.tmpUp.set(0, 1, 0).applyQuaternion(target.quaternion).normalize();

    this.currentPos
      .copy(target.position)
      .addScaledVector(this.tmpForward, -this.baseFollowDistanceM)
      .addScaledVector(this.tmpUp, this.baseFollowHeightM);
    const minFloorY = this.sampleLocalFloorY(this.currentPos.x, this.currentPos.z) + MIN_SURFACE_CLEARANCE_M;
    if (this.currentPos.y < minFloorY) {
      this.currentPos.y = minFloorY;
    }

    this.currentLook.copy(target.position).addScaledVector(this.tmpForward, 10.5);
    this.currentLook.y += 0.9;

    this.smoothedYawDrift = 0;
    this.smoothedGLong = target.gLong ?? 0;
    this.prevSpeedMs = target.speedMs;
    this.transitionTimeS = TRANSITION_DURATION_S;
    this.lastCarPos.copy(target.position);
    this.lastCarForward.copy(this.tmpForward);
    this.initialized = true;

    this.camera.position.copy(this.currentPos);
    this.camera.up.set(0, 1, 0);
    this.camera.lookAt(this.currentLook);
  }

  public setAspect(aspect: number): void {
    this.camera.aspect = aspect;
    this.camera.updateProjectionMatrix();
  }

  private sampleLocalFloorY(localX: number, localZ: number): number {
    if (this.getSurfaceHeightAt) {
      return this.getSurfaceHeightAt(localX, localZ);
    }
    const worldOff = WorldEnvironmentState.uniforms.uWorldOffset.value;
    const absX = localX + worldOff.x;
    const absZ = localZ + worldOff.z;
    const prox = getRoadSignedDistance(absX, absZ, this.tmpRoadProx);
    const terrain = getTerrainHeight(absX, absZ, this.tmpTerrainSample);
    const absSurfaceY =
      prox.outsideAsphaltDist <= 1.2
        ? Math.max(terrain.height, prox.roadY)
        : terrain.height;
    return absSurfaceY - worldOff.y;
  }

  public update(
    dt: number,
    input: ChaseCameraUpdateInput | VehicleTelemetry | CameraTargetState,
    timeSeconds = 0
  ): void {
    if (this.photoModeDetached) return;

    if (isVehicleTelemetry(input)) {
      this.updateCore(
        dt,
        input.position,
        input.quaternion,
        input.speedMps,
        input.forwardSpeedMs,
        input.driftAngleDeg,
        input.steerAngle / CANNON_DEMO_REFERENCE_PARAMS.supercarMaxSteerRad,
        input.nitrousActive,
        input.rpm / Math.max(1, input.maxRpm),
        input.gLong,
        input.primarySurface,
        this.defaultCockpitAnchor,
        this.defaultHoodAnchor,
        timeSeconds
      );
      return;
    }

    if (isChaseUpdateInput(input)) {
      const t = input.telemetry;
      const steerNorm =
        input.steerInput !== undefined
          ? input.steerInput
          : t.steerAngle / CANNON_DEMO_REFERENCE_PARAMS.supercarMaxSteerRad;
      this.updateCore(
        dt,
        t.position,
        t.quaternion,
        t.speedMps,
        t.forwardSpeedMs,
        t.driftAngleDeg,
        steerNorm,
        t.nitrousActive,
        t.rpm / Math.max(1, t.maxRpm),
        t.gLong,
        input.surface ?? t.primarySurface,
        input.cockpitAnchorLocal ?? this.defaultCockpitAnchor,
        input.hoodAnchorLocal ?? this.defaultHoodAnchor,
        timeSeconds
      );
      return;
    }

    this.updateFromCameraTarget(dt, input, timeSeconds);
  }

  public updateFromCameraTarget(
    dt: number,
    target: CameraTargetState,
    timeSeconds: number
  ): void {
    if (this.photoModeDetached) return;
    this.updateCore(
      dt,
      target.position,
      target.quaternion,
      target.speedMs,
      target.speedMs,
      target.driftAngleDeg,
      target.steering,
      target.nitrousActive,
      target.rpmNorm,
      target.gLong,
      target.surface ?? 'dry_asphalt',
      target.cockpitAnchorLocal,
      target.hoodAnchorLocal,
      timeSeconds
    );
  }

  private updateCore(
    dt: number,
    carPos: THREE.Vector3,
    carQuat: THREE.Quaternion,
    speedMs: number,
    forwardSpeedMs: number,
    driftAngleDeg: number,
    steerInput: number,
    nitrousActive: boolean,
    rpmNorm: number,
    gLongOpt: number | undefined,
    surface: SurfaceType,
    cockpitAnchorLocal: THREE.Vector3,
    hoodAnchorLocal: THREE.Vector3,
    timeSeconds: number
  ): void {
    const safeDt = THREE.MathUtils.clamp(dt, 0.0005, 0.05);

    this.tmpForward.set(0, 0, -1).applyQuaternion(carQuat).normalize();
    this.tmpUp.set(0, 1, 0).applyQuaternion(carQuat).normalize();
    this.tmpRight.set(1, 0, 0).applyQuaternion(carQuat).normalize();
    this.lastCarPos.copy(carPos);
    this.lastCarForward.copy(this.tmpForward);

    if (!this.initialized) {
      this.currentPos
        .copy(carPos)
        .addScaledVector(this.tmpForward, -this.baseFollowDistanceM)
        .addScaledVector(this.tmpUp, this.baseFollowHeightM);
      this.currentLook.copy(carPos).addScaledVector(this.tmpForward, 10.5);
      this.currentLook.y += 0.9;
      this.prevSpeedMs = speedMs;
      this.smoothedGLong = gLongOpt ?? 0;
      this.initialized = true;
    }

    const speedKmh = speedMs * 3.6;
    const speedNorm = THREE.MathUtils.clamp(
      speedMs / CANNON_DEMO_REFERENCE_PARAMS.supercarMaxSpeedMs,
      0,
      1
    );
    const steerNorm = THREE.MathUtils.clamp(steerInput, -1, 1);

    const rawAccelG =
      gLongOpt !== undefined
        ? gLongOpt
        : (speedMs - this.prevSpeedMs) / (safeDt * 9.81);
    this.prevSpeedMs = speedMs;
    this.smoothedGLong = THREE.MathUtils.lerp(
      this.smoothedGLong,
      THREE.MathUtils.clamp(rawAccelG, -2.5, 2.5),
      1 - Math.exp(-7.5 * safeDt)
    );

    // Subtle road-surface micro-vibration
    let surfShakeX = 0;
    let surfShakeY = 0;
    if (surface === 'rumble_strip' && speedKmh > 10) {
      const rumbleScale = THREE.MathUtils.clamp(speedKmh / 100, 0.15, 1.0);
      surfShakeY = Math.sin(timeSeconds * 64.0) * 0.022 * rumbleScale;
      surfShakeX = Math.cos(timeSeconds * 38.0) * 0.01 * rumbleScale;
    } else if (surface === 'offroad' && speedKmh > 8) {
      const offScale = THREE.MathUtils.clamp(speedKmh / 85, 0.2, 1.0);
      surfShakeY =
        (Math.sin(timeSeconds * 25.0) * 0.65 + Math.cos(timeSeconds * 51.0) * 0.35) *
        0.042 *
        offScale;
      surfShakeX = Math.sin(timeSeconds * 31.0) * 0.022 * offScale;
    }

    // Track mode transition progress & capture starting local offset on frame 0 of a mount transition
    const isEnteringMount =
      (this.activeMode === 'cockpit' || this.activeMode === 'hood') &&
      this.transitionTimeS === 0;
    if (isEnteringMount) {
      this.tmpInvQuat.copy(carQuat).invert();
      this.transitionFromLocalPos
        .copy(this.currentPos)
        .sub(carPos)
        .applyQuaternion(this.tmpInvQuat);
      this.transitionFromLocalLook
        .copy(this.currentLook)
        .sub(carPos)
        .applyQuaternion(this.tmpInvQuat);
    }

    this.transitionTimeS = Math.min(TRANSITION_DURATION_S, this.transitionTimeS + safeDt);
    const transT = smoothstepRange(0, TRANSITION_DURATION_S, this.transitionTimeS);

    // 1. Orbit / Non-detached Photo Orbit Mode
    if (this.activeMode === 'orbit' || this.activeMode === 'photo') {
      const horiz = Math.cos(this.orbitPitch) * this.orbitDistance;
      const vert = Math.sin(this.orbitPitch) * this.orbitDistance + 0.7;
      const carYaw = Math.atan2(-this.tmpForward.x, -this.tmpForward.z);
      const worldAngle = carYaw + this.orbitYaw;

      this.tmpDesiredPos.set(
        carPos.x + Math.sin(worldAngle) * horiz,
        carPos.y + vert,
        carPos.z + Math.cos(worldAngle) * horiz
      );
      const minOrbitFloor =
        this.sampleLocalFloorY(this.tmpDesiredPos.x, this.tmpDesiredPos.z) +
        MIN_SURFACE_CLEARANCE_M;
      if (this.tmpDesiredPos.y < minOrbitFloor) {
        this.tmpDesiredPos.y = minOrbitFloor;
      }

      const orbitAlpha = 1 - Math.exp(-14 * safeDt);
      this.currentPos.lerp(this.tmpDesiredPos, orbitAlpha);

      this.tmpDesiredLook.copy(carPos);
      this.tmpDesiredLook.y += 0.65;
      this.currentLook.lerp(this.tmpDesiredLook, orbitAlpha);

      this.camera.position.copy(this.currentPos);
      this.camera.up.set(0, 1, 0);
      this.camera.lookAt(this.currentLook);

      const fovAlpha = 1 - Math.exp(-9 * safeDt);
      const nextFov = THREE.MathUtils.lerp(this.camera.fov, 46, fovAlpha);
      if (Math.abs(nextFov - this.camera.fov) > 0.005) {
        this.camera.fov = nextFov;
        this.camera.updateProjectionMatrix();
      }
      return;
    }

    // 2. Cockpit Mode
    if (this.activeMode === 'cockpit') {
      if (transT < 1) {
        this.tmpEye.lerpVectors(this.transitionFromLocalPos, cockpitAnchorLocal, transT);
        this.tmpEye.applyQuaternion(carQuat).add(carPos);
      } else {
        this.tmpEye.copy(cockpitAnchorLocal).applyQuaternion(carQuat).add(carPos);
      }
      this.tmpEye.y += surfShakeY * 0.32;
      this.tmpEye.x += surfShakeX * 0.25;

      this.tmpDesiredLook
        .copy(this.tmpEye)
        .addScaledVector(this.tmpForward, 25)
        .addScaledVector(
          this.tmpRight,
          steerNorm * 1.35 - THREE.MathUtils.degToRad(THREE.MathUtils.clamp(driftAngleDeg, -45, 45)) * 4.5
        )
        .addScaledVector(this.tmpUp, -0.35);

      if (transT < 1) {
        this.tmpBlendLook.copy(this.transitionFromLocalLook).applyQuaternion(carQuat).add(carPos);
        this.tmpDesiredLook.lerpVectors(this.tmpBlendLook, this.tmpDesiredLook, transT);
      }

      this.currentPos.copy(this.tmpEye);
      this.currentLook.copy(this.tmpDesiredLook);

      this.camera.position.copy(this.currentPos);
      this.tmpDesiredUp.copy(this.tmpWorldUp).lerp(this.tmpUp, Math.max(0.25, transT)).normalize();
      this.camera.up.copy(this.tmpDesiredUp);
      this.camera.lookAt(this.currentLook);

      const accelFov = THREE.MathUtils.clamp(this.smoothedGLong * 1.8, -1.0, 2.8);
      const targetFov = 66 + speedNorm * 10 + accelFov + (nitrousActive ? 5.5 : 0);
      this.camera.fov = THREE.MathUtils.lerp(
        this.camera.fov,
        targetFov,
        1 - Math.exp(-8 * safeDt)
      );
      this.camera.updateProjectionMatrix();
      return;
    }

    // 3. Hood Mode
    if (this.activeMode === 'hood') {
      if (transT < 1) {
        this.tmpEye.lerpVectors(this.transitionFromLocalPos, hoodAnchorLocal, transT);
        this.tmpEye.applyQuaternion(carQuat).add(carPos);
      } else {
        this.tmpEye.copy(hoodAnchorLocal).applyQuaternion(carQuat).add(carPos);
      }
      const vibe = (speedNorm * 0.011 + rpmNorm * 0.005) * Math.sin(timeSeconds * 48);
      this.tmpEye.y += vibe + surfShakeY * 0.55;
      this.tmpEye.x += surfShakeX * 0.45;

      this.tmpDesiredLook
        .copy(this.tmpEye)
        .addScaledVector(this.tmpForward, 26)
        .addScaledVector(this.tmpUp, -0.2);

      if (transT < 1) {
        this.tmpBlendLook.copy(this.transitionFromLocalLook).applyQuaternion(carQuat).add(carPos);
        this.tmpDesiredLook.lerpVectors(this.tmpBlendLook, this.tmpDesiredLook, transT);
      }

      this.currentPos.copy(this.tmpEye);
      this.currentLook.copy(this.tmpDesiredLook);

      this.camera.position.copy(this.currentPos);
      this.tmpDesiredUp
        .copy(this.tmpWorldUp)
        .lerp(this.tmpUp, 0.55 * Math.max(0.35, transT))
        .normalize();
      this.camera.up.copy(this.tmpDesiredUp);
      this.camera.lookAt(this.currentLook);

      const accelFov = THREE.MathUtils.clamp(this.smoothedGLong * 2.2, -1.2, 3.4);
      const targetFov = 68 + speedNorm * 15 + accelFov + (nitrousActive ? 7.0 : 0);
      this.camera.fov = THREE.MathUtils.lerp(
        this.camera.fov,
        targetFov,
        1 - Math.exp(-10 * safeDt)
      );
      this.camera.updateProjectionMatrix();
      return;
    }

    // 4. Eased Target-Point Chase Mode (cconsta1/threejs_car_demo `1 - Math.exp(-21 * dt)` + supercar drift swing)
    const forwardDriftScale = smoothstepRange(3.5, 12.0, forwardSpeedMs);
    const driftRad =
      THREE.MathUtils.degToRad(THREE.MathUtils.clamp(driftAngleDeg, -55, 55)) *
      forwardDriftScale;
    const desiredYawLag = driftRad * 0.44 - steerNorm * 0.035;
    this.smoothedYawDrift = THREE.MathUtils.lerp(
      this.smoothedYawDrift,
      desiredYawLag,
      1 - Math.exp(-6.2 * safeDt)
    );

    this.tmpFollowDir
      .copy(this.tmpForward)
      .applyAxisAngle(this.tmpWorldUp, -this.smoothedYawDrift);
    this.tmpFollowDir.y = THREE.MathUtils.clamp(this.tmpFollowDir.y * 0.35, -0.25, 0.25);
    this.tmpFollowDir.normalize();

    const accelPull =
      THREE.MathUtils.clamp(this.smoothedGLong * 0.28, -0.18, 0.36) +
      (nitrousActive ? 0.35 : 0);
    const followDist = THREE.MathUtils.clamp(
      this.baseFollowDistanceM + speedNorm * 0.36 + accelPull,
      5.6,
      6.45
    );
    const followHeight = THREE.MathUtils.clamp(
      this.baseFollowHeightM -
        speedNorm * 0.12 -
        THREE.MathUtils.clamp(this.smoothedGLong * 0.03, -0.04, 0.05),
      1.75,
      2.0
    );

    // Subtle lateral chase swing preserving drift angle visibility
    const apexSwing = -Math.sin(this.smoothedYawDrift) * 0.68;

    this.tmpDesiredPos
      .copy(carPos)
      .addScaledVector(this.tmpFollowDir, -followDist)
      .addScaledVector(this.tmpRight, apexSwing);
    this.tmpDesiredPos.y += followHeight;

    const speedShakeAmp =
      speedNorm * speedNorm * 0.022 + (nitrousActive ? 0.018 : 0);
    this.tmpDesiredPos.x += Math.sin(timeSeconds * 43.7) * speedShakeAmp + surfShakeX;
    this.tmpDesiredPos.y +=
      Math.cos(timeSeconds * 57.1) * speedShakeAmp * 0.7 + surfShakeY;

    // Floor height clamp above WorldQuery road/terrain surface on desired anchor
    const desiredFloorY =
      this.sampleLocalFloorY(this.tmpDesiredPos.x, this.tmpDesiredPos.z) +
      MIN_SURFACE_CLEARANCE_M;
    if (this.tmpDesiredPos.y < desiredFloorY) {
      this.tmpDesiredPos.y = desiredFloorY;
    }

    // Frame-rate-independent exponential smoothing (`1 - Math.exp(-21 * dt)`), eased softly when pulling out of cockpit/hood
    const effectiveRate =
      this.wasCockpitOrHood && transT < 1
        ? THREE.MathUtils.lerp(10.5, this.lerpRate, transT)
        : this.lerpRate;
    const posAlpha = 1 - Math.exp(-effectiveRate * safeDt);
    this.currentPos.lerp(this.tmpDesiredPos, posAlpha);

    // Floor height clamp on smoothed camera position so camera never clips underground
    const currentFloorY =
      this.sampleLocalFloorY(this.currentPos.x, this.currentPos.z) +
      MIN_SURFACE_CLEARANCE_M;
    if (this.currentPos.y < currentFloorY) {
      this.currentPos.y = currentFloorY;
    }

    // Look target slightly ahead of car, leaning smoothly into drifts
    const lookYaw = this.smoothedYawDrift * 0.68 - steerNorm * 0.055;
    this.tmpLookDir
      .copy(this.tmpForward)
      .applyAxisAngle(this.tmpWorldUp, -lookYaw)
      .normalize();
    this.tmpDesiredLook.copy(carPos).addScaledVector(this.tmpLookDir, 10.5);
    this.tmpDesiredLook.y += 0.9 + surfShakeY * 0.35;

    const lookAlpha = 1 - Math.exp(-this.lerpRate * safeDt);
    this.currentLook.lerp(this.tmpDesiredLook, lookAlpha);

    this.camera.position.copy(this.currentPos);
    this.camera.up.set(0, 1, 0);
    this.camera.lookAt(this.currentLook);

    // Subtle speed / acceleration / nitrous FOV boost
    const accelFov = THREE.MathUtils.clamp(this.smoothedGLong * 2.2, -1.2, 3.2);
    const targetFov = 56 + speedNorm * 16.5 + accelFov + (nitrousActive ? 7.5 : 0);
    const fovAlpha = 1 - Math.exp(-8 * safeDt);
    this.camera.fov = THREE.MathUtils.lerp(this.camera.fov, targetFov, fovAlpha);
    this.camera.updateProjectionMatrix();
  }

  public dispose(): void {
    this.orbitCleanup?.();
    this.orbitCleanup = null;
  }
}
