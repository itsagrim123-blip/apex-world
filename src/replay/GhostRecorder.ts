import * as THREE from 'three';
import { RoadSpline, type RoadSample } from '../world/RoadSpline';

export const PB_GHOST_STORAGE_KEY = 'apex_infinite_pb_ghost_v1';
const RECORD_INTERVAL_SEC = 0.05; // 20Hz sampling
const GHOST_WHEEL_RADIUS = 0.35;

export interface GhostSample {
  splineS: number;
  lateralOffset: number;
  yaw: number;
  pitch: number;
  roll: number;
  steerAngle: number;
  speedMs: number;
  elapsedSec: number;
}

export interface StoredGhostRun {
  version: number;
  bestTimeSec: number;
  startS: number;
  totalCheckpoints: number;
  savedAt: number;
  frames: GhostSample[];
}

export interface GhostRecordFrameInput {
  splineS: number;
  lateralOffset: number;
  yaw: number;
  pitch: number;
  roll: number;
  steerAngle: number;
  speedMs: number;
  elapsedSec: number;
}

export interface GhostUpdateResult {
  ghostActive: boolean;
  ghostDeltaSec: number | null;
  ghostSplineS: number | null;
}

function wrapAngleRad(angle: number): number {
  let a = angle;
  while (a > Math.PI) a -= Math.PI * 2;
  while (a < -Math.PI) a += Math.PI * 2;
  return a;
}

function buildGhostBodyGeometry(): THREE.BufferGeometry {
  const shape = new THREE.Shape();
  shape.moveTo(-2.18, 0.24);
  shape.lineTo(-2.16, 0.72);
  shape.lineTo(-1.45, 0.84);
  shape.lineTo(-0.62, 0.90);
  shape.lineTo(-0.18, 1.08);
  shape.lineTo(0.42, 1.09);
  shape.lineTo(1.06, 0.74);
  shape.lineTo(1.88, 0.56);
  shape.lineTo(2.22, 0.33);
  shape.lineTo(2.18, 0.16);
  shape.lineTo(-2.08, 0.16);
  shape.closePath();

  const geo = new THREE.ExtrudeGeometry(shape, {
    depth: 1.82,
    bevelEnabled: true,
    bevelThickness: 0.09,
    bevelSize: 0.07,
    bevelSegments: 2,
  });
  geo.translate(0, 0, -0.91);
  geo.rotateY(-Math.PI / 2);
  geo.computeVertexNormals();
  return geo;
}

function buildGhostCanopyGeometry(): THREE.BufferGeometry {
  const shape = new THREE.Shape();
  shape.moveTo(-0.78, 0.78);
  shape.lineTo(-0.34, 1.11);
  shape.lineTo(0.38, 1.12);
  shape.lineTo(0.98, 0.74);
  shape.lineTo(0.92, 0.68);
  shape.lineTo(-0.74, 0.68);
  shape.closePath();

  const geo = new THREE.ExtrudeGeometry(shape, {
    depth: 1.24,
    bevelEnabled: true,
    bevelThickness: 0.05,
    bevelSize: 0.04,
    bevelSegments: 2,
  });
  geo.translate(0, 0, -0.62);
  geo.rotateY(-Math.PI / 2);
  geo.computeVertexNormals();
  return geo;
}

function createGhostFresnelMaterial(): THREE.ShaderMaterial {
  return new THREE.ShaderMaterial({
    transparent: true,
    depthWrite: false,
    blending: THREE.AdditiveBlending,
    side: THREE.FrontSide,
    uniforms: {
      uTime: { value: 0 },
      uAlphaScale: { value: 1.0 },
      uColorCore: { value: new THREE.Color('#0891b2') },
      uColorEdge: { value: new THREE.Color('#67e8f9') },
    },
    vertexShader: /* glsl */ `
      varying vec3 vNormalView;
      varying vec3 vViewPos;
      varying vec3 vLocalPos;
      void main() {
        vLocalPos = position;
        vec4 mvPos = modelViewMatrix * vec4(position, 1.0);
        vViewPos = -mvPos.xyz;
        vNormalView = normalize(normalMatrix * normal);
        gl_Position = projectionMatrix * mvPos;
      }
    `,
    fragmentShader: /* glsl */ `
      varying vec3 vNormalView;
      varying vec3 vViewPos;
      varying vec3 vLocalPos;
      uniform float uTime;
      uniform float uAlphaScale;
      uniform vec3 uColorCore;
      uniform vec3 uColorEdge;
      void main() {
        vec3 n = normalize(vNormalView);
        vec3 v = normalize(vViewPos);
        float ndotv = clamp(abs(dot(n, v)), 0.0, 1.0);
        float fresnel = pow(1.0 - ndotv, 2.1);
        float scan = 0.85 + 0.15 * sin(vLocalPos.y * 44.0 + vLocalPos.z * 7.0 - uTime * 7.5);
        vec3 col = mix(uColorCore, uColorEdge, fresnel) * (1.25 + fresnel * 1.45) * scan;
        float alpha = (0.08 + fresnel * 0.62) * scan * uAlphaScale;
        gl_FragColor = vec4(col, alpha);
      }
    `,
  });
}

/**
 * Records Time Attack player spline telemetry at 20Hz, persists PB ghost runs
 * in localStorage, renders an interpolated holographic cyan Fresnel/wireframe
 * ghost supercar along RoadSpline, and calculates live split deltas.
 */
export class GhostRecorder {
  public readonly container = new THREE.Group();
  private readonly parentScene: THREE.Scene | null;
  private readonly storageKey: string;

  private pbRun: StoredGhostRun | null = null;
  private recordingFrames: GhostSample[] = [];
  private recordRunStartS = 0;
  private lastRecordElapsed = -1;
  private ghostEnabled = true;

  // Holographic ghost mesh & disposables
  private readonly ghostRoot = new THREE.Group();
  private readonly ghostChassis = new THREE.Group();
  private readonly frontSteerGroups: [THREE.Group, THREE.Group];
  private readonly wheelSpinGroups: [THREE.Group, THREE.Group, THREE.Group, THREE.Group];
  private readonly ghostWheelSpinAngles: [number, number, number, number] = [0, 0, 0, 0];
  private readonly holoMat: THREE.ShaderMaterial;
  private readonly wireMat: THREE.LineBasicMaterial;
  private readonly geosToDispose: THREE.BufferGeometry[] = [];
  private readonly worldPos = new THREE.Vector3();

  // Scratch math
  private readonly sampleTmp: RoadSample = {
    s: 0,
    pos: new THREE.Vector3(),
    tangent: new THREE.Vector3(),
    right: new THREE.Vector3(),
    normal: new THREE.Vector3(),
    bank: 0,
    isBridge: false,
    isTunnel: false,
  };
  private readonly roadMat4 = new THREE.Matrix4();
  private readonly roadQuat = new THREE.Quaternion();
  private readonly localEuler = new THREE.Euler(0, 0, 0, 'YXZ');
  private readonly localQuat = new THREE.Quaternion();
  private readonly negTangent = new THREE.Vector3();
  private simClock = 0;

  constructor(scene?: THREE.Scene, storageKey = PB_GHOST_STORAGE_KEY) {
    this.parentScene = scene ?? null;
    this.storageKey = storageKey;

    this.holoMat = createGhostFresnelMaterial();
    this.wireMat = new THREE.LineBasicMaterial({
      color: 0x67e8f9,
      transparent: true,
      opacity: 0.52,
      blending: THREE.AdditiveBlending,
      depthWrite: false,
    });

    const trackGeo = <T extends THREE.BufferGeometry>(g: T): T => {
      this.geosToDispose.push(g);
      return g;
    };

    const bodyGeo = trackGeo(buildGhostBodyGeometry());
    const canopyGeo = trackGeo(buildGhostCanopyGeometry());
    const splitterGeo = trackGeo(new THREE.BoxGeometry(1.96, 0.03, 0.42));
    const wingBladeGeo = trackGeo(new THREE.BoxGeometry(1.92, 0.03, 0.28));
    const pylonGeo = trackGeo(new THREE.BoxGeometry(0.035, 0.28, 0.16));

    const bodyEdges = trackGeo(new THREE.EdgesGeometry(bodyGeo, 18));
    const canopyEdges = trackGeo(new THREE.EdgesGeometry(canopyGeo, 18));
    const wingEdges = trackGeo(new THREE.EdgesGeometry(wingBladeGeo, 18));

    const bodyMesh = new THREE.Mesh(bodyGeo, this.holoMat);
    const bodyWire = new THREE.LineSegments(bodyEdges, this.wireMat);
    this.ghostChassis.add(bodyMesh, bodyWire);

    const canopyMesh = new THREE.Mesh(canopyGeo, this.holoMat);
    const canopyWire = new THREE.LineSegments(canopyEdges, this.wireMat);
    this.ghostChassis.add(canopyMesh, canopyWire);

    const splitter = new THREE.Mesh(splitterGeo, this.holoMat);
    splitter.position.set(0, 0.145, -2.10);
    this.ghostChassis.add(splitter);

    const wingBlade = new THREE.Mesh(wingBladeGeo, this.holoMat);
    wingBlade.position.set(0, 1.01, 2.03);
    wingBlade.rotation.x = 0.08;
    const wingWire = new THREE.LineSegments(wingEdges, this.wireMat);
    wingWire.position.copy(wingBlade.position);
    wingWire.rotation.copy(wingBlade.rotation);
    this.ghostChassis.add(wingBlade, wingWire);

    for (const s of [-1, 1]) {
      const pylon = new THREE.Mesh(pylonGeo, this.holoMat);
      pylon.position.set(s * 0.44, 0.87, 1.96);
      pylon.rotation.x = 0.22;
      this.ghostChassis.add(pylon);
    }

    this.ghostRoot.add(this.ghostChassis);

    // Holographic wheels
    const wheelCylGeo = trackGeo(
      new THREE.CylinderGeometry(GHOST_WHEEL_RADIUS, GHOST_WHEEL_RADIUS, 0.26, 16)
    );
    wheelCylGeo.rotateZ(Math.PI / 2);
    const wheelEdgeGeo = trackGeo(new THREE.EdgesGeometry(wheelCylGeo, 20));
    const wheelSpokeGeo = trackGeo(new THREE.BoxGeometry(0.27, 0.03, 0.56));

    const wheelCoords: Array<[number, number]> = [
      [-0.87, -1.36],
      [0.87, -1.36],
      [-0.89, 1.34],
      [0.89, 1.34],
    ];
    const steerArr: THREE.Group[] = [];
    const spinArr: THREE.Group[] = [];

    for (let i = 0; i < 4; i++) {
      const [wx, wz] = wheelCoords[i];
      const steerGrp = new THREE.Group();
      steerGrp.position.set(wx, GHOST_WHEEL_RADIUS, wz);
      this.ghostRoot.add(steerGrp);
      steerArr.push(steerGrp);

      const spinGrp = new THREE.Group();
      steerGrp.add(spinGrp);
      spinArr.push(spinGrp);

      const tireMesh = new THREE.Mesh(wheelCylGeo, this.holoMat);
      const tireWire = new THREE.LineSegments(wheelEdgeGeo, this.wireMat);
      const spokeA = new THREE.Mesh(wheelSpokeGeo, this.holoMat);
      const spokeB = new THREE.Mesh(wheelSpokeGeo, this.holoMat);
      spokeB.rotation.x = Math.PI / 2;
      spinGrp.add(tireMesh, tireWire, spokeA, spokeB);
    }

    this.frontSteerGroups = [steerArr[0], steerArr[1]];
    this.wheelSpinGroups = [spinArr[0], spinArr[1], spinArr[2], spinArr[3]];

    this.ghostRoot.visible = false;
    this.container.add(this.ghostRoot);
    if (this.parentScene) {
      this.parentScene.add(this.container);
    }

    this.pbRun = this.loadFromStorage();
  }

  private loadFromStorage(): StoredGhostRun | null {
    try {
      if (typeof window === 'undefined' || !window.localStorage) return null;
      const raw = window.localStorage.getItem(this.storageKey);
      if (!raw) return null;
      const parsed = JSON.parse(raw) as Partial<StoredGhostRun>;
      if (
        parsed.version !== 1 ||
        typeof parsed.bestTimeSec !== 'number' ||
        !Number.isFinite(parsed.bestTimeSec) ||
        typeof parsed.startS !== 'number' ||
        !Array.isArray(parsed.frames) ||
        parsed.frames.length < 2
      ) {
        return null;
      }
      return parsed as StoredGhostRun;
    } catch {
      return null;
    }
  }

  private saveToStorage(run: StoredGhostRun): void {
    try {
      if (typeof window === 'undefined' || !window.localStorage) return;
      window.localStorage.setItem(this.storageKey, JSON.stringify(run));
    } catch {
      // Ignore quota / private mode storage errors
    }
  }

  public setGhostEnabled(enabled: boolean): void {
    this.ghostEnabled = enabled;
    if (!enabled) {
      this.ghostRoot.visible = false;
    }
  }

  public isGhostEnabled(): boolean {
    return this.ghostEnabled;
  }

  public getBestTimeSec(): number | null {
    return this.pbRun ? this.pbRun.bestTimeSec : null;
  }

  public hasPersonalBest(): boolean {
    return this.pbRun !== null && this.pbRun.frames.length >= 2;
  }

  public clearPersonalBest(): void {
    this.pbRun = null;
    this.ghostRoot.visible = false;
    try {
      if (typeof window !== 'undefined' && window.localStorage) {
        window.localStorage.removeItem(this.storageKey);
      }
    } catch {
      // Ignore storage errors
    }
  }

  public hideGhost(): void {
    this.ghostRoot.visible = false;
  }

  public beginRecording(runStartS: number): void {
    this.recordingFrames = [];
    this.recordRunStartS = runStartS;
    this.lastRecordElapsed = -1;
    this.ghostWheelSpinAngles.fill(0);
  }

  public recordFrame(input: GhostRecordFrameInput): void {
    // Sample strictly at ~20Hz (and always capture t = 0)
    if (
      this.lastRecordElapsed >= 0 &&
      input.elapsedSec - this.lastRecordElapsed < RECORD_INTERVAL_SEC - 0.002
    ) {
      return;
    }
    this.lastRecordElapsed = input.elapsedSec;
    this.recordingFrames.push({
      splineS: Number(input.splineS.toFixed(3)),
      lateralOffset: Number(input.lateralOffset.toFixed(3)),
      yaw: Number(input.yaw.toFixed(4)),
      pitch: Number(input.pitch.toFixed(4)),
      roll: Number(input.roll.toFixed(4)),
      steerAngle: Number(input.steerAngle.toFixed(4)),
      speedMs: Number(input.speedMs.toFixed(2)),
      elapsedSec: Number(input.elapsedSec.toFixed(3)),
    });
  }

  public finalizeRun(
    elapsedSec: number,
    completed: boolean,
    totalCheckpoints: number
  ): { isNewRecord: boolean; bestTimeSec: number | null } {
    if (!completed || this.recordingFrames.length < 2) {
      return {
        isNewRecord: false,
        bestTimeSec: this.pbRun ? this.pbRun.bestTimeSec : null,
      };
    }

    const prevBest = this.pbRun?.bestTimeSec ?? null;
    const isNewRecord = prevBest === null || elapsedSec < prevBest;
    if (isNewRecord) {
      const nextRun: StoredGhostRun = {
        version: 1,
        bestTimeSec: Number(elapsedSec.toFixed(3)),
        startS: Number(this.recordRunStartS.toFixed(2)),
        totalCheckpoints,
        savedAt: Date.now(),
        frames: this.recordingFrames.slice(),
      };
      this.pbRun = nextRun;
      this.saveToStorage(nextRun);
    }

    return {
      isNewRecord,
      bestTimeSec: this.pbRun ? this.pbRun.bestTimeSec : null,
    };
  }

  private sampleFramesByTime(frames: GhostSample[], elapsedSec: number): GhostSample {
    if (elapsedSec <= frames[0].elapsedSec) return frames[0];
    const lastIdx = frames.length - 1;
    if (elapsedSec >= frames[lastIdx].elapsedSec) return frames[lastIdx];

    // Binary search for bracketing frames
    let lo = 0;
    let hi = lastIdx;
    while (lo + 1 < hi) {
      const mid = (lo + hi) >> 1;
      if (frames[mid].elapsedSec <= elapsedSec) {
        lo = mid;
      } else {
        hi = mid;
      }
    }

    const a = frames[lo];
    const b = frames[hi];
    const span = Math.max(0.0001, b.elapsedSec - a.elapsedSec);
    const t = THREE.MathUtils.clamp((elapsedSec - a.elapsedSec) / span, 0, 1);

    return {
      splineS: THREE.MathUtils.lerp(a.splineS, b.splineS, t),
      lateralOffset: THREE.MathUtils.lerp(a.lateralOffset, b.lateralOffset, t),
      yaw: wrapAngleRad(a.yaw + wrapAngleRad(b.yaw - a.yaw) * t),
      pitch: THREE.MathUtils.lerp(a.pitch, b.pitch, t),
      roll: THREE.MathUtils.lerp(a.roll, b.roll, t),
      steerAngle: THREE.MathUtils.lerp(a.steerAngle, b.steerAngle, t),
      speedMs: THREE.MathUtils.lerp(a.speedMs, b.speedMs, t),
      elapsedSec,
    };
  }

  private computeDeltaAtPlayerS(
    pb: StoredGhostRun,
    playerRelS: number,
    currentElapsedSec: number
  ): number | null {
    const frames = pb.frames;
    if (frames.length < 2) return null;
    if (playerRelS <= 0.5) return 0;

    const firstRelS = frames[0].splineS - pb.startS;
    const lastIdx = frames.length - 1;
    const lastRelS = frames[lastIdx].splineS - pb.startS;

    if (playerRelS <= firstRelS) {
      return currentElapsedSec - frames[0].elapsedSec;
    }
    if (playerRelS >= lastRelS) {
      const tailSpeed = Math.max(20, frames[lastIdx].speedMs);
      const extraSec = (playerRelS - lastRelS) / tailSpeed;
      return currentElapsedSec - (frames[lastIdx].elapsedSec + extraSec);
    }

    // Binary search along monotonic splineS
    let lo = 0;
    let hi = lastIdx;
    while (lo + 1 < hi) {
      const mid = (lo + hi) >> 1;
      const midRelS = frames[mid].splineS - pb.startS;
      if (midRelS <= playerRelS) {
        lo = mid;
      } else {
        hi = mid;
      }
    }

    const sA = frames[lo].splineS - pb.startS;
    const sB = frames[hi].splineS - pb.startS;
    const span = Math.max(0.001, sB - sA);
    const t = THREE.MathUtils.clamp((playerRelS - sA) / span, 0, 1);
    const pbTimeAtS = THREE.MathUtils.lerp(frames[lo].elapsedSec, frames[hi].elapsedSec, t);
    return currentElapsedSec - pbTimeAtS;
  }

  public updatePlayback(
    elapsedSec: number,
    playerS: number,
    runStartS: number,
    spline: RoadSpline,
    dt: number,
    showGhost: boolean,
    playerLateralOffset = 0
  ): GhostUpdateResult {
    this.simClock += dt;

    if (!this.pbRun || this.pbRun.frames.length < 2) {
      this.ghostRoot.visible = false;
      return { ghostActive: false, ghostDeltaSec: null, ghostSplineS: null };
    }

    const pb = this.pbRun;
    const playerRelS = playerS - runStartS;
    const ghostDeltaSec = this.computeDeltaAtPlayerS(pb, playerRelS, elapsedSec);

    if (!showGhost || !this.ghostEnabled) {
      this.ghostRoot.visible = false;
      return { ghostActive: true, ghostDeltaSec, ghostSplineS: null };
    }

    const pbEndSec = pb.frames[pb.frames.length - 1].elapsedSec;
    if (elapsedSec > pbEndSec + 0.6) {
      this.ghostRoot.visible = false;
      return { ghostActive: true, ghostDeltaSec, ghostSplineS: null };
    }

    const interp = this.sampleFramesByTime(pb.frames, elapsedSec);
    const relGhostS = interp.splineS - pb.startS;
    const targetSplineS = runStartS + relGhostS;

    if (targetSplineS < spline.getMinS() + 1) {
      this.ghostRoot.visible = false;
      return { ghostActive: true, ghostDeltaSec, ghostSplineS: targetSplineS };
    }

    spline.ensureAhead(targetSplineS + 40);
    spline.sampleAtS(targetSplineS, this.sampleTmp);

    this.worldPos
      .copy(this.sampleTmp.pos)
      .addScaledVector(this.sampleTmp.right, interp.lateralOffset);
    this.ghostRoot.position.copy(this.worldPos);

    // Orient along live RoadSpline frame + interpolated local yaw/pitch/roll
    this.negTangent.copy(this.sampleTmp.tangent).negate();
    this.roadMat4.makeBasis(this.sampleTmp.right, this.sampleTmp.normal, this.negTangent);
    this.roadQuat.setFromRotationMatrix(this.roadMat4);

    this.localEuler.set(0, interp.yaw, 0, 'YXZ');
    this.localQuat.setFromEuler(this.localEuler);
    this.ghostRoot.quaternion.copy(this.roadQuat).multiply(this.localQuat);

    this.ghostChassis.rotation.x = interp.pitch;
    this.ghostChassis.rotation.z = interp.roll;

    // Spin & steer ghost wheels smoothly
    const spinDelta = (interp.speedMs / GHOST_WHEEL_RADIUS) * dt;
    for (let i = 0; i < 4; i++) {
      this.ghostWheelSpinAngles[i] -= spinDelta;
      this.wheelSpinGroups[i].rotation.x = this.ghostWheelSpinAngles[i];
    }
    this.frontSteerGroups[0].rotation.y = -interp.steerAngle;
    this.frontSteerGroups[1].rotation.y = -interp.steerAngle;

    // Subtle proximity fade so overlapping ghost never obscures cockpit/hood camera
    const sDist = Math.abs(targetSplineS - playerS);
    const lDist = Math.abs(interp.lateralOffset - playerLateralOffset);
    const proximityFade =
      sDist < 4.8 && lDist < 2.3 ? THREE.MathUtils.clamp(sDist / 4.8, 0.25, 1.0) : 1.0;

    this.holoMat.uniforms.uTime.value = this.simClock;
    this.holoMat.uniforms.uAlphaScale.value = proximityFade;
    this.wireMat.opacity = 0.52 * proximityFade;

    this.ghostRoot.visible = true;

    return {
      ghostActive: true,
      ghostDeltaSec,
      ghostSplineS: targetSplineS,
    };
  }

  public shiftOrigin(offset: THREE.Vector3): void {
    this.worldPos.sub(offset);
    this.ghostRoot.position.sub(offset);
  }

  public dispose(): void {
    if (this.parentScene && this.container.parent === this.parentScene) {
      this.parentScene.remove(this.container);
    }
    for (const geo of this.geosToDispose) {
      geo.dispose();
    }
    this.geosToDispose.length = 0;
    this.holoMat.dispose();
    this.wireMat.dispose();
  }
}
