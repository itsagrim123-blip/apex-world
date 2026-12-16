import * as THREE from 'three';
import { RivalManager, type TrafficObstacleInput } from '../ai/RivalManager';
import { GhostRecorder } from '../replay/GhostRecorder';
import type {
  GameModeId,
  ModeStateSnapshot,
  PostRunResults,
  RaceStatus,
  RivalTelemetry,
} from '../types/sim';
import { ROAD_HALF_WIDTH, RoadSpline, type RoadSample } from '../world/RoadSpline';

const RACE_TARGET_METERS = 4000;
const RACE_PB_STORAGE_KEY = 'apex_infinite_pb_race_v1';
const CHECKPOINT_INTERVALS_M = [950, 1020, 1080, 1000, 1120, 1050]; // 6 gates, each 900-1200m apart
const TIME_ATTACK_INITIAL_CLOCK_SEC = 30.0;
const TIME_ATTACK_CHECKPOINT_BONUS_SEC = 16.0;
const COUNTDOWN_DURATION_SEC = 3.0;

export interface ModeUpdateInput {
  dt: number;
  simTimeSec: number;
  playerS: number;
  playerPos: THREE.Vector3;
  playerVel: THREE.Vector3;
  playerQuat: THREE.Quaternion;
  playerSpeedMs: number;
  playerSteerAngle?: number;
  playerPitchRad?: number;
  playerRollRad?: number;
  activeDriftScore?: number;
  spline: RoadSpline;
  traffic?: ReadonlyArray<TrafficObstacleInput>;
  nightFactor?: number;
  isRaining?: boolean;
  inTunnel?: boolean;
}

export interface CheckpointClearedEvent {
  index: number;
  total: number;
  speedTrapKmh: number;
  bonusSec: number;
}

export interface ModeStepResult {
  snapshot: ModeStateSnapshot;
  launchGated: boolean;
  cleanOvertakes: number;
  countdownTickEvent: number | null; // 3, 2, 1, or 0 for GO!
  checkpointClearedEvent: CheckpointClearedEvent | null;
  finishedEvent: PostRunResults | null;
  rivalSlipstream: number; // 0..1
  rivalCollisionImpulse: number;
  rivalCollisionOffset: THREE.Vector3;
  rivalCollisionVelDelta: THREE.Vector3;
}

interface GateVisual {
  s: number;
  isFinal: boolean;
  cleared: boolean;
  clearedFlashTimer: number;
  group: THREE.Group;
  neonMat: THREE.MeshBasicMaterial;
  curtainMat: THREE.ShaderMaterial;
  bannerTex: THREE.CanvasTexture;
  bannerMat: THREE.MeshBasicMaterial;
}

interface SharedArchGeometrySet {
  pillarGeo: THREE.BoxGeometry;
  beamGeo: THREE.BoxGeometry;
  neonVerticalGeo: THREE.BoxGeometry;
  neonTopGeo: THREE.BoxGeometry;
  curtainGeo: THREE.PlaneGeometry;
  beaconGeo: THREE.SphereGeometry;
  bannerGeo: THREE.PlaneGeometry;
  pillarMat: THREE.MeshStandardMaterial;
}

function createSharedArchGeometries(): SharedArchGeometrySet {
  const halfSpan = ROAD_HALF_WIDTH + 0.85; // ~8.45m from center
  const spanWidth = halfSpan * 2;
  const archHeight = 7.4;

  return {
    pillarGeo: new THREE.BoxGeometry(0.46, archHeight + 0.8, 0.56),
    beamGeo: new THREE.BoxGeometry(spanWidth + 0.9, 0.72, 0.64),
    neonVerticalGeo: new THREE.BoxGeometry(0.14, archHeight - 0.2, 0.62),
    neonTopGeo: new THREE.BoxGeometry(spanWidth - 0.3, 0.14, 0.68),
    curtainGeo: new THREE.PlaneGeometry(spanWidth - 0.6, archHeight - 0.5),
    beaconGeo: new THREE.SphereGeometry(0.24, 14, 12),
    bannerGeo: new THREE.PlaneGeometry(6.8, 1.35),
    pillarMat: new THREE.MeshStandardMaterial({
      color: 0x111827,
      metalness: 0.72,
      roughness: 0.34,
    }),
  };
}

function createVolumetricCurtainMaterial(colorHex: string): THREE.ShaderMaterial {
  return new THREE.ShaderMaterial({
    transparent: true,
    depthWrite: false,
    blending: THREE.AdditiveBlending,
    side: THREE.DoubleSide,
    uniforms: {
      uTime: { value: 0 },
      uColor: { value: new THREE.Color(colorHex) },
      uIntensity: { value: 1.0 },
    },
    vertexShader: /* glsl */ `
      varying vec2 vUv;
      void main() {
        vUv = uv;
        gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
      }
    `,
    fragmentShader: /* glsl */ `
      varying vec2 vUv;
      uniform float uTime;
      uniform vec3 uColor;
      uniform float uIntensity;
      void main() {
        // Vertical falloff: glowing floor edge + strong overhead emitter + clear center drive-through
        float edgeX = pow(abs(vUv.x - 0.5) * 2.0, 2.6);
        float topBeam = smoothstep(0.55, 1.0, vUv.y);
        float bottomLine = smoothstep(0.14, 0.0, vUv.y) * 0.85;
        float scan = 0.75 + 0.25 * sin(vUv.y * 38.0 - uTime * 9.0);
        float chevron = 0.78 + 0.22 * sin((abs(vUv.x - 0.5) * 14.0 + vUv.y * 8.0) - uTime * 6.0);
        float mask = clamp(edgeX * 0.65 + topBeam * 0.45 + bottomLine * 0.6 + 0.06, 0.0, 1.0);
        vec3 col = uColor * (1.25 + edgeX * 1.1) * scan * chevron * uIntensity;
        float alpha = mask * 0.34 * scan * uIntensity;
        gl_FragColor = vec4(col, alpha);
      }
    `,
  });
}

function createGateBannerTexture(label: string, accentHex: string, checkered = false): THREE.CanvasTexture {
  const canvas = document.createElement('canvas');
  canvas.width = 512;
  canvas.height = 128;
  const ctx = canvas.getContext('2d')!;

  ctx.fillStyle = '#070b14';
  ctx.fillRect(0, 0, 512, 128);

  if (checkered) {
    const sq = 22;
    for (let x = 0; x < 512; x += sq) {
      for (let y = 0; y < 28; y += sq) {
        ctx.fillStyle = ((x / sq + y / sq) | 0) % 2 === 0 ? '#f8fafc' : '#0f172a';
        ctx.fillRect(x, y, sq, 14);
        ctx.fillRect(x, 114, sq, 14);
      }
    }
  } else {
    ctx.fillStyle = accentHex;
    ctx.fillRect(0, 0, 512, 8);
    ctx.fillRect(0, 120, 512, 8);
  }

  ctx.strokeStyle = accentHex;
  ctx.lineWidth = 4;
  ctx.strokeRect(4, 16, 504, 96);

  ctx.fillStyle = '#f8fafc';
  ctx.font = '900 44px Inter, Segoe UI, system-ui, sans-serif';
  ctx.textAlign = 'center';
  ctx.textBaseline = 'middle';
  ctx.fillText(label, 256, 66);

  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

function wrapAngleRad(a: number): number {
  let v = a;
  while (v > Math.PI) v -= Math.PI * 2;
  while (v < -Math.PI) v += Math.PI * 2;
  return v;
}

/**
 * Unified mode controller for Endless Free Roam, Rival Street Race, and
 * Checkpoint Time Attack (with volumetric light-arch gates & PB Ghost Replay).
 */
export class ModeManager {
  public readonly container = new THREE.Group();
  public readonly rivalManager: RivalManager;
  public readonly ghostRecorder: GhostRecorder;

  private readonly parentScene: THREE.Scene | null;
  private readonly archGroup = new THREE.Group();
  private readonly sharedArchGeos: SharedArchGeometrySet;
  private readonly gates: GateVisual[] = [];

  private mode: GameModeId = 'freeroam';
  private status: RaceStatus = 'racing';
  private countdownSec = 0;
  private startS = 30;
  private finishS = 4030;
  private elapsedSec = 0;
  private timeRemainingSec = 0;
  private checkpointsCleared = 0;
  private totalCheckpoints = CHECKPOINT_INTERVALS_M.length;
  private lastSpeedTrapKmh: number | null = null;
  private rubberBanding = true;

  private cleanOvertakes = 0;
  private rivalCollisionCooldown = 0;
  private readonly rivalAheadState = new Map<number, boolean>();

  private runTopSpeedKmh = 0;
  private runBestDriftScore = 0;
  private bestRaceTimeSec: number | null = null;
  private resultsSummary: PostRunResults | null = null;
  private lastRivalsTelemetry: RivalTelemetry[] = [];
  private lastGhostActive = false;
  private lastGhostDeltaSec: number | null = null;
  private playerFinishedRace = false;
  private playerFinishTimeSec: number | null = null;

  // Scratch vectors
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
  private readonly tmpFwd = new THREE.Vector3();
  private readonly tmpRight = new THREE.Vector3();
  private readonly tmpNegTangent = new THREE.Vector3();
  private readonly tmpMat4 = new THREE.Matrix4();
  private readonly tmpRel = new THREE.Vector3();

  constructor(scene?: THREE.Scene) {
    this.parentScene = scene ?? null;
    this.sharedArchGeos = createSharedArchGeometries();

    this.rivalManager = new RivalManager();
    this.ghostRecorder = new GhostRecorder();

    this.container.add(this.archGroup);
    this.container.add(this.rivalManager.container);
    this.container.add(this.ghostRecorder.container);

    if (this.parentScene) {
      this.parentScene.add(this.container);
    }

    this.bestRaceTimeSec = this.loadBestRaceTime();
  }

  private loadBestRaceTime(): number | null {
    try {
      if (typeof window === 'undefined' || !window.localStorage) return null;
      const raw = window.localStorage.getItem(RACE_PB_STORAGE_KEY);
      if (!raw) return null;
      const num = Number(raw);
      return Number.isFinite(num) && num > 0 ? num : null;
    } catch {
      return null;
    }
  }

  private saveBestRaceTime(timeSec: number): void {
    try {
      if (typeof window === 'undefined' || !window.localStorage) return;
      window.localStorage.setItem(RACE_PB_STORAGE_KEY, timeSec.toFixed(3));
    } catch {
      // Ignore storage errors
    }
  }

  public getMode(): GameModeId {
    return this.mode;
  }

  public getStatus(): RaceStatus {
    return this.status;
  }

  public getCleanOvertakes(): number {
    return this.cleanOvertakes;
  }

  public isLaunchGated(): boolean {
    return this.mode !== 'freeroam' && this.status === 'countdown';
  }

  public setRubberBanding(enabled: boolean): void {
    this.rubberBanding = enabled;
  }

  public getRubberBanding(): boolean {
    return this.rubberBanding;
  }

  public setGhostEnabled(enabled: boolean): void {
    this.ghostRecorder.setGhostEnabled(enabled);
  }

  public getGhostEnabled(): boolean {
    return this.ghostRecorder.isGhostEnabled();
  }

  public clearPersonalBest(): void {
    this.ghostRecorder.clearPersonalBest();
    this.bestRaceTimeSec = null;
    try {
      if (typeof window !== 'undefined' && window.localStorage) {
        window.localStorage.removeItem(RACE_PB_STORAGE_KEY);
      }
    } catch {
      // Ignore
    }
  }

  public getBestTimeSec(mode: GameModeId = this.mode): number | null {
    if (mode === 'time_attack') return this.ghostRecorder.getBestTimeSec();
    if (mode === 'race') return this.bestRaceTimeSec;
    return null;
  }

  private clearArches(): void {
    for (const g of this.gates) {
      this.archGroup.remove(g.group);
      g.neonMat.dispose();
      g.curtainMat.dispose();
      g.bannerTex.dispose();
      g.bannerMat.dispose();
    }
    this.gates.length = 0;
  }

  private createArchAtS(
    s: number,
    spline: RoadSpline,
    label: string,
    accentHex: string,
    isFinal: boolean,
    checkered = false
  ): GateVisual {
    spline.ensureAhead(s + 60);
    spline.sampleAtS(s, this.sampleTmp);

    const group = new THREE.Group();
    group.position.copy(this.sampleTmp.pos);

    this.tmpNegTangent.copy(this.sampleTmp.tangent).negate();
    this.tmpMat4.makeBasis(this.sampleTmp.right, this.sampleTmp.normal, this.tmpNegTangent);
    group.quaternion.setFromRotationMatrix(this.tmpMat4);

    const halfSpan = ROAD_HALF_WIDTH + 0.85;
    const archHeight = 7.4;

    const neonMat = new THREE.MeshBasicMaterial({
      color: new THREE.Color(accentHex).multiplyScalar(2.6),
      toneMapped: false,
    });
    const curtainMat = createVolumetricCurtainMaterial(accentHex);
    const bannerTex = createGateBannerTexture(label, accentHex, checkered);
    const bannerMat = new THREE.MeshBasicMaterial({
      map: bannerTex,
      toneMapped: false,
      side: THREE.DoubleSide,
    });

    // Left & Right structural gantry pillars + inner neon strips + beacon globes
    for (const side of [-1, 1]) {
      const pillar = new THREE.Mesh(this.sharedArchGeos.pillarGeo, this.sharedArchGeos.pillarMat);
      pillar.position.set(side * halfSpan, archHeight * 0.5 - 0.2, 0);
      pillar.castShadow = true;
      group.add(pillar);

      const neonVert = new THREE.Mesh(this.sharedArchGeos.neonVerticalGeo, neonMat);
      neonVert.position.set(side * (halfSpan - 0.24), archHeight * 0.5 - 0.1, 0);
      group.add(neonVert);

      const beacon = new THREE.Mesh(this.sharedArchGeos.beaconGeo, neonMat);
      beacon.position.set(side * halfSpan, archHeight + 0.55, 0);
      group.add(beacon);
    }

    // Overhead truss beam + neon bar + glowing banner
    const beam = new THREE.Mesh(this.sharedArchGeos.beamGeo, this.sharedArchGeos.pillarMat);
    beam.position.set(0, archHeight + 0.08, 0);
    beam.castShadow = true;
    group.add(beam);

    const neonTop = new THREE.Mesh(this.sharedArchGeos.neonTopGeo, neonMat);
    neonTop.position.set(0, archHeight - 0.28, 0);
    group.add(neonTop);

    const banner = new THREE.Mesh(this.sharedArchGeos.bannerGeo, bannerMat);
    banner.position.set(0, archHeight + 0.08, 0.34);
    group.add(banner);

    // Volumetric holographic light curtain across drive-through portal
    const curtain = new THREE.Mesh(this.sharedArchGeos.curtainGeo, curtainMat);
    curtain.position.set(0, archHeight * 0.5 - 0.1, 0);
    group.add(curtain);

    this.archGroup.add(group);
    return {
      s,
      isFinal,
      cleared: false,
      clearedFlashTimer: 0,
      group,
      neonMat,
      curtainMat,
      bannerTex,
      bannerMat,
    };
  }

  public startMode(mode: GameModeId, startSplineS: number, spline: RoadSpline): ModeStateSnapshot {
    this.clearArches();

    this.mode = mode;
    this.startS = startSplineS;
    this.elapsedSec = 0;
    this.checkpointsCleared = 0;
    this.lastSpeedTrapKmh = null;
    this.cleanOvertakes = 0;
    this.rivalCollisionCooldown = 0;
    this.runTopSpeedKmh = 0;
    this.runBestDriftScore = 0;
    this.resultsSummary = null;
    this.lastRivalsTelemetry = [];
    this.lastGhostActive = false;
    this.lastGhostDeltaSec = null;
    this.playerFinishedRace = false;
    this.playerFinishTimeSec = null;
    this.rivalAheadState.clear();

    if (mode === 'freeroam') {
      this.status = 'racing';
      this.countdownSec = 0;
      this.timeRemainingSec = 0;
      this.totalCheckpoints = 0;
      this.rivalManager.setVisible(false);
      this.ghostRecorder.hideGhost();
      return this.getSnapshot();
    }

    if (mode === 'race') {
      this.status = 'countdown';
      this.countdownSec = COUNTDOWN_DURATION_SEC;
      this.finishS = startSplineS + RACE_TARGET_METERS;
      this.totalCheckpoints = 0;
      this.timeRemainingSec = 0;

      this.ghostRecorder.hideGhost();
      this.rivalManager.resetGrid(startSplineS, 2.0, spline);
      this.rivalManager.setVisible(true);
      for (const r of this.rivalManager.getRawRivals()) {
        this.rivalAheadState.set(r.id, r.splineS >= startSplineS);
      }

      // Spawn glowing checkered Finish Line Gantry at +4,000m
      const finishGate = this.createArchAtS(
        this.finishS,
        spline,
        'FINISH • 4.0 KM',
        '#ff4d2e',
        true,
        true
      );
      this.gates.push(finishGate);
      return this.getSnapshot();
    }

    // Checkpoint Time Attack mode
    this.status = 'countdown';
    this.countdownSec = COUNTDOWN_DURATION_SEC;
    this.totalCheckpoints = CHECKPOINT_INTERVALS_M.length;
    this.timeRemainingSec = TIME_ATTACK_INITIAL_CLOCK_SEC;
    this.rivalManager.setVisible(false);
    this.ghostRecorder.beginRecording(startSplineS);

    let accumS = startSplineS;
    for (let i = 0; i < CHECKPOINT_INTERVALS_M.length; i++) {
      accumS += CHECKPOINT_INTERVALS_M[i];
      const isFinal = i === CHECKPOINT_INTERVALS_M.length - 1;
      const label = isFinal ? 'FINAL FINISH' : `CHECKPOINT 0${i + 1}`;
      const accent = isFinal ? '#fbbf24' : '#22d3ee';
      const gate = this.createArchAtS(accumS, spline, label, accent, isFinal, isFinal);
      this.gates.push(gate);
    }
    this.finishS = accumS;

    return this.getSnapshot();
  }

  public restartCurrentMode(startSplineS: number, spline: RoadSpline): ModeStateSnapshot {
    return this.startMode(this.mode, startSplineS, spline);
  }

  public shiftOrigin(offset: THREE.Vector3): void {
    this.rivalManager.shiftOrigin(offset);
    this.ghostRecorder.shiftOrigin(offset);
    for (const g of this.gates) {
      g.group.position.sub(offset);
    }
  }

  private buildRacePositionMetrics(
    playerS: number,
    playerSpeedMs: number
  ): {
    position: number;
    gapToLeaderSec: number;
    gapToNextRivalSec: number | null;
  } {
    if (this.mode !== 'race') {
      return { position: 1, gapToLeaderSec: 0, gapToNextRivalSec: null };
    }

    const rawRivals = this.rivalManager.getRawRivals();
    type StandEntry = {
      isPlayer: boolean;
      s: number;
      speedMs: number;
      finished: boolean;
      finishTimeSec: number | null;
    };

    const entries: StandEntry[] = [
      {
        isPlayer: true,
        s: playerS,
        speedMs: playerSpeedMs,
        finished: this.playerFinishedRace,
        finishTimeSec: this.playerFinishTimeSec,
      },
      ...rawRivals.map((r) => ({
        isPlayer: false,
        s: r.splineS,
        speedMs: r.speedMs,
        finished: r.finished,
        finishTimeSec: r.finishTimeSec,
      })),
    ];

    entries.sort((a, b) => {
      if (a.finished && b.finished) {
        return (a.finishTimeSec ?? 0) - (b.finishTimeSec ?? 0);
      }
      if (a.finished !== b.finished) return a.finished ? -1 : 1;
      return b.s - a.s;
    });

    const pIdx = entries.findIndex((e) => e.isPlayer);
    const position = pIdx + 1;
    const leader = entries[0];

    let gapToLeaderSec = 0;
    if (position > 1) {
      if (leader.finished && this.playerFinishedRace) {
        gapToLeaderSec = Math.max(0, (this.playerFinishTimeSec ?? 0) - (leader.finishTimeSec ?? 0));
      } else {
        const refSpeed = Math.max(26, (playerSpeedMs + leader.speedMs) * 0.5);
        gapToLeaderSec = Math.max(0, (leader.s - playerS) / refSpeed);
      }
    }

    let gapToNextRivalSec: number | null = null;
    if (position > 1) {
      const ahead = entries[pIdx - 1];
      const refSpeed = Math.max(26, (playerSpeedMs + ahead.speedMs) * 0.5);
      gapToNextRivalSec = Math.max(0, (ahead.s - playerS) / refSpeed);
    } else if (entries.length > 1) {
      const behind = entries[1];
      const refSpeed = Math.max(26, (playerSpeedMs + behind.speedMs) * 0.5);
      gapToNextRivalSec = -Math.max(0, (playerS - behind.s) / refSpeed);
    }

    return { position, gapToLeaderSec, gapToNextRivalSec };
  }

  public update(input: ModeUpdateInput): ModeStepResult {
    const {
      dt,
      simTimeSec,
      playerS,
      playerPos,
      playerVel,
      playerQuat,
      playerSpeedMs,
      playerSteerAngle = 0,
      playerPitchRad = 0,
      playerRollRad = 0,
      activeDriftScore = 0,
      spline,
      traffic = [],
      nightFactor = 0,
      isRaining = false,
      inTunnel = false,
    } = input;

    let countdownTickEvent: number | null = null;
    let checkpointClearedEvent: CheckpointClearedEvent | null = null;
    let finishedEvent: PostRunResults | null = null;

    let rivalSlipstream = 0;
    let rivalCollisionImpulse = 0;
    const rivalCollisionOffset = new THREE.Vector3();
    const rivalCollisionVelDelta = new THREE.Vector3();

    this.tmpFwd.set(0, 0, -1).applyQuaternion(playerQuat).normalize();
    this.tmpRight.set(1, 0, 0).applyQuaternion(playerQuat).normalize();

    // Update arch visibility & volumetric curtain animation
    for (let i = 0; i < this.gates.length; i++) {
      const gate = this.gates[i];
      const relS = gate.s - playerS;
      const inWindow = relS > -140 && relS < 1850;
      gate.group.visible = inWindow;
      if (!inWindow) continue;

      gate.curtainMat.uniforms.uTime.value = simTimeSec;
      if (gate.cleared && gate.clearedFlashTimer > 0) {
        gate.clearedFlashTimer = Math.max(0, gate.clearedFlashTimer - dt);
        gate.curtainMat.uniforms.uIntensity.value = 1.0 + gate.clearedFlashTimer * 1.4;
      } else {
        gate.curtainMat.uniforms.uIntensity.value = gate.cleared ? 0.45 : 1.0;
      }
    }

    if (this.mode === 'freeroam') {
      return {
        snapshot: this.getSnapshot(playerS, playerSpeedMs),
        launchGated: false,
        cleanOvertakes: 0,
        countdownTickEvent: null,
        checkpointClearedEvent: null,
        finishedEvent: null,
        rivalSlipstream: 0,
        rivalCollisionImpulse: 0,
        rivalCollisionOffset,
        rivalCollisionVelDelta,
      };
    }

    // Track per-run stats while racing
    if (this.status === 'racing') {
      this.elapsedSec += dt;
      const speedKmh = playerSpeedMs * 3.6;
      if (speedKmh > this.runTopSpeedKmh) this.runTopSpeedKmh = speedKmh;
      if (activeDriftScore > this.runBestDriftScore) this.runBestDriftScore = activeDriftScore;
    }

    // Handle 3-2-1-GO countdown
    if (this.status === 'countdown') {
      const prevDigit = Math.ceil(this.countdownSec);
      this.countdownSec = Math.max(0, this.countdownSec - dt);
      const nextDigit = Math.ceil(this.countdownSec);
      if (nextDigit < prevDigit && nextDigit >= 1) {
        countdownTickEvent = nextDigit;
      }
      if (this.countdownSec <= 0) {
        this.status = 'racing';
        countdownTickEvent = 0; // GO!
      }
    }

    // Mode-specific simulation
    if (this.mode === 'race') {
      this.rivalCollisionCooldown = Math.max(0, this.rivalCollisionCooldown - dt);

      const rivalStep = this.rivalManager.update({
        dt,
        simTimeSec,
        playerS,
        playerPos,
        playerVel,
        playerForward: this.tmpFwd,
        playerRight: this.tmpRight,
        playerSpeedMs,
        spline,
        traffic,
        isCountdown: this.status === 'countdown',
        rubberBanding: this.rubberBanding,
        nightFactor,
        isRaining,
        inTunnel,
      });

      this.rivalManager.markFinishedIfCrossed(this.finishS, this.elapsedSec);

      this.lastRivalsTelemetry = rivalStep.rivals;
      rivalSlipstream = rivalStep.slipstreamStrength;
      rivalCollisionImpulse = rivalStep.collisionImpulse;
      rivalCollisionOffset.copy(rivalStep.collisionOffset);
      rivalCollisionVelDelta.copy(rivalStep.collisionVelDelta);

      if (rivalStep.collisionImpulse > 1.2) {
        this.rivalCollisionCooldown = 1.8;
      }

      // Clean overtakes tracking
      if (this.status === 'racing') {
        for (const r of this.rivalManager.getRawRivals()) {
          const wasAhead = this.rivalAheadState.get(r.id) ?? true;
          if (wasAhead && r.splineS < playerS - 3.5) {
            this.rivalAheadState.set(r.id, false);
            if (this.rivalCollisionCooldown <= 0) {
              this.cleanOvertakes += 1;
            }
          } else if (!wasAhead && r.splineS > playerS + 6.0) {
            this.rivalAheadState.set(r.id, true);
          }
        }

        // Check finish line crossing
        if (playerS >= this.finishS && !this.playerFinishedRace) {
          this.playerFinishedRace = true;
          this.playerFinishTimeSec = this.elapsedSec;
          this.status = 'finished';

          const metrics = this.buildRacePositionMetrics(playerS, playerSpeedMs);
          const prevBest = this.bestRaceTimeSec;
          const isNewRecord = prevBest === null || this.elapsedSec < prevBest;
          if (isNewRecord) {
            this.bestRaceTimeSec = Number(this.elapsedSec.toFixed(3));
            this.saveBestRaceTime(this.bestRaceTimeSec);
          }

          this.resultsSummary = {
            finished: true,
            won: metrics.position === 1,
            mode: 'race',
            finalPosition: metrics.position,
            totalRacers: 5,
            checkpointsCleared: 0,
            totalCheckpoints: 0,
            elapsedSec: this.elapsedSec,
            bestTimeSec: this.bestRaceTimeSec,
            topSpeedKmh: Math.round(this.runTopSpeedKmh),
            bestDriftScore: Math.round(this.runBestDriftScore),
            cleanOvertakes: this.cleanOvertakes,
            isNewRecord,
          };
          finishedEvent = this.resultsSummary;
        }
      }
    } else if (this.mode === 'time_attack') {
      // Sample road frame at playerS for lateralOffset & relative yaw recording
      spline.sampleAtS(playerS, this.sampleTmp);
      this.tmpRel.copy(playerPos).sub(this.sampleTmp.pos);
      const lateralOffset = this.tmpRel.dot(this.sampleTmp.right);
      const fwdAlong = this.tmpFwd.dot(this.sampleTmp.tangent);
      const fwdRight = this.tmpFwd.dot(this.sampleTmp.right);
      const relYaw = wrapAngleRad(Math.atan2(-fwdRight, fwdAlong));

      if (this.status === 'racing') {
        this.ghostRecorder.recordFrame({
          splineS: playerS,
          lateralOffset,
          yaw: relYaw,
          pitch: playerPitchRad,
          roll: playerRollRad,
          steerAngle: playerSteerAngle,
          speedMs: playerSpeedMs,
          elapsedSec: this.elapsedSec,
        });
      }

      const ghostRes = this.ghostRecorder.updatePlayback(
        this.status === 'countdown' ? 0 : this.elapsedSec,
        playerS,
        this.startS,
        spline,
        dt,
        this.status !== 'finished',
        lateralOffset
      );
      this.lastGhostActive = ghostRes.ghostActive;
      this.lastGhostDeltaSec = this.status === 'countdown' ? null : ghostRes.ghostDeltaSec;

      if (this.status === 'racing') {
        this.timeRemainingSec = Math.max(0, this.timeRemainingSec - dt);

        // Check checkpoint crossing
        if (this.checkpointsCleared < this.gates.length) {
          const nextGate = this.gates[this.checkpointsCleared];
          if (playerS >= nextGate.s) {
            nextGate.cleared = true;
            nextGate.clearedFlashTimer = 1.2;
            nextGate.neonMat.color.setRGB(0.2, 3.6, 1.3);
            nextGate.curtainMat.uniforms.uColor.value.set('#10b981');

            this.checkpointsCleared += 1;
            const trapKmh = Math.round(playerSpeedMs * 3.6);
            this.lastSpeedTrapKmh = trapKmh;

            const isRunComplete = this.checkpointsCleared >= this.totalCheckpoints;
            const bonusSec = isRunComplete ? 0 : TIME_ATTACK_CHECKPOINT_BONUS_SEC;
            this.timeRemainingSec += bonusSec;

            checkpointClearedEvent = {
              index: this.checkpointsCleared,
              total: this.totalCheckpoints,
              speedTrapKmh: trapKmh,
              bonusSec,
            };

            if (isRunComplete) {
              this.status = 'finished';
              const pbRes = this.ghostRecorder.finalizeRun(
                this.elapsedSec,
                true,
                this.totalCheckpoints
              );
              this.resultsSummary = {
                finished: true,
                won: true,
                mode: 'time_attack',
                finalPosition: 1,
                totalRacers: 1,
                checkpointsCleared: this.checkpointsCleared,
                totalCheckpoints: this.totalCheckpoints,
                elapsedSec: this.elapsedSec,
                bestTimeSec: pbRes.bestTimeSec,
                topSpeedKmh: Math.round(this.runTopSpeedKmh),
                bestDriftScore: Math.round(this.runBestDriftScore),
                cleanOvertakes: 0,
                isNewRecord: pbRes.isNewRecord,
              };
              finishedEvent = this.resultsSummary;
            }
          }
        }

        // Check clock expiry
        if (this.status === 'racing' && this.timeRemainingSec <= 0) {
          this.status = 'finished';
          const pbRes = this.ghostRecorder.finalizeRun(
            this.elapsedSec,
            false,
            this.totalCheckpoints
          );
          this.resultsSummary = {
            finished: true,
            won: false,
            mode: 'time_attack',
            finalPosition: 1,
            totalRacers: 1,
            checkpointsCleared: this.checkpointsCleared,
            totalCheckpoints: this.totalCheckpoints,
            elapsedSec: this.elapsedSec,
            bestTimeSec: pbRes.bestTimeSec,
            topSpeedKmh: Math.round(this.runTopSpeedKmh),
            bestDriftScore: Math.round(this.runBestDriftScore),
            cleanOvertakes: 0,
            isNewRecord: false,
          };
          finishedEvent = this.resultsSummary;
        }
      }
    }

    return {
      snapshot: this.getSnapshot(playerS, playerSpeedMs),
      launchGated: this.isLaunchGated(),
      cleanOvertakes: this.cleanOvertakes,
      countdownTickEvent,
      checkpointClearedEvent,
      finishedEvent,
      rivalSlipstream,
      rivalCollisionImpulse,
      rivalCollisionOffset,
      rivalCollisionVelDelta,
    };
  }

  public getSnapshot(playerS = this.startS, playerSpeedMs = 0): ModeStateSnapshot {
    const raceMetrics = this.buildRacePositionMetrics(playerS, playerSpeedMs);
    const raceProgressPct =
      this.mode === 'race'
        ? THREE.MathUtils.clamp(((playerS - this.startS) / RACE_TARGET_METERS) * 100, 0, 100)
        : this.mode === 'time_attack' && this.finishS > this.startS
          ? THREE.MathUtils.clamp(
              ((playerS - this.startS) / (this.finishS - this.startS)) * 100,
              0,
              100
            )
          : 0;

    return {
      mode: this.mode,
      status: this.status,
      countdownSec: this.countdownSec,
      position: raceMetrics.position,
      totalRacers: this.mode === 'race' ? 5 : 1,
      gapToLeaderSec: raceMetrics.gapToLeaderSec,
      gapToNextRivalSec: raceMetrics.gapToNextRivalSec,
      raceTargetMeters: RACE_TARGET_METERS,
      raceProgressPct,
      rubberBanding: this.rubberBanding,
      checkpointsCleared: this.checkpointsCleared,
      totalCheckpoints: this.totalCheckpoints,
      timeRemainingSec: this.timeRemainingSec,
      elapsedSec: this.elapsedSec,
      lastSpeedTrapKmh: this.lastSpeedTrapKmh,
      ghostEnabled: this.ghostRecorder.isGhostEnabled(),
      ghostActive: this.lastGhostActive,
      ghostDeltaSec: this.lastGhostDeltaSec,
      rivals: this.lastRivalsTelemetry,
      resultsSummary: this.resultsSummary,
    };
  }

  public dispose(): void {
    this.clearArches();
    this.rivalManager.dispose();
    this.ghostRecorder.dispose();

    this.sharedArchGeos.pillarGeo.dispose();
    this.sharedArchGeos.beamGeo.dispose();
    this.sharedArchGeos.neonVerticalGeo.dispose();
    this.sharedArchGeos.neonTopGeo.dispose();
    this.sharedArchGeos.curtainGeo.dispose();
    this.sharedArchGeos.beaconGeo.dispose();
    this.sharedArchGeos.bannerGeo.dispose();
    this.sharedArchGeos.pillarMat.dispose();

    if (this.parentScene && this.container.parent === this.parentScene) {
      this.parentScene.remove(this.container);
    }
  }
}
