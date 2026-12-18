import * as THREE from 'three';
import {
  DEFAULT_CUSTOMIZATION,
  DEFAULT_GRAPHICS_SETTINGS,
  DEFAULT_PHOTO_MODE_SETTINGS,
  DEFAULT_TUNING,
  DEFAULT_WORLD_SETTINGS,
  type BiomeId,
  type CameraMode,
  type CustomizationConfig,
  type GameModeId,
  type GraphicsPreset,
  type GraphicsSettings,
  type MinimapSample,
  type ModeStateSnapshot,
  type PhotoModeSettings,
  type SavedCarBuild,
  type ScoreEventItem,
  type ShadowResolution,
  type ShowroomCameraPreset,
  type SurfaceType,
  type TelemetrySnapshot,
  type TimeOfDayPreset,
  type TuningConfig,
  type WheelTelemetry,
  type WorldSettings,
} from '../types/sim';
import { LOOK_SPEC, PERF_BUDGET } from '../core/PerfAndLookSpec';
import { FloatingOrigin } from './FloatingOrigin';
import { createProceduralTextures, type ProceduralTextureSet } from './ProceduralTextures';
import {
  FilmicOpticalPipeline,
  GRAPHICS_PRESET_DEFAULTS,
} from './postprocessing/FilmicOpticalPipeline';
import { PhotoModeController } from './photomode/PhotoModeController';
import {
  createVehicleContactShadowGroup,
  disposeSharedContactShadowResources,
  type VehicleContactShadowHandle,
} from './materials/ContactShadowSystem';
import { PaintFlakeAndRainSystem } from './materials/PaintFlakeAndRainSystem';
import {
  PlanarReflectionPass,
  collectMeshesByMaterial,
} from '../world/road/PlanarReflectionPass';
import { TireSpraySystem } from '../world/road/TireSpraySystem';
import { VolumetricAtmosphere } from '../world/lighting/VolumetricAtmosphere';
import { setWetAsphaltReflection } from '../shaders/WetAsphaltShader';
import { SkyAtmosphere } from './SkyAtmosphere';
import { CameraRig } from './CameraRig';
import { ShowroomStudio } from '../garage/ShowroomStudio';
import {
  ModularKitSystem,
  clampCustomizationConfig,
  clampRideHeightOffset,
  getActiveBuildSlot,
  loadSavedCarBuilds,
  renameSavedCarBuild,
  saveCarBuildToSlot,
  setActiveBuildSlot,
} from './customization/ModularKitSystem';
import { ModeManager } from '../modes/ModeManager';
import { VehicleInputRouter, type ControlInputs, type InputAction } from '../physics/VehicleInputRouter';
import { CannonWorldManager } from '../physics/CannonWorldManager';
import { CannonCarPhysics } from '../physics/CannonCarPhysics';
import { CannonRoadColliders, type TrafficObstacleInput } from '../physics/CannonRoadColliders';
import type { VehicleControlInput, WaterSprayImpulseEvent } from '../physics/CannonPhysicsContract';
import { buildAudioFrameInput } from '../physics/PowertrainTelemetry';
import { CannonCarVisualSync } from './car/CannonCarVisualSync';
import { ChaseCameraController } from './camera/ChaseCameraController';
import { SurfaceReactionFX } from './vfx/SurfaceReactionFX';
import { LivingWorldDirector } from '../world/ambient/LivingWorldDirector';
import { RoadEventsSystem } from '../world/ambient/RoadEventsSystem';
import { chunkMemoryPool } from '../world/ChunkMemoryPool';
import {
  deviceProfileManager,
  getDeviceProfile,
  type DeviceProfileSnapshot,
  type TierBudget,
} from './DeviceProfile';
import { RendererOptimizer } from './RendererOptimizer';
import { createSupercarVisuals, type SupercarVisuals } from '../vehicle/SupercarBuilder';
import { loadCustomGlbCar, type LoadedCustomCar } from '../vehicle/CustomGlbLoader';
import { VfxManager } from '../vehicle/VfxManager';
import { RoadSpline } from '../world/RoadSpline';
import { NaturalWorldManager } from '../world/terrain/NaturalWorldManager';
import { BuiltWorldManager } from '../world/road/BuiltWorldManager';
import { BlenderAssetRegistry } from './assets/BlenderAssetRegistry';
import { NPCTrafficSystem } from '../world/traffic/NPCTrafficSystem';
import { RainSystem } from '../world/RainSystem';
import { VolumetricCloudSystem } from '../world/clouds/VolumetricCloudSystem';
import { CloudEnvironmentProbe } from '../world/clouds/CloudWorldCoupling';
import { InteractiveWaveSim, type WaveImpulse } from '../world/water/InteractiveWaveSim';
import { WorldEnvironmentState } from '../world/WorldEnvironmentState';
import { getBiomeBlend, type BiomeWeights } from '../world/WorldQuery';
import { sampleBiomeBlend } from '../world/Biomes';
import { SoundEngine } from '../audio/SoundEngine';

export class GameEngine {
  private readonly renderer: THREE.WebGLRenderer;
  private readonly scene: THREE.Scene;
  private readonly textures: ProceduralTextureSet;
  private readonly post: FilmicOpticalPipeline;
  private readonly sky: SkyAtmosphere;
  private readonly cameraRig: CameraRig;
  private readonly cameraCtrl: ChaseCameraController;
  private readonly photoController: PhotoModeController;
  private readonly contactShadow: VehicleContactShadowHandle;
  private readonly paintAndRain: PaintFlakeAndRainSystem;
  private readonly planarReflection: PlanarReflectionPass;
  private readonly tireSpray: TireSpraySystem;
  private readonly volumetric: VolumetricAtmosphere;
  private readonly clouds: VolumetricCloudSystem;
  private readonly cloudProbe: CloudEnvironmentProbe;
  private readonly interactiveWaves: InteractiveWaveSim;
  private readonly frameWaveImpulses: WaveImpulse[] = [];
  private readonly frameWaterSpray: WaterSprayImpulseEvent[] = [];
  private reflectionHideObjs: THREE.Object3D[] = [];
  private readonly studioSunColor = new THREE.Color('#e2ecff');
  private readonly floatingOrigin = new FloatingOrigin(1000);
  private readonly input = new VehicleInputRouter();
  private readonly cannonWorld = new CannonWorldManager();
  private readonly roadColliders = new CannonRoadColliders(this.cannonWorld, {
    trafficPoolSize: 28,
  });
  private readonly physics = new CannonCarPhysics(this.cannonWorld);
  private readonly supercar: SupercarVisuals;
  private carVisualSync!: CannonCarVisualSync;
  private readonly vfx: VfxManager;
  private readonly spline = new RoadSpline();
  private readonly naturalWorld: NaturalWorldManager;
  private readonly builtWorld: BuiltWorldManager;
  private readonly traffic = new NPCTrafficSystem(28);
  private readonly rain: RainSystem;
  private readonly livingWorld: LivingWorldDirector;
  private readonly roadEvents: RoadEventsSystem;
  private readonly surfaceReactionFX: SurfaceReactionFX;
  private readonly rendererOptimizer: RendererOptimizer;
  private readonly cullRoots: THREE.Object3D[] = [];
  private isRunningWanted = false;
  private justResumed = false;
  private envDirty = true;
  private lastEnvBakeKey = '';
  private lastEnvBiomeId: BiomeId = 'coastal';
  private envBiomeCooldownSec = 0;
  private readonly unregisterVisibilityCbs: () => void;

  // Zero-allocation per-frame scratch math
  private readonly tmpFwd = new THREE.Vector3();
  private readonly tmpRight = new THREE.Vector3();
  private readonly tmpRel = new THREE.Vector3();
  private readonly tmpAbsCarPos = new THREE.Vector3();
  private readonly tmpSpawnPos = new THREE.Vector3();
  private readonly tmpShadowTarget = new THREE.Vector3();
  private readonly tmpShadowLightDir = new THREE.Vector3();
  private readonly tmpEulerCar = new THREE.Euler(0, 0, 0, 'YXZ');
  private readonly tmpDrawSize = new THREE.Vector2();
  private readonly waveImpulseScratchPool: WaveImpulse[] = Array.from({ length: 4 }, () => ({
    absX: 0,
    absZ: 0,
    radiusM: 0.44,
    strength: 0.1,
  }));
  private readonly minimapPointsScratch: MinimapSample[] = Array.from({ length: 19 }, () => ({
    x: 0,
    y: 0,
  }));
  private readonly freshFeedScratch: ScoreEventItem[] = [];
  private readonly audioBuildOptsScratch = {
    throttle: 0,
    paused: false,
    isWet: false,
    isRaining: false,
    rainIntensity: 0,
    surface: 'dry_asphalt' as SurfaceType,
  };
  private readonly pausedAudioScratch = {
    rpm: 850,
    maxRpm: 8500,
    throttle: 0,
    gear: 0,
    speedMs: 0,
    turboPsi: 0,
    nitrousActive: false,
    maxTireSlip: 0,
    isWet: false,
    inTunnel: false,
    isRaining: false,
    rainIntensity: 0,
    paused: true,
  };
  private readonly debugCamPosArr: [number, number, number] = [0, 0, 0];
  private readonly debugCarPosArr: [number, number, number] = [0, 0, 0];
  private readonly debugWorldOffsetArr: [number, number, number] = [0, 0, 0];
  private readonly debugShowroomState: Record<string, unknown> = {
    frame: 0,
    inShowroom: true,
    showroomPreset: 'hero',
    bodyKit: 'factory',
    rearWing: 'active_flush',
    wheelStyle: 'multi_mesh',
    paintColor: '#c8102e',
    paintFinish: 'metallic',
    canvasCount: 1,
    glError: 0,
  };
  private readonly debugDriveState: Record<string, unknown> = {
    frame: 0,
    fps: 60,
    camMode: 'chase',
    camPos: null as unknown,
    carPos: null as unknown,
    worldOffset: null as unknown,
    splineS: 0,
    biome: 'coastal',
    speedKmh: 0,
    gear: 'N',
    timeOfDay: 'golden_hour',
    weather: 'clear',
    paintColor: '#c8102e',
    paintFinish: 'metallic',
    resolvedTier: 'high',
    mobileHudActive: false,
    dynamicRenderScale: 1,
    effectiveDpr: 1,
    worldDrawCalls: 0,
    rendererCalls: 0,
    rendererTriangles: 0,
    geometries: 0,
    textures: 0,
    natStats: null,
    builtStats: null,
    cloudStats: null,
    livingStats: null,
    roadEventStats: null,
    waterDepthM: 0,
    aquaplaneFactor: 0,
    isSubmerged: false,
    isHydroLocked: false,
    trafficDrawCalls: 0,
    canvasCount: 1,
    glError: 0,
  };
  private readonly trafficObstaclePool: TrafficObstacleInput[] = Array.from({ length: 28 }, () => ({
    position: new THREE.Vector3(),
    quaternion: new THREE.Quaternion(),
    halfExtents: new THREE.Vector3(0.95, 0.72, 2.25),
    velocity: new THREE.Vector3(),
  }));
  private readonly trafficObstacleList: TrafficObstacleInput[] = [];
  private readonly vehicleInputScratch: VehicleControlInput = {
    throttle: 0,
    brake: 0,
    steer: 0,
    handbrake: false,
    nitro: false,
    reset: false,
  };
  private readonly audioFrameScratch = buildAudioFrameInput(
    this.physics.getTelemetry(),
    null,
    { throttle: 0, paused: false, surface: 'dry_asphalt', isWet: false, isRaining: false, rainIntensity: 0 }
  );
  private lastSlipstreamStrength = 0;
  private readonly tmpWorldBiome: BiomeWeights = {
    coastal: 1,
    alpine: 0,
    metropolis: 0,
    desert: 0,
    primaryId: 'coastal',
    secondaryId: 'alpine',
    primaryName: 'Golden Coastal Highway',
    blendT: 0,
    biomeProgress: 0,
    oceanFactor: 1,
    neonFactor: 0,
    curveIntensity: 0.78,
    elevationIntensity: 0.72,
  };
  private readonly sound = new SoundEngine();
  private readonly modularKit: ModularKitSystem | null = null;
  private readonly modeManager: ModeManager;

  private showroom: ShowroomStudio | null = null;
  private showroomOpen = false;
  private showroomPreset: ShowroomCameraPreset = 'hero';

  private tuning: TuningConfig = { ...DEFAULT_TUNING };
  private worldSettings: WorldSettings = { ...DEFAULT_WORLD_SETTINGS };
  private graphicsSettings: GraphicsSettings = { ...DEFAULT_GRAPHICS_SETTINGS };
  private photoSettings: PhotoModeSettings = { ...DEFAULT_PHOTO_MODE_SETTINGS };
  private customization: CustomizationConfig = { ...DEFAULT_CUSTOMIZATION };
  private savedBuilds: SavedCarBuild[] = [];
  private activeBuildSlot: 0 | 1 | 2 = 0;
  private customizationDirty = true;
  private modeState!: ModeStateSnapshot;
  private lastBestDriftForRun = 0;
  private realTimeSec = 0;

  private customCar: LoadedCustomCar | null = null;
  private headlightsManualOverride: boolean | null = null;
  private isPausedPhoto = false;

  // Loop timing state
  private rafId = 0;
  private lastFrameMs = 0;
  private simTimeSec = 0;
  private fpsFrames = 0;
  private fpsTimer = 0;
  private currentFps = 60;
  private telemetryTimer = 0;

  // Gameplay scoring & banners
  private score = 0;
  private comboMultiplier = 1.0;
  private comboDecayTimer = 0;
  private activeDriftScore = 0;
  private nearMissCount = 0;
  private topSpeedKmh = 0;
  private lastBiomeId: BiomeId = 'coastal';
  private biomeBanner: string | null = 'Golden Coastal Highway';
  private biomeBannerTimer = 3.8;
  private eventSeq = 1;
  private readonly eventFeed: ScoreEventItem[] = [];
  private backfirePulse = 0;
  private bovPulse = 0;
  private lastMinimapTraffic: TelemetrySnapshot['minimapTraffic'] = [];
  private lastThrottle = 0;
  private lastBrake = 0;
  private lastSteering = 0;
  private lastHandbrake = false;
  private renderFrameCount = 0;
  private debugHudEl: HTMLDivElement | null = null;
  private readonly debugEnabled =
    typeof window !== 'undefined' &&
    new URLSearchParams(window.location.search).get('debug') === '1';

  private onTelemetryCb: ((snap: TelemetrySnapshot) => void) | null = null;
  private onSettingsChangedCb: ((tuning: TuningConfig, world: WorldSettings) => void) | null = null;
  private onGraphicsChangedCb: ((graphics: GraphicsSettings, photo: PhotoModeSettings) => void) | null = null;
  private onCustomizationChangedCb:
    | ((
        cfg: CustomizationConfig,
        builds: SavedCarBuild[],
        slot: 0 | 1 | 2,
        preset: ShowroomCameraPreset
      ) => void)
    | null = null;
  private resizeHandler: () => void;
  private unlockAudioHandler: () => void;

  constructor(private readonly container: HTMLElement) {
    const initProfile = getDeviceProfile();
    const initIsMobile =
      initProfile.resolvedTier === 'mobile_balanced' ||
      initProfile.resolvedTier === 'battery_saver';
    const initPlatformBudget = initIsMobile ? PERF_BUDGET.mobile : PERF_BUDGET.desktop;

    // 1. WebGL2 Renderer with ACESFilmicToneMapping, SRGBColorSpace & PCFSoftShadowMap
    this.renderer = new THREE.WebGLRenderer({
      antialias: false, // Handled cleanly by SMAA in PostProcessingPipeline
      powerPreference: 'high-performance',
      preserveDrawingBuffer: true, // Enables crisp Photo Mode PNG capture
    });
    this.renderer.setSize(container.clientWidth || window.innerWidth, container.clientHeight || window.innerHeight);
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, initPlatformBudget.maxDpr));
    this.renderer.outputColorSpace = THREE.SRGBColorSpace;
    this.renderer.toneMapping = THREE.ACESFilmicToneMapping;
    this.renderer.toneMappingExposure = 0.62;
    this.renderer.shadowMap.enabled = true;
    this.renderer.shadowMap.type = THREE.PCFSoftShadowMap;
    container.appendChild(this.renderer.domElement);

    this.scene = new THREE.Scene();

    const maxAniso = Math.min(8, this.renderer.capabilities.getMaxAnisotropy());
    this.textures = createProceduralTextures(maxAniso);

    const aspect = (container.clientWidth || window.innerWidth) / Math.max(1, container.clientHeight || window.innerHeight);
    this.cameraRig = new CameraRig(aspect, this.renderer.domElement);
    this.cameraCtrl = new ChaseCameraController({
      camera: this.cameraRig.camera,
      cameraRig: this.cameraRig,
      domElement: this.renderer.domElement,
      getSurfaceHeightAt: (x, z) => {
        const tel = this.physics.getTelemetry();
        const hit = this.spline.sampleBelow(x, 12, z, tel.splineS);
        return hit.hit ? hit.point.y : tel.position.y;
      },
    });
    this.post = new FilmicOpticalPipeline(
      this.renderer,
      this.scene,
      this.cameraRig.camera,
      this.graphicsSettings
    );
    this.sky = new SkyAtmosphere(this.renderer, this.scene);
    this.sky.procedural.setExternalEnvironmentProbe(true, true);
    this.clouds = new VolumetricCloudSystem({
      initialWidth: container.clientWidth || window.innerWidth,
      initialHeight: container.clientHeight || window.innerHeight,
      maxSteps: initProfile.budget.cloudRaySteps,
    });
    this.scene.add(this.clouds.cloudCompositeMesh);
    this.cloudProbe = new CloudEnvironmentProbe({
      intervalSec: 15.0,
      size: 128,
      far: 3000,
    });
    this.interactiveWaves = new InteractiveWaveSim(this.renderer, {
      domainSizeM: 64,
      resolution: 128,
    });
    this.planarReflection = new PlanarReflectionPass({
      resolutionScale: 0.5,
      initialWidth: container.clientWidth || window.innerWidth,
      initialHeight: container.clientHeight || window.innerHeight,
    });
    this.tireSpray = new TireSpraySystem(this.scene);
    this.volumetric = new VolumetricAtmosphere(this.scene);

    // World & Vehicle Assemblies
    this.naturalWorld = new NaturalWorldManager(maxAniso);
    this.builtWorld = new BuiltWorldManager(maxAniso);
    this.livingWorld = new LivingWorldDirector();
    this.roadEvents = new RoadEventsSystem();
    this.surfaceReactionFX = new SurfaceReactionFX();
    this.scene.add(this.naturalWorld.container);
    this.scene.add(this.builtWorld.container);
    this.scene.add(this.livingWorld.container);
    this.scene.add(this.roadEvents.container);
    this.scene.add(this.surfaceReactionFX.container);
    this.scene.add(this.traffic.container);

    this.cullRoots.push(
      this.naturalWorld.terrain.container,
      this.naturalWorld.geology.container,
      this.naturalWorld.trees.container,
      this.builtWorld.roadSystem.container,
      this.builtWorld.landmarksSystem.container
    );

    this.rendererOptimizer = new RendererOptimizer(
      this.renderer,
      this.scene,
      this.cameraRig.camera,
      {
        sunLight: this.sky.sunLight,
        userRenderScale: this.graphicsSettings.renderScale,
        onBudgetChanged: (budget, snap) => this.applyTierBudgetToSubsystems(budget, snap),
      }
    );
    this.unregisterVisibilityCbs = this.rendererOptimizer.registerVisibilityCallbacks(
      () => {
        if (this.rafId) {
          cancelAnimationFrame(this.rafId);
          this.rafId = 0;
        }
        this.lastFrameMs = 0;
        this.fpsTimer = 0;
        this.fpsFrames = 0;
        this.telemetryTimer = 0;
        this.sound.update(this.pausedAudioScratch);
      },
      () => {
        this.justResumed = true;
        this.lastFrameMs = performance.now();
        this.fpsTimer = 0;
        this.fpsFrames = 0;
        this.telemetryTimer = 0;
        if (this.isRunningWanted && !this.rafId) {
          this.start();
        }
      }
    );

    this.savedBuilds = loadSavedCarBuilds();
    this.activeBuildSlot = getActiveBuildSlot();
    const initialBuild = this.savedBuilds[this.activeBuildSlot] ?? this.savedBuilds[0];
    this.customization = clampCustomizationConfig(
      initialBuild?.customization ?? DEFAULT_CUSTOMIZATION
    );
    this.tuning = {
      ...this.tuning,
      paintColor: this.customization.paintColor,
      paintFinish: this.customization.paintFinish,
      rideHeightOffset: clampRideHeightOffset(
        initialBuild?.rideHeightOffset ?? DEFAULT_TUNING.rideHeightOffset
      ),
    };

    this.supercar = createSupercarVisuals(this.textures);
    this.scene.add(this.supercar.root);
    this.contactShadow = createVehicleContactShadowGroup({
      includeGroundBounce: true,
      includeBarrelGlows: true,
    });
    this.supercar.root.add(this.contactShadow.group);
    this.paintAndRain = new PaintFlakeAndRainSystem({
      paintMat: this.supercar.customizationHandles.paintMat,
      glassMat: this.supercar.customizationHandles.glassMat,
      interiorRainParent: this.supercar.customizationHandles.proceduralBodyGroup,
    });

    if (this.supercar.customizationHandles) {
      this.modularKit = new ModularKitSystem(this.supercar.customizationHandles);
      this.modularKit.apply(this.customization, this.tuning.rideHeightOffset);
      this.customizationDirty = false;
    }

    this.modeManager = new ModeManager(this.scene);
    this.vfx = new VfxManager(this.scene, this.textures);
    this.rain = new RainSystem(this.scene);
    this.carVisualSync = new CannonCarVisualSync({
      supercar: this.supercar,
      contactShadow: this.contactShadow,
      vfx: this.vfx,
      tireSpray: this.tireSpray,
      surfaceReactionFX: this.surfaceReactionFX,
    });

    this.photoController = new PhotoModeController({
      camera: this.cameraRig.camera,
      domElement: this.renderer.domElement,
      initialSettings: this.photoSettings,
      getSurfaceHeightAt: (x, z) => {
        const tel = this.physics.getTelemetry();
        const hit = this.spline.sampleBelow(x, 12, z, tel.splineS);
        return hit.hit ? hit.point.y : tel.position.y;
      },
      getRaycastTargets: () => [
        this.supercar.root,
        this.builtWorld.container,
        this.naturalWorld.terrain.container,
        this.traffic.container,
        this.modeManager.container,
      ],
      onSettingsChange: (nextPhoto) => {
        this.photoSettings = { ...nextPhoto };
        this.post.setPhotoModeState(this.isPausedPhoto, this.photoSettings);
        this.notifyGraphicsChanged();
        this.emitTelemetryNow();
      },
    });

    // Register Floating Origin shift listeners
    this.floatingOrigin.register({
      onOriginShift: (shift) => {
        WorldEnvironmentState.uniforms.uWorldOffset.value.copy(this.floatingOrigin.worldOffset);
        this.cannonWorld.onOriginShift(shift);
        this.roadColliders.onOriginShift(shift);
        this.physics.onOriginShift(shift);
        this.spline.onOriginShift(shift);
        this.naturalWorld.onOriginShift(shift);
        this.builtWorld.onOriginShift(shift);
        this.livingWorld.onOriginShift(shift);
        this.roadEvents.onOriginShift(shift);
        this.surfaceReactionFX.onOriginShift(shift);
        this.sky.onOriginShift(shift);
        this.clouds.onOriginShift(shift);
        this.traffic.onOriginShift(shift);
        this.modeManager.shiftOrigin(shift);
        this.vfx.onOriginShift(shift);
        this.tireSpray.onOriginShift(shift);
        this.volumetric.onOriginShift(shift);
        this.cameraCtrl.onOriginShift(shift);
        this.photoController.onOriginShift(shift);
      },
    });

    // Place player on spline start & build initial chunks
    this.applyTierBudgetToSubsystems(initProfile.budget, initProfile);
    this.spawnCarAtSplineS(30);
    const initTel = this.physics.getTelemetry();
    this.modeState = this.modeManager.startMode('freeroam', initTel.splineS, this.spline);
    this.syncSkyAndWorldUniforms(1.0);
    this.naturalWorld.update(
      initTel.position,
      this.cameraRig.camera.position,
      0.016,
      this.graphicsSettings.preset,
      initProfile.budget.grassDensityScale,
      initProfile.budget.grassRadiusM
    );
    this.builtWorld.update(
      0.016,
      this.cameraRig.camera.position,
      this.worldSettings.weather === 'rain' ? this.worldSettings.rainIntensity : 0,
      0
    );
    this.roadEvents.update(
      0.016,
      initTel.splineS,
      this.tmpAbsCarPos.copy(initTel.position).add(WorldEnvironmentState.uniforms.uWorldOffset.value),
      initTel.velocity,
      0,
      WorldEnvironmentState.uniforms.uWorldOffset.value,
      this.sky.getNightFactor()
    );
    this.traffic.resetAround(initTel.splineS);
    this.registerDebugApi();

    this.bindActions();

    this.renderer.getDrawingBufferSize(this.tmpDrawSize);
    this.tireSpray.setViewportHeight(this.tmpDrawSize.y);

    this.resizeHandler = () => {
      const w = this.container.clientWidth || window.innerWidth;
      const h = Math.max(1, this.container.clientHeight || window.innerHeight);
      this.cameraCtrl.setAspect(w / h);
      this.showroom?.setAspect(w / h);
      this.rendererOptimizer.setViewportSize(w, h);
      this.post.setSize(w, h);
      this.clouds.resize(w, h);
      this.renderer.getDrawingBufferSize(this.tmpDrawSize);
      this.tireSpray.setViewportHeight(this.tmpDrawSize.y);
    };
    window.addEventListener('resize', this.resizeHandler);

    this.unlockAudioHandler = () => this.sound.unlock();
    window.addEventListener('pointerdown', this.unlockAudioHandler, { once: true });
    window.addEventListener('keydown', this.unlockAudioHandler, { once: true });

    this.post.applyGraphicsSettings(this.graphicsSettings);
    this.post.applyDeviceTierBudget(initProfile.budget);
    this.applyTightShadowConfig(initProfile.budget);
    this.stripNonShadowCasters(this.clouds.cloudCompositeMesh);
    this.stripNonShadowCasters(this.contactShadow.group);
    this.stripNonShadowCasters(this.scene);

    void this.initBlenderAssets();
  }

  private bindActions(): void {
    this.input.onAction('shiftUp', () => {
      if (this.showroomOpen || this.isPausedPhoto) return;
      this.physics.getPowertrain().requestShift(1, this.tuning.transmission);
    });
    this.input.onAction('shiftDown', () => {
      if (this.showroomOpen || this.isPausedPhoto) return;
      this.physics.getPowertrain().requestShift(-1, this.tuning.transmission);
    });
    this.input.onAction('cycleCamera', () => {
      if (this.showroomOpen || this.isPausedPhoto) return;
      this.cameraCtrl.cycleDriveCamera();
      this.emitTelemetryNow();
    });
    this.input.onAction('toggleLights', () => {
      if (this.showroomOpen) return;
      if (this.isPausedPhoto) {
        this.updatePhotoSettings({ headlightsOn: !this.photoSettings.headlightsOn });
        return;
      }
      const cur = this.isHeadlightsActive();
      this.headlightsManualOverride = !cur;
      this.emitTelemetryNow();
    });
    this.input.onAction('cycleTimeWeather', () => {
      if (this.showroomOpen) return;
      this.cycleTimeAndWeather();
    });
    this.input.onAction('togglePhoto', () => {
      if (this.showroomOpen) return;
      this.togglePhotoMode();
    });
    this.input.onAction('resetCar', () => {
      if (this.showroomOpen || this.isPausedPhoto) return;
      this.resetCar();
    });
  }

  public onTelemetry(cb: (snap: TelemetrySnapshot) => void): void {
    this.onTelemetryCb = cb;
    this.emitTelemetryNow();
  }

  public onSettingsChanged(cb: (tuning: TuningConfig, world: WorldSettings) => void): void {
    this.onSettingsChangedCb = cb;
    cb(this.tuning, this.worldSettings);
  }

  public onGraphicsChanged(
    cb: (graphics: GraphicsSettings, photo: PhotoModeSettings) => void
  ): void {
    this.onGraphicsChangedCb = cb;
    cb(this.graphicsSettings, this.photoSettings);
  }

  private notifyGraphicsChanged(): void {
    this.onGraphicsChangedCb?.(this.graphicsSettings, this.photoSettings);
  }

  public setExternalControls(inputs: Partial<ControlInputs> | null): void {
    this.input.setExternalControls(inputs);
  }

  public triggerInputAction(action: InputAction): void {
    this.input.triggerAction(action);
  }

  public markEnvironmentDirty(immediate = true): void {
    this.envDirty = true;
    if (immediate) {
      this.envBiomeCooldownSec = 0;
    }
  }

  private applyTightShadowConfig(
    budget: TierBudget,
    requestedMapSize: ShadowResolution = budget.shadowMapSize
  ): void {
    const isMobileTier = budget.tier === 'mobile_balanced' || budget.tier === 'battery_saver';
    const platformBudget = isMobileTier ? PERF_BUDGET.mobile : PERF_BUDGET.desktop;
    const clampedMapSize = Math.min(
      requestedMapSize,
      platformBudget.shadowMapSize
    ) as ShadowResolution;
    const frustumHalf = platformBudget.shadowFrustumHalfM;

    this.sky.procedural.setShadowQuality(clampedMapSize, frustumHalf);
    const shadow = this.sky.sunLight.shadow;
    shadow.bias = LOOK_SPEC.shadows.bias;
    shadow.normalBias = LOOK_SPEC.shadows.normalBias;
    shadow.camera.near = LOOK_SPEC.shadows.near;
    shadow.camera.far = LOOK_SPEC.shadows.far;
    shadow.camera.left = -frustumHalf;
    shadow.camera.right = frustumHalf;
    shadow.camera.top = frustumHalf;
    shadow.camera.bottom = -frustumHalf;
    shadow.camera.updateProjectionMatrix();

    this.sky.sunLight.castShadow = budget.shadowsEnabled && !budget.contactShadowOnly;
  }

  private stripNonShadowCasters(root: THREE.Object3D): void {
    root.traverse((obj) => {
      if ((obj as THREE.Points).isPoints || (obj as THREE.Line).isLine) {
        obj.castShadow = false;
        return;
      }
      const mesh = obj as THREE.Mesh;
      if (!mesh.isMesh || !mesh.castShadow) return;
      const mat = mesh.material;
      if (Array.isArray(mat)) {
        let allTransparentNoAlphaTest = mat.length > 0;
        for (let i = 0; i < mat.length; i++) {
          const m = mat[i];
          if (!m || !m.transparent || m.alphaTest > 0) {
            allTransparentNoAlphaTest = false;
            break;
          }
        }
        if (allTransparentNoAlphaTest) {
          mesh.castShadow = false;
        }
      } else if (mat && mat.transparent && !(mat.alphaTest > 0)) {
        mesh.castShadow = false;
      }
    });
  }

  private applyTierBudgetToSubsystems(
    budget: TierBudget,
    snapshot: DeviceProfileSnapshot
  ): void {
    const w = this.container.clientWidth || (typeof window !== 'undefined' ? window.innerWidth : 1280);
    const h = Math.max(1, this.container.clientHeight || (typeof window !== 'undefined' ? window.innerHeight : 720));
    const isMobileTier = budget.tier === 'mobile_balanced' || budget.tier === 'battery_saver';
    const platformBudget = isMobileTier ? PERF_BUDGET.mobile : PERF_BUDGET.desktop;

    this.graphicsSettings = {
      ...this.graphicsSettings,
      preset: budget.mappedGraphicsPreset,
      shadowQuality: Math.min(budget.shadowMapSize, platformBudget.shadowMapSize) as ShadowResolution,
      planarReflections: budget.planarReflections && platformBudget.usePlanarSceneRerender,
      bokehDof: budget.dofEnabled,
      volumetricFog: budget.tier !== 'battery_saver',
      rainBeading: budget.tier !== 'battery_saver',
    };
    this.worldSettings = {
      ...this.worldSettings,
      graphics: budget.mappedGraphicsPreset,
    };

    this.post.applyGraphicsSettings(this.graphicsSettings);
    this.post.applyDeviceTierBudget(budget);
    this.clouds.applyDeviceBudget(
      budget.cloudEnabled,
      budget.cloudFboScale,
      budget.cloudRaySteps,
      w,
      h
    );
    this.applyTightShadowConfig(budget);
    this.traffic.setMobileMode(isMobileTier);
    this.builtWorld.roadSystem.setMobileMode(isMobileTier);
    this.builtWorld.propsSystem.setMobileMode(isMobileTier);
    this.builtWorld.landmarksSystem.setMobileMode(isMobileTier);
    this.naturalWorld.setMobileMode(isMobileTier);
    this.showroom?.applyQuality(budget.mappedGraphicsPreset);
    this.planarReflection.setResolutionScale(
      budget.tier === 'ultra' ? 0.5 : budget.tier === 'high' ? 0.45 : 0.35
    );
    if (!this.rendererOptimizer) return;
    this.rendererOptimizer.setUserRenderScale(this.graphicsSettings.renderScale);
    this.notifyGraphicsChanged();
    this.onSettingsChangedCb?.(this.tuning, this.worldSettings);
    if (snapshot) {
      this.renderer.getDrawingBufferSize(this.tmpDrawSize);
      this.tireSpray.setViewportHeight(this.tmpDrawSize.y);
    }
  }

  public updateGraphicsSettings(partial: Partial<GraphicsSettings>): void {
    const activeBudget = getDeviceProfile().budget;
    const isMobileTier =
      activeBudget.tier === 'mobile_balanced' || activeBudget.tier === 'battery_saver';
    const platformBudget = isMobileTier ? PERF_BUDGET.mobile : PERF_BUDGET.desktop;

    const rawShadow = partial.shadowQuality ?? this.graphicsSettings.shadowQuality;
    const clampedShadow = Math.min(rawShadow, platformBudget.shadowMapSize) as ShadowResolution;
    const next: GraphicsSettings = {
      ...this.graphicsSettings,
      ...partial,
      shadowQuality: clampedShadow,
      planarReflections:
        (partial.planarReflections ?? this.graphicsSettings.planarReflections) &&
        activeBudget.planarReflections &&
        platformBudget.usePlanarSceneRerender,
      renderScale:
        partial.renderScale !== undefined
          ? THREE.MathUtils.clamp(partial.renderScale, 0.75, 2.0)
          : this.graphicsSettings.renderScale,
    };
    this.graphicsSettings = next;
    this.worldSettings = {
      ...this.worldSettings,
      graphics: next.preset,
      colorLut: next.colorLut,
    };
    deviceProfileManager.setDynamicScalerEnabled(next.auto60FpsScaler);
    this.rendererOptimizer.setUserRenderScale(next.renderScale);
    this.post.applyGraphicsSettings(next);
    this.post.applyDeviceTierBudget(activeBudget);
    this.applyTightShadowConfig(activeBudget, clampedShadow);
    this.clouds.applyDeviceBudget(
      activeBudget.cloudEnabled,
      activeBudget.cloudFboScale,
      activeBudget.cloudRaySteps > 0
        ? Math.min(
            activeBudget.cloudRaySteps,
            next.preset === 'performance' ? 16 : activeBudget.cloudRaySteps
          )
        : 0
    );
    this.showroom?.applyQuality(next.preset);
    this.planarReflection.setResolutionScale(
      next.preset === 'ultra' ? 0.55 : next.preset === 'balanced' ? 0.38 : 0.48
    );
    this.renderer.getDrawingBufferSize(this.tmpDrawSize);
    this.tireSpray.setViewportHeight(this.tmpDrawSize.y);
    this.notifyGraphicsChanged();
    this.onSettingsChangedCb?.(this.tuning, this.worldSettings);
    this.emitTelemetryNow();
  }

  public selectGraphicsPreset(preset: GraphicsPreset): void {
    this.updateGraphicsSettings({ ...GRAPHICS_PRESET_DEFAULTS[preset], colorLut: this.graphicsSettings.colorLut });
  }

  public resetGraphicsOverrides(): void {
    this.selectGraphicsPreset(this.graphicsSettings.preset);
  }

  public updatePhotoSettings(partial: Partial<PhotoModeSettings>): void {
    this.photoController.updateSettings(partial);
  }

  public resetPhotoCamera(): void {
    this.photoController.resetCameraPose();
  }

  public resetPhotoSettings(): void {
    this.photoController.resetSettings();
  }

  public onCustomizationChanged(
    cb: (
      cfg: CustomizationConfig,
      builds: SavedCarBuild[],
      slot: 0 | 1 | 2,
      preset: ShowroomCameraPreset
    ) => void
  ): void {
    this.onCustomizationChangedCb = cb;
    cb(this.customization, this.savedBuilds, this.activeBuildSlot, this.showroomPreset);
  }

  private notifyCustomizationChanged(): void {
    this.onCustomizationChangedCb?.(
      this.customization,
      this.savedBuilds,
      this.activeBuildSlot,
      this.showroomPreset
    );
  }

  public onToggleGarageHotkey(cb: () => void): () => void {
    return this.input.onAction('toggleGarage', cb);
  }

  public onToggleModeMenuHotkey(cb: () => void): () => void {
    return this.input.onAction('toggleModeMenu', cb);
  }

  public updateTuning(partial: Partial<TuningConfig>): void {
    const nextRide =
      partial.rideHeightOffset !== undefined
        ? clampRideHeightOffset(partial.rideHeightOffset)
        : this.tuning.rideHeightOffset;
    this.tuning = { ...this.tuning, ...partial, rideHeightOffset: nextRide };

    if (partial.paintColor !== undefined || partial.paintFinish !== undefined) {
      this.customization = clampCustomizationConfig({
        ...this.customization,
        paintColor: this.tuning.paintColor,
        paintFinish: this.tuning.paintFinish,
      });
      this.customizationDirty = true;
      this.notifyCustomizationChanged();
    } else if (partial.rideHeightOffset !== undefined) {
      this.customizationDirty = true;
    }

    if (this.showroomOpen && this.modularKit) {
      this.modularKit.apply(this.customization, this.tuning.rideHeightOffset, {
        poseWheelsToFloor: true,
        carRootY: this.showroom?.carOrigin.y ?? 0.386,
      });
      this.customizationDirty = false;
    }

    this.onSettingsChangedCb?.(this.tuning, this.worldSettings);
  }

  public updateCustomization(partial: Partial<CustomizationConfig>): void {
    this.customization = clampCustomizationConfig({ ...this.customization, ...partial });
    this.tuning = {
      ...this.tuning,
      paintColor: this.customization.paintColor,
      paintFinish: this.customization.paintFinish,
    };

    if (this.showroomOpen && this.modularKit) {
      this.modularKit.apply(this.customization, this.tuning.rideHeightOffset, {
        poseWheelsToFloor: true,
        carRootY: this.showroom?.carOrigin.y ?? 0.386,
      });
      this.customizationDirty = false;
    } else {
      this.customizationDirty = true;
    }

    this.onSettingsChangedCb?.(this.tuning, this.worldSettings);
    this.notifyCustomizationChanged();
    this.emitTelemetryNow();
  }

  public saveBuildSlot(slot: 0 | 1 | 2, name?: string): void {
    this.savedBuilds = saveCarBuildToSlot(
      slot,
      this.customization,
      this.tuning.rideHeightOffset,
      name
    );
    this.activeBuildSlot = slot;
    setActiveBuildSlot(slot);
    this.notifyCustomizationChanged();
  }

  public loadBuildSlot(slot: 0 | 1 | 2): void {
    const found = this.savedBuilds.find((b) => b.slot === slot);
    if (!found) return;
    this.activeBuildSlot = slot;
    setActiveBuildSlot(slot);
    this.customization = clampCustomizationConfig(found.customization);
    this.tuning = {
      ...this.tuning,
      paintColor: this.customization.paintColor,
      paintFinish: this.customization.paintFinish,
      rideHeightOffset: clampRideHeightOffset(found.rideHeightOffset),
    };

    if (this.showroomOpen && this.modularKit) {
      this.modularKit.apply(this.customization, this.tuning.rideHeightOffset, {
        poseWheelsToFloor: true,
        carRootY: this.showroom?.carOrigin.y ?? 0.386,
      });
      this.customizationDirty = false;
    } else {
      this.customizationDirty = true;
    }

    this.onSettingsChangedCb?.(this.tuning, this.worldSettings);
    this.notifyCustomizationChanged();
    this.emitTelemetryNow();
  }

  public renameBuildSlot(slot: 0 | 1 | 2, name: string): void {
    this.savedBuilds = renameSavedCarBuild(slot, name);
    this.notifyCustomizationChanged();
  }

  public setShowroomPreset(preset: ShowroomCameraPreset): void {
    this.showroomPreset = preset;
    this.showroom?.setPreset(preset);
    this.notifyCustomizationChanged();
  }

  public setShowroomOpen(open: boolean): void {
    if (open === this.showroomOpen) return;

    if (open) {
      this.exitPhotoMode();
      this.showroomOpen = true;
      const w = this.container.clientWidth || window.innerWidth;
      const h = Math.max(1, this.container.clientHeight || window.innerHeight);

      this.showroom = new ShowroomStudio(this.renderer, w / h);
      this.showroom.applyQuality(this.worldSettings.graphics);
      this.showroom.setPreset(this.showroomPreset);
      this.showroom.attachCanvasListeners(this.renderer.domElement);

      this.showroom.scene.add(this.supercar.root);
      this.supercar.root.position.copy(this.showroom.carOrigin);
      this.supercar.root.quaternion.identity();

      const ptShowroom = this.physics.getPowertrain();
      this.supercar.updateFromSim({
        dt: 1 / 60,
        time: this.simTimeSec,
        wheels: this.carVisualSync.getWheelTelemetry().map((wh) => ({
          ...wh,
          steerAngleRad: 0,
          spinAngle: 0,
          brakeTempC: 60,
        })) as [WheelTelemetry, WheelTelemetry, WheelTelemetry, WheelTelemetry],
        pitchRad: 0,
        rollRad: 0,
        activeWingAngleRad: 0,
        steering: 0,
        brake: 0,
        gear: 0,
        rpm: 850,
        maxRpm: ptShowroom.redlineRpm,
        speedKmh: 0,
        turboPsi: 0,
        nitrousActive: false,
        backfirePulse: 0,
        headlightsOn: false,
        nightFactor: 0.15,
        rainFactor: 0,
        inTunnel: false,
        tuning: this.tuning,
      });

      if (this.modularKit) {
        this.modularKit.apply(this.customization, this.tuning.rideHeightOffset, {
          poseWheelsToFloor: true,
          carRootY: this.showroom.carOrigin.y,
        });
        this.customizationDirty = false;
      }

      this.contactShadow.updateContactShadowAndBounce({
        brake: 0,
        headlightsOn: false,
        nightFactor: 0.25,
        wetness: 0,
        inTunnel: false,
        groundLocalY: -this.showroom.carOrigin.y,
        opacityScale: 0,
      });
      this.paintAndRain.setParams({
        timeSec: this.realTimeSec,
        speedMs: 0,
        isRaining: false,
        rainIntensity: 0,
        rainBeading: false,
        paintFinish: this.customization.paintFinish,
        nightFactor: 0.25,
        sunColor: this.studioSunColor,
        cameraMode: 'chase',
      });

      this.showroom.applyStudioExposure();
      this.post.setEnvironmentState({
        inShowroom: true,
        timeOfDay: this.worldSettings.timeOfDay,
      });
      this.post.setSceneAndCamera(this.showroom.scene, this.showroom.camera);
      this.emitTelemetryNow();
      return;
    }

    // Exit Showroom cleanly back onto the live highway
    this.showroomOpen = false;
    const telExit = this.physics.getTelemetry();
    this.scene.add(this.supercar.root);
    this.supercar.root.position.copy(telExit.position);
    this.supercar.root.quaternion.copy(telExit.quaternion);
    if (this.modularKit) {
      this.modularKit.apply(this.customization, this.tuning.rideHeightOffset);
      this.customizationDirty = false;
    }
    this.post.setEnvironmentState({
      inShowroom: false,
      timeOfDay: this.worldSettings.timeOfDay,
    });
    this.post.setSceneAndCamera(this.scene, this.cameraRig.camera);
    this.renderer.toneMappingExposure = this.sky.getTargetExposure(this.worldSettings.timeOfDay);
    this.showroom?.dispose();
    this.showroom = null;
    this.emitTelemetryNow();
  }

  public setMode(mode: GameModeId): void {
    if (this.showroomOpen) {
      this.setShowroomOpen(false);
    }
    this.exitPhotoMode();
    this.lastBestDriftForRun = 0;
    this.activeDriftScore = 0;

    const telMode = this.physics.getTelemetry();
    const startS = Math.max(30, Math.round(telMode.splineS));
    if (mode === 'race' || mode === 'time_attack') {
      this.spawnCarAtSplineS(startS);
      this.vfx.clearSkids();
      this.traffic.resetAround(startS);
    }
    this.modeState = this.modeManager.startMode(mode, startS, this.spline);
    this.emitTelemetryNow();
  }

  public restartCurrentMode(): void {
    this.setMode(this.modeManager.getMode());
  }

  public setRubberBanding(enabled: boolean): void {
    const tel = this.physics.getTelemetry();
    this.modeManager.setRubberBanding(enabled);
    this.modeState = this.modeManager.getSnapshot(tel.splineS, tel.speedMps);
    this.emitTelemetryNow();
  }

  public setGhostEnabled(enabled: boolean): void {
    const tel = this.physics.getTelemetry();
    this.modeManager.setGhostEnabled(enabled);
    this.modeState = this.modeManager.getSnapshot(tel.splineS, tel.speedMps);
    this.emitTelemetryNow();
  }

  public clearPersonalBest(): void {
    const tel = this.physics.getTelemetry();
    this.modeManager.clearPersonalBest();
    this.modeState = this.modeManager.getSnapshot(tel.splineS, tel.speedMps);
    this.emitTelemetryNow();
  }

  public getBestTimes(): { raceSec: number | null; timeAttackSec: number | null } {
    return {
      raceSec: this.modeManager.getBestTimeSec('race'),
      timeAttackSec: this.modeManager.getBestTimeSec('time_attack'),
    };
  }

  public updateWorldSettings(partial: Partial<WorldSettings>): void {
    const prevQuality = this.worldSettings.graphics;
    const prevTod = this.worldSettings.timeOfDay;
    const prevWeather = this.worldSettings.weather;
    const prevRain = this.worldSettings.rainIntensity;
    this.worldSettings = { ...this.worldSettings, ...partial };
    if (partial.graphics && partial.graphics !== prevQuality) {
      this.selectGraphicsPreset(partial.graphics);
    }
    if (partial.colorLut && partial.colorLut !== this.graphicsSettings.colorLut) {
      this.updateGraphicsSettings({ colorLut: partial.colorLut });
    }
    if (partial.timeOfDay) {
      this.post.setEnvironmentState({
        timeOfDay: partial.timeOfDay,
        inShowroom: this.showroomOpen,
      });
    }
    if (
      this.worldSettings.timeOfDay !== prevTod ||
      this.worldSettings.weather !== prevWeather ||
      Math.abs(this.worldSettings.rainIntensity - prevRain) > 0.05
    ) {
      this.markEnvironmentDirty(true);
    }
    this.sound.setMutedAndVolume(this.worldSettings.soundMuted, this.worldSettings.masterVolume);
    this.onSettingsChangedCb?.(this.tuning, this.worldSettings);
  }

  public cycleTimeAndWeather(): void {
    const steps: Array<{ timeOfDay: TimeOfDayPreset; weather: 'clear' | 'rain' }> = [
      { timeOfDay: 'golden_hour', weather: 'clear' },
      { timeOfDay: 'high_noon', weather: 'clear' },
      { timeOfDay: 'retro_sunset', weather: 'clear' },
      { timeOfDay: 'overcast_mist', weather: 'rain' },
      { timeOfDay: 'deep_dusk', weather: 'clear' },
      { timeOfDay: 'midnight_neon', weather: 'clear' },
      { timeOfDay: 'midnight_neon', weather: 'rain' },
    ];
    const curIdx = steps.findIndex(
      (s) => s.timeOfDay === this.worldSettings.timeOfDay && s.weather === this.worldSettings.weather
    );
    const next = steps[(curIdx + 1) % steps.length];
    this.updateWorldSettings(next);
  }

  private syncSkyAndWorldUniforms(dt: number): void {
    const isRaining = this.worldSettings.weather === 'rain';
    const rainFactor = isRaining ? this.worldSettings.rainIntensity : 0;
    const tel = this.physics.getTelemetry();
    const absZ = tel.position.z + this.floatingOrigin.worldOffset.z;
    const biomeW = getBiomeBlend(absZ, this.tmpWorldBiome);
    const atm = this.sky.update(
      dt,
      tel.position,
      this.worldSettings.timeOfDay,
      this.worldSettings.weather,
      this.worldSettings.rainIntensity,
      '#dfa67c',
      '#4a5d36',
      tel.inTunnel,
      !this.graphicsSettings.eyeAdaptation,
      this.cameraRig.camera.position
    );

    // Keep the directional shadow frustum tightly centered on the player car (texel-snapped)
    const activeTier = getDeviceProfile().resolvedTier;
    const isMobileTier = activeTier === 'mobile_balanced' || activeTier === 'battery_saver';
    const frustumHalf = isMobileTier
      ? PERF_BUDGET.mobile.shadowFrustumHalfM
      : PERF_BUDGET.desktop.shadowFrustumHalfM;
    const unitsPerTexel = (frustumHalf * 2) / Math.max(1, this.sky.sunLight.shadow.mapSize.x);
    const snapX = Math.round(tel.position.x / unitsPerTexel) * unitsPerTexel;
    const snapZ = Math.round(tel.position.z / unitsPerTexel) * unitsPerTexel;
    this.tmpShadowTarget.set(snapX, tel.position.y, snapZ);
    this.tmpShadowLightDir
      .copy(this.sky.sunLight.position)
      .sub(this.sky.sunLight.target.position);
    this.sky.sunLight.target.position.copy(this.tmpShadowTarget);
    this.sky.sunLight.position.copy(this.tmpShadowTarget).add(this.tmpShadowLightDir);

    const windSpeedBase =
      biomeW.coastal * 0.62 +
      biomeW.alpine * 0.48 +
      biomeW.desert * 0.54 +
      biomeW.metropolis * 0.28;
    const effectiveWetness = THREE.MathUtils.clamp(
      isRaining ? Math.max(rainFactor, this.builtWorld.wetUniforms.uWetness.value) : 0,
      0,
      1
    );
    WorldEnvironmentState.updateFrame({
      timeSec: this.isPausedPhoto ? this.realTimeSec : this.simTimeSec,
      worldOffset: this.floatingOrigin.worldOffset,
      playerPos: tel.position,
      playerVel: tel.velocity,
      playerSpeedMps: tel.speedMps,
      windSpeedBase,
      nightFactor: atm.nightFactor,
      wetness: effectiveWetness,
      sunDirection: atm.sunDir,
      sunColor: atm.sunColor,
      skyZenithColor: atm.skyZenithColor,
      skyHorizonColor: atm.skyHorizonColor,
      fogColor: atm.fogColor,
      fogDensity: atm.fogDensity,
      cloudCoverage: atm.cloudCoverage,
      cloudDensity: isRaining ? 0.96 : 0.85,
    });
    if (!this.showroomOpen) {
      const envKey = `${this.worldSettings.timeOfDay}|${this.worldSettings.weather}|${Math.round(rainFactor * 4)}`;
      if (envKey !== this.lastEnvBakeKey) {
        this.envDirty = true;
        this.envBiomeCooldownSec = 0;
      } else if (biomeW.primaryId !== this.lastEnvBiomeId && this.envBiomeCooldownSec <= 0) {
        this.envDirty = true;
      }
      this.envBiomeCooldownSec = Math.max(0, this.envBiomeCooldownSec - Math.max(0, dt));

      const hasEnvTex = this.cloudProbe.getEnvironmentTexture() !== null;
      if (
        !hasEnvTex ||
        (this.envDirty && (this.envBiomeCooldownSec <= 0 || envKey !== this.lastEnvBakeKey))
      ) {
        this.cloudProbe.capture(this.renderer, this.scene, {
          probeScene: this.sky.procedural.getEnvironmentProbeScene(),
        });
        this.lastEnvBakeKey = envKey;
        this.lastEnvBiomeId = biomeW.primaryId;
        this.envDirty = false;
        this.envBiomeCooldownSec = 15.0;
      }
    }
  }

  private registerDebugApi(): void {
    if (this.debugEnabled && !this.debugHudEl) {
      const el = document.createElement('div');
      el.id = 'apex-debug-hud';
      const prof = getDeviceProfile();
      const showPerf =
        typeof window !== 'undefined' &&
        (prof.showTelemetryPill || new URLSearchParams(window.location.search).get('perf') === '1');
      const bottomPx = !prof.isMobileHudActive && showPerf ? 46 : 4;
      const maxWidthCss = prof.isMobileHudActive ? 'min(92vw, 370px)' : '96vw';
      el.style.cssText =
        `position:fixed;bottom:${bottomPx}px;left:50%;transform:translateX(-50%);z-index:9000;pointer-events:none;background:rgba(9,13,22,0.82);color:#e2e8f0;font:600 10px/1.35 monospace;padding:4px 10px;border-radius:8px;border:1px solid rgba(148,163,184,0.35);max-width:${maxWidthCss};overflow:hidden;text-overflow:ellipsis;white-space:nowrap;`;
      this.container.appendChild(el);
      this.debugHudEl = el;
    }

    (window as unknown as Record<string, unknown>).__APEX_TEST_API__ = {
      jumpToS: (targetS: number, speedMs = 0) => {
        this.spawnCarAtSplineS(targetS, speedMs);
        const telAfter = this.physics.getTelemetry();
        this.floatingOrigin.checkAndRebase(telAfter.position);
        WorldEnvironmentState.uniforms.uWorldOffset.value.copy(this.floatingOrigin.worldOffset);
        this.roadColliders.update(telAfter.position, this.floatingOrigin.worldOffset);
        this.vfx.clearSkids();
        this.naturalWorld.reset();
        this.builtWorld.reset();
        this.livingWorld.reset();
        this.roadEvents.reset();
        this.surfaceReactionFX.reset();
        this.interactiveWaves.reset(this.renderer);
        this.markEnvironmentDirty(true);
        this.traffic.resetAround(telAfter.splineS);
        this.syncSkyAndWorldUniforms(0.016);
        const snapJump = getDeviceProfile();
        this.naturalWorld.update(
          telAfter.position,
          this.cameraRig.camera.position,
          0.016,
          this.graphicsSettings.preset,
          snapJump.budget.grassDensityScale,
          snapJump.budget.grassRadiusM
        );
        this.builtWorld.update(
          0.016,
          this.cameraRig.camera.position,
          this.worldSettings.weather === 'rain' ? this.worldSettings.rainIntensity : 0,
          this.simTimeSec
        );
        this.tmpAbsCarPos.copy(telAfter.position).add(WorldEnvironmentState.uniforms.uWorldOffset.value);
        this.tmpEulerCar.setFromQuaternion(telAfter.quaternion, 'YXZ');
        this.roadEvents.update(
          0.016,
          telAfter.splineS,
          this.tmpAbsCarPos,
          telAfter.velocity,
          this.tmpEulerCar.y,
          WorldEnvironmentState.uniforms.uWorldOffset.value,
          this.sky.getNightFactor()
        );
        this.livingWorld.update(
          0.016,
          this.tmpAbsCarPos,
          WorldEnvironmentState.uniforms.uWorldOffset.value,
          this.sky.getNightFactor(),
          snapJump.budget.grassDensityScale
        );
        this.emitTelemetryNow();
      },
      setWorld: (opts: {
        timeOfDay?: TimeOfDayPreset;
        weather?: 'clear' | 'rain';
        rainIntensity?: number;
      }) => {
        this.updateWorldSettings(opts);
        this.syncSkyAndWorldUniforms(0.016);
      },
      setCamera: (mode: CameraMode) => {
        this.exitPhotoMode();
        this.cameraCtrl.setMode(mode, true);
        this.emitTelemetryNow();
      },
      getTrafficInfo: () => this.traffic.getObstacles(),
    };

    // Apply optional URL test parameters (?s=...&speed=...&tod=...&weather=...&cam=...&debug=1)
    const params = new URLSearchParams(window.location.search);
    const todParam = params.get('tod') as TimeOfDayPreset | null;
    const weatherParam = params.get('weather') as 'clear' | 'rain' | null;
    const camParam = params.get('cam') as CameraMode | null;
    const sParam = Number(params.get('s'));
    const speedParam = Number(params.get('speed'));

    if (
      todParam &&
      [
        'golden_hour',
        'high_noon',
        'retro_sunset',
        'overcast_mist',
        'deep_dusk',
        'midnight_neon',
      ].includes(todParam)
    ) {
      this.updateWorldSettings({ timeOfDay: todParam });
    }
    if (weatherParam === 'clear' || weatherParam === 'rain') {
      this.updateWorldSettings({ weather: weatherParam });
    }
    if (camParam && ['chase', 'hood', 'cockpit', 'orbit'].includes(camParam)) {
      this.cameraCtrl.setMode(camParam, true);
    }
    if (Number.isFinite(sParam) && sParam > 0) {
      const api = (window as unknown as Record<string, { jumpToS: (s: number, v?: number) => void }>).__APEX_TEST_API__;
      api.jumpToS(sParam, Number.isFinite(speedParam) && speedParam > 0 ? speedParam : 0);
    }
  }

  public cycleCamera(): CameraMode {
    this.exitPhotoMode();
    const mode = this.cameraCtrl.cycleDriveCamera();
    this.emitTelemetryNow();
    return mode === 'orbit' ? 'photo' : mode;
  }

  public toggleHeadlights(): void {
    if (this.isPausedPhoto) {
      this.updatePhotoSettings({ headlightsOn: !this.photoSettings.headlightsOn });
      return;
    }
    this.headlightsManualOverride = !this.isHeadlightsActive();
    this.emitTelemetryNow();
  }

  private exitPhotoMode(): void {
    if (!this.isPausedPhoto) return;
    this.isPausedPhoto = false;
    this.photoController.exit();
    this.cameraCtrl.setExternalPhotoControl(false);
    if (this.cameraCtrl.mode === 'photo') {
      this.cameraCtrl.togglePhotoMode();
    }
    this.post.setPhotoModeState(false, this.photoSettings);
  }

  public togglePhotoMode(): boolean {
    if (this.isPausedPhoto) {
      this.exitPhotoMode();
    } else {
      this.isPausedPhoto = true;
      if (this.cameraCtrl.mode !== 'photo') {
        this.cameraCtrl.togglePhotoMode();
      }
      this.cameraCtrl.setExternalPhotoControl(true);
      const telPhoto = this.physics.getTelemetry();
      this.photoController.enter(
        telPhoto.position,
        telPhoto.quaternion,
        this.isHeadlightsActive()
      );
      this.photoSettings = this.photoController.getSettings();
      this.post.setPhotoModeState(true, this.photoSettings);
      this.notifyGraphicsChanged();
    }
    this.emitTelemetryNow();
    return this.isPausedPhoto;
  }

  private async initBlenderAssets(): Promise<void> {
    const registry = BlenderAssetRegistry.instance;

    // 1. Load Hero Player Supercar first for immediate visual upgrade
    const playerCar = await registry.loadPlayerCar();
    if (playerCar && !this.customCar) {
      this.supercar.setCustomModel(playerCar.group);
      const anchors = playerCar.entry.anchors;
      if (anchors?.cockpitCam) {
        this.supercar.cockpitAnchorLocal.set(
          anchors.cockpitCam[0],
          anchors.cockpitCam[1] - 0.345,
          anchors.cockpitCam[2]
        );
      }
      if (anchors?.hoodCam) {
        this.supercar.hoodAnchorLocal.set(
          anchors.hoodCam[0],
          anchors.hoodCam[1] - 0.345,
          anchors.hoodCam[2]
        );
      }
      if (anchors?.exhausts && anchors.exhausts.length >= 2) {
        const leftEx = anchors.exhausts[0];
        const rightEx = anchors.exhausts[anchors.exhausts.length - 1];
        this.supercar.exhaustPositionsLocal[0].set(leftEx[0], leftEx[1] - 0.345, leftEx[2]);
        this.supercar.exhaustPositionsLocal[1].set(rightEx[0], rightEx[1] - 0.345, rightEx[2]);
      }
      this.modularKit?.apply(this.customization, this.tuning.rideHeightOffset);
      this.customizationDirty = false;
    }

    // 2. Preload remaining 40 assets and upgrade all world systems sequentially
    await registry.preloadAll();

    this.traffic.upgradeWithBlenderAssets(registry);
    this.naturalWorld.trees.upgradeWithBlenderAssets(registry);
    this.naturalWorld.geology.upgradeWithBlenderAssets(registry);
    this.builtWorld.propsSystem.upgradeWithBlenderAssets(registry);
    this.builtWorld.landmarksSystem.upgradeWithBlenderAssets(registry);
    this.roadEvents.upgradeWithBlenderAssets(registry);
    this.modularKit?.apply(this.customization, this.tuning.rideHeightOffset);
    this.stripNonShadowCasters(this.scene);

    const curS = this.physics.getTelemetry().splineS;
    this.traffic.resetAround(curS);
    (window as unknown as Record<string, unknown>).__APEX_BLENDER_READY__ = true;
  }

  public async loadCustomCarFile(file: File): Promise<string> {
    const loaded = await loadCustomGlbCar(file);
    if (this.customCar) {
      this.customCar.dispose();
    }
    this.customCar = loaded;
    this.supercar.setCustomModel(loaded.group);
    this.stripNonShadowCasters(loaded.group);
    this.emitTelemetryNow();
    return loaded.name;
  }

  public clearCustomCar(): void {
    if (this.customCar) {
      this.supercar.setCustomModel(null);
      this.customCar.dispose();
      this.customCar = null;
      this.emitTelemetryNow();
    }
  }

  public captureScreenshot(): void {
    this.post.downloadHighResPng(`apex-infinite-${Date.now()}.png`, this.scene, this.cameraRig.camera);
  }

  private spawnCarAtSplineS(s: number, speedMs = 0): void {
    this.spline.ensureAhead(s + 900);
    const sp = this.spline.sampleAtS(s);
    const lanePos = this.tmpSpawnPos.copy(sp.pos).addScaledVector(sp.right, 2.2);
    this.roadColliders.update(lanePos, this.floatingOrigin.worldOffset);
    this.physics.resetAtSplinePose(
      lanePos,
      sp.tangent,
      sp.normal,
      this.floatingOrigin.worldOffset,
      speedMs
    );
    this.carVisualSync.reset();
    const tel = this.physics.getTelemetry();
    this.carVisualSync.update({
      dt: 1 / 60,
      timeSec: this.simTimeSec,
      telemetry: tel,
      tuning: this.tuning,
      customization: this.customization,
      steerInput: 0,
      brakeInput: 0,
      headlightsOn: this.isHeadlightsActive(),
      nightFactor: this.sky.getNightFactor(),
      rainFactor: this.worldSettings.weather === 'rain' ? this.worldSettings.rainIntensity : 0,
      wetness: this.builtWorld.wetUniforms.uWetness.value,
      splineY: sp.pos.y,
      fogColor: this.sky.fog.color,
      isPhotoMode: false,
    });
    this.cameraCtrl.snapToTarget({
      position: tel.position,
      quaternion: tel.quaternion,
      velocity: tel.velocity,
      speedMs,
      rpmNorm: 0,
      driftAngleDeg: 0,
      steering: 0,
      nitrousActive: false,
      pitchRad: tel.pitchRad,
      rollRad: tel.rollRad,
      cockpitAnchorLocal: this.supercar.cockpitAnchorLocal,
      hoodAnchorLocal: this.supercar.hoodAnchorLocal,
    });
  }

  public resetCar(): void {
    const s = Math.max(20, this.physics.getTelemetry().splineS);
    this.spawnCarAtSplineS(s);
    this.vfx.clearSkids();
    this.livingWorld.reset();
    this.roadEvents.reset();
    this.surfaceReactionFX.reset();
    this.interactiveWaves.reset(this.renderer);
    this.traffic.resetAround(s);
    this.activeDriftScore = 0;
    this.comboMultiplier = 1.0;
    this.emitTelemetryNow();
  }

  private isHeadlightsActive(): boolean {
    if (this.headlightsManualOverride !== null) return this.headlightsManualOverride;
    return (
      this.sky.getNightFactor() > 0.32 ||
      this.physics.getTelemetry().inTunnel ||
      this.worldSettings.weather === 'rain'
    );
  }

  private pushEvent(label: string, points: number, tone: ScoreEventItem['tone']): void {
    this.eventFeed.unshift({
      id: this.eventSeq++,
      label,
      points: Math.round(points),
      tone,
      timestamp: performance.now(),
    });
    if (this.eventFeed.length > 4) {
      this.eventFeed.length = 4;
    }
  }

  public start(): void {
    this.isRunningWanted = true;
    const isHiddenNow = typeof document !== 'undefined' && document.hidden;
    if (this.rafId || this.rendererOptimizer.isPaused() || isHiddenNow) return;
    this.lastFrameMs = performance.now();
    const tick = (nowMs: number) => {
      const hidden = typeof document !== 'undefined' && document.hidden;
      if (this.rendererOptimizer.isPaused() || hidden) {
        this.rafId = 0;
        this.lastFrameMs = 0;
        return;
      }
      this.rafId = requestAnimationFrame(tick);

      let frameDeltaMs: number;
      if (this.justResumed || this.lastFrameMs <= 0) {
        this.justResumed = false;
        frameDeltaMs = 16.67;
      } else {
        frameDeltaMs = Math.max(0.5, nowMs - this.lastFrameMs);
      }
      const rawDt = Math.min(0.05, frameDeltaMs / 1000);
      this.lastFrameMs = nowMs;

      this.rendererOptimizer.recordFrameTime(Math.min(100, frameDeltaMs));

      // FPS counter
      this.fpsFrames++;
      this.fpsTimer += rawDt;
      if (this.fpsTimer >= 0.5) {
        this.currentFps = Math.round(this.fpsFrames / this.fpsTimer);
        this.fpsFrames = 0;
        this.fpsTimer = 0;
      }

      this.stepFrame(rawDt);
    };
    this.rafId = requestAnimationFrame(tick);
  }

  private stepFrame(dt: number): void {
    const isRaining = this.worldSettings.weather === 'rain';
    this.realTimeSec += dt;

    if (this.showroomOpen && this.showroom) {
      this.sound.update(this.pausedAudioScratch);

      this.supercar.root.position.copy(this.showroom.carOrigin);
      this.supercar.root.quaternion.identity();
      this.paintAndRain.setParams({
        timeSec: this.realTimeSec,
        speedMs: 0,
        isRaining: false,
        rainIntensity: 0,
        rainBeading: false,
        paintFinish: this.customization.paintFinish,
        nightFactor: 0.25,
        sunColor: this.studioSunColor,
        cameraMode: 'chase',
      });
      this.showroom.update(dt, this.showroom.carOrigin.y);
      this.post.update({
        speedKmh: 0,
        nitrousActive: false,
        inTunnel: false,
        isRaining: false,
        rainIntensity: 0,
        timeSec: this.realTimeSec,
        timeOfDay: this.worldSettings.timeOfDay,
        inShowroom: true,
        isPhotoMode: false,
      });
      this.post.render(this.showroom.scene, this.showroom.camera, dt, false, false, 0);
      this.renderFrameCount++;

      const dbgShowroom = this.debugShowroomState;
      dbgShowroom.frame = this.renderFrameCount;
      dbgShowroom.showroomPreset = this.showroomPreset;
      dbgShowroom.bodyKit = this.customization.bodyKit;
      dbgShowroom.rearWing = this.customization.rearWing;
      dbgShowroom.wheelStyle = this.customization.wheelStyle;
      dbgShowroom.paintColor = this.customization.paintColor;
      dbgShowroom.paintFinish = this.customization.paintFinish;
      if (this.debugEnabled && this.renderFrameCount % 30 === 0) {
        dbgShowroom.canvasCount = document.querySelectorAll('canvas').length;
        dbgShowroom.glError = this.renderer.getContext().getError();
      }
      (window as unknown as Record<string, unknown>).__APEX_DEBUG__ = dbgShowroom;

      this.telemetryTimer += dt;
      if (this.telemetryTimer >= 0.033) {
        this.telemetryTimer = 0;
        this.emitTelemetryNow();
      }
      return;
    }

    const devProfile = getDeviceProfile();
    if (!this.isPausedPhoto) {
      this.simTimeSec += dt;

      const curTel = this.physics.getTelemetry();
      const rawInputs = this.input.sample(dt, curTel.speedMps);
      const launchGated = this.modeManager.isLaunchGated();
      const throttleIn = launchGated ? 0 : rawInputs.throttle;
      const brakeIn = launchGated ? 1 : rawInputs.brake;
      const steerIn = launchGated ? 0 : rawInputs.steer;
      const handbrakeIn = launchGated ? true : rawInputs.handbrake;
      const nitrousIn = launchGated ? false : rawInputs.nitrous;
      this.lastThrottle = throttleIn;
      this.lastBrake = brakeIn;
      this.lastSteering = steerIn;
      this.lastHandbrake = handbrakeIn;

      this.vehicleInputScratch.throttle = throttleIn;
      this.vehicleInputScratch.brake = brakeIn;
      this.vehicleInputScratch.steer = steerIn;
      this.vehicleInputScratch.handbrake = handbrakeIn;
      this.vehicleInputScratch.nitro = nitrousIn;
      this.vehicleInputScratch.reset = Boolean(rawInputs.reset);

      // Sync road corridor colliders + kinematic NPC obstacle boxes before stepping cannon-es world
      this.roadColliders.update(curTel.position, this.floatingOrigin.worldOffset);
      this.traffic.fillColliderObstacles(
        curTel.position,
        this.trafficObstacleList,
        this.trafficObstaclePool,
        190
      );
      this.roadColliders.syncTrafficObstacles(this.trafficObstacleList);

      this.physics.setWetness(this.builtWorld.wetUniforms.uWetness.value);
      const tel = this.physics.step(
        dt,
        this.vehicleInputScratch,
        this.floatingOrigin.worldOffset,
        this.tuning,
        true
      );
      const dtOut = this.physics.getPowertrain().getState();

      if (tel.backfire) {
        this.backfirePulse = 1.0;
        this.sound.triggerBackfire();
      } else {
        this.backfirePulse = dtOut.backfirePulse;
      }
      if (tel.bov) {
        this.bovPulse = 1.0;
        this.sound.triggerBovFlutter();
      } else {
        this.bovPulse = dtOut.bovPulse;
      }
      if (tel.collisionImpulse > 2.2) {
        this.sound.triggerCollision(tel.collisionImpulse);
        this.activeDriftScore = 0;
        this.comboMultiplier = 1.0;
        if (this.tuning.mechanicalWear) {
          this.physics.mechanicalHealth = Math.max(
            0.2,
            this.physics.mechanicalHealth - tel.collisionImpulse * 0.004
          );
        }
      }

      // Floating-Origin 1,000m world rebasing check
      this.floatingOrigin.checkAndRebase(tel.position);
      WorldEnvironmentState.uniforms.uWorldOffset.value.copy(this.floatingOrigin.worldOffset);

      // Update atmosphere, sky dome & shared world environment uniforms first
      this.syncSkyAndWorldUniforms(dt);

      // Update natural & built world streaming chunks
      this.naturalWorld.update(
        tel.position,
        this.cameraRig.camera.position,
        dt,
        this.graphicsSettings.preset,
        devProfile.budget.grassDensityScale,
        devProfile.budget.grassRadiusM
      );
      this.builtWorld.update(
        dt,
        this.cameraRig.camera.position,
        isRaining ? this.worldSettings.rainIntensity : 0,
        this.simTimeSec
      );

      const wOffCur = WorldEnvironmentState.uniforms.uWorldOffset.value;
      const nightCur = this.sky.getNightFactor();
      this.tmpAbsCarPos.copy(tel.position).add(wOffCur);
      this.tmpEulerCar.setFromQuaternion(tel.quaternion, 'YXZ');
      this.livingWorld.update(
        dt,
        this.tmpAbsCarPos,
        wOffCur,
        nightCur,
        devProfile.budget.grassDensityScale
      );
      this.roadEvents.update(
        dt,
        tel.splineS,
        this.tmpAbsCarPos,
        tel.velocity,
        this.tmpEulerCar.y,
        wOffCur,
        nightCur
      );

      // Update AI traffic & detect near-misses / slipstreaming / knock reactions
      this.tmpFwd.set(0, 0, -1).applyQuaternion(tel.quaternion);
      this.tmpRight.set(1, 0, 0).applyQuaternion(tel.quaternion);
      const tr = this.traffic.update(
        dt,
        tel.splineS,
        tel.position,
        tel.velocity,
        this.tmpFwd,
        this.tmpRight,
        tel.speedMps,
        this.spline
      );

      if (tr.collisionImpulse > 0) {
        if (tel.collisionImpulse <= 2.2) {
          this.sound.triggerCollision(tr.collisionImpulse);
        }
        this.activeDriftScore = 0;
        this.comboMultiplier = 1.0;
        if (this.tuning.mechanicalWear) {
          this.physics.mechanicalHealth = Math.max(
            0.2,
            this.physics.mechanicalHealth - tr.collisionImpulse * 0.005
          );
        }
      }

      this.lastMinimapTraffic = tr.minimapDots;
      if (tr.slipstreamStrength > 0.25) {
        this.physics.addNitrous(dt * 8.5 * tr.slipstreamStrength);
      }

      if (this.activeDriftScore > this.lastBestDriftForRun) {
        this.lastBestDriftForRun = this.activeDriftScore;
      }

      const wheelsTelemetry = this.carVisualSync.getWheelTelemetry();
      const modeStep = this.modeManager.update({
        dt,
        simTimeSec: this.simTimeSec,
        playerS: tel.splineS,
        playerPos: tel.position,
        playerVel: tel.velocity,
        playerQuat: tel.quaternion,
        playerSpeedMs: tel.speedMps,
        playerSteerAngle: wheelsTelemetry[0]?.steerAngleRad ?? tel.steerAngle,
        playerPitchRad: tel.pitchRad,
        playerRollRad: tel.rollRad,
        activeDriftScore: this.lastBestDriftForRun,
        spline: this.spline,
        traffic: this.traffic.getObstacles(),
        nightFactor: this.sky.getNightFactor(),
        isRaining,
        inTunnel: tel.inTunnel,
      });
      this.modeState = modeStep.snapshot;

      if (modeStep.rivalCollisionImpulse > 0) {
        const chBody = this.physics.getChassisBody();
        chBody.position.x += modeStep.rivalCollisionOffset.x;
        chBody.position.y += modeStep.rivalCollisionOffset.y;
        chBody.position.z += modeStep.rivalCollisionOffset.z;
        chBody.velocity.x += modeStep.rivalCollisionVelDelta.x;
        chBody.velocity.y += modeStep.rivalCollisionVelDelta.y;
        chBody.velocity.z += modeStep.rivalCollisionVelDelta.z;
        this.sound.triggerCollision(modeStep.rivalCollisionImpulse);
        this.activeDriftScore = 0;
        this.comboMultiplier = 1.0;
        if (this.tuning.mechanicalWear) {
          this.physics.mechanicalHealth = Math.max(
            0.2,
            this.physics.mechanicalHealth - modeStep.rivalCollisionImpulse * 0.006
          );
        }
      }

      this.lastSlipstreamStrength = Math.max(tr.slipstreamStrength, modeStep.rivalSlipstream);
      this.physics.setSlipstreamBoost(this.lastSlipstreamStrength);
      if (modeStep.rivalSlipstream > 0.25) {
        this.physics.addNitrous(dt * 8.5 * modeStep.rivalSlipstream);
      }

      if (modeStep.checkpointClearedEvent) {
        const cp = modeStep.checkpointClearedEvent;
        this.pushEvent(`CHECKPOINT ${cp.index}/${cp.total} • ${cp.speedTrapKmh} KM/H`, 250, 'drift');
      }

      for (const nm of tr.nearMissEvents) {
        this.nearMissCount += 1;
        this.comboMultiplier = Math.min(5.0, this.comboMultiplier + 0.25);
        this.comboDecayTimer = 5.5;
        const pts = Math.round((150 + nm.speedKmh * 1.4) * this.comboMultiplier);
        this.score += pts;
        this.physics.addNitrous(14);
        this.sound.triggerNearMissWhoosh(nm.pan, nm.speedKmh);
        this.pushEvent(`NEAR MISS • ${Math.round(nm.speedKmh)} KM/H`, pts, 'nearmiss');
      }

      // Drift scoring & Nitrous recharge
      if (tel.isDrifting) {
        const angleBoost = Math.min(2.5, Math.abs(tel.driftAngleDeg) / 22);
        const driftRate = tel.speedMps * 4.5 * angleBoost;
        this.activeDriftScore += driftRate * dt;
        this.comboDecayTimer = 4.2;
        this.physics.addNitrous(dt * 10.5 * angleBoost);
      } else if (this.activeDriftScore > 40) {
        const banked = Math.round(this.activeDriftScore * this.comboMultiplier);
        this.score += banked;
        this.comboMultiplier = Math.min(5.0, this.comboMultiplier + 0.2);
        this.pushEvent('DRIFT BANKED', banked, 'drift');
        this.activeDriftScore = 0;
      } else {
        this.activeDriftScore = 0;
      }

      if (this.comboDecayTimer > 0) {
        this.comboDecayTimer -= dt;
      } else {
        this.comboMultiplier = Math.max(1.0, this.comboMultiplier - dt * 0.4);
      }

      // High-speed milestone tracking
      const speedKmh = tel.speedKmh;
      if (speedKmh > this.topSpeedKmh) this.topSpeedKmh = speedKmh;

      const rainFactor = isRaining ? this.worldSettings.rainIntensity : 0;
      const nightFactor = this.sky.getNightFactor();
      const headlightsActive = this.isHeadlightsActive();
      const roadWetness = this.builtWorld.wetUniforms.uWetness.value;
      const roadSample = this.spline.sampleAtS(tel.splineS);

      if (this.customizationDirty && this.modularKit) {
        this.modularKit.apply(this.customization, this.tuning.rideHeightOffset);
        this.customizationDirty = false;
      }

      // Sync visual chassis/wheel rigs, steering wheel, active aero, contact shadows, VFX, tire spray & surface FX
      this.carVisualSync.update({
        dt,
        timeSec: this.simTimeSec,
        telemetry: tel,
        tuning: this.tuning,
        customization: this.customization,
        steerInput: steerIn,
        brakeInput: brakeIn,
        headlightsOn: headlightsActive,
        nightFactor,
        rainFactor,
        wetness: roadWetness,
        splineY: roadSample.pos.y,
        fogColor: this.sky.fog.color,
        isPhotoMode: false,
      });

      // Drain hydrodynamics wake impulses & ocean/puddle splash bursts into InteractiveWaveSim & TireSpraySystem
      this.frameWaveImpulses.length = 0;
      this.frameWaterSpray.length = 0;
      this.physics.drainWaterEffects(this.frameWaveImpulses, this.frameWaterSpray);

      const wOff = this.floatingOrigin.worldOffset;
      const syncedWheels = this.carVisualSync.getWheelTelemetry();
      if (isRaining && !tel.inTunnel && tel.speedMps > 9.0) {
        for (let wi = 0; wi < 4 && this.frameWaveImpulses.length < 24; wi++) {
          const wt = syncedWheels[wi];
          if (wt.grounded && wt.surface === 'wet_asphalt') {
            const imp = this.waveImpulseScratchPool[wi];
            imp.absX = wt.contactX + wOff.x;
            imp.absZ = wt.contactZ + wOff.z;
            imp.radiusM = 0.44;
            imp.strength = THREE.MathUtils.clamp(0.06 + tel.speedMps * 0.0042, 0.06, 0.24);
            this.frameWaveImpulses.push(imp);
          }
        }
      }
      this.traffic.collectWaveImpulses(
        tel.position.x + wOff.x,
        tel.position.z + wOff.z,
        wOff,
        this.frameWaveImpulses,
        24
      );
      this.interactiveWaves.step(
        this.renderer,
        dt,
        tel.position.x + wOff.x,
        tel.position.z + wOff.z,
        this.frameWaveImpulses
      );
      for (let si = 0; si < this.frameWaterSpray.length; si++) {
        const spEvt = this.frameWaterSpray[si];
        this.tireSpray.emitSplashBurst(spEvt.pos, spEvt.vel, spEvt.intensity);
      }
      this.frameWaveImpulses.length = 0;
      this.frameWaterSpray.length = 0;

      this.rain.update(
        dt,
        isRaining,
        this.worldSettings.rainIntensity,
        tel.inTunnel,
        tel.position,
        tel.velocity
      );

      this.paintAndRain.setParams({
        timeSec: this.simTimeSec,
        speedMs: tel.speedMps,
        isRaining,
        rainIntensity: this.worldSettings.rainIntensity,
        rainBeading: this.graphicsSettings.rainBeading,
        paintFinish: this.customization.paintFinish,
        nightFactor,
        sunColor: this.sky.sunLight.color,
        cameraMode: this.cameraCtrl.getCameraModeForTelemetry(),
      });

      // Audio synthesizer frame update
      this.audioBuildOptsScratch.throttle = throttleIn;
      this.audioBuildOptsScratch.paused = false;
      this.audioBuildOptsScratch.isWet = isRaining && !tel.inTunnel;
      this.audioBuildOptsScratch.isRaining = isRaining;
      this.audioBuildOptsScratch.rainIntensity = this.worldSettings.rainIntensity;
      this.audioBuildOptsScratch.surface = tel.primarySurface;
      buildAudioFrameInput(
        tel,
        dtOut,
        this.audioBuildOptsScratch,
        this.audioFrameScratch
      );
      this.sound.update(this.audioFrameScratch);

      // Biome Banner check
      const biomeBlend = sampleBiomeBlend(tel.splineS);
      if (biomeBlend.primary.id !== this.lastBiomeId) {
        this.lastBiomeId = biomeBlend.primary.id;
        this.biomeBanner = biomeBlend.primary.name;
        this.biomeBannerTimer = 4.0;
      }
      if (this.biomeBannerTimer > 0) {
        this.biomeBannerTimer -= dt;
        if (this.biomeBannerTimer <= 0) this.biomeBanner = null;
      }
    } else {
      // Photo mode paused audio silence + live hero pose / aperture / weather updates
      const telPhoto = this.physics.getTelemetry();
      this.sound.update(this.pausedAudioScratch);

      this.syncSkyAndWorldUniforms(dt);
      this.builtWorld.update(
        0,
        this.cameraRig.camera.position,
        isRaining ? this.worldSettings.rainIntensity : 0,
        this.realTimeSec
      );
      this.naturalWorld.update(
        telPhoto.position,
        this.cameraRig.camera.position,
        dt,
        this.graphicsSettings.preset,
        devProfile.budget.grassDensityScale,
        devProfile.budget.grassRadiusM
      );
      const photoPose = this.photoController.getCarPoseState(this.realTimeSec);
      this.carVisualSync.update({
        dt,
        timeSec: this.realTimeSec,
        telemetry: telPhoto,
        tuning: this.tuning,
        customization: this.customization,
        brakeInput: this.lastBrake,
        nightFactor: this.sky.getNightFactor(),
        rainFactor: isRaining ? this.worldSettings.rainIntensity : 0,
        wetness: this.builtWorld.wetUniforms.uWetness.value,
        isPhotoMode: true,
        photoSettings: this.photoSettings,
      });

      this.paintAndRain.setParams({
        timeSec: this.realTimeSec,
        speedMs: Math.max(telPhoto.speedMps, photoPose.shutterBlurFactor * 35),
        isRaining,
        rainIntensity: this.worldSettings.rainIntensity,
        rainBeading: this.graphicsSettings.rainBeading,
        paintFinish: this.customization.paintFinish,
        nightFactor: this.sky.getNightFactor(),
        sunColor: this.sky.sunLight.color,
        cameraMode: 'photo',
      });
    }

    const telNow = this.physics.getTelemetry();
    if (this.isPausedPhoto) {
      this.photoController.update(dt, telNow.position, telNow.quaternion);
      this.photoSettings = this.photoController.getSettings();
    } else {
      this.cameraCtrl.update(
        dt,
        {
          telemetry: telNow,
          steerInput: this.lastSteering,
          surface: telNow.primarySurface,
          cockpitAnchorLocal: this.supercar.cockpitAnchorLocal,
          hoodAnchorLocal: this.supercar.hoodAnchorLocal,
        },
        this.simTimeSec
      );
    }
    this.sky.procedural.skyMesh.position.set(
      this.cameraRig.camera.position.x,
      0,
      this.cameraRig.camera.position.z
    );
    this.clouds.renderHalfResAndUpdate(this.renderer, this.cameraRig.camera, dt);

    const nightFactorNow = this.sky.getNightFactor();
    this.volumetric.update({
      timeSec: this.realTimeSec,
      playerS: telNow.splineS,
      playerPos: telNow.position,
      cameraPos: this.cameraRig.camera.position,
      spline: this.spline,
      sunDirection: this.sky.sunDirection,
      sunColor: this.sky.sunLight.color,
      fogColor: this.sky.fog.color,
      nightFactor: nightFactorNow,
      rainFactor: isRaining ? this.worldSettings.rainIntensity : 0,
      inTunnel: telNow.inTunnel,
      enabled: this.graphicsSettings.volumetricFog,
      sceneFog: this.sky.fog,
    });

    const isMobileTierNow =
      devProfile.resolvedTier === 'mobile_balanced' ||
      devProfile.resolvedTier === 'battery_saver';
    const platformBudgetNow = isMobileTierNow ? PERF_BUDGET.mobile : PERF_BUDGET.desktop;
    const roadWetnessNow = this.builtWorld.wetUniforms.uWetness.value;
    if (
      platformBudgetNow.usePlanarSceneRerender &&
      devProfile.budget.planarReflections &&
      this.graphicsSettings.planarReflections &&
      roadWetnessNow > 0.02
    ) {
      const roadSampleNow = this.spline.sampleAtS(telNow.splineS);
      this.reflectionHideObjs.length = 0;
      collectMeshesByMaterial(
        this.builtWorld.roadSystem.container,
        this.builtWorld.roadMaterial,
        this.reflectionHideObjs
      );
      this.planarReflection.render(
        this.renderer,
        this.scene,
        this.cameraRig.camera,
        roadSampleNow.pos,
        roadSampleNow.normal,
        this.reflectionHideObjs
      );
      setWetAsphaltReflection(
        this.builtWorld.wetUniforms,
        this.planarReflection.texture,
        this.planarReflection.textureMatrix,
        0.92,
        1.0,
        1.0,
        nightFactorNow
      );
    } else {
      setWetAsphaltReflection(
        this.builtWorld.wetUniforms,
        null,
        this.planarReflection.textureMatrix,
        0.0,
        1.0,
        1.0,
        nightFactorNow
      );
    }

    const cullMaxDistSq =
      devProfile.resolvedTier === 'battery_saver'
        ? 450 * 450
        : devProfile.resolvedTier === 'mobile_balanced'
          ? 720 * 720
          : 1500 * 1500;
    this.rendererOptimizer.cullHierarchy(this.cameraRig.camera, this.cullRoots, cullMaxDistSq);

    this.post.update({
      speedKmh: telNow.speedKmh,
      nitrousActive: telNow.nitrousActive,
      inTunnel: telNow.inTunnel,
      isRaining,
      rainIntensity: this.worldSettings.rainIntensity,
      timeSec: this.realTimeSec,
      timeOfDay: this.worldSettings.timeOfDay,
      inShowroom: false,
      isPhotoMode: this.isPausedPhoto,
      photoSettings: this.photoSettings,
    });
    this.post.render(
      this.scene,
      this.cameraRig.camera,
      dt,
      telNow.inTunnel,
      isRaining,
      this.worldSettings.rainIntensity
    );
    this.renderFrameCount++;

    const natStats = this.naturalWorld.getDebugStats();
    const builtStats = this.builtWorld.getDebugStats();
    const cloudStats = this.clouds.getDebugStats();
    const livingStats = this.livingWorld.getDebugStats();
    const roadEventStats = this.roadEvents.getDebugStats();
    const trafficDc = this.traffic.getDrawCallCount();
    const worldDrawCalls =
      natStats.totalNaturalDrawCalls + builtStats.totalBuiltWorldDrawCalls + trafficDc;
    const perfMetrics = this.rendererOptimizer.getMetrics();

    const camPos = this.cameraRig.camera.position;
    this.debugCamPosArr[0] = Math.round(camPos.x * 100) * 0.01;
    this.debugCamPosArr[1] = Math.round(camPos.y * 100) * 0.01;
    this.debugCamPosArr[2] = Math.round(camPos.z * 100) * 0.01;
    this.debugCarPosArr[0] = Math.round(telNow.position.x * 100) * 0.01;
    this.debugCarPosArr[1] = Math.round(telNow.position.y * 100) * 0.01;
    this.debugCarPosArr[2] = Math.round(telNow.position.z * 100) * 0.01;
    this.debugWorldOffsetArr[0] = Math.round(this.floatingOrigin.worldOffset.x * 10) * 0.1;
    this.debugWorldOffsetArr[1] = Math.round(this.floatingOrigin.worldOffset.y * 10) * 0.1;
    this.debugWorldOffsetArr[2] = Math.round(this.floatingOrigin.worldOffset.z * 10) * 0.1;

    const dbgDrive = this.debugDriveState;
    dbgDrive.frame = this.renderFrameCount;
    dbgDrive.fps = Math.round(this.currentFps * 10) * 0.1;
    dbgDrive.camMode = this.cameraCtrl.getCameraModeForTelemetry();
    dbgDrive.camPos = this.debugCamPosArr;
    dbgDrive.carPos = this.debugCarPosArr;
    dbgDrive.worldOffset = this.debugWorldOffsetArr;
    dbgDrive.splineS = Math.round(telNow.splineS * 10) * 0.1;
    dbgDrive.biome = natStats.biomePrimary;
    dbgDrive.speedKmh = Math.round(telNow.speedKmh * 10) * 0.1;
    dbgDrive.gear = telNow.gearLabel;
    dbgDrive.timeOfDay = this.worldSettings.timeOfDay;
    dbgDrive.weather = this.worldSettings.weather;
    dbgDrive.paintColor = this.tuning.paintColor;
    dbgDrive.paintFinish = this.tuning.paintFinish;
    dbgDrive.resolvedTier = devProfile.resolvedTier;
    dbgDrive.mobileHudActive = devProfile.isMobileHudActive;
    dbgDrive.dynamicRenderScale = devProfile.dynamicRenderScale;
    dbgDrive.effectiveDpr = this.renderer.getPixelRatio();
    dbgDrive.worldDrawCalls = worldDrawCalls;
    dbgDrive.rendererCalls = this.renderer.info.render.calls;
    dbgDrive.rendererTriangles = this.renderer.info.render.triangles;
    dbgDrive.geometries = this.renderer.info.memory.geometries;
    dbgDrive.textures = this.renderer.info.memory.textures;
    dbgDrive.natStats = natStats;
    dbgDrive.builtStats = builtStats;
    dbgDrive.cloudStats = cloudStats;
    dbgDrive.livingStats = livingStats;
    dbgDrive.roadEventStats = roadEventStats;
    dbgDrive.waterDepthM = Math.round((telNow.waterDepthM ?? 0) * 100) * 0.01;
    dbgDrive.aquaplaneFactor = Math.round((telNow.aquaplaneFactor ?? 0) * 100) * 0.01;
    dbgDrive.isSubmerged = telNow.isWaterSubmerged ?? false;
    dbgDrive.isHydroLocked = telNow.isHydroLocked ?? false;
    dbgDrive.trafficDrawCalls = trafficDc;
    if (this.debugEnabled && this.renderFrameCount % 30 === 0) {
      dbgDrive.canvasCount = document.querySelectorAll('canvas').length;
      dbgDrive.glError = this.renderer.getContext().getError();
    }
    (window as unknown as Record<string, unknown>).__APEX_DEBUG__ = dbgDrive;

    if (this.debugHudEl && this.renderFrameCount % 6 === 0) {
      const glErr = dbgDrive.glError;
      const pitchDeg = (telNow.pitchRad * 57.2958).toFixed(1);
      const rollDeg = (telNow.rollRad * 57.2958).toFixed(1);
      this.debugHudEl.textContent =
        `FPS:${this.currentFps.toFixed(0)} (${perfMetrics.frameMs.toFixed(1)}ms) | Tier:${devProfile.resolvedTier} DPR:${this.renderer.getPixelRatio().toFixed(2)} | GLDraws:${this.renderer.info.render.calls} Tris:${this.renderer.info.render.triangles} WorldDC:${worldDrawCalls} | Pos(${telNow.position.x.toFixed(1)},${telNow.position.y.toFixed(2)},${telNow.position.z.toFixed(1)}) PR(${pitchDeg},${rollDeg}) S:${telNow.splineS.toFixed(1)} | Geos:${this.renderer.info.memory.geometries} Tex:${this.renderer.info.memory.textures} GL:${glErr}`;
    }

    // Emit HUD telemetry at ~30Hz
    this.telemetryTimer += dt;
    if (this.telemetryTimer >= 0.033) {
      this.telemetryTimer = 0;
      this.emitTelemetryNow();
    }
  }

  private buildMinimapPoints(): MinimapSample[] {
    const pts = this.minimapPointsScratch;
    const tel = this.physics.getTelemetry();
    this.tmpFwd.set(0, 0, -1).applyQuaternion(tel.quaternion);
    this.tmpRight.set(1, 0, 0).applyQuaternion(tel.quaternion);
    const startS = Math.max(0, tel.splineS - 40);
    for (let i = 0; i <= 18; i++) {
      const sp = this.spline.sampleAtS(startS + i * 16);
      this.tmpRel.copy(sp.pos).sub(tel.position);
      const sample = pts[i];
      sample.x = THREE.MathUtils.clamp(this.tmpRel.dot(this.tmpRight) / 140, -1, 1);
      sample.y = THREE.MathUtils.clamp(this.tmpRel.dot(this.tmpFwd) / 220, -1, 1);
    }
    return pts;
  }

  private emitTelemetryNow(): void {
    if (!this.onTelemetryCb) return;
    const tel = this.physics.getTelemetry();
    const pt = this.physics.getPowertrain();
    const dtOut = pt.getState();
    const speedKmh = tel.speedKmh;
    const biome = sampleBiomeBlend(tel.splineS);

    const now = performance.now();
    this.freshFeedScratch.length = 0;
    for (let i = 0; i < this.eventFeed.length; i++) {
      const ev = this.eventFeed[i];
      if (now - ev.timestamp < 3600) {
        this.freshFeedScratch.push(ev);
      }
    }
    const freshFeed = this.freshFeedScratch;

    this.onTelemetryCb({
      speedMs: tel.speedMps,
      speedKmh,
      speedMph: speedKmh * 0.621371,
      rpm: dtOut.rpm,
      maxRpm: pt.redlineRpm,
      gear: dtOut.gear,
      gearLabel: dtOut.gearLabel,
      throttle: this.lastThrottle,
      brake: this.lastBrake,
      handbrake: this.lastHandbrake,
      steering: this.lastSteering,
      turboPsi: dtOut.turboPsi,
      nitrousPct: tel.nitroCharge,
      nitrousActive: tel.nitrousActive,
      backfirePulse: this.backfirePulse,
      bovPulse: this.bovPulse,
      gLat: dtOut.gLat,
      gLong: dtOut.gLong,
      pitchRad: tel.pitchRad,
      rollRad: tel.rollRad,
      yawRate: this.physics.getChassisBody().angularVelocity.y,
      driftAngleDeg: tel.driftAngleDeg,
      isDrifting: tel.isDrifting,
      drsActive: tel.drsActive,
      airbrakeActive: tel.airbrakeActive,
      inTunnel: tel.inTunnel,
      slipstreaming: this.lastSlipstreamStrength > 0.15,
      absActive: this.physics.isAbsActive(),
      tcsActive: this.physics.isTcsActive(),
      escActive: this.physics.isEscActive(),
      wheels: this.carVisualSync.getWheelTelemetry(),
      distanceKm: tel.distanceMeters / 1000,
      splineS: tel.splineS,
      biome: biome.primary.id,
      biomeName: biome.primary.name,
      biomeProgress: biome.biomeProgress,
      score: this.score,
      comboMultiplier: this.comboMultiplier,
      activeDriftScore: this.activeDriftScore,
      nearMissCount: this.nearMissCount,
      topSpeedKmh: this.topSpeedKmh,
      biomeBanner: this.biomeBanner,
      eventFeed: freshFeed,
      minimapPoints: this.buildMinimapPoints(),
      minimapTraffic: this.lastMinimapTraffic,
      fps: this.currentFps,
      mechanicalHealth: Math.round(this.physics.mechanicalHealth * 100),
      headlightsOn: this.isHeadlightsActive(),
      cameraMode: this.cameraCtrl.getCameraModeForTelemetry(),
      isPhotoMode: this.isPausedPhoto,
      customModelName: this.customCar?.name ?? null,
      waterDepthM: tel.waterDepthM ?? 0,
      aquaplaneFactor: tel.aquaplaneFactor ?? 0,
      isSubmerged: tel.isWaterSubmerged ?? false,
      isHydroLocked: tel.isHydroLocked ?? false,
      waterAlert: tel.waterAlert ?? null,
      modeState: this.modeState,
      customization: this.customization,
      inShowroom: this.showroomOpen,
      graphicsSettings: this.graphicsSettings,
      effectiveRenderScale: this.post.getEffectiveRenderScale(),
      currentExposure: this.post.getCurrentExposure(),
    });
  }

  public dispose(): void {
    this.isRunningWanted = false;
    if (this.rafId) cancelAnimationFrame(this.rafId);
    this.unregisterVisibilityCbs();
    window.removeEventListener('resize', this.resizeHandler);
    window.removeEventListener('pointerdown', this.unlockAudioHandler);
    window.removeEventListener('keydown', this.unlockAudioHandler);
    this.input.dispose();
    this.physics.dispose();
    this.roadColliders.dispose();
    this.photoController.dispose();
    this.cameraCtrl.dispose();
    this.cameraRig.dispose();
    this.post.dispose();
    this.rendererOptimizer.dispose();
    this.sky.dispose();
    this.clouds.dispose();
    this.cloudProbe.dispose();
    this.interactiveWaves.dispose();
    this.showroom?.dispose();
    this.modularKit?.dispose();
    this.contactShadow.dispose();
    disposeSharedContactShadowResources();
    this.paintAndRain.dispose();
    this.planarReflection.dispose();
    this.tireSpray.dispose();
    this.volumetric.dispose();
    this.modeManager.dispose();
    this.supercar.dispose();
    this.customCar?.dispose();
    this.vfx.dispose();
    this.livingWorld.dispose();
    this.roadEvents.dispose();
    this.surfaceReactionFX.dispose();
    this.naturalWorld.dispose();
    this.builtWorld.dispose();
    this.traffic.dispose();
    this.rain.dispose();
    chunkMemoryPool.clear();
    this.textures.dispose();
    this.sound.dispose();
    this.renderer.dispose();
    if (this.debugHudEl && this.debugHudEl.parentElement) {
      this.debugHudEl.parentElement.removeChild(this.debugHudEl);
      this.debugHudEl = null;
    }
    if (this.renderer.domElement.parentElement === this.container) {
      this.container.removeChild(this.renderer.domElement);
    }
  }
}
