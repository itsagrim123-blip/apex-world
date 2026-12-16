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
  type ShowroomCameraPreset,
  type TelemetrySnapshot,
  type TimeOfDayPreset,
  type TuningConfig,
  type WheelTelemetry,
  type WorldSettings,
} from '../types/sim';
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
import { InputManager, type ControlInputs, type InputAction } from '../physics/InputManager';
import { SurfaceReactionFX } from './vfx/SurfaceReactionFX';
import { LivingWorldDirector } from '../world/ambient/LivingWorldDirector';
import { RoadEventsSystem } from '../world/ambient/RoadEventsSystem';
import { chunkMemoryPool } from '../world/ChunkMemoryPool';
import {
  getDeviceProfile,
  type DeviceProfileSnapshot,
  type TierBudget,
} from './DeviceProfile';
import { RendererOptimizer } from './RendererOptimizer';
import { VehiclePhysics } from '../physics/VehiclePhysics';
import { createSupercarVisuals, type SupercarVisuals } from '../vehicle/SupercarBuilder';
import { loadCustomGlbCar, type LoadedCustomCar } from '../vehicle/CustomGlbLoader';
import { VfxManager } from '../vehicle/VfxManager';
import { RoadSpline } from '../world/RoadSpline';
import { NaturalWorldManager } from '../world/terrain/NaturalWorldManager';
import { BuiltWorldManager } from '../world/road/BuiltWorldManager';
import { NPCTrafficSystem } from '../world/traffic/NPCTrafficSystem';
import { RainSystem } from '../world/RainSystem';
import { VolumetricCloudSystem } from '../world/clouds/VolumetricCloudSystem';
import { CloudEnvironmentProbe } from '../world/clouds/CloudWorldCoupling';
import { InteractiveWaveSim, type WaveImpulse } from '../world/water/InteractiveWaveSim';
import type { WaterSprayEvent } from '../physics/WaterPhysics';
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
  private readonly frameWaterSpray: WaterSprayEvent[] = [];
  private reflectionHideObjs: THREE.Object3D[] = [];
  private readonly studioSunColor = new THREE.Color('#e2ecff');
  private readonly floatingOrigin = new FloatingOrigin(1000);
  private readonly input = new InputManager();
  private readonly physics = new VehiclePhysics();
  private readonly supercar: SupercarVisuals;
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
  private readonly unregisterVisibilityCbs: () => void;

  // Zero-allocation per-frame scratch math
  private readonly tmpFwd = new THREE.Vector3();
  private readonly tmpRight = new THREE.Vector3();
  private readonly tmpRel = new THREE.Vector3();
  private readonly tmpAbsCarPos = new THREE.Vector3();
  private readonly tmpEulerCar = new THREE.Euler(0, 0, 0, 'YXZ');
  private readonly tmpDrawSize = new THREE.Vector2();
  private readonly tmpWheelWorldPositions: [THREE.Vector3, THREE.Vector3, THREE.Vector3, THREE.Vector3] = [
    new THREE.Vector3(),
    new THREE.Vector3(),
    new THREE.Vector3(),
    new THREE.Vector3(),
  ];
  private readonly tmpWheelOffroad: [boolean, boolean, boolean, boolean] = [false, false, false, false];
  private lastScrapeIntensity = 0;
  private hasScrapeContact = false;
  private readonly lastScrapeContact = new THREE.Vector3();
  private readonly lastScrapeNormal = new THREE.Vector3();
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
  private photoWheelSpinAccum = 0;
  private realTimeSec = 0;

  private customCar: LoadedCustomCar | null = null;
  private headlightsManualOverride: boolean | null = null;
  private isPausedPhoto = false;

  // Fixed-timestep loop state
  private rafId = 0;
  private lastFrameMs = 0;
  private physicsAccum = 0;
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
    // 1. WebGL2 Renderer with ACESFilmicToneMapping, SRGBColorSpace & PCFSoftShadowMap
    this.renderer = new THREE.WebGLRenderer({
      antialias: false, // Handled cleanly by SMAA in PostProcessingPipeline
      powerPreference: 'high-performance',
      preserveDrawingBuffer: true, // Enables crisp Photo Mode PNG capture
    });
    this.renderer.setSize(container.clientWidth || window.innerWidth, container.clientHeight || window.innerHeight);
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio, 1.5));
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
      maxSteps: 40,
    });
    this.scene.add(this.clouds.cloudCompositeMesh);
    this.cloudProbe = new CloudEnvironmentProbe({
      intervalSec: 0.4,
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
      },
      () => {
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

    this.photoController = new PhotoModeController({
      camera: this.cameraRig.camera,
      domElement: this.renderer.domElement,
      initialSettings: this.photoSettings,
      getSurfaceHeightAt: (x, z) => {
        const hit = this.spline.sampleBelow(x, 12, z, this.physics.splineS);
        return hit.hit ? hit.point.y : this.physics.position.y;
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
        this.cameraRig.onOriginShift(shift);
        this.photoController.onOriginShift(shift);
      },
    });

    // Place player on spline start & build initial chunks
    const initProfile = getDeviceProfile();
    this.applyTierBudgetToSubsystems(initProfile.budget, initProfile);
    this.spawnCarAtSplineS(30);
    this.modeState = this.modeManager.startMode('freeroam', this.physics.splineS, this.spline);
    this.syncSkyAndWorldUniforms(1.0);
    this.naturalWorld.update(
      this.physics.position,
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
      this.physics.splineS,
      this.tmpAbsCarPos.copy(this.physics.position).add(WorldEnvironmentState.uniforms.uWorldOffset.value),
      this.physics.velocity,
      0,
      WorldEnvironmentState.uniforms.uWorldOffset.value,
      this.sky.getNightFactor()
    );
    this.traffic.resetAround(this.physics.splineS);
    this.registerDebugApi();

    this.bindActions();

    const drawSize = new THREE.Vector2();
    this.renderer.getDrawingBufferSize(drawSize);
    this.tireSpray.setViewportHeight(drawSize.y);

    this.resizeHandler = () => {
      const w = this.container.clientWidth || window.innerWidth;
      const h = Math.max(1, this.container.clientHeight || window.innerHeight);
      this.cameraRig.setAspect(w / h);
      this.showroom?.setAspect(w / h);
      this.rendererOptimizer.setViewportSize(w, h);
      this.post.setSize(w, h);
      this.clouds.resize(w, h);
      this.renderer.getDrawingBufferSize(drawSize);
      this.tireSpray.setViewportHeight(drawSize.y);
    };
    window.addEventListener('resize', this.resizeHandler);

    this.unlockAudioHandler = () => this.sound.unlock();
    window.addEventListener('pointerdown', this.unlockAudioHandler, { once: true });
    window.addEventListener('keydown', this.unlockAudioHandler, { once: true });

    this.post.applyGraphicsSettings(this.graphicsSettings);
    this.post.applyDeviceTierBudget(initProfile.budget);
    this.sky.setShadowQuality(initProfile.budget.shadowMapSize, this.graphicsSettings.preset);
    this.sky.sunLight.castShadow = initProfile.budget.shadowsEnabled && !initProfile.budget.contactShadowOnly;
  }

  private bindActions(): void {
    this.input.onAction('shiftUp', () => {
      if (this.showroomOpen || this.isPausedPhoto) return;
      this.physics.drivetrain.requestShift(1, this.tuning.transmission);
    });
    this.input.onAction('shiftDown', () => {
      if (this.showroomOpen || this.isPausedPhoto) return;
      this.physics.drivetrain.requestShift(-1, this.tuning.transmission);
    });
    this.input.onAction('cycleCamera', () => {
      if (this.showroomOpen || this.isPausedPhoto) return;
      this.cameraRig.cycleDriveCamera();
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

  private applyTierBudgetToSubsystems(
    budget: TierBudget,
    snapshot: DeviceProfileSnapshot
  ): void {
    const w = this.container.clientWidth || (typeof window !== 'undefined' ? window.innerWidth : 1280);
    const h = Math.max(1, this.container.clientHeight || (typeof window !== 'undefined' ? window.innerHeight : 720));

    this.graphicsSettings = {
      ...this.graphicsSettings,
      preset: budget.mappedGraphicsPreset,
      shadowQuality: budget.shadowMapSize,
      planarReflections: budget.planarReflections,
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
    this.sky.setShadowQuality(budget.shadowMapSize, budget.mappedGraphicsPreset);
    this.sky.sunLight.castShadow = budget.shadowsEnabled && !budget.contactShadowOnly;
    const isMobileTier = budget.tier === 'mobile_balanced' || budget.tier === 'battery_saver';
    this.traffic.setMobileMode(isMobileTier);
    this.builtWorld.roadSystem.setMobileMode(isMobileTier);
    this.builtWorld.propsSystem.setMobileMode(isMobileTier);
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
    const next: GraphicsSettings = {
      ...this.graphicsSettings,
      ...partial,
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
    this.rendererOptimizer.setUserRenderScale(next.renderScale);
    const activeBudget = getDeviceProfile().budget;
    this.post.applyGraphicsSettings(next);
    this.post.applyDeviceTierBudget(activeBudget);
    this.sky.setShadowQuality(
      activeBudget.tier === 'mobile_balanced' || activeBudget.tier === 'battery_saver'
        ? activeBudget.shadowMapSize
        : next.shadowQuality,
      next.preset
    );
    this.sky.sunLight.castShadow = activeBudget.shadowsEnabled && !activeBudget.contactShadowOnly;
    this.clouds.applyDeviceBudget(
      activeBudget.cloudEnabled,
      activeBudget.cloudFboScale,
      activeBudget.cloudRaySteps > 0
        ? activeBudget.tier === 'mobile_balanced'
          ? activeBudget.cloudRaySteps
          : next.preset === 'ultra'
            ? 48
            : next.preset === 'high'
              ? 40
              : 32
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

      this.supercar.updateFromSim({
        dt: 1 / 60,
        time: this.simTimeSec,
        wheels: this.physics.getWheelTelemetry().map((wh) => ({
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
        maxRpm: this.physics.drivetrain.redlineRpm,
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
    this.scene.add(this.supercar.root);
    this.supercar.root.position.copy(this.physics.position);
    this.supercar.root.quaternion.copy(this.physics.quaternion);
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

    const startS = Math.max(30, Math.round(this.physics.splineS));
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
    this.modeManager.setRubberBanding(enabled);
    this.modeState = this.modeManager.getSnapshot(this.physics.splineS, this.physics.speedMs);
    this.emitTelemetryNow();
  }

  public setGhostEnabled(enabled: boolean): void {
    this.modeManager.setGhostEnabled(enabled);
    this.modeState = this.modeManager.getSnapshot(this.physics.splineS, this.physics.speedMs);
    this.emitTelemetryNow();
  }

  public clearPersonalBest(): void {
    this.modeManager.clearPersonalBest();
    this.modeState = this.modeManager.getSnapshot(this.physics.splineS, this.physics.speedMs);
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
    const absZ = this.physics.position.z + this.floatingOrigin.worldOffset.z;
    const biomeW = getBiomeBlend(absZ, this.tmpWorldBiome);
    const atm = this.sky.update(
      dt,
      this.physics.position,
      this.worldSettings.timeOfDay,
      this.worldSettings.weather,
      this.worldSettings.rainIntensity,
      '#dfa67c',
      '#4a5d36',
      this.physics.inTunnel,
      !this.graphicsSettings.eyeAdaptation,
      this.cameraRig.camera.position
    );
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
      playerPos: this.physics.position,
      playerVel: this.physics.velocity,
      playerSpeedMps: this.physics.speedMs,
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
      this.cloudProbe.update(dt, {
        renderer: this.renderer,
        scene: this.scene,
        probeScene: this.sky.procedural.getEnvironmentProbeScene(),
      });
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
        this.spawnCarAtSplineS(targetS);
        this.floatingOrigin.checkAndRebase(this.physics.position);
        WorldEnvironmentState.uniforms.uWorldOffset.value.copy(this.floatingOrigin.worldOffset);
        if (speedMs > 0) {
          const sp = this.spline.sampleAtS(targetS);
          this.physics.velocity.copy(sp.tangent).multiplyScalar(speedMs);
          this.physics.speedMs = speedMs;
        }
        this.vfx.clearSkids();
        this.naturalWorld.reset();
        this.builtWorld.reset();
        this.livingWorld.reset();
        this.roadEvents.reset();
        this.surfaceReactionFX.reset();
        this.interactiveWaves.reset(this.renderer);
        this.cloudProbe.reset();
        this.traffic.resetAround(this.physics.splineS);
        this.syncSkyAndWorldUniforms(0.016);
        const snapJump = getDeviceProfile();
        this.naturalWorld.update(
          this.physics.position,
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
        this.tmpAbsCarPos.copy(this.physics.position).add(WorldEnvironmentState.uniforms.uWorldOffset.value);
        this.tmpEulerCar.setFromQuaternion(this.physics.quaternion, 'YXZ');
        this.roadEvents.update(
          0.016,
          this.physics.splineS,
          this.tmpAbsCarPos,
          this.physics.velocity,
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
        this.cameraRig.mode = mode;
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
      this.cameraRig.mode = camParam;
    }
    if (Number.isFinite(sParam) && sParam > 0) {
      const api = (window as unknown as Record<string, { jumpToS: (s: number, v?: number) => void }>).__APEX_TEST_API__;
      api.jumpToS(sParam, Number.isFinite(speedParam) && speedParam > 0 ? speedParam : 0);
    }
  }

  public cycleCamera(): CameraMode {
    this.exitPhotoMode();
    const mode = this.cameraRig.cycleDriveCamera();
    this.emitTelemetryNow();
    return mode;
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
    this.cameraRig.setExternalPhotoControl(false);
    if (this.cameraRig.mode === 'photo') {
      this.cameraRig.togglePhotoMode();
    }
    this.post.setPhotoModeState(false, this.photoSettings);
  }

  public togglePhotoMode(): boolean {
    if (this.isPausedPhoto) {
      this.exitPhotoMode();
    } else {
      this.isPausedPhoto = true;
      this.photoWheelSpinAccum = 0;
      if (this.cameraRig.mode !== 'photo') {
        this.cameraRig.togglePhotoMode();
      }
      this.cameraRig.setExternalPhotoControl(true);
      this.photoController.enter(
        this.physics.position,
        this.physics.quaternion,
        this.isHeadlightsActive()
      );
      this.photoSettings = this.photoController.getSettings();
      this.post.setPhotoModeState(true, this.photoSettings);
      this.notifyGraphicsChanged();
    }
    this.emitTelemetryNow();
    return this.isPausedPhoto;
  }

  public async loadCustomCarFile(file: File): Promise<string> {
    const loaded = await loadCustomGlbCar(file);
    if (this.customCar) {
      this.customCar.dispose();
    }
    this.customCar = loaded;
    this.supercar.setCustomModel(loaded.group);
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

  private spawnCarAtSplineS(s: number): void {
    this.spline.ensureAhead(s + 900);
    const sp = this.spline.sampleAtS(s);
    const lanePos = sp.pos.clone().addScaledVector(sp.right, 2.2);
    this.physics.resetAt(lanePos, sp.tangent, sp.normal, s);
    this.supercar.root.position.copy(this.physics.position);
    this.supercar.root.quaternion.copy(this.physics.quaternion);
    this.cameraRig.snapToTarget({
      position: this.physics.position,
      quaternion: this.physics.quaternion,
      velocity: this.physics.velocity,
      speedMs: 0,
      rpmNorm: 0,
      driftAngleDeg: 0,
      steering: 0,
      nitrousActive: false,
      pitchRad: 0,
      rollRad: 0,
      cockpitAnchorLocal: this.supercar.cockpitAnchorLocal,
      hoodAnchorLocal: this.supercar.hoodAnchorLocal,
    });
  }

  public resetCar(): void {
    const s = Math.max(20, this.physics.splineS);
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
    return this.sky.getNightFactor() > 0.32 || this.physics.inTunnel || this.worldSettings.weather === 'rain';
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
    if (this.rafId || this.rendererOptimizer.isPaused()) return;
    this.lastFrameMs = performance.now();
    const tick = (nowMs: number) => {
      if (this.rendererOptimizer.isPaused()) {
        this.rafId = 0;
        return;
      }
      this.rafId = requestAnimationFrame(tick);
      const frameDeltaMs = Math.max(0.5, nowMs - this.lastFrameMs);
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
    const FIXED_DT = 1 / 120;
    const isRaining = this.worldSettings.weather === 'rain';
    this.realTimeSec += dt;

    if (this.showroomOpen && this.showroom) {
      this.sound.update({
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
      });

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

      (window as unknown as Record<string, unknown>).__APEX_DEBUG__ = {
        frame: this.renderFrameCount,
        inShowroom: true,
        showroomPreset: this.showroomPreset,
        bodyKit: this.customization.bodyKit,
        rearWing: this.customization.rearWing,
        wheelStyle: this.customization.wheelStyle,
        paintColor: this.customization.paintColor,
        paintFinish: this.customization.paintFinish,
        canvasCount: document.querySelectorAll('canvas').length,
        glError: this.renderer.getContext().getError(),
      };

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
      this.physicsAccum = Math.min(0.08, this.physicsAccum + dt);

      const rawInputs = this.input.sample(dt, this.physics.speedMs);
      const launchGated = this.modeManager.isLaunchGated();
      const inputs = launchGated
        ? { ...rawInputs, throttle: 0, brake: 1, handbrake: true, nitrous: false, steer: 0 }
        : rawInputs;
      this.lastThrottle = inputs.throttle;
      this.lastBrake = inputs.brake;
      this.lastSteering = inputs.steer;
      this.lastHandbrake = inputs.handbrake;
      this.lastScrapeIntensity = 0;
      this.hasScrapeContact = false;
      let stepCount = 0;
      while (this.physicsAccum >= FIXED_DT && stepCount < 6) {
        this.physicsAccum -= FIXED_DT;
        stepCount++;

        const ev = this.physics.step(
          FIXED_DT,
          inputs,
          this.tuning,
          this.spline,
          isRaining,
          this.worldSettings.rainIntensity,
          this.simTimeSec
        );

        if (ev.scrapeIntensity > this.lastScrapeIntensity) {
          this.lastScrapeIntensity = ev.scrapeIntensity;
        }
        if (ev.hasScrapeContact) {
          this.hasScrapeContact = true;
          this.lastScrapeContact.copy(ev.scrapeContactWorld);
          this.lastScrapeNormal.copy(ev.scrapeNormalWorld);
        }

        if (ev.backfire) {
          this.backfirePulse = 1.0;
          this.sound.triggerBackfire();
        }
        if (ev.bov) {
          this.bovPulse = 1.0;
          this.sound.triggerBovFlutter();
        }
        if (ev.collisionImpulse > 2.2) {
          this.sound.triggerCollision(ev.collisionImpulse);
          this.activeDriftScore = 0;
        }
      }

      // Floating-Origin 1,000m world rebasing check
      this.floatingOrigin.checkAndRebase(this.physics.position);
      WorldEnvironmentState.uniforms.uWorldOffset.value.copy(this.floatingOrigin.worldOffset);

      // Update atmosphere, sky dome & shared world environment uniforms first
      this.syncSkyAndWorldUniforms(dt);

      // Update natural & built world streaming chunks
      this.naturalWorld.update(
        this.physics.position,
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
      this.tmpAbsCarPos.copy(this.physics.position).add(wOffCur);
      this.tmpEulerCar.setFromQuaternion(this.physics.quaternion, 'YXZ');
      this.livingWorld.update(
        dt,
        this.tmpAbsCarPos,
        wOffCur,
        nightCur,
        devProfile.budget.grassDensityScale
      );
      this.roadEvents.update(
        dt,
        this.physics.splineS,
        this.tmpAbsCarPos,
        this.physics.velocity,
        this.tmpEulerCar.y,
        wOffCur,
        nightCur
      );

      // Update AI traffic & detect near-misses / slipstreaming / collisions (zero allocation)
      this.tmpFwd.set(0, 0, -1).applyQuaternion(this.physics.quaternion);
      this.tmpRight.set(1, 0, 0).applyQuaternion(this.physics.quaternion);
      const tr = this.traffic.update(
        dt,
        this.physics.splineS,
        this.physics.position,
        this.physics.velocity,
        this.tmpFwd,
        this.tmpRight,
        this.physics.speedMs,
        this.spline
      );

      if (tr.collisionImpulse > 0) {
        this.physics.position.add(tr.collisionOffset);
        this.physics.velocity.add(tr.collisionVelDelta);
        this.sound.triggerCollision(tr.collisionImpulse);
        this.activeDriftScore = 0;
        this.comboMultiplier = 1.0;
        if (this.tuning.mechanicalWear) {
          this.physics.mechanicalHealth = Math.max(0.2, this.physics.mechanicalHealth - tr.collisionImpulse * 0.006);
        }
      }

      this.physics.slipstreamBoost = tr.slipstreamStrength;
      this.lastMinimapTraffic = tr.minimapDots;
      if (tr.slipstreamStrength > 0.25) {
        this.physics.drivetrain.addNitrous(dt * 8.5 * tr.slipstreamStrength);
      }

      if (this.activeDriftScore > this.lastBestDriftForRun) {
        this.lastBestDriftForRun = this.activeDriftScore;
      }

      const wheelsTelemetry = this.physics.getWheelTelemetry();
      const modeStep = this.modeManager.update({
        dt,
        simTimeSec: this.simTimeSec,
        playerS: this.physics.splineS,
        playerPos: this.physics.position,
        playerVel: this.physics.velocity,
        playerQuat: this.physics.quaternion,
        playerSpeedMs: this.physics.speedMs,
        playerSteerAngle: wheelsTelemetry[0]?.steerAngleRad ?? 0,
        playerPitchRad: this.physics.pitchRad,
        playerRollRad: this.physics.rollRad,
        activeDriftScore: this.lastBestDriftForRun,
        spline: this.spline,
        traffic: this.traffic.getObstacles(),
        nightFactor: this.sky.getNightFactor(),
        isRaining,
        inTunnel: this.physics.inTunnel,
      });
      this.modeState = modeStep.snapshot;

      if (modeStep.rivalCollisionImpulse > 0) {
        this.physics.position.add(modeStep.rivalCollisionOffset);
        this.physics.velocity.add(modeStep.rivalCollisionVelDelta);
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

      if (modeStep.rivalSlipstream > this.physics.slipstreamBoost) {
        this.physics.slipstreamBoost = modeStep.rivalSlipstream;
      }
      if (modeStep.rivalSlipstream > 0.25) {
        this.physics.drivetrain.addNitrous(dt * 8.5 * modeStep.rivalSlipstream);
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
        this.physics.drivetrain.addNitrous(14);
        this.sound.triggerNearMissWhoosh(nm.pan, nm.speedKmh);
        this.pushEvent(`NEAR MISS • ${Math.round(nm.speedKmh)} KM/H`, pts, 'nearmiss');
      }

      // Drift scoring & Nitrous recharge
      if (this.physics.isDrifting) {
        const angleBoost = Math.min(2.5, Math.abs(this.physics.driftAngleDeg) / 22);
        const driftRate = (this.physics.speedMs * 4.5) * angleBoost;
        this.activeDriftScore += driftRate * dt;
        this.comboDecayTimer = 4.2;
        this.physics.drivetrain.addNitrous(dt * 10.5 * angleBoost);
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
      const speedKmh = this.physics.speedMs * 3.6;
      if (speedKmh > this.topSpeedKmh) this.topSpeedKmh = speedKmh;

      // VFX & Rain
      const dtOut = this.physics.getLastDrivetrainOutput();
      this.vfx.update(
        dt,
        this.physics.getWheelTelemetry(),
        this.physics.velocity,
        this.physics.quaternion,
        this.physics.speedMs
      );

      // Drain hydrodynamics wake impulses & ocean/puddle splash bursts into InteractiveWaveSim & TireSpraySystem
      this.frameWaveImpulses.length = 0;
      this.frameWaterSpray.length = 0;
      this.physics.drainWaterEffects(this.frameWaveImpulses, this.frameWaterSpray);

      const wOff = this.floatingOrigin.worldOffset;
      if (isRaining && !this.physics.inTunnel && this.physics.speedMs > 9.0) {
        for (let wi = 0; wi < 4 && this.frameWaveImpulses.length < 24; wi++) {
          const wt = wheelsTelemetry[wi];
          if (wt.grounded && wt.surface === 'wet_asphalt') {
            this.frameWaveImpulses.push({
              absX: wt.contactX + wOff.x,
              absZ: wt.contactZ + wOff.z,
              radiusM: 0.44,
              strength: THREE.MathUtils.clamp(0.06 + this.physics.speedMs * 0.0042, 0.06, 0.24),
            });
          }
        }
      }
      this.traffic.collectWaveImpulses(
        this.physics.position.x + wOff.x,
        this.physics.position.z + wOff.z,
        wOff,
        this.frameWaveImpulses,
        24
      );
      this.interactiveWaves.step(
        this.renderer,
        dt,
        this.physics.position.x + wOff.x,
        this.physics.position.z + wOff.z,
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
        this.physics.inTunnel,
        this.physics.position,
        this.physics.velocity
      );

      // Decay flame pulses crisply
      this.backfirePulse = Math.max(0, this.backfirePulse - dt * 11.5);
      this.bovPulse = Math.max(0, this.bovPulse - dt * 6.0);

      const rainFactor = isRaining ? this.worldSettings.rainIntensity : 0;
      const nightFactor = this.sky.getNightFactor();
      const headlightsActive = this.isHeadlightsActive();
      const roadWetness = this.builtWorld.wetUniforms.uWetness.value;
      const roadSample = this.spline.sampleAtS(this.physics.splineS);

      this.tireSpray.setTint(this.sky.fog.color, nightFactor);
      this.tireSpray.update(
        dt,
        wheelsTelemetry,
        this.physics.quaternion,
        this.physics.speedMs,
        isRaining && !this.physics.inTunnel,
        roadWetness,
        roadSample.pos.y
      );

      for (let wi = 0; wi < 4; wi++) {
        const wt = wheelsTelemetry[wi];
        this.tmpWheelWorldPositions[wi].set(wt.contactX, wt.contactY, wt.contactZ);
        this.tmpWheelOffroad[wi] = wt.surface === 'offroad';
      }
      this.surfaceReactionFX.update(dt, {
        carPos: this.physics.position,
        carVel: this.physics.velocity,
        carYaw: this.tmpEulerCar.y,
        speedMs: this.physics.speedMs,
        wetness: roadWetness,
        wheelWorldPositions: this.tmpWheelWorldPositions,
        wheelOffroad: this.tmpWheelOffroad,
        scrapeIntensity: this.lastScrapeIntensity,
        scrapeContactWorld: this.hasScrapeContact ? this.lastScrapeContact : null,
        scrapeNormalWorld: this.hasScrapeContact ? this.lastScrapeNormal : null,
      });

      // Update Supercar visuals
      this.supercar.root.position.copy(this.physics.position);
      this.supercar.root.quaternion.copy(this.physics.quaternion);
      this.supercar.updateFromSim({
        dt,
        time: this.simTimeSec,
        wheels: wheelsTelemetry,
        pitchRad: this.physics.pitchRad,
        rollRad: this.physics.rollRad,
        activeWingAngleRad: this.physics.activeWingAngleRad,
        steering: inputs.steer,
        brake: inputs.brake,
        gear: dtOut.gear,
        rpm: dtOut.rpm,
        maxRpm: this.physics.drivetrain.redlineRpm,
        speedKmh,
        turboPsi: dtOut.turboPsi,
        nitrousActive: dtOut.nitrousActive,
        backfirePulse: this.backfirePulse,
        headlightsOn: headlightsActive,
        nightFactor,
        rainFactor,
        inTunnel: this.physics.inTunnel,
        tuning: this.tuning,
      });

      if (this.customizationDirty && this.modularKit) {
        this.modularKit.apply(this.customization, this.tuning.rideHeightOffset);
        this.customizationDirty = false;
      }

      this.contactShadow.updateContactShadowAndBounce({
        brake: inputs.brake,
        headlightsOn: headlightsActive,
        nightFactor,
        wetness: roadWetness,
        inTunnel: this.physics.inTunnel,
        wheels: wheelsTelemetry,
      });

      this.paintAndRain.setParams({
        timeSec: this.simTimeSec,
        speedMs: this.physics.speedMs,
        isRaining,
        rainIntensity: this.worldSettings.rainIntensity,
        rainBeading: this.graphicsSettings.rainBeading,
        paintFinish: this.customization.paintFinish,
        nightFactor,
        sunColor: this.sky.sunLight.color,
        cameraMode: this.cameraRig.mode,
      });

      // Audio synthesizer frame update
      let maxSlip = 0;
      for (const w of this.physics.wheels) {
        maxSlip = Math.max(maxSlip, Math.abs(w.slipRatio), Math.abs(w.slipAngleDeg) / 28);
      }
      this.sound.update({
        rpm: dtOut.rpm,
        maxRpm: this.physics.drivetrain.redlineRpm,
        throttle: inputs.throttle,
        gear: dtOut.gear,
        speedMs: this.physics.speedMs,
        turboPsi: dtOut.turboPsi,
        nitrousActive: dtOut.nitrousActive,
        maxTireSlip: maxSlip,
        isWet: isRaining && !this.physics.inTunnel,
        inTunnel: this.physics.inTunnel,
        isRaining,
        rainIntensity: this.worldSettings.rainIntensity,
        surface: this.physics.primarySurface,
        paused: false,
      });

      // Biome Banner check
      const biomeBlend = sampleBiomeBlend(this.physics.splineS);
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
      this.sound.update({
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
      });

      this.syncSkyAndWorldUniforms(dt);
      this.builtWorld.update(
        0,
        this.cameraRig.camera.position,
        isRaining ? this.worldSettings.rainIntensity : 0,
        this.realTimeSec
      );
      this.naturalWorld.update(
        this.physics.position,
        this.cameraRig.camera.position,
        dt,
        this.graphicsSettings.preset,
        devProfile.budget.grassDensityScale,
        devProfile.budget.grassRadiusM
      );
      const photoPose = this.photoController.getCarPoseState(this.realTimeSec);
      const dtOutPhoto = this.physics.getLastDrivetrainOutput();
      const baseWheels = this.physics.getWheelTelemetry();
      if (photoPose.shutterBlurFactor > 0.04) {
        const rollingSpeed = Math.max(12, this.physics.speedMs);
        this.photoWheelSpinAccum -= (rollingSpeed / 0.35) * photoPose.shutterBlurFactor * dt * 0.55;
      }
      const posedWheels = baseWheels.map((w, idx) => ({
        ...w,
        steerAngleRad: idx < 2 ? photoPose.steerAngleRad : 0,
        spinAngle: w.spinAngle + this.photoWheelSpinAccum,
      })) as [WheelTelemetry, WheelTelemetry, WheelTelemetry, WheelTelemetry];

      this.supercar.updateFromSim({
        dt,
        time: this.realTimeSec,
        wheels: posedWheels,
        pitchRad: this.physics.pitchRad,
        rollRad: this.physics.rollRad,
        activeWingAngleRad: this.physics.activeWingAngleRad,
        steering: photoPose.steerAngleDeg / 32,
        brake: this.lastBrake,
        gear: dtOutPhoto.gear,
        rpm: dtOutPhoto.rpm,
        maxRpm: this.physics.drivetrain.redlineRpm,
        speedKmh: this.physics.speedMs * 3.6,
        turboPsi: dtOutPhoto.turboPsi,
        nitrousActive: dtOutPhoto.nitrousActive,
        backfirePulse: this.backfirePulse,
        headlightsOn: photoPose.headlightsOn,
        nightFactor: this.sky.getNightFactor(),
        rainFactor: isRaining ? this.worldSettings.rainIntensity : 0,
        inTunnel: this.physics.inTunnel,
        tuning: this.tuning,
        hazardsBlinkOn: photoPose.hazardBlinkOn,
      });

      this.contactShadow.updateContactShadowAndBounce({
        brake: this.lastBrake,
        headlightsOn: photoPose.headlightsOn,
        nightFactor: this.sky.getNightFactor(),
        wetness: this.builtWorld.wetUniforms.uWetness.value,
        inTunnel: this.physics.inTunnel,
        wheels: posedWheels,
      });

      this.paintAndRain.setParams({
        timeSec: this.realTimeSec,
        speedMs: Math.max(this.physics.speedMs, photoPose.shutterBlurFactor * 35),
        isRaining,
        rainIntensity: this.worldSettings.rainIntensity,
        rainBeading: this.graphicsSettings.rainBeading,
        paintFinish: this.customization.paintFinish,
        nightFactor: this.sky.getNightFactor(),
        sunColor: this.sky.sunLight.color,
        cameraMode: 'photo',
      });
    }

    const dtOutNow = this.physics.getLastDrivetrainOutput();
    if (this.isPausedPhoto) {
      this.photoController.update(dt, this.physics.position, this.physics.quaternion);
      this.photoSettings = this.photoController.getSettings();
    } else {
      this.cameraRig.update(
        dt,
        {
          position: this.physics.position,
          quaternion: this.physics.quaternion,
          velocity: this.physics.velocity,
          speedMs: this.physics.speedMs,
          rpmNorm: dtOutNow.rpm / this.physics.drivetrain.redlineRpm,
          driftAngleDeg: this.physics.driftAngleDeg,
          steering: this.lastSteering,
          nitrousActive: dtOutNow.nitrousActive,
          pitchRad: this.physics.pitchRad,
          rollRad: this.physics.rollRad,
          cockpitAnchorLocal: this.supercar.cockpitAnchorLocal,
          hoodAnchorLocal: this.supercar.hoodAnchorLocal,
          surface: this.physics.primarySurface,
          gLong: this.physics.gLong,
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
      playerS: this.physics.splineS,
      playerPos: this.physics.position,
      cameraPos: this.cameraRig.camera.position,
      spline: this.spline,
      sunDirection: this.sky.sunDirection,
      sunColor: this.sky.sunLight.color,
      fogColor: this.sky.fog.color,
      nightFactor: nightFactorNow,
      rainFactor: isRaining ? this.worldSettings.rainIntensity : 0,
      inTunnel: this.physics.inTunnel,
      enabled: this.graphicsSettings.volumetricFog,
      sceneFog: this.sky.fog,
    });

    const roadWetnessNow = this.builtWorld.wetUniforms.uWetness.value;
    if (this.graphicsSettings.planarReflections && roadWetnessNow > 0.02) {
      const roadSampleNow = this.spline.sampleAtS(this.physics.splineS);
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
      speedKmh: this.physics.speedMs * 3.6,
      nitrousActive: dtOutNow.nitrousActive,
      inTunnel: this.physics.inTunnel,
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
      this.physics.inTunnel,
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

    (window as unknown as Record<string, unknown>).__APEX_DEBUG__ = {
      frame: this.renderFrameCount,
      fps: Number(this.currentFps.toFixed(1)),
      camMode: this.cameraRig.mode,
      camPos: this.cameraRig.camera.position.toArray().map((n) => Number(n.toFixed(2))),
      carPos: this.physics.position.toArray().map((n) => Number(n.toFixed(2))),
      worldOffset: this.floatingOrigin.worldOffset.toArray().map((n) => Number(n.toFixed(1))),
      splineS: Number(this.physics.splineS.toFixed(1)),
      biome: natStats.biomePrimary,
      speedKmh: Number((this.physics.speedMs * 3.6).toFixed(1)),
      gear: dtOutNow.gearLabel,
      timeOfDay: this.worldSettings.timeOfDay,
      weather: this.worldSettings.weather,
      paintColor: this.tuning.paintColor,
      paintFinish: this.tuning.paintFinish,
      resolvedTier: devProfile.resolvedTier,
      mobileHudActive: devProfile.isMobileHudActive,
      dynamicRenderScale: devProfile.dynamicRenderScale,
      effectiveDpr: this.renderer.getPixelRatio(),
      worldDrawCalls,
      rendererCalls: this.renderer.info.render.calls,
      rendererTriangles: this.renderer.info.render.triangles,
      geometries: this.renderer.info.memory.geometries,
      textures: this.renderer.info.memory.textures,
      natStats,
      builtStats,
      cloudStats,
      livingStats,
      roadEventStats,
      waterDepthM: Number(this.physics.waterDepthM.toFixed(2)),
      aquaplaneFactor: Number(this.physics.aquaplaneFactor.toFixed(2)),
      isSubmerged: this.physics.isWaterSubmerged,
      isHydroLocked: this.physics.isHydroLocked,
      trafficDrawCalls: trafficDc,
      canvasCount: document.querySelectorAll('canvas').length,
      glError: this.renderer.getContext().getError(),
    };

    if (this.debugHudEl && this.renderFrameCount % 6 === 0) {
      const glErr = this.renderer.getContext().getError();
      this.debugHudEl.textContent =
        `FPS:${this.currentFps.toFixed(0)} (${perfMetrics.frameMs.toFixed(1)}ms) | Tier:${devProfile.resolvedTier} DPR:${this.renderer.getPixelRatio().toFixed(2)} | GLDraws:${this.renderer.info.render.calls} WorldDC:${worldDrawCalls} | RoadEvt:${roadEventStats.activeZoneS ?? '-'} ConesHit:${roadEventStats.knockedCones} | Living(B:${livingStats.birds} F:${livingStats.fireflies} D:${livingStats.debris}) | Geos:${this.renderer.info.memory.geometries} GL:${glErr}`;
    }

    // Emit HUD telemetry at ~30Hz
    this.telemetryTimer += dt;
    if (this.telemetryTimer >= 0.033) {
      this.telemetryTimer = 0;
      this.emitTelemetryNow();
    }
  }

  private buildMinimapPoints(): MinimapSample[] {
    const pts: MinimapSample[] = [];
    this.tmpFwd.set(0, 0, -1).applyQuaternion(this.physics.quaternion);
    this.tmpRight.set(1, 0, 0).applyQuaternion(this.physics.quaternion);
    const startS = Math.max(0, this.physics.splineS - 40);
    for (let i = 0; i <= 18; i++) {
      const sp = this.spline.sampleAtS(startS + i * 16);
      this.tmpRel.copy(sp.pos).sub(this.physics.position);
      pts.push({
        x: THREE.MathUtils.clamp(this.tmpRel.dot(this.tmpRight) / 140, -1, 1),
        y: THREE.MathUtils.clamp(this.tmpRel.dot(this.tmpFwd) / 220, -1, 1),
      });
    }
    return pts;
  }

  private emitTelemetryNow(): void {
    if (!this.onTelemetryCb) return;
    const dtOut = this.physics.getLastDrivetrainOutput();
    const speedKmh = this.physics.speedMs * 3.6;
    const biome = sampleBiomeBlend(this.physics.splineS);

    const now = performance.now();
    const freshFeed = this.eventFeed.filter((e) => now - e.timestamp < 3600);

    this.onTelemetryCb({
      speedMs: this.physics.speedMs,
      speedKmh,
      speedMph: speedKmh * 0.621371,
      rpm: dtOut.rpm,
      maxRpm: this.physics.drivetrain.redlineRpm,
      gear: dtOut.gear,
      gearLabel: dtOut.gearLabel,
      throttle: this.lastThrottle,
      brake: this.lastBrake,
      handbrake: this.lastHandbrake,
      steering: this.lastSteering,
      turboPsi: dtOut.turboPsi,
      nitrousPct: dtOut.nitrousPct,
      nitrousActive: dtOut.nitrousActive,
      backfirePulse: this.backfirePulse,
      bovPulse: this.bovPulse,
      gLat: this.physics.gLat,
      gLong: this.physics.gLong,
      pitchRad: this.physics.pitchRad,
      rollRad: this.physics.rollRad,
      yawRate: this.physics.angularVelocity.y,
      driftAngleDeg: this.physics.driftAngleDeg,
      isDrifting: this.physics.isDrifting,
      drsActive: this.physics.drsActive,
      airbrakeActive: this.physics.airbrakeActive,
      inTunnel: this.physics.inTunnel,
      slipstreaming: this.physics.slipstreamBoost > 0.15,
      absActive: this.physics.absActive,
      tcsActive: this.physics.tcsActive,
      escActive: this.physics.escActive,
      wheels: this.physics.getWheelTelemetry(),
      distanceKm: this.physics.distanceMeters / 1000,
      splineS: this.physics.splineS,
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
      cameraMode: this.cameraRig.mode,
      isPhotoMode: this.isPausedPhoto,
      customModelName: this.customCar?.name ?? null,
      waterDepthM: this.physics.waterDepthM,
      aquaplaneFactor: this.physics.aquaplaneFactor,
      isSubmerged: this.physics.isWaterSubmerged,
      isHydroLocked: this.physics.isHydroLocked,
      waterAlert: this.physics.waterAlert,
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
    this.photoController.dispose();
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
