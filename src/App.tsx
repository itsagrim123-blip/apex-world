import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { LOOK_SPEC } from './core/PerfAndLookSpec';
import { useDeviceProfile } from './engine/DeviceProfile';
import type { ControlInputs, InputAction } from './physics/CannonPhysicsContract';
import { GameEngine } from './engine/GameEngine';
import {
  DEFAULT_CUSTOMIZATION,
  DEFAULT_GRAPHICS_SETTINGS,
  DEFAULT_PHOTO_MODE_SETTINGS,
  DEFAULT_TUNING,
  DEFAULT_WORLD_SETTINGS,
  type CustomizationConfig,
  type GameModeId,
  type GraphicsSettings,
  type PhotoModeSettings,
  type SavedCarBuild,
  type ShowroomCameraPreset,
  type TelemetrySnapshot,
  type TuningConfig,
  type WorldSettings,
} from './types/sim';
import { HUD } from './ui/HUD';
import { MobileHUD } from './ui/mobile/MobileHUD';
import { ShowroomGarageOverlay } from './ui/garage/ShowroomGarageOverlay';
import { ModeSwitcherModal, PostRunCard, RaceHudOverlay } from './ui/race';
import { GraphicsSettingsModal, PerfTelemetryPill } from './ui/graphics';
import { ProPhotoModeOverlay } from './ui/photomode';

const TELEMETRY_INTERVAL_MS = 1000 / LOOK_SPEC.ui.telemetryRateHz;

function isDiscreteTelemetryTransition(
  prev: TelemetrySnapshot | null,
  next: TelemetrySnapshot
): boolean {
  if (!prev) return true;
  if (next.gear !== prev.gear || next.gearLabel !== prev.gearLabel) return true;
  if (
    next.isPhotoMode !== prev.isPhotoMode ||
    next.inShowroom !== prev.inShowroom ||
    next.cameraMode !== prev.cameraMode ||
    next.headlightsOn !== prev.headlightsOn
  ) {
    return true;
  }
  if (
    next.isSubmerged !== prev.isSubmerged ||
    next.isHydroLocked !== prev.isHydroLocked ||
    next.waterAlert !== prev.waterAlert
  ) {
    return true;
  }
  if (next.biome !== prev.biome) return true;

  const prevMode = prev.modeState;
  const nextMode = next.modeState;
  if (
    prevMode?.mode !== nextMode?.mode ||
    prevMode?.status !== nextMode?.status ||
    prevMode?.checkpointsCleared !== nextMode?.checkpointsCleared ||
    Boolean(prevMode?.resultsSummary?.finished) !== Boolean(nextMode?.resultsSummary?.finished)
  ) {
    return true;
  }

  return false;
}

export const App: React.FC = () => {
  const deviceProfile = useDeviceProfile();
  const mountRef = useRef<HTMLDivElement | null>(null);
  const engineRef = useRef<GameEngine | null>(null);
  const garageOpenRef = useRef(false);

  const [telemetry, setTelemetry] = useState<TelemetrySnapshot | null>(null);
  const [tuning, setTuning] = useState<TuningConfig>(DEFAULT_TUNING);
  const [world, setWorld] = useState<WorldSettings>(DEFAULT_WORLD_SETTINGS);
  const worldRef = useRef<WorldSettings>(world);
  worldRef.current = world;
  const [graphicsSettings, setGraphicsSettings] = useState<GraphicsSettings>(
    DEFAULT_GRAPHICS_SETTINGS
  );
  const [photoSettings, setPhotoSettings] = useState<PhotoModeSettings>(
    DEFAULT_PHOTO_MODE_SETTINGS
  );
  const [customization, setCustomization] = useState<CustomizationConfig>(DEFAULT_CUSTOMIZATION);
  const [savedBuilds, setSavedBuilds] = useState<SavedCarBuild[]>([]);
  const [activeBuildSlot, setActiveBuildSlot] = useState<0 | 1 | 2>(0);
  const [showroomPreset, setShowroomPreset] = useState<ShowroomCameraPreset>('hero');
  const [garageOpen, setGarageOpen] = useState(false);
  const [modeModalOpen, setModeModalOpen] = useState(false);
  const [graphicsOpen, setGraphicsOpen] = useState(false);

  const setShowroomState = useCallback((next: boolean) => {
    garageOpenRef.current = next;
    setGarageOpen(next);
    if (next) {
      setModeModalOpen(false);
    }
    engineRef.current?.setShowroomOpen(next);
  }, []);

  useEffect(() => {
    const container = mountRef.current;
    if (!container) return;

    const engine = new GameEngine(container);
    engineRef.current = engine;

    let lastTelemetry: TelemetrySnapshot | null = null;
    let lastEmitMs = 0;
    let pendingSnap: TelemetrySnapshot | null = null;
    let throttleTimer: number | null = null;

    const commitTelemetry = (snap: TelemetrySnapshot, nowMs: number) => {
      lastTelemetry = snap;
      lastEmitMs = nowMs;
      pendingSnap = null;
      setTelemetry(snap);
    };

    engine.onTelemetry((snap) => {
      const nowMs = performance.now();
      const elapsedMs = nowMs - lastEmitMs;
      if (isDiscreteTelemetryTransition(lastTelemetry, snap) || elapsedMs >= TELEMETRY_INTERVAL_MS) {
        if (throttleTimer !== null) {
          window.clearTimeout(throttleTimer);
          throttleTimer = null;
        }
        commitTelemetry(snap, nowMs);
        return;
      }

      pendingSnap = snap;
      if (throttleTimer === null) {
        const waitMs = Math.max(1, Math.ceil(TELEMETRY_INTERVAL_MS - elapsedMs));
        throttleTimer = window.setTimeout(() => {
          throttleTimer = null;
          if (pendingSnap) {
            commitTelemetry(pendingSnap, performance.now());
          }
        }, waitMs);
      }
    });
    engine.onSettingsChanged((nextTuning, nextWorld) => {
      setTuning(nextTuning);
      setWorld(nextWorld);
    });
    engine.onGraphicsChanged((gfx, photo) => {
      setGraphicsSettings(gfx);
      setPhotoSettings(photo);
    });
    engine.onCustomizationChanged((cfg, builds, slot, preset) => {
      setCustomization(cfg);
      setSavedBuilds(builds);
      setActiveBuildSlot(slot);
      setShowroomPreset(preset);
    });
    const unsubGarage = engine.onToggleGarageHotkey(() => {
      const next = !garageOpenRef.current;
      garageOpenRef.current = next;
      setGarageOpen(next);
      if (next) {
        setModeModalOpen(false);
        setGraphicsOpen(false);
      }
      engine.setShowroomOpen(next);
    });
    const unsubMode = engine.onToggleModeMenuHotkey(() => {
      if (garageOpenRef.current) return;
      setModeModalOpen((prev) => !prev);
      setGraphicsOpen(false);
    });

    engine.start();

    return () => {
      if (throttleTimer !== null) {
        window.clearTimeout(throttleTimer);
        throttleTimer = null;
      }
      unsubGarage();
      unsubMode();
      engine.dispose();
      engineRef.current = null;
    };
  }, []);

  const handleTuning = useCallback((partial: Partial<TuningConfig>) => {
    engineRef.current?.updateTuning(partial);
  }, []);

  const handleWorld = useCallback((partial: Partial<WorldSettings>) => {
    engineRef.current?.updateWorldSettings(partial);
  }, []);

  const handleSelectMode = useCallback(
    (mode: GameModeId) => {
      setModeModalOpen(false);
      setGraphicsOpen(false);
      setShowroomState(false);
      engineRef.current?.setMode(mode);
    },
    [setShowroomState]
  );

  const handleControlsChange = useCallback((inputs: Partial<ControlInputs> | null) => {
    engineRef.current?.setExternalControls(inputs);
  }, []);

  const handleInputAction = useCallback((action: InputAction) => {
    engineRef.current?.triggerInputAction(action);
  }, []);

  const handleToggleGarage = useCallback(() => {
    setShowroomState(!garageOpenRef.current);
  }, [setShowroomState]);

  const handleExitGarage = useCallback(() => {
    setShowroomState(false);
  }, [setShowroomState]);

  const handleOpenModeSwitcher = useCallback(() => {
    setModeModalOpen(true);
  }, []);

  const handleCloseModeSwitcher = useCallback(() => {
    setModeModalOpen(false);
  }, []);

  const handleOpenGraphics = useCallback(() => {
    setGraphicsOpen(true);
  }, []);

  const handleCloseGraphics = useCallback(() => {
    setGraphicsOpen(false);
  }, []);

  const handleCycleCamera = useCallback(() => {
    engineRef.current?.cycleCamera();
  }, []);

  const handleToggleLights = useCallback(() => {
    engineRef.current?.toggleHeadlights();
  }, []);

  const handleCycleTimeWeather = useCallback(() => {
    engineRef.current?.cycleTimeAndWeather();
  }, []);

  const handleTogglePhoto = useCallback(() => {
    setShowroomState(false);
    setModeModalOpen(false);
    setGraphicsOpen(false);
    engineRef.current?.togglePhotoMode();
  }, [setShowroomState]);

  const handleToggleMute = useCallback(() => {
    handleWorld({ soundMuted: !worldRef.current.soundMuted });
  }, [handleWorld]);

  const handleResetCar = useCallback(() => {
    engineRef.current?.resetCar();
  }, []);

  const handleToggleUnit = useCallback(() => {
    handleWorld({ speedUnit: worldRef.current.speedUnit === 'KMH' ? 'MPH' : 'KMH' });
  }, [handleWorld]);

  const handleToggleRubberBanding = useCallback((enabled: boolean) => {
    engineRef.current?.setRubberBanding(enabled);
  }, []);

  const handleToggleGhost = useCallback((enabled: boolean) => {
    engineRef.current?.setGhostEnabled(enabled);
  }, []);

  const handleRestartRunModal = useCallback(() => {
    setModeModalOpen(false);
    engineRef.current?.restartCurrentMode();
  }, []);

  const handleRestartRun = useCallback(() => {
    engineRef.current?.restartCurrentMode();
  }, []);

  const handleClearBestTimes = useCallback(() => {
    engineRef.current?.clearPersonalBest();
  }, []);

  const handleExitToFreeRoam = useCallback(() => {
    engineRef.current?.setMode('freeroam');
  }, []);

  const handleSelectShowroomPreset = useCallback((preset: ShowroomCameraPreset) => {
    engineRef.current?.setShowroomPreset(preset);
  }, []);

  const handleChangeCustomization = useCallback((partial: Partial<CustomizationConfig>) => {
    engineRef.current?.updateCustomization(partial);
  }, []);

  const handleSaveBuildSlot = useCallback((slot: 0 | 1 | 2, name?: string) => {
    engineRef.current?.saveBuildSlot(slot, name);
  }, []);

  const handleLoadBuildSlot = useCallback((slot: 0 | 1 | 2) => {
    engineRef.current?.loadBuildSlot(slot);
  }, []);

  const handleRenameBuildSlot = useCallback((slot: 0 | 1 | 2, name: string) => {
    engineRef.current?.renameBuildSlot(slot, name);
  }, []);

  const handleLoadGlb = useCallback(async (file: File) => {
    await engineRef.current?.loadCustomCarFile(file);
  }, []);

  const handleRestoreDefaultCar = useCallback(() => {
    engineRef.current?.clearCustomCar();
  }, []);

  const handleChangePhotoSettings = useCallback((partial: Partial<PhotoModeSettings>) => {
    engineRef.current?.updatePhotoSettings(partial);
  }, []);

  const handleExportPng = useCallback(() => engineRef.current?.captureScreenshot(), []);
  const handleExitPhoto = useCallback(() => {
    engineRef.current?.togglePhotoMode();
  }, []);
  const handleResetPhotoCamera = useCallback(() => {
    engineRef.current?.resetPhotoCamera();
  }, []);
  const handleResetPhotoSettings = useCallback(() => {
    engineRef.current?.resetPhotoSettings();
  }, []);

  const handleChangeGraphics = useCallback((partial: Partial<GraphicsSettings>) => {
    engineRef.current?.updateGraphicsSettings(partial);
  }, []);

  const handleSelectGraphicsPreset = useCallback((preset: GraphicsSettings['preset']) => {
    engineRef.current?.selectGraphicsPreset(preset);
  }, []);

  const handleResetGraphicsOverrides = useCallback(() => {
    engineRef.current?.resetGraphicsOverrides();
  }, []);

  const modeState = telemetry?.modeState;
  const bestTimes = useMemo(
    () =>
      modeModalOpen
        ? (engineRef.current?.getBestTimes() ?? { raceSec: null, timeAttackSec: null })
        : { raceSec: null, timeAttackSec: null },
    [modeModalOpen]
  );

  return (
    <div style={{ width: '100vw', height: '100dvh', position: 'relative', overflow: 'hidden', touchAction: 'none' }}>
      <div ref={mountRef} style={{ width: '100%', height: '100%' }} />

      {telemetry && !telemetry.isPhotoMode && !garageOpen && (
        deviceProfile.isMobileHudActive ? (
          <MobileHUD
            telemetry={telemetry}
            tuning={tuning}
            world={world}
            garageOpen={garageOpen}
            isPortrait={deviceProfile.hardware.isPortrait}
            onControlsChange={handleControlsChange}
            onAction={handleInputAction}
            onToggleGarage={handleToggleGarage}
            onOpenModeSwitcher={handleOpenModeSwitcher}
            onOpenGraphics={handleOpenGraphics}
            onToggleMute={handleToggleMute}
            onToggleUnit={handleToggleUnit}
          />
        ) : (
          <HUD
            telemetry={telemetry}
            tuning={tuning}
            world={world}
            garageOpen={garageOpen}
            onToggleGarage={handleToggleGarage}
            onOpenModeSwitcher={handleOpenModeSwitcher}
            onOpenGraphics={handleOpenGraphics}
            onCycleCamera={handleCycleCamera}
            onToggleLights={handleToggleLights}
            onCycleTimeWeather={handleCycleTimeWeather}
            onTogglePhoto={handleTogglePhoto}
            onToggleMute={handleToggleMute}
            onResetCar={handleResetCar}
            onToggleUnit={handleToggleUnit}
          />
        )
      )}

      <PerfTelemetryPill />

      {telemetry && !telemetry.isPhotoMode && !garageOpen && modeState && (
        <RaceHudOverlay
          modeState={modeState}
          speedUnit={world.speedUnit}
          garageOpen={garageOpen}
        />
      )}

      {telemetry && !telemetry.isPhotoMode && !garageOpen && (
        <ModeSwitcherModal
          open={modeModalOpen}
          currentMode={modeState?.mode ?? 'freeroam'}
          rubberBanding={modeState?.rubberBanding ?? true}
          ghostEnabled={modeState?.ghostEnabled ?? true}
          bestTimeAttackSec={bestTimes.timeAttackSec}
          bestRaceSec={bestTimes.raceSec}
          onSelectMode={handleSelectMode}
          onToggleRubberBanding={handleToggleRubberBanding}
          onToggleGhost={handleToggleGhost}
          onRestartRun={handleRestartRunModal}
          onClearBestTimes={handleClearBestTimes}
          onClose={handleCloseModeSwitcher}
        />
      )}

      {telemetry && !telemetry.isPhotoMode && !garageOpen && modeState?.resultsSummary && (
        <PostRunCard
          results={modeState.resultsSummary}
          speedUnit={world.speedUnit}
          onRestart={handleRestartRun}
          onOpenModeSwitcher={handleOpenModeSwitcher}
          onExitToFreeRoam={handleExitToFreeRoam}
        />
      )}

      {telemetry && !telemetry.isPhotoMode && garageOpen && (
        <ShowroomGarageOverlay
          open={garageOpen}
          customization={customization}
          tuning={tuning}
          world={world}
          activePreset={showroomPreset}
          savedBuilds={savedBuilds}
          activeBuildSlot={activeBuildSlot}
          customModelName={telemetry.customModelName}
          onExitGarage={handleExitGarage}
          onOpenGraphics={handleOpenGraphics}
          onSelectPreset={handleSelectShowroomPreset}
          onChangeCustomization={handleChangeCustomization}
          onChangeTuning={handleTuning}
          onChangeWorld={handleWorld}
          onSaveBuildSlot={handleSaveBuildSlot}
          onLoadBuildSlot={handleLoadBuildSlot}
          onRenameBuildSlot={handleRenameBuildSlot}
          onLoadGlb={handleLoadGlb}
          onRestoreDefaultCar={handleRestoreDefaultCar}
        />
      )}

      {telemetry && telemetry.isPhotoMode && !garageOpen && (
        <ProPhotoModeOverlay
          settings={photoSettings}
          world={world}
          onChangeSettings={handleChangePhotoSettings}
          onChangeWorld={handleWorld}
          onExportPng={handleExportPng}
          onExit={handleExitPhoto}
          onResetCamera={handleResetPhotoCamera}
          onResetSettings={handleResetPhotoSettings}
          bokehDofEnabled={graphicsSettings.bokehDof}
        />
      )}

      <GraphicsSettingsModal
        open={graphicsOpen}
        settings={graphicsSettings}
        effectiveRenderScale={graphicsOpen ? telemetry?.effectiveRenderScale : undefined}
        currentExposure={graphicsOpen ? telemetry?.currentExposure : undefined}
        fps={graphicsOpen ? telemetry?.fps : undefined}
        onChangeSettings={handleChangeGraphics}
        onSelectPreset={handleSelectGraphicsPreset}
        onResetOverrides={handleResetGraphicsOverrides}
        onClose={handleCloseGraphics}
      />
    </div>
  );
};

export default App;
