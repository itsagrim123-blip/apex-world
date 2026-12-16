import React, { useEffect, useRef, useState } from 'react';
import { useDeviceProfile } from './engine/DeviceProfile';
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

export const App: React.FC = () => {
  const deviceProfile = useDeviceProfile();
  const mountRef = useRef<HTMLDivElement | null>(null);
  const engineRef = useRef<GameEngine | null>(null);
  const garageOpenRef = useRef(false);

  const [telemetry, setTelemetry] = useState<TelemetrySnapshot | null>(null);
  const [tuning, setTuning] = useState<TuningConfig>(DEFAULT_TUNING);
  const [world, setWorld] = useState<WorldSettings>(DEFAULT_WORLD_SETTINGS);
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

  const setShowroomState = (next: boolean) => {
    garageOpenRef.current = next;
    setGarageOpen(next);
    if (next) {
      setModeModalOpen(false);
    }
    engineRef.current?.setShowroomOpen(next);
  };

  useEffect(() => {
    const container = mountRef.current;
    if (!container) return;

    const engine = new GameEngine(container);
    engineRef.current = engine;

    engine.onTelemetry((snap) => setTelemetry(snap));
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
      unsubGarage();
      unsubMode();
      engine.dispose();
      engineRef.current = null;
    };
  }, []);

  const handleTuning = (partial: Partial<TuningConfig>) => {
    engineRef.current?.updateTuning(partial);
  };

  const handleWorld = (partial: Partial<WorldSettings>) => {
    engineRef.current?.updateWorldSettings(partial);
  };

  const handleSelectMode = (mode: GameModeId) => {
    setModeModalOpen(false);
    setGraphicsOpen(false);
    setShowroomState(false);
    engineRef.current?.setMode(mode);
  };

  const modeState = telemetry?.modeState;
  const bestTimes = engineRef.current?.getBestTimes() ?? { raceSec: null, timeAttackSec: null };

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
            onControlsChange={(inputs) => engineRef.current?.setExternalControls(inputs)}
            onAction={(action) => engineRef.current?.triggerInputAction(action)}
            onToggleGarage={() => setShowroomState(!garageOpenRef.current)}
            onOpenModeSwitcher={() => setModeModalOpen(true)}
            onOpenGraphics={() => setGraphicsOpen(true)}
            onToggleMute={() => handleWorld({ soundMuted: !world.soundMuted })}
            onToggleUnit={() =>
              handleWorld({ speedUnit: world.speedUnit === 'KMH' ? 'MPH' : 'KMH' })
            }
          />
        ) : (
          <HUD
            telemetry={telemetry}
            tuning={tuning}
            world={world}
            garageOpen={garageOpen}
            onToggleGarage={() => setShowroomState(!garageOpenRef.current)}
            onOpenModeSwitcher={() => setModeModalOpen(true)}
            onOpenGraphics={() => setGraphicsOpen(true)}
            onCycleCamera={() => engineRef.current?.cycleCamera()}
            onToggleLights={() => engineRef.current?.toggleHeadlights()}
            onCycleTimeWeather={() => engineRef.current?.cycleTimeAndWeather()}
            onTogglePhoto={() => {
              setShowroomState(false);
              setModeModalOpen(false);
              setGraphicsOpen(false);
              engineRef.current?.togglePhotoMode();
            }}
            onToggleMute={() => handleWorld({ soundMuted: !world.soundMuted })}
            onResetCar={() => engineRef.current?.resetCar()}
            onToggleUnit={() =>
              handleWorld({ speedUnit: world.speedUnit === 'KMH' ? 'MPH' : 'KMH' })
            }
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
          onToggleRubberBanding={(enabled) => engineRef.current?.setRubberBanding(enabled)}
          onToggleGhost={(enabled) => engineRef.current?.setGhostEnabled(enabled)}
          onRestartRun={() => {
            setModeModalOpen(false);
            engineRef.current?.restartCurrentMode();
          }}
          onClearBestTimes={() => engineRef.current?.clearPersonalBest()}
          onClose={() => setModeModalOpen(false)}
        />
      )}

      {telemetry && !telemetry.isPhotoMode && !garageOpen && modeState?.resultsSummary && (
        <PostRunCard
          results={modeState.resultsSummary}
          speedUnit={world.speedUnit}
          onRestart={() => engineRef.current?.restartCurrentMode()}
          onOpenModeSwitcher={() => setModeModalOpen(true)}
          onExitToFreeRoam={() => engineRef.current?.setMode('freeroam')}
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
          onExitGarage={() => setShowroomState(false)}
          onOpenGraphics={() => setGraphicsOpen(true)}
          onSelectPreset={(preset) => engineRef.current?.setShowroomPreset(preset)}
          onChangeCustomization={(partial) => engineRef.current?.updateCustomization(partial)}
          onChangeTuning={handleTuning}
          onChangeWorld={handleWorld}
          onSaveBuildSlot={(slot, name) => engineRef.current?.saveBuildSlot(slot, name)}
          onLoadBuildSlot={(slot) => engineRef.current?.loadBuildSlot(slot)}
          onRenameBuildSlot={(slot, name) => engineRef.current?.renameBuildSlot(slot, name)}
          onLoadGlb={async (file) => {
            await engineRef.current?.loadCustomCarFile(file);
          }}
          onRestoreDefaultCar={() => engineRef.current?.clearCustomCar()}
        />
      )}

      {telemetry && telemetry.isPhotoMode && !garageOpen && (
        <ProPhotoModeOverlay
          settings={photoSettings}
          world={world}
          onChangeSettings={(partial) => engineRef.current?.updatePhotoSettings(partial)}
          onChangeWorld={handleWorld}
          onExportPng={() => engineRef.current?.captureScreenshot()}
          onExit={() => engineRef.current?.togglePhotoMode()}
          onResetCamera={() => engineRef.current?.resetPhotoCamera()}
          onResetSettings={() => engineRef.current?.resetPhotoSettings()}
          bokehDofEnabled={graphicsSettings.bokehDof}
        />
      )}

      <GraphicsSettingsModal
        open={graphicsOpen}
        settings={graphicsSettings}
        effectiveRenderScale={telemetry?.effectiveRenderScale}
        currentExposure={telemetry?.currentExposure}
        fps={telemetry?.fps}
        onChangeSettings={(partial) => engineRef.current?.updateGraphicsSettings(partial)}
        onSelectPreset={(preset) => engineRef.current?.selectGraphicsPreset(preset)}
        onResetOverrides={() => engineRef.current?.resetGraphicsOverrides()}
        onClose={() => setGraphicsOpen(false)}
      />
    </div>
  );
};

export default App;
