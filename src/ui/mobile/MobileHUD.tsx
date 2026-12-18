import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  Aperture,
  Camera,
  ChevronDown,
  ChevronUp,
  CloudRain,
  Flag,
  Gamepad2,
  Lightbulb,
  Menu,
  MoveHorizontal,
  RotateCcw,
  SlidersHorizontal,
  Smartphone,
  Sparkles,
  Sun,
  Timer,
  Vibrate,
  Volume2,
  VolumeX,
  X,
} from 'lucide-react';
import type { ControlInputs, InputAction } from '../../physics/CannonPhysicsContract';
import type { TelemetrySnapshot, TuningConfig, WorldSettings } from '../../types/sim';
import { GyroController, type GyroPermissionState } from './GyroController';
import { TouchControls, triggerHaptic, type SteerMode } from './TouchControls';
import './mobile.css';

export interface MobileHUDProps {
  telemetry: TelemetrySnapshot;
  tuning: TuningConfig;
  world: WorldSettings;
  garageOpen: boolean;
  isPortrait: boolean;
  onControlsChange: (inputs: Partial<ControlInputs> | null) => void;
  onAction: (action: InputAction) => void;
  onToggleGarage: () => void;
  onOpenModeSwitcher?: () => void;
  onOpenGraphics?: () => void;
  onToggleMute: () => void;
  onToggleUnit: () => void;
}

const STEER_MODE_STORAGE_KEY = 'apex_infinite_mobile_steer_mode_v1';
const HAPTICS_STORAGE_KEY = 'apex_infinite_mobile_haptics_v1';
const RPM_SEGMENTS = 14;

const STEER_MODE_ORDER: readonly SteerMode[] = ['buttons', 'slider', 'gyro'];

function readStoredSteerMode(): SteerMode {
  try {
    const v = localStorage.getItem(STEER_MODE_STORAGE_KEY);
    if (v === 'buttons' || v === 'slider' || v === 'gyro') return v;
  } catch {
    // ignore storage errors
  }
  return 'buttons';
}

function readStoredHaptics(): boolean {
  try {
    const v = localStorage.getItem(HAPTICS_STORAGE_KEY);
    if (v === '0' || v === 'false') return false;
  } catch {
    // ignore storage errors
  }
  return true;
}

function getRpmSegmentClass(index: number, litCount: number): string {
  if (index >= litCount) return 'apex-rpm-seg';
  const ratio = (index + 1) / RPM_SEGMENTS;
  if (ratio > 0.85) return 'apex-rpm-seg lit-red';
  if (ratio > 0.64) return 'apex-rpm-seg lit-amber';
  if (ratio > 0.35) return 'apex-rpm-seg lit-mid';
  return 'apex-rpm-seg lit-cool';
}

interface MobileQuickActionsProps {
  steerMode: SteerMode;
  hapticsEnabled: boolean;
  headlightsOn: boolean;
  weather: WorldSettings['weather'];
  drawerOpen: boolean;
  onCycleSteerMode: () => void;
  onToggleHaptics: () => void;
  onAction: (action: InputAction) => void;
  onToggleDrawer: () => void;
}

const MobileQuickActions = React.memo<MobileQuickActionsProps>(
  ({
    steerMode,
    hapticsEnabled,
    headlightsOn,
    weather,
    drawerOpen,
    onCycleSteerMode,
    onToggleHaptics,
    onAction,
    onToggleDrawer,
  }) => {
    const steerIcon =
      steerMode === 'buttons' ? (
        <Gamepad2 size={15} />
      ) : steerMode === 'slider' ? (
        <MoveHorizontal size={15} />
      ) : (
        <Smartphone size={15} />
      );
    const steerShortLabel =
      steerMode === 'buttons' ? 'PAD' : steerMode === 'slider' ? 'SLD' : 'TILT';

    return (
      <div className="apex-carbon-glass apex-quick-actions">
        <button
          type="button"
          className={`apex-mobile-btn ${steerMode === 'gyro' ? 'is-cyan' : ''}`}
          onClick={onCycleSteerMode}
          aria-label={`Steer mode ${steerMode}`}
          title="Cycle Steering Mode (Pad / Slider / Tilt)"
        >
          {steerIcon}
          <span className="apex-mobile-btn-label">{steerShortLabel}</span>
        </button>

        <button
          type="button"
          className={`apex-mobile-btn ${hapticsEnabled ? 'is-active' : ''}`}
          onClick={onToggleHaptics}
          aria-label={hapticsEnabled ? 'Mute Haptics' : 'Enable Haptics'}
          aria-pressed={hapticsEnabled}
          title="Toggle Haptic Feedback"
        >
          <Vibrate size={15} />
          <span className="apex-mobile-btn-label">{hapticsEnabled ? 'VIB' : 'OFF'}</span>
        </button>

        <button
          type="button"
          className="apex-mobile-btn"
          onClick={() => onAction('cycleCamera')}
          aria-label="Cycle Camera"
          title="Cycle Camera"
        >
          <Camera size={15} />
          <span className="apex-mobile-btn-label">CAM</span>
        </button>

        <button
          type="button"
          className={`apex-mobile-btn apex-mobile-btn-hide-xs ${
            headlightsOn ? 'is-active' : ''
          }`}
          onClick={() => onAction('toggleLights')}
          aria-label="Toggle Headlights"
          aria-pressed={headlightsOn}
          title="Headlights"
        >
          <Lightbulb size={15} />
          <span className="apex-mobile-btn-label">LIT</span>
        </button>

        <button
          type="button"
          className="apex-mobile-btn apex-mobile-btn-hide-xs"
          onClick={() => onAction('cycleTimeWeather')}
          aria-label="Cycle Time and Weather"
          title="Cycle Time & Weather"
        >
          {weather === 'rain' ? <CloudRain size={15} /> : <Sun size={15} />}
          <span className="apex-mobile-btn-label">SKY</span>
        </button>

        <button
          type="button"
          className="apex-mobile-btn apex-mobile-btn-hide-xs"
          onClick={() => onAction('resetCar')}
          aria-label="Reset Car"
          title="Pit Reset"
        >
          <RotateCcw size={15} />
          <span className="apex-mobile-btn-label">RST</span>
        </button>

        <button
          type="button"
          className={`apex-mobile-btn ${drawerOpen ? 'is-active' : ''}`}
          onClick={onToggleDrawer}
          aria-label="Toggle Menu Drawer"
          aria-expanded={drawerOpen}
          title="More Controls"
        >
          {drawerOpen ? <X size={16} /> : <Menu size={16} />}
          <span className="apex-mobile-btn-label">MENU</span>
        </button>
      </div>
    );
  }
);

const MobileHUDImpl: React.FC<MobileHUDProps> = ({
  telemetry,
  tuning,
  world,
  garageOpen,
  isPortrait,
  onControlsChange,
  onAction,
  onToggleGarage,
  onOpenModeSwitcher,
  onOpenGraphics,
  onToggleMute,
  onToggleUnit,
}) => {
  const [steerMode, setSteerMode] = useState<SteerMode>(readStoredSteerMode);
  const [hapticsEnabled, setHapticsEnabled] = useState<boolean>(readStoredHaptics);
  const [drawerOpen, setDrawerOpen] = useState(false);
  const [playAnyway, setPlayAnyway] = useState(false);

  const gyroController = useMemo(
    () =>
      new GyroController({
        deadzoneDeg: 4,
        maxTiltDeg: 30,
        timeConstantSec: 0.12,
      }),
    []
  );

  const [gyroPermission, setGyroPermission] = useState<GyroPermissionState>(() =>
    gyroController.getPermission()
  );

  const onControlsChangeRef = useRef(onControlsChange);
  onControlsChangeRef.current = onControlsChange;

  // Dispose gyro controller and release touch overrides cleanly on unmount
  useEffect(() => {
    const unsub = gyroController.subscribe(() => {
      setGyroPermission(gyroController.getPermission());
    });
    return () => {
      unsub();
      gyroController.dispose();
      onControlsChangeRef.current(null);
    };
  }, [gyroController]);

  const showPortraitLock = isPortrait && !playAnyway;
  const controlsSuppressed = garageOpen || telemetry.isPhotoMode || showPortraitLock;

  // Clear virtual controls whenever HUD enters modal/portrait-lock/garage/photo state
  useEffect(() => {
    if (controlsSuppressed) {
      onControlsChangeRef.current(null);
    }
  }, [controlsSuppressed]);

  const setAndPersistSteerMode = useCallback((next: SteerMode) => {
    setSteerMode(next);
    try {
      localStorage.setItem(STEER_MODE_STORAGE_KEY, next);
    } catch {
      // ignore
    }
  }, []);

  const handleRequestGyroPermission = useCallback(() => {
    // Must initiate synchronously inside user click/tap handler for iOS 13+ Safari
    const permPromise = gyroController.requestPermission();
    void permPromise.then((res) => {
      setGyroPermission(res);
      if (res === 'granted') {
        gyroController.start();
      }
    });
  }, [gyroController]);

  const handleCycleSteerMode = useCallback(() => {
    setSteerMode((prev) => {
      const idx = STEER_MODE_ORDER.indexOf(prev);
      const next = STEER_MODE_ORDER[(idx + 1) % STEER_MODE_ORDER.length];
      triggerHaptic(hapticsEnabled, 12);
      if (next === 'gyro') {
        handleRequestGyroPermission();
      }
      try {
        localStorage.setItem(STEER_MODE_STORAGE_KEY, next);
      } catch {
        // ignore
      }
      return next;
    });
  }, [hapticsEnabled, handleRequestGyroPermission]);

  const handleToggleHaptics = useCallback(() => {
    setHapticsEnabled((prev) => {
      const next = !prev;
      try {
        localStorage.setItem(HAPTICS_STORAGE_KEY, next ? '1' : '0');
      } catch {
        // ignore
      }
      if (next) {
        triggerHaptic(true, 16);
      }
      return next;
    });
  }, []);

  const handleToggleDrawer = useCallback(() => {
    triggerHaptic(hapticsEnabled, 10);
    setDrawerOpen((prev) => !prev);
  }, [hapticsEnabled]);

  const handleEnterFullscreen = async () => {
    triggerHaptic(hapticsEnabled, 12);
    try {
      const rootEl = document.documentElement as HTMLElement & {
        webkitRequestFullscreen?: () => Promise<void> | void;
      };
      if (!document.fullscreenElement) {
        if (typeof rootEl.requestFullscreen === 'function') {
          await rootEl.requestFullscreen();
        } else if (typeof rootEl.webkitRequestFullscreen === 'function') {
          await rootEl.webkitRequestFullscreen();
        }
      }
    } catch {
      // Ignore fullscreen rejection on iOS Safari / restricted webviews
    }

    try {
      const orientation = screen.orientation as ScreenOrientation & {
        lock?: (mode: string) => Promise<void>;
      };
      await orientation?.lock?.('landscape');
    } catch {
      // Ignore orientation lock rejection when unsupported
    }
  };

  const fireAction = useCallback(
    (action: InputAction) => {
      triggerHaptic(hapticsEnabled, 12);
      onAction(action);
    },
    [hapticsEnabled, onAction]
  );

  if (garageOpen || telemetry.isPhotoMode) {
    return null;
  }

  if (showPortraitLock) {
    return (
      <div className="apex-portrait-lock" role="dialog" aria-modal="true" aria-label="Rotate device">
        <div className="apex-carbon-glass apex-portrait-card">
          <div className="apex-rotate-graphic" aria-hidden="true">
            <svg
              className="apex-rotate-phone-svg"
              width="34"
              height="34"
              viewBox="0 0 24 24"
              fill="none"
              stroke="currentColor"
              strokeWidth="2"
              strokeLinecap="round"
              strokeLinejoin="round"
            >
              <rect x="7" y="2" width="10" height="20" rx="2" />
              <line x1="11" y1="18" x2="13" y2="18" />
            </svg>
          </div>
          <div className="apex-portrait-title">Rotate for Best Driving View</div>
          <div className="apex-portrait-sub">
            APEX INFINITE is tuned for two-thumb landscape racing with variable throttle, N2O arc,
            and wide horizon visibility.
          </div>
          <div className="apex-portrait-actions">
            <button type="button" className="apex-btn-primary" onClick={handleEnterFullscreen}>
              Enter Fullscreen
            </button>
            <button
              type="button"
              className="apex-btn-secondary"
              onClick={() => {
                triggerHaptic(hapticsEnabled, 10);
                setPlayAnyway(true);
              }}
            >
              Play Anyway
            </button>
          </div>
        </div>
      </div>
    );
  }

  const displaySpeed = Math.round(
    world.speedUnit === 'KMH' ? telemetry.speedKmh : telemetry.speedMph
  );
  const rpmNorm = Math.max(0, Math.min(1, telemetry.rpm / Math.max(1, telemetry.maxRpm)));
  const isRedline = rpmNorm > 0.89;
  const litSegments = Math.round(rpmNorm * RPM_SEGMENTS);
  const isManual = tuning.transmission === 'MANUAL';

  return (
    <div className="apex-mobile-hud">
      {/* TOP COMPACT RACING STRIP */}
      <div className="apex-mobile-top">
        {/* Top-Left: Speed, Gear, Segmented RPM Bar & Compact Drift/Combo */}
        <div className="apex-top-left-stack">
          <div className="apex-carbon-glass apex-telem-capsule">
            <div className="apex-telem-row">
              <button
                type="button"
                className="apex-speed-btn"
                onClick={() => {
                  triggerHaptic(hapticsEnabled, 10);
                  onToggleUnit();
                }}
                title="Tap to switch KM/H or MPH"
              >
                <span className="tabular apex-speed-value">{displaySpeed}</span>
                <span className="apex-speed-unit">
                  {world.speedUnit === 'KMH' ? 'KM/H' : 'MPH'}
                </span>
              </button>

              <div className="apex-gear-cluster">
                {isManual && (
                  <button
                    type="button"
                    className="apex-shift-btn"
                    aria-label="Shift Down"
                    onClick={() => fireAction('shiftDown')}
                  >
                    <ChevronDown size={17} />
                  </button>
                )}

                <div
                  className={`tabular apex-gear-pill ${isRedline ? 'is-redline' : ''}`}
                  aria-label={`Gear ${telemetry.gearLabel}`}
                >
                  {telemetry.gearLabel}
                </div>

                {isManual && (
                  <button
                    type="button"
                    className="apex-shift-btn"
                    aria-label="Shift Up"
                    onClick={() => fireAction('shiftUp')}
                  >
                    <ChevronUp size={17} />
                  </button>
                )}
              </div>
            </div>

            <div
              className={`apex-rpm-bar ${isRedline ? 'is-redline' : ''}`}
              role="progressbar"
              aria-label="Engine RPM"
              aria-valuemin={0}
              aria-valuemax={Math.round(telemetry.maxRpm)}
              aria-valuenow={Math.round(telemetry.rpm)}
            >
              {Array.from({ length: RPM_SEGMENTS }, (_, idx) => (
                <span key={idx} className={getRpmSegmentClass(idx, litSegments)} />
              ))}
            </div>
          </div>

          {/* Active Drift / Near-Miss Combo / Water Alert (pinned cleanly in top band) */}
          {(telemetry.isDrifting ||
            telemetry.comboMultiplier > 1.05 ||
            telemetry.nearMissCount > 0 ||
            telemetry.waterAlert) && (
            <div className="apex-top-badges">
              {telemetry.isDrifting && (
                <div className="tabular apex-combo-badge is-drift">
                  DRIFT {Math.abs(Math.round(telemetry.driftAngleDeg))}° +
                  {Math.round(telemetry.activeDriftScore)}
                </div>
              )}

              {(telemetry.comboMultiplier > 1.05 || telemetry.nearMissCount > 0) && (
                <div className="tabular apex-combo-badge">
                  <span style={{ color: '#fbbf24' }}>x{telemetry.comboMultiplier.toFixed(1)}</span>
                  <span>NM {telemetry.nearMissCount}</span>
                </div>
              )}

              {telemetry.waterAlert && (
                <div className="apex-combo-badge is-alert">{telemetry.waterAlert}</div>
              )}
            </div>
          )}
        </div>

        {/* Top-Right: >=44x44 Quick Buttons + Expandable Menu Drawer */}
        <div className="apex-top-right">
          <MobileQuickActions
            steerMode={steerMode}
            hapticsEnabled={hapticsEnabled}
            headlightsOn={telemetry.headlightsOn}
            weather={world.weather}
            drawerOpen={drawerOpen}
            onCycleSteerMode={handleCycleSteerMode}
            onToggleHaptics={handleToggleHaptics}
            onAction={fireAction}
            onToggleDrawer={handleToggleDrawer}
          />

          {drawerOpen && (
            <>
              <div
                className="apex-drawer-backdrop"
                onClick={() => setDrawerOpen(false)}
                aria-hidden="true"
              />
              <div
                className="apex-carbon-glass apex-mobile-drawer"
                role="menu"
                aria-label="Driving Menu"
              >
                <div className="apex-drawer-meta tabular">
                  <span>{telemetry.biomeName}</span>
                  <span>
                    {telemetry.fps} FPS · {telemetry.distanceKm.toFixed(1)} KM
                  </span>
                </div>

                <div className="apex-drawer-grid">
                  <button
                    type="button"
                    className={`apex-drawer-item ${garageOpen ? 'is-active' : ''}`}
                    onClick={() => {
                      triggerHaptic(hapticsEnabled, 12);
                      setDrawerOpen(false);
                      onToggleGarage();
                    }}
                  >
                    <SlidersHorizontal size={15} /> Garage
                  </button>

                  <button
                    type="button"
                    className={`apex-drawer-item ${
                      telemetry.modeState && telemetry.modeState.mode !== 'freeroam'
                        ? 'is-active'
                        : ''
                    }`}
                    onClick={() => {
                      triggerHaptic(hapticsEnabled, 12);
                      setDrawerOpen(false);
                      if (onOpenModeSwitcher) onOpenModeSwitcher();
                      else onAction('toggleModeMenu');
                    }}
                  >
                    {telemetry.modeState?.mode === 'time_attack' ? (
                      <Timer size={15} />
                    ) : (
                      <Flag size={15} />
                    )}{' '}
                    Mode
                  </button>

                  {onOpenGraphics && (
                    <button
                      type="button"
                      className="apex-drawer-item"
                      onClick={() => {
                        triggerHaptic(hapticsEnabled, 12);
                        setDrawerOpen(false);
                        onOpenGraphics();
                      }}
                    >
                      <Sparkles size={15} /> Graphics
                    </button>
                  )}

                  <button
                    type="button"
                    className="apex-drawer-item"
                    onClick={() => {
                      setDrawerOpen(false);
                      fireAction('togglePhoto');
                    }}
                  >
                    <Aperture size={15} /> Photo
                  </button>

                  <button
                    type="button"
                    className={`apex-drawer-item ${world.soundMuted ? '' : 'is-active'}`}
                    onClick={() => {
                      triggerHaptic(hapticsEnabled, 12);
                      onToggleMute();
                    }}
                  >
                    {world.soundMuted ? <VolumeX size={15} /> : <Volume2 size={15} />}
                    {world.soundMuted ? 'Muted' : 'Audio'}
                  </button>

                  <button
                    type="button"
                    className={`apex-drawer-item ${telemetry.headlightsOn ? 'is-active' : ''}`}
                    onClick={() => fireAction('toggleLights')}
                  >
                    <Lightbulb size={15} /> Lights
                  </button>

                  <button
                    type="button"
                    className="apex-drawer-item"
                    onClick={() => fireAction('cycleTimeWeather')}
                  >
                    {world.weather === 'rain' ? <CloudRain size={15} /> : <Sun size={15} />} Sky
                  </button>

                  <button
                    type="button"
                    className="apex-drawer-item"
                    onClick={() => {
                      setDrawerOpen(false);
                      fireAction('resetCar');
                    }}
                  >
                    <RotateCcw size={15} /> Reset
                  </button>
                </div>
              </div>
            </>
          )}
        </div>
      </div>

      {/* BOTTOM MULTI-TOUCH DRIVING CONTROLS */}
      <TouchControls
        steerMode={steerMode}
        nitrousPct={Math.round(telemetry.nitrousPct)}
        nitrousActive={telemetry.nitrousActive}
        hapticsEnabled={hapticsEnabled}
        gyroController={gyroController}
        gyroPermission={gyroPermission}
        onRequestGyroPermission={handleRequestGyroPermission}
        onSwitchSteerMode={setAndPersistSteerMode}
        onControlsChange={onControlsChange}
      />
    </div>
  );
};

export const MobileHUD = React.memo(MobileHUDImpl);
