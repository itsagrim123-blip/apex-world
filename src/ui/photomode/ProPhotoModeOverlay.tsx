import React, { useState } from 'react';
import {
  AlertTriangle,
  Aperture,
  Camera,
  Car,
  CloudRain,
  Crosshair,
  Eye,
  EyeOff,
  Lightbulb,
  Palette,
  RotateCcw,
  Sun,
  X,
} from 'lucide-react';
import { COLOR_LUT_LABELS } from '../../engine/postprocessing/FilmicGradeEffect';
import {
  DEFAULT_PHOTO_MODE_SETTINGS,
  type ColorLutPreset,
  type PhotoModeSettings,
  type TimeOfDayPreset,
  type WorldSettings,
} from '../../types/sim';

export interface ProPhotoModeOverlayProps {
  settings: PhotoModeSettings;
  world: WorldSettings;
  onChangeSettings: (partial: Partial<PhotoModeSettings>) => void;
  onChangeWorld: (partial: Partial<WorldSettings>) => void;
  onExportPng: () => void | Promise<void>;
  onExit: () => void;
  onResetCamera?: () => void;
  onResetSettings?: () => void;
  bokehDofEnabled?: boolean;
}

type PhotoTabId = 'lens' | 'grading' | 'pose';

const SHUTTER_STOPS = [
  30, 45, 60, 90, 125, 160, 250, 320, 500, 750, 1000, 1500, 2000,
] as const;

const LUT_PRESETS: Array<{ id: ColorLutPreset; label: string }> = [
  { id: 'natural_filmic', label: COLOR_LUT_LABELS.natural_filmic },
  { id: 'golden_kodak', label: COLOR_LUT_LABELS.golden_kodak },
  { id: 'midnight_rain', label: COLOR_LUT_LABELS.midnight_rain },
  { id: 'motorsport_broadcast', label: COLOR_LUT_LABELS.motorsport_broadcast },
];

const TIME_PRESETS: Array<{ id: TimeOfDayPreset; label: string }> = [
  { id: 'golden_hour', label: 'Golden Hour' },
  { id: 'high_noon', label: 'Noon' },
  { id: 'retro_sunset', label: '80s Sunset' },
  { id: 'overcast_mist', label: 'Coastal Mist' },
  { id: 'deep_dusk', label: 'Dusk' },
  { id: 'midnight_neon', label: 'Midnight' },
];

function nearestShutterIndex(recip: number): number {
  let bestIdx = 0;
  let bestDiff = Infinity;
  for (let i = 0; i < SHUTTER_STOPS.length; i++) {
    const diff = Math.abs(SHUTTER_STOPS[i] - recip);
    if (diff < bestDiff) {
      bestDiff = diff;
      bestIdx = i;
    }
  }
  return bestIdx;
}

export const ProPhotoModeOverlay: React.FC<ProPhotoModeOverlayProps> = ({
  settings,
  world,
  onChangeSettings,
  onChangeWorld,
  onExportPng,
  onExit,
  onResetCamera,
  onResetSettings,
  bokehDofEnabled = true,
}) => {
  const [hidden, setHidden] = useState(false);
  const [activeTab, setActiveTab] = useState<PhotoTabId>('lens');
  const [exporting, setExporting] = useState(false);
  const [exportNotice, setExportNotice] = useState<string | null>(null);

  if (hidden) {
    return (
      <button
        className="hud-pill"
        onClick={() => setHidden(false)}
        style={{ position: 'fixed', top: 18, right: 20, zIndex: 45 }}
      >
        <Eye size={13} /> Show Photo UI
      </button>
    );
  }

  const shutterIdx = nearestShutterIndex(settings.shutterSpeedRecip);
  const focusLabel = settings.autoFocus
    ? 'Auto Focus'
    : `${settings.focusDistanceM.toFixed(1)}m MF`;

  const handleExport = async () => {
    if (exporting) return;
    setExporting(true);
    try {
      await onExportPng();
      setExportNotice('Saved 2x PNG');
      window.setTimeout(() => setExportNotice(null), 1800);
    } finally {
      setExporting(false);
    }
  };

  const handleResetAll = () => {
    if (onResetSettings) {
      onResetSettings();
    } else {
      onChangeSettings({ ...DEFAULT_PHOTO_MODE_SETTINGS });
    }
    onResetCamera?.();
  };

  return (
    <div
      style={{
        position: 'fixed',
        inset: 0,
        pointerEvents: 'none',
        display: 'flex',
        flexDirection: 'column',
        justifyContent: 'space-between',
        padding: '16px 20px',
        zIndex: 45,
      }}
    >
      {/* Subtle editorial corner viewfinder brackets (purely decorative, unobstructed center) */}
      <div
        style={{
          position: 'fixed',
          inset: 28,
          pointerEvents: 'none',
          opacity: 0.22,
          borderRadius: 4,
        }}
      >
        <div
          style={{
            position: 'absolute',
            top: 0,
            left: 0,
            width: 18,
            height: 18,
            borderTop: '1.5px solid #e2e8f0',
            borderLeft: '1.5px solid #e2e8f0',
          }}
        />
        <div
          style={{
            position: 'absolute',
            top: 0,
            right: 0,
            width: 18,
            height: 18,
            borderTop: '1.5px solid #e2e8f0',
            borderRight: '1.5px solid #e2e8f0',
          }}
        />
        <div
          style={{
            position: 'absolute',
            bottom: 0,
            left: 0,
            width: 18,
            height: 18,
            borderBottom: '1.5px solid #e2e8f0',
            borderLeft: '1.5px solid #e2e8f0',
          }}
        />
        <div
          style={{
            position: 'absolute',
            bottom: 0,
            right: 0,
            width: 18,
            height: 18,
            borderBottom: '1.5px solid #e2e8f0',
            borderRight: '1.5px solid #e2e8f0',
          }}
        />
      </div>

      {/* TOP BAR */}
      <div
        style={{
          display: 'flex',
          alignItems: 'center',
          justifyContent: 'space-between',
          gap: 12,
          flexWrap: 'wrap',
        }}
      >
        {/* Active Focal / Aperture / Shutter Viewfinder Pill + Click-to-Focus Indicator */}
        <div
          style={{
            display: 'flex',
            alignItems: 'center',
            gap: 8,
            flexWrap: 'wrap',
            pointerEvents: 'auto',
          }}
        >
          <div
            className="glass-panel tabular"
            style={{
              borderRadius: 999,
              padding: '7px 14px',
              fontSize: 11.5,
              fontWeight: 700,
              letterSpacing: '0.06em',
              display: 'flex',
              alignItems: 'center',
              gap: 8,
            }}
          >
            <Aperture size={13} color="#ff5733" />
            <span>
              {Math.round(settings.focalLengthMm)}mm · f/{settings.apertureFStop.toFixed(1)} ·
              1/{Math.round(settings.shutterSpeedRecip)}s · {focusLabel}
            </span>
          </div>

          <div
            className="glass-panel"
            style={{
              borderRadius: 999,
              padding: '7px 12px',
              fontSize: 10.5,
              color: settings.autoFocus ? '#cbd5e1' : '#22d3ee',
              display: 'flex',
              alignItems: 'center',
              gap: 6,
            }}
          >
            <Crosshair size={12} />
            <span>Click scene to set focus</span>
            {!bokehDofEnabled && (
              <span style={{ color: '#fbbf24', marginLeft: 4 }}>(DoF Off)</span>
            )}
          </div>
        </div>

        {/* Right Controls: Hide UI, Export 2x PNG, Exit [P] */}
        <div style={{ display: 'flex', alignItems: 'center', gap: 8, pointerEvents: 'auto' }}>
          {exportNotice && (
            <span
              className="glass-panel"
              style={{
                borderRadius: 999,
                padding: '6px 11px',
                fontSize: 10.5,
                fontWeight: 700,
                color: '#10b981',
                borderColor: 'rgba(16, 185, 129, 0.5)',
              }}
            >
              {exportNotice}
            </span>
          )}
          <button className="hud-pill" onClick={() => setHidden(true)}>
            <EyeOff size={13} /> Hide UI
          </button>
          <button
            className="hud-pill active"
            onClick={handleExport}
            disabled={exporting}
          >
            <Camera size={13} /> {exporting ? 'Exporting...' : 'Export 2x PNG'}
          </button>
          <button className="hud-pill" onClick={onExit}>
            <X size={13} /> Exit [P]
          </button>
        </div>
      </div>

      {/* BOTTOM EDITORIAL TABBED DECK */}
      <div
        className="glass-panel"
        style={{
          alignSelf: 'center',
          width: 'min(740px, 95vw)',
          borderRadius: 18,
          padding: '12px 16px',
          pointerEvents: 'auto',
          display: 'flex',
          flexDirection: 'column',
          gap: 11,
          background: 'rgba(9, 13, 22, 0.78)',
        }}
      >
        {/* Tab Row & Quick Reset */}
        <div
          style={{
            display: 'flex',
            alignItems: 'center',
            justifyContent: 'space-between',
            gap: 8,
            flexWrap: 'wrap',
          }}
        >
          <div style={{ display: 'flex', gap: 6 }}>
            <button
              className={`hud-pill ${activeTab === 'lens' ? 'active' : ''}`}
              onClick={() => setActiveTab('lens')}
            >
              <Aperture size={12} /> Lens
            </button>
            <button
              className={`hud-pill ${activeTab === 'grading' ? 'active' : ''}`}
              onClick={() => setActiveTab('grading')}
            >
              <Palette size={12} /> Grading & Sky
            </button>
            <button
              className={`hud-pill ${activeTab === 'pose' ? 'active' : ''}`}
              onClick={() => setActiveTab('pose')}
            >
              <Car size={12} /> Car Pose
            </button>
          </div>

          <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
            <span style={{ fontSize: 10, color: '#94a3b8' }}>
              Drag Orbit · WASD Fly · Q/E Roll · Z/X Height · Scroll Zoom
            </span>
            <button
              className="hud-pill"
              onClick={handleResetAll}
              style={{ padding: '4px 9px', fontSize: 9.5 }}
              title="Reset Photo Settings & Camera"
            >
              <RotateCcw size={10} /> Reset
            </button>
          </div>
        </div>

        {/* LENS TAB */}
        {activeTab === 'lens' && (
          <div
            style={{
              display: 'grid',
              gridTemplateColumns: 'repeat(3, minmax(0, 1fr))',
              gap: '10px 14px',
            }}
          >
            {/* Aperture */}
            <label style={{ display: 'flex', flexDirection: 'column', gap: 5, fontSize: 11 }}>
              <div style={{ display: 'flex', justifyContent: 'space-between' }}>
                <span style={{ color: '#cbd5e1' }}>Aperture</span>
                <span className="tabular" style={{ fontWeight: 700 }}>
                  f/{settings.apertureFStop.toFixed(1)}
                </span>
              </div>
              <input
                type="range"
                className="apex-slider"
                min={1.4}
                max={16.0}
                step={0.1}
                value={settings.apertureFStop}
                onChange={(e) =>
                  onChangeSettings({ apertureFStop: parseFloat(e.target.value) })
                }
              />
            </label>

            {/* Focal Length */}
            <label style={{ display: 'flex', flexDirection: 'column', gap: 5, fontSize: 11 }}>
              <div style={{ display: 'flex', justifyContent: 'space-between' }}>
                <span style={{ color: '#cbd5e1' }}>Focal Length</span>
                <span className="tabular" style={{ fontWeight: 700 }}>
                  {Math.round(settings.focalLengthMm)} mm
                </span>
              </div>
              <input
                type="range"
                className="apex-slider"
                min={24}
                max={135}
                step={1}
                value={settings.focalLengthMm}
                onChange={(e) =>
                  onChangeSettings({ focalLengthMm: parseInt(e.target.value, 10) })
                }
              />
            </label>

            {/* Shutter Speed */}
            <label style={{ display: 'flex', flexDirection: 'column', gap: 5, fontSize: 11 }}>
              <div style={{ display: 'flex', justifyContent: 'space-between' }}>
                <span style={{ color: '#cbd5e1' }}>Shutter Speed</span>
                <span className="tabular" style={{ fontWeight: 700 }}>
                  1/{Math.round(settings.shutterSpeedRecip)}s
                </span>
              </div>
              <input
                type="range"
                className="apex-slider"
                min={0}
                max={SHUTTER_STOPS.length - 1}
                step={1}
                value={shutterIdx}
                onChange={(e) => {
                  const idx = parseInt(e.target.value, 10);
                  onChangeSettings({
                    shutterSpeedRecip: SHUTTER_STOPS[idx] ?? 500,
                  });
                }}
              />
            </label>

            {/* Focus Distance + Auto-Focus Toggle */}
            <div style={{ display: 'flex', flexDirection: 'column', gap: 5, fontSize: 11 }}>
              <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
                <span style={{ color: '#cbd5e1' }}>Focus Distance</span>
                <div style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
                  <span className="tabular" style={{ fontWeight: 700 }}>
                    {settings.focusDistanceM.toFixed(1)} m
                  </span>
                  <button
                    className={`hud-pill ${settings.autoFocus ? 'active' : ''}`}
                    style={{ padding: '2px 7px', fontSize: 9 }}
                    onClick={() =>
                      onChangeSettings({ autoFocus: !settings.autoFocus })
                    }
                  >
                    AF: {settings.autoFocus ? 'ON' : 'OFF'}
                  </button>
                </div>
              </div>
              <input
                type="range"
                className="apex-slider"
                min={0.8}
                max={120}
                step={0.2}
                value={Math.min(120, settings.focusDistanceM)}
                onChange={(e) =>
                  onChangeSettings({
                    autoFocus: false,
                    focusDistanceM: parseFloat(e.target.value),
                  })
                }
              />
            </div>

            {/* Camera Roll */}
            <div style={{ display: 'flex', flexDirection: 'column', gap: 5, fontSize: 11 }}>
              <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
                <span style={{ color: '#cbd5e1' }}>Camera Roll</span>
                <div style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
                  <span className="tabular" style={{ fontWeight: 700 }}>
                    {settings.cameraRollDeg > 0 ? '+' : ''}
                    {settings.cameraRollDeg.toFixed(0)}°
                  </span>
                  {Math.abs(settings.cameraRollDeg) > 0.5 && (
                    <button
                      className="hud-pill"
                      style={{ padding: '2px 7px', fontSize: 9 }}
                      onClick={() => onChangeSettings({ cameraRollDeg: 0 })}
                    >
                      Level
                    </button>
                  )}
                </div>
              </div>
              <input
                type="range"
                className="apex-slider"
                min={-35}
                max={35}
                step={1}
                value={settings.cameraRollDeg}
                onChange={(e) =>
                  onChangeSettings({ cameraRollDeg: parseFloat(e.target.value) })
                }
              />
            </div>

            {/* Auto-Focus Quick Action */}
            <div
              style={{
                display: 'flex',
                alignItems: 'flex-end',
                justifyContent: 'flex-end',
                gap: 6,
              }}
            >
              <button
                className={`hud-pill ${settings.autoFocus ? 'active' : ''}`}
                style={{ width: '100%', justifyContent: 'center' }}
                onClick={() => onChangeSettings({ autoFocus: !settings.autoFocus })}
              >
                <Crosshair size={12} /> {settings.autoFocus ? 'Auto-Focus Active' : 'Manual Focus'}
              </button>
            </div>
          </div>
        )}

        {/* GRADING & SKY TAB */}
        {activeTab === 'grading' && (
          <div style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
            <div
              style={{
                display: 'grid',
                gridTemplateColumns: '1fr 1fr',
                gap: 14,
              }}
            >
              <label style={{ display: 'flex', flexDirection: 'column', gap: 5, fontSize: 11 }}>
                <div style={{ display: 'flex', justifyContent: 'space-between' }}>
                  <span style={{ color: '#cbd5e1' }}>Exposure EV</span>
                  <span className="tabular" style={{ fontWeight: 700 }}>
                    {settings.exposureBias >= 0 ? '+' : ''}
                    {settings.exposureBias.toFixed(2)} EV
                  </span>
                </div>
                <input
                  type="range"
                  className="apex-slider"
                  min={-2.0}
                  max={2.0}
                  step={0.05}
                  value={settings.exposureBias}
                  onChange={(e) =>
                    onChangeSettings({ exposureBias: parseFloat(e.target.value) })
                  }
                />
              </label>

              <label style={{ display: 'flex', flexDirection: 'column', gap: 5, fontSize: 11 }}>
                <div style={{ display: 'flex', justifyContent: 'space-between' }}>
                  <span style={{ color: '#cbd5e1' }}>Contrast</span>
                  <span className="tabular" style={{ fontWeight: 700 }}>
                    {Math.round(settings.contrast * 100)}%
                  </span>
                </div>
                <input
                  type="range"
                  className="apex-slider"
                  min={0.75}
                  max={1.35}
                  step={0.01}
                  value={settings.contrast}
                  onChange={(e) =>
                    onChangeSettings({ contrast: parseFloat(e.target.value) })
                  }
                />
              </label>
            </div>

            <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap' }}>
              {LUT_PRESETS.map((lut) => (
                <button
                  key={lut.id}
                  className={`hud-pill ${settings.colorLut === lut.id ? 'active' : ''}`}
                  style={{ flex: 1, justifyContent: 'center', minWidth: 135 }}
                  onClick={() => onChangeSettings({ colorLut: lut.id })}
                >
                  {lut.label}
                </button>
              ))}
            </div>

            <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap' }}>
              {TIME_PRESETS.map((tp) => (
                <button
                  key={tp.id}
                  className={`hud-pill ${world.timeOfDay === tp.id ? 'active' : ''}`}
                  style={{ flex: 1, justifyContent: 'center' }}
                  onClick={() => onChangeWorld({ timeOfDay: tp.id })}
                >
                  <Sun size={11} /> {tp.label}
                </button>
              ))}
              <button
                className={`hud-pill ${world.weather === 'rain' ? 'active' : ''}`}
                onClick={() =>
                  onChangeWorld({
                    weather: world.weather === 'rain' ? 'clear' : 'rain',
                  })
                }
              >
                <CloudRain size={12} /> {world.weather === 'rain' ? 'Rain: ON' : 'Rain: OFF'}
              </button>
            </div>
          </div>
        )}

        {/* CAR POSE TAB */}
        {activeTab === 'pose' && (
          <div
            style={{
              display: 'grid',
              gridTemplateColumns: '1.4fr 1fr 1fr',
              gap: 12,
              alignItems: 'center',
            }}
          >
            <label style={{ display: 'flex', flexDirection: 'column', gap: 5, fontSize: 11 }}>
              <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
                <span style={{ color: '#cbd5e1' }}>Front Wheel Steer</span>
                <div style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
                  <span className="tabular" style={{ fontWeight: 700 }}>
                    {settings.steerAngleDeg > 0 ? '+' : ''}
                    {Math.round(settings.steerAngleDeg)}°
                  </span>
                  {Math.abs(settings.steerAngleDeg) > 0.5 && (
                    <button
                      className="hud-pill"
                      style={{ padding: '2px 7px', fontSize: 9 }}
                      onClick={() => onChangeSettings({ steerAngleDeg: 0 })}
                    >
                      0°
                    </button>
                  )}
                </div>
              </div>
              <input
                type="range"
                className="apex-slider"
                min={-32}
                max={32}
                step={1}
                value={settings.steerAngleDeg}
                onChange={(e) =>
                  onChangeSettings({ steerAngleDeg: parseFloat(e.target.value) })
                }
              />
            </label>

            <button
              className={`hud-pill ${settings.headlightsOn ? 'active' : ''}`}
              style={{ justifyContent: 'center', padding: '9px 12px' }}
              onClick={() =>
                onChangeSettings({ headlightsOn: !settings.headlightsOn })
              }
            >
              <Lightbulb size={13} /> Headlights: {settings.headlightsOn ? 'ON' : 'OFF'}
            </button>

            <button
              className={`hud-pill ${settings.hazardsOn ? 'active' : ''}`}
              style={{ justifyContent: 'center', padding: '9px 12px' }}
              onClick={() => onChangeSettings({ hazardsOn: !settings.hazardsOn })}
            >
              <AlertTriangle size={13} /> Hazards: {settings.hazardsOn ? 'ON' : 'OFF'}
            </button>
          </div>
        )}
      </div>
    </div>
  );
};
