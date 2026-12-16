import React, { useEffect } from 'react';
import {
  Check,
  Eye,
  Film,
  Gauge,
  Monitor,
  RotateCcw,
  SlidersHorizontal,
  Smartphone,
  Sparkles,
  Sun,
  X,
} from 'lucide-react';
import {
  deviceProfileManager,
  TIER_BUDGETS,
  useDeviceProfile,
  type GraphicsTier,
  type MobileHudOverride,
} from '../../engine/DeviceProfile';
import {
  COLOR_LUT_LABELS,
  GRAPHICS_PRESET_DEFAULTS,
} from '../../engine/postprocessing/FilmicOpticalPipeline';
import type {
  ColorLutPreset,
  GraphicsPreset,
  GraphicsSettings,
  ShadowResolution,
} from '../../types/sim';

export interface GraphicsSettingsModalProps {
  open: boolean;
  settings: GraphicsSettings;
  effectiveRenderScale?: number;
  currentExposure?: number;
  fps?: number;
  onChangeSettings: (partial: Partial<GraphicsSettings>) => void;
  onSelectPreset?: (preset: GraphicsPreset) => void;
  onResetOverrides?: () => void;
  onClose: () => void;
}

const PRESET_OPTIONS: Array<{
  id: GraphicsPreset;
  label: string;
  tagline: string;
}> = [
  { id: 'ultra', label: 'Ultra', tagline: '4K Shadows · Full Optics' },
  { id: 'high', label: 'High', tagline: '2K Shadows · Crisp 1.25x' },
  { id: 'balanced', label: 'Balanced', tagline: '1.0x Scale · Fast Specular' },
  { id: 'performance', label: 'Performance', tagline: 'Direct Render · Max FPS' },
];

const LUT_OPTIONS: Array<{
  id: ColorLutPreset;
  label: string;
  desc: string;
  swatch: string;
}> = [
  {
    id: 'natural_filmic',
    label: COLOR_LUT_LABELS.natural_filmic,
    desc: 'Balanced ACES contrast & soft roll-off',
    swatch: 'linear-gradient(90deg, #1e293b, #94a3b8, #f8fafc)',
  },
  {
    id: 'golden_kodak',
    label: COLOR_LUT_LABELS.golden_kodak,
    desc: 'Warm golden highlights, chocolate-teal shadows',
    swatch: 'linear-gradient(90deg, #1b2f33, #7c4a2d, #fbbf24)',
  },
  {
    id: 'midnight_rain',
    label: COLOR_LUT_LABELS.midnight_rain,
    desc: 'Cool steel shadows, vivid amber/crimson neon',
    swatch: 'linear-gradient(90deg, #0b1e38, #22d3ee, #ff4d2e)',
  },
  {
    id: 'motorsport_broadcast',
    label: COLOR_LUT_LABELS.motorsport_broadcast,
    desc: 'High clarity & neutral daylight punch',
    swatch: 'linear-gradient(90deg, #111827, #38bdf8, #ffffff)',
  },
];

const DEVICE_TIER_OPTIONS: Array<{ id: GraphicsTier; label: string; hint: string }> = [
  { id: 'auto', label: 'Auto', hint: 'Hardware Detect' },
  { id: 'ultra', label: 'Ultra', hint: 'DPR<=2 · Full' },
  { id: 'high', label: 'High', hint: 'DPR<=2 · 2K' },
  { id: 'mobile_balanced', label: 'Mobile Bal.', hint: 'DPR<=1.5 · 1K' },
  { id: 'battery_saver', label: 'Battery Saver', hint: '1x · Direct' },
];

const MOBILE_HUD_OPTIONS: Array<{ id: MobileHudOverride; label: string }> = [
  { id: 'auto', label: 'Auto Detect' },
  { id: 'on', label: 'Mobile HUD' },
  { id: 'off', label: 'Desktop HUD' },
];

const SHADOW_RESOLUTIONS: ShadowResolution[] = [1024, 2048, 4096];

type BooleanSettingKey =
  | 'planarReflections'
  | 'rainBeading'
  | 'bokehDof'
  | 'volumetricFog'
  | 'motionBlur'
  | 'anamorphicGlare'
  | 'eyeAdaptation'
  | 'auto60FpsScaler';

const TOGGLE_ITEMS: Array<{
  key: BooleanSettingKey;
  label: string;
  hint: string;
}> = [
  { key: 'planarReflections', label: 'Planar Reflections', hint: 'Mirror floor & wet reflections' },
  { key: 'rainBeading', label: 'Rain Beading', hint: 'Dynamic lens water refraction' },
  { key: 'bokehDof', label: 'Bokeh DoF', hint: 'Photo Mode optical blur' },
  { key: 'volumetricFog', label: 'Volumetric Fog', hint: 'Atmospheric sun & cone haze' },
  { key: 'motionBlur', label: 'Motion Blur', hint: 'Peripheral speed & shutter blur' },
  { key: 'anamorphicGlare', label: 'Anamorphic Glare', hint: 'Horizontal HDR light streaks' },
  { key: 'eyeAdaptation', label: 'Eye Adaptation', hint: 'Tunnel luminance auto-exposure' },
  { key: 'auto60FpsScaler', label: 'Auto-60FPS Scaler', hint: 'Adaptive dynamic resolution' },
];

const GRANULAR_KEYS: Array<keyof GraphicsSettings> = [
  'planarReflections',
  'rainBeading',
  'bokehDof',
  'volumetricFog',
  'motionBlur',
  'anamorphicGlare',
  'eyeAdaptation',
  'auto60FpsScaler',
  'shadowQuality',
  'renderScale',
];

function computeMergedPreset(
  current: GraphicsSettings,
  nextPreset: GraphicsPreset
): GraphicsSettings {
  const prevDefaults = GRAPHICS_PRESET_DEFAULTS[current.preset];
  const nextDefaults = GRAPHICS_PRESET_DEFAULTS[nextPreset];
  const merged: GraphicsSettings = {
    ...nextDefaults,
    colorLut: current.colorLut,
  };

  for (const key of GRANULAR_KEYS) {
    if (current[key] !== prevDefaults[key]) {
      (merged as unknown as Record<string, unknown>)[key] = current[key];
    }
  }
  return merged;
}

export const GraphicsSettingsModal: React.FC<GraphicsSettingsModalProps> = ({
  open,
  settings,
  effectiveRenderScale,
  currentExposure,
  fps = 60,
  onChangeSettings,
  onSelectPreset,
  onResetOverrides,
  onClose,
}) => {
  const deviceProfile = useDeviceProfile();

  useEffect(() => {
    if (!open) return;
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        onClose();
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [open, onClose]);

  if (!open) return null;

  const activeDefaults = GRAPHICS_PRESET_DEFAULTS[settings.preset];
  const overrideCount = GRANULAR_KEYS.filter(
    (k) => settings[k] !== activeDefaults[k]
  ).length;

  const shownEffectiveScale = effectiveRenderScale ?? settings.renderScale;
  const scalerTrimmed =
    settings.auto60FpsScaler && settings.renderScale - shownEffectiveScale > 0.03;

  const exposureVal = currentExposure ?? 0.62;
  const exposureEv = Math.log2(Math.max(0.05, exposureVal / 0.62));
  const formattedEv = `${exposureEv >= 0 ? '+' : ''}${exposureEv.toFixed(2)} EV`;

  const fpsColor =
    fps >= 55 ? '#10b981' : fps >= 40 ? '#fbbf24' : '#ff4d2e';

  const handlePresetClick = (preset: GraphicsPreset) => {
    if (onSelectPreset) {
      onSelectPreset(preset);
    } else {
      onChangeSettings(computeMergedPreset(settings, preset));
    }
  };

  const handleResetToPresetDefaults = () => {
    if (onResetOverrides) {
      onResetOverrides();
    } else {
      onChangeSettings({
        ...GRAPHICS_PRESET_DEFAULTS[settings.preset],
        colorLut: settings.colorLut,
      });
    }
  };

  return (
    <div
      onClick={onClose}
      style={{
        position: 'fixed',
        inset: 0,
        zIndex: 55,
        background: 'rgba(3, 6, 12, 0.56)',
        backdropFilter: 'blur(6px)',
        display: 'flex',
        alignItems: 'center',
        justifyContent: 'center',
        padding: 20,
      }}
    >
      <div
        className="glass-panel custom-scroll"
        onClick={(e) => e.stopPropagation()}
        style={{
          width: 'min(640px, 95vw)',
          maxHeight: '88vh',
          overflowY: 'auto',
          borderRadius: 20,
          padding: 20,
          display: 'flex',
          flexDirection: 'column',
          gap: 16,
          background: 'rgba(9, 13, 22, 0.88)',
        }}
      >
        {/* Header & Live Optical Readouts */}
        <div
          style={{
            display: 'flex',
            alignItems: 'flex-start',
            justifyContent: 'space-between',
            gap: 12,
          }}
        >
          <div>
            <div
              style={{
                display: 'flex',
                alignItems: 'center',
                gap: 8,
                fontSize: 14,
                fontWeight: 800,
                letterSpacing: '0.14em',
              }}
            >
              <SlidersHorizontal size={15} color="#ff5733" />
              OPTICS & GRAPHICS ENGINE
            </div>
            <div style={{ fontSize: 11, color: '#94a3b8', marginTop: 3 }}>
              Real-time filmic grading, HDR optics, and adaptive resolution scaling
            </div>
          </div>
          <button
            className="hud-pill"
            onClick={onClose}
            style={{ padding: '6px 9px' }}
            aria-label="Close graphics settings"
          >
            <X size={14} />
          </button>
        </div>

        {/* Live Telemetry Strip: Effective Scale, Exposure EV, FPS */}
        <div
          className="tabular"
          style={{
            display: 'grid',
            gridTemplateColumns: 'repeat(3, 1fr)',
            gap: 8,
          }}
        >
          <div
            style={{
              borderRadius: 12,
              padding: '8px 12px',
              background: 'rgba(255,255,255,0.04)',
              border: '1px solid rgba(255,255,255,0.09)',
            }}
          >
            <div
              style={{
                fontSize: 9.5,
                letterSpacing: '0.12em',
                color: '#94a3b8',
                display: 'flex',
                alignItems: 'center',
                gap: 5,
              }}
            >
              <Monitor size={11} /> EFFECTIVE SCALE
            </div>
            <div
              style={{
                marginTop: 3,
                fontSize: 15,
                fontWeight: 800,
                color: scalerTrimmed ? '#22d3ee' : '#f8fafc',
              }}
            >
              {shownEffectiveScale.toFixed(2)}x
              {scalerTrimmed && (
                <span style={{ fontSize: 10, color: '#94a3b8', fontWeight: 500, marginLeft: 5 }}>
                  (target {settings.renderScale.toFixed(2)}x)
                </span>
              )}
            </div>
          </div>

          <div
            style={{
              borderRadius: 12,
              padding: '8px 12px',
              background: 'rgba(255,255,255,0.04)',
              border: '1px solid rgba(255,255,255,0.09)',
            }}
          >
            <div
              style={{
                fontSize: 9.5,
                letterSpacing: '0.12em',
                color: '#94a3b8',
                display: 'flex',
                alignItems: 'center',
                gap: 5,
              }}
            >
              <Sun size={11} /> EXPOSURE EV
            </div>
            <div style={{ marginTop: 3, fontSize: 15, fontWeight: 800 }}>
              {formattedEv}{' '}
              <span style={{ fontSize: 10, color: '#94a3b8', fontWeight: 500 }}>
                ({exposureVal.toFixed(2)})
              </span>
            </div>
          </div>

          <div
            style={{
              borderRadius: 12,
              padding: '8px 12px',
              background: 'rgba(255,255,255,0.04)',
              border: '1px solid rgba(255,255,255,0.09)',
            }}
          >
            <div
              style={{
                fontSize: 9.5,
                letterSpacing: '0.12em',
                color: '#94a3b8',
                display: 'flex',
                alignItems: 'center',
                gap: 5,
              }}
            >
              <Gauge size={11} /> LIVE FPS
            </div>
            <div style={{ marginTop: 3, fontSize: 15, fontWeight: 800, color: fpsColor }}>
              {Math.round(fps)} FPS
            </div>
          </div>
        </div>

        {/* Device Tier, Mobile Controls & Telemetry Pill */}
        <section
          style={{
            display: 'flex',
            flexDirection: 'column',
            gap: 10,
            padding: '10px 12px',
            borderRadius: 14,
            background: 'rgba(255,255,255,0.03)',
            border: '1px solid rgba(255,255,255,0.09)',
          }}
        >
          <div
            style={{
              display: 'flex',
              alignItems: 'center',
              justifyContent: 'space-between',
              gap: 8,
            }}
          >
            <span
              style={{
                fontSize: 10,
                letterSpacing: '0.14em',
                color: '#94a3b8',
                fontWeight: 700,
                display: 'flex',
                alignItems: 'center',
                gap: 6,
              }}
            >
              <Smartphone size={11} /> DEVICE PROFILE & MOBILE CONTROLS
            </span>
            <span style={{ fontSize: 10, color: '#22d3ee', fontWeight: 700 }}>
              Active: {deviceProfile.budget.label} ({deviceProfile.effectiveMaxDpr.toFixed(1)}x DPR cap)
            </span>
          </div>

          <div style={{ display: 'grid', gridTemplateColumns: 'repeat(5, minmax(0, 1fr))', gap: 6 }}>
            {DEVICE_TIER_OPTIONS.map((t) => {
              const selected = deviceProfile.selectedTier === t.id;
              return (
                <button
                  key={t.id}
                  onClick={() => {
                    deviceProfileManager.setTier(t.id);
                    const nextSnap = deviceProfileManager.getSnapshot();
                    const mapped = TIER_BUDGETS[nextSnap.resolvedTier].mappedGraphicsPreset;
                    handlePresetClick(mapped);
                  }}
                  style={{
                    textAlign: 'left',
                    padding: '7px 8px',
                    borderRadius: 10,
                    border: selected
                      ? '1px solid rgba(34, 211, 238, 0.75)'
                      : '1px solid rgba(255,255,255,0.1)',
                    background: selected
                      ? 'rgba(34, 211, 238, 0.14)'
                      : 'rgba(255,255,255,0.03)',
                    color: '#f8fafc',
                    cursor: 'pointer',
                  }}
                >
                  <div style={{ fontSize: 11, fontWeight: 700 }}>{t.label}</div>
                  <div style={{ fontSize: 9, color: '#94a3b8', marginTop: 1 }}>{t.hint}</div>
                </button>
              );
            })}
          </div>

          <div style={{ display: 'flex', flexWrap: 'wrap', gap: 8, alignItems: 'center', justifyContent: 'space-between' }}>
            <div style={{ display: 'flex', gap: 6 }}>
              {MOBILE_HUD_OPTIONS.map((m) => (
                <button
                  key={m.id}
                  className={`hud-pill ${deviceProfile.mobileHudOverride === m.id ? 'active' : ''}`}
                  onClick={() => deviceProfileManager.setMobileHudOverride(m.id)}
                  style={{ padding: '4px 10px', fontSize: 10.5 }}
                >
                  {m.label}
                </button>
              ))}
            </div>
            <button
              className={`hud-pill ${deviceProfile.showTelemetryPill ? 'active' : ''}`}
              onClick={() => deviceProfileManager.setShowTelemetryPill(!deviceProfile.showTelemetryPill)}
              style={{ padding: '4px 10px', fontSize: 10.5 }}
            >
              Perf Pill: {deviceProfile.showTelemetryPill ? 'SHOWN' : 'HIDDEN'}
            </button>
          </div>
        </section>

        {/* Quality Presets */}
        <section style={{ display: 'flex', flexDirection: 'column', gap: 8 }}>
          <div
            style={{
              display: 'flex',
              alignItems: 'center',
              justifyContent: 'space-between',
            }}
          >
            <span
              style={{
                fontSize: 10,
                letterSpacing: '0.14em',
                color: '#94a3b8',
                fontWeight: 700,
              }}
            >
              QUALITY PRESET
            </span>
            {overrideCount > 0 && (
              <button
                className="hud-pill"
                onClick={handleResetToPresetDefaults}
                style={{ padding: '3px 9px', fontSize: 9.5 }}
              >
                <RotateCcw size={10} /> Reset {overrideCount} Override{overrideCount > 1 ? 's' : ''}
              </button>
            )}
          </div>
          <div style={{ display: 'grid', gridTemplateColumns: 'repeat(4, 1fr)', gap: 8 }}>
            {PRESET_OPTIONS.map((opt) => {
              const selected = settings.preset === opt.id;
              return (
                <button
                  key={opt.id}
                  onClick={() => handlePresetClick(opt.id)}
                  style={{
                    textAlign: 'left',
                    padding: '9px 10px',
                    borderRadius: 12,
                    border: selected
                      ? '1px solid rgba(255, 87, 51, 0.78)'
                      : '1px solid rgba(255,255,255,0.1)',
                    background: selected
                      ? 'rgba(255, 77, 46, 0.18)'
                      : 'rgba(255,255,255,0.035)',
                    color: '#f8fafc',
                    cursor: 'pointer',
                    transition: 'all 0.14s ease',
                  }}
                >
                  <div style={{ fontSize: 12, fontWeight: 700 }}>{opt.label}</div>
                  <div style={{ fontSize: 9.5, color: '#94a3b8', marginTop: 2 }}>
                    {opt.tagline}
                  </div>
                </button>
              );
            })}
          </div>
        </section>

        {/* Color Grading LUT Presets */}
        <section style={{ display: 'flex', flexDirection: 'column', gap: 8 }}>
          <div
            style={{
              fontSize: 10,
              letterSpacing: '0.14em',
              color: '#94a3b8',
              fontWeight: 700,
              display: 'flex',
              alignItems: 'center',
              gap: 6,
            }}
          >
            <Film size={11} /> CINEMATIC COLOR LUT
          </div>
          <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 8 }}>
            {LUT_OPTIONS.map((lut) => {
              const selected = settings.colorLut === lut.id;
              return (
                <button
                  key={lut.id}
                  onClick={() => onChangeSettings({ colorLut: lut.id })}
                  style={{
                    textAlign: 'left',
                    padding: '9px 11px',
                    borderRadius: 12,
                    border: selected
                      ? '1px solid rgba(34, 211, 238, 0.75)'
                      : '1px solid rgba(255,255,255,0.1)',
                    background: selected
                      ? 'rgba(34, 211, 238, 0.12)'
                      : 'rgba(255,255,255,0.035)',
                    color: '#f8fafc',
                    cursor: 'pointer',
                    display: 'flex',
                    flexDirection: 'column',
                    gap: 4,
                  }}
                >
                  <div
                    style={{
                      display: 'flex',
                      alignItems: 'center',
                      justifyContent: 'space-between',
                      fontSize: 11.5,
                      fontWeight: 700,
                    }}
                  >
                    <span>{lut.label}</span>
                    {selected && <Check size={12} color="#22d3ee" />}
                  </div>
                  <div style={{ fontSize: 9.5, color: '#94a3b8' }}>{lut.desc}</div>
                  <div
                    style={{
                      marginTop: 2,
                      height: 4,
                      borderRadius: 99,
                      background: lut.swatch,
                    }}
                  />
                </button>
              );
            })}
          </div>
        </section>

        {/* Shadow Resolution & Render Scale */}
        <section
          style={{
            display: 'grid',
            gridTemplateColumns: '1fr 1fr',
            gap: 12,
            alignItems: 'center',
          }}
        >
          <div style={{ display: 'flex', flexDirection: 'column', gap: 7 }}>
            <span
              style={{
                fontSize: 10,
                letterSpacing: '0.14em',
                color: '#94a3b8',
                fontWeight: 700,
              }}
            >
              SHADOW MAP RESOLUTION
            </span>
            <div style={{ display: 'flex', gap: 6 }}>
              {SHADOW_RESOLUTIONS.map((res) => (
                <button
                  key={res}
                  className={`hud-pill ${settings.shadowQuality === res ? 'active' : ''}`}
                  style={{ flex: 1, justifyContent: 'center' }}
                  onClick={() => onChangeSettings({ shadowQuality: res })}
                >
                  {res}
                </button>
              ))}
            </div>
          </div>

          <label style={{ display: 'flex', flexDirection: 'column', gap: 7, fontSize: 11 }}>
            <div style={{ display: 'flex', justifyContent: 'space-between' }}>
              <span
                style={{
                  fontSize: 10,
                  letterSpacing: '0.14em',
                  color: '#94a3b8',
                  fontWeight: 700,
                }}
              >
                RENDER SCALE
              </span>
              <span className="tabular" style={{ fontWeight: 700 }}>
                {settings.renderScale.toFixed(2)}x
              </span>
            </div>
            <input
              type="range"
              className="apex-slider"
              min={0.75}
              max={2.0}
              step={0.05}
              value={settings.renderScale}
              onChange={(e) =>
                onChangeSettings({ renderScale: parseFloat(e.target.value) })
              }
            />
          </label>
        </section>

        {/* Granular Optical & Rendering Toggles */}
        <section style={{ display: 'flex', flexDirection: 'column', gap: 8 }}>
          <div
            style={{
              fontSize: 10,
              letterSpacing: '0.14em',
              color: '#94a3b8',
              fontWeight: 700,
              display: 'flex',
              alignItems: 'center',
              gap: 6,
            }}
          >
            <Sparkles size={11} /> OPTICAL FEATURES & POST-PROCESSING
          </div>
          <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 7 }}>
            {TOGGLE_ITEMS.map((item) => {
              const active = settings[item.key];
              return (
                <button
                  key={item.key}
                  onClick={() => onChangeSettings({ [item.key]: !active })}
                  style={{
                    padding: '8px 11px',
                    borderRadius: 12,
                    border: active
                      ? '1px solid rgba(255, 87, 51, 0.65)'
                      : '1px solid rgba(255,255,255,0.1)',
                    background: active
                      ? 'rgba(255, 77, 46, 0.14)'
                      : 'rgba(255,255,255,0.03)',
                    color: '#f8fafc',
                    cursor: 'pointer',
                    display: 'flex',
                    alignItems: 'center',
                    justifyContent: 'space-between',
                    gap: 8,
                    textAlign: 'left',
                  }}
                >
                  <div>
                    <div style={{ fontSize: 11.5, fontWeight: 700 }}>{item.label}</div>
                    <div style={{ fontSize: 9.5, color: '#94a3b8' }}>{item.hint}</div>
                  </div>
                  <span
                    style={{
                      fontSize: 9.5,
                      fontWeight: 800,
                      letterSpacing: '0.08em',
                      padding: '3px 7px',
                      borderRadius: 999,
                      background: active
                        ? 'rgba(255, 77, 46, 0.28)'
                        : 'rgba(255,255,255,0.08)',
                      color: active ? '#fff' : '#94a3b8',
                    }}
                  >
                    {active ? 'ON' : 'OFF'}
                  </span>
                </button>
              );
            })}
          </div>
        </section>

        <div
          style={{
            display: 'flex',
            justifyContent: 'space-between',
            alignItems: 'center',
            fontSize: 10,
            color: '#94a3b8',
            paddingTop: 2,
          }}
        >
          <span style={{ display: 'flex', alignItems: 'center', gap: 5 }}>
            <Eye size={11} /> Preset changes preserve your custom overrides & Color LUT
          </span>
          <button className="hud-pill active" onClick={onClose}>
            Done
          </button>
        </div>
      </div>
    </div>
  );
};
