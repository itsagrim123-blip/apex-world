import React from 'react';
import {
  Camera,
  CloudRain,
  Flag,
  Flame,
  Gauge,
  Lightbulb,
  RotateCcw,
  SlidersHorizontal,
  Sparkles,
  Sun,
  Timer,
  Volume2,
  VolumeX,
  Wind,
} from 'lucide-react';
import type { TelemetrySnapshot, TuningConfig, WorldSettings } from '../types/sim';

interface HUDProps {
  telemetry: TelemetrySnapshot;
  tuning: TuningConfig;
  world: WorldSettings;
  garageOpen: boolean;
  onToggleGarage: () => void;
  onOpenModeSwitcher?: () => void;
  onOpenGraphics?: () => void;
  onCycleCamera: () => void;
  onToggleLights: () => void;
  onCycleTimeWeather: () => void;
  onTogglePhoto: () => void;
  onToggleMute: () => void;
  onResetCar: () => void;
  onToggleUnit: () => void;
}

function tempToColor(tempC: number): string {
  if (tempC < 50) return '#38bdf8'; // cold blue
  if (tempC < 72) return '#22c55e'; // warming
  if (tempC <= 102) return '#eab308'; // optimal warm amber
  return '#ef4444'; // hot red
}

function brakeToColor(tempC: number): string {
  if (tempC < 240) return '#475569';
  if (tempC < 460) return '#f59e0b';
  return '#ff3b1f';
}

const HUD_PANEL_SURFACE: React.CSSProperties = {
  background: 'rgba(8, 12, 22, 0.78)',
  borderColor: 'rgba(255, 255, 255, 0.18)',
  textShadow: '0 1px 2px rgba(0, 0, 0, 0.85)',
};

const ControlHintsChip = React.memo(() => (
  <div
    className="glass-panel"
    style={{
      ...HUD_PANEL_SURFACE,
      borderRadius: 10,
      padding: '4px 10px',
      fontSize: 9.5,
      lineHeight: 1.35,
      letterSpacing: '0.02em',
      color: 'rgba(241,245,249,0.88)',
      maxWidth: 252,
    }}
  >
    <strong>WASD</strong> Drive · <strong>Space</strong> Drift · <strong>Shift</strong> N2O
    <br />
    <strong>M</strong> Modes · <strong>G</strong> Studio · <strong>P</strong> Photo
  </div>
));

interface BrandProgressCardProps {
  fps: number;
  distanceKm: number;
  biomeName: string;
  inTunnel: boolean;
  drivetrain: TuningConfig['drivetrain'];
  biomeProgressPct: number;
}

const BrandProgressCard = React.memo<BrandProgressCardProps>(
  ({ fps, distanceKm, biomeName, inTunnel, drivetrain, biomeProgressPct }) => (
    <div
      className="glass-panel"
      style={{
        ...HUD_PANEL_SURFACE,
        borderRadius: 14,
        padding: '9px 13px',
        minWidth: 236,
        maxWidth: 256,
      }}
    >
      <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: 10 }}>
        <span style={{ fontWeight: 800, fontSize: 13, letterSpacing: '0.16em' }}>
          APEX <span style={{ color: '#ff5733' }}>INFINITE</span>
        </span>
        <span className="tabular" style={{ fontSize: 11, color: 'rgba(241,245,249,0.84)' }}>
          {fps} FPS • {distanceKm.toFixed(2)} KM
        </span>
      </div>
      <div style={{ marginTop: 5, display: 'flex', alignItems: 'center', justifyContent: 'space-between', fontSize: 11 }}>
        <span style={{ color: '#f8fafc', fontWeight: 600 }}>{biomeName}</span>
        <span style={{ color: '#cbd5e1', fontSize: 10 }}>{inTunnel ? 'TUNNEL' : drivetrain}</span>
      </div>
      <div
        style={{
          marginTop: 5,
          height: 3,
          borderRadius: 99,
          background: 'rgba(255,255,255,0.14)',
          overflow: 'hidden',
        }}
      >
        <div
          style={{
            width: `${biomeProgressPct}%`,
            height: '100%',
            background: 'linear-gradient(90deg, #ff5733, #f59e0b)',
            transition: 'width 0.25s linear',
          }}
        />
      </div>
    </div>
  )
);

interface HudActionPillsProps {
  cameraMode: TelemetrySnapshot['cameraMode'];
  headlightsOn: boolean;
  weather: WorldSettings['weather'];
  soundMuted: boolean;
  mode?: NonNullable<TelemetrySnapshot['modeState']>['mode'];
  garageOpen: boolean;
  onCycleCamera: () => void;
  onToggleLights: () => void;
  onCycleTimeWeather: () => void;
  onTogglePhoto: () => void;
  onToggleMute: () => void;
  onResetCar: () => void;
  onOpenModeSwitcher?: () => void;
  onToggleGarage: () => void;
  onOpenGraphics?: () => void;
}

const HudActionPills = React.memo<HudActionPillsProps>(
  ({
    cameraMode,
    headlightsOn,
    weather,
    soundMuted,
    mode,
    garageOpen,
    onCycleCamera,
    onToggleLights,
    onCycleTimeWeather,
    onTogglePhoto,
    onToggleMute,
    onResetCar,
    onOpenModeSwitcher,
    onToggleGarage,
    onOpenGraphics,
  }) => (
    <div
      style={{
        display: 'flex',
        flexWrap: 'wrap',
        justifyContent: 'flex-end',
        gap: 5,
        maxWidth: 400,
        pointerEvents: 'auto',
      }}
    >
      <button className="hud-pill" style={HUD_PANEL_SURFACE} onClick={onCycleCamera} title="Cycle Camera (C)">
        <Camera size={13} /> {cameraMode} [C]
      </button>
      <button
        className={`hud-pill ${headlightsOn ? 'active' : ''}`}
        style={headlightsOn ? undefined : HUD_PANEL_SURFACE}
        onClick={onToggleLights}
        title="Headlights (L)"
      >
        <Lightbulb size={13} /> Lights [L]
      </button>
      <button className="hud-pill" style={HUD_PANEL_SURFACE} onClick={onCycleTimeWeather} title="Time & Rain (T)">
        {weather === 'rain' ? <CloudRain size={13} /> : <Sun size={13} />} Sky [T]
      </button>
      <button className="hud-pill" style={HUD_PANEL_SURFACE} onClick={onTogglePhoto} title="Photo Mode (P)">
        Photo [P]
      </button>
      <button className="hud-pill" style={HUD_PANEL_SURFACE} onClick={onToggleMute} title="Audio Mute">
        {soundMuted ? <VolumeX size={13} /> : <Volume2 size={13} />}
      </button>
      <button className="hud-pill" style={HUD_PANEL_SURFACE} onClick={onResetCar} title="Pit Reset (R)">
        <RotateCcw size={13} /> [R]
      </button>
      {onOpenModeSwitcher && (
        <button
          className={`hud-pill ${mode && mode !== 'freeroam' ? 'active' : ''}`}
          style={mode && mode !== 'freeroam' ? undefined : HUD_PANEL_SURFACE}
          onClick={onOpenModeSwitcher}
          title="Game Modes (M)"
        >
          {mode === 'time_attack' ? <Timer size={13} /> : <Flag size={13} />} Mode [M]
        </button>
      )}
      <button
        className={`hud-pill ${garageOpen ? 'active' : ''}`}
        style={garageOpen ? undefined : HUD_PANEL_SURFACE}
        onClick={onToggleGarage}
        title="3D Showroom & Tuning (G)"
      >
        <SlidersHorizontal size={13} /> Studio [G]
      </button>
      {onOpenGraphics && (
        <button
          className="hud-pill"
          style={HUD_PANEL_SURFACE}
          onClick={onOpenGraphics}
          title="Pro Optics & Graphics Settings"
        >
          <Sparkles size={13} /> Optics
        </button>
      )}
    </div>
  )
);

interface WheelTelemetryPanelProps {
  wheels: TelemetrySnapshot['wheels'];
  gLat: number;
  gLong: number;
}

const WheelTelemetryPanel = React.memo<WheelTelemetryPanelProps>(({ wheels, gLat, gLong }) => {
  const gBallX = Math.max(-24, Math.min(24, gLat * 11));
  const gBallY = Math.max(-24, Math.min(24, -gLong * 11));

  return (
    <div
      className="glass-panel"
      style={{
        ...HUD_PANEL_SURFACE,
        borderRadius: 16,
        padding: '10px 12px',
        display: 'flex',
        alignItems: 'center',
        gap: 14,
      }}
    >
      {/* 4 Wheels */}
      <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 6 }}>
        {wheels.map((w) => (
          <div
            key={w.id}
            style={{
              width: 44,
              padding: '4px 5px',
              borderRadius: 7,
              background: 'rgba(255,255,255,0.06)',
              border: `1px solid ${tempToColor(w.tireTempC)}66`,
            }}
          >
            <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: 9, fontWeight: 700 }}>
              <span>{w.id}</span>
              <span className="tabular" style={{ color: tempToColor(w.tireTempC) }}>
                {Math.round(w.tireTempC)}°
              </span>
            </div>
            {/* Suspension compression bar */}
            <div
              style={{
                marginTop: 3,
                height: 3,
                borderRadius: 2,
                background: 'rgba(255,255,255,0.12)',
              }}
            >
              <div
                style={{
                  width: `${Math.round(w.compression * 100)}%`,
                  height: '100%',
                  background: '#38bdf8',
                  borderRadius: 2,
                }}
              />
            </div>
            {/* Brake heat bar */}
            <div
              style={{
                marginTop: 2,
                height: 2,
                borderRadius: 2,
                background: brakeToColor(w.brakeTempC),
                width: `${Math.min(100, Math.round((w.brakeTempC / 800) * 100))}%`,
              }}
            />
          </div>
        ))}
      </div>

      {/* G-Force Meter */}
      <div style={{ display: 'flex', flexDirection: 'column', alignItems: 'center', gap: 4 }}>
        <div
          style={{
            width: 58,
            height: 58,
            borderRadius: '50%',
            border: '1px solid rgba(255,255,255,0.2)',
            background: 'radial-gradient(circle, rgba(255,255,255,0.07) 0%, transparent 70%)',
            position: 'relative',
          }}
        >
          <div
            style={{
              position: 'absolute',
              left: '50%',
              top: 0,
              bottom: 0,
              width: 1,
              background: 'rgba(255,255,255,0.12)',
            }}
          />
          <div
            style={{
              position: 'absolute',
              top: '50%',
              left: 0,
              right: 0,
              height: 1,
              background: 'rgba(255,255,255,0.12)',
            }}
          />
          <div
            style={{
              position: 'absolute',
              left: `calc(50% + ${gBallX}px - 4px)`,
              top: `calc(50% + ${gBallY}px - 4px)`,
              width: 8,
              height: 8,
              borderRadius: '50%',
              background: '#ff5733',
              boxShadow: '0 0 8px #ff5733',
            }}
          />
        </div>
        <span className="tabular" style={{ fontSize: 9, color: '#cbd5e1' }}>
          {Math.hypot(gLat, gLong).toFixed(1)}G
        </span>
      </div>
    </div>
  );
});

const HUDImpl: React.FC<HUDProps> = ({
  telemetry,
  tuning,
  world,
  garageOpen,
  onToggleGarage,
  onOpenModeSwitcher,
  onOpenGraphics,
  onCycleCamera,
  onToggleLights,
  onCycleTimeWeather,
  onTogglePhoto,
  onToggleMute,
  onResetCar,
  onToggleUnit,
}) => {
  const displaySpeed = Math.round(
    world.speedUnit === 'KMH' ? telemetry.speedKmh : telemetry.speedMph
  );
  const rpmNorm = Math.max(0, Math.min(1, telemetry.rpm / telemetry.maxRpm));
  const redline = rpmNorm > 0.89;

  // SVG Tachometer Arc geometry
  const radius = 64;
  const startAngleDeg = 135;
  const sweepDeg = 270;
  const circ = 2 * Math.PI * radius;
  const maxArcLen = circ * (sweepDeg / 360);
  const activeArcLen = maxArcLen * rpmNorm;

  // Minimap SVG path
  const mapPath = telemetry.minimapPoints
    .map((p, idx) => {
      const sx = 64 + p.x * 48;
      const sy = 96 - p.y * 54;
      return `${idx === 0 ? 'M' : 'L'}${sx.toFixed(1)},${sy.toFixed(1)}`;
    })
    .join(' ');

  const isCompetitiveMode = Boolean(telemetry.modeState && telemetry.modeState.mode !== 'freeroam');
  const biomeProgressPct = Math.round(telemetry.biomeProgress * 100);

  return (
    <div
      style={{
        position: 'fixed',
        inset: 0,
        pointerEvents: 'none',
        display: 'flex',
        flexDirection: 'column',
        justifyContent: 'space-between',
        padding:
          'max(12px, env(safe-area-inset-top)) max(16px, env(safe-area-inset-right)) max(12px, env(safe-area-inset-bottom)) max(16px, env(safe-area-inset-left))',
        zIndex: 10,
      }}
    >
      {/* TOP BAR */}
      <div
        style={{
          display: 'flex',
          alignItems: 'flex-start',
          justifyContent: 'space-between',
          gap: 12,
        }}
      >
        {/* Top-Left: Brand + Biome Progress + Compact Controls Chip */}
        <div style={{ display: 'flex', flexDirection: 'column', gap: 6, pointerEvents: 'auto' }}>
          <BrandProgressCard
            fps={telemetry.fps}
            distanceKm={telemetry.distanceKm}
            biomeName={telemetry.biomeName}
            inTunnel={telemetry.inTunnel}
            drivetrain={tuning.drivetrain}
            biomeProgressPct={biomeProgressPct}
          />
          {!isCompetitiveMode && <ControlHintsChip />}
        </div>

        {/* Center Score / Drift / Biome Banner */}
        <div style={{ display: 'flex', flexDirection: 'column', alignItems: 'center', gap: 6 }}>
          <div
            className="glass-panel tabular"
            style={{
              ...HUD_PANEL_SURFACE,
              borderRadius: 12,
              padding: '6px 14px',
              display: 'flex',
              alignItems: 'center',
              gap: 14,
            }}
          >
            <div style={{ textAlign: 'center' }}>
              <div style={{ fontSize: 9, letterSpacing: '0.12em', color: '#cbd5e1' }}>SCORE</div>
              <div style={{ fontSize: 18, fontWeight: 800 }}>{telemetry.score.toLocaleString()}</div>
            </div>
            <div style={{ width: 1, height: 24, background: 'rgba(255,255,255,0.16)' }} />
            <div style={{ textAlign: 'center' }}>
              <div style={{ fontSize: 9, letterSpacing: '0.12em', color: '#cbd5e1' }}>MULTIPLIER</div>
              <div style={{ fontSize: 16, fontWeight: 800, color: telemetry.comboMultiplier > 1.2 ? '#fbbf24' : '#e2e8f0' }}>
                x{telemetry.comboMultiplier.toFixed(1)}
              </div>
            </div>
            <div style={{ width: 1, height: 24, background: 'rgba(255,255,255,0.16)' }} />
            <div style={{ textAlign: 'center' }}>
              <div style={{ fontSize: 9, letterSpacing: '0.12em', color: '#cbd5e1' }}>NEAR MISS</div>
              <div style={{ fontSize: 16, fontWeight: 700, color: '#38bdf8' }}>{telemetry.nearMissCount}</div>
            </div>
          </div>

          <div
            style={{
              marginTop: isCompetitiveMode ? 64 : 0,
              display: 'flex',
              flexDirection: 'column',
              alignItems: 'center',
              gap: 6,
            }}
          >
            {telemetry.isDrifting && (
              <div
                className="glass-panel tabular"
                style={{
                  borderRadius: 999,
                  padding: '6px 16px',
                  borderColor:
                    Math.abs(telemetry.driftAngleDeg) >= 30
                      ? 'rgba(251,146,60,0.9)'
                      : 'rgba(250,204,21,0.85)',
                  background: 'rgba(8, 12, 20, 0.88)',
                  display: 'flex',
                  alignItems: 'center',
                  gap: 10,
                  fontSize: 13,
                  fontWeight: 800,
                  boxShadow: '0 6px 20px rgba(0,0,0,0.6)',
                  textShadow: '0 1px 4px rgba(0,0,0,0.9)',
                }}
              >
                <span style={{ color: Math.abs(telemetry.driftAngleDeg) >= 30 ? '#fb923c' : '#fde047' }}>
                  DRIFT {Math.abs(Math.round(telemetry.driftAngleDeg))}°
                </span>
                <div
                  style={{
                    width: 44,
                    height: 4,
                    borderRadius: 99,
                    background: 'rgba(255,255,255,0.15)',
                    overflow: 'hidden',
                  }}
                >
                  <div
                    style={{
                      width: `${Math.min(100, Math.round((Math.abs(telemetry.driftAngleDeg) / 55) * 100))}%`,
                      height: '100%',
                      background: 'linear-gradient(90deg, #fbbf24, #f97316)',
                    }}
                  />
                </div>
                <span style={{ color: '#fff' }}>+{Math.round(telemetry.activeDriftScore)}</span>
              </div>
            )}

            {telemetry.slipstreaming && (
              <div
                className="glass-panel"
                style={{
                  borderRadius: 999,
                  padding: '4px 12px',
                  borderColor: 'rgba(34,211,238,0.7)',
                  background: 'rgba(8, 47, 73, 0.8)',
                  fontSize: 11,
                  fontWeight: 700,
                  letterSpacing: '0.1em',
                  color: '#a5f3fc',
                  display: 'flex',
                  alignItems: 'center',
                  gap: 6,
                }}
              >
                <Wind size={13} /> SLIPSTREAM DRAFTING
              </div>
            )}

            {telemetry.waterAlert && (
              <div
                className="glass-panel"
                style={{
                  borderRadius: 10,
                  padding: '8px 18px',
                  borderColor: 'rgba(239,68,68,0.9)',
                  background: 'rgba(127,29,29,0.88)',
                  fontSize: 12,
                  fontWeight: 800,
                  letterSpacing: '0.14em',
                  color: '#fecaca',
                  boxShadow: '0 8px 26px rgba(0,0,0,0.65)',
                }}
              >
                {telemetry.waterAlert}
              </div>
            )}

            {!telemetry.waterAlert && (telemetry.aquaplaneFactor ?? 0) > 0.28 && (
              <div
                className="glass-panel"
                style={{
                  borderRadius: 999,
                  padding: '4px 12px',
                  borderColor: 'rgba(56,189,248,0.78)',
                  background: 'rgba(14,116,144,0.78)',
                  fontSize: 11,
                  fontWeight: 800,
                  letterSpacing: '0.12em',
                  color: '#e0f2fe',
                }}
              >
                AQUAPLANING
              </div>
            )}

            {telemetry.biomeBanner && (
              <div
                className="glass-panel"
                style={{
                  ...HUD_PANEL_SURFACE,
                  borderRadius: 10,
                  padding: '6px 16px',
                  fontSize: 12,
                  letterSpacing: '0.18em',
                  textTransform: 'uppercase',
                  fontWeight: 700,
                  color: '#fde68a',
                }}
              >
                ENTERING {telemetry.biomeBanner}
              </div>
            )}

            {telemetry.eventFeed.length > 0 && (
              <div style={{ display: 'flex', flexDirection: 'column', gap: 4, alignItems: 'center' }}>
                {telemetry.eventFeed.slice(0, 2).map((ev) => (
                  <div
                    key={ev.id}
                    className="tabular"
                    style={{
                      fontSize: 11,
                      fontWeight: 700,
                      letterSpacing: '0.08em',
                      padding: '3px 10px',
                      borderRadius: 999,
                      background: 'rgba(8,12,22,0.82)',
                      border: '1px solid rgba(255,255,255,0.16)',
                      color: ev.tone === 'nearmiss' ? '#38bdf8' : '#fbbf24',
                    }}
                  >
                    {ev.label} +{ev.points}
                  </div>
                ))}
              </div>
            )}
          </div>
        </div>

        {/* Right Action Pills */}
        <HudActionPills
          cameraMode={telemetry.cameraMode}
          headlightsOn={telemetry.headlightsOn}
          weather={world.weather}
          soundMuted={world.soundMuted}
          mode={telemetry.modeState?.mode}
          garageOpen={garageOpen}
          onCycleCamera={onCycleCamera}
          onToggleLights={onToggleLights}
          onCycleTimeWeather={onCycleTimeWeather}
          onTogglePhoto={onTogglePhoto}
          onToggleMute={onToggleMute}
          onResetCar={onResetCar}
          onOpenModeSwitcher={onOpenModeSwitcher}
          onToggleGarage={onToggleGarage}
          onOpenGraphics={onOpenGraphics}
        />
      </div>

      {/* BOTTOM ROW: TELEMETRY + TACHOMETER */}
      <div
        style={{
          display: 'flex',
          alignItems: 'flex-end',
          justifyContent: 'space-between',
          gap: 16,
        }}
      >
        {/* Bottom-Left: Spline Minimap, G-Ball & 4-Wheel Telemetry */}
        <div style={{ display: 'flex', alignItems: 'flex-end', gap: 12 }}>
          {/* Spline Minimap (compact in Cockpit Cam so 3D glowing instrument cluster stays unobstructed) */}
          <div
            className="glass-panel"
            style={{
              ...HUD_PANEL_SURFACE,
              width: telemetry.cameraMode === 'cockpit' ? 104 : 124,
              height: telemetry.cameraMode === 'cockpit' ? 104 : 124,
              borderRadius: 16,
              position: 'relative',
              overflow: 'hidden',
            }}
          >
            <svg width="100%" height="100%" viewBox="0 0 128 128">
              <path
                d={mapPath}
                fill="none"
                stroke="rgba(255,255,255,0.22)"
                strokeWidth="7"
                strokeLinecap="round"
                strokeLinejoin="round"
              />
              <path
                d={mapPath}
                fill="none"
                stroke="#f8fafc"
                strokeWidth="2.5"
                strokeLinecap="round"
                strokeLinejoin="round"
              />
              {telemetry.minimapTraffic.map((dot, idx) => (
                <circle
                  key={idx}
                  cx={64 + dot.x * 48}
                  cy={96 - dot.y * 54}
                  r="2.8"
                  fill={dot.oncoming ? '#ef4444' : '#38bdf8'}
                />
              ))}
              {telemetry.modeState?.rivals.map((rival) => (
                <circle
                  key={`rival-${rival.id}`}
                  cx={64 + rival.minimapX * 48}
                  cy={96 - rival.minimapY * 54}
                  r="3.4"
                  fill={rival.color}
                  stroke="#f8fafc"
                  strokeWidth="1.2"
                />
              ))}
              <polygon points="64,90 59,101 69,101" fill="#ff5733" />
            </svg>
            <div
              style={{
                position: 'absolute',
                bottom: 5,
                left: 8,
                fontSize: 9,
                letterSpacing: '0.1em',
                color: 'rgba(226,232,240,0.82)',
              }}
            >
              NAV RADAR
            </div>
          </div>

          {/* 4-Wheel Telemetry + G-Force Ball (hidden in Cockpit Cam so 3D glowing digital dash is clearly visible) */}
          {telemetry.cameraMode !== 'cockpit' && (
            <WheelTelemetryPanel
              wheels={telemetry.wheels}
              gLat={telemetry.gLat}
              gLong={telemetry.gLong}
            />
          )}
        </div>

        {/* Bottom-Right: Tachometer, Gear, Speed, Boost & Nitrous */}
        <div
          className="glass-panel"
          style={{
            ...HUD_PANEL_SURFACE,
            borderRadius: 18,
            padding: '10px 14px',
            display: 'flex',
            alignItems: 'center',
            gap: 14,
            pointerEvents: 'auto',
          }}
        >
          {/* Turbo PSI + Nitrous + Electronics */}
          <div style={{ display: 'flex', flexDirection: 'column', gap: 8, minWidth: 116 }}>
            {/* Turbo Boost */}
            <div>
              <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: 10, marginBottom: 4 }}>
                <span style={{ color: '#cbd5e1', display: 'flex', alignItems: 'center', gap: 4 }}>
                  <Gauge size={11} /> TURBO
                </span>
                <span className="tabular" style={{ fontWeight: 700, color: '#38bdf8' }}>
                  {telemetry.turboPsi.toFixed(1)} PSI
                </span>
              </div>
              <div style={{ height: 6, borderRadius: 99, background: 'rgba(255,255,255,0.12)', overflow: 'hidden' }}>
                <div
                  style={{
                    width: `${Math.min(100, (telemetry.turboPsi / 18.8) * 100)}%`,
                    height: '100%',
                    background: 'linear-gradient(90deg, #0ea5e9, #22d3ee)',
                  }}
                />
              </div>
            </div>

            {/* Nitrous Oxide */}
            <div>
              <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: 10, marginBottom: 4 }}>
                <span style={{ color: '#cbd5e1', display: 'flex', alignItems: 'center', gap: 4 }}>
                  <Flame size={11} /> N2O
                </span>
                <span
                  className="tabular"
                  style={{ fontWeight: 700, color: telemetry.nitrousActive ? '#67e8f9' : '#f1f5f9' }}
                >
                  {Math.round(telemetry.nitrousPct)}%
                </span>
              </div>
              <div style={{ height: 6, borderRadius: 99, background: 'rgba(255,255,255,0.12)', overflow: 'hidden' }}>
                <div
                  style={{
                    width: `${telemetry.nitrousPct}%`,
                    height: '100%',
                    background: telemetry.nitrousActive
                      ? 'linear-gradient(90deg, #38bdf8, #f0f9ff)'
                      : 'linear-gradient(90deg, #2563eb, #38bdf8)',
                  }}
                />
              </div>
            </div>

            {/* Electronic Aids + Active Aero */}
            <div style={{ display: 'flex', flexWrap: 'wrap', gap: 4 }}>
              {[
                { label: 'ABS', active: telemetry.absActive, enabled: tuning.abs },
                { label: 'TCS', active: telemetry.tcsActive, enabled: tuning.tcs },
                { label: 'ESC', active: telemetry.escActive, enabled: tuning.esc },
                { label: 'AST', active: telemetry.isDrifting && tuning.driftAssist, enabled: tuning.driftAssist },
                { label: telemetry.airbrakeActive ? 'AIRBRK' : 'DRS', active: telemetry.drsActive || telemetry.airbrakeActive, enabled: true },
              ].map((badge) => (
                <span
                  key={badge.label}
                  style={{
                    fontSize: 9,
                    fontWeight: 700,
                    padding: '2px 6px',
                    borderRadius: 4,
                    background: badge.active
                      ? '#f59e0b'
                      : badge.enabled
                        ? 'rgba(255,255,255,0.14)'
                        : 'rgba(255,255,255,0.04)',
                    color: badge.active ? '#000' : badge.enabled ? '#f1f5f9' : 'rgba(255,255,255,0.34)',
                  }}
                >
                  {badge.label}
                </span>
              ))}
            </div>
          </div>

          {/* Analog SVG RPM Gauge + Digital Speed/Gear */}
          <div style={{ position: 'relative', width: 148, height: 148 }}>
            <svg width="148" height="148" viewBox="0 0 148 148">
              <defs>
                <linearGradient id="rpmGrad" x1="0%" y1="100%" x2="100%" y2="0%">
                  <stop offset="0%" stopColor="#38bdf8" />
                  <stop offset="70%" stopColor="#f59e0b" />
                  <stop offset="100%" stopColor="#ef4444" />
                </linearGradient>
              </defs>
              {/* Background Track */}
              <circle
                cx="74"
                cy="74"
                r={radius}
                fill="none"
                stroke="rgba(255,255,255,0.12)"
                strokeWidth="9"
                strokeDasharray={`${maxArcLen} ${circ}`}
                strokeLinecap="round"
                transform={`rotate(${startAngleDeg} 74 74)`}
              />
              {/* Active RPM Arc */}
              <circle
                cx="74"
                cy="74"
                r={radius}
                fill="none"
                stroke={redline ? '#ff2a2a' : 'url(#rpmGrad)'}
                strokeWidth="9"
                strokeDasharray={`${activeArcLen} ${circ}`}
                strokeLinecap="round"
                transform={`rotate(${startAngleDeg} 74 74)`}
              />
            </svg>

            <div
              style={{
                position: 'absolute',
                inset: 0,
                display: 'flex',
                flexDirection: 'column',
                alignItems: 'center',
                justifyContent: 'center',
              }}
            >
              <div
                className="tabular"
                style={{
                  fontSize: 10,
                  fontWeight: 700,
                  color: redline ? '#ef4444' : '#cbd5e1',
                }}
              >
                {Math.round(telemetry.rpm)} RPM
              </div>
              <div
                className="tabular"
                style={{
                  fontSize: 36,
                  lineHeight: 1.0,
                  fontWeight: 900,
                  letterSpacing: '-0.03em',
                  textShadow: '0 2px 10px rgba(0,0,0,0.65)',
                }}
              >
                {displaySpeed}
              </div>
              <button
                onClick={onToggleUnit}
                style={{
                  background: 'transparent',
                  border: 'none',
                  color: '#cbd5e1',
                  fontSize: 10,
                  letterSpacing: '0.14em',
                  cursor: 'pointer',
                  marginTop: 2,
                }}
                title="Click to toggle KM/H / MPH"
              >
                {world.speedUnit === 'KMH' ? 'KM/H' : 'MPH'} • {tuning.transmission}
              </button>
              <div
                className={redline ? 'animate-pulse-glow' : ''}
                style={{
                  marginTop: 6,
                  width: 34,
                  height: 26,
                  borderRadius: 6,
                  background: redline ? 'rgba(239,68,68,0.28)' : 'rgba(255,87,51,0.22)',
                  border: `1px solid ${redline ? '#ef4444' : '#ff5733'}`,
                  display: 'flex',
                  alignItems: 'center',
                  justifyContent: 'center',
                  fontSize: 16,
                  fontWeight: 900,
                  color: '#fff',
                }}
              >
                {telemetry.gearLabel}
              </div>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
};

export const HUD = React.memo(HUDImpl);
