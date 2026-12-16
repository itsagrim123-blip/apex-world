import React, { useRef, useState } from 'react';
import { Upload, X } from 'lucide-react';
import type {
  DrivetrainMode,
  GraphicsPreset,
  PaintFinish,
  TimeOfDayPreset,
  TransmissionMode,
  TuningConfig,
  WorldSettings,
} from '../types/sim';

interface GarageDrawerProps {
  open: boolean;
  tuning: TuningConfig;
  world: WorldSettings;
  customModelName: string | null;
  onClose: () => void;
  onChangeTuning: (partial: Partial<TuningConfig>) => void;
  onChangeWorld: (partial: Partial<WorldSettings>) => void;
  onLoadGlb: (file: File) => Promise<void>;
  onRestoreDefaultCar: () => void;
}

const PAINT_SWATCHES = ['#c8102e', '#f59e0b', '#0ea5e9', '#10b981', '#8b5cf6', '#f8fafc', '#18181b'];

export const GarageDrawer: React.FC<GarageDrawerProps> = ({
  open,
  tuning,
  world,
  customModelName,
  onClose,
  onChangeTuning,
  onChangeWorld,
  onLoadGlb,
  onRestoreDefaultCar,
}) => {
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const [dragOver, setDragOver] = useState(false);
  const [glbError, setGlbError] = useState<string | null>(null);

  if (!open) return null;

  const handleFile = async (file: File | undefined) => {
    if (!file) return;
    setGlbError(null);
    try {
      await onLoadGlb(file);
    } catch (err) {
      setGlbError(err instanceof Error ? err.message : 'Invalid .glb/.gltf model');
    }
  };

  return (
    <div
      className="glass-panel custom-scroll"
      style={{
        position: 'fixed',
        top: 66,
        right: 20,
        bottom: 20,
        width: 360,
        borderRadius: 18,
        padding: 18,
        zIndex: 30,
        overflowY: 'auto',
        display: 'flex',
        flexDirection: 'column',
        gap: 16,
      }}
    >
      <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between' }}>
        <div>
          <div style={{ fontSize: 13, fontWeight: 800, letterSpacing: '0.14em' }}>GARAGE & LIVE TUNING</div>
          <div style={{ fontSize: 11, color: '#94a3b8' }}>Instant 120Hz Physics & Visual Calibration</div>
        </div>
        <button className="hud-pill" onClick={onClose} style={{ padding: '5px 8px' }}>
          <X size={14} />
        </button>
      </div>

      {/* Drivetrain & Gearbox */}
      <section style={{ display: 'flex', flexDirection: 'column', gap: 8 }}>
        <div style={{ fontSize: 10, letterSpacing: '0.14em', color: '#94a3b8', fontWeight: 700 }}>
          POWERTRAIN & TRANSMISSION
        </div>
        <div style={{ display: 'flex', gap: 6 }}>
          {(['RWD', 'AWD', 'FWD'] as DrivetrainMode[]).map((dt) => (
            <button
              key={dt}
              className={`hud-pill ${tuning.drivetrain === dt ? 'active' : ''}`}
              style={{ flex: 1, justifyContent: 'center' }}
              onClick={() => onChangeTuning({ drivetrain: dt })}
            >
              {dt}
            </button>
          ))}
        </div>
        <div style={{ display: 'flex', gap: 6 }}>
          {(['AUTO', 'MANUAL'] as TransmissionMode[]).map((tr) => (
            <button
              key={tr}
              className={`hud-pill ${tuning.transmission === tr ? 'active' : ''}`}
              style={{ flex: 1, justifyContent: 'center' }}
              onClick={() => onChangeTuning({ transmission: tr })}
            >
              {tr}
            </button>
          ))}
        </div>
      </section>

      {/* Chassis & Aero Sliders */}
      <section style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
        <div style={{ fontSize: 10, letterSpacing: '0.14em', color: '#94a3b8', fontWeight: 700 }}>
          CHASSIS, SUSPENSION & AERO
        </div>

        <label style={{ display: 'flex', flexDirection: 'column', gap: 4, fontSize: 11 }}>
          <div style={{ display: 'flex', justifyContent: 'space-between' }}>
            <span>Ride Height</span>
            <span className="tabular">{Math.round(tuning.rideHeightOffset * 1000)} mm</span>
          </div>
          <input
            type="range"
            className="apex-slider"
            min={-0.05}
            max={0.05}
            step={0.005}
            value={tuning.rideHeightOffset}
            onChange={(e) => onChangeTuning({ rideHeightOffset: parseFloat(e.target.value) })}
          />
        </label>

        <label style={{ display: 'flex', flexDirection: 'column', gap: 4, fontSize: 11 }}>
          <div style={{ display: 'flex', justifyContent: 'space-between' }}>
            <span>Suspension Stiffness</span>
            <span className="tabular">{Math.round(tuning.suspensionStiffness * 100)}%</span>
          </div>
          <input
            type="range"
            className="apex-slider"
            min={0.65}
            max={1.55}
            step={0.05}
            value={tuning.suspensionStiffness}
            onChange={(e) => onChangeTuning({ suspensionStiffness: parseFloat(e.target.value) })}
          />
        </label>

        <label style={{ display: 'flex', flexDirection: 'column', gap: 4, fontSize: 11 }}>
          <div style={{ display: 'flex', justifyContent: 'space-between' }}>
            <span>Aero Downforce</span>
            <span className="tabular">{Math.round(tuning.downforceMultiplier * 100)}%</span>
          </div>
          <input
            type="range"
            className="apex-slider"
            min={0.5}
            max={1.8}
            step={0.05}
            value={tuning.downforceMultiplier}
            onChange={(e) => onChangeTuning({ downforceMultiplier: parseFloat(e.target.value) })}
          />
        </label>

        <label style={{ display: 'flex', flexDirection: 'column', gap: 4, fontSize: 11 }}>
          <div style={{ display: 'flex', justifyContent: 'space-between' }}>
            <span>Brake Bias (Front / Rear)</span>
            <span className="tabular">{Math.round(tuning.brakeBias * 100)}% / {Math.round((1 - tuning.brakeBias) * 100)}%</span>
          </div>
          <input
            type="range"
            className="apex-slider"
            min={0.48}
            max={0.78}
            step={0.01}
            value={tuning.brakeBias}
            onChange={(e) => onChangeTuning({ brakeBias: parseFloat(e.target.value) })}
          />
        </label>
      </section>

      {/* Electronic Assists */}
      <section style={{ display: 'flex', flexDirection: 'column', gap: 8 }}>
        <div style={{ fontSize: 10, letterSpacing: '0.14em', color: '#94a3b8', fontWeight: 700 }}>
          ELECTRONICS & SIMULATION
        </div>
        <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 6 }}>
          {(
            [
              ['abs', 'ABS'],
              ['tcs', 'TCS'],
              ['esc', 'ESC'],
              ['driftAssist', 'Drift Assist'],
              ['mechanicalWear', 'Mech Wear'],
            ] as const
          ).map(([key, label]) => (
            <button
              key={key}
              className={`hud-pill ${tuning[key] ? 'active' : ''}`}
              style={{ justifyContent: 'center' }}
              onClick={() => onChangeTuning({ [key]: !tuning[key] })}
            >
              {label}: {tuning[key] ? 'ON' : 'OFF'}
            </button>
          ))}
        </div>
      </section>

      {/* Paint & Custom GLB */}
      <section style={{ display: 'flex', flexDirection: 'column', gap: 8 }}>
        <div style={{ fontSize: 10, letterSpacing: '0.14em', color: '#94a3b8', fontWeight: 700 }}>
          PAINT, FINISH & CUSTOM .GLB CHASSIS
        </div>
        <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
          {PAINT_SWATCHES.map((hex) => (
            <button
              key={hex}
              onClick={() => onChangeTuning({ paintColor: hex })}
              style={{
                width: 24,
                height: 24,
                borderRadius: '50%',
                background: hex,
                border: tuning.paintColor.toLowerCase() === hex ? '2px solid #fff' : '1px solid rgba(255,255,255,0.25)',
                cursor: 'pointer',
              }}
            />
          ))}
          <input
            type="color"
            value={tuning.paintColor}
            onChange={(e) => onChangeTuning({ paintColor: e.target.value })}
            style={{ width: 26, height: 26, border: 'none', background: 'transparent', cursor: 'pointer' }}
            title="Custom Paint Hex"
          />
        </div>
        <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 6 }}>
          {(['metallic', 'matte', 'satin', 'iridescent'] as PaintFinish[]).map((fin) => (
            <button
              key={fin}
              className={`hud-pill ${tuning.paintFinish === fin ? 'active' : ''}`}
              style={{ justifyContent: 'center' }}
              onClick={() => onChangeTuning({ paintFinish: fin })}
            >
              {fin}
            </button>
          ))}
        </div>

        {/* Drag and Drop .glb Car Loader */}
        <div
          onDragOver={(e) => {
            e.preventDefault();
            setDragOver(true);
          }}
          onDragLeave={() => setDragOver(false)}
          onDrop={(e) => {
            e.preventDefault();
            setDragOver(false);
            void handleFile(e.dataTransfer.files[0]);
          }}
          onClick={() => fileInputRef.current?.click()}
          style={{
            marginTop: 4,
            padding: '12px 10px',
            borderRadius: 12,
            border: `1px dashed ${dragOver ? '#ff5733' : 'rgba(255,255,255,0.24)'}`,
            background: dragOver ? 'rgba(255,87,51,0.14)' : 'rgba(255,255,255,0.04)',
            textAlign: 'center',
            fontSize: 11,
            cursor: 'pointer',
          }}
        >
          <input
            ref={fileInputRef}
            type="file"
            accept=".glb,.gltf"
            style={{ display: 'none' }}
            onChange={(e) => void handleFile(e.target.files?.[0])}
          />
          <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'center', gap: 6, fontWeight: 600 }}>
            <Upload size={14} /> {customModelName ? `Loaded: ${customModelName}` : 'Drop custom .GLB car here'}
          </div>
          {glbError && <div style={{ color: '#f87171', marginTop: 4 }}>{glbError}</div>}
        </div>
        {customModelName && (
          <button className="hud-pill" style={{ justifyContent: 'center' }} onClick={onRestoreDefaultCar}>
            Restore Procedural Supercar
          </button>
        )}
      </section>

      {/* Time of Day, Weather & Quality */}
      <section style={{ display: 'flex', flexDirection: 'column', gap: 8 }}>
        <div style={{ fontSize: 10, letterSpacing: '0.14em', color: '#94a3b8', fontWeight: 700 }}>
          ATMOSPHERE, WEATHER & GRAPHICS
        </div>
        <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 6 }}>
          {(
            [
              ['golden_hour', 'Golden Hour'],
              ['high_noon', 'High Noon'],
              ['retro_sunset', '80s Sunset'],
              ['overcast_mist', 'Coastal Mist'],
              ['deep_dusk', 'Deep Dusk'],
              ['midnight_neon', 'Midnight Neon'],
            ] as Array<[TimeOfDayPreset, string]>
          ).map(([id, label]) => (
            <button
              key={id}
              className={`hud-pill ${world.timeOfDay === id ? 'active' : ''}`}
              style={{ justifyContent: 'center' }}
              onClick={() => onChangeWorld({ timeOfDay: id })}
            >
              {label}
            </button>
          ))}
        </div>

        <div style={{ display: 'flex', gap: 6 }}>
          <button
            className={`hud-pill ${world.weather === 'clear' ? 'active' : ''}`}
            style={{ flex: 1, justifyContent: 'center' }}
            onClick={() => onChangeWorld({ weather: 'clear' })}
          >
            Dry Clear
          </button>
          <button
            className={`hud-pill ${world.weather === 'rain' ? 'active' : ''}`}
            style={{ flex: 1, justifyContent: 'center' }}
            onClick={() => onChangeWorld({ weather: 'rain' })}
          >
            Dynamic Rain
          </button>
        </div>

        <div style={{ display: 'flex', gap: 6 }}>
          {(['ultra', 'high', 'performance'] as GraphicsPreset[]).map((q) => (
            <button
              key={q}
              className={`hud-pill ${world.graphics === q ? 'active' : ''}`}
              style={{ flex: 1, justifyContent: 'center' }}
              onClick={() => onChangeWorld({ graphics: q })}
            >
              {q}
            </button>
          ))}
        </div>
      </section>
    </div>
  );
};
