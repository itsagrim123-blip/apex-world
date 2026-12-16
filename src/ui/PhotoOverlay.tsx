import React, { useState } from 'react';
import { Camera, CloudRain, Eye, EyeOff, Sun, X } from 'lucide-react';
import type { TimeOfDayPreset, WorldSettings } from '../types/sim';

interface PhotoOverlayProps {
  world: WorldSettings;
  onChangeWorld: (partial: Partial<WorldSettings>) => void;
  onCapture: () => void;
  onExit: () => void;
}

export const PhotoOverlay: React.FC<PhotoOverlayProps> = ({
  world,
  onChangeWorld,
  onCapture,
  onExit,
}) => {
  const [hidden, setHidden] = useState(false);

  if (hidden) {
    return (
      <button
        className="hud-pill"
        onClick={() => setHidden(false)}
        style={{ position: 'fixed', top: 18, right: 20, zIndex: 40 }}
      >
        <Eye size={13} /> Show Photo UI
      </button>
    );
  }

  return (
    <div
      style={{
        position: 'fixed',
        inset: 0,
        pointerEvents: 'none',
        display: 'flex',
        flexDirection: 'column',
        justifyContent: 'space-between',
        padding: 20,
        zIndex: 40,
      }}
    >
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
        <div className="glass-panel" style={{ borderRadius: 12, padding: '8px 14px', fontSize: 12 }}>
          <strong>PHOTO MODE</strong> • Drag to Orbit • Scroll to Zoom • Press <strong>P</strong> to Drive
        </div>
        <div style={{ display: 'flex', gap: 8, pointerEvents: 'auto' }}>
          <button className="hud-pill" onClick={() => setHidden(true)}>
            <EyeOff size={13} /> Hide UI
          </button>
          <button className="hud-pill active" onClick={onCapture}>
            <Camera size={13} /> Save PNG
          </button>
          <button className="hud-pill" onClick={onExit}>
            <X size={13} /> Exit [P]
          </button>
        </div>
      </div>

      <div
        className="glass-panel"
        style={{
          alignSelf: 'center',
          borderRadius: 14,
          padding: '10px 14px',
          display: 'flex',
          gap: 8,
          pointerEvents: 'auto',
        }}
      >
        {(
          [
            ['golden_hour', 'Golden Hour'],
            ['high_noon', 'Noon'],
            ['retro_sunset', '80s Sunset'],
            ['overcast_mist', 'Coastal Mist'],
            ['deep_dusk', 'Dusk'],
            ['midnight_neon', 'Midnight'],
          ] as Array<[TimeOfDayPreset, string]>
        ).map(([id, label]) => (
          <button
            key={id}
            className={`hud-pill ${world.timeOfDay === id ? 'active' : ''}`}
            onClick={() => onChangeWorld({ timeOfDay: id })}
          >
            <Sun size={12} /> {label}
          </button>
        ))}
        <button
          className={`hud-pill ${world.weather === 'rain' ? 'active' : ''}`}
          onClick={() => onChangeWorld({ weather: world.weather === 'rain' ? 'clear' : 'rain' })}
        >
          <CloudRain size={12} /> {world.weather === 'rain' ? 'Rain: ON' : 'Rain: OFF'}
        </button>
      </div>
    </div>
  );
};
