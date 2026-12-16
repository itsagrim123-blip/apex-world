import React, { useEffect } from 'react';
import {
  Compass,
  Flag,
  Ghost,
  RotateCcw,
  Sliders,
  Timer,
  Trash2,
  X,
} from 'lucide-react';
import type { GameModeId } from '../../types/sim';
import { formatRaceClock } from './raceFormatters';

export interface ModeSwitcherModalProps {
  open: boolean;
  currentMode: GameModeId;
  rubberBanding: boolean;
  ghostEnabled: boolean;
  bestTimeAttackSec: number | null;
  bestRaceSec?: number | null;
  onSelectMode: (mode: GameModeId) => void;
  onToggleRubberBanding: (enabled: boolean) => void;
  onToggleGhost: (enabled: boolean) => void;
  onRestartRun: () => void;
  onClearBestTimes?: () => void;
  onClose: () => void;
}

interface ModeOptionMeta {
  id: GameModeId;
  title: string;
  subtitle: string;
  badge: string;
  accent: string;
  icon: React.ReactNode;
}

export const ModeSwitcherModal: React.FC<ModeSwitcherModalProps> = ({
  open,
  currentMode,
  rubberBanding,
  ghostEnabled,
  bestTimeAttackSec,
  bestRaceSec = null,
  onSelectMode,
  onToggleRubberBanding,
  onToggleGhost,
  onRestartRun,
  onClearBestTimes,
  onClose,
}) => {
  useEffect(() => {
    if (!open) return;
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.code === 'Escape') {
        onClose();
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [open, onClose]);

  if (!open) return null;

  const modes: ModeOptionMeta[] = [
    {
      id: 'freeroam',
      title: 'Endless Free Roam',
      subtitle: 'Unlimited coastal, alpine & midnight highway cruising with traffic & drift chains.',
      badge: 'SANDBOX',
      accent: '#38bdf8',
      icon: <Compass size={18} />,
    },
    {
      id: 'race',
      title: 'Rival Street Race',
      subtitle: '4 adaptive AI supercars, 4.0 km sprint, corner braking, overtaking & slipstream.',
      badge: '4.0 KM • 5 CARS',
      accent: '#ff5733',
      icon: <Flag size={18} />,
    },
    {
      id: 'time_attack',
      title: 'Checkpoint Time Attack',
      subtitle: '6 volumetric light-arch gates, +16s sector clock bonuses & holographic PB Ghost.',
      badge: '6 GATES • PB GHOST',
      accent: '#22d3ee',
      icon: <Timer size={18} />,
    },
  ];

  return (
    <div
      style={{
        position: 'fixed',
        inset: 0,
        zIndex: 45,
        background: 'rgba(4, 7, 14, 0.66)',
        backdropFilter: 'blur(8px)',
        WebkitBackdropFilter: 'blur(8px)',
        display: 'flex',
        alignItems: 'center',
        justifyContent: 'center',
        padding: 20,
      }}
      onClick={onClose}
    >
      <div
        className="glass-panel"
        style={{
          width: '100%',
          maxWidth: 680,
          borderRadius: 20,
          padding: 22,
          display: 'flex',
          flexDirection: 'column',
          gap: 18,
          border: '1px solid rgba(255,255,255,0.16)',
        }}
        onClick={(e) => e.stopPropagation()}
      >
        {/* Header */}
        <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between' }}>
          <div>
            <div style={{ fontSize: 15, fontWeight: 900, letterSpacing: '0.16em' }}>
              COMPETITIVE <span style={{ color: '#ff5733' }}>MODES</span>
            </div>
            <div style={{ fontSize: 11, color: '#94a3b8', marginTop: 2 }}>
              Select event format or tune AI & Ghost rules • Press [M] or [ESC] to close
            </div>
          </div>
          <button className="hud-pill" onClick={onClose} style={{ padding: '6px 9px' }}>
            <X size={14} />
          </button>
        </div>

        {/* Mode Cards */}
        <div style={{ display: 'grid', gridTemplateColumns: 'repeat(3, minmax(0, 1fr))', gap: 10 }}>
          {modes.map((m) => {
            const active = currentMode === m.id;
            return (
              <button
                key={m.id}
                onClick={() => {
                  onSelectMode(m.id);
                  onClose();
                }}
                style={{
                  textAlign: 'left',
                  padding: 14,
                  borderRadius: 14,
                  cursor: 'pointer',
                  background: active ? 'rgba(255, 255, 255, 0.1)' : 'rgba(15, 23, 42, 0.56)',
                  border: active ? `1.5px solid ${m.accent}` : '1px solid rgba(255,255,255,0.1)',
                  boxShadow: active ? `0 0 24px -6px ${m.accent}66` : 'none',
                  display: 'flex',
                  flexDirection: 'column',
                  gap: 8,
                  transition: 'all 0.16s ease',
                  color: '#f8fafc',
                }}
              >
                <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between' }}>
                  <span style={{ color: m.accent }}>{m.icon}</span>
                  <span
                    style={{
                      fontSize: 9,
                      fontWeight: 800,
                      letterSpacing: '0.1em',
                      padding: '2px 7px',
                      borderRadius: 999,
                      background: active ? `${m.accent}28` : 'rgba(255,255,255,0.06)',
                      color: active ? m.accent : '#94a3b8',
                    }}
                  >
                    {active ? 'ACTIVE' : m.badge}
                  </span>
                </div>
                <div style={{ fontSize: 13, fontWeight: 800, letterSpacing: '0.02em' }}>
                  {m.title}
                </div>
                <div style={{ fontSize: 11, lineHeight: 1.4, color: 'rgba(226,232,240,0.68)' }}>
                  {m.subtitle}
                </div>
                {m.id === 'race' && bestRaceSec !== null && (
                  <div className="tabular" style={{ marginTop: 'auto', fontSize: 10, color: '#fbbf24', fontWeight: 700 }}>
                    PB 4KM: {formatRaceClock(bestRaceSec)}
                  </div>
                )}
                {m.id === 'time_attack' && bestTimeAttackSec !== null && (
                  <div className="tabular" style={{ marginTop: 'auto', fontSize: 10, color: '#22d3ee', fontWeight: 700 }}>
                    PB RUN: {formatRaceClock(bestTimeAttackSec)}
                  </div>
                )}
              </button>
            );
          })}
        </div>

        {/* Race & Replay Settings */}
        <div
          style={{
            display: 'grid',
            gridTemplateColumns: '1fr 1fr',
            gap: 10,
            padding: 12,
            borderRadius: 14,
            background: 'rgba(8, 12, 20, 0.55)',
            border: '1px solid rgba(255,255,255,0.08)',
          }}
        >
          {/* Rubber-banding toggle */}
          <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: 10 }}>
            <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
              <Sliders size={15} color="#ff5733" />
              <div>
                <div style={{ fontSize: 12, fontWeight: 700 }}>AI Rubber-Banding</div>
                <div style={{ fontSize: 10, color: '#94a3b8' }}>
                  {rubberBanding ? 'Fair catch-up pacing enabled' : 'Pure unassisted AI pace'}
                </div>
              </div>
            </div>
            <button
              className={`hud-pill ${rubberBanding ? 'active' : ''}`}
              onClick={() => onToggleRubberBanding(!rubberBanding)}
            >
              {rubberBanding ? 'ON' : 'OFF'}
            </button>
          </div>

          {/* Ghost car toggle */}
          <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: 10 }}>
            <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
              <Ghost size={15} color="#22d3ee" />
              <div>
                <div style={{ fontSize: 12, fontWeight: 700 }}>PB Hologram Ghost</div>
                <div className="tabular" style={{ fontSize: 10, color: '#94a3b8' }}>
                  {bestTimeAttackSec !== null
                    ? `PB ${formatRaceClock(bestTimeAttackSec)}`
                    : 'No PB saved yet'}
                </div>
              </div>
            </div>
            <button
              className="hud-pill"
              style={
                ghostEnabled
                  ? {
                      background: 'rgba(34, 211, 238, 0.2)',
                      borderColor: 'rgba(34, 211, 238, 0.65)',
                      color: '#ecfeff',
                    }
                  : undefined
              }
              onClick={() => onToggleGhost(!ghostEnabled)}
            >
              {ghostEnabled ? 'ON' : 'OFF'}
            </button>
          </div>
        </div>

        {/* Footer Actions */}
        <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: 10 }}>
          <div style={{ display: 'flex', gap: 8 }}>
            <button
              className="hud-pill"
              onClick={() => {
                onRestartRun();
                onClose();
              }}
            >
              <RotateCcw size={13} /> Restart Current Run
            </button>
            {onClearBestTimes && (bestTimeAttackSec !== null || bestRaceSec !== null) && (
              <button className="hud-pill" onClick={onClearBestTimes} title="Clear saved PB times">
                <Trash2 size={13} /> Clear PBs
              </button>
            )}
          </div>
          <button
            className="hud-pill active"
            onClick={onClose}
            style={{ padding: '7px 16px', fontWeight: 700 }}
          >
            Resume [M]
          </button>
        </div>
      </div>
    </div>
  );
};
