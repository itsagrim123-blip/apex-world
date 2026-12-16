import React from 'react';
import { Award, Compass, Flag, RotateCcw, SlidersHorizontal } from 'lucide-react';
import type { PostRunResults, SpeedUnit } from '../../types/sim';
import { formatOrdinal, formatRaceClock } from './raceFormatters';

export interface PostRunCardProps {
  results: PostRunResults | null;
  speedUnit?: SpeedUnit;
  onRestart: () => void;
  onOpenModeSwitcher: () => void;
  onExitToFreeRoam: () => void;
}

export const PostRunCard: React.FC<PostRunCardProps> = ({
  results,
  speedUnit = 'KMH',
  onRestart,
  onOpenModeSwitcher,
  onExitToFreeRoam,
}) => {
  if (!results || !results.finished) return null;

  const isRace = results.mode === 'race';
  const displayTopSpeed = Math.round(
    speedUnit === 'MPH' ? results.topSpeedKmh * 0.621371 : results.topSpeedKmh
  );

  const headline = isRace
    ? results.won
      ? 'VICTORY • 1ST PLACE'
      : `FINISHED • ${formatOrdinal(results.finalPosition)} PLACE`
    : results.won
      ? 'TIME ATTACK COMPLETE'
      : 'TIME EXPIRED';

  const headlineColor = results.won ? '#10b981' : isRace ? '#fbbf24' : '#ef4444';

  return (
    <div
      style={{
        position: 'fixed',
        inset: 0,
        zIndex: 42,
        background: 'rgba(4, 7, 14, 0.64)',
        backdropFilter: 'blur(8px)',
        WebkitBackdropFilter: 'blur(8px)',
        display: 'flex',
        alignItems: 'center',
        justifyContent: 'center',
        padding: 20,
      }}
    >
      <div
        className="glass-panel tabular"
        style={{
          width: '100%',
          maxWidth: 500,
          borderRadius: 22,
          padding: 24,
          display: 'flex',
          flexDirection: 'column',
          gap: 18,
          border: `1.5px solid ${headlineColor}66`,
          boxShadow: `0 24px 60px rgba(0,0,0,0.75), 0 0 40px -10px ${headlineColor}44`,
        }}
      >
        {/* Top Result Header */}
        <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: 12 }}>
          <div>
            <div
              style={{
                fontSize: 10,
                fontWeight: 800,
                letterSpacing: '0.16em',
                color: '#94a3b8',
                display: 'flex',
                alignItems: 'center',
                gap: 6,
              }}
            >
              <Flag size={11} color={headlineColor} />
              {isRace ? 'RIVAL STREET RACE RESULTS' : 'CHECKPOINT TIME ATTACK RESULTS'}
            </div>
            <div
              style={{
                marginTop: 4,
                fontSize: 24,
                fontWeight: 900,
                letterSpacing: '0.04em',
                color: headlineColor,
              }}
            >
              {headline}
            </div>
          </div>

          {results.isNewRecord && (
            <div
              className="animate-pulse-glow"
              style={{
                display: 'inline-flex',
                alignItems: 'center',
                gap: 5,
                padding: '6px 11px',
                borderRadius: 999,
                background: 'rgba(34, 211, 238, 0.2)',
                border: '1px solid rgba(34, 211, 238, 0.75)',
                color: '#67e8f9',
                fontSize: 10.5,
                fontWeight: 900,
                letterSpacing: '0.1em',
              }}
            >
              <Award size={13} /> NEW RECORD
            </div>
          )}
        </div>

        {/* Stat Grid */}
        <div style={{ display: 'grid', gridTemplateColumns: 'repeat(2, minmax(0, 1fr))', gap: 10 }}>
          <div
            style={{
              padding: 12,
              borderRadius: 12,
              background: 'rgba(15, 23, 42, 0.6)',
              border: '1px solid rgba(255,255,255,0.08)',
            }}
          >
            <div style={{ fontSize: 9.5, letterSpacing: '0.12em', color: '#94a3b8' }}>
              {isRace ? 'FINAL POSITION' : 'CHECKPOINTS CLEARED'}
            </div>
            <div style={{ marginTop: 4, fontSize: 22, fontWeight: 900, color: '#f8fafc' }}>
              {isRace
                ? `${formatOrdinal(results.finalPosition)} / ${results.totalRacers}`
                : `${results.checkpointsCleared} / ${results.totalCheckpoints}`}
            </div>
          </div>

          <div
            style={{
              padding: 12,
              borderRadius: 12,
              background: 'rgba(15, 23, 42, 0.6)',
              border: '1px solid rgba(255,255,255,0.08)',
            }}
          >
            <div style={{ fontSize: 9.5, letterSpacing: '0.12em', color: '#94a3b8' }}>
              ELAPSED TIME
            </div>
            <div style={{ marginTop: 4, fontSize: 22, fontWeight: 900, color: '#f8fafc' }}>
              {formatRaceClock(results.elapsedSec)}
            </div>
            <div style={{ fontSize: 10, color: '#22d3ee', marginTop: 2 }}>
              PB: {results.bestTimeSec !== null ? formatRaceClock(results.bestTimeSec) : '--:--.--'}
            </div>
          </div>

          <div
            style={{
              padding: 12,
              borderRadius: 12,
              background: 'rgba(15, 23, 42, 0.6)',
              border: '1px solid rgba(255,255,255,0.08)',
            }}
          >
            <div style={{ fontSize: 9.5, letterSpacing: '0.12em', color: '#94a3b8' }}>
              TOP SPEED
            </div>
            <div style={{ marginTop: 4, fontSize: 18, fontWeight: 800, color: '#38bdf8' }}>
              {displayTopSpeed} {speedUnit === 'MPH' ? 'MPH' : 'KM/H'}
            </div>
          </div>

          <div
            style={{
              padding: 12,
              borderRadius: 12,
              background: 'rgba(15, 23, 42, 0.6)',
              border: '1px solid rgba(255,255,255,0.08)',
            }}
          >
            <div style={{ fontSize: 9.5, letterSpacing: '0.12em', color: '#94a3b8' }}>
              {isRace ? 'CLEAN OVERTAKES / DRIFT' : 'BEST DRIFT SCORE'}
            </div>
            <div style={{ marginTop: 4, fontSize: 18, fontWeight: 800, color: '#fbbf24' }}>
              {isRace
                ? `${results.cleanOvertakes} • ${results.bestDriftScore.toLocaleString()} PTS`
                : `${results.bestDriftScore.toLocaleString()} PTS`}
            </div>
          </div>
        </div>

        {/* One-Click Actions */}
        <div style={{ display: 'flex', gap: 8 }}>
          <button
            className="hud-pill active"
            onClick={onRestart}
            style={{ flex: 1.2, justifyContent: 'center', padding: '10px 14px', fontWeight: 800 }}
          >
            <RotateCcw size={14} /> Restart
          </button>
          <button
            className="hud-pill"
            onClick={onOpenModeSwitcher}
            style={{ flex: 1, justifyContent: 'center', padding: '10px 14px' }}
          >
            <SlidersHorizontal size={14} /> Switch Mode
          </button>
          <button
            className="hud-pill"
            onClick={onExitToFreeRoam}
            style={{ flex: 1, justifyContent: 'center', padding: '10px 14px' }}
          >
            <Compass size={14} /> Free Roam
          </button>
        </div>
      </div>
    </div>
  );
};
