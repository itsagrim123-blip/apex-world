import React, { useEffect, useRef, useState } from 'react';
import { Flag, Ghost, Timer, Trophy, Zap } from 'lucide-react';
import type { ModeStateSnapshot, SpeedUnit } from '../../types/sim';
import { formatGapSec, formatOrdinal, formatRaceClock } from './raceFormatters';

export interface RaceHudOverlayProps {
  modeState: ModeStateSnapshot;
  cleanOvertakes?: number;
  speedUnit?: SpeedUnit;
  garageOpen?: boolean;
  onOpenModeSwitcher?: () => void;
}

export const RaceHudOverlay: React.FC<RaceHudOverlayProps> = ({
  modeState,
  cleanOvertakes,
  speedUnit = 'KMH',
  garageOpen = false,
  onOpenModeSwitcher,
}) => {
  const [trapFlashVisible, setTrapFlashVisible] = useState(false);
  const [derivedOvertakes, setDerivedOvertakes] = useState(0);
  const prevCheckpointsRef = useRef<number>(modeState.checkpointsCleared);
  const rivalWasAheadRef = useRef<Map<number, boolean>>(new Map());

  // Fallback overtake tracker when caller only passes ModeStateSnapshot
  useEffect(() => {
    if (modeState.mode !== 'race' || modeState.status === 'countdown') {
      rivalWasAheadRef.current.clear();
      for (const r of modeState.rivals) {
        rivalWasAheadRef.current.set(r.id, r.gapSeconds >= 0);
      }
      setDerivedOvertakes(0);
      return;
    }
    if (modeState.status !== 'racing') return;

    let added = 0;
    for (const r of modeState.rivals) {
      const prevAhead = rivalWasAheadRef.current.get(r.id);
      if (prevAhead === undefined) {
        rivalWasAheadRef.current.set(r.id, r.gapSeconds >= 0);
      } else if (prevAhead && r.gapSeconds < -0.08) {
        rivalWasAheadRef.current.set(r.id, false);
        added += 1;
      } else if (!prevAhead && r.gapSeconds > 0.16) {
        rivalWasAheadRef.current.set(r.id, true);
      }
    }
    if (added > 0) {
      setDerivedOvertakes((prev) => prev + added);
    }
  }, [modeState.mode, modeState.status, modeState.rivals]);

  const overtakesCount =
    cleanOvertakes ?? modeState.resultsSummary?.cleanOvertakes ?? derivedOvertakes;

  // Trigger a crisp 2.6s speed-trap flash whenever a Time Attack checkpoint is cleared
  useEffect(() => {
    if (
      modeState.mode === 'time_attack' &&
      modeState.checkpointsCleared > prevCheckpointsRef.current &&
      modeState.lastSpeedTrapKmh !== null
    ) {
      setTrapFlashVisible(true);
      const timer = window.setTimeout(() => setTrapFlashVisible(false), 2600);
      prevCheckpointsRef.current = modeState.checkpointsCleared;
      return () => window.clearTimeout(timer);
    }
    prevCheckpointsRef.current = modeState.checkpointsCleared;
  }, [modeState.mode, modeState.checkpointsCleared, modeState.lastSpeedTrapKmh]);

  // Countdown digit & brief GO! display
  const showCountdownDigit = modeState.mode !== 'freeroam' && modeState.status === 'countdown';
  const showGoBanner =
    modeState.mode !== 'freeroam' &&
    modeState.status === 'racing' &&
    modeState.elapsedSec >= 0 &&
    modeState.elapsedSec < 0.9;
  const countdownDigit = Math.max(1, Math.min(3, Math.ceil(modeState.countdownSec)));

  const displayTrapSpeed =
    modeState.lastSpeedTrapKmh !== null
      ? Math.round(
          speedUnit === 'MPH' ? modeState.lastSpeedTrapKmh * 0.621371 : modeState.lastSpeedTrapKmh
        )
      : null;

  const isLowClock = modeState.timeRemainingSec < 6.0;
  const isAmberClock = modeState.timeRemainingSec < 11.0 && !isLowClock;

  // Build ordered race standings (player + 4 rivals)
  const orderedStandings =
    modeState.mode === 'race'
      ? [
          {
            key: 'player',
            rank: modeState.position,
            name: 'YOU',
            color: '#ff5733',
            gapSec: modeState.gapToLeaderSec,
            isPlayer: true,
          },
          ...modeState.rivals.map((r) => ({
            key: `rival-${r.id}`,
            rank: r.rank,
            name: r.name,
            color: r.color,
            gapSec: r.gapSeconds,
            isPlayer: false,
          })),
        ].sort((a, b) => a.rank - b.rank)
      : [];

  return (
    <div
      style={{
        position: 'fixed',
        inset: 0,
        pointerEvents: 'none',
        zIndex: 15,
      }}
    >
      {/* Optional compact Mode Badge / Switcher Trigger tucked cleanly under Top-Left controls */}
      {onOpenModeSwitcher && (
        <div
          style={{
            position: 'absolute',
            top: 124,
            left: 20,
            pointerEvents: 'auto',
          }}
        >
          <button
            className={`hud-pill ${modeState.mode !== 'freeroam' ? 'active' : ''}`}
            onClick={onOpenModeSwitcher}
            title="Switch Game Mode (M)"
          >
            {modeState.mode === 'race' ? (
              <Flag size={12} />
            ) : modeState.mode === 'time_attack' ? (
              <Timer size={12} />
            ) : (
              <Zap size={12} />
            )}
            <span>
              {modeState.mode === 'race'
                ? 'RIVAL RACE'
                : modeState.mode === 'time_attack'
                  ? 'TIME ATTACK'
                  : 'FREE ROAM'}{' '}
              [M]
            </span>
          </button>
        </div>
      )}

      {/* RIVAL STREET RACE TOP BAR (compact single line cleanly seated under Score pill) */}
      {modeState.mode === 'race' && (
        <div
          style={{
            position: 'absolute',
            top: 76,
            left: '50%',
            transform: 'translateX(-50%)',
            display: 'flex',
            flexDirection: 'column',
            alignItems: 'center',
            gap: 6,
          }}
        >
          <div
            className="glass-panel tabular"
            style={{
              borderRadius: 12,
              padding: '6px 12px',
              display: 'flex',
              alignItems: 'center',
              gap: 10,
              borderColor: 'rgba(255, 87, 51, 0.35)',
              whiteSpace: 'nowrap',
            }}
          >
            {/* Position */}
            <div style={{ display: 'flex', alignItems: 'baseline', gap: 3 }}>
              <span
                style={{
                  fontSize: 18,
                  fontWeight: 900,
                  color: modeState.position === 1 ? '#fbbf24' : '#f8fafc',
                }}
              >
                {formatOrdinal(modeState.position)}
              </span>
              <span style={{ fontSize: 10, color: '#94a3b8', fontWeight: 700 }}>
                / {modeState.totalRacers}
              </span>
            </div>

            <div style={{ width: 1, height: 22, background: 'rgba(255,255,255,0.14)' }} />

            {/* Race Progress Bar */}
            <div style={{ minWidth: 96 }}>
              <div
                style={{
                  display: 'flex',
                  justifyContent: 'space-between',
                  fontSize: 9,
                  fontWeight: 700,
                  letterSpacing: '0.07em',
                  color: '#cbd5e1',
                  marginBottom: 3,
                }}
              >
                <span>RACE</span>
                <span>{Math.round(modeState.raceProgressPct)}%</span>
              </div>
              <div
                style={{
                  height: 4,
                  borderRadius: 999,
                  background: 'rgba(255,255,255,0.12)',
                  overflow: 'hidden',
                }}
              >
                <div
                  style={{
                    width: `${Math.min(100, Math.max(0, modeState.raceProgressPct))}%`,
                    height: '100%',
                    background: 'linear-gradient(90deg, #ff5733, #fbbf24)',
                    transition: 'width 0.1s linear',
                  }}
                />
              </div>
            </div>

            <div style={{ width: 1, height: 22, background: 'rgba(255,255,255,0.14)' }} />

            {/* Gap to Leader */}
            <div style={{ textAlign: 'center' }}>
              <div style={{ fontSize: 8, letterSpacing: '0.08em', color: '#94a3b8' }}>
                {modeState.position === 1 ? 'STATUS' : 'LEADER'}
              </div>
              <div
                style={{
                  fontSize: 12,
                  fontWeight: 800,
                  color: modeState.position === 1 ? '#10b981' : '#f87171',
                }}
              >
                {modeState.position === 1 ? 'P1 LEAD' : `+${modeState.gapToLeaderSec.toFixed(2)}s`}
              </div>
            </div>

            <div style={{ width: 1, height: 22, background: 'rgba(255,255,255,0.14)' }} />

            {/* Clean Overtakes & Rubber-band pill */}
            <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
              <div style={{ textAlign: 'center' }}>
                <div style={{ fontSize: 8, letterSpacing: '0.08em', color: '#94a3b8' }}>PASSES</div>
                <div style={{ fontSize: 12, fontWeight: 800, color: '#22d3ee' }}>
                  {overtakesCount}
                </div>
              </div>
              <span
                style={{
                  fontSize: 8.5,
                  fontWeight: 800,
                  letterSpacing: '0.08em',
                  padding: '2px 7px',
                  borderRadius: 999,
                  background: modeState.rubberBanding
                    ? 'rgba(16, 185, 129, 0.2)'
                    : 'rgba(148, 163, 184, 0.14)',
                  border: `1px solid ${
                    modeState.rubberBanding ? 'rgba(16,185,129,0.55)' : 'rgba(148,163,184,0.3)'
                  }`,
                  color: modeState.rubberBanding ? '#6ee7b7' : '#cbd5e1',
                }}
              >
                {modeState.rubberBanding ? 'RB ON' : 'PURE'}
              </span>
            </div>
          </div>
        </div>
      )}

      {/* LIVE STANDINGS TOWER (left edge directly below Brand card, non-overlapping) */}
      {modeState.mode === 'race' && !garageOpen && orderedStandings.length > 0 && (
        <div
          className="glass-panel tabular"
          style={{
            position: 'absolute',
            top: 98,
            left: 20,
            borderRadius: 12,
            padding: '8px 10px',
            width: 196,
            display: 'flex',
            flexDirection: 'column',
            gap: 4,
          }}
        >
          <div
            style={{
              fontSize: 9,
              fontWeight: 800,
              letterSpacing: '0.12em',
              color: '#94a3b8',
              display: 'flex',
              alignItems: 'center',
              gap: 5,
              marginBottom: 2,
            }}
          >
            <Trophy size={10} color="#fbbf24" /> LIVE STANDINGS
          </div>
          {orderedStandings.map((row) => (
            <div
              key={row.key}
              style={{
                display: 'flex',
                alignItems: 'center',
                justifyContent: 'space-between',
                fontSize: 11,
                fontWeight: row.isPlayer ? 800 : 600,
                padding: '3px 6px',
                borderRadius: 6,
                background: row.isPlayer ? 'rgba(255, 87, 51, 0.22)' : 'transparent',
                color: row.isPlayer ? '#ffffff' : '#cbd5e1',
              }}
            >
              <div style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
                <span style={{ width: 14, color: row.rank === 1 ? '#fbbf24' : '#94a3b8' }}>
                  {row.rank}
                </span>
                <span
                  style={{
                    width: 7,
                    height: 7,
                    borderRadius: '50%',
                    background: row.color,
                    boxShadow: `0 0 6px ${row.color}`,
                  }}
                />
                <span>{row.name}</span>
              </div>
              <span style={{ fontSize: 10, color: row.isPlayer ? '#fde68a' : '#94a3b8' }}>
                {row.isPlayer
                  ? formatRaceClock(modeState.elapsedSec)
                  : formatGapSec(-row.gapSec)}
              </span>
            </div>
          ))}
        </div>
      )}

      {/* TIME ATTACK TOP BAR */}
      {modeState.mode === 'time_attack' && (
        <div
          style={{
            position: 'absolute',
            top: 76,
            left: '50%',
            transform: 'translateX(-50%)',
            display: 'flex',
            flexDirection: 'column',
            alignItems: 'center',
            gap: 6,
          }}
        >
          <div
            className="glass-panel tabular"
            style={{
              borderRadius: 12,
              padding: '6px 12px',
              display: 'flex',
              alignItems: 'center',
              gap: 11,
              whiteSpace: 'nowrap',
              borderColor: isLowClock
                ? 'rgba(239, 68, 68, 0.78)'
                : isAmberClock
                  ? 'rgba(245, 158, 11, 0.65)'
                  : 'rgba(34, 211, 238, 0.42)',
            }}
          >
            {/* Remaining Sector Countdown Clock */}
            <div style={{ textAlign: 'center', minWidth: 66 }}>
              <div style={{ fontSize: 8, letterSpacing: '0.1em', color: '#94a3b8' }}>
                TIME LEFT
              </div>
              <div
                className={isLowClock ? 'animate-pulse-glow' : ''}
                style={{
                  fontSize: 18,
                  fontWeight: 900,
                  color: isLowClock ? '#ef4444' : isAmberClock ? '#f59e0b' : '#f8fafc',
                }}
              >
                {modeState.timeRemainingSec.toFixed(1)}s
              </div>
            </div>

            <div style={{ width: 1, height: 22, background: 'rgba(255,255,255,0.14)' }} />

            {/* Checkpoint Progress */}
            <div style={{ display: 'flex', flexDirection: 'column', alignItems: 'center', gap: 3 }}>
              <div style={{ fontSize: 10, fontWeight: 800, letterSpacing: '0.07em' }}>
                GATE {modeState.checkpointsCleared} / {modeState.totalCheckpoints}
              </div>
              <div style={{ display: 'flex', gap: 4 }}>
                {Array.from({ length: modeState.totalCheckpoints }).map((_, idx) => {
                  const cleared = idx < modeState.checkpointsCleared;
                  const active = idx === modeState.checkpointsCleared;
                  return (
                    <span
                      key={idx}
                      style={{
                        width: 14,
                        height: 4,
                        borderRadius: 999,
                        background: cleared
                          ? '#10b981'
                          : active
                            ? '#22d3ee'
                            : 'rgba(255,255,255,0.16)',
                        boxShadow: active ? '0 0 8px #22d3ee' : 'none',
                      }}
                    />
                  );
                })}
              </div>
            </div>

            <div style={{ width: 1, height: 22, background: 'rgba(255,255,255,0.14)' }} />

            {/* Run Elapsed */}
            <div style={{ textAlign: 'center' }}>
              <div style={{ fontSize: 8, letterSpacing: '0.1em', color: '#94a3b8' }}>
                ELAPSED
              </div>
              <div style={{ fontSize: 12.5, fontWeight: 700, color: '#e2e8f0' }}>
                {formatRaceClock(modeState.elapsedSec)}
              </div>
            </div>

            <div style={{ width: 1, height: 22, background: 'rgba(255,255,255,0.14)' }} />

            {/* PB Ghost Delta Badge */}
            <div
              style={{
                display: 'flex',
                alignItems: 'center',
                gap: 6,
                padding: '4px 10px',
                borderRadius: 999,
                background:
                  modeState.ghostActive && modeState.ghostDeltaSec !== null
                    ? modeState.ghostDeltaSec <= 0
                      ? 'rgba(16, 185, 129, 0.2)'
                      : 'rgba(239, 68, 68, 0.2)'
                    : 'rgba(255,255,255,0.06)',
                border: `1px solid ${
                  modeState.ghostActive && modeState.ghostDeltaSec !== null
                    ? modeState.ghostDeltaSec <= 0
                      ? 'rgba(16, 185, 129, 0.6)'
                      : 'rgba(239, 68, 68, 0.55)'
                    : 'rgba(255,255,255,0.12)'
                }`,
              }}
            >
              <Ghost size={13} color="#22d3ee" />
              <span
                style={{
                  fontSize: 12,
                  fontWeight: 800,
                  color:
                    modeState.ghostActive && modeState.ghostDeltaSec !== null
                      ? modeState.ghostDeltaSec <= 0
                        ? '#6ee7b7'
                        : '#fca5a5'
                      : '#94a3b8',
                }}
              >
                {!modeState.ghostEnabled
                  ? 'GHOST OFF'
                  : modeState.ghostActive && modeState.ghostDeltaSec !== null
                    ? `${modeState.ghostDeltaSec <= 0 ? '-' : '+'}${Math.abs(
                        modeState.ghostDeltaSec
                      ).toFixed(2)}s`
                    : modeState.ghostActive
                      ? 'PB READY'
                      : 'NO PB'}
              </span>
            </div>
          </div>

          {/* Speed Trap Flash Callout */}
          {trapFlashVisible && displayTrapSpeed !== null && (
            <div
              className="glass-panel tabular"
              style={{
                borderRadius: 999,
                padding: '5px 16px',
                borderColor: 'rgba(16, 185, 129, 0.78)',
                background: 'rgba(6, 78, 59, 0.78)',
                color: '#ecfdf5',
                fontSize: 12,
                fontWeight: 800,
                letterSpacing: '0.1em',
                boxShadow: '0 8px 24px rgba(16,185,129,0.35)',
              }}
            >
              CHECKPOINT CLEARED • SPEED TRAP {displayTrapSpeed}{' '}
              {speedUnit === 'MPH' ? 'MPH' : 'KM/H'} • +16s
            </div>
          )}
        </div>
      )}

      {/* BIG CENTER 3-2-1-GO COUNTDOWN PULSE */}
      {(showCountdownDigit || showGoBanner) && (
        <div
          style={{
            position: 'absolute',
            top: '30%',
            left: '50%',
            transform: 'translate(-50%, -50%)',
            display: 'flex',
            flexDirection: 'column',
            alignItems: 'center',
            gap: 8,
          }}
        >
          <div
            className="tabular animate-pulse-glow"
            style={{
              fontSize: showGoBanner ? 74 : 92,
              fontWeight: 900,
              letterSpacing: showGoBanner ? '0.14em' : '0.02em',
              lineHeight: 1,
              color: showGoBanner
                ? '#10b981'
                : countdownDigit === 1
                  ? '#ff5733'
                  : countdownDigit === 2
                    ? '#fbbf24'
                    : '#f8fafc',
              textShadow: showGoBanner
                ? '0 0 42px rgba(16, 185, 129, 0.85), 0 6px 18px rgba(0,0,0,0.8)'
                : '0 0 36px rgba(255, 87, 51, 0.65), 0 6px 20px rgba(0,0,0,0.85)',
            }}
          >
            {showGoBanner ? 'GO!' : countdownDigit}
          </div>
          {showCountdownDigit && (
            <div
              className="glass-panel"
              style={{
                borderRadius: 999,
                padding: '4px 14px',
                fontSize: 11,
                fontWeight: 800,
                letterSpacing: '0.16em',
                color: '#e2e8f0',
              }}
            >
              HOLD LAUNCH • READY ON GRID
            </div>
          )}
        </div>
      )}
    </div>
  );
};
