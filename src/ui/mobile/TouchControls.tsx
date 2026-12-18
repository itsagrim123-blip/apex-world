import React, { useCallback, useEffect, useRef, useState } from 'react';
import { ChevronLeft, ChevronRight, Crosshair, Flame, RotateCcw } from 'lucide-react';
import type { ControlInputs } from '../../physics/CannonPhysicsContract';
import type { GyroController, GyroPermissionState } from './GyroController';

export type SteerMode = 'buttons' | 'slider' | 'gyro';

export interface TouchControlsProps {
  steerMode: SteerMode;
  nitrousPct: number;
  nitrousActive: boolean;
  hapticsEnabled: boolean;
  gyroController: GyroController;
  gyroPermission: GyroPermissionState;
  onRequestGyroPermission: () => void;
  onSwitchSteerMode: (mode: SteerMode) => void;
  onControlsChange: (inputs: Partial<ControlInputs> | null) => void;
}

export function triggerHaptic(enabled: boolean, durationMs = 12): void {
  if (!enabled || typeof navigator === 'undefined') return;
  try {
    navigator.vibrate?.(durationMs);
  } catch {
    // Ignore vibration errors on unsupported browsers
  }
}

function clamp(v: number, min: number, max: number): number {
  return Math.max(min, Math.min(max, v));
}

function computeThrottleFromClientY(clientY: number, el: HTMLElement): number {
  const rect = el.getBoundingClientRect();
  const height = Math.max(1, rect.height);
  const relY = clamp((clientY - rect.top) / height, 0, 1);
  // Upper half outputs 100% (1.0), bottom half outputs 55% (0.55) with a smooth transition band at split
  if (relY <= 0.44) return 1.0;
  if (relY >= 0.56) return 0.55;
  const t = (relY - 0.44) / 0.12;
  const smooth = t * t * (3 - 2 * t);
  return 1.0 - smooth * 0.45;
}

const STEER_RAMP_UP_SEC = 0.18;
const STEER_RETURN_SEC = 0.075;
const STEER_COUNTER_SEC = 0.09;

const TouchControlsImpl: React.FC<TouchControlsProps> = ({
  steerMode,
  nitrousPct,
  nitrousActive,
  hapticsEnabled,
  gyroController,
  gyroPermission,
  onRequestGyroPermission,
  onSwitchSteerMode,
  onControlsChange,
}) => {
  // Multi-touch pointer maps (strict e.pointerId isolation)
  const steerDualPointersRef = useRef<Map<number, -1 | 1>>(new Map());
  const sliderPointerIdRef = useRef<number | null>(null);
  const throttlePointersRef = useRef<Map<number, number>>(new Map());
  const brakePointersRef = useRef<Set<number>>(new Set());
  const handbrakePointersRef = useRef<Set<number>>(new Set());
  const nitrousPointersRef = useRef<Set<number>>(new Set());

  // Live analog control state refs (read at 60fps in rAF loop)
  const progressiveSteerRef = useRef(0);
  const sliderSteerRef = useRef(0);
  const throttleValueRef = useRef(0);
  const brakeActiveRef = useRef(false);
  const handbrakeActiveRef = useRef(false);
  const nitrousPressedRef = useRef(false);

  // Refs for latest callback/props without restarting rAF loop
  const steerModeRef = useRef<SteerMode>(steerMode);
  steerModeRef.current = steerMode;
  const onControlsChangeRef = useRef(onControlsChange);
  onControlsChangeRef.current = onControlsChange;

  // Direct DOM refs for 60fps zero-rerender visual meters
  const dualMeterFillRef = useRef<HTMLDivElement | null>(null);
  const gyroThumbRef = useRef<HTMLDivElement | null>(null);
  const gyroDegLabelRef = useRef<HTMLSpanElement | null>(null);

  // React UI state for pressed button visuals / labels
  const [dualPressed, setDualPressed] = useState<{ left: boolean; right: boolean }>({
    left: false,
    right: false,
  });
  const [sliderVisual, setSliderVisual] = useState(0);
  const [sliderDragging, setSliderDragging] = useState(false);
  const [throttleVisual, setThrottleVisual] = useState(0);
  const [brakePressed, setBrakePressed] = useState(false);
  const [handbrakePressed, setHandbrakePressed] = useState(false);
  const [nitrousPressed, setNitrousPressed] = useState(false);
  const [gyroHasReading, setGyroHasReading] = useState(() => gyroController.getReadout().hasReading);

  const lastEmittedRef = useRef<ControlInputs>({
    throttle: 0,
    brake: 0,
    steer: 0,
    handbrake: false,
    nitrous: false,
  });

  const emitIfChanged = useCallback((nextSteer: number) => {
    const next: ControlInputs = {
      throttle: throttleValueRef.current,
      brake: brakeActiveRef.current ? 1 : 0,
      steer: nextSteer,
      handbrake: handbrakeActiveRef.current,
      nitrous: nitrousPressedRef.current,
    };
    const prev = lastEmittedRef.current;
    if (
      Math.abs(next.throttle - prev.throttle) > 0.002 ||
      Math.abs(next.brake - prev.brake) > 0.002 ||
      Math.abs(next.steer - prev.steer) > 0.002 ||
      next.handbrake !== prev.handbrake ||
      next.nitrous !== prev.nitrous
    ) {
      lastEmittedRef.current = next;
      onControlsChangeRef.current(next);
    }
  }, []);

  const clearAllPointers = useCallback(() => {
    steerDualPointersRef.current.clear();
    sliderPointerIdRef.current = null;
    throttlePointersRef.current.clear();
    brakePointersRef.current.clear();
    handbrakePointersRef.current.clear();
    nitrousPointersRef.current.clear();

    progressiveSteerRef.current = 0;
    sliderSteerRef.current = 0;
    throttleValueRef.current = 0;
    brakeActiveRef.current = false;
    handbrakeActiveRef.current = false;
    nitrousPressedRef.current = false;

    setDualPressed({ left: false, right: false });
    setSliderVisual(0);
    setSliderDragging(false);
    setThrottleVisual(0);
    setBrakePressed(false);
    setHandbrakePressed(false);
    setNitrousPressed(false);

    emitIfChanged(0);
  }, [emitIfChanged]);

  // Clear steering pointers on steering mode swap and manage Gyro lifecycle
  useEffect(() => {
    steerDualPointersRef.current.clear();
    sliderPointerIdRef.current = null;
    progressiveSteerRef.current = 0;
    sliderSteerRef.current = 0;
    setDualPressed({ left: false, right: false });
    setSliderVisual(0);
    setSliderDragging(false);

    if (steerMode === 'gyro') {
      gyroController.start();
      setGyroHasReading(gyroController.getReadout().hasReading);
      const unsub = gyroController.subscribe(() => {
        setGyroHasReading(gyroController.getReadout().hasReading);
      });
      return () => {
        unsub();
        gyroController.stop();
      };
    } else {
      gyroController.stop();
    }
  }, [steerMode, gyroController, gyroPermission]);

  // Safety release if page blurs or enters background
  useEffect(() => {
    const handleVisibility = () => {
      if (document.hidden) clearAllPointers();
    };
    window.addEventListener('blur', clearAllPointers);
    document.addEventListener('visibilitychange', handleVisibility);
    return () => {
      window.removeEventListener('blur', clearAllPointers);
      document.removeEventListener('visibilitychange', handleVisibility);
    };
  }, [clearAllPointers]);

  // 60fps steering curve + gyro low-pass sampling loop
  useEffect(() => {
    let rafId = 0;
    let lastTime = performance.now();

    const tick = (now: number) => {
      const dt = clamp((now - lastTime) * 0.001, 0.001, 0.05);
      lastTime = now;

      const mode = steerModeRef.current;
      let outputSteer = 0;

      if (mode === 'buttons') {
        let hasLeft = false;
        let hasRight = false;
        for (const dir of steerDualPointersRef.current.values()) {
          if (dir < 0) hasLeft = true;
          else if (dir > 0) hasRight = true;
        }
        const target = (hasRight ? 1 : 0) - (hasLeft ? 1 : 0);
        let linear = progressiveSteerRef.current;

        if (target !== 0) {
          const isCounter = linear !== 0 && Math.sign(target) !== Math.sign(linear);
          const rate = 1 / (isCounter ? STEER_COUNTER_SEC : STEER_RAMP_UP_SEC);
          const step = rate * dt;
          if (target > linear) linear = Math.min(target, linear + step);
          else linear = Math.max(target, linear - step);
        } else if (linear !== 0) {
          const step = (1 / STEER_RETURN_SEC) * dt;
          if (Math.abs(linear) <= step) linear = 0;
          else linear -= Math.sign(linear) * step;
        }

        progressiveSteerRef.current = linear;
        const absVal = Math.abs(linear);
        outputSteer = Math.sign(linear) * (0.65 * absVal + 0.35 * absVal * absVal * absVal);

        if (dualMeterFillRef.current) {
          const pct = Math.abs(outputSteer) * 50;
          if (outputSteer < -0.002) {
            dualMeterFillRef.current.style.left = `${50 - pct}%`;
            dualMeterFillRef.current.style.width = `${pct}%`;
          } else if (outputSteer > 0.002) {
            dualMeterFillRef.current.style.left = '50%';
            dualMeterFillRef.current.style.width = `${pct}%`;
          } else {
            dualMeterFillRef.current.style.left = '50%';
            dualMeterFillRef.current.style.width = '0%';
          }
        }
      } else if (mode === 'slider') {
        outputSteer = sliderSteerRef.current;
      } else {
        outputSteer = gyroController.sample(dt);
        const readout = gyroController.getReadout();

        if (gyroThumbRef.current) {
          const leftPct = 50 + outputSteer * 46;
          gyroThumbRef.current.style.left = `${clamp(leftPct, 4, 96)}%`;
        }
        if (gyroDegLabelRef.current) {
          if (!readout.hasReading) {
            gyroDegLabelRef.current.textContent = 'WAIT';
          } else if (Math.abs(readout.rawDeltaDeg) <= 4) {
            gyroDegLabelRef.current.textContent = 'CENTER';
          } else {
            const rounded = Math.round(readout.rawDeltaDeg);
            gyroDegLabelRef.current.textContent = `${rounded > 0 ? '+' : ''}${rounded}°`;
          }
        }
      }

      emitIfChanged(outputSteer);
      rafId = window.requestAnimationFrame(tick);
    };

    rafId = window.requestAnimationFrame(tick);
    return () => {
      window.cancelAnimationFrame(rafId);
    };
  }, [gyroController, emitIfChanged]);

  // ----------------------------------------------------------------
  // Dual-Thumb Progressive Steer Handlers
  // ----------------------------------------------------------------
  const syncDualVisual = () => {
    let left = false;
    let right = false;
    for (const dir of steerDualPointersRef.current.values()) {
      if (dir < 0) left = true;
      else if (dir > 0) right = true;
    }
    setDualPressed({ left, right });
  };

  const resolveDualDir = (clientX: number, el: HTMLElement): -1 | 1 => {
    const rect = el.getBoundingClientRect();
    return clientX < rect.left + rect.width * 0.5 ? -1 : 1;
  };

  const handleDualPointerDown = (e: React.PointerEvent<HTMLDivElement>) => {
    e.preventDefault();
    try {
      e.currentTarget.setPointerCapture(e.pointerId);
    } catch {
      // ignore if unsupported
    }
    const dir = resolveDualDir(e.clientX, e.currentTarget);
    steerDualPointersRef.current.set(e.pointerId, dir);
    syncDualVisual();
  };

  const handleDualPointerMove = (e: React.PointerEvent<HTMLDivElement>) => {
    if (!steerDualPointersRef.current.has(e.pointerId)) return;
    const dir = resolveDualDir(e.clientX, e.currentTarget);
    if (steerDualPointersRef.current.get(e.pointerId) !== dir) {
      steerDualPointersRef.current.set(e.pointerId, dir);
      syncDualVisual();
    }
  };

  const handleDualPointerEnd = (e: React.PointerEvent<HTMLDivElement>) => {
    if (steerDualPointersRef.current.delete(e.pointerId)) {
      syncDualVisual();
    }
  };

  // ----------------------------------------------------------------
  // Virtual Analog Slider Handlers
  // ----------------------------------------------------------------
  const updateSliderFromPointer = (clientX: number, el: HTMLElement) => {
    const rect = el.getBoundingClientRect();
    const usableHalf = Math.max(24, (rect.width - 54) * 0.5);
    const centerX = rect.left + rect.width * 0.5;
    const raw = clamp((clientX - centerX) / usableHalf, -1, 1);
    const val = Math.abs(raw) < 0.03 ? 0 : raw;
    sliderSteerRef.current = val;
    setSliderVisual(val);
    emitIfChanged(val);
  };

  const handleSliderDown = (e: React.PointerEvent<HTMLDivElement>) => {
    e.preventDefault();
    try {
      e.currentTarget.setPointerCapture(e.pointerId);
    } catch {
      // ignore
    }
    sliderPointerIdRef.current = e.pointerId;
    setSliderDragging(true);
    updateSliderFromPointer(e.clientX, e.currentTarget);
  };

  const handleSliderMove = (e: React.PointerEvent<HTMLDivElement>) => {
    if (sliderPointerIdRef.current !== e.pointerId) return;
    updateSliderFromPointer(e.clientX, e.currentTarget);
  };

  const handleSliderEnd = (e: React.PointerEvent<HTMLDivElement>) => {
    if (sliderPointerIdRef.current !== e.pointerId) return;
    sliderPointerIdRef.current = null;
    sliderSteerRef.current = 0;
    setSliderDragging(false);
    setSliderVisual(0);
    emitIfChanged(0);
  };

  // ----------------------------------------------------------------
  // Variable Throttle Pedal (Upper 100% / Bottom 55%)
  // ----------------------------------------------------------------
  const syncThrottleState = () => {
    let maxVal = 0;
    for (const v of throttlePointersRef.current.values()) {
      if (v > maxVal) maxVal = v;
    }
    throttleValueRef.current = maxVal;
    setThrottleVisual(maxVal);
    emitIfChanged(lastEmittedRef.current.steer);
  };

  const handleThrottleDown = (e: React.PointerEvent<HTMLDivElement>) => {
    e.preventDefault();
    try {
      e.currentTarget.setPointerCapture(e.pointerId);
    } catch {
      // ignore
    }
    throttlePointersRef.current.set(
      e.pointerId,
      computeThrottleFromClientY(e.clientY, e.currentTarget)
    );
    syncThrottleState();
  };

  const handleThrottleMove = (e: React.PointerEvent<HTMLDivElement>) => {
    if (!throttlePointersRef.current.has(e.pointerId)) return;
    throttlePointersRef.current.set(
      e.pointerId,
      computeThrottleFromClientY(e.clientY, e.currentTarget)
    );
    syncThrottleState();
  };

  const handleThrottleEnd = (e: React.PointerEvent<HTMLDivElement>) => {
    if (throttlePointersRef.current.delete(e.pointerId)) {
      syncThrottleState();
    }
  };

  // ----------------------------------------------------------------
  // Brake / Drift / N2O Multi-Touch Handlers
  // ----------------------------------------------------------------
  const handleBrakeDown = (e: React.PointerEvent<HTMLDivElement>) => {
    e.preventDefault();
    try {
      e.currentTarget.setPointerCapture(e.pointerId);
    } catch {
      // ignore
    }
    brakePointersRef.current.add(e.pointerId);
    brakeActiveRef.current = true;
    setBrakePressed(true);
    emitIfChanged(lastEmittedRef.current.steer);
  };

  const handleBrakeEnd = (e: React.PointerEvent<HTMLDivElement>) => {
    if (brakePointersRef.current.delete(e.pointerId)) {
      const next = brakePointersRef.current.size > 0;
      brakeActiveRef.current = next;
      setBrakePressed(next);
      emitIfChanged(lastEmittedRef.current.steer);
    }
  };

  const handleHandbrakeDown = (e: React.PointerEvent<HTMLButtonElement>) => {
    e.preventDefault();
    try {
      e.currentTarget.setPointerCapture(e.pointerId);
    } catch {
      // ignore
    }
    const wasEmpty = handbrakePointersRef.current.size === 0;
    handbrakePointersRef.current.add(e.pointerId);
    handbrakeActiveRef.current = true;
    setHandbrakePressed(true);
    if (wasEmpty) triggerHaptic(hapticsEnabled, 12);
    emitIfChanged(lastEmittedRef.current.steer);
  };

  const handleHandbrakeEnd = (e: React.PointerEvent<HTMLButtonElement>) => {
    if (handbrakePointersRef.current.delete(e.pointerId)) {
      const next = handbrakePointersRef.current.size > 0;
      handbrakeActiveRef.current = next;
      setHandbrakePressed(next);
      emitIfChanged(lastEmittedRef.current.steer);
    }
  };

  const handleNitrousDown = (e: React.PointerEvent<HTMLButtonElement>) => {
    e.preventDefault();
    try {
      e.currentTarget.setPointerCapture(e.pointerId);
    } catch {
      // ignore
    }
    const wasEmpty = nitrousPointersRef.current.size === 0;
    nitrousPointersRef.current.add(e.pointerId);
    nitrousPressedRef.current = true;
    setNitrousPressed(true);
    if (wasEmpty) triggerHaptic(hapticsEnabled, 14);
    emitIfChanged(lastEmittedRef.current.steer);
  };

  const handleNitrousEnd = (e: React.PointerEvent<HTMLButtonElement>) => {
    if (nitrousPointersRef.current.delete(e.pointerId)) {
      const next = nitrousPointersRef.current.size > 0;
      nitrousPressedRef.current = next;
      setNitrousPressed(next);
      emitIfChanged(lastEmittedRef.current.steer);
    }
  };

  // N2O radial ring math
  const clampedNitrous = clamp(nitrousPct, 0, 100);
  const n2oRadius = 26;
  const n2oCirc = 2 * Math.PI * n2oRadius;
  const n2oOffset = n2oCirc * (1 - clampedNitrous / 100);
  const isN2oEngaged = nitrousActive || nitrousPressed;

  // Slider puck horizontal offset percentage
  const sliderPct = 50 + sliderVisual * 36;
  const sliderBarLeft = sliderVisual >= 0 ? 50 : 50 + sliderVisual * 36;
  const sliderBarWidth = Math.abs(sliderVisual) * 36;

  // Throttle fill percentage & label
  const throttlePct = Math.round(throttleVisual * 100);
  const throttleHot = throttleVisual > 0.78;

  return (
    <div className="apex-touch-layer" aria-label="Touch driving controls">
      {/* LEFT THUMB STEERING CLUSTER */}
      <div className="apex-left-cluster">
        {steerMode === 'buttons' && (
          <div className="apex-steer-dual-wrap">
            <div className="apex-steer-meter" aria-hidden="true">
              <div className="apex-steer-meter-center" />
              <div
                ref={dualMeterFillRef}
                className="apex-steer-meter-fill"
                style={{ left: '50%', width: '0%' }}
              />
            </div>
            <div
              className="apex-steer-dual"
              role="group"
              aria-label="Steering pads"
              onPointerDown={handleDualPointerDown}
              onPointerMove={handleDualPointerMove}
              onPointerUp={handleDualPointerEnd}
              onPointerCancel={handleDualPointerEnd}
              onLostPointerCapture={handleDualPointerEnd}
              onContextMenu={(e) => e.preventDefault()}
            >
              <div
                className={`apex-carbon-glass apex-steer-pad ${dualPressed.left ? 'is-pressed' : ''}`}
              >
                <ChevronLeft size={28} strokeWidth={2.75} />
                <span className="apex-steer-pad-tag">LEFT</span>
              </div>
              <div
                className={`apex-carbon-glass apex-steer-pad ${dualPressed.right ? 'is-pressed' : ''}`}
              >
                <ChevronRight size={28} strokeWidth={2.75} />
                <span className="apex-steer-pad-tag">RIGHT</span>
              </div>
            </div>
          </div>
        )}

        {steerMode === 'slider' && (
          <div className="apex-slider-zone">
            <div
              className="apex-carbon-glass apex-slider-track"
              role="slider"
              aria-label="Analog steering slider"
              aria-valuemin={-100}
              aria-valuemax={100}
              aria-valuenow={Math.round(sliderVisual * 100)}
              onPointerDown={handleSliderDown}
              onPointerMove={handleSliderMove}
              onPointerUp={handleSliderEnd}
              onPointerCancel={handleSliderEnd}
              onLostPointerCapture={handleSliderEnd}
              onContextMenu={(e) => e.preventDefault()}
            >
              <div className="apex-slider-rail" />
              <div
                className="apex-slider-active-bar"
                style={{
                  left: `${sliderBarLeft}%`,
                  width: `${sliderBarWidth}%`,
                }}
              />
              <div className="apex-slider-ticks" aria-hidden="true">
                <span className="apex-slider-tick" />
                <span className="apex-slider-tick" />
                <span className="apex-slider-tick is-center" />
                <span className="apex-slider-tick" />
                <span className="apex-slider-tick" />
              </div>
              <div
                className={`apex-slider-puck ${sliderDragging ? 'is-dragging' : ''}`}
                style={{
                  left: `${sliderPct}%`,
                  transform: 'translate(-50%, -50%)',
                }}
              >
                <div className="apex-slider-puck-core" />
              </div>
            </div>
          </div>
        )}

        {steerMode === 'gyro' && (
          <div className="apex-carbon-glass apex-gyro-zone" role="region" aria-label="Tilt steering">
            <div className="apex-gyro-header">
              <span className="apex-gyro-title">TILT STEER</span>
              <span ref={gyroDegLabelRef} className="tabular apex-gyro-deg">
                {gyroHasReading ? 'CENTER' : gyroPermission === 'granted' ? 'READY' : 'LOCKED'}
              </span>
            </div>

            <div className="apex-gyro-bar" aria-hidden="true">
              <div className="apex-gyro-deadzone" />
              <div ref={gyroThumbRef} className="apex-gyro-thumb" style={{ left: '50%' }} />
            </div>

            <div className="apex-gyro-actions">
              {gyroPermission === 'granted' ? (
                <button
                  type="button"
                  className="apex-gyro-cal-btn"
                  onClick={() => {
                    gyroController.calibrateNeutral();
                    triggerHaptic(hapticsEnabled, 12);
                  }}
                >
                  <Crosshair size={14} /> Recalibrate
                </button>
              ) : gyroPermission === 'unsupported' ? (
                <button
                  type="button"
                  className="apex-gyro-cal-btn"
                  onClick={() => {
                    triggerHaptic(hapticsEnabled, 12);
                    onSwitchSteerMode('buttons');
                  }}
                >
                  <RotateCcw size={14} /> Use Touch
                </button>
              ) : (
                <button
                  type="button"
                  className="apex-gyro-cal-btn"
                  onClick={() => {
                    triggerHaptic(hapticsEnabled, 12);
                    onRequestGyroPermission();
                  }}
                >
                  <Crosshair size={14} />
                  {gyroPermission === 'denied' ? 'Retry Tilt' : 'Enable Tilt'}
                </button>
              )}
            </div>
          </div>
        )}
      </div>

      {/* RIGHT THUMB ACTION ARC & PEDALS */}
      <div className="apex-right-cluster">
        {/* Ergonomic Upper-Left Thumb Arc: DRIFT + N2O */}
        <div className="apex-thumb-arc">
          <button
            type="button"
            className={`apex-carbon-glass apex-action-pill ${handbrakePressed ? 'is-pressed' : ''}`}
            aria-label="Drift Handbrake"
            aria-pressed={handbrakePressed}
            onPointerDown={handleHandbrakeDown}
            onPointerUp={handleHandbrakeEnd}
            onPointerCancel={handleHandbrakeEnd}
            onLostPointerCapture={handleHandbrakeEnd}
            onContextMenu={(e) => e.preventDefault()}
          >
            DRIFT
          </button>

          <button
            type="button"
            className={`apex-carbon-glass apex-n2o-btn ${
              isN2oEngaged ? 'is-active' : clampedNitrous > 5 ? 'is-ready' : 'is-empty'
            }`}
            aria-label="Nitrous Boost"
            aria-pressed={nitrousPressed}
            onPointerDown={handleNitrousDown}
            onPointerUp={handleNitrousEnd}
            onPointerCancel={handleNitrousEnd}
            onLostPointerCapture={handleNitrousEnd}
            onContextMenu={(e) => e.preventDefault()}
          >
            <svg className="apex-n2o-svg" viewBox="0 0 62 62" aria-hidden="true">
              <circle
                cx="31"
                cy="31"
                r={n2oRadius}
                fill="none"
                stroke="rgba(255,255,255,0.12)"
                strokeWidth="4"
              />
              <circle
                cx="31"
                cy="31"
                r={n2oRadius}
                fill="none"
                stroke={clampedNitrous > 15 ? '#22d3ee' : '#f59e0b'}
                strokeWidth="4"
                strokeDasharray={n2oCirc}
                strokeDashoffset={n2oOffset}
                strokeLinecap="round"
              />
            </svg>
            <div className="apex-n2o-inner">
              <Flame size={13} color={isN2oEngaged ? '#67e8f9' : '#22d3ee'} />
              <span className="apex-n2o-label">N2O</span>
              <span className="tabular apex-n2o-pct">{Math.round(clampedNitrous)}%</span>
            </div>
          </button>
        </div>

        {/* Bottom-Right Pedals: BRAKE (left) & Variable ACCEL (right) */}
        <div className="apex-pedals-row">
          <div
            role="button"
            tabIndex={0}
            aria-label="Brake and Reverse"
            aria-pressed={brakePressed}
            className={`apex-carbon-glass apex-pedal apex-pedal-brake ${
              brakePressed ? 'is-pressed' : ''
            }`}
            onPointerDown={handleBrakeDown}
            onPointerUp={handleBrakeEnd}
            onPointerCancel={handleBrakeEnd}
            onLostPointerCapture={handleBrakeEnd}
            onContextMenu={(e) => e.preventDefault()}
          >
            <span className="apex-pedal-zone-tag">REV</span>
            <div className="apex-brake-stripes" aria-hidden="true">
              <span className="apex-brake-stripe" />
              <span className="apex-brake-stripe" />
              <span className="apex-brake-stripe" />
            </div>
            <span className="apex-pedal-main-label">BRAKE</span>
          </div>

          <div
            role="slider"
            tabIndex={0}
            aria-label="Variable Throttle Pedal"
            aria-valuemin={0}
            aria-valuemax={100}
            aria-valuenow={throttlePct}
            className={`apex-carbon-glass apex-pedal apex-pedal-accel ${
              throttleVisual > 0.01 ? 'is-pressed' : ''
            }`}
            onPointerDown={handleThrottleDown}
            onPointerMove={handleThrottleMove}
            onPointerUp={handleThrottleEnd}
            onPointerCancel={handleThrottleEnd}
            onLostPointerCapture={handleThrottleEnd}
            onContextMenu={(e) => e.preventDefault()}
          >
            <div
              className="apex-accel-fill"
              style={{ height: `${throttlePct}%` }}
              aria-hidden="true"
            />
            <div className="apex-accel-split" aria-hidden="true" />
            <span className={`tabular apex-pedal-zone-tag ${throttleHot ? 'is-hot' : ''}`}>
              100%
            </span>
            <span className="tabular apex-pedal-zone-tag" style={{ marginTop: 12 }}>
              {throttleVisual > 0.01 ? `${throttlePct}%` : '55%'}
            </span>
            <span className="apex-pedal-main-label">ACCEL</span>
          </div>
        </div>
      </div>
    </div>
  );
};

export const TouchControls = React.memo(TouchControlsImpl);
