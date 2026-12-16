import React, { useEffect, useState } from 'react';
import { Activity, ChevronDown, ChevronUp } from 'lucide-react';
import {
  deviceProfileManager,
  useDeviceProfile,
  type ResolvedGraphicsTier,
} from '../../engine/DeviceProfile';
import { RendererOptimizer, type RendererMetrics } from '../../engine/RendererOptimizer';

export interface PerfTelemetryPillProps {
  optimizer?: RendererOptimizer | null;
  metrics?: Partial<RendererMetrics>;
  defaultExpanded?: boolean;
  forceVisible?: boolean;
}

interface PillMetricsState {
  fps: number;
  frameMs: number;
  drawCalls: number;
  triangles: number;
  resolvedTier: ResolvedGraphicsTier;
  dynamicRenderScale: number;
  targetDrawCalls: number;
}

const TIER_LABELS: Record<ResolvedGraphicsTier, string> = {
  ultra: 'ULTRA',
  high: 'HIGH',
  mobile_balanced: 'MOBILE',
  battery_saver: 'SAVER',
};

function sampleMetrics(
  optimizer?: RendererOptimizer | null,
  overrides?: Partial<RendererMetrics>
): PillMetricsState {
  const activeOpt = optimizer ?? RendererOptimizer.getActiveInstance();
  const optMetrics = activeOpt ? activeOpt.getMetrics() : null;
  const profile = deviceProfileManager.getSnapshot();
  const dbg =
    typeof window !== 'undefined'
      ? (window as unknown as { __APEX_DEBUG__?: Record<string, unknown> }).__APEX_DEBUG__
      : undefined;

  const dbgCalls = typeof dbg?.rendererCalls === 'number' ? dbg.rendererCalls : 0;
  const dbgTris = typeof dbg?.rendererTriangles === 'number' ? dbg.rendererTriangles : 0;

  return {
    fps: overrides?.fps ?? optMetrics?.fps ?? profile.fps,
    frameMs: overrides?.frameMs ?? optMetrics?.frameMs ?? profile.avgFrameMs,
    drawCalls: overrides?.drawCalls ?? optMetrics?.drawCalls ?? dbgCalls,
    triangles: overrides?.triangles ?? optMetrics?.triangles ?? dbgTris,
    resolvedTier: overrides?.resolvedTier ?? optMetrics?.resolvedTier ?? profile.resolvedTier,
    dynamicRenderScale:
      overrides?.dynamicRenderScale ??
      optMetrics?.dynamicRenderScale ??
      profile.dynamicRenderScale,
    targetDrawCalls:
      overrides?.targetDrawCalls ??
      optMetrics?.targetDrawCalls ??
      profile.budget.targetDrawCalls,
  };
}

function formatTriangles(tris: number): string {
  if (tris >= 1_000_000) return `${(tris / 1_000_000).toFixed(2)}M`;
  if (tris >= 1_000) return `${(tris / 1_000).toFixed(1)}K`;
  return String(Math.round(tris));
}

export const PerfTelemetryPill: React.FC<PerfTelemetryPillProps> = ({
  optimizer,
  metrics,
  defaultExpanded = false,
  forceVisible = false,
}) => {
  const profile = useDeviceProfile();
  const isVisible = profile.showTelemetryPill || forceVisible;
  const [expanded, setExpanded] = useState(defaultExpanded);
  const [polled, setPolled] = useState<PillMetricsState>(() =>
    sampleMetrics(optimizer, metrics)
  );

  useEffect(() => {
    if (!isVisible) return;

    const update = () => {
      const next = sampleMetrics(optimizer, metrics);
      setPolled((prev) => {
        if (
          prev.fps === next.fps &&
          Math.abs(prev.frameMs - next.frameMs) < 0.05 &&
          prev.drawCalls === next.drawCalls &&
          prev.triangles === next.triangles &&
          prev.resolvedTier === next.resolvedTier &&
          prev.dynamicRenderScale === next.dynamicRenderScale &&
          prev.targetDrawCalls === next.targetDrawCalls
        ) {
          return prev;
        }
        return next;
      });
    };

    update();
    const timer = window.setInterval(update, 250);
    return () => window.clearInterval(timer);
  }, [isVisible, optimizer, metrics]);

  if (!isVisible) return null;

  const fpsColor =
    polled.fps >= 55 ? '#10b981' : polled.fps >= 40 ? '#fbbf24' : '#ff4d2e';
  const dcOverBudget = polled.drawCalls > polled.targetDrawCalls && polled.drawCalls > 0;

  return (
    <div
      style={
        profile.isMobileHudActive
          ? {
              position: 'fixed',
              top: 'calc(max(10px, env(safe-area-inset-top)) + 62px)',
              left: 'max(12px, env(safe-area-inset-left))',
              zIndex: 40,
              pointerEvents: 'none',
              display: 'flex',
              flexDirection: 'column',
              alignItems: 'flex-start',
              gap: 6,
            }
          : {
              position: 'fixed',
              bottom: 'max(10px, env(safe-area-inset-bottom))',
              left: '50%',
              transform: 'translateX(-50%)',
              zIndex: 40,
              pointerEvents: 'none',
              display: 'flex',
              flexDirection: 'column',
              alignItems: 'center',
              gap: 6,
            }
      }
    >
      {expanded && (
        <div
          className="glass-panel tabular"
          style={{
            pointerEvents: 'none',
            borderRadius: 12,
            padding: '8px 12px',
            display: 'grid',
            gridTemplateColumns: 'repeat(3, minmax(70px, auto))',
            gap: '6px 12px',
            fontSize: 10.5,
            background: 'rgba(8, 12, 20, 0.84)',
            borderColor: 'rgba(255, 255, 255, 0.16)',
          }}
        >
          <div>
            <div style={{ fontSize: 8.5, letterSpacing: '0.1em', color: '#94a3b8' }}>FRAME</div>
            <div style={{ fontWeight: 700, color: '#f8fafc' }}>
              {polled.frameMs.toFixed(1)} ms
            </div>
          </div>
          <div>
            <div style={{ fontSize: 8.5, letterSpacing: '0.1em', color: '#94a3b8' }}>DRAWS</div>
            <div
              style={{
                fontWeight: 700,
                color: dcOverBudget ? '#fbbf24' : '#f8fafc',
              }}
            >
              {polled.drawCalls}/{polled.targetDrawCalls}
            </div>
          </div>
          <div>
            <div style={{ fontSize: 8.5, letterSpacing: '0.1em', color: '#94a3b8' }}>TRIS</div>
            <div style={{ fontWeight: 700, color: '#f8fafc' }}>
              {formatTriangles(polled.triangles)}
            </div>
          </div>
          <div>
            <div style={{ fontSize: 8.5, letterSpacing: '0.1em', color: '#94a3b8' }}>TIER</div>
            <div style={{ fontWeight: 700, color: '#38bdf8' }}>
              {TIER_LABELS[polled.resolvedTier]}
            </div>
          </div>
          <div>
            <div style={{ fontSize: 8.5, letterSpacing: '0.1em', color: '#94a3b8' }}>SCALE</div>
            <div style={{ fontWeight: 700, color: '#22d3ee' }}>
              {Math.round(polled.dynamicRenderScale * 100)}%
            </div>
          </div>
          <div>
            <div style={{ fontSize: 8.5, letterSpacing: '0.1em', color: '#94a3b8' }}>DPR</div>
            <div style={{ fontWeight: 700, color: '#f8fafc' }}>
              {deviceProfileManager.computeEffectiveDpr().toFixed(2)}x
            </div>
          </div>
        </div>
      )}

      <button
        type="button"
        onClick={() => setExpanded((prev) => !prev)}
        aria-expanded={expanded}
        aria-label="Toggle performance telemetry details"
        className="hud-pill tabular"
        style={{
          pointerEvents: 'auto',
          padding: '5px 11px',
          fontSize: 10.5,
          fontWeight: 700,
          gap: 7,
          background: 'rgba(8, 12, 20, 0.78)',
          borderColor: 'rgba(255, 255, 255, 0.16)',
          touchAction: 'manipulation',
        }}
      >
        <Activity size={12} color={fpsColor} />
        <span style={{ color: fpsColor }}>{polled.fps} FPS</span>
        <span style={{ color: 'rgba(226, 232, 240, 0.45)' }}>·</span>
        <span style={{ color: '#e2e8f0' }}>{polled.frameMs.toFixed(1)}ms</span>
        <span style={{ color: 'rgba(226, 232, 240, 0.45)' }}>·</span>
        <span style={{ color: '#38bdf8' }}>{TIER_LABELS[polled.resolvedTier]}</span>
        <span style={{ color: '#22d3ee' }}>
          {Math.round(polled.dynamicRenderScale * 100)}%
        </span>
        {expanded ? <ChevronDown size={12} /> : <ChevronUp size={12} />}
      </button>
    </div>
  );
};
