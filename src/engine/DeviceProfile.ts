import { useSyncExternalStore } from 'react';
import { PERF_BUDGET } from '../core/PerfAndLookSpec';
import type { GraphicsPreset, ShadowResolution } from '../types/sim';

export type GraphicsTier = 'auto' | 'ultra' | 'high' | 'mobile_balanced' | 'battery_saver';
export type ResolvedGraphicsTier = Exclude<GraphicsTier, 'auto'>;
export type MobileHudOverride = 'auto' | 'on' | 'off';
export type WaterReflectionMode = 'planar' | 'fresnel' | 'fast';

export interface TierBudget {
  tier: ResolvedGraphicsTier;
  label: string;
  maxDpr: number;
  shadowMapSize: ShadowResolution;
  shadowsEnabled: boolean;
  contactShadowOnly: boolean;
  nearShadowOnly: boolean;
  cloudEnabled: boolean;
  cloudFboScale: number;
  cloudRaySteps: number;
  planarReflections: boolean;
  waterReflectionsMode: WaterReflectionMode;
  grassDensityScale: number;
  grassRadiusM: number;
  bloomEnabled: boolean;
  bloomHalfRes: boolean;
  smaaEnabled: boolean;
  dofEnabled: boolean;
  postProcessBypass: boolean;
  targetDrawCalls: number;
  mappedGraphicsPreset: GraphicsPreset;
}

export interface HardwareProfile {
  isTouchDevice: boolean;
  isMobileViewport: boolean;
  isSmallScreenDprCap: boolean;
  isPortrait: boolean;
  viewportWidth: number;
  viewportHeight: number;
  nativeDpr: number;
  gpuRenderer: string;
  deviceMemoryGb: number | null;
  hardwareCores: number | null;
  isLowEndMobileHardware: boolean;
}

export interface DeviceProfileSnapshot {
  hardware: HardwareProfile;
  selectedTier: GraphicsTier;
  resolvedTier: ResolvedGraphicsTier;
  budget: TierBudget;
  mobileHudOverride: MobileHudOverride;
  isMobileHudActive: boolean;
  dynamicScalerEnabled: boolean;
  dynamicRenderScale: number;
  effectiveMaxDpr: number;
  showTelemetryPill: boolean;
  avgFrameMs: number;
  fps: number;
}

const TIER_STORAGE_KEY = 'apex_infinite_device_tier_v1';
const MOBILE_HUD_STORAGE_KEY = 'apex_infinite_mobile_hud_v1';
const PERF_PILL_STORAGE_KEY = 'apex_infinite_perf_pill_v1';

export const TIER_BUDGETS: Record<ResolvedGraphicsTier, TierBudget> = {
  ultra: {
    tier: 'ultra',
    label: 'Ultra',
    maxDpr: PERF_BUDGET.desktop.maxDpr,
    shadowMapSize: PERF_BUDGET.desktop.shadowMapSize as ShadowResolution,
    shadowsEnabled: true,
    contactShadowOnly: false,
    nearShadowOnly: false,
    cloudEnabled: true,
    cloudFboScale: PERF_BUDGET.desktop.cloudFboScale,
    cloudRaySteps: PERF_BUDGET.desktop.cloudMaxSteps,
    planarReflections: PERF_BUDGET.desktop.usePlanarSceneRerender,
    waterReflectionsMode: 'fresnel',
    grassDensityScale: 1.0,
    grassRadiusM: PERF_BUDGET.desktop.grassFadeEndM,
    bloomEnabled: true,
    bloomHalfRes: PERF_BUDGET.desktop.useHalfResBloom,
    smaaEnabled: PERF_BUDGET.desktop.useSmaa,
    dofEnabled: true,
    postProcessBypass: false,
    targetDrawCalls: PERF_BUDGET.desktop.maxDrawCalls,
    mappedGraphicsPreset: 'ultra',
  },
  high: {
    tier: 'high',
    label: 'High',
    maxDpr: PERF_BUDGET.desktop.maxDpr,
    shadowMapSize: PERF_BUDGET.desktop.shadowMapSize as ShadowResolution,
    shadowsEnabled: true,
    contactShadowOnly: false,
    nearShadowOnly: false,
    cloudEnabled: true,
    cloudFboScale: PERF_BUDGET.desktop.cloudFboScale,
    cloudRaySteps: Math.min(20, PERF_BUDGET.desktop.cloudMaxSteps),
    planarReflections: PERF_BUDGET.desktop.usePlanarSceneRerender,
    waterReflectionsMode: 'fresnel',
    grassDensityScale: 0.78,
    grassRadiusM: Math.round(PERF_BUDGET.desktop.grassFadeEndM * 0.9),
    bloomEnabled: true,
    bloomHalfRes: PERF_BUDGET.desktop.useHalfResBloom,
    smaaEnabled: PERF_BUDGET.desktop.useSmaa,
    dofEnabled: true,
    postProcessBypass: false,
    targetDrawCalls: PERF_BUDGET.desktop.maxDrawCalls,
    mappedGraphicsPreset: 'high',
  },
  mobile_balanced: {
    tier: 'mobile_balanced',
    label: 'Mobile Balanced',
    maxDpr: PERF_BUDGET.mobile.maxDpr,
    shadowMapSize: PERF_BUDGET.mobile.shadowMapSize as ShadowResolution,
    shadowsEnabled: true,
    contactShadowOnly: false,
    nearShadowOnly: true,
    cloudEnabled: true,
    cloudFboScale: PERF_BUDGET.mobile.cloudFboScale,
    cloudRaySteps: PERF_BUDGET.mobile.cloudMaxSteps,
    planarReflections: PERF_BUDGET.mobile.usePlanarSceneRerender,
    waterReflectionsMode: 'fresnel',
    grassDensityScale: 0.37,
    grassRadiusM: PERF_BUDGET.mobile.grassFadeEndM,
    bloomEnabled: true,
    bloomHalfRes: PERF_BUDGET.mobile.useHalfResBloom,
    smaaEnabled: PERF_BUDGET.mobile.useSmaa,
    dofEnabled: false,
    postProcessBypass: false,
    targetDrawCalls: PERF_BUDGET.mobile.maxDrawCalls,
    mappedGraphicsPreset: 'balanced',
  },
  battery_saver: {
    tier: 'battery_saver',
    label: 'Battery Saver',
    maxDpr: Math.min(1.0, PERF_BUDGET.mobile.maxDpr),
    shadowMapSize: PERF_BUDGET.mobile.shadowMapSize as ShadowResolution,
    shadowsEnabled: false,
    contactShadowOnly: true,
    nearShadowOnly: true,
    cloudEnabled: false,
    cloudFboScale: 0.25,
    cloudRaySteps: 0,
    planarReflections: PERF_BUDGET.mobile.usePlanarSceneRerender,
    waterReflectionsMode: 'fast',
    grassDensityScale: 0.18,
    grassRadiusM: PERF_BUDGET.mobile.grassFadeStartM,
    bloomEnabled: false,
    bloomHalfRes: PERF_BUDGET.mobile.useHalfResBloom,
    smaaEnabled: PERF_BUDGET.mobile.useSmaa,
    dofEnabled: false,
    postProcessBypass: true,
    targetDrawCalls: 55,
    mappedGraphicsPreset: 'performance',
  },
};

function probeGpuRendererOnce(): string {
  if (typeof document === 'undefined') return 'Unknown GPU';
  try {
    const canvas = document.createElement('canvas');
    const gl = canvas.getContext('webgl2', {
      failIfMajorPerformanceCaveat: false,
      powerPreference: 'high-performance',
    });
    if (!gl) return 'WebGL2 Unavailable';
    const ext = gl.getExtension('WEBGL_debug_renderer_info');
    let rendererStr = (gl.getParameter(gl.RENDERER) as string) || 'WebGL2';
    if (ext) {
      const unmasked = gl.getParameter(ext.UNMASKED_RENDERER_WEBGL);
      if (typeof unmasked === 'string' && unmasked.trim()) {
        rendererStr = unmasked.trim();
      }
    }
    const lose = gl.getExtension('WEBGL_lose_context');
    lose?.loseContext();
    return rendererStr;
  } catch {
    return 'Unknown GPU';
  }
}

function readQueryOverrides(): {
  tier?: GraphicsTier;
  mobile?: MobileHudOverride;
  perfPill?: boolean;
} {
  if (typeof window === 'undefined') return {};
  try {
    const params = new URLSearchParams(window.location.search);
    const rawTier = params.get('tier');
    const rawMobile = params.get('mobile');
    const rawPerf = params.get('perf');
    let tier: GraphicsTier | undefined;
    if (
      rawTier === 'auto' ||
      rawTier === 'ultra' ||
      rawTier === 'high' ||
      rawTier === 'mobile_balanced' ||
      rawTier === 'battery_saver'
    ) {
      tier = rawTier;
    }
    let mobile: MobileHudOverride | undefined;
    if (rawMobile === '1' || rawMobile === 'true' || rawMobile === 'on') mobile = 'on';
    else if (rawMobile === '0' || rawMobile === 'false' || rawMobile === 'off') mobile = 'off';
    const perfPill = rawPerf === '1' || rawPerf === 'true' ? true : undefined;
    return { tier, mobile, perfPill };
  } catch {
    return {};
  }
}

function readStorageTier(): GraphicsTier {
  try {
    const v = localStorage.getItem(TIER_STORAGE_KEY);
    if (
      v === 'auto' ||
      v === 'ultra' ||
      v === 'high' ||
      v === 'mobile_balanced' ||
      v === 'battery_saver'
    ) {
      return v;
    }
  } catch {
    // ignore storage errors
  }
  return 'auto';
}

function readStorageMobileHud(): MobileHudOverride {
  try {
    const v = localStorage.getItem(MOBILE_HUD_STORAGE_KEY);
    if (v === 'auto' || v === 'on' || v === 'off') return v;
  } catch {
    // ignore
  }
  return 'auto';
}

function readStoragePerfPill(): boolean {
  try {
    return localStorage.getItem(PERF_PILL_STORAGE_KEY) === '1';
  } catch {
    return false;
  }
}

class DeviceProfileManager {
  private readonly cachedGpuRenderer: string;
  private readonly frameHistory = new Float64Array(60);
  private frameHistoryCount = 0;
  private frameHistoryIndex = 0;
  private frameHistorySum = 0;
  private overBudgetSec = 0;
  private underBudgetSec = 0;

  private selectedTier: GraphicsTier;
  private mobileHudOverride: MobileHudOverride;
  private dynamicScalerEnabled = true;
  private dynamicRenderScale = 1.0;
  private showTelemetryPill = false;

  private avgFrameMs = 16.67;
  private fps = 60;

  private snapshot: DeviceProfileSnapshot;
  private readonly listeners = new Set<() => void>();

  constructor() {
    this.cachedGpuRenderer = probeGpuRendererOnce();
    const query = readQueryOverrides();
    this.selectedTier = query.tier ?? readStorageTier();
    this.mobileHudOverride = query.mobile ?? readStorageMobileHud();
    this.showTelemetryPill = query.perfPill ?? readStoragePerfPill();

    this.snapshot = this.buildSnapshot();

    if (typeof window !== 'undefined') {
      const handleResize = () => this.refreshHardware();
      window.addEventListener('resize', handleResize);
      window.addEventListener('orientationchange', handleResize);
    }
  }

  private detectHardware(): HardwareProfile {
    const w = typeof window !== 'undefined' ? window.innerWidth : 1280;
    const h = typeof window !== 'undefined' ? window.innerHeight : 720;
    const nativeDpr = typeof window !== 'undefined' ? window.devicePixelRatio || 1 : 1;

    let isTouchDevice = false;
    if (typeof window !== 'undefined') {
      const coarse =
        typeof window.matchMedia === 'function' && window.matchMedia('(pointer: coarse)').matches;
      const touchPoints = typeof navigator !== 'undefined' ? navigator.maxTouchPoints || 0 : 0;
      isTouchDevice = coarse || touchPoints > 0;
    }

    const isMobileViewport = w < 900;
    const isSmallScreenDprCap = isTouchDevice || w < 768;
    const isPortrait = h > w;

    const navAny = (typeof navigator !== 'undefined' ? navigator : {}) as {
      deviceMemory?: number;
      hardwareConcurrency?: number;
    };
    const deviceMemoryGb = typeof navAny.deviceMemory === 'number' ? navAny.deviceMemory : null;
    const hardwareCores =
      typeof navAny.hardwareConcurrency === 'number' ? navAny.hardwareConcurrency : null;

    const gpuLower = this.cachedGpuRenderer.toLowerCase();
    const weakMobileGpu =
      /mali-g3|mali-g5[0-2]|mali-t|adreno \(tm\) [45]|adreno [45]\d\d|adreno \(tm\) 61|powervr|apple a1[01]/.test(
        gpuLower
      );
    const lowMemMobile =
      (isTouchDevice || isMobileViewport) &&
      ((deviceMemoryGb !== null && deviceMemoryGb <= 3) ||
        (hardwareCores !== null && hardwareCores <= 4));
    const isLowEndMobileHardware = (isTouchDevice || isMobileViewport) && (weakMobileGpu || lowMemMobile);

    return {
      isTouchDevice,
      isMobileViewport,
      isSmallScreenDprCap,
      isPortrait,
      viewportWidth: w,
      viewportHeight: h,
      nativeDpr,
      gpuRenderer: this.cachedGpuRenderer,
      deviceMemoryGb,
      hardwareCores,
      isLowEndMobileHardware,
    };
  }

  private resolveTier(hw: HardwareProfile): ResolvedGraphicsTier {
    if (this.selectedTier !== 'auto') return this.selectedTier;

    if (hw.isLowEndMobileHardware) return 'battery_saver';
    if (hw.isTouchDevice || hw.isMobileViewport) return 'mobile_balanced';

    const gpuLower = hw.gpuRenderer.toLowerCase();
    const strongDesktopGpu =
      /rtx|radeon rx|radeon pro|apple m[1-9]|geforce gtx 10[78]0|quadro|arc a7/.test(gpuLower);
    if (strongDesktopGpu && (hw.hardwareCores === null || hw.hardwareCores >= 6)) {
      return 'ultra';
    }
    return 'high';
  }

  private computeEffectiveMaxDpr(hw: HardwareProfile, budget: TierBudget): number {
    const isMobileBudget = budget.tier === 'mobile_balanced' || budget.tier === 'battery_saver';
    const hardCap =
      hw.isSmallScreenDprCap || isMobileBudget ? PERF_BUDGET.mobile.maxDpr : 1.75;
    return Math.min(hardCap, budget.maxDpr, Math.max(1.0, hw.nativeDpr));
  }

  private buildSnapshot(): DeviceProfileSnapshot {
    const hardware = this.detectHardware();
    const resolvedTier = this.resolveTier(hardware);
    const budget = TIER_BUDGETS[resolvedTier];
    const isMobileHudActive =
      this.mobileHudOverride === 'on'
        ? true
        : this.mobileHudOverride === 'off'
          ? false
          : hardware.isTouchDevice || hardware.isMobileViewport;

    return {
      hardware,
      selectedTier: this.selectedTier,
      resolvedTier,
      budget,
      mobileHudOverride: this.mobileHudOverride,
      isMobileHudActive,
      dynamicScalerEnabled: this.dynamicScalerEnabled,
      dynamicRenderScale: this.dynamicRenderScale,
      effectiveMaxDpr: this.computeEffectiveMaxDpr(hardware, budget),
      showTelemetryPill: this.showTelemetryPill,
      avgFrameMs: this.avgFrameMs,
      fps: this.fps,
    };
  }

  private emit(): void {
    this.snapshot = this.buildSnapshot();
    this.listeners.forEach((fn) => fn());
  }

  public readonly subscribe = (listener: () => void): (() => void) => {
    this.listeners.add(listener);
    return () => {
      this.listeners.delete(listener);
    };
  };

  public readonly getSnapshot = (): DeviceProfileSnapshot => {
    return this.snapshot;
  };

  public refreshHardware(): void {
    const prev = this.snapshot.hardware;
    const next = this.detectHardware();
    if (
      prev.viewportWidth !== next.viewportWidth ||
      prev.viewportHeight !== next.viewportHeight ||
      prev.isPortrait !== next.isPortrait ||
      prev.isTouchDevice !== next.isTouchDevice ||
      prev.isMobileViewport !== next.isMobileViewport ||
      prev.isSmallScreenDprCap !== next.isSmallScreenDprCap ||
      prev.nativeDpr !== next.nativeDpr
    ) {
      this.emit();
    }
  }

  public setTier(tier: GraphicsTier): void {
    if (this.selectedTier === tier) return;
    this.selectedTier = tier;
    try {
      localStorage.setItem(TIER_STORAGE_KEY, tier);
    } catch {
      // ignore
    }
    this.dynamicRenderScale = 1.0;
    this.overBudgetSec = 0;
    this.underBudgetSec = 0;
    this.emit();
  }

  public setMobileHudOverride(mode: MobileHudOverride): void {
    if (this.mobileHudOverride === mode) return;
    this.mobileHudOverride = mode;
    try {
      localStorage.setItem(MOBILE_HUD_STORAGE_KEY, mode);
    } catch {
      // ignore
    }
    this.emit();
  }

  public toggleMobileHud(): void {
    const next: MobileHudOverride = this.snapshot.isMobileHudActive ? 'off' : 'on';
    this.setMobileHudOverride(next);
  }

  public setShowTelemetryPill(show: boolean): void {
    if (this.showTelemetryPill === show) return;
    this.showTelemetryPill = show;
    try {
      localStorage.setItem(PERF_PILL_STORAGE_KEY, show ? '1' : '0');
    } catch {
      // ignore
    }
    this.emit();
  }

  public setDynamicScalerEnabled(enabled: boolean): void {
    if (this.dynamicScalerEnabled === enabled) return;
    this.dynamicScalerEnabled = enabled;
    if (!enabled) {
      this.dynamicRenderScale = 1.0;
      this.overBudgetSec = 0;
      this.underBudgetSec = 0;
    }
    this.emit();
  }

  public computeEffectiveDpr(userRenderScale = 1.0): number {
    const { hardware, budget, dynamicRenderScale } = this.snapshot;
    const isMobileBudget = budget.tier === 'mobile_balanced' || budget.tier === 'battery_saver';
    const hardCap =
      hardware.isSmallScreenDprCap || isMobileBudget ? PERF_BUDGET.mobile.maxDpr : 1.75;
    const baseDpr = Math.min(hardCap, budget.maxDpr, Math.max(1.0, hardware.nativeDpr));
    const scaled = baseDpr * dynamicRenderScale * Math.max(0.5, Math.min(2.0, userRenderScale));
    return Math.max(0.5, Math.min(hardCap, scaled));
  }

  /**
   * Zero-allocation rolling 60-frame timing monitor + automatic resolution scaler.
   * Steps down 0.1x (min 0.65x) after >18ms sustained for 2.5s; steps up 0.1x after <13ms sustained for 6s.
   */
  public recordFrameTime(frameMs: number): number {
    const clampedMs = Math.max(1, Math.min(100, frameMs));
    if (this.frameHistoryCount < 60) {
      this.frameHistory[this.frameHistoryIndex] = clampedMs;
      this.frameHistorySum += clampedMs;
      this.frameHistoryCount++;
    } else {
      const oldest = this.frameHistory[this.frameHistoryIndex];
      this.frameHistorySum = this.frameHistorySum - oldest + clampedMs;
      this.frameHistory[this.frameHistoryIndex] = clampedMs;
    }
    this.frameHistoryIndex = (this.frameHistoryIndex + 1) % 60;

    const avgMs = this.frameHistorySum / Math.max(1, this.frameHistoryCount);
    this.avgFrameMs = avgMs;
    this.fps = Math.round(1000 / Math.max(1, avgMs));
    this.snapshot.avgFrameMs = avgMs;
    this.snapshot.fps = this.fps;

    if (!this.dynamicScalerEnabled || this.frameHistoryCount < 20) {
      return this.dynamicRenderScale;
    }

    const dtSec = clampedMs * 0.001;
    let scaleChanged = false;

    if (avgMs > 18.0) {
      this.overBudgetSec += dtSec;
      this.underBudgetSec = 0;
      if (this.overBudgetSec >= 2.5) {
        const nextScale = Math.max(0.65, Math.round((this.dynamicRenderScale - 0.1) * 100) / 100);
        if (nextScale !== this.dynamicRenderScale) {
          this.dynamicRenderScale = nextScale;
          scaleChanged = true;
        }
        this.overBudgetSec = 0;
      }
    } else if (avgMs < 13.0) {
      this.underBudgetSec += dtSec;
      this.overBudgetSec = 0;
      if (this.underBudgetSec >= 6.0 && this.dynamicRenderScale < 1.0) {
        const nextScale = Math.min(1.0, Math.round((this.dynamicRenderScale + 0.1) * 100) / 100);
        if (nextScale !== this.dynamicRenderScale) {
          this.dynamicRenderScale = nextScale;
          scaleChanged = true;
        }
        this.underBudgetSec = 0;
      }
    } else {
      this.overBudgetSec = 0;
      this.underBudgetSec = 0;
    }

    if (scaleChanged) {
      this.emit();
    }
    return this.dynamicRenderScale;
  }
}

export const deviceProfileManager = new DeviceProfileManager();

export function getDeviceProfile(): DeviceProfileSnapshot {
  return deviceProfileManager.getSnapshot();
}

export function useDeviceProfile(): DeviceProfileSnapshot {
  return useSyncExternalStore(
    deviceProfileManager.subscribe,
    deviceProfileManager.getSnapshot,
    deviceProfileManager.getSnapshot
  );
}
