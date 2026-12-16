import type { SurfaceType } from '../types/sim';

export interface TireStepInput {
  normalLoadN: number;
  longitudinalSlip: number; // kappa (-1..+inf)
  slipAngleRad: number; // alpha (-PI..PI)
  surface: SurfaceType;
  tireTempC: number;
  tireWear: number; // 1 = fresh, 0 = worn
  isRear: boolean;
  speedMs: number;
  dt: number;
}

export interface TireStepOutput {
  fx: number; // longitudinal force (+ forward, N)
  fy: number; // lateral force (+ right, N)
  nextTempC: number;
  nextWear: number;
  peakGrip: number;
}

const SURFACE_MU: Record<SurfaceType, number> = {
  dry_asphalt: 1.58,
  wet_asphalt: 1.00,
  rumble_strip: 1.30,
  offroad: 0.78,
};

function magicFormula(slip: number, B: number, C: number, D: number, E: number): number {
  const bx = B * slip;
  return D * Math.sin(C * Math.atan(bx - E * (bx - Math.atan(bx))));
}

/**
 * Pacejka-inspired tire force & thermal wear solver with load sensitivity
 * and C1-smooth Kamm-circle combined slip blending.
 */
export function computePacejkaTire(inp: TireStepInput): TireStepOutput {
  if (inp.normalLoadN <= 10) {
    // Airborne wheel cools slowly
    const cooled = inp.tireTempC + (40 - inp.tireTempC) * Math.min(1, inp.dt * 0.25);
    return { fx: 0, fy: 0, nextTempC: cooled, nextWear: inp.tireWear, peakGrip: 0 };
  }

  // Load sensitivity: slight mu falloff under extreme vertical load
  const refLoad = 3600;
  const loadRatio = Math.max(0.2, inp.normalLoadN / refLoad);
  const loadSensitivity = Math.pow(loadRatio, -0.10);

  // Temperature grip window (optimal 72-104 C)
  let tempFactor = 1.0;
  if (inp.tireTempC < 70) {
    tempFactor = 0.92 + 0.08 * Math.max(0, (inp.tireTempC - 25) / 45);
  } else if (inp.tireTempC <= 104) {
    tempFactor = 1.04;
  } else {
    tempFactor = Math.max(0.85, 1.04 - (inp.tireTempC - 104) * 0.005);
  }

  const wearFactor = 0.8 + 0.2 * Math.max(0, Math.min(1, inp.tireWear));
  const surfaceMu = SURFACE_MU[inp.surface];
  const rearStagger = inp.isRear ? 1.06 : 1.0; // wider rear rubber
  const mu = surfaceMu * loadSensitivity * tempFactor * wearFactor * rearStagger;

  const peakForce = inp.normalLoadN * mu;

  // Longitudinal & lateral Pacejka curves
  const kappa = Math.max(-1.8, Math.min(1.8, inp.longitudinalSlip));
  const alpha = Math.max(-1.35, Math.min(1.35, inp.slipAngleRad));

  // Pure longitudinal peaks around kappa ~0.13 with smooth traction plateau past peak
  const fxPure = magicFormula(kappa, 18.5, 1.42, peakForce, 0.35);

  // Pure lateral peaks around 9.5 deg (front) / 10.5 deg (rear), with gentle progressive falloff past peak
  // so sustained oversteer slides step out smoothly and remain easy to modulate on throttle
  const latB = inp.isRear ? 14.8 : 16.8;
  const latC = inp.isRear ? 1.38 : 1.33;
  const latE = inp.isRear ? 0.20 : 0.24;
  const fyPure = magicFormula(-alpha, latB, latC, peakForce * 1.02, latE);

  // C1-smooth combined-slip weighting (Pacejka cosine weighting + elliptical cap)
  // Lateral force bleeds smoothly under wheelspin/braking; longitudinal traction stays responsive during drifts
  const gyk = Math.max(0.30, Math.cos(1.02 * Math.atan(2.15 * Math.abs(kappa))));
  const gxa = Math.max(0.42, Math.cos(0.92 * Math.atan(1.75 * Math.abs(alpha))));

  let fx = fxPure * gxa;
  let fy = fyPure * gyk;

  const maxCombinedForce = peakForce * (inp.isRear ? 1.04 : 1.01);
  const mag = Math.hypot(fx, fy);
  if (mag > maxCombinedForce && mag > 1e-4) {
    const scale = maxCombinedForce / mag;
    fx *= scale;
    fy *= scale;
  }

  // Thermal model: friction slip generates heat, vehicle speed cools tire
  const slipEnergy =
    Math.abs(fx * kappa) * Math.min(25, Math.abs(inp.speedMs) + 2) * 0.00055 +
    Math.abs(fy * Math.sin(alpha)) * Math.min(28, Math.abs(inp.speedMs) + 2) * 0.00048;
  const ambient = inp.surface === 'wet_asphalt' ? 28 : 38;
  const coolingRate = (0.045 + Math.min(60, Math.abs(inp.speedMs)) * 0.0022) * (inp.surface === 'wet_asphalt' ? 1.5 : 1.0);
  const nextTempC = Math.max(
    ambient,
    Math.min(138, inp.tireTempC + (slipEnergy - (inp.tireTempC - ambient) * coolingRate) * inp.dt)
  );

  // Subtle tread wear under heavy slip
  const wearDelta = slipEnergy * 0.000018 * inp.dt;
  const nextWear = Math.max(0.25, inp.tireWear - wearDelta);

  return {
    fx,
    fy,
    nextTempC,
    nextWear,
    peakGrip: mu,
  };
}
