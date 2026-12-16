import type { SurfaceType } from '../types/sim';

function makeSoftClipCurve(amount = 2.2): Float32Array<ArrayBuffer> {
  const n = 512;
  const curve = new Float32Array(new ArrayBuffer(n * 4));
  for (let i = 0; i < n; i++) {
    const x = (i * 2) / n - 1;
    // Slight asymmetry produces warm even + odd exhaust harmonics without harsh fizz
    curve[i] = Math.tanh((x + 0.09 * x * x) * amount);
  }
  return curve;
}

function createExhaustWave(
  ctx: AudioContext,
  harmonics: ReadonlyArray<number>
): PeriodicWave {
  const real = new Float32Array(harmonics.length + 1);
  const imag = new Float32Array(harmonics.length + 1);
  for (let i = 0; i < harmonics.length; i++) {
    imag[i + 1] = harmonics[i];
  }
  return ctx.createPeriodicWave(real, imag, { disableNormalization: false });
}

export interface AudioFrameInput {
  rpm: number;
  maxRpm: number;
  throttle: number;
  gear: number;
  speedMs: number;
  turboPsi: number;
  nitrousActive: boolean;
  maxTireSlip: number;
  isWet: boolean;
  inTunnel: boolean;
  isRaining: boolean;
  rainIntensity: number;
  paused: boolean;
  surface?: SurfaceType;
}

/**
 * Procedural Web Audio synthesizer generating multi-layered V8/V10 exhaust harmonics,
 * deep sub-bass body, high-RPM intake & transmission whine, turbo whistle + BOV flutter,
 * backfire pops, slip-mapped tire screech, surface curb/offroad rumble, wind/rain rush,
 * tunnel reverb, collision impacts, and stereo-panned Doppler near-miss whooshes.
 */
export class SoundEngine {
  private ctx: AudioContext | null = null;
  private compressor: DynamicsCompressorNode | null = null;
  private headroomGain: GainNode | null = null;
  private masterGain: GainNode | null = null;

  // Engine buses & oscillators
  private engineBus: GainNode | null = null;
  private subFilter: BiquadFilterNode | null = null;
  private subGain: GainNode | null = null;
  private oscSub: OscillatorNode | null = null;

  private exhaustBodyEQ: BiquadFilterNode | null = null;
  private exhaustFilter: BiquadFilterNode | null = null;
  private growlBusGain: GainNode | null = null;
  private oscMain: OscillatorNode | null = null;
  private oscDetuned: OscillatorNode | null = null;
  private oscHarm: OscillatorNode | null = null;
  private oscMainGain: GainNode | null = null;
  private oscDetunedGain: GainNode | null = null;
  private oscHarmGain: GainNode | null = null;

  // High-RPM transmission & intake whine
  private oscTrans: OscillatorNode | null = null;
  private transGain: GainNode | null = null;
  private intakeFilter: BiquadFilterNode | null = null;
  private intakeGain: GainNode | null = null;

  // Turbo
  private turboFilter: BiquadFilterNode | null = null;
  private turboGain: GainNode | null = null;
  private turboSine: OscillatorNode | null = null;
  private turboSineGain: GainNode | null = null;

  // Tires, Surface Rumble, Wind, Rain, Nitrous
  private tireFilterA: BiquadFilterNode | null = null;
  private tireFilterB: BiquadFilterNode | null = null;
  private tireGain: GainNode | null = null;

  private rumbleOsc: OscillatorNode | null = null;
  private rumbleNoiseFilter: BiquadFilterNode | null = null;
  private rumbleGain: GainNode | null = null;

  private windFilter: BiquadFilterNode | null = null;
  private windGain: GainNode | null = null;
  private rainFilter: BiquadFilterNode | null = null;
  private rainGain: GainNode | null = null;

  private nitroGain: GainNode | null = null;

  // Tunnel reverb send
  private tunnelSendGain: GainNode | null = null;
  private tunnelWetGain: GainNode | null = null;

  private noiseBuffer: AudioBuffer | null = null;
  private muted = false;
  private volume = 0.65;
  private initialized = false;

  public unlock(): void {
    if (!this.initialized) {
      this.initGraph();
    }
    if (this.ctx && this.ctx.state === 'suspended') {
      void this.ctx.resume();
    }
  }

  private initGraph(): void {
    const AudioCtx =
      window.AudioContext ||
      (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext;
    if (!AudioCtx) return;

    const ctx = new AudioCtx();
    this.ctx = ctx;

    // Master bus: DynamicsCompressor -> Headroom Gain -> Master Volume -> Destination
    this.compressor = ctx.createDynamicsCompressor();
    this.compressor.threshold.value = -14;
    this.compressor.knee.value = 16;
    this.compressor.ratio.value = 5.5;
    this.compressor.attack.value = 0.003;
    this.compressor.release.value = 0.14;

    this.headroomGain = ctx.createGain();
    this.headroomGain.gain.value = 0.82;

    this.masterGain = ctx.createGain();
    this.masterGain.gain.value = this.muted ? 0 : this.volume;

    this.compressor.connect(this.headroomGain);
    this.headroomGain.connect(this.masterGain);
    this.masterGain.connect(ctx.destination);

    // Shared looping noise buffer (2 seconds)
    const bufLen = ctx.sampleRate * 2;
    const nBuf = ctx.createBuffer(1, bufLen, ctx.sampleRate);
    const data = nBuf.getChannelData(0);
    for (let i = 0; i < bufLen; i++) {
      data[i] = Math.random() * 2 - 1;
    }
    this.noiseBuffer = nBuf;

    // Tunnel acoustic delay reverb network (damped feedback loop)
    this.tunnelSendGain = ctx.createGain();
    this.tunnelSendGain.gain.value = 1.0;

    const delayA = ctx.createDelay(0.25);
    delayA.delayTime.value = 0.056;
    const delayB = ctx.createDelay(0.25);
    delayB.delayTime.value = 0.091;

    const tunnelDamp = ctx.createBiquadFilter();
    tunnelDamp.type = 'lowpass';
    tunnelDamp.frequency.value = 1950;

    const tunnelFb = ctx.createGain();
    tunnelFb.gain.value = 0.30;

    this.tunnelWetGain = ctx.createGain();
    this.tunnelWetGain.gain.value = 0.0;

    this.tunnelSendGain.connect(delayA);
    this.tunnelSendGain.connect(delayB);
    delayA.connect(tunnelDamp);
    delayB.connect(tunnelDamp);
    tunnelDamp.connect(tunnelFb);
    tunnelFb.connect(delayA);
    tunnelDamp.connect(this.tunnelWetGain);
    this.tunnelWetGain.connect(this.compressor);

    // 1. Multi-Layered V8/V10 Engine Synthesizer
    this.engineBus = ctx.createGain();
    this.engineBus.gain.value = 0.34;
    this.engineBus.connect(this.compressor);
    this.engineBus.connect(this.tunnelSendGain);

    // 1a. Deep Sub-Bass Body (60-120 Hz clean triangle/lowpass, bypasses distortion shaper)
    this.oscSub = ctx.createOscillator();
    this.oscSub.type = 'triangle';
    this.subFilter = ctx.createBiquadFilter();
    this.subFilter.type = 'lowpass';
    this.subFilter.frequency.value = 135;
    this.subFilter.Q.value = 1.1;
    this.subGain = ctx.createGain();
    this.subGain.gain.value = 0.55;
    this.oscSub.connect(this.subFilter);
    this.subFilter.connect(this.subGain);
    this.subGain.connect(this.engineBus);
    this.oscSub.start();

    // 1b. Mid-Range Harmonic Growl (custom smooth PeriodicWave -> warm waveshaper -> chest EQ -> resonant LPF)
    const warmGrowlWave = createExhaustWave(ctx, [1.0, 0.72, 0.46, 0.28, 0.16, 0.08, 0.03]);
    const brightHarmWave = createExhaustWave(ctx, [0.85, 0.65, 0.48, 0.32, 0.18, 0.09]);

    const shaper = ctx.createWaveShaper();
    shaper.curve = makeSoftClipCurve(2.15);
    shaper.oversample = '2x';

    this.exhaustBodyEQ = ctx.createBiquadFilter();
    this.exhaustBodyEQ.type = 'peaking';
    this.exhaustBodyEQ.frequency.value = 215;
    this.exhaustBodyEQ.Q.value = 1.1;
    this.exhaustBodyEQ.gain.value = 4.2;

    this.exhaustFilter = ctx.createBiquadFilter();
    this.exhaustFilter.type = 'lowpass';
    this.exhaustFilter.frequency.value = 340;
    this.exhaustFilter.Q.value = 2.0;

    this.growlBusGain = ctx.createGain();
    this.growlBusGain.gain.value = 0.68;

    shaper.connect(this.exhaustBodyEQ);
    this.exhaustBodyEQ.connect(this.exhaustFilter);
    this.exhaustFilter.connect(this.growlBusGain);
    this.growlBusGain.connect(this.engineBus);

    this.oscMain = ctx.createOscillator();
    this.oscMain.setPeriodicWave(warmGrowlWave);
    this.oscMainGain = ctx.createGain();
    this.oscMainGain.gain.value = 0.55;
    this.oscMain.connect(this.oscMainGain);
    this.oscMainGain.connect(shaper);

    this.oscDetuned = ctx.createOscillator();
    this.oscDetuned.setPeriodicWave(warmGrowlWave);
    this.oscDetunedGain = ctx.createGain();
    this.oscDetunedGain.gain.value = 0.34;
    this.oscDetuned.connect(this.oscDetunedGain);
    this.oscDetunedGain.connect(shaper);

    this.oscHarm = ctx.createOscillator();
    this.oscHarm.setPeriodicWave(brightHarmWave);
    this.oscHarmGain = ctx.createGain();
    this.oscHarmGain.gain.value = 0.16;
    this.oscHarm.connect(this.oscHarmGain);
    this.oscHarmGain.connect(shaper);

    this.oscMain.start();
    this.oscDetuned.start();
    this.oscHarm.start();

    // 1c. High-RPM Transmission Whine & Airbox Intake (>5,000 RPM)
    this.oscTrans = ctx.createOscillator();
    this.oscTrans.type = 'sine';
    this.transGain = ctx.createGain();
    this.transGain.gain.value = 0;
    this.oscTrans.connect(this.transGain);
    this.transGain.connect(this.compressor);
    this.oscTrans.start();

    const intakeSrc = ctx.createBufferSource();
    intakeSrc.buffer = nBuf;
    intakeSrc.loop = true;
    this.intakeFilter = ctx.createBiquadFilter();
    this.intakeFilter.type = 'bandpass';
    this.intakeFilter.frequency.value = 820;
    this.intakeFilter.Q.value = 2.2;
    this.intakeGain = ctx.createGain();
    this.intakeGain.gain.value = 0;
    intakeSrc.connect(this.intakeFilter);
    this.intakeFilter.connect(this.intakeGain);
    this.intakeGain.connect(this.engineBus);
    intakeSrc.start();

    // 2. Turbocharger Spool Whistle (filtered air + subtle clean harmonic sine)
    const turboSrc = ctx.createBufferSource();
    turboSrc.buffer = nBuf;
    turboSrc.loop = true;
    this.turboFilter = ctx.createBiquadFilter();
    this.turboFilter.type = 'bandpass';
    this.turboFilter.frequency.value = 3200;
    this.turboFilter.Q.value = 15;
    this.turboGain = ctx.createGain();
    this.turboGain.gain.value = 0;
    turboSrc.connect(this.turboFilter);
    this.turboFilter.connect(this.turboGain);
    this.turboGain.connect(this.compressor);
    turboSrc.start();

    this.turboSine = ctx.createOscillator();
    this.turboSine.type = 'sine';
    this.turboSineGain = ctx.createGain();
    this.turboSineGain.gain.value = 0;
    this.turboSine.connect(this.turboSineGain);
    this.turboSineGain.connect(this.compressor);
    this.turboSine.start();

    // 3. Tire Screech (dual resonant bandpass for rich rubber squeal)
    const tireSrc = ctx.createBufferSource();
    tireSrc.buffer = nBuf;
    tireSrc.loop = true;
    this.tireFilterA = ctx.createBiquadFilter();
    this.tireFilterA.type = 'bandpass';
    this.tireFilterA.frequency.value = 1150;
    this.tireFilterA.Q.value = 6.8;
    this.tireFilterB = ctx.createBiquadFilter();
    this.tireFilterB.type = 'bandpass';
    this.tireFilterB.frequency.value = 1820;
    this.tireFilterB.Q.value = 8.0;
    this.tireGain = ctx.createGain();
    this.tireGain.gain.value = 0;
    const tireHarmGain = ctx.createGain();
    tireHarmGain.gain.value = 0.45;
    tireSrc.connect(this.tireFilterA);
    tireSrc.connect(this.tireFilterB);
    this.tireFilterA.connect(this.tireGain);
    this.tireFilterB.connect(tireHarmGain);
    tireHarmGain.connect(this.tireGain);
    this.tireGain.connect(this.compressor);
    tireSrc.start();

    // 4. Surface Rumble (Rumble Strip curb buzz & Offroad gravel thrum)
    this.rumbleOsc = ctx.createOscillator();
    this.rumbleOsc.type = 'triangle';
    this.rumbleOsc.frequency.value = 68;
    const rumbleOscGain = ctx.createGain();
    rumbleOscGain.gain.value = 0.55;

    const rumbleNoiseSrc = ctx.createBufferSource();
    rumbleNoiseSrc.buffer = nBuf;
    rumbleNoiseSrc.loop = true;
    this.rumbleNoiseFilter = ctx.createBiquadFilter();
    this.rumbleNoiseFilter.type = 'bandpass';
    this.rumbleNoiseFilter.frequency.value = 165;
    this.rumbleNoiseFilter.Q.value = 1.6;

    this.rumbleGain = ctx.createGain();
    this.rumbleGain.gain.value = 0;
    this.rumbleOsc.connect(rumbleOscGain);
    rumbleOscGain.connect(this.rumbleGain);
    rumbleNoiseSrc.connect(this.rumbleNoiseFilter);
    this.rumbleNoiseFilter.connect(this.rumbleGain);
    this.rumbleGain.connect(this.compressor);
    this.rumbleOsc.start();
    rumbleNoiseSrc.start();

    // 5. Aerodynamic Wind + Rain Rush
    const windSrc = ctx.createBufferSource();
    windSrc.buffer = nBuf;
    windSrc.loop = true;
    this.windFilter = ctx.createBiquadFilter();
    this.windFilter.type = 'lowpass';
    this.windFilter.frequency.value = 260;
    this.windGain = ctx.createGain();
    this.windGain.gain.value = 0;
    windSrc.connect(this.windFilter);
    this.windFilter.connect(this.windGain);
    this.windGain.connect(this.compressor);

    this.rainFilter = ctx.createBiquadFilter();
    this.rainFilter.type = 'highpass';
    this.rainFilter.frequency.value = 2400;
    this.rainGain = ctx.createGain();
    this.rainGain.gain.value = 0;
    windSrc.connect(this.rainFilter);
    this.rainFilter.connect(this.rainGain);
    this.rainGain.connect(this.compressor);
    windSrc.start();

    // 6. Nitrous Jet
    const nitroSrc = ctx.createBufferSource();
    nitroSrc.buffer = nBuf;
    nitroSrc.loop = true;
    const nitroFilter = ctx.createBiquadFilter();
    nitroFilter.type = 'bandpass';
    nitroFilter.frequency.value = 1520;
    nitroFilter.Q.value = 1.4;
    this.nitroGain = ctx.createGain();
    this.nitroGain.gain.value = 0;
    nitroSrc.connect(nitroFilter);
    nitroFilter.connect(this.nitroGain);
    this.nitroGain.connect(this.compressor);
    nitroSrc.start();

    this.initialized = true;
  }

  public setMutedAndVolume(muted: boolean, volume: number): void {
    this.muted = muted;
    this.volume = Math.max(0, Math.min(1, volume));
    if (this.masterGain && this.ctx) {
      this.masterGain.gain.setTargetAtTime(muted ? 0 : this.volume, this.ctx.currentTime, 0.035);
    }
  }

  public update(inp: AudioFrameInput): void {
    if (!this.initialized || !this.ctx || !this.masterGain) return;
    if (this.ctx.state !== 'running') return;

    const now = this.ctx.currentTime;
    if (inp.paused || this.muted) {
      this.masterGain.gain.setTargetAtTime(0, now, 0.045);
      return;
    }
    this.masterGain.gain.setTargetAtTime(this.volume, now, 0.045);

    const rpmNorm = Math.max(0, Math.min(1, (inp.rpm - 800) / Math.max(100, inp.maxRpm - 800)));
    const speedNorm = Math.min(1, inp.speedMs / 105);
    const load = 0.22 + inp.throttle * 0.78;

    // Firing fundamental: smooth V8/V10 cadence (~59 Hz idle -> ~595 Hz redline)
    const fireHz = (inp.rpm / 60) * 4.2;

    // 1a. Deep sub-bass rumble (58-122 Hz)
    const subHz = 58 + Math.pow(rpmNorm, 0.82) * 64;
    this.oscSub?.frequency.setTargetAtTime(subHz, now, 0.018);
    this.subGain?.gain.setTargetAtTime(0.42 + inp.throttle * 0.24 + (inp.nitrousActive ? 0.1 : 0), now, 0.025);

    // 1b. Mid-range harmonic growl
    this.oscMain?.frequency.setTargetAtTime(fireHz, now, 0.014);
    this.oscDetuned?.frequency.setTargetAtTime(fireHz * 1.005, now, 0.014);
    this.oscHarm?.frequency.setTargetAtTime(fireHz * 1.5, now, 0.014);

    this.oscMainGain?.gain.setTargetAtTime(0.44 + inp.throttle * 0.30, now, 0.02);
    this.oscDetunedGain?.gain.setTargetAtTime(0.24 + inp.throttle * 0.22, now, 0.02);
    const highRpmSwell = Math.max(0, (rpmNorm - 0.35) / 0.65);
    this.oscHarmGain?.gain.setTargetAtTime(0.06 + highRpmSwell * 0.42 * load, now, 0.02);

    const cutoff = 230 + Math.pow(rpmNorm, 1.05) * 1550 + inp.throttle * 760 + (inp.nitrousActive ? 420 : 0);
    const filterQ = 1.5 + inp.throttle * 1.6;
    this.exhaustFilter?.frequency.setTargetAtTime(cutoff, now, 0.02);
    this.exhaustFilter?.Q.setTargetAtTime(filterQ, now, 0.025);
    this.engineBus?.gain.setTargetAtTime(0.24 + rpmNorm * 0.12 + inp.throttle * 0.10, now, 0.03);

    // 1c. High-RPM intake & straight-cut transmission whine (> 5,000 RPM)
    const highRpmMask = Math.max(0, (inp.rpm - 4800) / Math.max(500, inp.maxRpm - 4800));
    const transHz = 460 + speedNorm * 1450 + rpmNorm * 620;
    this.oscTrans?.frequency.setTargetAtTime(transHz, now, 0.02);
    const transLevel = inp.gear !== 0 ? highRpmMask * (0.012 + inp.throttle * 0.022) : 0;
    this.transGain?.gain.setTargetAtTime(transLevel, now, 0.035);

    this.intakeFilter?.frequency.setTargetAtTime(680 + rpmNorm * 1100, now, 0.025);
    this.intakeGain?.gain.setTargetAtTime(highRpmMask * inp.throttle * 0.09, now, 0.03);

    // 2. Turbocharger spool whistle
    const boostNorm = Math.max(0, Math.min(1, inp.turboPsi / 18.8));
    this.turboFilter?.frequency.setTargetAtTime(2550 + boostNorm * 3800, now, 0.03);
    this.turboGain?.gain.setTargetAtTime(boostNorm * 0.038, now, 0.04);
    this.turboSine?.frequency.setTargetAtTime(1950 + boostNorm * 3400, now, 0.03);
    this.turboSineGain?.gain.setTargetAtTime(boostNorm * boostNorm * 0.020, now, 0.04);

    // 3. Tire screech & surface adaptation
    const surface: SurfaceType = inp.surface ?? 'dry_asphalt';
    const slipLevel = Math.max(0, Math.min(1, (inp.maxTireSlip - 0.17) / 0.85));
    const speedGate = Math.min(1, inp.speedMs / 6);
    const isOffroad = surface === 'offroad';
    const tireTarget =
      slipLevel * speedGate * (isOffroad ? 0.055 : inp.isWet ? 0.048 : 0.125);
    this.tireFilterA?.frequency.setTargetAtTime(
      isOffroad ? 360 : inp.isWet ? 580 : 1040 + slipLevel * 380,
      now,
      0.03
    );
    this.tireFilterB?.frequency.setTargetAtTime(
      isOffroad ? 720 : inp.isWet ? 1050 : 1780 + slipLevel * 440,
      now,
      0.03
    );
    this.tireGain?.gain.setTargetAtTime(tireTarget, now, 0.03);

    // 4. Road-surface curb & gravel rumble
    const moveGate = Math.min(1, inp.speedMs / 12);
    if (surface === 'rumble_strip') {
      this.rumbleOsc?.frequency.setTargetAtTime(56 + speedNorm * 44, now, 0.025);
      this.rumbleNoiseFilter?.frequency.setTargetAtTime(160 + speedNorm * 110, now, 0.03);
      this.rumbleGain?.gain.setTargetAtTime(0.11 * moveGate, now, 0.025);
    } else if (surface === 'offroad') {
      this.rumbleOsc?.frequency.setTargetAtTime(38 + speedNorm * 28, now, 0.03);
      this.rumbleNoiseFilter?.frequency.setTargetAtTime(240 + speedNorm * 160, now, 0.03);
      this.rumbleGain?.gain.setTargetAtTime(0.14 * moveGate, now, 0.03);
    } else {
      this.rumbleGain?.gain.setTargetAtTime(0, now, 0.035);
    }

    // 5. Wind + rain ambient rush
    this.windFilter?.frequency.setTargetAtTime(190 + speedNorm * 1180, now, 0.05);
    this.windGain?.gain.setTargetAtTime(speedNorm * speedNorm * 0.105, now, 0.05);
    const rainNoise = inp.isRaining && !inp.inTunnel ? inp.rainIntensity * 0.032 : 0;
    this.rainGain?.gain.setTargetAtTime(rainNoise, now, 0.06);

    // 6. Nitrous jet
    this.nitroGain?.gain.setTargetAtTime(inp.nitrousActive ? 0.14 : 0, now, 0.03);

    // 7. Tunnel reverb send
    this.tunnelWetGain?.gain.setTargetAtTime(inp.inTunnel ? 0.34 : 0, now, 0.08);
  }

  public triggerBackfire(): void {
    if (!this.initialized || !this.ctx || !this.compressor || !this.noiseBuffer || this.muted) return;
    if (this.ctx.state !== 'running') return;

    const now = this.ctx.currentTime;
    const count = 1 + Math.floor(Math.random() * 2);
    for (let i = 0; i < count; i++) {
      const t = now + i * 0.052;

      // Low exhaust thump
      const sub = this.ctx.createOscillator();
      sub.type = 'sine';
      sub.frequency.setValueAtTime(128, t);
      sub.frequency.exponentialRampToValueAtTime(42, t + 0.075);
      const sg = this.ctx.createGain();
      sg.gain.setValueAtTime(0.24, t);
      sg.gain.exponentialRampToValueAtTime(0.001, t + 0.08);
      sub.connect(sg);
      sg.connect(this.compressor);
      if (this.tunnelSendGain) sg.connect(this.tunnelSendGain);
      sub.start(t);
      sub.stop(t + 0.09);

      // Crisp crackle burst
      const src = this.ctx.createBufferSource();
      src.buffer = this.noiseBuffer;
      const bp = this.ctx.createBiquadFilter();
      bp.type = 'bandpass';
      bp.frequency.setValueAtTime(380 + Math.random() * 340, t);
      bp.Q.value = 1.5;
      const g = this.ctx.createGain();
      g.gain.setValueAtTime(0.32, t);
      g.gain.exponentialRampToValueAtTime(0.001, t + 0.085);
      src.connect(bp);
      bp.connect(g);
      g.connect(this.compressor);
      if (this.tunnelSendGain) g.connect(this.tunnelSendGain);
      src.start(t);
      src.stop(t + 0.095);
    }
  }

  public triggerBovFlutter(): void {
    if (!this.initialized || !this.ctx || !this.compressor || !this.noiseBuffer || this.muted) return;
    if (this.ctx.state !== 'running') return;

    const now = this.ctx.currentTime;
    for (let i = 0; i < 4; i++) {
      const t = now + i * 0.046;
      const src = this.ctx.createBufferSource();
      src.buffer = this.noiseBuffer;
      const bp = this.ctx.createBiquadFilter();
      bp.type = 'bandpass';
      bp.frequency.setValueAtTime(2850 - i * 380, t);
      bp.Q.value = 5.2;
      const g = this.ctx.createGain();
      g.gain.setValueAtTime(0.13 / (i + 1), t);
      g.gain.exponentialRampToValueAtTime(0.001, t + 0.044);
      src.connect(bp);
      bp.connect(g);
      g.connect(this.compressor);
      if (this.tunnelSendGain) g.connect(this.tunnelSendGain);
      src.start(t);
      src.stop(t + 0.048);
    }
  }

  public triggerNearMissWhoosh(pan: number, speedKmh: number): void {
    if (!this.initialized || !this.ctx || !this.compressor || !this.noiseBuffer || this.muted) return;
    if (this.ctx.state !== 'running') return;

    const now = this.ctx.currentTime;
    const clampedPan = Math.max(-1, Math.min(1, pan));
    const speedFactor = Math.max(0.25, Math.min(1.0, (speedKmh - 70) / 240));
    const duration = 0.40 - speedFactor * 0.11;
    const peakTime = now + duration * 0.22;

    const panner = this.ctx.createStereoPanner();
    panner.pan.setValueAtTime(clampedPan, now);
    panner.connect(this.compressor);

    // Doppler-pitched filtered aerodynamic noise sweep (high -> low as vehicle slices past)
    const src = this.ctx.createBufferSource();
    src.buffer = this.noiseBuffer;
    const bp = this.ctx.createBiquadFilter();
    bp.type = 'bandpass';
    bp.Q.value = 1.9;
    const startHz = 1450 + speedFactor * 1350;
    const endHz = 220 + speedFactor * 140;
    bp.frequency.setValueAtTime(startHz, now);
    bp.frequency.exponentialRampToValueAtTime(endHz, now + duration);

    const ng = this.ctx.createGain();
    ng.gain.setValueAtTime(0.001, now);
    ng.gain.linearRampToValueAtTime(0.32 * speedFactor, peakTime);
    ng.gain.exponentialRampToValueAtTime(0.001, now + duration);

    src.connect(bp);
    bp.connect(ng);
    ng.connect(panner);
    src.start(now);
    src.stop(now + duration + 0.02);

    // Subtle air-pressure displacement thump
    const thump = this.ctx.createOscillator();
    thump.type = 'sine';
    thump.frequency.setValueAtTime(145 + speedFactor * 35, now);
    thump.frequency.exponentialRampToValueAtTime(46, now + duration * 0.65);

    const tg = this.ctx.createGain();
    tg.gain.setValueAtTime(0.001, now);
    tg.gain.linearRampToValueAtTime(0.22 * speedFactor, peakTime);
    tg.gain.exponentialRampToValueAtTime(0.001, now + duration * 0.7);

    thump.connect(tg);
    tg.connect(panner);
    thump.start(now);
    thump.stop(now + duration * 0.75);
  }

  public triggerCollision(impulse: number): void {
    if (!this.initialized || !this.ctx || !this.compressor || !this.noiseBuffer || this.muted) return;
    if (this.ctx.state !== 'running' || impulse < 1.5) return;

    const now = this.ctx.currentTime;
    const strength = Math.min(1, impulse / 18);

    // Sub thud
    const osc = this.ctx.createOscillator();
    osc.type = 'sine';
    osc.frequency.setValueAtTime(125, now);
    osc.frequency.exponentialRampToValueAtTime(36, now + 0.16);
    const og = this.ctx.createGain();
    og.gain.setValueAtTime(0.42 * strength, now);
    og.gain.exponentialRampToValueAtTime(0.001, now + 0.18);
    osc.connect(og);
    og.connect(this.compressor);
    osc.start(now);
    osc.stop(now + 0.2);

    // Metallic crunch
    const src = this.ctx.createBufferSource();
    src.buffer = this.noiseBuffer;
    const lp = this.ctx.createBiquadFilter();
    lp.type = 'lowpass';
    lp.frequency.value = 1100;
    const ng = this.ctx.createGain();
    ng.gain.setValueAtTime(0.30 * strength, now);
    ng.gain.exponentialRampToValueAtTime(0.001, now + 0.22);
    src.connect(lp);
    lp.connect(ng);
    ng.connect(this.compressor);
    src.start(now);
    src.stop(now + 0.24);
  }

  public dispose(): void {
    if (this.ctx) {
      void this.ctx.close();
      this.ctx = null;
    }
    this.initialized = false;
  }
}
