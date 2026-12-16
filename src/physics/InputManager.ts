export interface ControlInputs {
  throttle: number; // 0..1
  brake: number; // 0..1
  steer: number; // -1 = left, +1 = right
  handbrake: boolean;
  nitrous: boolean;
  isGamepadActive?: boolean;
}

export type InputAction =
  | 'shiftUp'
  | 'shiftDown'
  | 'cycleCamera'
  | 'toggleLights'
  | 'cycleTimeWeather'
  | 'togglePhoto'
  | 'toggleGarage'
  | 'toggleModeMenu'
  | 'resetCar';

export class InputManager {
  private readonly keys = new Set<string>();
  private readonly prevGamepadButtons = new Map<number, boolean>();
  private readonly listeners = new Map<InputAction, Array<() => void>>();

  private smoothedSteer = 0;
  private smoothedThrottle = 0;
  private smoothedBrake = 0;
  private usingGamepad = false;
  private externalControls: Partial<ControlInputs> | null = null;
  private cleanupFns: Array<() => void> = [];

  public get isGamepadActive(): boolean {
    return this.usingGamepad;
  }

  public setExternalControls(inputs: Partial<ControlInputs> | null): void {
    this.externalControls = inputs ? { ...inputs } : null;
  }

  public triggerAction(action: InputAction): void {
    this.emit(action);
  }

  constructor() {
    const onKeyDown = (e: KeyboardEvent) => {
      // Ignore shortcuts while typing in an input
      const tag = (e.target as HTMLElement | null)?.tagName;
      if (tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT') return;

      const code = e.code;
      const wasDown = this.keys.has(code);
      this.keys.add(code);

      if (code === 'Space' || code.startsWith('Arrow')) {
        e.preventDefault();
      }

      if (!wasDown) {
        if (code === 'KeyE') this.emit('shiftUp');
        else if (code === 'KeyQ') this.emit('shiftDown');
        else if (code === 'KeyC') this.emit('cycleCamera');
        else if (code === 'KeyL') this.emit('toggleLights');
        else if (code === 'KeyT') this.emit('cycleTimeWeather');
        else if (code === 'KeyP') this.emit('togglePhoto');
        else if (code === 'KeyG') this.emit('toggleGarage');
        else if (code === 'KeyM') this.emit('toggleModeMenu');
        else if (code === 'KeyR') this.emit('resetCar');
      }
    };

    const onKeyUp = (e: KeyboardEvent) => {
      this.keys.delete(e.code);
    };

    const onBlur = () => {
      this.keys.clear();
    };

    window.addEventListener('keydown', onKeyDown);
    window.addEventListener('keyup', onKeyUp);
    window.addEventListener('blur', onBlur);

    this.cleanupFns.push(() => {
      window.removeEventListener('keydown', onKeyDown);
      window.removeEventListener('keyup', onKeyUp);
      window.removeEventListener('blur', onBlur);
    });
  }

  public onAction(action: InputAction, cb: () => void): () => void {
    const list = this.listeners.get(action) ?? [];
    list.push(cb);
    this.listeners.set(action, list);
    return () => {
      const idx = list.indexOf(cb);
      if (idx !== -1) list.splice(idx, 1);
    };
  }

  private emit(action: InputAction): void {
    const list = this.listeners.get(action);
    if (!list) return;
    for (let i = 0; i < list.length; i++) {
      list[i]();
    }
  }

  private readGamepad(): {
    active: boolean;
    throttle: number;
    brake: number;
    steer: number;
    handbrake: boolean;
    nitrous: boolean;
  } {
    const pads = navigator.getGamepads ? navigator.getGamepads() : [];
    for (let i = 0; i < pads.length; i++) {
      const gp = pads[i];
      if (!gp || !gp.connected) continue;

      const rawSteer = gp.axes[0] ?? 0;
      const deadzone = 0.08;
      let steer = 0;
      if (Math.abs(rawSteer) > deadzone) {
        const mag = (Math.abs(rawSteer) - deadzone) / (1 - deadzone);
        steer = Math.sign(rawSteer) * Math.pow(mag, 1.35);
      }

      const throttle = gp.buttons[7]?.value ?? 0;
      const brake = gp.buttons[6]?.value ?? 0;
      const handbrake = Boolean(gp.buttons[0]?.pressed);
      const nitrous = Boolean(gp.buttons[2]?.pressed);

      // Edge-triggered gamepad buttons
      const checkBtn = (idx: number, action: InputAction) => {
        const pressed = Boolean(gp.buttons[idx]?.pressed);
        const prev = this.prevGamepadButtons.get(idx) ?? false;
        if (pressed && !prev) this.emit(action);
        this.prevGamepadButtons.set(idx, pressed);
      };

      checkBtn(5, 'shiftUp'); // RB
      checkBtn(4, 'shiftDown'); // LB
      checkBtn(3, 'cycleCamera'); // Y
      checkBtn(1, 'resetCar'); // B

      return { active: true, throttle, brake, steer, handbrake, nitrous };
    }
    return { active: false, throttle: 0, brake: 0, steer: 0, handbrake: false, nitrous: false };
  }

  public sample(dt: number, speedMs: number): ControlInputs {
    const kbThrottle = this.keys.has('KeyW') || this.keys.has('ArrowUp') ? 1 : 0;
    const kbBrake = this.keys.has('KeyS') || this.keys.has('ArrowDown') ? 1 : 0;
    const kbLeft = this.keys.has('KeyA') || this.keys.has('ArrowLeft') ? 1 : 0;
    const kbRight = this.keys.has('KeyD') || this.keys.has('ArrowRight') ? 1 : 0;
    const kbSteerTarget = kbRight - kbLeft; // -1 = left, +1 = right
    const kbHandbrake = this.keys.has('Space');
    const kbNitrous = this.keys.has('ShiftLeft') || this.keys.has('ShiftRight');

    const gp = this.readGamepad();

    const anyKeyboardDrive =
      kbThrottle > 0 || kbBrake > 0 || kbSteerTarget !== 0 || kbHandbrake || kbNitrous;
    const anyGamepadDrive =
      gp.active &&
      (Math.abs(gp.steer) > 0.015 ||
        gp.throttle > 0.02 ||
        gp.brake > 0.02 ||
        gp.handbrake ||
        gp.nitrous);

    if (anyKeyboardDrive) {
      this.usingGamepad = false;
    } else if (anyGamepadDrive) {
      this.usingGamepad = true;
    }

    const ext = this.externalControls;
    const extThrottle = ext?.throttle ?? 0;
    const extBrake = ext?.brake ?? 0;
    const extHandbrake = Boolean(ext?.handbrake);
    const extNitrous = Boolean(ext?.nitrous);
    const hasExtSteer = ext?.steer !== undefined && Math.abs(ext.steer) > 0.002;

    // Combine keyboard + gamepad + external touch/gyro seamlessly
    const rawThrottle = Math.max(kbThrottle, gp.throttle, extThrottle);
    const rawBrake = Math.max(kbBrake, gp.brake, extBrake);
    const handbrake = kbHandbrake || gp.handbrake || extHandbrake;
    const nitrous = kbNitrous || gp.nitrous || extNitrous;

    if (kbSteerTarget === 0 && !gp.active && ext?.steer !== undefined) {
      // Touch / gyro direct analog or progressive steering curve
      this.smoothedSteer = ext.steer;
    } else if (gp.active && kbSteerTarget === 0 && !hasExtSteer && (this.usingGamepad || Math.abs(gp.steer) > 0.01)) {
      // Raw, direct analog steering for gamepad
      this.smoothedSteer = gp.steer;
    } else {
      // Speed-adaptive steering slew rate for effortless high-speed precision
      const speedFactor = Math.min(1, speedMs / 75);
      const baseAttack = 8.8 - speedFactor * 4.4; // smoother initial snap at 270+ km/h
      const isCountering =
        kbSteerTarget !== 0 && Math.abs(this.smoothedSteer) > 0.05 && Math.sign(kbSteerTarget) !== Math.sign(this.smoothedSteer);
      const steerAttack = isCountering ? baseAttack * 1.45 : baseAttack;
      const steerReturn = 11.5;
      const rate = kbSteerTarget !== 0 ? steerAttack : steerReturn;
      const alpha = 1 - Math.exp(-rate * dt);
      this.smoothedSteer = this.smoothedSteer + (kbSteerTarget - this.smoothedSteer) * alpha;
      if (Math.abs(this.smoothedSteer) < 0.002 && kbSteerTarget === 0) {
        this.smoothedSteer = 0;
      }
    }

    const pedRate = 1 - Math.exp(-18 * dt);
    this.smoothedThrottle += (rawThrottle - this.smoothedThrottle) * pedRate;
    this.smoothedBrake += (rawBrake - this.smoothedBrake) * pedRate;

    return {
      throttle: this.smoothedThrottle,
      brake: this.smoothedBrake,
      steer: this.smoothedSteer,
      handbrake,
      nitrous,
      isGamepadActive: this.usingGamepad,
    };
  }

  public dispose(): void {
    for (const fn of this.cleanupFns) fn();
    this.cleanupFns = [];
    this.listeners.clear();
  }
}
