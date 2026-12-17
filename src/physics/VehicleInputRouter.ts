import type {
  ControlInputs,
  InputAction,
  VehicleControlInput,
} from './CannonPhysicsContract';

export type { ControlInputs, InputAction, VehicleControlInput };

export interface VehicleInputRouterOptions {
  /** Radial/axis deadzone applied to gamepad analog sticks (0..0.5, default 0.12). */
  gamepadDeadzone?: number;
  /** Analog trigger deadzone (0..0.3, default 0.05). */
  triggerDeadzone?: number;
  /** Whether to attach DOM keyboard/blur listeners automatically (default true). */
  attachWindowListeners?: boolean;
}

const THROTTLE_CODES = new Set(['KeyW', 'ArrowUp']);
const BRAKE_CODES = new Set(['KeyS', 'ArrowDown']);
const STEER_LEFT_CODES = new Set(['KeyA', 'ArrowLeft']);
const STEER_RIGHT_CODES = new Set(['KeyD', 'ArrowRight']);
const HANDBRAKE_CODES = new Set(['Space']);
const NITRO_CODES = new Set(['ShiftLeft', 'ShiftRight']);
const RESET_CODES = new Set(['KeyR']);

const ACTION_BY_CODE: Readonly<Record<string, InputAction>> = {
  KeyE: 'shiftUp',
  KeyQ: 'shiftDown',
  KeyC: 'cycleCamera',
  KeyL: 'toggleLights',
  KeyT: 'cycleTimeWeather',
  KeyP: 'togglePhoto',
  KeyG: 'toggleGarage',
  KeyM: 'toggleModeMenu',
  KeyR: 'resetCar',
};

const PREVENT_DEFAULT_CODES = new Set([
  'Space',
  'ArrowUp',
  'ArrowDown',
  'ArrowLeft',
  'ArrowRight',
]);

const GAMEPAD_EDGE_ACTIONS: ReadonlyArray<{ index: number; action: InputAction }> = [
  { index: 2, action: 'resetCar' },
  { index: 3, action: 'cycleCamera' },
  { index: 4, action: 'shiftDown' },
  { index: 5, action: 'shiftUp' },
  { index: 8, action: 'togglePhoto' },
  { index: 9, action: 'toggleModeMenu' },
  { index: 12, action: 'toggleLights' },
  { index: 13, action: 'cycleTimeWeather' },
];

function clamp(v: number, min: number, max: number): number {
  return v < min ? min : v > max ? max : v;
}

function clamp01(v: number): number {
  return v < 0 ? 0 : v > 1 ? 1 : v;
}

function applyDeadzone(value: number, deadzone: number): number {
  const abs = Math.abs(value);
  if (abs <= deadzone) return 0;
  const span = Math.max(1e-4, 1 - deadzone);
  return Math.sign(value) * clamp01((abs - deadzone) / span);
}

function isEditableTarget(target: EventTarget | null): boolean {
  if (!target || typeof HTMLElement === 'undefined') return false;
  if (!(target instanceof HTMLElement)) return false;
  const tag = target.tagName;
  if (tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT') return true;
  return target.isContentEditable;
}

function resolveKeyCode(e: KeyboardEvent): string {
  if (e.code && e.code.length > 0) {
    return e.code;
  }
  const key = (e.key || '').toLowerCase();
  switch (key) {
    case 'w':
      return 'KeyW';
    case 's':
      return 'KeyS';
    case 'a':
      return 'KeyA';
    case 'd':
      return 'KeyD';
    case 'e':
      return 'KeyE';
    case 'q':
      return 'KeyQ';
    case 'c':
      return 'KeyC';
    case 'l':
      return 'KeyL';
    case 't':
      return 'KeyT';
    case 'p':
      return 'KeyP';
    case 'g':
      return 'KeyG';
    case 'm':
      return 'KeyM';
    case 'r':
      return 'KeyR';
    case 'arrowup':
      return 'ArrowUp';
    case 'arrowdown':
      return 'ArrowDown';
    case 'arrowleft':
      return 'ArrowLeft';
    case 'arrowright':
      return 'ArrowRight';
    case ' ':
    case 'space':
    case 'spacebar':
      return 'Space';
    case 'shift':
      return 'ShiftLeft';
    default:
      return '';
  }
}

function pickDominantSteer(a: number, b: number, c: number): number {
  let best = a;
  if (Math.abs(b) > Math.abs(best)) best = b;
  if (Math.abs(c) > Math.abs(best)) best = c;
  return clamp(best, -1, 1);
}

/**
 * Unified input router combining Keyboard (WASD/Arrows + Space/Shift + action shortcuts),
 * standard W3C Gamepad API (sticks/triggers/face buttons with deadzone), and Mobile Touch/Gyro
 * external overrides into zero-allocation `ControlInputs` and `VehicleControlInput` payloads.
 */
export class VehicleInputRouter {
  private readonly gamepadDeadzone: number;
  private readonly triggerDeadzone: number;
  private readonly attachWindowListeners: boolean;

  private readonly pressedKeys = new Set<string>();
  private readonly actionListeners = new Map<InputAction, Set<() => void>>();
  private readonly globalActionListeners = new Set<(action: InputAction) => void>();

  // Mobile Touch / Gyro external overrides
  private hasExternal = false;
  private extThrottle = 0;
  private extBrake = 0;
  private extSteer = 0;
  private extHandbrake = false;
  private extNitrous = false;
  private extReset = false;

  // Gamepad polling scratch state (zero per-frame heap allocations)
  private readonly prevGamepadButtons: boolean[] = new Array(16).fill(false);
  private gamepadActive = false;
  private gpThrottle = 0;
  private gpBrake = 0;
  private gpSteer = 0;
  private gpHandbrake = false;
  private gpNitrous = false;
  private gpReset = false;

  // Preallocated outputs reused across frames
  private readonly controlOut: ControlInputs = {
    throttle: 0,
    brake: 0,
    steer: 0,
    handbrake: false,
    nitrous: false,
    reset: false,
    isGamepadActive: false,
  };

  private readonly vehicleOut: VehicleControlInput = {
    throttle: 0,
    brake: 0,
    steer: 0,
    handbrake: false,
    nitro: false,
    reset: false,
  };

  private disposed = false;

  constructor(options: VehicleInputRouterOptions = {}) {
    this.gamepadDeadzone = clamp(options.gamepadDeadzone ?? 0.12, 0.01, 0.45);
    this.triggerDeadzone = clamp(options.triggerDeadzone ?? 0.05, 0.0, 0.35);
    this.attachWindowListeners = options.attachWindowListeners ?? true;

    if (this.attachWindowListeners && typeof window !== 'undefined') {
      window.addEventListener('keydown', this.handleKeyDown);
      window.addEventListener('keyup', this.handleKeyUp);
      window.addEventListener('blur', this.handleBlur);
      window.addEventListener('gamepadconnected', this.handleGamepadConnected);
      window.addEventListener('gamepaddisconnected', this.handleGamepadDisconnected);
    }
    if (this.attachWindowListeners && typeof document !== 'undefined') {
      document.addEventListener('visibilitychange', this.handleVisibilityChange);
    }
  }

  /**
   * Registers either a global listener `(action) => void` or a specific listener `(action, () => void)`.
   * Returns an unsubscribe callback.
   */
  public onAction(cb: (action: InputAction) => void): () => void;
  public onAction(action: InputAction, cb: () => void): () => void;
  public onAction(
    actionOrCb: InputAction | ((action: InputAction) => void),
    maybeCb?: () => void
  ): () => void {
    if (typeof actionOrCb === 'function') {
      this.globalActionListeners.add(actionOrCb);
      return () => {
        this.globalActionListeners.delete(actionOrCb);
      };
    }

    if (!maybeCb) {
      return () => {};
    }

    let listeners = this.actionListeners.get(actionOrCb);
    if (!listeners) {
      listeners = new Set();
      this.actionListeners.set(actionOrCb, listeners);
    }
    listeners.add(maybeCb);

    return () => {
      const set = this.actionListeners.get(actionOrCb);
      if (set) {
        set.delete(maybeCb);
        if (set.size === 0) {
          this.actionListeners.delete(actionOrCb);
        }
      }
    };
  }

  public triggerAction(action: InputAction): void {
    if (this.disposed) return;

    const listeners = this.actionListeners.get(action);
    if (listeners) {
      for (const cb of listeners) {
        cb();
      }
    }

    if (this.globalActionListeners.size > 0) {
      for (const cb of this.globalActionListeners) {
        cb(action);
      }
    }
  }

  /**
   * Applies Mobile Touch / Gyro overrides. Passing `null` clears all external inputs.
   */
  public setExternalControls(inputs: Partial<ControlInputs> | null): void {
    if (this.disposed) return;

    if (inputs === null) {
      this.hasExternal = false;
      this.extThrottle = 0;
      this.extBrake = 0;
      this.extSteer = 0;
      this.extHandbrake = false;
      this.extNitrous = false;
      this.extReset = false;
      return;
    }

    this.hasExternal = true;
    if (inputs.throttle !== undefined) {
      this.extThrottle = clamp01(Number.isFinite(inputs.throttle) ? inputs.throttle : 0);
    }
    if (inputs.brake !== undefined) {
      this.extBrake = clamp01(Number.isFinite(inputs.brake) ? inputs.brake : 0);
    }
    if (inputs.steer !== undefined) {
      this.extSteer = clamp(Number.isFinite(inputs.steer) ? inputs.steer : 0, -1, 1);
    }
    if (inputs.handbrake !== undefined) {
      this.extHandbrake = Boolean(inputs.handbrake);
    }
    if (inputs.nitrous !== undefined) {
      this.extNitrous = Boolean(inputs.nitrous);
    }
    if (inputs.reset !== undefined) {
      this.extReset = Boolean(inputs.reset);
    }
  }

  public sample(_dt = 1 / 60, _speedMs = 0): ControlInputs {
    if (!this.disposed) {
      this.pollGamepad();
      this.mergeIntoOutputs();
    }
    return this.controlOut;
  }

  public sampleVehicleInput(dt = 1 / 60, speedMs = 0): VehicleControlInput {
    this.sample(dt, speedMs);
    return this.vehicleOut;
  }

  public getControlInputs(): ControlInputs {
    if (!this.disposed) {
      this.pollGamepad();
      this.mergeIntoOutputs();
    }
    return this.controlOut;
  }

  public getVehicleControlInput(): VehicleControlInput {
    if (!this.disposed) {
      this.pollGamepad();
      this.mergeIntoOutputs();
    }
    return this.vehicleOut;
  }

  public isGamepadActive(): boolean {
    return this.gamepadActive;
  }

  public clearInputs(): void {
    this.pressedKeys.clear();
    this.hasExternal = false;
    this.extThrottle = 0;
    this.extBrake = 0;
    this.extSteer = 0;
    this.extHandbrake = false;
    this.extNitrous = false;
    this.extReset = false;
    this.resetGamepadState();
    this.mergeIntoOutputs();
  }

  public dispose(): void {
    if (this.disposed) return;
    this.disposed = true;

    if (this.attachWindowListeners && typeof window !== 'undefined') {
      window.removeEventListener('keydown', this.handleKeyDown);
      window.removeEventListener('keyup', this.handleKeyUp);
      window.removeEventListener('blur', this.handleBlur);
      window.removeEventListener('gamepadconnected', this.handleGamepadConnected);
      window.removeEventListener('gamepaddisconnected', this.handleGamepadDisconnected);
    }
    if (this.attachWindowListeners && typeof document !== 'undefined') {
      document.removeEventListener('visibilitychange', this.handleVisibilityChange);
    }

    this.clearInputs();
    this.actionListeners.clear();
    this.globalActionListeners.clear();
  }

  private hasAnyKey(codes: Set<string>): boolean {
    for (const code of codes) {
      if (this.pressedKeys.has(code)) return true;
    }
    return false;
  }

  private mergeIntoOutputs(): void {
    const kbThrottle = this.hasAnyKey(THROTTLE_CODES) ? 1 : 0;
    const kbBrake = this.hasAnyKey(BRAKE_CODES) ? 1 : 0;
    const kbLeft = this.hasAnyKey(STEER_LEFT_CODES) ? 1 : 0;
    const kbRight = this.hasAnyKey(STEER_RIGHT_CODES) ? 1 : 0;
    const kbSteer = kbRight - kbLeft; // -1 = left, +1 = right
    const kbHandbrake = this.hasAnyKey(HANDBRAKE_CODES);
    const kbNitrous = this.hasAnyKey(NITRO_CODES);
    const kbReset = this.hasAnyKey(RESET_CODES);

    const extT = this.hasExternal ? this.extThrottle : 0;
    const extB = this.hasExternal ? this.extBrake : 0;
    const extS = this.hasExternal ? this.extSteer : 0;
    const extHb = this.hasExternal && this.extHandbrake;
    const extN2o = this.hasExternal && this.extNitrous;
    const extRst = this.hasExternal && this.extReset;

    const throttle = clamp01(Math.max(kbThrottle, this.gpThrottle, extT));
    const brake = clamp01(Math.max(kbBrake, this.gpBrake, extB));
    const steer = pickDominantSteer(kbSteer, this.gpSteer, extS);
    const handbrake = kbHandbrake || this.gpHandbrake || extHb;
    const nitrous = kbNitrous || this.gpNitrous || extN2o;
    const reset = kbReset || this.gpReset || extRst;

    this.controlOut.throttle = throttle;
    this.controlOut.brake = brake;
    this.controlOut.steer = steer;
    this.controlOut.handbrake = handbrake;
    this.controlOut.nitrous = nitrous;
    this.controlOut.reset = reset;
    this.controlOut.isGamepadActive = this.gamepadActive;

    this.vehicleOut.throttle = throttle;
    this.vehicleOut.brake = brake;
    this.vehicleOut.steer = steer;
    this.vehicleOut.handbrake = handbrake;
    this.vehicleOut.nitro = nitrous;
    this.vehicleOut.reset = reset;
  }

  private resetGamepadState(): void {
    this.gamepadActive = false;
    this.gpThrottle = 0;
    this.gpBrake = 0;
    this.gpSteer = 0;
    this.gpHandbrake = false;
    this.gpNitrous = false;
    this.gpReset = false;
    for (let i = 0; i < this.prevGamepadButtons.length; i++) {
      this.prevGamepadButtons[i] = false;
    }
  }

  private pollGamepad(): void {
    if (typeof navigator === 'undefined' || typeof navigator.getGamepads !== 'function') {
      this.resetGamepadState();
      return;
    }

    let pads: (Gamepad | null)[] | ArrayLike<Gamepad | null>;
    try {
      pads = navigator.getGamepads();
    } catch {
      this.resetGamepadState();
      return;
    }

    let pad: Gamepad | null = null;
    for (let i = 0; i < pads.length; i++) {
      const candidate = pads[i];
      if (candidate && candidate.connected) {
        pad = candidate;
        break;
      }
    }

    if (!pad) {
      this.resetGamepadState();
      return;
    }

    const buttons = pad.buttons;
    const axes = pad.axes;

    const stickSteer = axes.length > 0 ? applyDeadzone(axes[0], this.gamepadDeadzone) : 0;
    const dpadLeft = buttons.length > 14 && buttons[14]?.pressed ? 1 : 0;
    const dpadRight = buttons.length > 15 && buttons[15]?.pressed ? 1 : 0;
    const dpadSteer = dpadRight - dpadLeft;
    this.gpSteer = Math.abs(stickSteer) >= Math.abs(dpadSteer) ? stickSteer : dpadSteer;

    const rawRt = buttons.length > 7 && buttons[7] ? buttons[7].value : 0;
    const rawLt = buttons.length > 6 && buttons[6] ? buttons[6].value : 0;
    this.gpThrottle = applyDeadzone(rawRt, this.triggerDeadzone);
    this.gpBrake = applyDeadzone(rawLt, this.triggerDeadzone);

    this.gpHandbrake = Boolean(buttons.length > 0 && buttons[0]?.pressed);
    this.gpNitrous = Boolean(buttons.length > 1 && buttons[1]?.pressed);
    this.gpReset = Boolean(buttons.length > 2 && buttons[2]?.pressed);

    let anyInput =
      Math.abs(this.gpSteer) > 0 ||
      this.gpThrottle > 0 ||
      this.gpBrake > 0 ||
      this.gpHandbrake ||
      this.gpNitrous ||
      this.gpReset;

    // Edge-trigger face/shoulder/dpad action buttons without allocating
    for (let i = 0; i < GAMEPAD_EDGE_ACTIONS.length; i++) {
      const mapping = GAMEPAD_EDGE_ACTIONS[i];
      const idx = mapping.index;
      const pressed = idx < buttons.length && Boolean(buttons[idx]?.pressed);
      const wasPressed = this.prevGamepadButtons[idx];
      this.prevGamepadButtons[idx] = pressed;
      if (pressed) anyInput = true;
      if (pressed && !wasPressed) {
        this.triggerAction(mapping.action);
      }
    }

    this.gamepadActive = anyInput;
  }

  private readonly handleKeyDown = (e: KeyboardEvent): void => {
    if (this.disposed) return;
    if (isEditableTarget(e.target)) return;

    const code = resolveKeyCode(e);
    if (!code) return;

    if (PREVENT_DEFAULT_CODES.has(code)) {
      e.preventDefault();
    }

    // Preserve browser shortcuts like Ctrl+R / Cmd+R / Alt+...
    if (e.ctrlKey || e.metaKey || e.altKey) {
      return;
    }

    this.pressedKeys.add(code);

    if (!e.repeat) {
      const action = ACTION_BY_CODE[code];
      if (action) {
        this.triggerAction(action);
      }
    }
  };

  private readonly handleKeyUp = (e: KeyboardEvent): void => {
    if (this.disposed) return;
    const code = resolveKeyCode(e);
    if (code) {
      this.pressedKeys.delete(code);
      // Handle generic Shift release clearing both ShiftLeft and ShiftRight
      if (e.key === 'Shift') {
        this.pressedKeys.delete('ShiftLeft');
        this.pressedKeys.delete('ShiftRight');
      }
    }
  };

  private readonly handleBlur = (): void => {
    this.pressedKeys.clear();
  };

  private readonly handleVisibilityChange = (): void => {
    if (typeof document !== 'undefined' && document.hidden) {
      this.pressedKeys.clear();
    }
  };

  private readonly handleGamepadConnected = (): void => {
    this.pollGamepad();
  };

  private readonly handleGamepadDisconnected = (): void => {
    this.pollGamepad();
  };
}
