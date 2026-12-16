import * as THREE from 'three';
import { WorldEnvironmentState } from '../WorldEnvironmentState';

/**
 * Coordinates Floating-Origin shifts reliably whether `onOriginShift(shift)` is invoked
 * before, after, or independently of `WorldEnvironmentState.uniforms.uWorldOffset`.
 */
export class OriginSync {
  public readonly worldOffset = new THREE.Vector3();
  private readonly prevEnvWorldOffset = new THREE.Vector3();
  private readonly accumShiftSinceSync = new THREE.Vector3();
  private readonly tmpVec = new THREE.Vector3();
  private readonly tmpResidual = new THREE.Vector3();

  constructor() {
    this.reset();
  }

  public reset(): void {
    const env = WorldEnvironmentState.uniforms.uWorldOffset.value;
    this.worldOffset.copy(env);
    this.prevEnvWorldOffset.copy(env);
    this.accumShiftSinceSync.set(0, 0, 0);
  }

  /**
   * Call inside `onOriginShift(shift)` and apply `-shift` to active local scene objects.
   */
  public recordOriginShift(shift: THREE.Vector3): void {
    this.worldOffset.add(shift);
    this.accumShiftSinceSync.add(shift);
  }

  /**
   * Call once per frame inside `update(...)`. If `WorldEnvironmentState.uniforms.uWorldOffset`
   * changed externally without a matching `onOriginShift` callback, invokes `applyShift(residual)`.
   */
  public syncWithEnvironment(applyShift: (delta: THREE.Vector3) => void): void {
    const env = WorldEnvironmentState.uniforms.uWorldOffset.value;
    if (env.equals(this.prevEnvWorldOffset)) {
      return;
    }

    this.tmpVec.copy(env).sub(this.prevEnvWorldOffset);
    this.prevEnvWorldOffset.copy(env);

    this.tmpResidual.copy(this.tmpVec).sub(this.accumShiftSinceSync);
    this.accumShiftSinceSync.set(0, 0, 0);

    if (this.tmpResidual.lengthSq() > 1e-8) {
      this.worldOffset.add(this.tmpResidual);
      applyShift(this.tmpResidual);
    }
  }

  /**
   * Converts scene-local `(x, z)` into absolute world `(absX, absZ)`.
   */
  public localToAbsZ(localZ: number): number {
    return localZ + this.worldOffset.z;
  }

  public localToAbsX(localX: number): number {
    return localX + this.worldOffset.x;
  }

  /**
   * Converts absolute world vector into scene-local vector (written into `out`).
   */
  public absToLocal(absPos: THREE.Vector3, out: THREE.Vector3): THREE.Vector3 {
    return out.copy(absPos).sub(this.worldOffset);
  }
}

/**
 * Deterministic 0..1 float hash from integer or float seeds.
 */
export function hash1D(n: number): number {
  const s = Math.sin(n * 127.1 + 311.7) * 43758.5453123;
  return s - Math.floor(s);
}

export function hash2D(x: number, y: number): number {
  const s = Math.sin(x * 127.1 + y * 311.7) * 43758.5453123;
  return s - Math.floor(s);
}
