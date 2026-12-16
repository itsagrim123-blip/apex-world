import * as THREE from 'three';

export interface OriginShiftListener {
  onOriginShift(shift: THREE.Vector3): void;
}

/**
 * Keeps the active simulation near (0, 0, 0) by rebasing all world coordinates
 * whenever horizontal distance exceeds `thresholdMeters` (default 1000 m).
 * Absolute double-precision world coordinates are preserved in `worldOffset`.
 */
export class FloatingOrigin {
  public readonly worldOffset = new THREE.Vector3();
  private readonly thresholdSq: number;
  private readonly listeners: OriginShiftListener[] = [];

  constructor(thresholdMeters = 1000) {
    this.thresholdSq = thresholdMeters * thresholdMeters;
  }

  public register(listener: OriginShiftListener): void {
    if (!this.listeners.includes(listener)) {
      this.listeners.push(listener);
    }
  }

  public unregister(listener: OriginShiftListener): void {
    const idx = this.listeners.indexOf(listener);
    if (idx !== -1) {
      this.listeners.splice(idx, 1);
    }
  }

  /**
   * Checks localXZ distance of target. If >= threshold, shifts every listener by `-shift`
   * and returns the applied shift vector; otherwise returns null.
   */
  public checkAndRebase(localPos: THREE.Vector3): THREE.Vector3 | null {
    const distSq = localPos.x * localPos.x + localPos.z * localPos.z;
    if (distSq < this.thresholdSq) {
      return null;
    }

    const shift = new THREE.Vector3(localPos.x, 0, localPos.z);
    this.worldOffset.add(shift);

    for (let i = 0; i < this.listeners.length; i++) {
      this.listeners[i].onOriginShift(shift);
    }

    return shift;
  }

  public reset(): void {
    this.worldOffset.set(0, 0, 0);
  }
}
