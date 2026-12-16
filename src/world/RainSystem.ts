import * as THREE from 'three';

/**
 * 3D volumetric rain streaks rendered around the camera / player car.
 */
export class RainSystem {
  private readonly dropCount = 1300;
  private readonly positions: Float32Array;
  private readonly geo: THREE.BufferGeometry;
  private readonly mat: THREE.LineBasicMaterial;
  private readonly lines: THREE.LineSegments;
  private readonly areaXZ = 42;
  private readonly areaY = 22;

  constructor(scene: THREE.Scene) {
    this.positions = new Float32Array(this.dropCount * 6);
    for (let i = 0; i < this.dropCount; i++) {
      const x = (Math.random() - 0.5) * this.areaXZ;
      const y = Math.random() * this.areaY;
      const z = (Math.random() - 0.5) * this.areaXZ;
      const idx = i * 6;
      this.positions[idx] = x;
      this.positions[idx + 1] = y;
      this.positions[idx + 2] = z;
      this.positions[idx + 3] = x;
      this.positions[idx + 4] = y + 0.75;
      this.positions[idx + 5] = z;
    }

    this.geo = new THREE.BufferGeometry();
    this.geo.setAttribute('position', new THREE.BufferAttribute(this.positions, 3));
    this.mat = new THREE.LineBasicMaterial({
      color: 0xcbd5e1,
      transparent: true,
      opacity: 0.42,
      depthWrite: false,
    });
    this.lines = new THREE.LineSegments(this.geo, this.mat);
    this.lines.frustumCulled = false;
    this.lines.visible = false;
    scene.add(this.lines);
  }

  public update(
    dt: number,
    active: boolean,
    intensity: number,
    inTunnel: boolean,
    centerPos: THREE.Vector3,
    carVel: THREE.Vector3
  ): void {
    const visible = active && intensity > 0.05 && !inTunnel;
    this.lines.visible = visible;
    if (!visible) return;

    this.mat.opacity = 0.18 + intensity * 0.34;
    this.lines.position.set(centerPos.x, centerPos.y - 2, centerPos.z);

    // Streak slant incorporates player speed so rain streaks rush toward windshield!
    const fallY = 26 + intensity * 14;
    const slantX = THREE.MathUtils.clamp(-carVel.x * 0.032, -1.6, 1.6);
    const slantZ = THREE.MathUtils.clamp(-carVel.z * 0.032, -1.6, 1.6);
    const half = this.areaXZ * 0.5;

    for (let i = 0; i < this.dropCount; i++) {
      const idx = i * 6;
      let x = this.positions[idx] + slantX * dt * 16;
      let y = this.positions[idx + 1] - fallY * dt;
      let z = this.positions[idx + 2] + slantZ * dt * 16;

      if (y < 0) y += this.areaY;
      if (x < -half) x += this.areaXZ;
      else if (x > half) x -= this.areaXZ;
      if (z < -half) z += this.areaXZ;
      else if (z > half) z -= this.areaXZ;

      this.positions[idx] = x;
      this.positions[idx + 1] = y;
      this.positions[idx + 2] = z;
      this.positions[idx + 3] = x - slantX * 0.55;
      this.positions[idx + 4] = y + 0.85;
      this.positions[idx + 5] = z - slantZ * 0.55;
    }

    (this.geo.attributes.position as THREE.BufferAttribute).needsUpdate = true;
  }

  public dispose(): void {
    this.geo.dispose();
    this.mat.dispose();
  }
}
