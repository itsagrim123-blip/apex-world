import * as THREE from 'three';
import type { ProceduralTextureSet } from '../engine/ProceduralTextures';
import type { WheelTelemetry } from '../types/sim';

interface SmokeParticle {
  active: boolean;
  pos: THREE.Vector3;
  vel: THREE.Vector3;
  age: number;
  life: number;
  startSize: number;
  endSize: number;
  baseAlpha: number;
  tint: THREE.Color;
}

/**
 * Renders volumetric billboard tire smoke / wet spray particles and
 * persistent road skid-mark ribbon meshes with floating-origin support.
 */
export class VfxManager {
  private readonly maxSmoke = 280;
  private readonly smokeParticles: SmokeParticle[] = [];
  private readonly smokeGeo: THREE.BufferGeometry;
  private readonly smokeMat: THREE.PointsMaterial;
  private readonly smokePoints: THREE.Points;
  private readonly smokePosAttr: THREE.BufferAttribute;
  private readonly smokeColAttr: THREE.BufferAttribute;
  private smokeCursor = 0;

  // Persistent skid-mark quad ribbon buffer (ring buffer of 900 quads)
  private readonly maxSkidQuads = 900;
  private skidQuadCursor = 0;
  private readonly skidGeo: THREE.BufferGeometry;
  private readonly skidMesh: THREE.Mesh;
  private readonly skidPosAttr: THREE.BufferAttribute;
  private readonly skidColAttr: THREE.BufferAttribute;
  private readonly prevWheelContact: Array<{ valid: boolean; pos: THREE.Vector3; right: THREE.Vector3 }> = [
    { valid: false, pos: new THREE.Vector3(), right: new THREE.Vector3() },
    { valid: false, pos: new THREE.Vector3(), right: new THREE.Vector3() },
    { valid: false, pos: new THREE.Vector3(), right: new THREE.Vector3() },
    { valid: false, pos: new THREE.Vector3(), right: new THREE.Vector3() },
  ];

  private emitAccum = 0;

  constructor(scene: THREE.Scene, textures: ProceduralTextureSet) {
    // 1. Tire smoke / spray Points system
    const positions = new Float32Array(this.maxSmoke * 3);
    const colors = new Float32Array(this.maxSmoke * 3);
    for (let i = 0; i < this.maxSmoke; i++) {
      positions[i * 3 + 1] = -9999;
      this.smokeParticles.push({
        active: false,
        pos: new THREE.Vector3(0, -9999, 0),
        vel: new THREE.Vector3(),
        age: 0,
        life: 1,
        startSize: 0.4,
        endSize: 2.0,
        baseAlpha: 0.4,
        tint: new THREE.Color(0xe2e8f0),
      });
    }

    this.smokeGeo = new THREE.BufferGeometry();
    this.smokePosAttr = new THREE.BufferAttribute(positions, 3);
    this.smokeColAttr = new THREE.BufferAttribute(colors, 3);
    this.smokeGeo.setAttribute('position', this.smokePosAttr);
    this.smokeGeo.setAttribute('color', this.smokeColAttr);

    this.smokeMat = new THREE.PointsMaterial({
      size: 2.3,
      map: textures.smokeSprite,
      vertexColors: true,
      transparent: true,
      opacity: 0.42,
      depthWrite: false,
      blending: THREE.NormalBlending,
      sizeAttenuation: true,
    });
    this.smokePoints = new THREE.Points(this.smokeGeo, this.smokeMat);
    this.smokePoints.frustumCulled = false;
    scene.add(this.smokePoints);

    // 2. Skid mark ribbon mesh (4 verts + 6 indices per quad)
    const vCount = this.maxSkidQuads * 4;
    const iCount = this.maxSkidQuads * 6;
    const skidPos = new Float32Array(vCount * 3);
    const skidCol = new Float32Array(vCount * 3);
    const skidIdx = new Uint16Array(iCount);

    for (let q = 0; q < this.maxSkidQuads; q++) {
      const vBase = q * 4;
      const iBase = q * 6;
      skidIdx[iBase] = vBase;
      skidIdx[iBase + 1] = vBase + 1;
      skidIdx[iBase + 2] = vBase + 2;
      skidIdx[iBase + 3] = vBase;
      skidIdx[iBase + 4] = vBase + 2;
      skidIdx[iBase + 5] = vBase + 3;
    }

    this.skidGeo = new THREE.BufferGeometry();
    this.skidPosAttr = new THREE.BufferAttribute(skidPos, 3);
    this.skidColAttr = new THREE.BufferAttribute(skidCol, 3);
    this.skidGeo.setAttribute('position', this.skidPosAttr);
    this.skidGeo.setAttribute('color', this.skidColAttr);
    this.skidGeo.setIndex(new THREE.BufferAttribute(skidIdx, 1));

    const skidMat = new THREE.MeshBasicMaterial({
      vertexColors: true,
      transparent: true,
      opacity: 0.62,
      depthWrite: false,
      polygonOffset: true,
      polygonOffsetFactor: -2,
      polygonOffsetUnits: -2,
      side: THREE.DoubleSide,
    });

    this.skidMesh = new THREE.Mesh(this.skidGeo, skidMat);
    this.skidMesh.frustumCulled = false;
    scene.add(this.skidMesh);
  }

  private spawnSmoke(
    x: number,
    y: number,
    z: number,
    vx: number,
    vy: number,
    vz: number,
    isWet: boolean,
    isDust: boolean,
    intensity: number
  ): void {
    const p = this.smokeParticles[this.smokeCursor];
    this.smokeCursor = (this.smokeCursor + 1) % this.maxSmoke;

    p.active = true;
    p.pos.set(x + (Math.random() - 0.5) * 0.2, y + 0.16, z + (Math.random() - 0.5) * 0.2);
    p.vel.set(
      vx * 0.25 + (Math.random() - 0.5) * 1.4,
      vy + 0.8 + Math.random() * 1.3,
      vz * 0.25 + (Math.random() - 0.5) * 1.4
    );
    p.age = 0;
    p.life = isWet ? 0.55 + Math.random() * 0.3 : 1.05 + Math.random() * 0.65;
    p.baseAlpha = Math.min(1, intensity);

    if (isDust) {
      p.tint.setHex(0xb8865c);
    } else if (isWet) {
      p.tint.setHex(0xdbeafe);
    } else {
      p.tint.setHex(0xe5e7eb);
    }
  }

  private emitSkidQuad(
    p0: THREE.Vector3,
    p1: THREE.Vector3,
    right: THREE.Vector3,
    halfWidth: number,
    darkness: number
  ): void {
    const q = this.skidQuadCursor;
    this.skidQuadCursor = (this.skidQuadCursor + 1) % this.maxSkidQuads;

    const vBase = q * 4;
    const posArr = this.skidPosAttr.array as Float32Array;
    const colArr = this.skidColAttr.array as Float32Array;

    const offset = 0.018;
    const setVert = (idx: number, vx: number, vy: number, vz: number, shade: number) => {
      posArr[idx * 3] = vx;
      posArr[idx * 3 + 1] = vy + offset;
      posArr[idx * 3 + 2] = vz;
      colArr[idx * 3] = shade;
      colArr[idx * 3 + 1] = shade;
      colArr[idx * 3 + 2] = shade;
    };

    const shade = THREE.MathUtils.clamp(0.18 - darkness * 0.15, 0.02, 0.18);
    setVert(vBase, p0.x - right.x * halfWidth, p0.y - right.y * halfWidth, p0.z - right.z * halfWidth, shade);
    setVert(vBase + 1, p0.x + right.x * halfWidth, p0.y + right.y * halfWidth, p0.z + right.z * halfWidth, shade);
    setVert(vBase + 2, p1.x + right.x * halfWidth, p1.y + right.y * halfWidth, p1.z + right.z * halfWidth, shade);
    setVert(vBase + 3, p1.x - right.x * halfWidth, p1.y - right.y * halfWidth, p1.z - right.z * halfWidth, shade);

    this.skidPosAttr.needsUpdate = true;
    this.skidColAttr.needsUpdate = true;
  }

  public onOriginShift(shift: THREE.Vector3): void {
    for (const p of this.smokeParticles) {
      if (p.active) p.pos.sub(shift);
    }
    const posArr = this.skidPosAttr.array as Float32Array;
    for (let i = 0; i < posArr.length; i += 3) {
      posArr[i] -= shift.x;
      posArr[i + 1] -= shift.y;
      posArr[i + 2] -= shift.z;
    }
    this.skidPosAttr.needsUpdate = true;
    for (const prev of this.prevWheelContact) {
      if (prev.valid) prev.pos.sub(shift);
    }
  }

  public clearSkids(): void {
    const posArr = this.skidPosAttr.array as Float32Array;
    posArr.fill(0);
    this.skidPosAttr.needsUpdate = true;
    for (const prev of this.prevWheelContact) prev.valid = false;
  }

  public update(
    dt: number,
    wheels: [WheelTelemetry, WheelTelemetry, WheelTelemetry, WheelTelemetry],
    carVel: THREE.Vector3,
    carQuat: THREE.Quaternion,
    speedMs: number
  ): void {
    this.emitAccum += dt;
    const shouldEmitSmoke = this.emitAccum >= 0.025;
    if (shouldEmitSmoke) this.emitAccum = 0;

    const carRight = new THREE.Vector3(1, 0, 0).applyQuaternion(carQuat);

    for (let i = 0; i < 4; i++) {
      const w = wheels[i];
      const prev = this.prevWheelContact[i];

      if (!w.grounded) {
        prev.valid = false;
        continue;
      }

      const slipIntensity = Math.max(
        Math.max(0, (Math.abs(w.slipAngleDeg) - 8) / 22),
        Math.max(0, (Math.abs(w.slipRatio) - 0.16) / 0.55)
      );
      const isWet = w.surface === 'wet_asphalt';
      const isDust = w.surface === 'offroad';

      // Emit tire smoke / wet spray / offroad dust only when moving or spinning wheels
      const wheelSpinningFast = Math.abs(w.angularVelocity) * 0.35 > 7.5;
      if (
        shouldEmitSmoke &&
        (speedMs > 5.5 || wheelSpinningFast) &&
        (slipIntensity > 0.18 || (isWet && speedMs > 18) || (isDust && speedMs > 8))
      ) {
        const strength = isWet ? Math.min(1, speedMs / 55) : Math.max(slipIntensity, isDust ? 0.45 : 0);
        this.spawnSmoke(
          w.contactX,
          w.contactY,
          w.contactZ,
          carVel.x,
          0.35,
          carVel.z,
          isWet,
          isDust,
          strength
        );
      }

      // Emit persistent skid-mark ribbons on dry/rumble asphalt when slipping
      const curPos = new THREE.Vector3(w.contactX, w.contactY, w.contactZ);
      if (!isWet && slipIntensity > 0.22 && speedMs > 4) {
        if (prev.valid) {
          const dist = prev.pos.distanceTo(curPos);
          if (dist > 0.25 && dist < 4.5) {
            this.emitSkidQuad(prev.pos, curPos, carRight, i >= 2 ? 0.145 : 0.12, slipIntensity);
            prev.pos.copy(curPos);
            prev.right.copy(carRight);
          }
        } else {
          prev.valid = true;
          prev.pos.copy(curPos);
          prev.right.copy(carRight);
        }
      } else {
        prev.valid = false;
      }
    }

    // Advance smoke particles
    const posArr = this.smokePosAttr.array as Float32Array;
    const colArr = this.smokeColAttr.array as Float32Array;
    for (let i = 0; i < this.maxSmoke; i++) {
      const p = this.smokeParticles[i];
      if (!p.active) {
        posArr[i * 3 + 1] = -9999;
        continue;
      }
      p.age += dt;
      if (p.age >= p.life) {
        p.active = false;
        posArr[i * 3 + 1] = -9999;
        continue;
      }

      p.vel.multiplyScalar(Math.exp(-2.2 * dt));
      p.pos.addScaledVector(p.vel, dt);

      const fade = (1 - p.age / p.life) * p.baseAlpha;
      posArr[i * 3] = p.pos.x;
      posArr[i * 3 + 1] = p.pos.y;
      posArr[i * 3 + 2] = p.pos.z;
      colArr[i * 3] = p.tint.r * fade;
      colArr[i * 3 + 1] = p.tint.g * fade;
      colArr[i * 3 + 2] = p.tint.b * fade;
    }

    this.smokePosAttr.needsUpdate = true;
    this.smokeColAttr.needsUpdate = true;
  }

  public dispose(): void {
    this.smokeGeo.dispose();
    this.smokeMat.dispose();
    this.skidGeo.dispose();
    (this.skidMesh.material as THREE.Material).dispose();
  }
}
