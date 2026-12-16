import * as THREE from 'three';
import type { WheelTelemetry } from '../../types/sim';

interface MistParticle {
  active: boolean;
  pos: THREE.Vector3;
  vel: THREE.Vector3;
  age: number;
  life: number;
  startSize: number;
  endSize: number;
  baseAlpha: number;
  rotation: number;
  spinRate: number;
  tintR: number;
  tintG: number;
  tintB: number;
  floorY: number;
}

function buildRadialMistSpriteTexture(): THREE.CanvasTexture {
  const size = 128;
  const canvas = document.createElement('canvas');
  canvas.width = size;
  canvas.height = size;
  const ctx = canvas.getContext('2d')!;
  const img = ctx.createImageData(size, size);
  const data = img.data;

  // Multi-lobe radial Gaussian puffs for soft volumetric spray mist without hard circles
  const puffs: ReadonlyArray<{ cx: number; cy: number; r: number; w: number }> = [
    { cx: 0.5, cy: 0.5, r: 0.36, w: 0.68 },
    { cx: 0.41, cy: 0.43, r: 0.27, w: 0.44 },
    { cx: 0.6, cy: 0.45, r: 0.25, w: 0.42 },
    { cx: 0.46, cy: 0.6, r: 0.26, w: 0.40 },
    { cx: 0.58, cy: 0.58, r: 0.23, w: 0.36 },
  ];

  for (let y = 0; y < size; y++) {
    const ny = (y + 0.5) / size;
    for (let x = 0; x < size; x++) {
      const nx = (x + 0.5) / size;
      const radialD = Math.hypot(nx - 0.5, ny - 0.5) * 2.0;
      const outerClip = THREE.MathUtils.smoothstep(1 - radialD, 0.02, 0.38);

      let density = 0;
      for (let i = 0; i < puffs.length; i++) {
        const pf = puffs[i];
        const dx = (nx - pf.cx) / pf.r;
        const dy = (ny - pf.cy) / pf.r;
        density += Math.exp(-(dx * dx + dy * dy) * 1.9) * pf.w;
      }

      // Deterministic fine mist breakup
      const grain =
        0.86 +
        0.14 *
          (Math.sin(nx * 29.0 + ny * 17.0) * 0.5 +
            Math.cos(nx * 43.0 - ny * 31.0) * 0.5);

      const alpha = THREE.MathUtils.clamp((density / 1.45) * outerClip * grain, 0, 1);
      const idx = (y * size + x) * 4;
      data[idx] = 236;
      data[idx + 1] = 244;
      data[idx + 2] = 252;
      data[idx + 3] = Math.round(alpha * 255);
    }
  }

  ctx.putImageData(img, 0, 0);
  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.wrapS = THREE.ClampToEdgeWrapping;
  tex.wrapT = THREE.ClampToEdgeWrapping;
  tex.needsUpdate = true;
  return tex;
}

/**
 * Pooled billboard particle system emitting billowing fine road-spray mist trails
 * behind spinning tires on wet asphalt (RL/RR thickest, FL/FR lighter) scaled by speed (> 10 m/s)
 * and surface wetness, with full Floating-Origin coordinate shifting.
 */
export class TireSpraySystem {
  private readonly maxParticles: number;
  private readonly particles: MistParticle[] = [];
  private readonly geometry: THREE.BufferGeometry;
  private readonly material: THREE.ShaderMaterial;
  private readonly points: THREE.Points;
  private readonly mistTexture: THREE.CanvasTexture;

  private readonly posAttr: THREE.BufferAttribute;
  private readonly sizeAttr: THREE.BufferAttribute;
  private readonly alphaAttr: THREE.BufferAttribute;
  private readonly rotAttr: THREE.BufferAttribute;
  private readonly tintAttr: THREE.BufferAttribute;

  private cursor = 0;
  private emitAccum = 0;

  private readonly tmpBack = new THREE.Vector3();
  private readonly tmpRight = new THREE.Vector3();
  private readonly tmpUp = new THREE.Vector3();
  private readonly baseTint = new THREE.Color(0xdce8f5);

  constructor(private readonly scene: THREE.Scene, maxParticles = 420) {
    this.maxParticles = Math.max(64, maxParticles);
    this.mistTexture = buildRadialMistSpriteTexture();

    const positions = new Float32Array(this.maxParticles * 3);
    const sizes = new Float32Array(this.maxParticles);
    const alphas = new Float32Array(this.maxParticles);
    const rotations = new Float32Array(this.maxParticles);
    const tints = new Float32Array(this.maxParticles * 3);

    for (let i = 0; i < this.maxParticles; i++) {
      positions[i * 3 + 1] = -9999;
      this.particles.push({
        active: false,
        pos: new THREE.Vector3(0, -9999, 0),
        vel: new THREE.Vector3(),
        age: 0,
        life: 0.6,
        startSize: 0.35,
        endSize: 1.6,
        baseAlpha: 0,
        rotation: 0,
        spinRate: 0,
        tintR: 1,
        tintG: 1,
        tintB: 1,
        floorY: -9999,
      });
    }

    this.posAttr = new THREE.BufferAttribute(positions, 3);
    this.sizeAttr = new THREE.BufferAttribute(sizes, 1);
    this.alphaAttr = new THREE.BufferAttribute(alphas, 1);
    this.rotAttr = new THREE.BufferAttribute(rotations, 1);
    this.tintAttr = new THREE.BufferAttribute(tints, 3);

    this.geometry = new THREE.BufferGeometry();
    this.geometry.setAttribute('position', this.posAttr);
    this.geometry.setAttribute('aSize', this.sizeAttr);
    this.geometry.setAttribute('aAlpha', this.alphaAttr);
    this.geometry.setAttribute('aRotation', this.rotAttr);
    this.geometry.setAttribute('aTint', this.tintAttr);

    const defaultH =
      typeof window !== 'undefined'
        ? window.innerHeight * Math.min(window.devicePixelRatio || 1, 1.5)
        : 900;

    this.material = new THREE.ShaderMaterial({
      transparent: true,
      depthWrite: false,
      blending: THREE.NormalBlending,
      uniforms: {
        uMistTex: { value: this.mistTexture },
        uPointScale: { value: defaultH * 0.5 },
        uBaseTint: { value: this.baseTint },
      },
      vertexShader: /* glsl */ `
        attribute float aSize;
        attribute float aAlpha;
        attribute float aRotation;
        attribute vec3 aTint;

        uniform float uPointScale;

        varying float vAlpha;
        varying float vRotation;
        varying vec3 vTint;

        void main() {
          vAlpha = aAlpha;
          vRotation = aRotation;
          vTint = aTint;

          if (aAlpha <= 0.001) {
            gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
            gl_PointSize = 0.0;
            return;
          }

          vec4 mvPosition = modelViewMatrix * vec4(position, 1.0);
          float dist = max(0.35, -mvPosition.z);
          gl_PointSize = clamp(aSize * uPointScale * projectionMatrix[1][1] / dist, 1.0, 240.0);
          gl_Position = projectionMatrix * mvPosition;
        }
      `,
      fragmentShader: /* glsl */ `
        uniform sampler2D uMistTex;
        uniform vec3 uBaseTint;

        varying float vAlpha;
        varying float vRotation;
        varying vec3 vTint;

        void main() {
          if (vAlpha <= 0.001) discard;
          vec2 p = gl_PointCoord - vec2(0.5);
          float c = cos(vRotation);
          float s = sin(vRotation);
          vec2 rotUv = vec2(p.x * c - p.y * s, p.x * s + p.y * c) + vec2(0.5);
          if (rotUv.x < 0.0 || rotUv.x > 1.0 || rotUv.y < 0.0 || rotUv.y > 1.0) discard;

          vec4 tex = texture2D(uMistTex, rotUv);
          float alpha = tex.a * vAlpha;
          if (alpha <= 0.002) discard;

          vec3 col = tex.rgb * uBaseTint * vTint;
          gl_FragColor = vec4(col, alpha);
        }
      `,
    });

    this.points = new THREE.Points(this.geometry, this.material);
    this.points.frustumCulled = false;
    this.points.renderOrder = 4;
    this.scene.add(this.points);
  }

  /**
   * Updates perspective sprite scale when the viewport resizes or renderScale changes.
   */
  public setViewportHeight(drawingBufferHeightPx: number): void {
    this.material.uniforms.uPointScale.value = Math.max(100, drawingBufferHeightPx) * 0.5;
  }

  /**
   * Adjusts mist illumination tint for time-of-day / biome ambient conditions.
   */
  public setTint(color: THREE.ColorRepresentation, nightFactor = 0): void {
    this.baseTint.set(color);
    const dim = THREE.MathUtils.lerp(1.0, 0.52, THREE.MathUtils.clamp(nightFactor, 0, 1));
    this.baseTint.multiplyScalar(dim);
  }

  public onOriginShift(shift: THREE.Vector3): void {
    const posArr = this.posAttr.array as Float32Array;
    for (let i = 0; i < this.maxParticles; i++) {
      const p = this.particles[i];
      if (!p.active) continue;
      p.pos.sub(shift);
      posArr[i * 3] = p.pos.x;
      posArr[i * 3 + 1] = p.pos.y;
      posArr[i * 3 + 2] = p.pos.z;
    }
    this.posAttr.needsUpdate = true;
  }

  public clear(): void {
    const alphaArr = this.alphaAttr.array as Float32Array;
    const posArr = this.posAttr.array as Float32Array;
    for (let i = 0; i < this.maxParticles; i++) {
      this.particles[i].active = false;
      alphaArr[i] = 0;
      posArr[i * 3 + 1] = -9999;
    }
    this.alphaAttr.needsUpdate = true;
    this.posAttr.needsUpdate = true;
  }

  private spawnMistPuff(
    wx: number,
    wy: number,
    wz: number,
    vx: number,
    vy: number,
    vz: number,
    isRear: boolean,
    speedNorm: number,
    wetness: number,
    floorY: number
  ): void {
    const p = this.particles[this.cursor];
    this.cursor = (this.cursor + 1) % this.maxParticles;

    p.active = true;
    p.pos.set(wx, wy, wz);
    p.vel.set(vx, vy, vz);
    p.age = 0;
    p.life = (isRear ? 0.52 : 0.38) + Math.random() * 0.28 + speedNorm * 0.24;
    p.startSize = (isRear ? 0.34 : 0.22) + speedNorm * 0.14;
    p.endSize = (isRear ? 1.55 : 0.95) + speedNorm * (isRear ? 1.15 : 0.65);
    p.baseAlpha = THREE.MathUtils.clamp(
      (isRear ? 0.36 : 0.16) * (0.35 + 0.65 * speedNorm) * (0.4 + 0.6 * wetness),
      0.04,
      0.46
    );
    p.rotation = Math.random() * Math.PI * 2;
    p.spinRate = (Math.random() - 0.5) * 1.8;
    const shade = 0.88 + Math.random() * 0.14;
    p.tintR = shade;
    p.tintG = shade;
    p.tintB = Math.min(1, shade * 1.03);
    p.floorY = floorY;
  }

  /**
   * Emits external water splash burst (e.g. puddle strike or coastal ocean plunge).
   */
  public emitSplashBurst(
    pos: THREE.Vector3,
    vel: THREE.Vector3,
    intensity: number
  ): void {
    const clamped = THREE.MathUtils.clamp(intensity, 0.08, 1.0);
    const count = clamped > 0.65 ? 3 : clamped > 0.32 ? 2 : 1;
    const baseFloor = pos.y - 0.12;
    for (let i = 0; i < count; i++) {
      this.spawnMistPuff(
        pos.x + (Math.random() - 0.5) * 0.28,
        pos.y + Math.random() * 0.14,
        pos.z + (Math.random() - 0.5) * 0.28,
        vel.x + (Math.random() - 0.5) * 1.4,
        vel.y + Math.random() * 1.15,
        vel.z + (Math.random() - 0.5) * 1.4,
        true,
        clamped,
        1.0,
        baseFloor
      );
    }
  }

  /**
   * Emits & advances wet-asphalt tire spray plumes behind grounded spinning wheels.
   */
  public update(
    dt: number,
    wheels: ReadonlyArray<WheelTelemetry>,
    carQuat: THREE.Quaternion,
    carSpeedMs: number,
    isWet: boolean,
    wetness: number,
    splineY?: number
  ): void {
    if (dt <= 0) return;
    const safeDt = Math.min(0.05, dt);
    const clampedWet = THREE.MathUtils.clamp(wetness, 0, 1);

    this.tmpBack.set(0, 0, 1).applyQuaternion(carQuat).normalize();
    this.tmpRight.set(1, 0, 0).applyQuaternion(carQuat).normalize();
    this.tmpUp.set(0, 1, 0).applyQuaternion(carQuat).normalize();

    const speedNorm = THREE.MathUtils.clamp((carSpeedMs - 10) / 70, 0, 1);
    const emitInterval = THREE.MathUtils.lerp(0.032, 0.011, speedNorm);
    this.emitAccum += safeDt;
    const shouldEmit = this.emitAccum >= emitInterval;
    if (shouldEmit) {
      this.emitAccum %= emitInterval;
    }

    if (shouldEmit && isWet && clampedWet > 0.04 && carSpeedMs > 10 && wheels.length >= 4) {
      for (let i = 0; i < 4; i++) {
        const w = wheels[i];
        if (!w.grounded || w.surface === 'offroad') continue;

        const isRear = w.id === 'RL' || w.id === 'RR' || i >= 2;
        // Front tires emit lighter, less frequent mist than wide rear tires
        if (!isRear && Math.random() > 0.56) continue;

        const sideSign = w.id === 'FL' || w.id === 'RL' || i === 0 || i === 2 ? -1 : 1;
        const surfMult = w.surface === 'wet_asphalt' ? 1.0 : 0.65;
        const effWet = clampedWet * surfMult;
        if (effWet <= 0.04) continue;

        const count = isRear && speedNorm > 0.42 ? 2 : 1;
        const baseFloorY = splineY !== undefined && Number.isFinite(splineY)
          ? Math.max(w.contactY, splineY)
          : w.contactY;

        for (let k = 0; k < count; k++) {
          const backOff = (isRear ? 0.34 : 0.28) + Math.random() * 0.25;
          const upOff = (isRear ? 0.14 : 0.09) + Math.random() * 0.16;
          const sideJitter = sideSign * (0.04 + Math.random() * 0.12);

          const sx = w.contactX + this.tmpBack.x * backOff + this.tmpUp.x * upOff + this.tmpRight.x * sideJitter;
          const sy = Math.max(baseFloorY + 0.05, w.contactY + upOff);
          const sz = w.contactZ + this.tmpBack.z * backOff + this.tmpUp.z * upOff + this.tmpRight.z * sideJitter;

          const wakeSpeed = carSpeedMs * (isRear ? 0.24 : 0.18) + (Math.random() - 0.3) * 2.5;
          const liftVel = (isRear ? 1.15 : 0.68) + speedNorm * (isRear ? 1.9 : 0.95) + Math.random() * 0.85;
          const latVel = sideSign * (0.45 + speedNorm * 1.15 + Math.random() * 0.65);

          const vx = this.tmpBack.x * wakeSpeed + this.tmpRight.x * latVel + this.tmpUp.x * liftVel;
          const vy = this.tmpBack.y * wakeSpeed + this.tmpRight.y * latVel + this.tmpUp.y * liftVel;
          const vz = this.tmpBack.z * wakeSpeed + this.tmpRight.z * latVel + this.tmpUp.z * liftVel;

          this.spawnMistPuff(sx, sy, sz, vx, vy, vz, isRear, speedNorm, effWet, baseFloorY + 0.04);
        }
      }
    }

    // Advance all active mist puffs
    const posArr = this.posAttr.array as Float32Array;
    const sizeArr = this.sizeAttr.array as Float32Array;
    const alphaArr = this.alphaAttr.array as Float32Array;
    const rotArr = this.rotAttr.array as Float32Array;
    const tintArr = this.tintAttr.array as Float32Array;

    const drag = Math.exp(-3.1 * safeDt);

    for (let i = 0; i < this.maxParticles; i++) {
      const p = this.particles[i];
      if (!p.active) {
        alphaArr[i] = 0;
        posArr[i * 3 + 1] = -9999;
        continue;
      }

      p.age += safeDt;
      if (p.age >= p.life) {
        p.active = false;
        alphaArr[i] = 0;
        posArr[i * 3 + 1] = -9999;
        continue;
      }

      const lifeT = p.age / p.life;
      p.vel.multiplyScalar(drag);
      p.vel.y -= 1.35 * safeDt; // Subtle gravity settling of heavier droplets
      p.pos.addScaledVector(p.vel, safeDt);

      const minFloor = p.floorY;
      if (p.pos.y < minFloor) {
        p.pos.y = minFloor;
        if (p.vel.y < 0) p.vel.y = 0;
      }

      p.rotation += p.spinRate * safeDt;

      // Fast fade-in (0..0.14) and long smooth atmospheric dissipation (0.14..1.0)
      const fadeIn = THREE.MathUtils.smoothstep(lifeT, 0, 0.14);
      const fadeOut = Math.pow(1 - lifeT, 1.45);

      posArr[i * 3] = p.pos.x;
      posArr[i * 3 + 1] = p.pos.y;
      posArr[i * 3 + 2] = p.pos.z;
      sizeArr[i] = THREE.MathUtils.lerp(p.startSize, p.endSize, Math.sqrt(lifeT));
      alphaArr[i] = p.baseAlpha * fadeIn * fadeOut;
      rotArr[i] = p.rotation;
      tintArr[i * 3] = p.tintR;
      tintArr[i * 3 + 1] = p.tintG;
      tintArr[i * 3 + 2] = p.tintB;
    }

    this.posAttr.needsUpdate = true;
    this.sizeAttr.needsUpdate = true;
    this.alphaAttr.needsUpdate = true;
    this.rotAttr.needsUpdate = true;
    this.tintAttr.needsUpdate = true;
  }

  public dispose(): void {
    this.points.removeFromParent();
    this.geometry.dispose();
    this.material.dispose();
    this.mistTexture.dispose();
  }
}
