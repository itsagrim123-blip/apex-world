import * as THREE from 'three';
import { RoadSpline, type RoadSample } from './RoadSpline';
import type { MinimapTrafficDot } from '../types/sim';
import {
  createVehicleContactShadowGroup,
  type VehicleContactShadowHandle,
} from '../engine/materials/ContactShadowSystem';

interface TrafficCar {
  id: number;
  s: number;
  laneD: number;
  targetLaneD: number;
  speedMs: number;
  cruiseSpeedMs: number;
  direction: 1 | -1; // +1 = same direction (right lanes +2.1, +5.4), -1 = oncoming (left lanes -2.1, -5.4)
  mesh: THREE.Group;
  wheels: THREE.Mesh[];
  shadow: VehicleContactShadowHandle;
  worldPos: THREE.Vector3;
  nearMissedCooldown: number;
  knockVel: THREE.Vector3;
  knockSpinY: number;
  knockTimer: number;
}

export interface TrafficStepResult {
  nearMissEvents: Array<{ speedKmh: number; pan: number }>;
  slipstreamStrength: number; // 0..1
  collisionImpulse: number;
  collisionOffset: THREE.Vector3;
  collisionVelDelta: THREE.Vector3;
  minimapDots: MinimapTrafficDot[];
}

const TRAFFIC_COLORS = [0xe2e8f0, 0x1e293b, 0x3b82f6, 0x10b981, 0xf59e0b, 0x94a3b8, 0x7c3aed];
const LANE_OFFSETS_FWD = [2.0, 5.2];
const LANE_OFFSETS_ONCOMING = [-2.0, -5.2];

interface SharedTrafficResources {
  glassMat: THREE.MeshPhysicalMaterial;
  headMat: THREE.MeshBasicMaterial;
  tailMat: THREE.MeshBasicMaterial;
  tireMat: THREE.MeshStandardMaterial;
  bodyMats: Map<number, THREE.MeshPhysicalMaterial>;
  sedanBodyGeo: THREE.BufferGeometry;
  suvBodyGeo: THREE.BufferGeometry;
  sedanCabinGeo: THREE.BufferGeometry;
  suvCabinGeo: THREE.BufferGeometry;
  wheelGeo: THREE.BufferGeometry;
  hlGeo: THREE.BufferGeometry;
  tlGeo: THREE.BufferGeometry;
}

function buildTrafficBodyGeometry(isSuv: boolean): THREE.BufferGeometry {
  const shape = new THREE.Shape();
  if (isSuv) {
    shape.moveTo(-2.18, 0.34);
    shape.lineTo(-2.14, 0.78);
    shape.lineTo(-1.35, 0.92);
    shape.lineTo(-0.75, 1.48);
    shape.lineTo(1.55, 1.46);
    shape.lineTo(2.05, 1.02);
    shape.lineTo(2.14, 0.38);
  } else {
    shape.moveTo(-2.18, 0.28);
    shape.lineTo(-2.12, 0.64);
    shape.lineTo(-1.12, 0.78);
    shape.lineTo(-0.48, 1.24);
    shape.lineTo(0.85, 1.24);
    shape.lineTo(1.75, 0.86);
    shape.lineTo(2.14, 0.74);
    shape.lineTo(2.14, 0.32);
  }
  shape.closePath();

  const bodyGeo = new THREE.ExtrudeGeometry(shape, {
    depth: 1.78,
    bevelEnabled: true,
    bevelThickness: 0.08,
    bevelSize: 0.06,
    bevelSegments: 2,
  });
  bodyGeo.translate(0, 0, -0.89);
  bodyGeo.rotateY(-Math.PI / 2); // Align profile -X -> -Z forward
  return bodyGeo;
}

function createSharedTrafficResources(): SharedTrafficResources {
  const wheelGeo = new THREE.CylinderGeometry(0.34, 0.34, 0.24, 14);
  wheelGeo.rotateZ(Math.PI / 2);

  return {
    glassMat: new THREE.MeshPhysicalMaterial({
      color: 0x0f172a,
      roughness: 0.08,
      metalness: 0.1,
      clearcoat: 1.0,
    }),
    headMat: new THREE.MeshBasicMaterial({ color: new THREE.Color(2.4, 2.5, 2.8), toneMapped: false }),
    tailMat: new THREE.MeshBasicMaterial({ color: new THREE.Color(2.8, 0.14, 0.14), toneMapped: false }),
    tireMat: new THREE.MeshStandardMaterial({ color: 0x171717, roughness: 0.8 }),
    bodyMats: new Map(),
    sedanBodyGeo: buildTrafficBodyGeometry(false),
    suvBodyGeo: buildTrafficBodyGeometry(true),
    sedanCabinGeo: new THREE.BoxGeometry(1.54, 0.34, 1.75),
    suvCabinGeo: new THREE.BoxGeometry(1.54, 0.42, 2.15),
    wheelGeo,
    hlGeo: new THREE.BoxGeometry(0.32, 0.10, 0.08),
    tlGeo: new THREE.BoxGeometry(0.38, 0.10, 0.08),
  };
}

function createTrafficMesh(
  colorHex: number,
  isSuv: boolean,
  shared: SharedTrafficResources
): { group: THREE.Group; wheels: THREE.Mesh[]; shadow: VehicleContactShadowHandle } {
  const group = new THREE.Group();

  let bodyMat = shared.bodyMats.get(colorHex);
  if (!bodyMat) {
    bodyMat = new THREE.MeshPhysicalMaterial({
      color: colorHex,
      metalness: 0.6,
      roughness: 0.25,
      clearcoat: 0.9,
      clearcoatRoughness: 0.08,
    });
    shared.bodyMats.set(colorHex, bodyMat);
  }

  const bodyMesh = new THREE.Mesh(isSuv ? shared.suvBodyGeo : shared.sedanBodyGeo, bodyMat);
  bodyMesh.castShadow = true;
  bodyMesh.receiveShadow = true;
  group.add(bodyMesh);

  // Tinted cabin glass band
  const cabin = new THREE.Mesh(isSuv ? shared.suvCabinGeo : shared.sedanCabinGeo, shared.glassMat);
  cabin.position.set(0, isSuv ? 1.18 : 1.02, 0.16);
  group.add(cabin);

  // Headlights (-Z) & Taillights (+Z)
  for (const s of [-0.66, 0.66]) {
    const hl = new THREE.Mesh(shared.hlGeo, shared.headMat);
    hl.position.set(s, isSuv ? 0.72 : 0.58, -2.18);
    group.add(hl);

    const tl = new THREE.Mesh(shared.tlGeo, shared.tailMat);
    tl.position.set(s, isSuv ? 0.84 : 0.72, 2.16);
    group.add(tl);
  }

  const wheels: THREE.Mesh[] = [];
  for (const [wx, wz] of [
    [-0.9, -1.35],
    [0.9, -1.35],
    [-0.9, 1.35],
    [0.9, 1.35],
  ]) {
    const w = new THREE.Mesh(shared.wheelGeo, shared.tireMat);
    w.position.set(wx, 0.34, wz);
    w.castShadow = true;
    group.add(w);
    wheels.push(w);
  }

  const shadow = createVehicleContactShadowGroup({
    width: 2.65,
    length: isSuv ? 5.15 : 5.05,
    opacity: 0.76,
    includeGroundBounce: false,
  });
  group.add(shadow.group);

  return { group, wheels, shadow };
}

export class TrafficManager {
  public readonly container = new THREE.Group();
  private readonly shared = createSharedTrafficResources();
  private readonly cars: TrafficCar[] = [];
  private readonly sampleTmp: RoadSample = {
    s: 0,
    pos: new THREE.Vector3(),
    tangent: new THREE.Vector3(),
    right: new THREE.Vector3(),
    normal: new THREE.Vector3(),
    bank: 0,
    isBridge: false,
    isTunnel: false,
  };

  constructor(count = 14) {
    for (let i = 0; i < count; i++) {
      const color = TRAFFIC_COLORS[i % TRAFFIC_COLORS.length];
      const isSuv = i % 3 === 0;
      const { group, wheels, shadow } = createTrafficMesh(color, isSuv, this.shared);
      this.container.add(group);
      const direction: 1 | -1 = i % 2 === 0 ? 1 : -1;
      const lanes = direction === 1 ? LANE_OFFSETS_FWD : LANE_OFFSETS_ONCOMING;
      const laneD = lanes[i % lanes.length];
      const cruiseSpeedMs = direction === 1 ? 24 + (i % 5) * 4.2 : 23 + (i % 4) * 3.8;

      this.cars.push({
        id: i,
        s: 120 + i * 38,
        laneD,
        targetLaneD: laneD,
        speedMs: cruiseSpeedMs,
        cruiseSpeedMs,
        direction,
        mesh: group,
        wheels,
        shadow,
        worldPos: new THREE.Vector3(),
        nearMissedCooldown: 0,
        knockVel: new THREE.Vector3(),
        knockSpinY: 0,
        knockTimer: 0,
      });
    }
  }

  public resetAround(playerS: number): void {
    for (let i = 0; i < this.cars.length; i++) {
      const car = this.cars[i];
      car.s = playerS + 95 + i * 34;
      const lanes = car.direction === 1 ? LANE_OFFSETS_FWD : LANE_OFFSETS_ONCOMING;
      car.laneD = lanes[i % lanes.length];
      car.targetLaneD = car.laneD;
      car.speedMs = car.cruiseSpeedMs;
      car.nearMissedCooldown = 0;
      car.knockTimer = 0;
      car.knockVel.set(0, 0, 0);
      car.knockSpinY = 0;
    }
  }

  public getObstacles(): Array<{ s: number; laneD: number; speedMs: number; direction: 1 | -1 }> {
    return this.cars.map((car) => ({
      s: car.s,
      laneD: car.laneD,
      speedMs: car.speedMs,
      direction: car.direction,
    }));
  }

  public onOriginShift(shift: THREE.Vector3): void {
    for (const car of this.cars) {
      car.worldPos.sub(shift);
      car.mesh.position.sub(shift);
    }
  }

  public update(
    dt: number,
    playerS: number,
    playerPos: THREE.Vector3,
    playerVel: THREE.Vector3,
    playerForward: THREE.Vector3,
    playerRight: THREE.Vector3,
    playerSpeedMs: number,
    spline: RoadSpline
  ): TrafficStepResult {
    const nearMissEvents: Array<{ speedKmh: number; pan: number }> = [];
    let slipstreamStrength = 0;
    let collisionImpulse = 0;
    const collisionOffset = new THREE.Vector3();
    const collisionVelDelta = new THREE.Vector3();
    const minimapDots: MinimapTrafficDot[] = [];

    const minS = Math.max(spline.getMinS() + 10, playerS - 110);
    const maxS = Math.min(spline.getMaxS() - 25, playerS + 470);

    for (let i = 0; i < this.cars.length; i++) {
      const car = this.cars[i];
      car.nearMissedCooldown = Math.max(0, car.nearMissedCooldown - dt);

      // Recycle vehicles out of active window
      if (car.s < minS || car.s > maxS) {
        car.s = car.direction === 1 ? playerS + 260 + (i % 6) * 32 : playerS + 320 + (i % 5) * 28;
        car.s = Math.min(maxS - 10, Math.max(minS + 20, car.s));
        car.knockTimer = 0;
        car.knockVel.set(0, 0, 0);
        car.knockSpinY = 0;
        car.speedMs = car.cruiseSpeedMs;
      }

      // Simple smart spacing check against other vehicles in same lane & direction
      let desiredSpeed = car.cruiseSpeedMs;
      for (let j = 0; j < this.cars.length; j++) {
        if (i === j) continue;
        const other = this.cars[j];
        if (other.direction !== car.direction) continue;
        if (Math.abs(other.laneD - car.laneD) > 1.4) continue;
        const aheadDist = (other.s - car.s) * car.direction;
        if (aheadDist > 0 && aheadDist < 32) {
          desiredSpeed = Math.min(desiredSpeed, other.speedMs * 0.92);
        }
      }

      car.speedMs = THREE.MathUtils.lerp(car.speedMs, desiredSpeed, 1 - Math.exp(-3.0 * dt));
      car.s += car.direction * car.speedMs * dt;
      car.s = Math.max(spline.getMinS() + 5, Math.min(spline.getMaxS() - 5, car.s));

      spline.sampleAtS(car.s, this.sampleTmp);
      car.worldPos
        .copy(this.sampleTmp.pos)
        .addScaledVector(this.sampleTmp.right, car.laneD);

      if (car.knockTimer > 0) {
        car.knockTimer = Math.max(0, car.knockTimer - dt);
        car.worldPos.addScaledVector(car.knockVel, dt * 1.8);
        car.knockVel.multiplyScalar(Math.exp(-3.5 * dt));
      }

      car.mesh.position.copy(car.worldPos);

      // Orient traffic car (-Z forward = direction * tangent)
      const fwd = this.sampleTmp.tangent.clone().multiplyScalar(car.direction);
      const up = this.sampleTmp.normal;
      const right = new THREE.Vector3().crossVectors(fwd, up).normalize();
      const orthoUp = new THREE.Vector3().crossVectors(right, fwd).normalize();
      const mat = new THREE.Matrix4().makeBasis(right, orthoUp, fwd.clone().negate());
      car.mesh.quaternion.setFromRotationMatrix(mat);
      if (car.knockTimer > 0) {
        car.mesh.rotateY(car.knockSpinY * (1.2 - car.knockTimer));
      }

      for (const w of car.wheels) {
        w.rotation.x -= (car.speedMs / 0.34) * dt;
      }

      // Relative vector to player for Collision, Near-Miss & Slipstream
      const rel = playerPos.clone().sub(car.worldPos);
      const distSq = rel.x * rel.x + rel.z * rel.z;

      // Minimap projection (within 240m)
      if (distSq < 240 * 240) {
        const localRight = -rel.dot(playerRight);
        const localFwd = -rel.dot(playerForward);
        minimapDots.push({
          x: THREE.MathUtils.clamp(localRight / 140, -1, 1),
          y: THREE.MathUtils.clamp(localFwd / 220, -1, 1),
          oncoming: car.direction === -1,
        });
      }

      // Collision check (capsule/bounding radius ~ 2.45m horizontal, 1.8m vertical)
      if (Math.abs(rel.y) < 1.8 && distSq < 2.55 * 2.55) {
        const dist = Math.max(0.2, Math.sqrt(distSq));
        const pushDir = new THREE.Vector3(rel.x / dist, 0, rel.z / dist);
        const overlap = 2.55 - dist;
        collisionOffset.addScaledVector(pushDir, overlap);

        const carVelWorld = fwd.clone().multiplyScalar(car.speedMs);
        const relVel = playerVel.clone().sub(carVelWorld);
        const vn = relVel.dot(pushDir);
        if (vn < 0) {
          const impulse = -vn * 0.72;
          collisionImpulse = Math.max(collisionImpulse, impulse);
          collisionVelDelta.addScaledVector(pushDir, impulse * 1.15);

          car.knockVel.addScaledVector(pushDir, -impulse * 1.4);
          car.knockSpinY = (Math.random() - 0.5) * 4.5;
          car.knockTimer = 1.2;
          car.speedMs *= 0.55;
        }
      } else if (
        car.nearMissedCooldown <= 0 &&
        Math.abs(rel.y) < 2.2 &&
        distSq < 4.5 * 4.5 &&
        playerSpeedMs > 28
      ) {
        // Near miss trigger!
        car.nearMissedCooldown = 4.0;
        const pan = THREE.MathUtils.clamp(-rel.dot(playerRight) / 3.5, -1, 1);
        nearMissEvents.push({ speedKmh: playerSpeedMs * 3.6, pan });
      }

      // Slipstream (drafting) check: behind same-direction car within 42m & ±1.7m lateral alignment
      if (car.direction === 1 && playerSpeedMs > 24) {
        const ahead = (car.s - playerS);
        if (ahead > 4.5 && ahead < 44) {
          const latGap = Math.abs(rel.dot(right));
          if (latGap < 1.85) {
            const strength = (1 - (ahead - 4.5) / 39.5) * (1 - latGap / 1.85);
            slipstreamStrength = Math.max(slipstreamStrength, strength);
          }
        }
      }
    }

    return {
      nearMissEvents,
      slipstreamStrength,
      collisionImpulse,
      collisionOffset,
      collisionVelDelta,
      minimapDots,
    };
  }

  public dispose(): void {
    this.shared.sedanBodyGeo.dispose();
    this.shared.suvBodyGeo.dispose();
    this.shared.sedanCabinGeo.dispose();
    this.shared.suvCabinGeo.dispose();
    this.shared.wheelGeo.dispose();
    this.shared.hlGeo.dispose();
    this.shared.tlGeo.dispose();
    this.shared.glassMat.dispose();
    this.shared.headMat.dispose();
    this.shared.tailMat.dispose();
    this.shared.tireMat.dispose();
    for (const mat of this.shared.bodyMats.values()) {
      mat.dispose();
    }
    this.shared.bodyMats.clear();
    for (const car of this.cars) {
      car.shadow.dispose();
    }
  }
}
