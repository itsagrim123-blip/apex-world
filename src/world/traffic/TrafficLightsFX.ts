import * as THREE from 'three';
import type { TrafficMaterialBundle } from './TrafficMaterials';
import type { NPCVehicleModelSpec } from './TrafficTypes';

export interface VehicleLightsState {
  lightsOn: boolean;
  braking: boolean;
  flash: boolean;
  blinkOn: boolean;
  signalSide: -1 | 0 | 1;
  hazard: boolean;
  inTunnel: boolean;
  distSq: number;
  /** Optional LOD tier: 'near' (<=75m), 'mid' (75m..fullDetailRadius), or 'proxy' (>fullDetailRadius). */
  lodTier?: 'near' | 'mid' | 'proxy';
  /** Optional road-grounded transform for asphalt pools so chassis pitch/roll never dips light pools into asphalt. */
  roadTransform?: THREE.Matrix4;
}

const POOL_CULL_DIST_M = 240;
const POOL_CULL_DIST_SQ = POOL_CULL_DIST_M * POOL_CULL_DIST_M;
const POOL_FADE_START_M = 192;

/**
 * Builds a normalized unit convex circular projector optic pointing toward -Z
 * so scaling by (w, h, depth) creates crisp circular or oval multi-step projector cores.
 */
function createProjectorCoreGeometry(): THREE.BufferGeometry {
  const profile = [
    new THREE.Vector2(0.49, -0.46),
    new THREE.Vector2(0.5, -0.15),
    new THREE.Vector2(0.47, 0.14),
    new THREE.Vector2(0.36, 0.34),
    new THREE.Vector2(0.18, 0.46),
    new THREE.Vector2(0.0, 0.5),
  ];
  const geo = new THREE.LatheGeometry(profile, 12);
  // Revolve axis +Y -> -Z so the convex lens faces forward (-Z)
  geo.rotateX(-Math.PI / 2);
  geo.computeVertexNormals();
  return geo;
}

/**
 * Builds a normalized unit chamfered 3D light-blade geometry spanning [-0.5, 0.5]^3
 * for DRL strips, sculpted taillight blades, 3rd brake lights, and turn-signal housings.
 */
function createChamferedLightBladeGeometry(): THREE.BufferGeometry {
  const w = 0.84;
  const h = 0.84;
  const hw = w * 0.5;
  const hh = h * 0.5;
  const c = 0.08;

  const shape = new THREE.Shape();
  shape.moveTo(-hw + c, -hh);
  shape.lineTo(hw - c, -hh);
  shape.lineTo(hw, -hh + c);
  shape.lineTo(hw, hh - c);
  shape.lineTo(hw - c, hh);
  shape.lineTo(-hw + c, hh);
  shape.lineTo(-hw, hh - c);
  shape.lineTo(-hw, -hh + c);
  shape.closePath();

  const geo = new THREE.ExtrudeGeometry(shape, {
    depth: 0.84,
    bevelEnabled: true,
    bevelThickness: 0.08,
    bevelSize: 0.08,
    bevelSegments: 1,
    curveSegments: 1,
  });
  geo.center();
  geo.computeBoundingBox();
  if (geo.boundingBox) {
    const sx = geo.boundingBox.max.x - geo.boundingBox.min.x;
    const sy = geo.boundingBox.max.y - geo.boundingBox.min.y;
    const sz = geo.boundingBox.max.z - geo.boundingBox.min.z;
    geo.scale(1 / Math.max(1e-4, sx), 1 / Math.max(1e-4, sy), 1 / Math.max(1e-4, sz));
  }
  geo.computeVertexNormals();
  return geo;
}

function isWarmHalogenClass(spec: NPCVehicleModelSpec): boolean {
  return spec.id === 'retro_coupe' || spec.id === 'box_truck' || spec.id === 'semi_trailer';
}

/**
 * Pooled instanced renderer for all NPC automotive optics, 1.5 Hz turn/hazard signals,
 * commercial clearance markers, and distance-culled asphalt ground light pools.
 */
export class TrafficLightsFX {
  public readonly container = new THREE.Group();

  private readonly materials: TrafficMaterialBundle;
  private readonly projectorGeo: THREE.BufferGeometry;
  private readonly bladeGeo: THREE.BufferGeometry;
  private readonly markerGeo: THREE.BufferGeometry;
  private readonly poolGeo: THREE.BufferGeometry;

  private readonly projectorInst: THREE.InstancedMesh;
  private readonly drlInst: THREE.InstancedMesh;
  private readonly taillightInst: THREE.InstancedMesh;
  private readonly turnSignalInst: THREE.InstancedMesh;
  private readonly markerInst: THREE.InstancedMesh;
  private readonly headlightPoolInst: THREE.InstancedMesh;
  private readonly taillightPoolInst: THREE.InstancedMesh;

  private readonly maxProjectors: number;
  private readonly maxDrls: number;
  private readonly maxTaillights: number;
  private readonly maxSignals: number;
  private readonly maxMarkers: number;
  private readonly maxPools: number;

  private projectorCount = 0;
  private drlCount = 0;
  private taillightCount = 0;
  private signalCount = 0;
  private markerCount = 0;
  private hlPoolCount = 0;
  private tlPoolCount = 0;
  private mobileSimplify = false;

  public setMobileSimplify(simplify: boolean): void {
    this.mobileSimplify = simplify;
    if (simplify) {
      this.projectorInst.visible = false;
      this.markerInst.visible = false;
      this.headlightPoolInst.visible = false;
      this.taillightPoolInst.visible = false;
    }
  }

  private nightFactor = 0;
  private wetness = 0;
  private globalPoolEnv = 0;

  // Scratch math objects (zero allocations per frame)
  private readonly tmpPos = new THREE.Vector3();
  private readonly tmpScale = new THREE.Vector3();
  private readonly tmpQuat = new THREE.Quaternion();
  private readonly tmpEuler = new THREE.Euler(0, 0, 0, 'YXZ');
  private readonly tmpMat = new THREE.Matrix4();
  private readonly tmpColor = new THREE.Color();

  constructor(materials: TrafficMaterialBundle, maxVehicles = 48) {
    this.container.name = 'trafficLightsFX';
    this.materials = materials;

    this.projectorGeo = createProjectorCoreGeometry();
    this.bladeGeo = createChamferedLightBladeGeometry();
    this.markerGeo = new THREE.SphereGeometry(1, 8, 6);
    this.poolGeo = new THREE.PlaneGeometry(1, 1);
    this.poolGeo.rotateX(-Math.PI / 2);

    this.maxProjectors = maxVehicles * 4;
    this.maxDrls = maxVehicles * 4;
    this.maxTaillights = maxVehicles * 8;
    this.maxSignals = maxVehicles * 8;
    this.maxMarkers = maxVehicles * 18;
    this.maxPools = maxVehicles;

    this.projectorInst = this.createPool(this.projectorGeo, materials.headlightCoreMat, this.maxProjectors, true);
    this.drlInst = this.createPool(this.bladeGeo, materials.headlightCoreMat, this.maxDrls, true);
    this.taillightInst = this.createPool(this.bladeGeo, materials.taillightCoreMat, this.maxTaillights, true);
    this.turnSignalInst = this.createPool(this.bladeGeo, materials.turnSignalCoreMat, this.maxSignals, false);
    this.markerInst = this.createPool(this.markerGeo, materials.markerCoreMat, this.maxMarkers, true);

    this.headlightPoolInst = this.createPool(this.poolGeo, materials.headlightPoolMat, this.maxPools, true);
    this.headlightPoolInst.renderOrder = 2;

    this.taillightPoolInst = this.createPool(this.poolGeo, materials.taillightPoolMat, this.maxPools, true);
    this.taillightPoolInst.renderOrder = 2;
  }

  private createPool(
    geo: THREE.BufferGeometry,
    mat: THREE.Material,
    capacity: number,
    withInstanceColor: boolean
  ): THREE.InstancedMesh {
    const im = new THREE.InstancedMesh(geo, mat, capacity);
    im.count = 0;
    im.visible = false;
    im.frustumCulled = false;
    im.castShadow = false;
    im.receiveShadow = false;
    if (withInstanceColor) {
      im.setColorAt(0, new THREE.Color(1, 1, 1));
    }
    this.container.add(im);
    return im;
  }

  public beginFrame(nightFactor: number, wetness: number): void {
    this.nightFactor = THREE.MathUtils.clamp(nightFactor, 0, 1);
    this.wetness = THREE.MathUtils.clamp(wetness, 0, 1);

    const nightEnv = THREE.MathUtils.smoothstep(this.nightFactor, 0.18, 0.72);
    const wetEnv = THREE.MathUtils.smoothstep(this.wetness, 0.16, 0.75) * 0.52;
    this.globalPoolEnv = Math.max(nightEnv, wetEnv);

    this.materials.headlightPoolMat.opacity = THREE.MathUtils.clamp(
      0.16 + this.nightFactor * 0.18 + this.wetness * 0.08,
      0.14,
      0.38
    );
    this.materials.taillightPoolMat.opacity = THREE.MathUtils.clamp(
      0.16 + this.nightFactor * 0.16 + this.wetness * 0.08,
      0.14,
      0.34
    );

    this.projectorCount = 0;
    this.drlCount = 0;
    this.taillightCount = 0;
    this.signalCount = 0;
    this.markerCount = 0;
    this.hlPoolCount = 0;
    this.tlPoolCount = 0;
  }

  public appendVehicleLights(
    vehicleTransform: THREE.Matrix4,
    spec: NPCVehicleModelSpec,
    state: VehicleLightsState
  ): void {
    const lightsActive = state.lightsOn || this.nightFactor > 0.25 || state.inTunnel || this.wetness > 0.22;
    const warmHalogen = isWarmHalogenClass(spec);
    const lodTier = state.lodTier ?? 'near';
    const isNear = lodTier === 'near' && !this.mobileSimplify;
    const isProxy = lodTier === 'proxy';

    // 1. Sculpted circular/oval multi-element headlight projector cores (near full-detail only)
    if (isNear) {
      const projBoost = state.flash ? 4.6 : lightsActive ? 2.85 : 0.62;
      if (warmHalogen) {
        if (state.flash) {
          this.tmpColor.setRGB(projBoost * 1.0, projBoost * 0.94, projBoost * 0.8);
        } else {
          this.tmpColor.setRGB(projBoost * 1.0, projBoost * 0.89, projBoost * 0.66);
        }
      } else {
        this.tmpColor.setRGB(projBoost * 0.94, projBoost * 0.98, projBoost * 1.08);
      }

      const projectors = spec.headlightProjectors;
      for (let i = 0; i < projectors.length && this.projectorCount < this.maxProjectors; i++) {
        const p = projectors[i];
        const depth = Math.max(0.035, Math.min(p.w, p.h) * 0.42);
        this.tmpPos.set(p.x, p.y, p.z);
        this.tmpEuler.set(0, p.ry ?? 0, 0, 'YXZ');
        this.tmpQuat.setFromEuler(this.tmpEuler);
        this.tmpScale.set(p.w, p.h, depth);
        this.tmpMat.compose(this.tmpPos, this.tmpQuat, this.tmpScale).premultiply(vehicleTransform);
        this.projectorInst.setMatrixAt(this.projectorCount, this.tmpMat);
        this.projectorInst.setColorAt(this.projectorCount, this.tmpColor);
        this.projectorCount++;
      }
    }

    // 2. Sharp daytime running light (DRL) strips (skipped on proxy in daytime to save tris)
    if (!isProxy || lightsActive || state.flash) {
      const drlBoost = state.flash ? 3.8 : lightsActive ? 2.35 : 1.45;
      if (warmHalogen) {
        this.tmpColor.setRGB(drlBoost * 1.0, drlBoost * 0.9, drlBoost * 0.68);
      } else {
        this.tmpColor.setRGB(drlBoost * 0.95, drlBoost * 0.99, drlBoost * 1.06);
      }

      const drls = spec.drlStrips;
      for (let i = 0; i < drls.length && this.drlCount < this.maxDrls; i++) {
        const drl = drls[i];
        this.tmpPos.set(drl.x, drl.y, drl.z);
        this.tmpEuler.set(0, drl.ry ?? 0, drl.rz ?? 0, 'YXZ');
        this.tmpQuat.setFromEuler(this.tmpEuler);
        this.tmpScale.set(drl.w, drl.h, drl.d ?? 0.042);
        this.tmpMat.compose(this.tmpPos, this.tmpQuat, this.tmpScale).premultiply(vehicleTransform);
        this.drlInst.setMatrixAt(this.drlCount, this.tmpMat);
        this.drlInst.setColorAt(this.drlCount, this.tmpColor);
        this.drlCount++;
      }
    }

    // 3. Sculpted crimson taillight LED blades + high-mount center 3rd brake light
    if (!isProxy || lightsActive || state.braking) {
      if (state.braking) {
        this.tmpColor.setRGB(4.3, 0.22, 0.14);
      } else if (lightsActive) {
        this.tmpColor.setRGB(1.65, 0.065, 0.055);
      } else {
        this.tmpColor.setRGB(0.38, 0.025, 0.025);
      }

      const tails = spec.taillightBlades;
      for (let i = 0; i < tails.length && this.taillightCount < this.maxTaillights; i++) {
        const tl = tails[i];
        this.tmpPos.set(tl.x, tl.y, tl.z);
        this.tmpEuler.set(0, tl.ry ?? 0, tl.rz ?? 0, 'YXZ');
        this.tmpQuat.setFromEuler(this.tmpEuler);
        this.tmpScale.set(tl.w, tl.h, tl.d ?? 0.045);
        this.tmpMat.compose(this.tmpPos, this.tmpQuat, this.tmpScale).premultiply(vehicleTransform);
        this.taillightInst.setMatrixAt(this.taillightCount, this.tmpMat);
        this.taillightInst.setColorAt(this.taillightCount, this.tmpColor);
        this.taillightCount++;
      }

      if (!isProxy && state.braking && this.taillightCount < this.maxTaillights) {
        const chmsl = spec.thirdBrakeLight;
        this.tmpPos.set(chmsl.x, chmsl.y, chmsl.z);
        this.tmpEuler.set(0, chmsl.ry ?? 0, chmsl.rz ?? 0, 'YXZ');
        this.tmpQuat.setFromEuler(this.tmpEuler);
        this.tmpScale.set(chmsl.w, chmsl.h, chmsl.d ?? 0.045);
        this.tmpMat.compose(this.tmpPos, this.tmpQuat, this.tmpScale).premultiply(vehicleTransform);
        this.taillightInst.setMatrixAt(this.taillightCount, this.tmpMat);
        this.tmpColor.setRGB(4.6, 0.24, 0.15);
        this.taillightInst.setColorAt(this.taillightCount, this.tmpColor);
        this.taillightCount++;
      }
    }

    // 4. 1.5 Hz blinking amber turn signals (front corners, side mirrors, rear clusters)
    if (!isProxy && state.blinkOn && (state.hazard || state.signalSide !== 0)) {
      const signals = spec.turnSignals;
      this.tmpQuat.identity();
      for (let i = 0; i < signals.length && this.signalCount < this.maxSignals; i++) {
        const ts = signals[i];
        if (!state.hazard && ts.side !== state.signalSide) continue;
        this.tmpPos.set(ts.x, ts.y, ts.z);
        this.tmpScale.set(ts.w, ts.h, ts.d);
        this.tmpMat.compose(this.tmpPos, this.tmpQuat, this.tmpScale).premultiply(vehicleTransform);
        this.turnSignalInst.setMatrixAt(this.signalCount++, this.tmpMat);
      }
    }

    // 5. Commercial roof / trailer clearance marker LEDs (near full-detail only)
    const markers = spec.clearanceMarkers;
    if (isNear && markers && markers.length > 0) {
      const markerBoost = lightsActive ? 2.65 : 0.48;
      this.tmpQuat.identity();
      for (let i = 0; i < markers.length && this.markerCount < this.maxMarkers; i++) {
        const m = markers[i];
        this.tmpPos.set(m.x, m.y, m.z);
        this.tmpScale.set(m.radius, m.radius, m.radius);
        this.tmpMat.compose(this.tmpPos, this.tmpQuat, this.tmpScale).premultiply(vehicleTransform);
        this.markerInst.setMatrixAt(this.markerCount, this.tmpMat);
        if (m.isRed) {
          this.tmpColor.setRGB(markerBoost * 1.15, markerBoost * 0.08, markerBoost * 0.06);
        } else {
          this.tmpColor.setRGB(markerBoost * 1.15, markerBoost * 0.62, markerBoost * 0.06);
        }
        this.markerInst.setColorAt(this.markerCount, this.tmpColor);
        this.markerCount++;
      }
    }

    // 6. Distance-culled asphalt headlight & taillight ground pools (disabled on proxy & mobile)
    if (!isProxy && !this.mobileSimplify && state.distSq <= POOL_CULL_DIST_SQ) {
      const dist = Math.sqrt(Math.max(0, state.distSq));
      const distFade = 1 - THREE.MathUtils.smoothstep(dist, POOL_FADE_START_M, POOL_CULL_DIST_M);
      if (distFade > 0.005) {
        const poolBaseTransform = state.roadTransform ?? vehicleTransform;
        const isCommercial = spec.id === 'box_truck' || spec.id === 'semi_trailer';

        // Forward headlight asphalt pool
        if ((lightsActive || state.flash) && this.hlPoolCount < this.maxPools) {
          let env = state.inTunnel
            ? Math.max(this.globalPoolEnv, 0.8)
            : lightsActive
              ? Math.max(this.globalPoolEnv, 0.46)
              : this.globalPoolEnv;
          if (state.flash) env = Math.max(env, 0.82) * 1.48;
          const strength = env * distFade;

          if (strength > 0.015) {
            const poolW = Math.max(3.6, spec.halfWidth * 3.45);
            const poolL = isCommercial ? 14.4 : 11.4;
            this.tmpPos.set(0, 0.017, -spec.halfLength - poolL * 0.46);
            this.tmpQuat.identity();
            this.tmpScale.set(poolW, 1, poolL);
            this.tmpMat.compose(this.tmpPos, this.tmpQuat, this.tmpScale).premultiply(poolBaseTransform);
            this.headlightPoolInst.setMatrixAt(this.hlPoolCount, this.tmpMat);
            if (warmHalogen && !state.flash) {
              this.tmpColor.setRGB(strength * 1.05, strength * 0.94, strength * 0.72);
            } else {
              this.tmpColor.setRGB(strength, strength, strength);
            }
            this.headlightPoolInst.setColorAt(this.hlPoolCount, this.tmpColor);
            this.hlPoolCount++;
          }
        }

        // Rear crimson taillight & brake bounce asphalt pool (enabled when lightsActive)
        if (lightsActive && this.tlPoolCount < this.maxPools) {
          let env = state.inTunnel
            ? Math.max(this.globalPoolEnv, 0.82)
            : Math.max(this.globalPoolEnv, 0.46);
          if (state.braking) env = Math.max(env, 0.52) * 1.68;
          const strength = env * distFade;

          if (strength > 0.015) {
            const poolW = Math.max(2.6, spec.halfWidth * 2.55);
            const poolL = isCommercial ? 3.4 : 2.6;
            this.tmpPos.set(0, 0.017, spec.halfLength + poolL * 0.36);
            this.tmpQuat.identity();
            this.tmpScale.set(poolW, 1, poolL);
            this.tmpMat.compose(this.tmpPos, this.tmpQuat, this.tmpScale).premultiply(poolBaseTransform);
            this.taillightPoolInst.setMatrixAt(this.tlPoolCount, this.tmpMat);
            this.tmpColor.setRGB(strength, strength, strength);
            this.taillightPoolInst.setColorAt(this.tlPoolCount, this.tmpColor);
            this.tlPoolCount++;
          }
        }
      }
    }
  }

  public commitFrame(): void {
    if (this.mobileSimplify) {
      this.commitPool(this.projectorInst, 0);
      this.commitPool(this.drlInst, this.drlCount);
      this.commitPool(this.taillightInst, this.taillightCount);
      this.commitPool(this.turnSignalInst, this.signalCount);
      this.commitPool(this.markerInst, 0);
      this.commitPool(this.headlightPoolInst, 0);
      this.commitPool(this.taillightPoolInst, 0);
      return;
    }
    this.commitPool(this.projectorInst, this.projectorCount);
    this.commitPool(this.drlInst, this.drlCount);
    this.commitPool(this.taillightInst, this.taillightCount);
    this.commitPool(this.turnSignalInst, this.signalCount);
    this.commitPool(this.markerInst, this.markerCount);
    this.commitPool(this.headlightPoolInst, this.hlPoolCount);
    this.commitPool(this.taillightPoolInst, this.tlPoolCount);
  }

  private commitPool(im: THREE.InstancedMesh, count: number): void {
    im.count = count;
    im.visible = count > 0;
    if (count > 0) {
      im.instanceMatrix.needsUpdate = true;
      if (im.instanceColor) im.instanceColor.needsUpdate = true;
    }
  }

  public getDrawCallCount(): number {
    let calls = 0;
    if (this.projectorInst.count > 0 && this.projectorInst.visible) calls++;
    if (this.drlInst.count > 0 && this.drlInst.visible) calls++;
    if (this.taillightInst.count > 0 && this.taillightInst.visible) calls++;
    if (this.turnSignalInst.count > 0 && this.turnSignalInst.visible) calls++;
    if (this.markerInst.count > 0 && this.markerInst.visible) calls++;
    if (this.headlightPoolInst.count > 0 && this.headlightPoolInst.visible) calls++;
    if (this.taillightPoolInst.count > 0 && this.taillightPoolInst.visible) calls++;
    return calls;
  }

  public dispose(): void {
    this.container.removeFromParent();
    this.projectorInst.dispose();
    this.drlInst.dispose();
    this.taillightInst.dispose();
    this.turnSignalInst.dispose();
    this.markerInst.dispose();
    this.headlightPoolInst.dispose();
    this.taillightPoolInst.dispose();

    this.projectorGeo.dispose();
    this.bladeGeo.dispose();
    this.markerGeo.dispose();
    this.poolGeo.dispose();
  }
}
