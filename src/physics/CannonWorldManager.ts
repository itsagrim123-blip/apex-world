import * as CANNON from 'cannon-es';
import type * as THREE from 'three';
import type { SurfaceType } from '../types/sim';
import { CANNON_DEMO_REFERENCE_PARAMS } from './CannonPhysicsContract';

function clamp(v: number, min: number, max: number): number {
  return v < min ? min : v > max ? max : v;
}

export interface CannonWorldManagerOptions {
  gravityY?: number;
  solverIterations?: number;
  fixedTimeStep?: number;
  maxSubSteps?: number;
  contactFriction?: number;
  contactRestitution?: number;
  contactStiffness?: number;
  contactRelaxation?: number;
}

/**
 * Owns the `cannon-es` physics `World`, `SAPBroadphase`, tuned solver, surface/wheel
 * `ContactMaterial` matrix, zero-allocation road-deck seam normal smoothing, fixed-timestep
 * stepping (`1 / 90`, `maxSubSteps = 3`, clamped `dt <= 0.05`), and Floating-Origin body rebasing.
 */
export class CannonWorldManager {
  public readonly world: CANNON.World;
  public readonly broadphase: CANNON.SAPBroadphase;
  public readonly fixedTimeStep: number;
  public readonly maxSubSteps: number;

  public readonly roadMaterial: CANNON.Material;
  public readonly vergeMaterial: CANNON.Material;
  public readonly wheelMaterial: CANNON.Material;
  public readonly chassisMaterial: CANNON.Material;
  public readonly barrierMaterial: CANNON.Material;
  public readonly trafficMaterial: CANNON.Material;

  public readonly wheelRoadContact: CANNON.ContactMaterial;
  public readonly wheelVergeContact: CANNON.ContactMaterial;
  public readonly chassisRoadContact: CANNON.ContactMaterial;
  public readonly chassisBarrierContact: CANNON.ContactMaterial;
  public readonly chassisTrafficContact: CANNON.ContactMaterial;

  private readonly baseRoadFriction: number;
  private readonly baseVergeFriction: number;
  private currentRoadFrictionScale = 1.0;
  private currentVergeFrictionScale = 1.0;

  // Zero-allocation scratch vectors for road-chord seam filtering
  private readonly localUp = new CANNON.Vec3(0, 1, 0);
  private readonly tmpRoadUp = new CANNON.Vec3();
  private readonly tmpRelPos = new CANNON.Vec3();

  constructor(options: CannonWorldManagerOptions = {}) {
    const gravityY = options.gravityY ?? CANNON_DEMO_REFERENCE_PARAMS.gravityY;
    const solverIterations =
      options.solverIterations ?? CANNON_DEMO_REFERENCE_PARAMS.solverIterations;
    this.fixedTimeStep =
      options.fixedTimeStep ?? CANNON_DEMO_REFERENCE_PARAMS.fixedTimeStep;
    this.maxSubSteps =
      options.maxSubSteps ?? CANNON_DEMO_REFERENCE_PARAMS.maxSubSteps;

    this.baseRoadFriction =
      options.contactFriction ?? CANNON_DEMO_REFERENCE_PARAMS.contactFriction;
    this.baseVergeFriction = Math.max(0.42, this.baseRoadFriction * 0.72);
    const restitution =
      options.contactRestitution ?? CANNON_DEMO_REFERENCE_PARAMS.contactRestitution;
    const stiffness =
      options.contactStiffness ?? CANNON_DEMO_REFERENCE_PARAMS.contactStiffness;
    const relaxation = options.contactRelaxation ?? 3;

    this.world = new CANNON.World({
      gravity: new CANNON.Vec3(0, gravityY, 0),
      allowSleep: true,
    });
    this.broadphase = new CANNON.SAPBroadphase(this.world);
    // Road corridor streams predominantly along Z
    this.broadphase.axisIndex = 2;
    this.world.broadphase = this.broadphase;
    this.world.narrowphase.enableFrictionReduction = true;

    const solver = this.world.solver as CANNON.GSSolver;
    solver.iterations = solverIterations;
    solver.tolerance = 1e-4;

    this.roadMaterial = new CANNON.Material('road');
    this.vergeMaterial = new CANNON.Material('verge');
    this.wheelMaterial = new CANNON.Material('wheel');
    this.chassisMaterial = new CANNON.Material('chassis');
    this.barrierMaterial = new CANNON.Material('barrier');
    this.trafficMaterial = new CANNON.Material('traffic');

    this.world.defaultMaterial = this.roadMaterial;
    this.world.defaultContactMaterial.friction = this.baseRoadFriction;
    this.world.defaultContactMaterial.restitution = restitution;
    this.world.defaultContactMaterial.contactEquationStiffness = stiffness;
    this.world.defaultContactMaterial.contactEquationRelaxation = relaxation;
    this.world.defaultContactMaterial.frictionEquationStiffness = stiffness;
    this.world.defaultContactMaterial.frictionEquationRelaxation = relaxation;

    this.wheelRoadContact = new CANNON.ContactMaterial(
      this.roadMaterial,
      this.wheelMaterial,
      {
        friction: this.baseRoadFriction,
        restitution,
        contactEquationStiffness: stiffness,
        contactEquationRelaxation: relaxation,
        frictionEquationStiffness: stiffness,
        frictionEquationRelaxation: relaxation,
      }
    );
    this.wheelVergeContact = new CANNON.ContactMaterial(
      this.vergeMaterial,
      this.wheelMaterial,
      {
        friction: this.baseVergeFriction,
        restitution: 0.04,
        contactEquationStiffness: stiffness * 0.65,
        contactEquationRelaxation: 4,
        frictionEquationStiffness: stiffness * 0.65,
        frictionEquationRelaxation: 4,
      }
    );
    this.chassisRoadContact = new CANNON.ContactMaterial(
      this.roadMaterial,
      this.chassisMaterial,
      {
        friction: 0.14,
        restitution: 0.04,
        contactEquationStiffness: stiffness,
        contactEquationRelaxation: relaxation,
      }
    );
    this.chassisBarrierContact = new CANNON.ContactMaterial(
      this.barrierMaterial,
      this.chassisMaterial,
      {
        friction: 0.07,
        restitution: 0.12,
        contactEquationStiffness: stiffness,
        contactEquationRelaxation: relaxation,
      }
    );
    this.chassisTrafficContact = new CANNON.ContactMaterial(
      this.trafficMaterial,
      this.chassisMaterial,
      {
        friction: 0.22,
        restitution: 0.18,
        contactEquationStiffness: stiffness,
        contactEquationRelaxation: relaxation,
      }
    );

    this.world.addContactMaterial(this.wheelRoadContact);
    this.world.addContactMaterial(this.wheelVergeContact);
    this.world.addContactMaterial(this.chassisRoadContact);
    this.world.addContactMaterial(this.chassisBarrierContact);
    this.world.addContactMaterial(this.chassisTrafficContact);

    this.installRoadDeckSeamFilter();
  }

  /**
   * Prevents overlapped road-chord `Box` internal leading/trailing edges from generating
   * artificial backward/vertical seam kicks while preserving genuine ramp/wall contacts.
   */
  private installRoadDeckSeamFilter(): void {
    const narrowphase = this.world.narrowphase;
    const origGetContacts = narrowphase.getContacts.bind(narrowphase);
    const wheelMat = this.wheelMaterial;
    const roadMat = this.roadMaterial;
    const localUp = this.localUp;
    const roadUp = this.tmpRoadUp;
    const relPos = this.tmpRelPos;

    narrowphase.getContacts = (
      p1,
      p2,
      world,
      result,
      oldcontacts,
      frictionResult,
      frictionPool
    ) => {
      origGetContacts(p1, p2, world, result, oldcontacts, frictionResult, frictionPool);

      for (let i = 0; i < result.length; i++) {
        const c = result[i];
        const isWheelFirst = c.bi.material === wheelMat && c.bj.material === roadMat;
        const isWheelSecond = c.bj.material === wheelMat && c.bi.material === roadMat;
        if (!isWheelFirst && !isWheelSecond) continue;

        const wheelBody = isWheelFirst ? c.bi : c.bj;
        const roadBody = isWheelFirst ? c.bj : c.bi;
        roadBody.quaternion.vmult(localUp, roadUp);
        wheelBody.position.vsub(roadBody.position, relPos);

        // Only filter contacts when wheel center sits cleanly above the 1.2m chord midplane
        if (relPos.dot(roadUp) > 0.25) {
          const sign = isWheelFirst ? -1 : 1;
          const alignment = c.ni.dot(roadUp) * sign;
          if (alignment < 0.985) {
            c.enabled = false;
          }
        }
      }
    };
  }

  public addBody(body: CANNON.Body): void {
    if (!this.world.bodies.includes(body)) {
      this.world.addBody(body);
    }
  }

  public removeBody(body: CANNON.Body): void {
    if (this.world.bodies.includes(body)) {
      this.world.removeBody(body);
    }
  }

  public addConstraint(constraint: CANNON.Constraint): void {
    if (!this.world.constraints.includes(constraint)) {
      this.world.addConstraint(constraint);
    }
  }

  public removeConstraint(constraint: CANNON.Constraint): void {
    if (this.world.constraints.includes(constraint)) {
      this.world.removeConstraint(constraint);
    }
  }

  /**
   * Adjusts wheel-ground friction directly (e.g. for handbrake or aquaplaning). Zero allocations.
   */
  public setWheelFriction(friction: number): void {
    const clamped = clamp(friction, 0.08, 1.6);
    this.wheelRoadContact.friction = clamped;
    this.world.defaultContactMaterial.friction = clamped;
  }

  /**
   * Scales road and verge friction relative to baseline (`0.85` road, `~0.61` verge) for
   * rain/wetness, aquaplaning, or handbrake slip without reallocating ContactMaterials.
   */
  public setSurfaceFrictionScale(roadScale: number, offroadScale = roadScale): void {
    this.currentRoadFrictionScale = clamp(roadScale, 0.12, 1.5);
    this.currentVergeFrictionScale = clamp(offroadScale, 0.15, 1.4);
    this.wheelRoadContact.friction = this.baseRoadFriction * this.currentRoadFrictionScale;
    this.wheelVergeContact.friction = this.baseVergeFriction * this.currentVergeFrictionScale;
    this.world.defaultContactMaterial.friction = this.wheelRoadContact.friction;
  }

  public getSurfaceFrictionScale(): number {
    return this.currentRoadFrictionScale;
  }

  /**
   * Pure scalar friction multiplier lookup for surface type + surface wetness (`0..1`).
   */
  public getFrictionForSurface(surface: SurfaceType, wetness = 0): number {
    const wet = clamp(wetness, 0, 1);
    switch (surface) {
      case 'wet_asphalt':
        return this.baseRoadFriction * (0.78 - 0.18 * wet);
      case 'rumble_strip':
        return this.baseRoadFriction * (0.9 - 0.14 * wet);
      case 'offroad':
        return this.baseVergeFriction * (0.92 - 0.18 * wet);
      case 'dry_asphalt':
      default:
        return this.baseRoadFriction * (1.0 - 0.24 * wet);
    }
  }

  /**
   * Steps the physics world using fixed timestep `1 / 90` and `maxSubSteps = 3`.
   * Pass `dtSeconds` to accumulate variable frame time cleanly (clamped `<= 0.05`s), or omit for
   * an exact single fixed step (`1 / 90`). Zero heap allocations per step.
   */
  public step(dtSeconds?: number): void {
    if (dtSeconds === undefined) {
      this.world.step(this.fixedTimeStep);
      return;
    }
    if (!Number.isFinite(dtSeconds)) return;
    const clampedDt = clamp(dtSeconds, 0, 0.05);
    if (clampedDt <= 0) return;
    this.world.step(this.fixedTimeStep, clampedDt, this.maxSubSteps);
  }

  /**
   * Executes an exact integer count of fixed `1 / 90` substeps deterministically.
   */
  public stepFixed(subSteps = 1): void {
    const count = Math.max(0, Math.floor(subSteps));
    for (let i = 0; i < count; i++) {
      this.world.step(this.fixedTimeStep);
    }
  }

  /**
   * Translates all non-fixed (dynamic) world bodies by `-shift` without disturbing velocities,
   * orientations, or constraints. Static/kinematic streamed world bodies are shifted by
   * `CannonRoadColliders.onOriginShift(shift)`. Zero heap allocations.
   */
  public onOriginShift(shift: THREE.Vector3): void {
    const sx = shift.x;
    const sy = shift.y;
    const sz = shift.z;
    if (!Number.isFinite(sx) || !Number.isFinite(sy) || !Number.isFinite(sz)) return;
    if (sx === 0 && sy === 0 && sz === 0) return;

    const bodies = this.world.bodies;
    for (let i = 0; i < bodies.length; i++) {
      const b = bodies[i];
      if (b.type === CANNON.Body.STATIC || b.type === CANNON.Body.KINEMATIC || b.mass <= 0) {
        continue;
      }
      b.position.x -= sx;
      b.position.y -= sy;
      b.position.z -= sz;

      b.previousPosition.x -= sx;
      b.previousPosition.y -= sy;
      b.previousPosition.z -= sz;

      b.interpolatedPosition.x -= sx;
      b.interpolatedPosition.y -= sy;
      b.interpolatedPosition.z -= sz;

      b.initPosition.x -= sx;
      b.initPosition.y -= sy;
      b.initPosition.z -= sz;

      b.aabbNeedsUpdate = true;
      b.updateAABB();
    }

    this.broadphase.dirty = true;
  }
}
