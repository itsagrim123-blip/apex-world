import * as THREE from 'three';
import type { WetAsphaltUniforms } from '../../shaders/WetAsphaltShader';
import { getRoadSampleAtZ, type WorldRoadSample } from '../WorldQuery';
import { WorldEnvironmentState } from '../WorldEnvironmentState';
import { AmbientLifeSystem } from '../ambient/AmbientLifeSystem';
import { LandmarksSystem } from '../landmarks/LandmarksSystem';
import { RoadsidePropsSystem } from '../props/RoadsidePropsSystem';
import { HighwayRoadSystem } from './HighwayRoadSystem';
import { OriginSync } from './OriginSync';

export interface BuiltWorldDebugStats {
  roadChunks: number;
  roadDrawCalls: number;
  propsDrawCalls: number;
  landmarksDrawCalls: number;
  ambientDrawCalls: number;
  totalBuiltWorldDrawCalls: number;
  activeFlagAnchors: number;
  cameraAbsZ: number;
  inTunnel: boolean;
  onBridge: boolean;
  asphaltWidthM: number;
}

/**
 * Unified Built World coordinator owning HighwayRoadSystem, RoadsidePropsSystem,
 * LandmarksSystem, and AmbientLifeSystem with Floating-Origin rebase support and
 * strict <95 combined draw-call budgeting.
 */
export class BuiltWorldManager {
  public readonly container = new THREE.Group();
  public readonly roadSystem: HighwayRoadSystem;
  public readonly propsSystem: RoadsidePropsSystem;
  public readonly landmarksSystem: LandmarksSystem;
  public readonly ambientSystem: AmbientLifeSystem;

  private readonly originSync = new OriginSync();
  private readonly tmpCameraRoadSample: WorldRoadSample = {
    absZ: 0,
    splineS: 0,
    pos: new THREE.Vector3(),
    tangent: new THREE.Vector3(0, 0, -1),
    right: new THREE.Vector3(1, 0, 0),
    normal: new THREE.Vector3(0, 1, 0),
    bankAngleRad: 0,
    asphaltWidth: 14.0,
    halfAsphaltWidth: 7.0,
    shoulderWidth: 2.2,
    vergeWidth: 1.8,
    isBridge: false,
    isTunnel: false,
    bridgeGorgeDepth: 0,
    tunnelBlend: 0,
  };

  private lastCameraAbsZ = 0;

  constructor(maxAnisotropy = 8) {
    this.container.name = 'builtWorldManager';

    this.roadSystem = new HighwayRoadSystem(maxAnisotropy);
    this.propsSystem = new RoadsidePropsSystem(maxAnisotropy, {
      concreteAlbedo: this.roadSystem.textures.concreteAlbedo,
      concreteNormal: this.roadSystem.textures.concreteNormal,
    });
    this.landmarksSystem = new LandmarksSystem();
    this.ambientSystem = new AmbientLifeSystem();
    this.ambientSystem.setMicroLifeDelegated(true);

    this.container.add(
      this.roadSystem.container,
      this.propsSystem.container,
      this.landmarksSystem.container,
      this.ambientSystem.container
    );
  }

  public get roadMaterial(): THREE.MeshPhysicalMaterial {
    return this.roadSystem.roadMaterial;
  }

  public get wetUniforms(): WetAsphaltUniforms {
    return this.roadSystem.wetUniforms;
  }

  public onOriginShift(shift: THREE.Vector3): void {
    this.originSync.recordOriginShift(shift);
    this.roadSystem.onOriginShift(shift);
    this.propsSystem.onOriginShift(shift);
    this.landmarksSystem.onOriginShift(shift);
    this.ambientSystem.onOriginShift(shift);
  }

  public reset(): void {
    this.originSync.reset();
    this.roadSystem.reset();
    this.propsSystem.reset();
    this.landmarksSystem.reset();
    this.ambientSystem.reset();
  }

  public update(
    dt: number,
    cameraPosLocal: THREE.Vector3,
    rainFactor?: number,
    timeSec?: number
  ): void {
    this.originSync.syncWithEnvironment(() => {});

    const uEnv = WorldEnvironmentState.uniforms;
    const t = timeSec ?? uEnv.uTime.value;
    const night = uEnv.uNightFactor.value;
    const rain = rainFactor ?? uEnv.uWetness.value;

    const cameraAbsZ = this.originSync.localToAbsZ(cameraPosLocal.z);
    this.lastCameraAbsZ = cameraAbsZ;
    getRoadSampleAtZ(cameraAbsZ, this.tmpCameraRoadSample);

    this.roadSystem.update(cameraAbsZ, this.tmpCameraRoadSample, rain, t);
    this.propsSystem.update(cameraAbsZ, t, night);
    this.landmarksSystem.update(cameraAbsZ, t, night);
    this.ambientSystem.update(dt, cameraPosLocal, this.landmarksSystem.getActiveFlagAnchors());
  }

  public getDebugStats(): BuiltWorldDebugStats {
    const roadDrawCalls = this.roadSystem.getDrawCallCount();
    const propsDrawCalls = this.propsSystem.getDrawCallCount();
    const landmarksDrawCalls = this.landmarksSystem.getDrawCallCount();
    const ambientDrawCalls = this.ambientSystem.getDrawCallCount();

    return {
      roadChunks: this.roadSystem.getActiveChunkCount(),
      roadDrawCalls,
      propsDrawCalls,
      landmarksDrawCalls,
      ambientDrawCalls,
      totalBuiltWorldDrawCalls:
        roadDrawCalls + propsDrawCalls + landmarksDrawCalls + ambientDrawCalls,
      activeFlagAnchors: this.landmarksSystem.getActiveFlagAnchors().length,
      cameraAbsZ: this.lastCameraAbsZ,
      inTunnel: this.tmpCameraRoadSample.isTunnel,
      onBridge: this.tmpCameraRoadSample.isBridge,
      asphaltWidthM: this.tmpCameraRoadSample.asphaltWidth,
    };
  }

  public dispose(): void {
    this.container.removeFromParent();
    this.roadSystem.dispose();
    this.propsSystem.dispose();
    this.landmarksSystem.dispose();
    this.ambientSystem.dispose();
  }
}
