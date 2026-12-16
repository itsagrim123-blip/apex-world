import * as THREE from 'three';
import type { BiomeId, GraphicsPreset } from '../../types/sim';
import { WorldEnvironmentState } from '../WorldEnvironmentState';
import { getBiomeBlend, type BiomeWeights } from '../WorldQuery';
import { GrassSystem } from '../foliage/GrassSystem';
import { TreeSystem } from '../foliage/TreeSystem';
import { GeologySystem } from '../geology/GeologySystem';
import { PhysicalWaterSystem } from '../water/PhysicalWaterSystem';
import { MountainHorizonSystem } from './MountainHorizonSystem';
import { TerrainChunkSystem } from './TerrainChunkSystem';
import { type TerrainTextureSet } from './TerrainTextures';
import { acquireSharedWorldAssets, type SharedWorldAssetBundle } from '../SharedWorldAssets';

export type GraphicsQualityPreset = GraphicsPreset;

export interface NaturalWorldDebugStats {
  qualityPreset: GraphicsQualityPreset;
  biomePrimary: BiomeId;
  absZ: number;
  activeTerrainRows: number;
  activeTerrainTiles: number;
  highDensityTerrainTiles: number;
  disposedTerrainTiles: number;
  terrainDrawCalls: number;
  mountainDrawCalls: number;
  grassInstances: number;
  floraInstances: number;
  grassDrawCalls: number;
  treeInstances: number;
  treeDrawCalls: number;
  oceanActive: boolean;
  riverCount: number;
  puddleActive: boolean;
  waterDrawCalls: number;
  boulderInstances: number;
  logInstances: number;
  geologyDrawCalls: number;
  totalNaturalDrawCalls: number;
}

const tmpBiome: BiomeWeights = {
  coastal: 1,
  alpine: 0,
  metropolis: 0,
  desert: 0,
  primaryId: 'coastal',
  secondaryId: 'alpine',
  primaryName: '',
  blendT: 0,
  biomeProgress: 0,
  oceanFactor: 1,
  neonFactor: 0,
  curveIntensity: 0.78,
  elevationIntensity: 0.72,
};

export class NaturalWorldManager {
  public readonly container = new THREE.Group();

  public readonly textures: TerrainTextureSet;
  public readonly terrain: TerrainChunkSystem;
  public readonly mountains: MountainHorizonSystem;
  public readonly grass: GrassSystem;
  public readonly trees: TreeSystem;
  public readonly water: PhysicalWaterSystem;
  public readonly geology: GeologySystem;

  private readonly sharedAssets: SharedWorldAssetBundle;
  private activeQuality: GraphicsQualityPreset = 'high';
  private needsInitialTerrainFill = true;
  private lastAbsZ = 0;
  private lastPlayerLocalZ = Number.NaN;

  constructor(maxAnisotropy = 8) {
    this.container.name = 'NaturalWorldManager';

    this.sharedAssets = acquireSharedWorldAssets(maxAnisotropy);
    this.textures = this.sharedAssets.terrain;
    this.terrain = new TerrainChunkSystem(this.textures);
    this.mountains = new MountainHorizonSystem();
    this.grass = new GrassSystem();
    this.trees = new TreeSystem();
    this.water = new PhysicalWaterSystem(maxAnisotropy);
    this.geology = new GeologySystem(this.textures);

    this.container.add(
      this.mountains.container,
      this.terrain.container,
      this.water.container,
      this.geology.container,
      this.grass.container,
      this.trees.container
    );
  }

  public update(
    playerLocalPos: THREE.Vector3,
    cameraPos: THREE.Vector3,
    dt: number,
    qualityPreset: GraphicsQualityPreset = this.activeQuality,
    grassDensityScale = 1.0,
    grassRadiusM = 65
  ): void {
    this.activeQuality = qualityPreset;

    const worldOffset = WorldEnvironmentState.uniforms.uWorldOffset.value;
    this.lastAbsZ = cameraPos.z + worldOffset.z;

    if (Number.isNaN(this.lastPlayerLocalZ) || Math.abs(playerLocalPos.z - this.lastPlayerLocalZ) > 250) {
      this.needsInitialTerrainFill = true;
    }
    this.lastPlayerLocalZ = playerLocalPos.z;

    // On spawn/reset/teleport, stream the full terrain grid synchronously; steady driving streams smoothly
    const maxTerrainRows = this.needsInitialTerrainFill ? 12 : 2;
    this.needsInitialTerrainFill = false;

    this.terrain.update(cameraPos, maxTerrainRows);
    this.mountains.update(cameraPos);
    this.water.update(cameraPos, dt);
    this.grass.update(cameraPos, qualityPreset, grassDensityScale, grassRadiusM);
    this.trees.update(cameraPos, qualityPreset);
    this.geology.update(cameraPos, qualityPreset);
  }

  public setMobileMode(mobile: boolean): void {
    this.terrain.setMobileMode(mobile);
    this.trees.setMobileMode(mobile);
  }

  public onOriginShift(shift: THREE.Vector3): void {
    this.terrain.onOriginShift(shift);
    this.mountains.onOriginShift(shift);
    this.grass.onOriginShift(shift);
    this.trees.onOriginShift(shift);
    this.water.onOriginShift(shift);
    this.geology.onOriginShift(shift);
  }

  public reset(): void {
    this.needsInitialTerrainFill = true;
    this.terrain.reset();
    this.grass.reset();
    this.trees.reset();
    this.water.reset();
    this.geology.reset();
  }

  public getDebugStats(): NaturalWorldDebugStats {
    const tStats = this.terrain.getStats();
    const mDc = this.mountains.getDrawCalls();
    const gStats = this.grass.getStats();
    const trStats = this.trees.getStats();
    const wStats = this.water.getStats();
    const geoStats = this.geology.getStats();
    const w = getBiomeBlend(this.lastAbsZ, tmpBiome);

    const totalNaturalDrawCalls =
      tStats.drawCalls +
      mDc +
      gStats.drawCalls +
      trStats.drawCalls +
      wStats.drawCalls +
      geoStats.drawCalls;

    return {
      qualityPreset: this.activeQuality,
      biomePrimary: w.primaryId,
      absZ: this.lastAbsZ,
      activeTerrainRows: tStats.activeRows,
      activeTerrainTiles: tStats.activeTiles,
      highDensityTerrainTiles: tStats.highDensityTiles,
      disposedTerrainTiles: tStats.disposedTiles,
      terrainDrawCalls: tStats.drawCalls,
      mountainDrawCalls: mDc,
      grassInstances: gStats.grassInstances,
      floraInstances: gStats.floraInstances,
      grassDrawCalls: gStats.drawCalls,
      treeInstances: trStats.treeInstances,
      treeDrawCalls: trStats.drawCalls,
      oceanActive: wStats.oceanActive,
      riverCount: wStats.riverCount,
      puddleActive: wStats.puddleActive,
      waterDrawCalls: wStats.drawCalls,
      boulderInstances: geoStats.boulderInstances,
      logInstances: geoStats.logInstances,
      geologyDrawCalls: geoStats.drawCalls,
      totalNaturalDrawCalls,
    };
  }

  public dispose(): void {
    this.terrain.dispose();
    this.mountains.dispose();
    this.grass.dispose();
    this.trees.dispose();
    this.water.dispose();
    this.geology.dispose();
    this.sharedAssets.release();
    this.container.removeFromParent();
  }
}
