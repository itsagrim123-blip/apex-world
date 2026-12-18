import * as THREE from 'three';
import { LOOK_SPEC, normalizeMaterialTextureSpaces } from '../../core/PerfAndLookSpec';
import { injectCloudShadowShader } from '../clouds/CloudWorldCoupling';
import { applyWetAsphaltShader, type WetAsphaltUniforms } from '../../shaders/WetAsphaltShader';
import {
  COASTAL_OCEAN_Y,
  getBiomeBlend,
  getRoadSampleAtZ,
  getTerrainHeight,
  type BiomeWeights,
  type TerrainSample,
  type WorldRoadSample,
} from '../WorldQuery';
import { WorldEnvironmentState } from '../WorldEnvironmentState';
import { acquireSharedWorldAssets, type SharedWorldAssetBundle } from '../SharedWorldAssets';
import { type RoadTextureBundle } from './AsphaltTextures';
import { mergeGeometryParts, type GeometryPart } from './GeomUtils';
import { OriginSync } from './OriginSync';

export const HIGHWAY_CHUNK_LENGTH_M = 200;
const CHUNK_SEGMENTS = 40; // 5m per longitudinal slice
const BEHIND_PRUNE_M = 250;
const AHEAD_STREAM_M = 1050;

interface RoadChunkRecord {
  chunkIdx: number;
  uStart: number;
  uEnd: number;
  anchorAbs: THREE.Vector3;
  group: THREE.Group;
  geometries: THREE.BufferGeometry[];
  drawCallCount: number;
}

function createEmptySample(): WorldRoadSample {
  return {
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
}

/**
 * Streams 200m photorealistic weathered asphalt highway chunks (-250m behind to +1050m ahead),
 * adaptive 14.0m 4-lane / 11.0m 2-lane Alpine geometry, alpha-feathered gravel shoulder verges,
 * and concrete box-girder bridge viaducts strictly grounded to `WorldQuery.getTerrainHeight`.
 */
export class HighwayRoadSystem {
  public readonly container = new THREE.Group();
  private readonly sharedAssets: SharedWorldAssetBundle;
  public readonly textures: RoadTextureBundle;
  public readonly roadMaterial: THREE.MeshPhysicalMaterial;
  public readonly wetUniforms: WetAsphaltUniforms;

  private readonly gravelMaterial: THREE.MeshStandardMaterial;
  private readonly concreteMaterial: THREE.MeshStandardMaterial;

  private readonly chunks = new Map<number, RoadChunkRecord>();
  private readonly originSync = new OriginSync();

  private readonly tmpSamples: WorldRoadSample[] = Array.from(
    { length: CHUNK_SEGMENTS + 1 },
    () => createEmptySample()
  );
  private readonly tmpCamSample = createEmptySample();
  private readonly tmpTerrain: TerrainSample = {
    height: 0,
    normal: new THREE.Vector3(0, 1, 0),
    slope: 0,
    moisture: 0.5,
    onRoad: false,
    outsideAsphaltDist: 0,
    roadY: 0,
    isBridge: false,
    isTunnel: false,
  };
  private readonly tmpBiome: BiomeWeights = {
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
    curveIntensity: 1,
    elevationIntensity: 1,
  };
  private readonly tmpMat = new THREE.Matrix4();
  private readonly tmpQuat = new THREE.Quaternion();
  private readonly tmpScale = new THREE.Vector3();
  private readonly tmpPos = new THREE.Vector3();
  private readonly tmpUp = new THREE.Vector3(0, 1, 0);

  constructor(maxAnisotropy = 8) {
    this.container.name = 'highwayRoadSystem';
    this.sharedAssets = acquireSharedWorldAssets(maxAnisotropy);
    this.textures = this.sharedAssets.road;

    this.roadMaterial = new THREE.MeshPhysicalMaterial({
      map: this.textures.asphaltAlbedo,
      normalMap: this.textures.asphaltNormal,
      normalScale: new THREE.Vector2(
        LOOK_SPEC.roadSurface.asphaltNormalScale,
        LOOK_SPEC.roadSurface.asphaltNormalScale
      ),
      roughnessMap: this.textures.asphaltRoughness,
      roughness: 1.0, // roughnessMap encodes exact 0.76 dry aggregate & 0.52 tire-track contrast
      metalness: 0.04,
      clearcoat: 1.0,
      clearcoatRoughness: 0.08,
      reflectivity: 0.92,
      envMapIntensity: 1.05,
    });
    this.wetUniforms = applyWetAsphaltShader(this.roadMaterial, this.textures.asphaltPuddleMask);
    injectCloudShadowShader(this.roadMaterial, 0.85);
    normalizeMaterialTextureSpaces(this.roadMaterial);

    this.gravelMaterial = new THREE.MeshStandardMaterial({
      map: this.textures.gravelAlbedo,
      normalMap: this.textures.gravelNormal,
      normalScale: new THREE.Vector2(0.85, 0.85),
      transparent: true,
      depthWrite: false,
      roughness: 0.93,
      metalness: 0.02,
      polygonOffset: true,
      polygonOffsetFactor: -1,
      polygonOffsetUnits: -1,
    });
    injectCloudShadowShader(this.gravelMaterial, 0.88);
    normalizeMaterialTextureSpaces(this.gravelMaterial);

    this.concreteMaterial = new THREE.MeshStandardMaterial({
      map: this.textures.concreteAlbedo,
      normalMap: this.textures.concreteNormal,
      normalScale: new THREE.Vector2(0.65, 0.65),
      vertexColors: true,
      roughness: 0.88,
      metalness: 0.04,
    });
    injectCloudShadowShader(this.concreteMaterial, 0.88);
    normalizeMaterialTextureSpaces(this.concreteMaterial);
  }

  public onOriginShift(shift: THREE.Vector3): void {
    this.originSync.recordOriginShift(shift);
    for (const chunk of this.chunks.values()) {
      chunk.group.position.sub(shift);
    }
  }

  public reset(): void {
    for (const chunk of this.chunks.values()) {
      this.disposeChunk(chunk);
    }
    this.chunks.clear();
    this.originSync.reset();
  }

  public getActiveChunkCount(): number {
    return this.chunks.size;
  }

  public getDrawCallCount(): number {
    let calls = 0;
    for (const chunk of this.chunks.values()) {
      if (chunk.group.visible) calls += chunk.drawCallCount;
    }
    return calls;
  }

  private mobileMode = false;

  public setMobileMode(mobile: boolean): void {
    this.mobileMode = mobile;
  }

  public update(
    cameraAbsZ: number,
    roadSampleAtCamera?: WorldRoadSample,
    rainFactor?: number,
    time?: number
  ): void {
    this.originSync.syncWithEnvironment((residual) => {
      for (const chunk of this.chunks.values()) {
        chunk.group.position.sub(residual);
      }
    });

    const uEnv = WorldEnvironmentState.uniforms;
    const elapsedTime = time ?? uEnv.uTime.value;
    const rain = THREE.MathUtils.clamp(rainFactor ?? uEnv.uWetness.value, 0, 1);
    const wetness = THREE.MathUtils.clamp(Math.max(uEnv.uWetness.value, rain > 0.05 ? 0.35 + rain * 0.65 : 0), 0, 1);

    // Sample camera road context for potential adaptive material/environment cues
    const camSample = roadSampleAtCamera ?? getRoadSampleAtZ(cameraAbsZ, this.tmpCamSample);
    const inTunnelCam = camSample.isTunnel;

    this.wetUniforms.uTime.value = elapsedTime;
    this.wetUniforms.uRainIntensity.value = THREE.MathUtils.lerp(
      this.wetUniforms.uRainIntensity.value,
      inTunnelCam ? 0 : rain,
      0.16
    );
    this.wetUniforms.uWetness.value = THREE.MathUtils.lerp(
      this.wetUniforms.uWetness.value,
      inTunnelCam ? wetness * 0.18 : wetness,
      0.16
    );
    this.wetUniforms.uStreetlightFactor.value = uEnv.uNightFactor.value;

    const w = this.wetUniforms.uWetness.value;
    const dryToWetRatio =
      LOOK_SPEC.roadSurface.asphaltWetRoughness / LOOK_SPEC.roadSurface.asphaltDryRoughness;
    this.roadMaterial.roughness = THREE.MathUtils.lerp(1.0, dryToWetRatio, w);
    this.roadMaterial.normalScale.setScalar(
      THREE.MathUtils.lerp(
        LOOK_SPEC.roadSurface.asphaltNormalScale,
        LOOK_SPEC.roadSurface.asphaltNormalScale * 0.72,
        w
      )
    );
    this.roadMaterial.envMapIntensity = THREE.MathUtils.lerp(1.05, 1.65, w);

    // Convert cameraAbsZ -> forward coordinate u = -absZ
    const cameraU = -cameraAbsZ;
    const minU = cameraU - (this.mobileMode ? 140 : BEHIND_PRUNE_M);
    const maxU = cameraU + (this.mobileMode ? 360 : AHEAD_STREAM_M);

    const minChunkIdx = Math.floor(minU / HIGHWAY_CHUNK_LENGTH_M);
    const maxChunkIdx = Math.floor(maxU / HIGHWAY_CHUNK_LENGTH_M);

    // Strictly dispose chunks >250m behind camera or outside active window
    for (const [idx, chunk] of this.chunks.entries()) {
      if (chunk.uEnd < minU || idx > maxChunkIdx + 1) {
        this.disposeChunk(chunk);
        this.chunks.delete(idx);
      }
    }

    // Stream missing 200m chunks ahead & behind
    for (let idx = minChunkIdx; idx <= maxChunkIdx; idx++) {
      if (!this.chunks.has(idx)) {
        const chunk = this.buildChunk(idx);
        this.chunks.set(idx, chunk);
        this.container.add(chunk.group);
      }
    }
  }

  private disposeChunk(chunk: RoadChunkRecord): void {
    this.container.remove(chunk.group);
    for (let i = 0; i < chunk.geometries.length; i++) {
      chunk.geometries[i].dispose();
    }
    chunk.geometries.length = 0;
  }

  private buildChunk(chunkIdx: number): RoadChunkRecord {
    const uStart = chunkIdx * HIGHWAY_CHUNK_LENGTH_M;
    const uEnd = uStart + HIGHWAY_CHUNK_LENGTH_M;
    const du = HIGHWAY_CHUNK_LENGTH_M / CHUNK_SEGMENTS;

    for (let i = 0; i <= CHUNK_SEGMENTS; i++) {
      const absZ = -(uStart + i * du);
      getRoadSampleAtZ(absZ, this.tmpSamples[i]);
    }

    const anchorAbs = this.tmpSamples[0].pos.clone();
    const group = new THREE.Group();
    group.name = `roadChunk_${chunkIdx}`;
    group.position.copy(anchorAbs).sub(this.originSync.worldOffset);

    const geometries: THREE.BufferGeometry[] = [];
    let drawCallCount = 0;

    // 1. ADAPTIVE ASPHALT ROAD RIBBON (14.0m highway <-> 11.0m Alpine pass)
    const roadGeo = this.buildRoadRibbonGeometry(uStart, du, anchorAbs);
    const roadMesh = new THREE.Mesh(roadGeo, this.roadMaterial);
    roadMesh.receiveShadow = true;
    group.add(roadMesh);
    geometries.push(roadGeo);
    drawCallCount++;

    // 2. ALPHA-FEATHERED GRAVEL SHOULDER VERGES (hugging WorldQuery.getTerrainHeight)
    const gravelGeo = this.buildGravelShoulderGeometry(du, anchorAbs);
    if (gravelGeo) {
      const gravelMesh = new THREE.Mesh(gravelGeo, this.gravelMaterial);
      gravelMesh.receiveShadow = true;
      gravelMesh.renderOrder = 1;
      group.add(gravelMesh);
      geometries.push(gravelGeo);
      drawCallCount++;
    }

    // 3. CONCRETE BRIDGE DECK FASCIAS / BOX-GIRDERS / VIADUCT PIERS & TUNNEL CURBS
    const concreteGeo = this.buildBridgeAndCurbConcreteGeometry(uStart, du, anchorAbs);
    if (concreteGeo) {
      const concreteMesh = new THREE.Mesh(concreteGeo, this.concreteMaterial);
      concreteMesh.castShadow = true;
      concreteMesh.receiveShadow = true;
      group.add(concreteMesh);
      geometries.push(concreteGeo);
      drawCallCount++;
    }

    return {
      chunkIdx,
      uStart,
      uEnd,
      anchorAbs,
      group,
      geometries,
      drawCallCount,
    };
  }

  private buildRoadRibbonGeometry(
    uStart: number,
    du: number,
    anchorAbs: THREE.Vector3
  ): THREE.BufferGeometry {
    const pos: number[] = [];
    const norm: number[] = [];
    const uv: number[] = [];
    const roadS: number[] = [];
    const idx: number[] = [];

    // 240m divides 24m (tile period) and 12m (3m dash / 9m gap) seamlessly;
    // 2000m divides 200m chunk & 40m streetlight phase seamlessly in WetAsphaltShader.
    const vStartOffset = ((uStart % 240) + 240) % 240;
    const sStartWrap = ((uStart % 2000) + 2000) % 2000;

    for (let i = 0; i <= CHUNK_SEGMENTS; i++) {
      const sp = this.tmpSamples[i];
      const lx = sp.pos.x - anchorAbs.x;
      const ly = sp.pos.y - anchorAbs.y;
      const lz = sp.pos.z - anchorAbs.z;
      const halfW = sp.halfAsphaltWidth;

      pos.push(
        lx - sp.right.x * halfW,
        ly - sp.right.y * halfW,
        lz - sp.right.z * halfW,
        lx + sp.right.x * halfW,
        ly + sp.right.y * halfW,
        lz + sp.right.z * halfW
      );
      norm.push(sp.normal.x, sp.normal.y, sp.normal.z, sp.normal.x, sp.normal.y, sp.normal.z);

      const vTile = (vStartOffset + i * du) / 24.0;
      uv.push(0, vTile, 1, vTile);

      const sVal = sStartWrap + i * du;
      roadS.push(sVal, sVal);
    }

    for (let i = 0; i < CHUNK_SEGMENTS; i++) {
      const a = i * 2;
      const b = a + 2;
      idx.push(a, a + 1, b, a + 1, b + 1, b);
    }

    const geo = new THREE.BufferGeometry();
    geo.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3));
    geo.setAttribute('normal', new THREE.Float32BufferAttribute(norm, 3));
    geo.setAttribute('uv', new THREE.Float32BufferAttribute(uv, 2));
    geo.setAttribute('aRoadS', new THREE.Float32BufferAttribute(roadS, 1));
    geo.setIndex(idx);
    geo.computeBoundingSphere();
    return geo;
  }

  private buildGravelShoulderGeometry(
    du: number,
    anchorAbs: THREE.Vector3
  ): THREE.BufferGeometry | null {
    const pos: number[] = [];
    const norm: number[] = [];
    const uv: number[] = [];
    const idx: number[] = [];

    let hasAnyQuad = false;

    for (const side of [-1, 1] as const) {
      const baseVertexOffset = pos.length / 3;
      const cols = 5;

      for (let i = 0; i <= CHUNK_SEGMENTS; i++) {
        const sp = this.tmpSamples[i];
        const lx = sp.pos.x - anchorAbs.x;
        const lz = sp.pos.z - anchorAbs.z;
        const halfW = sp.halfAsphaltWidth;
        const shW = sp.shoulderWidth;
        const vgW = sp.vergeWidth;

        // Lateral distances ordered strictly left-to-right (+right) for consistent +Y winding
        const latOffsets =
          side < 0
            ? [
                -(halfW + shW + vgW),
                -(halfW + shW),
                -(halfW + shW * 0.5),
                -(halfW + 0.14),
                -(halfW - 0.1),
              ]
            : [
                halfW - 0.1,
                halfW + 0.14,
                halfW + shW * 0.5,
                halfW + shW,
                halfW + shW + vgW,
              ];

        const uCoords = side < 0 ? [1.0, 0.58, 0.3, 0.08, 0.0] : [0.0, 0.08, 0.3, 0.58, 1.0];
        const vTile = (i * du) / 8.0;

        for (let c = 0; c < cols; c++) {
          const d = latOffsets[c];
          const absX = sp.pos.x + sp.right.x * d;
          const absZ = sp.pos.z + sp.right.z * d;
          const roadSurfaceY = sp.pos.y + sp.right.y * d;

          let vy: number;
          if ((side < 0 && c >= 3) || (side > 0 && c <= 1)) {
            // Inner asphalt-edge overlap (subtle nibble onto edge, avoiding Z-fighting)
            const isUnderEdge = (side < 0 && c === 4) || (side > 0 && c === 0);
            vy = roadSurfaceY - anchorAbs.y + (isUnderEdge ? -0.004 : 0.005);
            norm.push(sp.normal.x, sp.normal.y, sp.normal.z);
          } else {
            const terrain = getTerrainHeight(absX, absZ, this.tmpTerrain);
            const isOuterVerge = (side < 0 && c <= 1) || (side > 0 && c >= 3);
            const targetY = isOuterVerge
              ? terrain.height + 0.028
              : Math.max(terrain.height + 0.02, roadSurfaceY - 0.015);
            vy = targetY - anchorAbs.y;
            norm.push(terrain.normal.x, terrain.normal.y, terrain.normal.z);
          }

          pos.push(lx + sp.right.x * d, vy, lz + sp.right.z * d);
          uv.push(uCoords[c], vTile);
        }
      }

      for (let i = 0; i < CHUNK_SEGMENTS; i++) {
        const spA = this.tmpSamples[i];
        const spB = this.tmpSamples[i + 1];
        if (spA.isBridge || spB.isBridge || spA.isTunnel || spB.isTunnel) continue;
        hasAnyQuad = true;
        for (let c = 0; c < cols - 1; c++) {
          const a = baseVertexOffset + i * cols + c;
          const b = a + cols;
          idx.push(a, a + 1, b, a + 1, b + 1, b);
        }
      }
    }

    if (!hasAnyQuad) return null;

    const geo = new THREE.BufferGeometry();
    geo.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3));
    geo.setAttribute('normal', new THREE.Float32BufferAttribute(norm, 3));
    geo.setAttribute('uv', new THREE.Float32BufferAttribute(uv, 2));
    geo.setIndex(idx);
    geo.computeBoundingSphere();
    return geo;
  }

  private buildBridgeAndCurbConcreteGeometry(
    uStart: number,
    du: number,
    anchorAbs: THREE.Vector3
  ): THREE.BufferGeometry | null {
    const parts: GeometryPart[] = [];

    // Identify contiguous bridge runs & tunnel curb runs within this chunk
    let runStart = -1;
    for (let i = 0; i <= CHUNK_SEGMENTS; i++) {
      const sp = i < CHUNK_SEGMENTS ? this.tmpSamples[i] : null;
      const inBridge = sp !== null && (sp.isBridge || sp.bridgeGorgeDepth > 0.28);

      if (inBridge && runStart === -1) {
        runStart = i;
      } else if (!inBridge && runStart !== -1) {
        const bridgeGeo = this.extrudeBridgeDeckSection(runStart, i, du, anchorAbs);
        if (bridgeGeo) parts.push({ geo: bridgeGeo });
        runStart = -1;
      }
    }

    // Tunnel concrete curbs/apron gutters
    let tunnelStart = -1;
    for (let i = 0; i <= CHUNK_SEGMENTS; i++) {
      const sp = i < CHUNK_SEGMENTS ? this.tmpSamples[i] : null;
      const inTunnel = sp !== null && (sp.isTunnel || sp.tunnelBlend > 0.35);

      if (inTunnel && tunnelStart === -1) {
        tunnelStart = i;
      } else if (!inTunnel && tunnelStart !== -1) {
        const curbGeo = this.extrudeTunnelCurbs(tunnelStart, i, du, anchorAbs);
        if (curbGeo) parts.push({ geo: curbGeo });
        tunnelStart = -1;
      }
    }

    // Grounded concrete viaduct piers + pier-cap crossbeams every 35m along bridges
    const pierGeo = new THREE.CylinderGeometry(0.88, 1.05, 1.0, 14);
    const capGeo = new THREE.BoxGeometry(1.0, 1.0, 2.1);

    for (let i = 0; i <= CHUNK_SEGMENTS; i++) {
      const u = uStart + i * du;
      if (u <= 0 || Math.round(u) % 35 !== 0) continue;
      // Avoid double-emitting pier at shared boundary i === CHUNK_SEGMENTS (handled by next chunk i=0)
      if (i === CHUNK_SEGMENTS) continue;

      const sp = this.tmpSamples[i];
      if (!sp.isBridge && sp.bridgeGorgeDepth <= 0.32) continue;

      const biome = getBiomeBlend(sp.absZ, this.tmpBiome);
      const halfW = sp.halfAsphaltWidth;
      const deckBottomAbsY = sp.pos.y - 1.68;

      // Pier-cap crossbeam tucked snugly beneath box-girder underside
      const capWidth = halfW * 2 - 1.2;
      this.tmpPos.set(
        sp.pos.x - anchorAbs.x,
        deckBottomAbsY - 0.52 - anchorAbs.y,
        sp.pos.z - anchorAbs.z
      );
      this.tmpQuat.setFromUnitVectors(this.tmpUp, sp.normal);
      this.tmpScale.set(capWidth, 1.08, 1.0);
      this.tmpMat.compose(this.tmpPos, this.tmpQuat, this.tmpScale);
      parts.push({ geo: capGeo.clone(), matrix: this.tmpMat.clone(), color: 0x9aa0a8 });

      // Twin vertical concrete columns grounded deep into canyon terrain / coastal riverbed
      const pierOffsets = [-(halfW - 2.3), halfW - 2.3];
      for (const pd of pierOffsets) {
        const pierAbsX = sp.pos.x + sp.right.x * pd;
        const pierAbsZ = sp.pos.z + sp.right.z * pd;
        const terrain = getTerrainHeight(pierAbsX, pierAbsZ, this.tmpTerrain);

        // If over coastal ocean water, extend foundation strictly below seabed/riverbed
        let footingAbsY = terrain.height - 2.4;
        if (biome.oceanFactor > 0.25 && pd > 0) {
          footingAbsY = Math.min(footingAbsY, COASTAL_OCEAN_Y - 3.5);
        }

        const pierTopAbsY = deckBottomAbsY - 0.85;
        const pierHeight = Math.max(2.5, pierTopAbsY - footingAbsY);
        const midAbsY = footingAbsY + pierHeight * 0.5;

        this.tmpPos.set(
          pierAbsX - anchorAbs.x,
          midAbsY - anchorAbs.y,
          pierAbsZ - anchorAbs.z
        );
        this.tmpQuat.identity();
        this.tmpScale.set(1.0, pierHeight, 1.0);
        this.tmpMat.compose(this.tmpPos, this.tmpQuat, this.tmpScale);
        parts.push({ geo: pierGeo.clone(), matrix: this.tmpMat.clone(), color: 0x8d939c });
      }
    }

    pierGeo.dispose();
    capGeo.dispose();

    if (parts.length === 0) return null;

    const merged = mergeGeometryParts(parts);
    for (let i = 0; i < parts.length; i++) {
      parts[i].geo.dispose();
    }
    return merged;
  }

  private extrudeBridgeDeckSection(
    startIdx: number,
    endIdx: number,
    du: number,
    anchorAbs: THREE.Vector3
  ): THREE.BufferGeometry | null {
    // 10-point concrete box-girder & raised deck curb cross-section
    const i0 = Math.max(0, startIdx);
    const i1 = Math.min(CHUNK_SEGMENTS, endIdx);
    if (i1 <= i0) return null;

    const pos: number[] = [];
    const uv: number[] = [];
    const col: number[] = [];
    const idx: number[] = [];

    const ptsPerRing = 10;

    for (let i = i0; i <= i1; i++) {
      const sp = this.tmpSamples[i];
      const lx = sp.pos.x - anchorAbs.x;
      const ly = sp.pos.y - anchorAbs.y;
      const lz = sp.pos.z - anchorAbs.z;

      const hw = sp.halfAsphaltWidth;
      const curbIn = hw - 0.02;
      const curbOut = hw + 1.05;
      const soffitIn = Math.max(2.6, hw - 2.2);

      // Cross-section perimeter going clockwise from bottom-left -> top-left curb -> under-deck -> top-right curb -> bottom-right
      const profile: ReadonlyArray<[number, number, number]> = [
        [-curbIn, 0.0, 0.85], // 0: left inner curb bottom
        [-curbIn, 0.28, 0.92], // 1: left inner curb top
        [-curbOut, 0.28, 0.94], // 2: left outer fascia top
        [-curbOut, -0.58, 0.82], // 3: left fascia bottom lip
        [-soffitIn, -1.68, 0.62], // 4: left haunched girder underside
        [soffitIn, -1.68, 0.62], // 5: right haunched girder underside
        [curbOut, -0.58, 0.82], // 6: right fascia bottom lip
        [curbOut, 0.28, 0.94], // 7: right outer fascia top
        [curbIn, 0.28, 0.92], // 8: right inner curb top
        [curbIn, 0.0, 0.85], // 9: right inner curb bottom
      ];

      const vTile = (i * du) / 6.0;
      for (let p = 0; p < ptsPerRing; p++) {
        const [d, dy, shade] = profile[p];
        pos.push(
          lx + sp.right.x * d + sp.normal.x * dy,
          ly + sp.right.y * d + sp.normal.y * dy,
          lz + sp.right.z * d + sp.normal.z * dy
        );
        uv.push(p / ptsPerRing, vTile);
        col.push(shade * 0.78, shade * 0.8, shade * 0.84);
      }
    }

    const ringCount = i1 - i0;
    for (let r = 0; r < ringCount; r++) {
      const aBase = r * ptsPerRing;
      const bBase = (r + 1) * ptsPerRing;
      // Outer perimeter faces (segments 0..1, 1..2, 2..3, 3..4, 4..5, 5..6, 6..7, 7..8, 8..9)
      for (let p = 0; p < ptsPerRing - 1; p++) {
        const a = aBase + p;
        const aNext = aBase + p + 1;
        const b = bBase + p;
        const bNext = bBase + p + 1;
        idx.push(a, b, aNext, aNext, b, bNext);
      }
    }

    const geo = new THREE.BufferGeometry();
    geo.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3));
    geo.setAttribute('uv', new THREE.Float32BufferAttribute(uv, 2));
    geo.setAttribute('color', new THREE.Float32BufferAttribute(col, 3));
    geo.setIndex(idx);
    geo.computeVertexNormals();
    geo.computeBoundingSphere();
    return geo;
  }

  private extrudeTunnelCurbs(
    startIdx: number,
    endIdx: number,
    du: number,
    anchorAbs: THREE.Vector3
  ): THREE.BufferGeometry | null {
    const i0 = Math.max(0, startIdx);
    const i1 = Math.min(CHUNK_SEGMENTS, endIdx);
    if (i1 <= i0) return null;

    const pos: number[] = [];
    const uv: number[] = [];
    const col: number[] = [];
    const idx: number[] = [];

    for (const side of [-1, 1] as const) {
      const baseV = pos.length / 3;
      const ptsPerRing = 3;

      for (let i = i0; i <= i1; i++) {
        const sp = this.tmpSamples[i];
        const lx = sp.pos.x - anchorAbs.x;
        const ly = sp.pos.y - anchorAbs.y;
        const lz = sp.pos.z - anchorAbs.z;
        const hw = sp.halfAsphaltWidth;

        const dIn = side * (hw - 0.02);
        const dMid = side * (hw + 0.14);
        const dOut = side * (hw + 1.05);

        const pts =
          side < 0
            ? [
                [dOut, 0.24],
                [dMid, 0.24],
                [dIn, 0.0],
              ]
            : [
                [dIn, 0.0],
                [dMid, 0.24],
                [dOut, 0.24],
              ];

        const vTile = (i * du) / 4.0;
        for (let p = 0; p < ptsPerRing; p++) {
          const [d, dy] = pts[p];
          pos.push(
            lx + sp.right.x * d + sp.normal.x * dy,
            ly + sp.right.y * d + sp.normal.y * dy,
            lz + sp.right.z * d + sp.normal.z * dy
          );
          uv.push(p * 0.5, vTile);
          col.push(0.72, 0.74, 0.77);
        }
      }

      const ringCount = i1 - i0;
      for (let r = 0; r < ringCount; r++) {
        const aBase = baseV + r * ptsPerRing;
        const bBase = aBase + ptsPerRing;
        for (let p = 0; p < ptsPerRing - 1; p++) {
          const a = aBase + p;
          const b = bBase + p;
          idx.push(a, a + 1, b, a + 1, b + 1, b);
        }
      }
    }

    const geo = new THREE.BufferGeometry();
    geo.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3));
    geo.setAttribute('uv', new THREE.Float32BufferAttribute(uv, 2));
    geo.setAttribute('color', new THREE.Float32BufferAttribute(col, 3));
    geo.setIndex(idx);
    geo.computeVertexNormals();
    geo.computeBoundingSphere();
    return geo;
  }

  public dispose(): void {
    this.reset();
    this.container.removeFromParent();
    this.roadMaterial.dispose();
    this.gravelMaterial.dispose();
    this.concreteMaterial.dispose();
    this.sharedAssets.release();
  }
}
