import * as THREE from 'three';
import type { ProceduralTextureSet } from '../engine/ProceduralTextures';
import { applyWetAsphaltShader, type WetAsphaltUniforms } from '../shaders/WetAsphaltShader';
import { sampleBiomeBlend } from './Biomes';
import { GUARDRAIL_OFFSET, ROAD_HALF_WIDTH, RUMBLE_WIDTH, RoadSpline, type RoadSample } from './RoadSpline';

interface RoadChunk {
  startS: number;
  endS: number;
  group: THREE.Group;
  disposables: THREE.BufferGeometry[];
  instancedDisposables: THREE.InstancedMesh[];
}

export const CHUNK_LENGTH_M = 200;
const CHUNK_SEGMENTS = 40;

/**
 * Builds and streams high-detail procedural road deck, rumble strips, guardrails,
 * highway bridge viaducts, illuminated tunnels, coastal ocean, and biome-blended terrain skirts.
 */
export class RoadMeshBuilder {
  public readonly container = new THREE.Group();
  public readonly roadMaterial: THREE.MeshPhysicalMaterial;
  private readonly wetUniforms: WetAsphaltUniforms;
  private readonly rumbleMaterial: THREE.MeshStandardMaterial;
  private readonly terrainMaterial: THREE.MeshStandardMaterial;
  private readonly guardrailMaterial: THREE.MeshStandardMaterial;
  private readonly concreteMaterial: THREE.MeshStandardMaterial;
  private readonly tunnelLightMaterial: THREE.MeshBasicMaterial;
  private readonly oceanMaterial: THREE.MeshPhysicalMaterial;

  // Shared instanced geometries for tunnel bores, lamps, and bridge piers
  private readonly tunnelArcGeo: THREE.CylinderGeometry;
  private readonly tunnelLampGeo: THREE.BoxGeometry;
  private readonly pierGeo: THREE.BoxGeometry;
  private readonly tmpInstObj = new THREE.Object3D();

  private readonly chunks = new Map<number, RoadChunk>();

  constructor(textures: ProceduralTextureSet) {
    this.roadMaterial = new THREE.MeshPhysicalMaterial({
      map: textures.asphaltAlbedo,
      normalMap: textures.asphaltNormal,
      normalScale: new THREE.Vector2(0.85, 0.85),
      roughnessMap: textures.asphaltRoughness,
      roughness: 0.94,
      metalness: 0.06,
      clearcoat: 1.0,
      clearcoatRoughness: 0.08,
      reflectivity: 0.95,
      envMapIntensity: 1.15,
    });
    this.wetUniforms = applyWetAsphaltShader(this.roadMaterial, textures.asphaltPuddleMask);

    this.rumbleMaterial = new THREE.MeshStandardMaterial({
      map: textures.rumbleAlbedo,
      normalMap: textures.rumbleNormal,
      roughness: 0.72,
      metalness: 0.05,
    });

    this.terrainMaterial = new THREE.MeshStandardMaterial({
      vertexColors: true,
      roughness: 0.92,
      metalness: 0.02,
      flatShading: false,
    });

    this.guardrailMaterial = new THREE.MeshStandardMaterial({
      color: 0xcbd5e1,
      metalness: 0.45,
      roughness: 0.42,
      side: THREE.DoubleSide,
    });

    this.concreteMaterial = new THREE.MeshStandardMaterial({
      color: 0x3b4049,
      roughness: 0.88,
      metalness: 0.08,
      side: THREE.DoubleSide,
    });

    this.tunnelLightMaterial = new THREE.MeshBasicMaterial({
      color: new THREE.Color(2.4, 2.2, 1.85),
      toneMapped: false,
    });

    this.oceanMaterial = new THREE.MeshPhysicalMaterial({
      color: 0x0c4a6e,
      metalness: 0.15,
      roughness: 0.08,
      clearcoat: 1.0,
      clearcoatRoughness: 0.05,
      envMapIntensity: 1.65,
    });

    const ds = CHUNK_LENGTH_M / CHUNK_SEGMENTS;
    this.tunnelArcGeo = new THREE.CylinderGeometry(10.8, 10.8, ds * 1.05, 18, 1, true, 0, Math.PI);
    this.tunnelArcGeo.rotateZ(Math.PI / 2);
    this.tunnelArcGeo.rotateY(Math.PI / 2);

    this.tunnelLampGeo = new THREE.BoxGeometry(3.2, 0.14, 1.4);
    this.pierGeo = new THREE.BoxGeometry(2.2, 20, 2.2);
  }

  public getWetUniforms(): WetAsphaltUniforms {
    return this.wetUniforms;
  }

  public setWetMode(isRaining: boolean, rainIntensity: number, puddleOverride?: number): void {
    const clampedRain = THREE.MathUtils.clamp(rainIntensity, 0, 1);
    const wet = isRaining && clampedRain > 0.05;
    const targetWetness =
      puddleOverride !== undefined
        ? THREE.MathUtils.clamp(puddleOverride, 0, 1)
        : wet
          ? THREE.MathUtils.clamp(0.45 + clampedRain * 0.55, 0, 1)
          : 0;

    this.wetUniforms.uWetness.value = THREE.MathUtils.lerp(
      this.wetUniforms.uWetness.value,
      targetWetness,
      0.16
    );
    this.wetUniforms.uRainIntensity.value = THREE.MathUtils.lerp(
      this.wetUniforms.uRainIntensity.value,
      wet ? clampedRain : 0,
      0.16
    );

    const w = this.wetUniforms.uWetness.value;
    this.roadMaterial.roughness = THREE.MathUtils.lerp(0.94, 0.88, w);
    this.roadMaterial.normalScale.setScalar(THREE.MathUtils.lerp(0.85, 0.62, w));
    this.roadMaterial.envMapIntensity = THREE.MathUtils.lerp(1.05, 1.68, w);
  }

  public onOriginShift(shift: THREE.Vector3): void {
    for (const chunk of this.chunks.values()) {
      chunk.group.position.sub(shift);
    }
  }

  private disposeChunk(chunk: RoadChunk): void {
    this.container.remove(chunk.group);
    for (const g of chunk.disposables) g.dispose();
    for (const im of chunk.instancedDisposables) im.dispose();
  }

  public clear(): void {
    for (const chunk of this.chunks.values()) {
      this.disposeChunk(chunk);
    }
    this.chunks.clear();
  }

  public update(playerS: number, spline: RoadSpline, timeSec: number): void {
    this.wetUniforms.uTime.value = timeSec;
    // Animate ocean shimmer subtly
    this.oceanMaterial.roughness = 0.06 + Math.sin(timeSec * 1.4) * 0.02;

    const currentChunkIdx = Math.floor(playerS / CHUNK_LENGTH_M);
    const minChunkIdx = Math.max(0, currentChunkIdx - 2);
    const maxChunkIdx = currentChunkIdx + 5;

    spline.ensureAhead((maxChunkIdx + 1) * CHUNK_LENGTH_M + 120);

    // Prune chunks behind
    for (const [idx, chunk] of this.chunks.entries()) {
      if (idx < minChunkIdx) {
        this.disposeChunk(chunk);
        this.chunks.delete(idx);
      }
    }

    // Build missing chunks ahead
    for (let idx = minChunkIdx; idx <= maxChunkIdx; idx++) {
      if (!this.chunks.has(idx)) {
        const chunk = this.buildChunk(idx, spline);
        this.chunks.set(idx, chunk);
        this.container.add(chunk.group);
      }
    }

    spline.pruneBehind(minChunkIdx * CHUNK_LENGTH_M - 80);
  }

  private addInstanced(
    group: THREE.Group,
    list: THREE.InstancedMesh[],
    geo: THREE.BufferGeometry,
    mat: THREE.Material,
    matrices: THREE.Matrix4[]
  ): void {
    if (matrices.length === 0) return;
    const im = new THREE.InstancedMesh(geo, mat, matrices.length);
    for (let i = 0; i < matrices.length; i++) {
      im.setMatrixAt(i, matrices[i]);
    }
    im.instanceMatrix.needsUpdate = true;
    im.computeBoundingSphere();
    group.add(im);
    list.push(im);
  }

  private buildChunk(chunkIdx: number, spline: RoadSpline): RoadChunk {
    const startS = chunkIdx * CHUNK_LENGTH_M;
    const endS = startS + CHUNK_LENGTH_M;
    const segments = CHUNK_SEGMENTS; // 5m per longitudinal slice for crisp curvature
    const ds = CHUNK_LENGTH_M / segments;

    const group = new THREE.Group();
    const disposables: THREE.BufferGeometry[] = [];
    const instancedDisposables: THREE.InstancedMesh[] = [];

    // Use first sample position as chunk local anchor so vertex positions remain small & crisp
    const anchor = spline.sampleAtS(startS).pos.clone();
    group.position.copy(anchor);

    const samples: RoadSample[] = [];
    for (let i = 0; i <= segments; i++) {
      samples.push(spline.sampleAtS(startS + i * ds));
    }

    // 1. ASPHALT ROAD RIBBON
    const roadPos: number[] = [];
    const roadNorm: number[] = [];
    const roadUv: number[] = [];
    const roadSAttr: number[] = [];
    const roadIdx: number[] = [];
    const sBaseWrap = startS % 2000;

    for (let i = 0; i <= segments; i++) {
      const sp = samples[i];
      const lx = sp.pos.x - anchor.x;
      const ly = sp.pos.y - anchor.y;
      const lz = sp.pos.z - anchor.z;

      roadPos.push(
        lx - sp.right.x * ROAD_HALF_WIDTH,
        ly - sp.right.y * ROAD_HALF_WIDTH,
        lz - sp.right.z * ROAD_HALF_WIDTH,
        lx + sp.right.x * ROAD_HALF_WIDTH,
        ly + sp.right.y * ROAD_HALF_WIDTH,
        lz + sp.right.z * ROAD_HALF_WIDTH
      );
      roadNorm.push(sp.normal.x, sp.normal.y, sp.normal.z, sp.normal.x, sp.normal.y, sp.normal.z);
      // 20m longitudinal repeat divides 200m chunk evenly (10 repeats) so chunk seams never pop
      const vTile = (i * ds) / 20;
      roadUv.push(0, vTile, 1, vTile);
      const sWrapped = sBaseWrap + i * ds;
      roadSAttr.push(sWrapped, sWrapped);
    }
    for (let i = 0; i < segments; i++) {
      const a = i * 2;
      const b = a + 2;
      roadIdx.push(a, a + 1, b, a + 1, b + 1, b);
    }
    const roadGeo = new THREE.BufferGeometry();
    roadGeo.setAttribute('position', new THREE.Float32BufferAttribute(roadPos, 3));
    roadGeo.setAttribute('normal', new THREE.Float32BufferAttribute(roadNorm, 3));
    roadGeo.setAttribute('uv', new THREE.Float32BufferAttribute(roadUv, 2));
    roadGeo.setAttribute('aRoadS', new THREE.Float32BufferAttribute(roadSAttr, 1));
    roadGeo.setIndex(roadIdx);
    const roadMesh = new THREE.Mesh(roadGeo, this.roadMaterial);
    roadMesh.receiveShadow = true;
    group.add(roadMesh);
    disposables.push(roadGeo);

    // 2. RUMBLE CURBS (left & right)
    for (const side of [-1, 1]) {
      const rPos: number[] = [];
      const rNorm: number[] = [];
      const rUv: number[] = [];
      const rIdx: number[] = [];
      const innerD = side * ROAD_HALF_WIDTH;
      const outerD = side * (ROAD_HALF_WIDTH + RUMBLE_WIDTH);

      for (let i = 0; i <= segments; i++) {
        const sp = samples[i];
        const lx = sp.pos.x - anchor.x;
        const ly = sp.pos.y - anchor.y + 0.012;
        const lz = sp.pos.z - anchor.z;

        const dA = side < 0 ? outerD : innerD;
        const dB = side < 0 ? innerD : outerD;

        rPos.push(
          lx + sp.right.x * dA,
          ly + sp.right.y * dA,
          lz + sp.right.z * dA,
          lx + sp.right.x * dB,
          ly + sp.right.y * dB,
          lz + sp.right.z * dB
        );
        rNorm.push(sp.normal.x, sp.normal.y, sp.normal.z, sp.normal.x, sp.normal.y, sp.normal.z);
        rUv.push(0, (i * ds) / 8, 1, (i * ds) / 8);
      }
      for (let i = 0; i < segments; i++) {
        const a = i * 2;
        const b = a + 2;
        rIdx.push(a, a + 1, b, a + 1, b + 1, b);
      }
      const rGeo = new THREE.BufferGeometry();
      rGeo.setAttribute('position', new THREE.Float32BufferAttribute(rPos, 3));
      rGeo.setAttribute('normal', new THREE.Float32BufferAttribute(rNorm, 3));
      rGeo.setAttribute('uv', new THREE.Float32BufferAttribute(rUv, 2));
      rGeo.setIndex(rIdx);
      const rMesh = new THREE.Mesh(rGeo, this.rumbleMaterial);
      rMesh.receiveShadow = true;
      group.add(rMesh);
      disposables.push(rGeo);
    }

    // 3. SOLID 3D GUARDRAILS / BRIDGE PARAPETS (0.28m thick box beam so both sides catch sunlight)
    for (const side of [-1, 1]) {
      const gPos: number[] = [];
      const gIdx: number[] = [];
      const innerD = side * GUARDRAIL_OFFSET - side * 0.14;
      const outerD = side * GUARDRAIL_OFFSET + side * 0.14;
      for (let i = 0; i <= segments; i++) {
        const sp = samples[i];
        const lx = sp.pos.x - anchor.x;
        const ly = sp.pos.y - anchor.y;
        const lz = sp.pos.z - anchor.z;

        const ix = lx + sp.right.x * innerD;
        const iy = ly + sp.right.y * innerD;
        const iz = lz + sp.right.z * innerD;
        const ox = lx + sp.right.x * outerD;
        const oy = ly + sp.right.y * outerD;
        const oz = lz + sp.right.z * outerD;

        gPos.push(
          ix, iy + 0.04, iz,
          ix, iy + 0.80, iz,
          ox, oy + 0.80, oz,
          ox, oy + 0.04, oz
        );
      }
      for (let i = 0; i < segments; i++) {
        const a = i * 4;
        const b = a + 4;
        if (side < 0) {
          gIdx.push(a, a + 1, b, a + 1, b + 1, b);
          gIdx.push(a + 1, a + 2, b + 1, a + 2, b + 2, b + 1);
          gIdx.push(a + 2, a + 3, b + 2, a + 3, b + 3, b + 2);
        } else {
          gIdx.push(a, b, a + 1, a + 1, b, b + 1);
          gIdx.push(a + 1, b + 1, a + 2, a + 2, b + 1, b + 2);
          gIdx.push(a + 2, b + 2, a + 3, a + 3, b + 2, b + 3);
        }
      }
      const gGeo = new THREE.BufferGeometry();
      gGeo.setAttribute('position', new THREE.Float32BufferAttribute(gPos, 3));
      gGeo.setIndex(gIdx);
      gGeo.computeVertexNormals();
      const gMesh = new THREE.Mesh(gGeo, this.guardrailMaterial);
      gMesh.castShadow = true;
      gMesh.receiveShadow = true;
      group.add(gMesh);
      disposables.push(gGeo);
    }

    // 4. BIOME-MORPHED TERRAIN SKIRT (Left & Right slopes, cliffs, canyon walls, or bridge gorge)
    const tPos: number[] = [];
    const tCol: number[] = [];
    const tIdx: number[] = [];
    const latOffsets = [-165, -75, -28, -11.5, -8.5, 8.5, 11.5, 28, 75, 165];
    const cols = latOffsets.length;

    const oceanPos: number[] = [];
    const oceanIdx: number[] = [];
    let hasOceanStrip = false;

    for (let i = 0; i <= segments; i++) {
      const sp = samples[i];
      const biome = sampleBiomeBlend(sp.s);
      if (biome.oceanFactor > 0.15) hasOceanStrip = true;

      const lx = sp.pos.x - anchor.x;
      const ly = sp.pos.y - anchor.y;
      const lz = sp.pos.z - anchor.z;

      for (let c = 0; c < cols; c++) {
        const d = latOffsets[c];
        const absD = Math.abs(d);
        let yOff = -0.15;

        if (sp.isBridge) {
          // Drop terrain down into gorge under highway bridge
          yOff = absD < 12 ? -18 : -16 + Math.sin(sp.s * 0.04 + c) * 2.5;
        } else if (sp.isTunnel && absD >= 11.5) {
          // Smoothly blend mountain ridge cover across tunnel portals (Alpine/Midnight only)
          const prevT = spline.sampleAtS(Math.max(0, sp.s - 35)).isTunnel ? 1 : 0;
          const nextT = spline.sampleAtS(sp.s + 35).isTunnel ? 1 : 0;
          const portalRamp = 0.35 + 0.65 * Math.min(prevT, nextT);
          const ridgeHeight = (absD < 32 ? 12.5 : absD < 80 ? 17.5 : 22.0) * portalRamp;
          yOff = ridgeHeight + Math.sin(sp.s * 0.03 + d * 0.04) * 2.2;
        } else if (absD > 12) {
          const distFactor = (absD - 11.5) / 150;
          const hillNoise =
            Math.sin(sp.s * 0.018 + d * 0.03) * 8 +
            Math.cos(sp.s * 0.041 - d * 0.02) * 5;

          if (biome.primary.id === 'coastal' && d > 15 && biome.oceanFactor > 0.4) {
            // Coastal drop to sea level on the right side
            yOff = -12 * Math.min(1, distFactor * 2.4);
          } else if (biome.primary.id === 'desert') {
            // Terraced desert canyon walls
            const mesa = Math.floor((distFactor * 3.5 + 0.2) * 3) * 9;
            yOff = mesa + hillNoise * 0.5;
          } else if (biome.primary.id === 'alpine') {
            // Steep alpine ridge walls
            yOff = distFactor * 42 + Math.abs(hillNoise) * 1.4;
          } else if (biome.primary.id === 'metropolis') {
            // Urban embankment / lowered expressway surroundings
            yOff = -2.5 - distFactor * 4 + hillNoise * 0.15;
          } else {
            // Left coastal cliff
            yOff = distFactor * 24 + Math.max(0, hillNoise);
          }
        } else {
          // Shoulder edge just outside rumble strip
          yOff = sp.isBridge ? -0.4 : -0.06;
        }

        const vx = lx + sp.right.x * d;
        const vy = ly + sp.right.y * d + yOff;
        const vz = lz + sp.right.z * d;
        tPos.push(vx, vy, vz);

        const col = absD > 25 ? biome.cliffColor : biome.groundColor;
        tCol.push(col.r, col.g, col.b);
      }

      // Coastal Ocean Plane along right side (+X / +right)
      const ox0 = lx + sp.right.x * 16;
      const ox1 = lx + sp.right.x * 460;
      const oy = ly - 10.5;
      const oz0 = lz + sp.right.z * 16;
      const oz1 = lz + sp.right.z * 460;
      oceanPos.push(ox0, oy, oz0, ox1, oy, oz1);
    }

    for (let i = 0; i < segments; i++) {
      for (let c = 0; c < cols - 1; c++) {
        // Leave road gap between col 4 (-8.5) and col 5 (+8.5) open so road doesn't z-fight
        if (c === 4) continue;
        const a = i * cols + c;
        const b = a + cols;
        tIdx.push(a, a + 1, b, a + 1, b + 1, b);
      }
      const oa = i * 2;
      const ob = oa + 2;
      oceanIdx.push(oa, oa + 1, ob, oa + 1, ob + 1, ob);
    }

    const terrainGeo = new THREE.BufferGeometry();
    terrainGeo.setAttribute('position', new THREE.Float32BufferAttribute(tPos, 3));
    terrainGeo.setAttribute('color', new THREE.Float32BufferAttribute(tCol, 3));
    terrainGeo.setIndex(tIdx);
    terrainGeo.computeVertexNormals();
    const terrainMesh = new THREE.Mesh(terrainGeo, this.terrainMaterial);
    terrainMesh.receiveShadow = true;
    group.add(terrainMesh);
    disposables.push(terrainGeo);

    if (hasOceanStrip) {
      const oGeo = new THREE.BufferGeometry();
      oGeo.setAttribute('position', new THREE.Float32BufferAttribute(oceanPos, 3));
      oGeo.setIndex(oceanIdx);
      oGeo.computeVertexNormals();
      const oMesh = new THREE.Mesh(oGeo, this.oceanMaterial);
      group.add(oMesh);
      disposables.push(oGeo);
    }

    // 5. ILLUMINATED TUNNEL BORES & BRIDGE VIADUCT PIERS (Instanced for lean draw calls)
    const tunnelMatrices: THREE.Matrix4[] = [];
    const lampMatrices: THREE.Matrix4[] = [];
    const pierMatrices: THREE.Matrix4[] = [];

    for (let i = 0; i < segments; i++) {
      const sp = samples[i];
      const lx = sp.pos.x - anchor.x;
      const ly = sp.pos.y - anchor.y;
      const lz = sp.pos.z - anchor.z;

      if (sp.isTunnel) {
        this.tmpInstObj.position.set(lx, ly - 0.5, lz);
        this.tmpInstObj.scale.set(1, 1, 1);
        this.tmpInstObj.lookAt(
          samples[i + 1].pos.x - anchor.x,
          samples[i + 1].pos.y - anchor.y - 0.5,
          samples[i + 1].pos.z - anchor.z
        );
        this.tmpInstObj.updateMatrix();
        tunnelMatrices.push(this.tmpInstObj.matrix.clone());

        if (i % 3 === 0) {
          this.tmpInstObj.position.set(lx, ly + 8.6, lz);
          this.tmpInstObj.updateMatrix();
          lampMatrices.push(this.tmpInstObj.matrix.clone());
        }
      } else if (sp.isBridge && i % 6 === 0) {
        for (const side of [-5.2, 5.2]) {
          this.tmpInstObj.position.set(lx + sp.right.x * side, ly - 10.2, lz + sp.right.z * side);
          this.tmpInstObj.rotation.set(0, 0, 0);
          this.tmpInstObj.scale.set(1, 1, 1);
          this.tmpInstObj.updateMatrix();
          pierMatrices.push(this.tmpInstObj.matrix.clone());
        }
      }
    }

    this.addInstanced(group, instancedDisposables, this.tunnelArcGeo, this.concreteMaterial, tunnelMatrices);
    this.addInstanced(group, instancedDisposables, this.tunnelLampGeo, this.tunnelLightMaterial, lampMatrices);
    this.addInstanced(group, instancedDisposables, this.pierGeo, this.concreteMaterial, pierMatrices);

    return { startS, endS, group, disposables, instancedDisposables };
  }

  public dispose(): void {
    this.clear();
    this.tunnelArcGeo.dispose();
    this.tunnelLampGeo.dispose();
    this.pierGeo.dispose();
    this.roadMaterial.dispose();
    this.rumbleMaterial.dispose();
    this.terrainMaterial.dispose();
    this.guardrailMaterial.dispose();
    this.concreteMaterial.dispose();
    this.tunnelLightMaterial.dispose();
    this.oceanMaterial.dispose();
  }
}
