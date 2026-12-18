import * as THREE from 'three';
import {
  getBiomeBlend,
  getRoadSampleAtZ,
  getTerrainHeight,
  type BiomeWeights,
  type TerrainSample,
  type WorldRoadSample,
} from '../WorldQuery';
import { COASTAL_OCEAN_Y } from '../WorldQuery';
import type { BlenderAssetRegistry } from '../../engine/assets/BlenderAssetRegistry';
import { WorldEnvironmentState } from '../WorldEnvironmentState';
import { PERF_BUDGET, normalizeMaterialTextureSpaces } from '../../core/PerfAndLookSpec';
import { mergeGeometryParts, type GeometryPart } from '../road/GeomUtils';
import { OriginSync } from '../road/OriginSync';

const LANDMARK_INTERVAL_M = 1500; // Every 1.5 km (within 1.2–1.8 km band)
const BRIDGE_PERIOD_M = 1450; // Matches WorldQuery modBridge period
const BEHIND_PRUNE_M = 180;
const AHEAD_STREAM_M = 580;

export interface LandmarkFlagAnchor {
  id: string;
  absPos: THREE.Vector3;
  heightM: number;
  tintHex: number;
}

interface ActiveLandmark {
  key: string;
  uStart: number;
  uEnd: number;
  anchorAbs: THREE.Vector3;
  group: THREE.Group;
  geometries: THREE.BufferGeometry[];
  emissiveMesh?: THREE.Mesh;
  beaconMeshes: THREE.Mesh[];
  flagAnchors: LandmarkFlagAnchor[];
  drawCallCount: number;
}

function m4Pos(
  x: number,
  y: number,
  z: number,
  rx = 0,
  ry = 0,
  rz = 0,
  sx = 1,
  sy = 1,
  sz = 1
): THREE.Matrix4 {
  const m = new THREE.Matrix4();
  const q = new THREE.Quaternion().setFromEuler(new THREE.Euler(rx, ry, rz));
  m.compose(new THREE.Vector3(x, y, z), q, new THREE.Vector3(sx, sy, sz));
  return m;
}

function buildDinerSignTexture(): THREE.CanvasTexture {
  const c = document.createElement('canvas');
  c.width = 512;
  c.height = 256;
  const ctx = c.getContext('2d')!;

  ctx.fillStyle = '#181424';
  ctx.fillRect(0, 0, 512, 256);

  ctx.strokeStyle = '#ff4d6d';
  ctx.lineWidth = 8;
  ctx.strokeRect(10, 10, 492, 236);
  ctx.strokeStyle = '#38bdf8';
  ctx.lineWidth = 4;
  ctx.strokeRect(20, 20, 472, 216);

  ctx.textAlign = 'center';
  ctx.fillStyle = '#ff6b8b';
  ctx.font = 'bold 54px sans-serif';
  ctx.fillText('STARLIGHT DINER', 256, 98);

  ctx.fillStyle = '#fde68a';
  ctx.font = 'bold 34px sans-serif';
  ctx.fillText('GAS  •  COFFEE  •  OPEN 24H', 256, 158);

  ctx.fillStyle = '#38bdf8';
  ctx.font = 'bold 26px sans-serif';
  ctx.fillText('REGULAR $1.19   •   SUPER $1.39', 256, 208);

  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.needsUpdate = true;
  return tex;
}

/**
 * Streams architectural roadside landmarks every 1.2–1.8 km (1980s Retro Gas Station & Neon Diner,
 * Coastal/Alpine Scenic Cliffside Overlook) plus Major Span Suspension/Steel-Arch Bridge Superstructures
 * aligned automatically to `WorldQuery` `isBridge` spans.
 */
export class LandmarksSystem {
  public readonly container = new THREE.Group();
  private readonly originSync = new OriginSync();
  private readonly landmarks = new Map<string, ActiveLandmark>();

  private readonly opaqueMat: THREE.MeshStandardMaterial;
  private readonly emissiveMat: THREE.MeshBasicMaterial;
  private readonly beaconMat: THREE.MeshBasicMaterial;
  private readonly dinerSignMat: THREE.MeshBasicMaterial;
  private readonly dinerSignTex: THREE.CanvasTexture;
  private readonly beaconGeo: THREE.SphereGeometry;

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
  private readonly tmpUp = new THREE.Vector3(0, 1, 0);
  private readonly tmpMat4 = new THREE.Matrix4();
  private blenderRegistry: BlenderAssetRegistry | null = null;

  private mobileMode = false;

  public setMobileMode(mobile: boolean): void {
    if (this.mobileMode === mobile) return;
    this.mobileMode = mobile;
    for (const lm of this.landmarks.values()) {
      lm.group.traverse((obj) => {
        if ((obj as THREE.Mesh).isMesh) {
          (obj as THREE.Mesh).castShadow = !mobile;
        }
      });
    }
  }

  private normalizeCloneGroup(root: THREE.Object3D): void {
    root.traverse((obj) => {
      const mesh = obj as THREE.Mesh;
      if (!mesh.isMesh) return;
      mesh.castShadow = !this.mobileMode;
      mesh.receiveShadow = true;
      const mats = Array.isArray(mesh.material) ? mesh.material : [mesh.material];
      for (const m of mats) {
        if (m) normalizeMaterialTextureSpaces(m);
      }
    });
  }

  constructor() {
    this.container.name = 'landmarksSystem';

    this.opaqueMat = new THREE.MeshStandardMaterial({
      vertexColors: true,
      roughness: 0.72,
      metalness: 0.18,
    });

    this.emissiveMat = new THREE.MeshBasicMaterial({
      vertexColors: true,
      toneMapped: false,
    });

    this.beaconMat = new THREE.MeshBasicMaterial({
      color: new THREE.Color(2.2, 0.2, 0.15),
      toneMapped: false,
    });

    this.dinerSignTex = buildDinerSignTexture();
    this.dinerSignMat = new THREE.MeshBasicMaterial({
      map: this.dinerSignTex,
      toneMapped: false,
    });
    normalizeMaterialTextureSpaces(this.dinerSignMat);

    this.beaconGeo = new THREE.SphereGeometry(0.42, 16, 12);
  }

  public onOriginShift(shift: THREE.Vector3): void {
    this.originSync.recordOriginShift(shift);
    for (const lm of this.landmarks.values()) {
      lm.group.position.sub(shift);
    }
  }

  public reset(): void {
    for (const lm of this.landmarks.values()) {
      this.disposeLandmark(lm);
    }
    this.landmarks.clear();
    this.originSync.reset();
  }

  public getActiveFlagAnchors(): LandmarkFlagAnchor[] {
    const out: LandmarkFlagAnchor[] = [];
    for (const lm of this.landmarks.values()) {
      for (let i = 0; i < lm.flagAnchors.length; i++) {
        out.push(lm.flagAnchors[i]);
      }
    }
    return out;
  }

  public getDrawCallCount(): number {
    let calls = 0;
    for (const lm of this.landmarks.values()) {
      calls += lm.drawCallCount;
    }
    return calls;
  }

  public update(cameraAbsZ: number, time?: number, nightFactor?: number): void {
    this.originSync.syncWithEnvironment((residual) => {
      for (const lm of this.landmarks.values()) {
        lm.group.position.sub(residual);
      }
    });

    const uEnv = WorldEnvironmentState.uniforms;
    const t = time ?? uEnv.uTime.value;
    const night = THREE.MathUtils.clamp(nightFactor ?? uEnv.uNightFactor.value, 0, 1);

    const cameraU = -cameraAbsZ;
    const budget = this.mobileMode ? PERF_BUDGET.mobile : PERF_BUDGET.desktop;
    const aheadM = Math.max(AHEAD_STREAM_M, budget.propMaxDistanceM * 2.2);
    const minU = cameraU - BEHIND_PRUNE_M;
    const maxU = cameraU + aheadM;

    // 1. Dispose landmarks >180m behind camera
    for (const [key, lm] of this.landmarks.entries()) {
      if (lm.uEnd < minU || lm.uStart > maxU + 150) {
        this.disposeLandmark(lm);
        this.landmarks.delete(key);
      }
    }

    // 2. Stream Roadside Landmarks every ~1.5 km (starting around u = 750m)
    const firstSlot = Math.max(0, Math.floor((minU - 750) / LANDMARK_INTERVAL_M));
    const lastSlot = Math.floor((maxU - 750) / LANDMARK_INTERVAL_M);

    for (let slot = firstSlot; slot <= lastSlot; slot++) {
      const centerU = 750 + slot * LANDMARK_INTERVAL_M;
      if (centerU + 60 < minU || centerU - 60 > maxU) continue;
      const key = `lm_${slot}`;
      if (!this.landmarks.has(key)) {
        const lm = this.tryBuildRoadsideLandmark(key, slot, centerU);
        if (lm) {
          this.landmarks.set(key, lm);
          this.container.add(lm.group);
        }
      }
    }

    // 3. Stream Major Span Suspension Bridge Superstructures aligned to WorldQuery `isBridge`
    const firstBridgeSlot = Math.max(0, Math.floor(minU / BRIDGE_PERIOD_M));
    const lastBridgeSlot = Math.floor(maxU / BRIDGE_PERIOD_M);
    for (let bSlot = firstBridgeSlot; bSlot <= lastBridgeSlot; bSlot++) {
      const spanUStart = bSlot * BRIDGE_PERIOD_M + 1050;
      const spanUEnd = bSlot * BRIDGE_PERIOD_M + 1310;
      if (spanUEnd < minU || spanUStart > maxU) continue;
      const key = `bridge_${bSlot}`;
      if (!this.landmarks.has(key)) {
        const lm = this.tryBuildBridgeSuperstructure(key, spanUStart, spanUEnd);
        if (lm) {
          this.landmarks.set(key, lm);
          this.container.add(lm.group);
        }
      }
    }

    // 3b. Stream Coastal Sailboats anchored offshore along Pacific Coastal Cliffs
    if (this.blenderRegistry) {
      const boatStep = 420;
      const firstBoat = Math.max(0, Math.floor(minU / boatStep));
      const lastBoat = Math.floor(maxU / boatStep);
      for (let bs = firstBoat; bs <= lastBoat; bs++) {
        const bu = bs * boatStep + 180;
        if (bu < minU || bu > maxU) continue;
        const bKey = `sailboat_${bs}`;
        if (!this.landmarks.has(bKey)) {
          const sb = this.tryBuildCoastalSailboat(bKey, bu, bs);
          if (sb) {
            this.landmarks.set(bKey, sb);
            this.container.add(sb.group);
          }
        }
      }
    }

    // 4. Animate night-reactive emissive glow & red aviation warning strobe beacons
    const glowScale = THREE.MathUtils.lerp(0.55, 1.35, night);
    this.emissiveMat.color.setScalar(glowScale);
    this.dinerSignMat.color.setScalar(THREE.MathUtils.lerp(0.85, 1.35, night));

    const beaconPulse = Math.pow(Math.max(0, Math.sin(t * 2.8)), 3.0);
    const beaconGain = 0.35 + beaconPulse * (1.8 + night * 1.6);
    this.beaconMat.color.setRGB(beaconGain * 1.4, beaconGain * 0.08, beaconGain * 0.06);
  }

  private disposeLandmark(lm: ActiveLandmark): void {
    this.container.remove(lm.group);
    for (let i = 0; i < lm.geometries.length; i++) {
      lm.geometries[i].dispose();
    }
    lm.geometries.length = 0;
  }

  private makeRoadBasisMatrix(sp: WorldRoadSample, anchorAbs: THREE.Vector3): THREE.Matrix4 {
    const fwd = sp.tangent.clone().normalize();
    const right = new THREE.Vector3().crossVectors(fwd, this.tmpUp).normalize();
    const up = new THREE.Vector3().crossVectors(right, fwd).normalize();
    const m = new THREE.Matrix4().makeBasis(right, up, fwd.negate());
    m.setPosition(
      sp.pos.x - anchorAbs.x,
      sp.pos.y - anchorAbs.y,
      sp.pos.z - anchorAbs.z
    );
    return m;
  }

  private tryBuildRoadsideLandmark(
    key: string,
    slot: number,
    centerU: number
  ): ActiveLandmark | null {
    // Shift slightly if centerU lands inside a bridge or tunnel
    let chosenU = centerU;
    let valid = false;
    for (const offset of [0, -180, 180, -320, 320]) {
      const testU = chosenU + offset;
      if (testU < 380) continue;
      let blocked = false;
      for (let du = -75; du <= 75; du += 25) {
        const spTest = getRoadSampleAtZ(-(testU + du));
        if (spTest.isBridge || spTest.isTunnel || spTest.bridgeGorgeDepth > 0.15 || spTest.tunnelBlend > 0.15) {
          blocked = true;
          break;
        }
      }
      if (!blocked) {
        chosenU = testU;
        valid = true;
        break;
      }
    }
    if (!valid) return null;

    const sp = getRoadSampleAtZ(-chosenU);
    const biome = getBiomeBlend(sp.absZ, this.tmpBiome);

    // Choose archetype based on biome
    // Coastal/Alpine prefer Scenic Overlook on alternate slots; Desert/Metropolis/Coastal get 80s Diner & Gas
    const isOverlook =
      (biome.coastal > 0.45 && slot % 2 === 0) || (biome.alpine > 0.45);

    if (isOverlook) {
      return this.buildScenicOverlook(key, chosenU, sp, biome);
    }
    return this.buildGasStationDiner(key, chosenU, sp, biome);
  }

  private buildGasStationDiner(
    key: string,
    centerU: number,
    sp: WorldRoadSample,
    biome: BiomeWeights
  ): ActiveLandmark {
    // Place on inland left (-1) during Coastal so we never build over ocean drop; otherwise +1 right side
    const side: -1 | 1 = biome.coastal > 0.35 ? -1 : 1;
    const anchorAbs = sp.pos.clone();
    const basis = this.makeRoadBasisMatrix(sp, anchorAbs);

    const group = new THREE.Group();
    group.name = key;
    group.position.copy(anchorAbs).sub(this.originSync.worldOffset);

    const opaqueParts: GeometryPart[] = [];
    const glowParts: GeometryPart[] = [];
    const geometries: THREE.BufferGeometry[] = [];
    const flagAnchors: LandmarkFlagAnchor[] = [];

    const edgeD = side * (sp.halfAsphaltWidth + sp.shoulderWidth);
    const padCenterD = side * (sp.halfAsphaltWidth + sp.shoulderWidth + 11.5);
    const padAbsX = sp.pos.x + sp.right.x * padCenterD;
    const padAbsZ = sp.pos.z + sp.right.z * padCenterD;
    const terrCenter = getTerrainHeight(padAbsX, padAbsZ, this.tmpTerrain);
    const roadEdgeY = sp.pos.y + sp.right.y * edgeD;
    const padLocalY = Math.max(roadEdgeY - 0.15, terrCenter.height) - anchorAbs.y;

    const sSign = side;

    // 1. Concrete/Asphalt Pull-Off Apron + Deep Retaining Plinth (-4.5m so slopes never float)
    const apronW = 23.0;
    const apronL = 56.0;
    opaqueParts.push({
      geo: new THREE.BoxGeometry(apronW, 4.8, apronL),
      matrix: basis.clone().multiply(m4Pos(padCenterD, padLocalY - 2.35, 0)),
      color: 0x626870,
    });
    // Tapered deceleration & acceleration entry/exit wedges
    opaqueParts.push({
      geo: new THREE.BoxGeometry(11.0, 4.2, 22.0),
      matrix: basis.clone().multiply(m4Pos(edgeD + sSign * 5.2, padLocalY - 2.08, 34.0, 0, sSign * -0.22, 0)),
      color: 0x5c626a,
    });
    opaqueParts.push({
      geo: new THREE.BoxGeometry(11.0, 4.2, 22.0),
      matrix: basis.clone().multiply(m4Pos(edgeD + sSign * 5.2, padLocalY - 2.08, -34.0, 0, sSign * 0.22, 0)),
      color: 0x5c626a,
    });

    // Concrete curb perimeter island
    opaqueParts.push({
      geo: new THREE.BoxGeometry(0.45, 0.24, 48.0),
      matrix: basis.clone().multiply(m4Pos(padCenterD + sSign * (apronW * 0.5 - 0.35), padLocalY + 0.12, 0)),
      color: 0x9aa0a8,
    });

    const blenderStation = this.blenderRegistry?.cloneTemplate('landmark-retro-gas-station');
    if (blenderStation) {
      const holder = new THREE.Group();
      const stationBasis = basis.clone().multiply(
        m4Pos(padCenterD, padLocalY, 0, 0, sSign > 0 ? Math.PI * 0.5 : -Math.PI * 0.5, 0)
      );
      holder.applyMatrix4(stationBasis);
      this.normalizeCloneGroup(blenderStation.group);
      holder.add(blenderStation.group);
      group.add(holder);

      const flagD = edgeD + sSign * 3.0;
      const flagZ = -21.0;
      const flagLocalPos = new THREE.Vector3(flagD, padLocalY + 8.4, flagZ).applyMatrix4(basis);
      flagAnchors.push({
        id: `${key}_flag`,
        absPos: flagLocalPos.add(anchorAbs),
        heightM: 1.4,
        tintHex: 0xef4444,
      });

      const opaqueGeo = mergeGeometryParts(opaqueParts);
      for (const p of opaqueParts) p.geo.dispose();
      const opaqueMesh = new THREE.Mesh(opaqueGeo, this.opaqueMat);
      opaqueMesh.castShadow = true;
      opaqueMesh.receiveShadow = true;
      group.add(opaqueMesh);
      geometries.push(opaqueGeo);

      return {
        key,
        uStart: centerU - 45,
        uEnd: centerU + 45,
        anchorAbs,
        group,
        geometries,
        beaconMeshes: [],
        flagAnchors,
        drawCallCount: 5,
      };
    }

    // 2. Illuminated Gas Station Canopy & Vintage Fuel Pumps
    const canopyD = edgeD + sSign * 7.8;
    const canopyZ = 7.0;
    // Concrete pump islands & 4 vintage fuel dispensers
    for (const pz of [canopyZ - 3.2, canopyZ + 3.2]) {
      opaqueParts.push({
        geo: new THREE.BoxGeometry(1.4, 0.28, 3.2),
        matrix: basis.clone().multiply(m4Pos(canopyD, padLocalY + 0.14, pz)),
        color: 0x9ca3af,
      });
      for (const dz of [-0.95, 0.95]) {
        opaqueParts.push({
          geo: new THREE.BoxGeometry(0.68, 1.48, 0.54),
          matrix: basis.clone().multiply(m4Pos(canopyD, padLocalY + 0.96, pz + dz)),
          color: 0xb91c1c,
        });
        glowParts.push({
          geo: new THREE.BoxGeometry(0.72, 0.34, 0.36),
          matrix: basis.clone().multiply(m4Pos(canopyD, padLocalY + 1.32, pz + dz)),
          color: 0xfff3c4,
        });
      }
    }
    // Canopy steel columns
    for (const cz of [canopyZ - 4.8, canopyZ + 4.8]) {
      opaqueParts.push({
        geo: new THREE.CylinderGeometry(0.22, 0.24, 4.9, 14),
        matrix: basis.clone().multiply(m4Pos(canopyD, padLocalY + 2.45, cz)),
        color: 0xd1d5db,
      });
    }
    // Cantilevered retro canopy roof with red/cream fascia trim
    opaqueParts.push({
      geo: new THREE.BoxGeometry(8.2, 0.65, 14.5),
      matrix: basis.clone().multiply(m4Pos(canopyD, padLocalY + 5.15, canopyZ)),
      color: 0xe8e5dc,
    });
    glowParts.push({
      geo: new THREE.BoxGeometry(8.3, 0.14, 14.6),
      matrix: basis.clone().multiply(m4Pos(canopyD, padLocalY + 5.15, canopyZ)),
      color: 0xff5a5f,
    });
    // Under-canopy fluorescent strip light tubes
    for (const fz of [canopyZ - 4.0, canopyZ, canopyZ + 4.0]) {
      glowParts.push({
        geo: new THREE.BoxGeometry(6.2, 0.1, 0.35),
        matrix: basis.clone().multiply(m4Pos(canopyD, padLocalY + 4.78, fz)),
        color: 0xe6f7ff,
      });
    }

    // 3. 1980s Chrome-Trimmed Neon Diner Building
    const dinerD = padCenterD + sSign * 5.2;
    const dinerZ = -11.5;
    opaqueParts.push({
      geo: new THREE.BoxGeometry(8.4, 3.8, 17.5),
      matrix: basis.clone().multiply(m4Pos(dinerD, padLocalY + 1.9, dinerZ)),
      color: 0xcfd5dd, // Brushed stainless diner body
    });
    // Diner roof parapet & HVAC boxes
    opaqueParts.push({
      geo: new THREE.BoxGeometry(8.8, 0.45, 17.9),
      matrix: basis.clone().multiply(m4Pos(dinerD, padLocalY + 3.95, dinerZ)),
      color: 0x334155,
    });
    opaqueParts.push({
      geo: new THREE.BoxGeometry(2.0, 0.85, 2.4),
      matrix: basis.clone().multiply(m4Pos(dinerD, padLocalY + 4.55, dinerZ - 3.0)),
      color: 0x64748b,
    });
    // Warm glowing diner wrap-around windows & roof neon trim
    glowParts.push({
      geo: new THREE.BoxGeometry(8.52, 1.45, 14.2),
      matrix: basis.clone().multiply(m4Pos(dinerD, padLocalY + 1.95, dinerZ)),
      color: 0xffbe66,
    });
    glowParts.push({
      geo: new THREE.BoxGeometry(8.9, 0.14, 18.0),
      matrix: basis.clone().multiply(m4Pos(dinerD, padLocalY + 3.72, dinerZ)),
      color: 0x38bdf8,
    });

    // 4. Parked Classic Coupes at Diner Curb (curved extruded profiles + 24-segment wheels)
    const buildParkedProfile = (): THREE.BufferGeometry => {
      const sh = new THREE.Shape();
      sh.moveTo(-2.15, 0.28);
      sh.lineTo(-2.1, 0.68);
      sh.lineTo(-1.25, 0.78);
      sh.lineTo(-0.62, 1.24);
      sh.lineTo(0.62, 1.24);
      sh.lineTo(1.22, 0.8);
      sh.lineTo(2.08, 0.66);
      sh.lineTo(2.14, 0.28);
      sh.closePath();
      const g = new THREE.ExtrudeGeometry(sh, {
        depth: 1.66,
        bevelEnabled: true,
        bevelThickness: 0.06,
        bevelSize: 0.05,
        bevelSegments: 2,
      });
      g.translate(0, 0, -0.83);
      g.rotateY(-Math.PI / 2);
      g.computeVertexNormals();
      return g;
    };
    const buildParkedWheel = (): THREE.BufferGeometry => {
      const w = new THREE.CylinderGeometry(0.32, 0.32, 0.22, 24);
      w.rotateZ(Math.PI / 2);
      return w;
    };
    for (const [cx, cz, col] of [
      [dinerD - sSign * 5.6, dinerZ - 4.2, 0x5c1d24],
      [dinerD - sSign * 5.6, dinerZ + 3.5, 0x1b2e4b],
    ] as const) {
      const carBasis = basis.clone().multiply(m4Pos(cx, padLocalY + 0.04, cz, 0, Math.PI * 0.48, 0));
      opaqueParts.push({ geo: buildParkedProfile(), matrix: carBasis.clone(), color: col });
      opaqueParts.push({
        geo: new THREE.BoxGeometry(1.48, 0.34, 1.4),
        matrix: carBasis.clone().multiply(m4Pos(0, 1.02, 0.02)),
        color: 0x0f172a,
      });
      for (const wx of [-0.82, 0.82]) {
        for (const wz of [-1.28, 1.28]) {
          opaqueParts.push({
            geo: buildParkedWheel(),
            matrix: carBasis.clone().multiply(m4Pos(wx, 0.32, wz)),
            color: 0x181a20,
          });
        }
      }
    }

    // 5. Tall Roadside Neon Pylon Sign ("STARLIGHT DINER • GAS")
    const pylonD = edgeD + sSign * 2.4;
    const pylonZ = 21.0;
    opaqueParts.push({
      geo: new THREE.CylinderGeometry(0.18, 0.24, 9.2, 14),
      matrix: basis.clone().multiply(m4Pos(pylonD, padLocalY + 4.6, pylonZ)),
      color: 0x475569,
    });
    const signGeo = new THREE.BoxGeometry(4.8, 2.4, 0.35);
    const signMesh = new THREE.Mesh(signGeo, this.dinerSignMat);
    signMesh.matrixAutoUpdate = false;
    signMesh.matrix.copy(basis).multiply(m4Pos(pylonD, padLocalY + 8.6, pylonZ));
    group.add(signMesh);
    geometries.push(signGeo);

    // Flagpole & Flag Anchor
    const flagD = edgeD + sSign * 3.0;
    const flagZ = -21.0;
    opaqueParts.push({
      geo: new THREE.CylinderGeometry(0.06, 0.09, 9.0, 12),
      matrix: basis.clone().multiply(m4Pos(flagD, padLocalY + 4.5, flagZ)),
      color: 0xe2e8f0,
    });
    const flagLocalPos = new THREE.Vector3(flagD, padLocalY + 8.4, flagZ).applyMatrix4(basis);
    flagAnchors.push({
      id: `${key}_flag`,
      absPos: flagLocalPos.add(anchorAbs),
      heightM: 1.4,
      tintHex: 0xef4444,
    });

    const opaqueGeo = mergeGeometryParts(opaqueParts);
    for (const p of opaqueParts) p.geo.dispose();
    const opaqueMesh = new THREE.Mesh(opaqueGeo, this.opaqueMat);
    opaqueMesh.castShadow = true;
    opaqueMesh.receiveShadow = true;
    group.add(opaqueMesh);
    geometries.push(opaqueGeo);

    const glowGeo = mergeGeometryParts(glowParts);
    for (const p of glowParts) p.geo.dispose();
    const glowMesh = new THREE.Mesh(glowGeo, this.emissiveMat);
    group.add(glowMesh);
    geometries.push(glowGeo);

    return {
      key,
      uStart: centerU - 45,
      uEnd: centerU + 45,
      anchorAbs,
      group,
      geometries,
      emissiveMesh: glowMesh,
      beaconMeshes: [],
      flagAnchors,
      drawCallCount: 3,
    };
  }

  private buildScenicOverlook(
    key: string,
    centerU: number,
    sp: WorldRoadSample,
    biome: BiomeWeights
  ): ActiveLandmark {
    // On Coastal, overlook sits on +X ocean cliff rim; on Alpine, on +X valley overlook rim
    const side: -1 | 1 = biome.coastal > 0.35 ? 1 : 1;
    const anchorAbs = sp.pos.clone();
    const basis = this.makeRoadBasisMatrix(sp, anchorAbs);

    const group = new THREE.Group();
    group.name = key;
    group.position.copy(anchorAbs).sub(this.originSync.worldOffset);

    const opaqueParts: GeometryPart[] = [];
    const glowParts: GeometryPart[] = [];
    const geometries: THREE.BufferGeometry[] = [];
    const flagAnchors: LandmarkFlagAnchor[] = [];

    const edgeD = side * (sp.halfAsphaltWidth + sp.shoulderWidth);
    const turnoutD = edgeD + side * 4.9;
    const roadEdgeY = sp.pos.y + sp.right.y * edgeD - anchorAbs.y;

    // 1. Paved Cantilever Turnout Deck Apron + Deep Cliff Retaining Wall (-4.5m skirt so hillslopes never float)
    opaqueParts.push({
      geo: new THREE.BoxGeometry(9.8, 4.6, 42.0),
      matrix: basis.clone().multiply(m4Pos(turnoutD, roadEdgeY - 2.32, 0)),
      color: 0x6f757e,
    });
    // Tapered turnout entry/exit ramps
    opaqueParts.push({
      geo: new THREE.BoxGeometry(5.8, 4.0, 16.0),
      matrix: basis.clone().multiply(m4Pos(edgeD + side * 2.4, roadEdgeY - 2.04, 24.0, 0, side * -0.26, 0)),
      color: 0x686e77,
    });
    opaqueParts.push({
      geo: new THREE.BoxGeometry(5.8, 4.0, 16.0),
      matrix: basis.clone().multiply(m4Pos(edgeD + side * 2.4, roadEdgeY - 2.04, -24.0, 0, side * 0.26, 0)),
      color: 0x686e77,
    });
    // Subterranean cliff/seabed concrete caisson columns plunging -22m downward
    for (const pz of [-17.5, -6.0, 6.0, 17.5]) {
      opaqueParts.push({
        geo: new THREE.BoxGeometry(2.2, 22.0, 2.4),
        matrix: basis.clone().multiply(m4Pos(turnoutD + side * 3.2, roadEdgeY - 11.4, pz)),
        color: 0x626870,
      });
    }

    // 2. Mortared Stone Parapet Wall along Scenic Rim
    const rimD = turnoutD + side * 4.55;
    opaqueParts.push({
      geo: new THREE.BoxGeometry(0.68, 1.05, 41.0),
      matrix: basis.clone().multiply(m4Pos(rimD, roadEdgeY + 0.5, 0)),
      color: 0x7c7469,
    });
    // Stone coping cap
    opaqueParts.push({
      geo: new THREE.BoxGeometry(0.84, 0.16, 41.4),
      matrix: basis.clone().multiply(m4Pos(rimD, roadEdgeY + 1.08, 0)),
      color: 0x9c9487,
    });

    const blenderOverlook = this.blenderRegistry?.cloneTemplate('landmark-scenic-overlook');
    if (blenderOverlook) {
      const holder = new THREE.Group();
      const ovBasis = basis.clone().multiply(
        m4Pos(turnoutD + side * 0.4, roadEdgeY, 0, 0, -Math.PI * 0.5, 0)
      );
      holder.applyMatrix4(ovBasis);
      this.normalizeCloneGroup(blenderOverlook.group);
      holder.add(blenderOverlook.group);
      group.add(holder);

      const flagZ = 14.5;
      const flagLocal = new THREE.Vector3(turnoutD + side * 2.5, roadEdgeY + 8.6, flagZ).applyMatrix4(basis);
      flagAnchors.push({
        id: `${key}_flag`,
        absPos: flagLocal.add(anchorAbs),
        heightM: 1.5,
        tintHex: 0x1d4ed8,
      });

      const opaqueGeo = mergeGeometryParts(opaqueParts);
      for (const p of opaqueParts) p.geo.dispose();
      const opaqueMesh = new THREE.Mesh(opaqueGeo, this.opaqueMat);
      opaqueMesh.castShadow = true;
      opaqueMesh.receiveShadow = true;
      group.add(opaqueMesh);
      geometries.push(opaqueGeo);

      return {
        key,
        uStart: centerU - 36,
        uEnd: centerU + 36,
        anchorAbs,
        group,
        geometries,
        beaconMeshes: [],
        flagAnchors,
        drawCallCount: 2,
      };
    }

    // 3. Heavy-Timber Picnic Shelter Pavilion & Tables
    const pavD = turnoutD + side * 0.9;
    const pavZ = -6.0;
    for (const px of [-2.4, 2.4]) {
      for (const pz of [-3.2, 3.2]) {
        opaqueParts.push({
          geo: new THREE.BoxGeometry(0.28, 3.2, 0.28),
          matrix: basis.clone().multiply(m4Pos(pavD + px, roadEdgeY + 1.6, pavZ + pz)),
          color: 0x5c3e28,
        });
      }
    }
    const roofShape = new THREE.Shape();
    roofShape.moveTo(-3.3, 0);
    roofShape.lineTo(0, 1.85);
    roofShape.lineTo(3.3, 0);
    roofShape.lineTo(3.15, -0.2);
    roofShape.lineTo(0, 1.58);
    roofShape.lineTo(-3.15, -0.2);
    roofShape.closePath();
    const gable = new THREE.ExtrudeGeometry(roofShape, {
      depth: 7.4,
      bevelEnabled: true,
      bevelThickness: 0.05,
      bevelSize: 0.04,
      bevelSegments: 2,
    });
    gable.translate(0, 0, -3.7);
    opaqueParts.push({
      geo: gable,
      matrix: basis.clone().multiply(m4Pos(pavD, roadEdgeY + 3.15, pavZ)),
      color: 0x475569,
    });
    // Timber picnic table & benches
    opaqueParts.push({
      geo: new THREE.BoxGeometry(1.4, 0.12, 2.6),
      matrix: basis.clone().multiply(m4Pos(pavD, roadEdgeY + 0.78, pavZ)),
      color: 0x7a5234,
    });
    opaqueParts.push({
      geo: new THREE.BoxGeometry(2.2, 0.45, 2.4),
      matrix: basis.clone().multiply(m4Pos(pavD, roadEdgeY + 0.35, pavZ)),
      color: 0x5c3e28,
    });

    // 4. Twin Coin-Operated Scenic Viewing Binoculars facing cliff vista
    for (const bz of [4.5, 10.5]) {
      opaqueParts.push({
        geo: new THREE.CylinderGeometry(0.08, 0.14, 1.35, 12),
        matrix: basis.clone().multiply(m4Pos(rimD - side * 1.1, roadEdgeY + 0.68, bz)),
        color: 0x475569,
      });
      opaqueParts.push({
        geo: new THREE.BoxGeometry(0.44, 0.16, 0.28),
        matrix: basis.clone().multiply(m4Pos(rimD - side * 0.95, roadEdgeY + 1.42, bz)),
        color: 0xcbd5e1,
      });
    }

    // 5. Warm Overlook Pole Lamps & Flagpole
    for (const lz of [-15.0, 15.0]) {
      opaqueParts.push({
        geo: new THREE.CylinderGeometry(0.08, 0.11, 4.4, 12),
        matrix: basis.clone().multiply(m4Pos(rimD - side * 0.8, roadEdgeY + 2.2, lz)),
        color: 0x2a313c,
      });
      glowParts.push({
        geo: new THREE.SphereGeometry(0.24, 16, 12),
        matrix: basis.clone().multiply(m4Pos(rimD - side * 0.8, roadEdgeY + 4.45, lz)),
        color: 0xffb35c,
      });
    }

    const flagD = turnoutD + side * 2.5;
    const flagZ = 16.5;
    opaqueParts.push({
      geo: new THREE.CylinderGeometry(0.06, 0.08, 8.2, 12),
      matrix: basis.clone().multiply(m4Pos(flagD, roadEdgeY + 4.1, flagZ)),
      color: 0xe2e8f0,
    });
    const flagLocalPos = new THREE.Vector3(flagD, roadEdgeY + 7.6, flagZ).applyMatrix4(basis);
    flagAnchors.push({
      id: `${key}_flag`,
      absPos: flagLocalPos.add(anchorAbs),
      heightM: 1.35,
      tintHex: 0x1d4ed8,
    });

    const opaqueGeo = mergeGeometryParts(opaqueParts);
    for (const p of opaqueParts) p.geo.dispose();
    const opaqueMesh = new THREE.Mesh(opaqueGeo, this.opaqueMat);
    opaqueMesh.castShadow = true;
    opaqueMesh.receiveShadow = true;
    group.add(opaqueMesh);
    geometries.push(opaqueGeo);

    const glowGeo = mergeGeometryParts(glowParts);
    for (const p of glowParts) p.geo.dispose();
    const glowMesh = new THREE.Mesh(glowGeo, this.emissiveMat);
    group.add(glowMesh);
    geometries.push(glowGeo);

    return {
      key,
      uStart: centerU - 36,
      uEnd: centerU + 36,
      anchorAbs,
      group,
      geometries,
      emissiveMesh: glowMesh,
      beaconMeshes: [],
      flagAnchors,
      drawCallCount: 2,
    };
  }

  private tryBuildBridgeSuperstructure(
    key: string,
    uStart: number,
    uEnd: number
  ): ActiveLandmark | null {
    // Verify bridge actually exists in this biome (Metropolis doesn't have gorge bridges)
    const midU = (uStart + uEnd) * 0.5;
    const midSp = getRoadSampleAtZ(-midU);
    if (!midSp.isBridge && midSp.bridgeGorgeDepth < 0.35) {
      return null;
    }

    // Refine exact start & end of bridge deck
    let bStart = midU;
    let bEnd = midU;
    for (let u = midU; u >= uStart - 40; u -= 10) {
      if (!getRoadSampleAtZ(-u).isBridge) break;
      bStart = u;
    }
    for (let u = midU; u <= uEnd + 40; u += 10) {
      if (!getRoadSampleAtZ(-u).isBridge) break;
      bEnd = u;
    }

    const spanLen = bEnd - bStart;
    if (spanLen < 80) return null;

    const tower1U = bStart + spanLen * 0.28;
    const tower2U = bStart + spanLen * 0.72;
    const sp1 = getRoadSampleAtZ(-tower1U);
    const sp2 = getRoadSampleAtZ(-tower2U);
    const anchorAbs = midSp.pos.clone();

    const group = new THREE.Group();
    group.name = key;
    group.position.copy(anchorAbs).sub(this.originSync.worldOffset);

    const parts: GeometryPart[] = [];
    const beaconParts: GeometryPart[] = [];
    const geometries: THREE.BufferGeometry[] = [];
    const beaconMeshes: THREE.Mesh[] = [];
    const flagAnchors: LandmarkFlagAnchor[] = [];

    const towerHeight = 34.0;
    const towerBaseBelow = -2.8;

    // 1. Twin Monumental Steel H-Frame Bridge Towers
    const towerSaddles: Array<{ left: THREE.Vector3; right: THREE.Vector3 }> = [];
    const hasBlenderPylon = Boolean(this.blenderRegistry?.getEntry('landmark-bridge-pylon'));

    for (const tSp of [sp1, sp2]) {
      const bMat = this.makeRoadBasisMatrix(tSp, anchorAbs);
      const colD = tSp.halfAsphaltWidth + 1.15;
      const totalH = towerHeight - towerBaseBelow;
      const midY = (towerHeight + towerBaseBelow) * 0.5;

      const pylonClone = hasBlenderPylon ? this.blenderRegistry?.cloneTemplate('landmark-bridge-pylon') : null;
      if (pylonClone) {
        const holder = new THREE.Group();
        const pylonMat = bMat.clone().multiply(m4Pos(0, -1.8, 0, 0, 0, 0, 1.08, 1.0, 1.0));
        holder.applyMatrix4(pylonMat);
        holder.add(pylonClone.group);
        group.add(holder);
        pylonClone.group.traverse((obj) => {
          const m = obj as THREE.Mesh;
          if (m.isMesh && /Aviation_Beacon/i.test(m.name)) {
            beaconMeshes.push(m);
          }
        });
      } else {
        for (const s of [-1, 1] as const) {
          parts.push({
            geo: new THREE.BoxGeometry(1.45, totalH, 1.85),
            matrix: bMat.clone().multiply(m4Pos(s * colD, midY, 0)),
            color: 0x475569,
          });
          // Stepped steel cap saddle
          parts.push({
            geo: new THREE.BoxGeometry(1.9, 1.4, 2.2),
            matrix: bMat.clone().multiply(m4Pos(s * colD, towerHeight + 0.5, 0)),
            color: 0x64748b,
          });

          // Red aviation beacon atop each tower leg (batched into single mesh)
          const bLocal = new THREE.Vector3(s * colD, towerHeight + 1.55, 0).applyMatrix4(bMat);
          beaconParts.push({
            geo: this.beaconGeo.clone(),
            matrix: m4Pos(bLocal.x, bLocal.y, bLocal.z),
          });
        }

        // Tower upper & mid portal crossbeams + X-bracing
        const portalW = colD * 2 - 0.5;
        for (const cy of [12.5, 22.0, 31.0]) {
          parts.push({
            geo: new THREE.BoxGeometry(portalW, 1.65, 1.35),
            matrix: bMat.clone().multiply(m4Pos(0, cy, 0)),
            color: 0x526071,
          });
        }
        // X-brace struts in upper portal bay
        for (const tilt of [-0.62, 0.62]) {
          parts.push({
            geo: new THREE.BoxGeometry(0.45, 14.5, 0.45),
            matrix: bMat.clone().multiply(m4Pos(0, 26.5, 0, 0, 0, tilt)),
            color: 0x64748b,
          });
        }
      }

      const saddleL = new THREE.Vector3(-colD, towerHeight, 0).applyMatrix4(bMat);
      const saddleR = new THREE.Vector3(colD, towerHeight, 0).applyMatrix4(bMat);
      towerSaddles.push({ left: saddleL, right: saddleR });

      // Tower-top flag anchor
      const flagLocal = new THREE.Vector3(colD, towerHeight + 1.2, 0).applyMatrix4(bMat);
      flagAnchors.push({
        id: `${key}_towerFlag_${towerSaddles.length}`,
        absPos: flagLocal.add(anchorAbs),
        heightM: 1.8,
        tintHex: 0xf59e0b,
      });
    }

    // 2. Main Parabolic Suspension Cables + Vertical Suspender Hangers every 10m
    const cablePts = 28;
    const cableGeo = new THREE.CylinderGeometry(0.22, 0.22, 1.0, 12);
    const hangerGeo = new THREE.CylinderGeometry(0.055, 0.055, 1.0, 10);

    const evalCableY = (u: number, deckY: number): number => {
      if (u < tower1U) {
        const t = THREE.MathUtils.clamp((u - bStart) / Math.max(1, tower1U - bStart), 0, 1);
        return THREE.MathUtils.lerp(deckY + 0.5, sp1.pos.y + towerHeight, Math.pow(t, 1.35)) - anchorAbs.y;
      }
      if (u <= tower2U) {
        const t = THREE.MathUtils.clamp((u - tower1U) / Math.max(1, tower2U - tower1U), 0, 1);
        const chordY = THREE.MathUtils.lerp(sp1.pos.y + towerHeight, sp2.pos.y + towerHeight, t);
        const sag = 24.5 * 4.0 * t * (1.0 - t);
        return chordY - sag - anchorAbs.y;
      }
      const t = THREE.MathUtils.clamp((u - tower2U) / Math.max(1, bEnd - tower2U), 0, 1);
      return THREE.MathUtils.lerp(sp2.pos.y + towerHeight, deckY + 0.5, Math.pow(t, 0.72)) - anchorAbs.y;
    };

    const upVec = new THREE.Vector3(0, 1, 0);
    const segDir = new THREE.Vector3();
    const segMid = new THREE.Vector3();
    const segQuat = new THREE.Quaternion();

    for (const side of [-1, 1] as const) {
      let prevPt: THREE.Vector3 | null = null;
      for (let i = 0; i <= cablePts; i++) {
        const t = i / cablePts;
        const u = THREE.MathUtils.lerp(bStart, bEnd, t);
        const sp = getRoadSampleAtZ(-u);
        const colD = side * (sp.halfAsphaltWidth + 1.15);
        const cy = evalCableY(u, sp.pos.y);

        const pt = new THREE.Vector3(
          sp.pos.x + sp.right.x * colD - anchorAbs.x,
          cy,
          sp.pos.z + sp.right.z * colD - anchorAbs.z
        );

        if (prevPt) {
          segDir.subVectors(pt, prevPt);
          const len = segDir.length();
          if (len > 0.1) {
            segDir.normalize();
            segMid.addVectors(prevPt, pt).multiplyScalar(0.5);
            segQuat.setFromUnitVectors(upVec, segDir);
            this.tmpMat4.compose(segMid, segQuat, new THREE.Vector3(1, len + 0.15, 1));
            parts.push({ geo: cableGeo.clone(), matrix: this.tmpMat4.clone(), color: 0x94a3b8 });
          }
        }
        prevPt = pt;
      }

      // Vertical Suspender Hanger Cables every 10m
      for (let hu = bStart + 10; hu < bEnd - 8; hu += 10) {
        const sp = getRoadSampleAtZ(-hu);
        const colD = side * (sp.halfAsphaltWidth + 1.15);
        const topY = evalCableY(hu, sp.pos.y);
        const botY = sp.pos.y + sp.right.y * colD + 0.25 - anchorAbs.y;
        const hLen = topY - botY;
        if (hLen < 1.2) continue;

        const hx = sp.pos.x + sp.right.x * colD - anchorAbs.x;
        const hz = sp.pos.z + sp.right.z * colD - anchorAbs.z;
        parts.push({
          geo: hangerGeo.clone(),
          matrix: m4Pos(hx, botY + hLen * 0.5, hz, 0, 0, 0, 1, hLen, 1),
          color: 0xcbd5e1,
        });
      }
    }

    cableGeo.dispose();
    hangerGeo.dispose();

    const mergedGeo = mergeGeometryParts(parts);
    for (const p of parts) p.geo.dispose();
    const bridgeMesh = new THREE.Mesh(mergedGeo, this.opaqueMat);
    bridgeMesh.castShadow = true;
    bridgeMesh.receiveShadow = true;
    group.add(bridgeMesh);
    geometries.push(mergedGeo);

    let extraDraw = 0;
    if (beaconParts.length > 0) {
      const bGeo = mergeGeometryParts(beaconParts);
      for (const bp of beaconParts) bp.geo.dispose();
      const bMesh = new THREE.Mesh(bGeo, this.beaconMat);
      group.add(bMesh);
      geometries.push(bGeo);
      beaconMeshes.push(bMesh);
      extraDraw = 1;
    }

    return {
      key,
      uStart: bStart - 20,
      uEnd: bEnd + 20,
      anchorAbs,
      group,
      geometries,
      beaconMeshes,
      flagAnchors,
      drawCallCount: 1 + extraDraw,
    };
  }

  private tryBuildCoastalSailboat(
    key: string,
    centerU: number,
    slotIdx: number
  ): ActiveLandmark | null {
    if (!this.blenderRegistry) return null;
    const sp = getRoadSampleAtZ(-centerU);
    if (sp.isTunnel) return null;
    const biome = getBiomeBlend(sp.absZ, this.tmpBiome);
    if (biome.coastal < 0.45) return null;

    const offshore = 72 + ((slotIdx * 37) % 58);
    const absX = sp.pos.x + sp.right.x * offshore;
    const absZ = sp.pos.z + sp.right.z * offshore;
    const terr = getTerrainHeight(absX, absZ, this.tmpTerrain);
    if (terr.height > COASTAL_OCEAN_Y + 0.35) return null;

    const boatClone = this.blenderRegistry.cloneTemplate('landmark-sailboat');
    if (!boatClone) return null;

    const anchorAbs = new THREE.Vector3(absX, COASTAL_OCEAN_Y, absZ);
    const group = new THREE.Group();
    group.name = key;
    group.position.copy(anchorAbs).sub(this.originSync.worldOffset);

    const yaw = (slotIdx * 1.17) % (Math.PI * 2);
    const roll = Math.sin(slotIdx * 2.3) * 0.06;
    boatClone.group.rotation.set(0, yaw, roll);
    boatClone.group.scale.setScalar(1.2);
    this.normalizeCloneGroup(boatClone.group);
    group.add(boatClone.group);

    return {
      key,
      uStart: centerU - 24,
      uEnd: centerU + 24,
      anchorAbs,
      group,
      geometries: [],
      beaconMeshes: [],
      flagAnchors: [],
      drawCallCount: 2,
    };
  }

  public upgradeWithBlenderAssets(registry: BlenderAssetRegistry): void {
    this.blenderRegistry = registry;
    // Rebuild active landmarks so existing ones swap to Blender geometry immediately
    this.reset();
  }

  public dispose(): void {
    this.reset();
    this.container.removeFromParent();
    this.opaqueMat.dispose();
    this.emissiveMat.dispose();
    this.beaconMat.dispose();
    this.dinerSignMat.dispose();
    this.dinerSignTex.dispose();
    this.beaconGeo.dispose();
  }
}
