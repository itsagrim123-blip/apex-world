import * as THREE from 'three';
import { sampleBiomeBlend } from './Biomes';
import { CHUNK_LENGTH_M } from './RoadMeshBuilder';
import { GUARDRAIL_OFFSET, ROAD_HALF_WIDTH, RoadSpline } from './RoadSpline';

interface SceneryChunk {
  group: THREE.Group;
  instanced: THREE.InstancedMesh[];
}

function createPalmCrownGeometry(): THREE.BufferGeometry {
  // 7 curved drooping radial palm fronds merged into one efficient geometry
  const fronds = 7;
  const segs = 4;
  const pos: number[] = [];
  const idx: number[] = [];

  for (let f = 0; f < fronds; f++) {
    const angle = (f / fronds) * Math.PI * 2 + 0.15;
    const cosA = Math.cos(angle);
    const sinA = Math.sin(angle);
    const perpX = -sinA;
    const perpZ = cosA;
    const base = pos.length / 3;

    for (let s = 0; s <= segs; s++) {
      const t = s / segs;
      const r = t * 3.1;
      const y = Math.sin(t * Math.PI * 0.72) * 0.65 - t * t * 1.15;
      const halfW = Math.sin(Math.max(0.08, t) * Math.PI * 0.88) * 0.48;
      const cx = cosA * r;
      const cz = sinA * r;
      pos.push(cx - perpX * halfW, y, cz - perpZ * halfW);
      pos.push(cx + perpX * halfW, y, cz + perpZ * halfW);
    }

    for (let s = 0; s < segs; s++) {
      const a = base + s * 2;
      const b = a + 2;
      idx.push(a, a + 1, b, a + 1, b + 1, b);
    }
  }

  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3));
  geo.setIndex(idx);
  geo.computeVertexNormals();
  return geo;
}

function makeSkylineTexture(): THREE.CanvasTexture {
  const c = document.createElement('canvas');
  c.width = 128;
  c.height = 256;
  const ctx = c.getContext('2d')!;
  ctx.fillStyle = '#090d18';
  ctx.fillRect(0, 0, 128, 256);

  for (let y = 8; y < 248; y += 10) {
    for (let x = 6; x < 122; x += 12) {
      const r = Math.sin(x * 12.9 + y * 78.2) * 43758.5453;
      const frac = r - Math.floor(r);
      if (frac > 0.36) {
        ctx.fillStyle = frac > 0.85 ? '#38bdf8' : frac > 0.65 ? '#fde68a' : '#f472b6';
        ctx.fillRect(x, y, 7, 5);
      }
    }
  }
  const tex = new THREE.CanvasTexture(c);
  tex.wrapS = THREE.RepeatWrapping;
  tex.wrapT = THREE.RepeatWrapping;
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

/**
 * Streams biome-specific InstancedMesh roadside props:
 * - Reflective road cats-eyes
 * - Highway lampposts with dynamic night-reactive emissives
 * - Coastal palms & rocks, Alpine pines & cliffs, Neon gantries & city towers, Canyon mesas & boulders
 */
export class SceneryManager {
  public readonly container = new THREE.Group();
  private readonly chunks = new Map<number, SceneryChunk>();

  // Shared geometries & materials (zero per-chunk material allocations)
  private readonly catsEyeGeo = new THREE.BoxGeometry(0.18, 0.04, 0.28);
  private readonly catsEyeMat = new THREE.MeshBasicMaterial({
    color: new THREE.Color(2.2, 2.0, 1.3),
    toneMapped: false,
  });

  private readonly postGeo = new THREE.CylinderGeometry(0.09, 0.13, 7.2, 6);
  private readonly postMat = new THREE.MeshStandardMaterial({
    color: 0x4b5563,
    metalness: 0.7,
    roughness: 0.38,
  });

  private readonly bulbGeo = new THREE.BoxGeometry(0.9, 0.14, 0.32);
  private readonly bulbMat = new THREE.MeshBasicMaterial({
    color: new THREE.Color(1.0, 0.9, 0.7),
    toneMapped: false,
  });

  private readonly palmTrunkGeo = new THREE.CylinderGeometry(0.14, 0.28, 7.5, 6);
  private readonly palmTrunkMat = new THREE.MeshStandardMaterial({ color: 0x6b4f3a, roughness: 0.9 });
  private readonly palmCrownGeo = createPalmCrownGeometry();
  private readonly palmCrownMat = new THREE.MeshStandardMaterial({
    color: 0x2f6b3c,
    roughness: 0.76,
    side: THREE.DoubleSide,
  });

  private readonly pineTrunkGeo = new THREE.CylinderGeometry(0.18, 0.26, 3.2, 6);
  private readonly pineFoliageGeo = new THREE.ConeGeometry(2.1, 7.2, 7);
  private readonly pineFoliageMat = new THREE.MeshStandardMaterial({ color: 0x1e432b, roughness: 0.85 });

  private readonly mesaGeo = new THREE.CylinderGeometry(5.5, 9.2, 16, 7);
  private readonly mesaMat = new THREE.MeshStandardMaterial({ color: 0x99442a, roughness: 0.94 });

  private readonly gantryPillarGeo = new THREE.BoxGeometry(0.45, 8.8, 0.45);
  private readonly gantryBeamGeo = new THREE.BoxGeometry(20.0, 0.55, 0.65);
  private readonly gantryStripGeo = new THREE.BoxGeometry(17.5, 0.18, 0.22);
  private readonly gantryStripMat = new THREE.MeshBasicMaterial({
    color: new THREE.Color(0.25, 2.6, 3.2),
    toneMapped: false,
  });

  private readonly skylineTex = makeSkylineTexture();
  private readonly skylineGeo = new THREE.BoxGeometry(1, 1, 1);
  private readonly skylineMat = new THREE.MeshStandardMaterial({
    map: this.skylineTex,
    emissiveMap: this.skylineTex,
    emissive: new THREE.Color(0xffffff),
    emissiveIntensity: 0.8,
    roughness: 0.45,
    metalness: 0.4,
  });

  private readonly dummy = new THREE.Object3D();

  constructor() {
    this.palmTrunkGeo.translate(0, 3.75, 0);
    this.pineTrunkGeo.translate(0, 1.6, 0);
    this.pineFoliageGeo.translate(0, 5.4, 0);
    this.postGeo.translate(0, 3.6, 0);
    this.gantryPillarGeo.translate(0, 4.4, 0);
    this.mesaGeo.translate(0, 7.5, 0);
  }

  public onOriginShift(shift: THREE.Vector3): void {
    for (const chunk of this.chunks.values()) {
      chunk.group.position.sub(shift);
    }
  }

  public clear(): void {
    for (const chunk of this.chunks.values()) {
      this.container.remove(chunk.group);
      for (const im of chunk.instanced) im.dispose();
    }
    this.chunks.clear();
  }

  public update(playerS: number, spline: RoadSpline, nightFactor: number): void {
    // Adjust emissive brightness cleanly with night factor
    const lampGlow = 0.25 + nightFactor * 2.6;
    this.bulbMat.color.setRGB(lampGlow * 1.1, lampGlow * 0.88, lampGlow * 0.58);
    this.catsEyeMat.color.setRGB(0.6 + nightFactor * 2.2, 0.5 + nightFactor * 1.9, 0.3 + nightFactor * 1.0);
    this.skylineMat.emissiveIntensity = 0.25 + nightFactor * 1.5;

    const currentIdx = Math.floor(playerS / CHUNK_LENGTH_M);
    const minIdx = Math.max(0, currentIdx - 2);
    const maxIdx = currentIdx + 5;

    for (const [idx, chunk] of this.chunks.entries()) {
      if (idx < minIdx) {
        this.container.remove(chunk.group);
        for (const im of chunk.instanced) im.dispose();
        this.chunks.delete(idx);
      }
    }

    for (let idx = minIdx; idx <= maxIdx; idx++) {
      if (!this.chunks.has(idx)) {
        const chunk = this.buildChunk(idx, spline);
        this.chunks.set(idx, chunk);
        this.container.add(chunk.group);
      }
    }
  }

  private addInstances(
    group: THREE.Group,
    list: THREE.InstancedMesh[],
    geo: THREE.BufferGeometry,
    mat: THREE.Material,
    matrices: THREE.Matrix4[],
    castShadow = false
  ): void {
    if (matrices.length === 0) return;
    const im = new THREE.InstancedMesh(geo, mat, matrices.length);
    for (let i = 0; i < matrices.length; i++) {
      im.setMatrixAt(i, matrices[i]);
    }
    im.instanceMatrix.needsUpdate = true;
    im.computeBoundingSphere();
    im.castShadow = castShadow;
    im.receiveShadow = false;
    group.add(im);
    list.push(im);
  }

  private buildChunk(chunkIdx: number, spline: RoadSpline): SceneryChunk {
    const startS = chunkIdx * CHUNK_LENGTH_M;
    const group = new THREE.Group();
    const instanced: THREE.InstancedMesh[] = [];

    const anchor = spline.sampleAtS(startS).pos.clone();
    group.position.copy(anchor);

    const catsEyes: THREE.Matrix4[] = [];
    const posts: THREE.Matrix4[] = [];
    const bulbs: THREE.Matrix4[] = [];
    const palmTrunks: THREE.Matrix4[] = [];
    const palmCrowns: THREE.Matrix4[] = [];
    const pineTrunks: THREE.Matrix4[] = [];
    const pineCrowns: THREE.Matrix4[] = [];
    const mesas: THREE.Matrix4[] = [];
    const gantryPillars: THREE.Matrix4[] = [];
    const gantryBeams: THREE.Matrix4[] = [];
    const gantryStrips: THREE.Matrix4[] = [];
    const skylineBuildings: THREE.Matrix4[] = [];

    const step = 12.5;
    for (let ds = 0; ds < CHUNK_LENGTH_M; ds += step) {
      const s = startS + ds;
      const sp = spline.sampleAtS(s);
      const biome = sampleBiomeBlend(s);
      const lx = sp.pos.x - anchor.x;
      const ly = sp.pos.y - anchor.y;
      const lz = sp.pos.z - anchor.z;

      const yaw = Math.atan2(sp.tangent.x, sp.tangent.z);

      // 1. Reflective cats-eyes along road edge lines & center
      for (const lat of [-ROAD_HALF_WIDTH + 0.35, 0, ROAD_HALF_WIDTH - 0.35]) {
        this.dummy.position.set(lx + sp.right.x * lat, ly + sp.right.y * lat + 0.02, lz + sp.right.z * lat);
        this.dummy.rotation.set(0, yaw, 0);
        this.dummy.scale.set(1, 1, 1);
        this.dummy.updateMatrix();
        catsEyes.push(this.dummy.matrix.clone());
      }

      // 2. Roadside Lampposts every 37.5m (outside tunnels)
      if (!sp.isTunnel && Math.round(ds / step) % 3 === 0) {
        const side = Math.round(s / step) % 2 === 0 ? -1 : 1;
        const postD = side * (GUARDRAIL_OFFSET + 0.85);
        this.dummy.position.set(lx + sp.right.x * postD, ly + sp.right.y * postD, lz + sp.right.z * postD);
        this.dummy.rotation.set(0, yaw, 0);
        this.dummy.scale.set(1, 1, 1);
        this.dummy.updateMatrix();
        posts.push(this.dummy.matrix.clone());

        // Arm bulb overhanging road shoulder
        const bulbD = postD - side * 1.1;
        this.dummy.position.set(lx + sp.right.x * bulbD, ly + sp.right.y * bulbD + 7.1, lz + sp.right.z * bulbD);
        this.dummy.rotation.set(0, yaw, 0);
        this.dummy.scale.set(1, 1, 1);
        this.dummy.updateMatrix();
        bulbs.push(this.dummy.matrix.clone());
      }

      if (sp.isTunnel || sp.isBridge) continue;
      // Keep foliage clear of tunnel mountain portals (+/- 38m)
      if (spline.sampleAtS(s + 38).isTunnel || spline.sampleAtS(Math.max(0, s - 38)).isTunnel) continue;

      const bId = biome.primary.id;
      const hash = Math.abs(Math.sin(s * 12.9898) * 43758.5453) % 1;

      // 3. Biome-specific roadside props
      if (bId === 'coastal') {
        if (Math.round(ds / step) % 2 !== 0) continue;
        // Palms mostly on left coastal bluff & occasional right shoulder
        for (const side of [-1, 1]) {
          if (side === 1 && hash > 0.32) continue;
          const dist = side * (15.5 + hash * 15);
          const sc = 0.85 + hash * 0.55;
          const px = lx + sp.right.x * dist;
          const py = ly + sp.right.y * dist + (side < 0 ? 0.5 : -0.3);
          const pz = lz + sp.right.z * dist;

          this.dummy.position.set(px, py, pz);
          this.dummy.rotation.set((hash - 0.5) * 0.16, hash * Math.PI * 2, (hash - 0.5) * 0.14);
          this.dummy.scale.set(sc, sc, sc);
          this.dummy.updateMatrix();
          palmTrunks.push(this.dummy.matrix.clone());

          const crownTop = new THREE.Vector3(0, 7.3 * sc, 0).applyEuler(this.dummy.rotation);
          this.dummy.position.set(px + crownTop.x, py + crownTop.y, pz + crownTop.z);
          this.dummy.scale.set(sc, sc, sc);
          this.dummy.updateMatrix();
          palmCrowns.push(this.dummy.matrix.clone());
        }
      } else if (bId === 'alpine') {
        for (const side of [-1, 1]) {
          const dist = side * (14.5 + ((hash * 7.3 + (side > 0 ? 0.4 : 0)) % 1) * 18);
          const absDist = Math.abs(dist);
          const sc = 0.8 + hash * 0.75;
          const px = lx + sp.right.x * dist;
          // Embed pine roots solidly along terrain shoulder without hovering over dips
          const slopeEstimate = Math.max(0, (absDist - 11.5) / 150) * 32;
          const py = ly + sp.right.y * dist + slopeEstimate * 0.4 - 0.65;
          const pz = lz + sp.right.z * dist;

          this.dummy.position.set(px, py, pz);
          this.dummy.rotation.set(0, hash * 6.28, 0);
          this.dummy.scale.set(sc, sc, sc);
          this.dummy.updateMatrix();
          pineTrunks.push(this.dummy.matrix.clone());
          pineCrowns.push(this.dummy.matrix.clone());
        }
      } else if (bId === 'metropolis') {
        // Glowing highway gantries every 62.5m
        if (Math.round(ds / step) % 5 === 0) {
          for (const side of [-1, 1]) {
            const gd = side * (GUARDRAIL_OFFSET + 0.5);
            this.dummy.position.set(lx + sp.right.x * gd, ly + sp.right.y * gd, lz + sp.right.z * gd);
            this.dummy.rotation.set(0, yaw, 0);
            this.dummy.scale.set(1, 1, 1);
            this.dummy.updateMatrix();
            gantryPillars.push(this.dummy.matrix.clone());
          }
          this.dummy.position.set(lx, ly + 8.6, lz);
          this.dummy.rotation.set(0, yaw, 0);
          this.dummy.scale.set(1, 1, 1);
          this.dummy.updateMatrix();
          gantryBeams.push(this.dummy.matrix.clone());

          this.dummy.position.set(lx, ly + 8.35, lz);
          this.dummy.updateMatrix();
          gantryStrips.push(this.dummy.matrix.clone());
        }

        // Distant city skyline silhouettes with glowing windows
        if (Math.round(ds / step) % 2 === 0) {
          for (const side of [-1, 1]) {
            const dist = side * (42 + hash * 85);
            const h = 38 + ((hash * 19.3) % 1) * 78;
            const w = 14 + hash * 18;
            this.dummy.position.set(
              lx + sp.right.x * dist,
              ly + h * 0.5 - 6,
              lz + sp.right.z * dist
            );
            this.dummy.rotation.set(0, yaw, 0);
            this.dummy.scale.set(w, h, w);
            this.dummy.updateMatrix();
            skylineBuildings.push(this.dummy.matrix.clone());
          }
        }
      } else if (bId === 'desert') {
        if (Math.round(ds / step) % 3 === 0) {
          const side = Math.round(s / step) % 2 === 0 ? -1 : 1;
          const dist = side * (32 + hash * 45);
          const scXZ = 1.2 + hash * 1.8;
          const scY = 1.0 + hash * 2.2;
          this.dummy.position.set(lx + sp.right.x * dist, ly + sp.right.y * dist - 1, lz + sp.right.z * dist);
          this.dummy.rotation.set(0, hash * Math.PI * 2, 0);
          this.dummy.scale.set(scXZ, scY, scXZ);
          this.dummy.updateMatrix();
          mesas.push(this.dummy.matrix.clone());
        }
      }
    }

    this.addInstances(group, instanced, this.catsEyeGeo, this.catsEyeMat, catsEyes);
    this.addInstances(group, instanced, this.postGeo, this.postMat, posts);
    this.addInstances(group, instanced, this.bulbGeo, this.bulbMat, bulbs);
    this.addInstances(group, instanced, this.palmTrunkGeo, this.palmTrunkMat, palmTrunks, true);
    this.addInstances(group, instanced, this.palmCrownGeo, this.palmCrownMat, palmCrowns, true);
    this.addInstances(group, instanced, this.pineTrunkGeo, this.palmTrunkMat, pineTrunks, true);
    this.addInstances(group, instanced, this.pineFoliageGeo, this.pineFoliageMat, pineCrowns, true);
    this.addInstances(group, instanced, this.mesaGeo, this.mesaMat, mesas, true);
    this.addInstances(group, instanced, this.gantryPillarGeo, this.postMat, gantryPillars);
    this.addInstances(group, instanced, this.gantryBeamGeo, this.postMat, gantryBeams);
    this.addInstances(group, instanced, this.gantryStripGeo, this.gantryStripMat, gantryStrips);
    this.addInstances(group, instanced, this.skylineGeo, this.skylineMat, skylineBuildings);

    return { group, instanced };
  }

  public dispose(): void {
    this.clear();
    this.catsEyeGeo.dispose();
    this.catsEyeMat.dispose();
    this.postGeo.dispose();
    this.postMat.dispose();
    this.bulbGeo.dispose();
    this.bulbMat.dispose();
    this.palmTrunkGeo.dispose();
    this.palmTrunkMat.dispose();
    this.palmCrownGeo.dispose();
    this.palmCrownMat.dispose();
    this.pineTrunkGeo.dispose();
    this.pineFoliageGeo.dispose();
    this.pineFoliageMat.dispose();
    this.mesaGeo.dispose();
    this.mesaMat.dispose();
    this.gantryPillarGeo.dispose();
    this.gantryBeamGeo.dispose();
    this.gantryStripGeo.dispose();
    this.gantryStripMat.dispose();
    this.skylineGeo.dispose();
    this.skylineMat.dispose();
    this.skylineTex.dispose();
  }
}
