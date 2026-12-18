import * as THREE from 'three';
import {
  getBiomeBlend,
  getRoadSampleAtZ,
  getTerrainHeight,
  type BiomeWeights,
  type TerrainSample,
  type WorldRoadSample,
} from '../WorldQuery';
import { WorldEnvironmentState } from '../WorldEnvironmentState';
import { PERF_BUDGET, normalizeMaterialTextureSpaces } from '../../core/PerfAndLookSpec';
import { HIGHWAY_CHUNK_LENGTH_M } from '../road/HighwayRoadSystem';
import { mergeGeometryParts, type GeometryPart } from '../road/GeomUtils';
import { hash1D, OriginSync } from '../road/OriginSync';
import { createPropGeometryLibrary, type PropGeometryLibrary } from './PropGeometries';
import { createPropsTextureAtlas, SIGN_UV, type PropsTextureAtlasBundle, type UVRect } from './SignAtlas';

const CHUNK_SEGMENTS = 40; // 5m steps matching HighwayRoadSystem
const SHADOW_MAX_DIST_M = 55;
const MID_LOD_DIST_M = 95;
const FRUSTUM_MIN_COS = 0.36;

const MAX_COBRA_POLES = 260;
const MAX_MEDIAN_GANTRIES = 140;
const MAX_WOOD_POLES = 200;
const MAX_CATENARY_CABLES = 620;
const MAX_BOLLARDS = 220;
const MAX_LAMPS = 760;
const MAX_REFLECTORS = 820;
const MAX_SIGNS = 280;
const MAX_SIGN_POSTS = 220;
const MAX_SIGN_GANTRIES = 16;
const MAX_TUNNEL_FANS = 48;
const MAX_CITY_TOWERS = 260;
const MAX_BILLBOARDS = 48;
const MAX_CRANES = 32;
const MAX_BIOME_STRUCTS = 96;

interface PlacementRecord {
  absPos: THREE.Vector3;
  quat: THREE.Quaternion;
  scale: THREE.Vector3;
}

interface LampPlacement {
  absPos: THREE.Vector3;
  poolAbsPos: THREE.Vector3;
  quat: THREE.Quaternion;
  poolQuat: THREE.Quaternion;
  color: THREE.Color;
  isTunnel: boolean;
  isFlickering: boolean;
  flickerSeed: number;
  lensScale: THREE.Vector3;
  haloScale: number;
  poolScaleX: number;
  poolScaleZ: number;
}

const MAX_GUARDRAIL_SEGS = 2800;
const MAX_JERSEY_BARRIERS = 1600;
const MAX_CHEVRONS = 256;
const MAX_TUNNEL_PORTALS = 16;

interface SignPlacement extends PlacementRecord {
  uvRect: UVRect;
  emissiveBoost: number;
}

interface WoodPolePlacement extends PlacementRecord {
  hasTransformer: boolean;
  uCoord: number;
  side: -1 | 1;
  insulatorsAbs: [THREE.Vector3, THREE.Vector3, THREE.Vector3];
}

interface TunnelFanPlacement extends PlacementRecord {
  phase: number;
  speed: number;
}

interface TowerPlacement extends PlacementRecord {
  tint: THREE.Color;
}

interface BillboardPlacement extends PlacementRecord {
  boardIndex: number;
}

interface BiomeStructPlacement extends PlacementRecord {
  kind: 'shack' | 'lodge' | 'tank' | 'rock_marker' | 'snowshed';
}

interface PropsChunkData {
  chunkIdx: number;
  uStart: number;
  uEnd: number;
  anchorAbs: THREE.Vector3;
  group: THREE.Group;
  geometries: THREE.BufferGeometry[];
  guardrailMesh: THREE.Mesh | null;
  concreteMesh: THREE.Mesh | null;
  drawCallCount: number;

  cobraPoles: PlacementRecord[];
  medianGantries: PlacementRecord[];
  woodPoles: WoodPolePlacement[];
  bollards: PlacementRecord[];
  lamps: LampPlacement[];
  reflectors: Array<PlacementRecord & { color: THREE.Color }>;
  signs: SignPlacement[];
  signPosts: PlacementRecord[];
  signGantries: PlacementRecord[];
  tunnelFans: TunnelFanPlacement[];
  cityTowers: TowerPlacement[];
  billboards: BillboardPlacement[];
  harborCranes: PlacementRecord[];
  biomeStructs: BiomeStructPlacement[];
  guardrailSegs: PlacementRecord[];
  jerseyBarriers: PlacementRecord[];
  chevrons: PlacementRecord[];
  tunnelPortals: PlacementRecord[];
}

function createEmptyRoadSample(): WorldRoadSample {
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
 * Streams regional streetlights, volumetric halos, ground light pools, corrugated W-beam guardrails,
 * Jersey barriers, utility poles + catenary wires, sign gantries, chevrons, concrete tunnels with spinning
 * jet fans, Metropolis illuminated high-rise skyline, neon billboards, harbor cranes, and biome architecture.
 */
export class RoadsidePropsSystem {
  public readonly container = new THREE.Group();
  private readonly instancedRoot = new THREE.Group();
  private readonly atlas: PropsTextureAtlasBundle;
  private readonly geoLib: PropGeometryLibrary;
  private readonly originSync = new OriginSync();

  private readonly chunks = new Map<number, PropsChunkData>();
  private needsRepack = false;

  // Shared materials
  private readonly vertexColorMat: THREE.MeshStandardMaterial;
  private readonly concreteMat: THREE.MeshStandardMaterial;
  private readonly tunnelTileMat: THREE.MeshStandardMaterial;
  private readonly catenaryMat: THREE.MeshBasicMaterial;
  private readonly lampLensMat: THREE.MeshBasicMaterial;
  private readonly lampHaloMat: THREE.ShaderMaterial;
  private readonly groundPoolMat: THREE.ShaderMaterial;
  private readonly reflectorMat: THREE.MeshStandardMaterial;
  private readonly signAtlasMat: THREE.MeshStandardMaterial;
  private readonly cityTowerMat: THREE.MeshStandardMaterial;
  private readonly neonBillboardMat: THREE.ShaderMaterial;

  // Global pooled InstancedMeshes
  private readonly cobraInst: THREE.InstancedMesh;
  private readonly medianGantryInst: THREE.InstancedMesh;
  private readonly woodPoleInst: THREE.InstancedMesh;
  private readonly woodPoleTransInst: THREE.InstancedMesh;
  private readonly woodPoleLodInst: THREE.InstancedMesh;
  private readonly catenaryInst: THREE.InstancedMesh;
  private readonly bollardInst: THREE.InstancedMesh;
  private readonly lampLensInst: THREE.InstancedMesh;
  private readonly lampHaloInst: THREE.InstancedMesh;
  private readonly groundPoolInst: THREE.InstancedMesh;
  private readonly reflectorInst: THREE.InstancedMesh;
  private readonly signInst: THREE.InstancedMesh;
  private readonly signPostInst: THREE.InstancedMesh;
  private readonly signGantryInst: THREE.InstancedMesh;
  private readonly signGantryLodInst: THREE.InstancedMesh;
  private readonly tunnelFanShroudInst: THREE.InstancedMesh;
  private readonly tunnelFanRotorInst: THREE.InstancedMesh;
  private readonly cityTowerInst: THREE.InstancedMesh;
  private readonly billboardInst: THREE.InstancedMesh;
  private readonly craneInst: THREE.InstancedMesh;
  private readonly surfShackInst: THREE.InstancedMesh;
  private readonly alpineLodgeInst: THREE.InstancedMesh;
  private readonly desertTankInst: THREE.InstancedMesh;
  private readonly desertRockInst: THREE.InstancedMesh;
  private readonly snowshedInst: THREE.InstancedMesh;
  private readonly guardrailInst: THREE.InstancedMesh;
  private readonly guardrailLodInst: THREE.InstancedMesh;
  private readonly jerseyBarrierInst: THREE.InstancedMesh;
  private readonly jerseyBarrierLodInst: THREE.InstancedMesh;
  private readonly chevronInst: THREE.InstancedMesh;
  private readonly tunnelPortalInst: THREE.InstancedMesh;
  private readonly signGantryPanelLInst: THREE.InstancedMesh;
  private readonly signGantryPanelRInst: THREE.InstancedMesh;

  private useBlenderGuardrails = false;
  private useBlenderJerseyBarriers = false;
  private useBlenderChevrons = false;
  private useBlenderPortals = false;
  private useBlenderGantries = false;
  private useBlenderUtilityPoles = false;
  private useBlenderLamps = false;
  private readonly extraDisposables: Array<{ dispose(): void }> = [];

  // Extra per-instance attributes for halos, pools, signs, billboards
  private readonly haloColorAttr: THREE.InstancedBufferAttribute;
  private readonly haloAlphaAttr: THREE.InstancedBufferAttribute;
  private readonly poolColorAttr: THREE.InstancedBufferAttribute;
  private readonly poolAlphaAttr: THREE.InstancedBufferAttribute;
  private readonly signUvAttr: THREE.InstancedBufferAttribute;
  private readonly signEmitAttr: THREE.InstancedBufferAttribute;
  private readonly billboardTileAttr: THREE.InstancedBufferAttribute;

  private activeLamps: LampPlacement[] = [];
  private activeFans: TunnelFanPlacement[] = [];
  private readonly tmpSortedChunks: PropsChunkData[] = [];
  private readonly tmpAllWoodPoles: WoodPolePlacement[] = [];
  private readonly tmpWoodPolesLeft: WoodPolePlacement[] = [];
  private readonly tmpWoodPolesRight: WoodPolePlacement[] = [];
  private readonly camPosLocal = new THREE.Vector3();
  private readonly camPosAbs = new THREE.Vector3();
  private readonly camFwd = new THREE.Vector3(0, 0, -1);
  private readonly tmpCamRoad = createEmptyRoadSample();
  private readonly tmpRel = new THREE.Vector3();
  private hasRenderedPerspectiveCam = false;
  private readonly camOnBeforeRender: (
    renderer: THREE.WebGLRenderer,
    scene: THREE.Scene,
    camera: THREE.Camera
  ) => void;

  // Scratch buffers
  private readonly tmpSamples: WorldRoadSample[] = Array.from(
    { length: CHUNK_SEGMENTS + 1 },
    () => createEmptyRoadSample()
  );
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
  private readonly tmpMat4 = new THREE.Matrix4();
  private readonly tmpMat4B = new THREE.Matrix4();
  private readonly tmpQuat = new THREE.Quaternion();
  private readonly tmpQuatSpin = new THREE.Quaternion();
  private readonly tmpPos = new THREE.Vector3();
  private readonly tmpPosB = new THREE.Vector3();
  private readonly tmpDir = new THREE.Vector3();
  private readonly tmpScale = new THREE.Vector3();
  private readonly tmpUp = new THREE.Vector3(0, 1, 0);
  private readonly tmpZero = new THREE.Vector3(0, 0, 0);
  private readonly tmpZAxis = new THREE.Vector3(0, 0, -1);
  private readonly tmpColor = new THREE.Color();

  constructor(
    maxAnisotropy = 8,
    concreteTextures?: { concreteAlbedo: THREE.Texture; concreteNormal: THREE.Texture }
  ) {
    this.container.name = 'roadsidePropsSystem';
    this.instancedRoot.name = 'roadsidePropsInstancedRoot';
    this.container.add(this.instancedRoot);

    this.atlas = createPropsTextureAtlas(maxAnisotropy);
    this.geoLib = createPropGeometryLibrary();

    this.vertexColorMat = new THREE.MeshStandardMaterial({
      vertexColors: true,
      roughness: 0.52,
      metalness: 0.42,
    });

    this.concreteMat = new THREE.MeshStandardMaterial({
      map: concreteTextures?.concreteAlbedo ?? null,
      normalMap: concreteTextures?.concreteNormal ?? null,
      normalScale: new THREE.Vector2(0.55, 0.55),
      vertexColors: true,
      roughness: 0.88,
      metalness: 0.04,
      side: THREE.DoubleSide,
    });

    this.tunnelTileMat = new THREE.MeshStandardMaterial({
      map: this.atlas.tunnelTileAlbedo,
      vertexColors: true,
      roughness: 0.36,
      metalness: 0.08,
    });

    this.catenaryMat = new THREE.MeshBasicMaterial({
      color: 0x1e2228,
    });

    this.lampLensMat = new THREE.MeshBasicMaterial({
      color: new THREE.Color(1, 1, 1),
      toneMapped: false,
    });

    // Camera-facing Volumetric Halo Billboard Shader
    this.lampHaloMat = new THREE.ShaderMaterial({
      transparent: true,
      depthWrite: false,
      blending: THREE.AdditiveBlending,
      uniforms: {
        uHaloTex: { value: this.atlas.haloSprite },
        uGain: { value: 1.0 },
      },
      vertexShader: /* glsl */ `
        attribute vec3 aHaloColor;
        attribute float aHaloAlpha;
        varying vec2 vUv;
        varying vec3 vCol;
        varying float vAlpha;

        void main() {
          vUv = uv;
          vCol = aHaloColor;

          vec4 worldCenter = modelMatrix * instanceMatrix * vec4(0.0, 0.0, 0.0, 1.0);
          vec4 mvCenter = viewMatrix * worldCenter;
          float dist = max(0.5, -mvCenter.z);
          float distFade = (1.0 - smoothstep(220.0, 420.0, dist)) * smoothstep(2.5, 9.0, dist);
          vAlpha = aHaloAlpha * distFade;

          float sx = length(instanceMatrix[0].xyz);
          float sy = length(instanceMatrix[1].xyz);
          vec3 camRight = vec3(viewMatrix[0][0], viewMatrix[1][0], viewMatrix[2][0]);
          vec3 camUp = vec3(viewMatrix[0][1], viewMatrix[1][1], viewMatrix[2][1]);
          vec3 offsetWorld = worldCenter.xyz + camRight * (position.x * sx) + camUp * (position.y * sy);
          gl_Position = projectionMatrix * viewMatrix * vec4(offsetWorld, 1.0);
        }
      `,
      fragmentShader: /* glsl */ `
        uniform sampler2D uHaloTex;
        uniform float uGain;
        varying vec2 vUv;
        varying vec3 vCol;
        varying float vAlpha;

        void main() {
          if (vAlpha <= 0.002 || uGain <= 0.002) discard;
          vec4 tex = texture2D(uHaloTex, vUv);
          float a = tex.a * vAlpha * uGain;
          if (a <= 0.002) discard;
          gl_FragColor = vec4(vCol * tex.rgb * a, a);
        }
      `,
    });

    this.groundPoolMat = new THREE.ShaderMaterial({
      transparent: true,
      depthWrite: false,
      blending: THREE.AdditiveBlending,
      polygonOffset: true,
      polygonOffsetFactor: -3,
      polygonOffsetUnits: -3,
      uniforms: {
        uPoolTex: { value: this.atlas.groundPoolSprite },
        uGain: { value: 1.0 },
      },
      vertexShader: /* glsl */ `
        attribute vec3 aPoolColor;
        attribute float aPoolAlpha;
        varying vec2 vUv;
        varying vec3 vCol;
        varying float vAlpha;

        void main() {
          vUv = uv;
          vCol = aPoolColor;
          vec4 mvPos = modelViewMatrix * instanceMatrix * vec4(position, 1.0);
          float dist = max(0.5, -mvPos.z);
          vAlpha = aPoolAlpha * (1.0 - smoothstep(140.0, 320.0, dist));
          gl_Position = projectionMatrix * mvPos;
        }
      `,
      fragmentShader: /* glsl */ `
        uniform sampler2D uPoolTex;
        uniform float uGain;
        varying vec2 vUv;
        varying vec3 vCol;
        varying float vAlpha;

        void main() {
          if (vAlpha <= 0.002 || uGain <= 0.002) discard;
          vec4 tex = texture2D(uPoolTex, vUv);
          float a = tex.a * vAlpha * uGain;
          if (a <= 0.002) discard;
          gl_FragColor = vec4(vCol * tex.rgb * a, a);
        }
      `,
    });

    this.reflectorMat = new THREE.MeshStandardMaterial({
      color: 0xdbe2ea,
      roughness: 0.42,
      metalness: 0.15,
      emissive: new THREE.Color(0xcbd5e1),
      emissiveIntensity: 0.04,
    });

    // Atlas sign material with per-instance UV rect & emissive boost
    this.signAtlasMat = new THREE.MeshStandardMaterial({
      map: this.atlas.signAtlas,
      roughness: 0.34,
      metalness: 0.15,
    });
    this.signAtlasMat.customProgramCacheKey = () => 'roadside-sign-atlas-v1';
    this.signAtlasMat.onBeforeCompile = (shader) => {
      shader.uniforms.uNightFactor = WorldEnvironmentState.uniforms.uNightFactor;
      shader.vertexShader = shader.vertexShader
        .replace(
          '#include <common>',
          `#include <common>
attribute vec4 aUvRect;
attribute float aEmissiveBoost;
varying float vSignEmit;`
        )
        .replace(
          '#include <uv_vertex>',
          `#include <uv_vertex>
vSignEmit = aEmissiveBoost;
#ifdef USE_MAP
  vMapUv = aUvRect.xy + uv * aUvRect.zw;
#endif`
        );
      shader.fragmentShader = shader.fragmentShader
        .replace(
          '#include <common>',
          `#include <common>
uniform float uNightFactor;
varying float vSignEmit;`
        )
        .replace(
          '#include <emissivemap_fragment>',
          `#include <emissivemap_fragment>
#ifdef USE_MAP
  float retro = mix(0.08, 0.55, uNightFactor) + vSignEmit;
  totalEmissiveRadiance += diffuseColor.rgb * retro;
#endif`
        );
    };

    // Metropolis High-Rise Skyscraper Material modulated by WorldEnvironmentState.uNightFactor
    this.cityTowerMat = new THREE.MeshStandardMaterial({
      map: this.atlas.skylineMap,
      emissiveMap: this.atlas.skylineWindowMask,
      emissive: new THREE.Color(0xffffff),
      emissiveIntensity: 0.15,
      roughness: 0.32,
      metalness: 0.45,
    });

    this.neonBillboardMat = new THREE.ShaderMaterial({
      uniforms: {
        uTex: { value: this.atlas.neonBillboardTex },
        uTime: WorldEnvironmentState.uniforms.uTime,
        uNightFactor: WorldEnvironmentState.uniforms.uNightFactor,
      },
      vertexShader: /* glsl */ `
        attribute float aBoardIdx;
        varying vec2 vUv;
        varying float vBoardIdx;
        void main() {
          vUv = uv;
          vBoardIdx = aBoardIdx;
          gl_Position = projectionMatrix * modelViewMatrix * instanceMatrix * vec4(position, 1.0);
        }
      `,
      fragmentShader: /* glsl */ `
        uniform sampler2D uTex;
        uniform float uTime;
        uniform float uNightFactor;
        varying vec2 vUv;
        varying float vBoardIdx;
        void main() {
          float idx = floor(vBoardIdx + 0.5);
          float col = mod(idx, 2.0);
          float row = floor(idx / 2.0);
          vec2 tileUv = vec2(col * 0.5 + vUv.x * 0.5, (1.0 - row) * 0.5 + vUv.y * 0.5);
          vec3 tex = texture2D(uTex, tileUv).rgb;
          float scan = 0.88 + 0.12 * sin(vUv.y * 36.0 - uTime * 3.5 + idx * 1.7);
          float pulse = 0.92 + 0.08 * sin(uTime * 2.4 + idx * 2.1);
          float gain = mix(0.65, 1.12, uNightFactor) * scan * pulse;
          gl_FragColor = vec4(tex * gain, 1.0);
        }
      `,
    });

    normalizeMaterialTextureSpaces(this.vertexColorMat);
    normalizeMaterialTextureSpaces(this.concreteMat);
    normalizeMaterialTextureSpaces(this.tunnelTileMat);
    normalizeMaterialTextureSpaces(this.catenaryMat);
    normalizeMaterialTextureSpaces(this.lampLensMat);
    normalizeMaterialTextureSpaces(this.reflectorMat);
    normalizeMaterialTextureSpaces(this.signAtlasMat);
    normalizeMaterialTextureSpaces(this.cityTowerMat);

    this.camOnBeforeRender = (_renderer, _scene, camera) => {
      if ((camera as THREE.PerspectiveCamera).isPerspectiveCamera) {
        const e = camera.matrixWorld.elements;
        this.camPosLocal.set(e[12], e[13], e[14]);
        this.camFwd.set(-e[8], -e[9], -e[10]).normalize();
        this.hasRenderedPerspectiveCam = true;
      }
    };

    // Allocate global InstancedMeshes
    const makeInst = (
      geo: THREE.BufferGeometry,
      mat: THREE.Material,
      cap: number,
      castShadow = false,
      receiveShadow = false
    ) => {
      const im = new THREE.InstancedMesh(geo, mat, cap);
      im.count = 0;
      im.frustumCulled = false;
      im.castShadow = castShadow;
      im.receiveShadow = receiveShadow;
      im.onBeforeRender = this.camOnBeforeRender;
      this.instancedRoot.add(im);
      return im;
    };

    this.cobraInst = makeInst(this.geoLib.cobraPoleGeo, this.vertexColorMat, MAX_COBRA_POLES, true);
    this.medianGantryInst = makeInst(this.geoLib.medianGantryGeo, this.vertexColorMat, MAX_MEDIAN_GANTRIES, true);
    this.woodPoleInst = makeInst(this.geoLib.woodPoleGeo, this.vertexColorMat, MAX_WOOD_POLES, true);
    this.woodPoleTransInst = makeInst(this.geoLib.woodPoleTransformerGeo, this.vertexColorMat, MAX_WOOD_POLES, true);
    this.woodPoleLodInst = makeInst(this.geoLib.woodPoleLodGeo, this.vertexColorMat, MAX_WOOD_POLES, false);
    this.catenaryInst = makeInst(this.geoLib.catenaryUnitGeo, this.catenaryMat, MAX_CATENARY_CABLES);
    this.bollardInst = makeInst(this.geoLib.bollardGeo, this.vertexColorMat, MAX_BOLLARDS);

    this.lampLensInst = makeInst(this.geoLib.lampLensGeo, this.lampLensMat, MAX_LAMPS);
    // Initialize instanceColor buffer on lampLensInst
    this.lampLensInst.setColorAt(0, new THREE.Color(1, 1, 1));

    const haloGeo = this.geoLib.haloQuadGeo.clone();
    this.haloColorAttr = new THREE.InstancedBufferAttribute(new Float32Array(MAX_LAMPS * 3), 3);
    this.haloAlphaAttr = new THREE.InstancedBufferAttribute(new Float32Array(MAX_LAMPS), 1);
    haloGeo.setAttribute('aHaloColor', this.haloColorAttr);
    haloGeo.setAttribute('aHaloAlpha', this.haloAlphaAttr);
    this.lampHaloInst = makeInst(haloGeo, this.lampHaloMat, MAX_LAMPS);
    this.lampHaloInst.renderOrder = 5;

    const poolGeo = this.geoLib.groundPoolGeo.clone();
    this.poolColorAttr = new THREE.InstancedBufferAttribute(new Float32Array(MAX_LAMPS * 3), 3);
    this.poolAlphaAttr = new THREE.InstancedBufferAttribute(new Float32Array(MAX_LAMPS), 1);
    poolGeo.setAttribute('aPoolColor', this.poolColorAttr);
    poolGeo.setAttribute('aPoolAlpha', this.poolAlphaAttr);
    this.groundPoolInst = makeInst(poolGeo, this.groundPoolMat, MAX_LAMPS);
    this.groundPoolInst.renderOrder = 2;

    this.reflectorInst = makeInst(this.geoLib.reflectorGeo, this.reflectorMat, MAX_REFLECTORS);
    this.reflectorInst.setColorAt(0, new THREE.Color(1, 1, 1));

    const signGeo = this.geoLib.signBoardGeo.clone();
    this.signUvAttr = new THREE.InstancedBufferAttribute(new Float32Array(MAX_SIGNS * 4), 4);
    this.signEmitAttr = new THREE.InstancedBufferAttribute(new Float32Array(MAX_SIGNS), 1);
    signGeo.setAttribute('aUvRect', this.signUvAttr);
    signGeo.setAttribute('aEmissiveBoost', this.signEmitAttr);
    this.signInst = makeInst(signGeo, this.signAtlasMat, MAX_SIGNS);

    this.signPostInst = makeInst(this.geoLib.signPostGeo, this.vertexColorMat, MAX_SIGN_POSTS);
    this.signGantryInst = makeInst(this.geoLib.signGantryTrussGeo, this.vertexColorMat, MAX_SIGN_GANTRIES, true);
    this.signGantryLodInst = makeInst(this.geoLib.signGantryLodGeo, this.vertexColorMat, MAX_SIGN_GANTRIES, false);

    this.tunnelFanShroudInst = makeInst(this.geoLib.tunnelFanShroudGeo, this.vertexColorMat, MAX_TUNNEL_FANS);
    this.tunnelFanRotorInst = makeInst(this.geoLib.tunnelFanRotorGeo, this.vertexColorMat, MAX_TUNNEL_FANS);

    this.cityTowerInst = makeInst(this.geoLib.cityTowerGeo, this.cityTowerMat, MAX_CITY_TOWERS, false, true);
    this.cityTowerInst.setColorAt(0, new THREE.Color(1, 1, 1));

    const bbGeo = this.geoLib.neonBillboardGeo.clone();
    this.billboardTileAttr = new THREE.InstancedBufferAttribute(new Float32Array(MAX_BILLBOARDS), 1);
    bbGeo.setAttribute('aBoardIdx', this.billboardTileAttr);
    this.billboardInst = makeInst(bbGeo, this.neonBillboardMat, MAX_BILLBOARDS);

    this.craneInst = makeInst(this.geoLib.harborCraneGeo, this.vertexColorMat, MAX_CRANES);
    this.surfShackInst = makeInst(this.geoLib.surfShackGeo, this.vertexColorMat, MAX_BIOME_STRUCTS, true, true);
    this.alpineLodgeInst = makeInst(this.geoLib.alpineLodgeGeo, this.vertexColorMat, MAX_BIOME_STRUCTS, true, true);
    this.desertTankInst = makeInst(this.geoLib.desertTankGeo, this.vertexColorMat, MAX_BIOME_STRUCTS, true, true);
    this.desertRockInst = makeInst(this.geoLib.desertRockMarkerGeo, this.vertexColorMat, MAX_BIOME_STRUCTS, true, true);
    this.snowshedInst = makeInst(this.geoLib.snowshedSectionGeo, this.vertexColorMat, MAX_BIOME_STRUCTS, true, true);

    const placeholderUnitGeo = new THREE.BoxGeometry(0.1, 0.1, 0.1);
    this.extraDisposables.push(placeholderUnitGeo);
    this.guardrailInst = makeInst(placeholderUnitGeo, this.vertexColorMat, MAX_GUARDRAIL_SEGS, true, true);
    this.guardrailLodInst = makeInst(this.geoLib.guardrailLodGeo, this.vertexColorMat, MAX_GUARDRAIL_SEGS, false, true);
    this.jerseyBarrierInst = makeInst(placeholderUnitGeo, this.concreteMat, MAX_JERSEY_BARRIERS, true, true);
    this.jerseyBarrierLodInst = makeInst(this.geoLib.jerseyBarrierLodGeo, this.concreteMat, MAX_JERSEY_BARRIERS, false, true);
    this.chevronInst = makeInst(placeholderUnitGeo, this.vertexColorMat, MAX_CHEVRONS, false, false);
    this.tunnelPortalInst = makeInst(placeholderUnitGeo, this.concreteMat, MAX_TUNNEL_PORTALS, true, true);
    this.signGantryPanelLInst = makeInst(placeholderUnitGeo, this.vertexColorMat, MAX_SIGN_GANTRIES, false, false);
    this.signGantryPanelRInst = makeInst(placeholderUnitGeo, this.vertexColorMat, MAX_SIGN_GANTRIES, false, false);
  }

  public onOriginShift(shift: THREE.Vector3): void {
    this.originSync.recordOriginShift(shift);
    this.instancedRoot.position.sub(shift);
    if (this.hasRenderedPerspectiveCam) {
      this.camPosLocal.sub(shift);
    }
    for (const chunk of this.chunks.values()) {
      chunk.group.position.sub(shift);
    }
  }

  public reset(): void {
    for (const chunk of this.chunks.values()) {
      this.disposeChunk(chunk);
    }
    this.chunks.clear();
    this.activeLamps.length = 0;
    this.activeFans.length = 0;
    this.hasRenderedPerspectiveCam = false;
    this.needsRepack = true;
    this.originSync.reset();
    this.instancedRoot.position.set(0, 0, 0);
    this.repackAllInstanced();
  }

  public getDrawCallCount(): number {
    let calls = 0;
    for (const chunk of this.chunks.values()) {
      if (chunk.group.visible) calls += chunk.drawCallCount;
    }
    const instList = [
      this.cobraInst,
      this.medianGantryInst,
      this.woodPoleInst,
      this.woodPoleTransInst,
      this.woodPoleLodInst,
      this.catenaryInst,
      this.bollardInst,
      this.lampLensInst,
      this.lampHaloInst,
      this.groundPoolInst,
      this.reflectorInst,
      this.signInst,
      this.signPostInst,
      this.signGantryInst,
      this.signGantryLodInst,
      this.tunnelFanShroudInst,
      this.tunnelFanRotorInst,
      this.cityTowerInst,
      this.billboardInst,
      this.craneInst,
      this.surfShackInst,
      this.alpineLodgeInst,
      this.desertTankInst,
      this.desertRockInst,
      this.snowshedInst,
      this.guardrailInst,
      this.guardrailLodInst,
      this.jerseyBarrierInst,
      this.jerseyBarrierLodInst,
      this.chevronInst,
      this.tunnelPortalInst,
      this.signGantryPanelLInst,
      this.signGantryPanelRInst,
    ];
    for (const im of instList) {
      if (im.visible && im.count > 0) calls++;
    }
    return calls;
  }

  private mobileMode = false;

  public setMobileMode(mobile: boolean): void {
    if (this.mobileMode === mobile) return;
    this.mobileMode = mobile;
    const allowShadow = !mobile;
    this.cobraInst.castShadow = allowShadow;
    this.medianGantryInst.castShadow = allowShadow;
    this.woodPoleInst.castShadow = allowShadow;
    this.woodPoleTransInst.castShadow = allowShadow;
    this.signGantryInst.castShadow = allowShadow;
    this.surfShackInst.castShadow = allowShadow;
    this.alpineLodgeInst.castShadow = allowShadow;
    this.desertTankInst.castShadow = allowShadow;
    this.desertRockInst.castShadow = allowShadow;
    this.snowshedInst.castShadow = allowShadow;
    this.guardrailInst.castShadow = allowShadow;
    this.jerseyBarrierInst.castShadow = allowShadow;
    this.tunnelPortalInst.castShadow = allowShadow;
    this.needsRepack = true;
  }

  private syncCameraAbsState(cameraAbsZ: number): void {
    const origin = this.originSync.worldOffset;
    if (this.hasRenderedPerspectiveCam) {
      this.camPosAbs.copy(this.camPosLocal).add(origin);
    } else {
      const sp = getRoadSampleAtZ(cameraAbsZ, this.tmpCamRoad);
      const uPlayer = WorldEnvironmentState.uniforms.uPlayerPosition.value;
      this.camPosAbs.set(uPlayer.x + origin.x, sp.pos.y + 2.2, cameraAbsZ);
      this.camFwd.copy(sp.tangent).normalize();
    }
  }

  private isPropVisible(
    absPos: THREE.Vector3,
    boundR: number,
    maxDistM: number
  ): number {
    this.tmpRel.subVectors(absPos, this.camPosAbs);
    const distSq = this.tmpRel.lengthSq();
    const maxR = maxDistM + boundR;
    if (distSq > maxR * maxR) return -1;

    // Keep everything inside near-camera + shadow frustum bubble
    const nearR = boundR + 30.0;
    if (distSq > nearR * nearR) {
      const fwdDist = this.tmpRel.dot(this.camFwd);
      if (fwdDist < -boundR) return -1;
      const dist = Math.sqrt(distSq);
      if (fwdDist < dist * FRUSTUM_MIN_COS - boundR) return -1;
      return dist;
    }
    return Math.sqrt(distSq);
  }

  public update(cameraAbsZ: number, time?: number, nightFactor?: number): void {
    this.originSync.syncWithEnvironment((residual) => {
      this.instancedRoot.position.sub(residual);
      if (this.hasRenderedPerspectiveCam) {
        this.camPosLocal.sub(residual);
      }
      for (const chunk of this.chunks.values()) {
        chunk.group.position.sub(residual);
      }
    });

    this.syncCameraAbsState(cameraAbsZ);

    const uEnv = WorldEnvironmentState.uniforms;
    const t = time ?? uEnv.uTime.value;
    const night = THREE.MathUtils.clamp(nightFactor ?? uEnv.uNightFactor.value, 0, 1);

    const propBudget = this.mobileMode ? PERF_BUDGET.mobile : PERF_BUDGET.desktop;
    const propMaxDist = propBudget.propMaxDistanceM;

    // 1. Stream chunks aligned to PERF_BUDGET.propMaxDistanceM
    const cameraU = -cameraAbsZ;
    const minU = cameraU - (this.mobileMode ? 85 : 120);
    const maxU = cameraU + propMaxDist + (this.mobileMode ? 65 : 95);

    const minChunkIdx = Math.floor(minU / HIGHWAY_CHUNK_LENGTH_M);
    const maxChunkIdx = Math.floor(maxU / HIGHWAY_CHUNK_LENGTH_M);

    for (const [idx, chunk] of this.chunks.entries()) {
      if (chunk.uEnd < minU || idx > maxChunkIdx + 1) {
        this.disposeChunk(chunk);
        this.chunks.delete(idx);
      }
    }

    for (let idx = minChunkIdx; idx <= maxChunkIdx; idx++) {
      if (!this.chunks.has(idx)) {
        const chunk = this.buildChunk(idx);
        this.chunks.set(idx, chunk);
        this.container.add(chunk.group);
      }
    }

    // Gate chunk mesh visibility & close-range shadow casting (zero shadows on mobile or >55m)
    for (const chunk of this.chunks.values()) {
      const inRange = chunk.uEnd >= cameraU - 40 && chunk.uStart <= cameraU + propMaxDist + 20;
      chunk.group.visible = inRange;
      if (inRange) {
        const inShadowRange =
          !this.mobileMode && chunk.uEnd >= cameraU - SHADOW_MAX_DIST_M && chunk.uStart <= cameraU + SHADOW_MAX_DIST_M;
        if (chunk.guardrailMesh) chunk.guardrailMesh.castShadow = inShadowRange;
        if (chunk.concreteMesh) chunk.concreteMesh.castShadow = inShadowRange;
      }
    }

    // Filter & pack visible instanced props within propMaxDistanceM + camera frustum cone
    if (this.needsRepack || this.chunks.size > 0) {
      this.repackAllInstanced();
      this.needsRepack = false;
    }

    // 2. Live Night/Day Illumination, Halos, Pools & ~3% Realistic Bulb Flicker (calibrated against bloom threshold 1.18)
    const streetLit = THREE.MathUtils.smoothstep(night, 0.25, 0.58);
    this.cityTowerMat.emissiveIntensity = THREE.MathUtils.lerp(0.06, 0.92, streetLit);
    this.reflectorMat.emissiveIntensity = THREE.MathUtils.lerp(0.02, 0.28, night);

    this.lampHaloMat.uniforms.uGain.value = 0.85;
    this.groundPoolMat.uniforms.uGain.value = 0.72;

    if (this.activeLamps.length > 0) {
      const lensArr = this.lampLensInst.instanceColor;
      const haloAlphas = this.haloAlphaAttr.array as Float32Array;
      const poolAlphas = this.poolAlphaAttr.array as Float32Array;

      for (let i = 0; i < this.activeLamps.length; i++) {
        const lamp = this.activeLamps[i];
        let power = lamp.isTunnel ? 1.0 : streetLit;

        if (power > 0.01 && lamp.isFlickering) {
          // Subtle sodium-vapor ballast flutter on ~3% of rural lamps
          const fWave =
            Math.sin(t * 23.0 + lamp.flickerSeed * 41.0) *
            Math.cos(t * 7.3 + lamp.flickerSeed * 19.0);
          const dip = fWave > 0.62 ? 0.32 : 1.0;
          power *= dip;
        }

        const lensBoost = lamp.isTunnel ? 1.25 : THREE.MathUtils.lerp(0.24, 1.28, power);
        this.tmpColor.copy(lamp.color).multiplyScalar(lensBoost);
        this.lampLensInst.setColorAt(i, this.tmpColor);

        haloAlphas[i] = power * (lamp.isTunnel ? 0.34 : 0.42);
        poolAlphas[i] = power * (lamp.isTunnel ? 0.24 : 0.22);
      }

      if (lensArr) lensArr.needsUpdate = true;
      this.haloAlphaAttr.needsUpdate = true;
      this.poolAlphaAttr.needsUpdate = true;
    }

    // 3. Spin Tunnel Jet Ventilation Fan Rotors
    if (this.activeFans.length > 0) {
      for (let i = 0; i < this.activeFans.length; i++) {
        const fan = this.activeFans[i];
        this.tmpPos.copy(fan.absPos).sub(this.originSync.worldOffset);
        this.tmpQuatSpin.setFromAxisAngle(this.tmpZAxis, t * fan.speed + fan.phase);
        this.tmpQuat.copy(fan.quat).multiply(this.tmpQuatSpin);
        this.tmpMat4.compose(this.tmpPos, this.tmpQuat, fan.scale);
        this.tunnelFanRotorInst.setMatrixAt(i, this.tmpMat4);
      }
      this.tunnelFanRotorInst.instanceMatrix.needsUpdate = true;
    }
  }

  private disposeChunk(chunk: PropsChunkData): void {
    this.container.remove(chunk.group);
    for (let i = 0; i < chunk.geometries.length; i++) {
      chunk.geometries[i].dispose();
    }
    chunk.geometries.length = 0;
  }

  private repackAllInstanced(): void {
    this.instancedRoot.position.set(0, 0, 0);
    const origin = this.originSync.worldOffset;
    const propMaxDist = (this.mobileMode ? PERF_BUDGET.mobile : PERF_BUDGET.desktop).propMaxDistanceM;
    const midLodDist = this.mobileMode ? MID_LOD_DIST_M * 0.72 : MID_LOD_DIST_M;
    const shadowLodDist = this.mobileMode ? 0 : SHADOW_MAX_DIST_M;

    const sortedChunks = this.tmpSortedChunks;
    sortedChunks.length = 0;
    for (const chunk of this.chunks.values()) {
      sortedChunks.push(chunk);
    }
    sortedChunks.sort((a, b) => a.chunkIdx - b.chunkIdx);

    let cobraC = 0;
    let medC = 0;
    let woodC = 0;
    let woodTransC = 0;
    let woodLodC = 0;
    let catC = 0;
    let bolC = 0;
    let lampC = 0;
    let refC = 0;
    let signC = 0;
    let postC = 0;
    let gantryC = 0;
    let gantryLodC = 0;
    let gantryPanelC = 0;
    let fanC = 0;
    let towerC = 0;
    let bbC = 0;
    let craneC = 0;
    let shackC = 0;
    let lodgeC = 0;
    let tankC = 0;
    let rockC = 0;
    let snowC = 0;
    let guardC = 0;
    let guardLodC = 0;
    let jerseyC = 0;
    let jerseyLodC = 0;
    let chevC = 0;
    let portalC = 0;

    this.activeLamps.length = 0;
    this.activeFans.length = 0;

    const allWoodPoles = this.tmpAllWoodPoles;
    allWoodPoles.length = 0;

    const writeMat = (
      im: THREE.InstancedMesh,
      idx: number,
      rec: PlacementRecord
    ) => {
      this.tmpPos.copy(rec.absPos).sub(origin);
      this.tmpMat4.compose(this.tmpPos, rec.quat, rec.scale);
      im.setMatrixAt(idx, this.tmpMat4);
    };

    const haloCols = this.haloColorAttr.array as Float32Array;
    const poolCols = this.poolColorAttr.array as Float32Array;
    const signUvs = this.signUvAttr.array as Float32Array;
    const signEmits = this.signEmitAttr.array as Float32Array;
    const bbTiles = this.billboardTileAttr.array as Float32Array;

    for (let ci = 0; ci < sortedChunks.length; ci++) {
      const chunk = sortedChunks[ci];
      if (!chunk.group.visible) continue;

      for (let k = 0; k < chunk.cobraPoles.length; k++) {
        const p = chunk.cobraPoles[k];
        if (cobraC < MAX_COBRA_POLES && this.isPropVisible(p.absPos, 6, propMaxDist) >= 0) {
          writeMat(this.cobraInst, cobraC++, p);
        }
      }
      for (let k = 0; k < chunk.medianGantries.length; k++) {
        const p = chunk.medianGantries[k];
        if (medC < MAX_MEDIAN_GANTRIES && this.isPropVisible(p.absPos, 6, propMaxDist) >= 0) {
          writeMat(this.medianGantryInst, medC++, p);
        }
      }
      for (let k = 0; k < chunk.woodPoles.length; k++) {
        const wp = chunk.woodPoles[k];
        const dist = this.isPropVisible(wp.absPos, 7, propMaxDist);
        if (dist < 0) continue;
        allWoodPoles.push(wp);
        if ((this.mobileMode || dist > midLodDist) && woodLodC < MAX_WOOD_POLES) {
          writeMat(this.woodPoleLodInst, woodLodC++, wp);
        } else if (wp.hasTransformer) {
          if (woodTransC < MAX_WOOD_POLES) writeMat(this.woodPoleTransInst, woodTransC++, wp);
        } else {
          if (woodC < MAX_WOOD_POLES) writeMat(this.woodPoleInst, woodC++, wp);
        }
      }
      for (let k = 0; k < chunk.bollards.length; k++) {
        const p = chunk.bollards[k];
        if (bolC < MAX_BOLLARDS && this.isPropVisible(p.absPos, 2, propMaxDist * 0.78) >= 0) {
          writeMat(this.bollardInst, bolC++, p);
        }
      }
      for (let k = 0; k < chunk.lamps.length; k++) {
        if (lampC >= MAX_LAMPS) break;
        const lp = chunk.lamps[k];
        if (this.isPropVisible(lp.absPos, 8, propMaxDist) < 0) continue;
        const i = lampC++;
        this.activeLamps.push(lp);

        this.tmpPos.copy(lp.absPos).sub(origin);
        this.tmpMat4.compose(this.tmpPos, lp.quat, lp.lensScale);
        this.lampLensInst.setMatrixAt(i, this.tmpMat4);
        this.lampLensInst.setColorAt(i, lp.color);

        this.tmpScale.set(lp.haloScale, lp.haloScale, 1);
        this.tmpMat4.compose(this.tmpPos, lp.quat, this.tmpScale);
        this.lampHaloInst.setMatrixAt(i, this.tmpMat4);
        haloCols[i * 3] = lp.color.r;
        haloCols[i * 3 + 1] = lp.color.g;
        haloCols[i * 3 + 2] = lp.color.b;

        this.tmpPosB.copy(lp.poolAbsPos).sub(origin);
        this.tmpScale.set(lp.poolScaleX, 1, lp.poolScaleZ);
        this.tmpMat4B.compose(this.tmpPosB, lp.poolQuat, this.tmpScale);
        this.groundPoolInst.setMatrixAt(i, this.tmpMat4B);
        poolCols[i * 3] = lp.color.r;
        poolCols[i * 3 + 1] = lp.color.g;
        poolCols[i * 3 + 2] = lp.color.b;
      }
      for (let k = 0; k < chunk.reflectors.length; k++) {
        if (refC >= MAX_REFLECTORS) break;
        const r = chunk.reflectors[k];
        if (this.isPropVisible(r.absPos, 1.5, propMaxDist * 0.75) < 0) continue;
        const i = refC++;
        writeMat(this.reflectorInst, i, r);
        this.reflectorInst.setColorAt(i, r.color);
      }
      for (let k = 0; k < chunk.signs.length; k++) {
        if (signC >= MAX_SIGNS) break;
        const s = chunk.signs[k];
        if (this.isPropVisible(s.absPos, 4, propMaxDist * 0.9) < 0) continue;
        const i = signC++;
        writeMat(this.signInst, i, s);
        signUvs[i * 4] = s.uvRect.u0;
        signUvs[i * 4 + 1] = s.uvRect.v0;
        signUvs[i * 4 + 2] = s.uvRect.uSize;
        signUvs[i * 4 + 3] = s.uvRect.vSize;
        signEmits[i] = s.emissiveBoost;
      }
      for (let k = 0; k < chunk.signPosts.length; k++) {
        const sp = chunk.signPosts[k];
        if (postC < MAX_SIGN_POSTS && this.isPropVisible(sp.absPos, 4, propMaxDist * 0.85) >= 0) {
          writeMat(this.signPostInst, postC++, sp);
        }
      }
      for (let k = 0; k < chunk.signGantries.length; k++) {
        const sg = chunk.signGantries[k];
        const dist = this.isPropVisible(sg.absPos, 14, propMaxDist * 1.15);
        if (dist < 0) continue;
        if ((this.mobileMode || dist > midLodDist) && gantryLodC < MAX_SIGN_GANTRIES) {
          writeMat(this.signGantryLodInst, gantryLodC++, sg);
        } else if (gantryC < MAX_SIGN_GANTRIES) {
          writeMat(this.signGantryInst, gantryC++, sg);
          if (this.useBlenderGantries && gantryPanelC < MAX_SIGN_GANTRIES) {
            writeMat(this.signGantryPanelLInst, gantryPanelC, sg);
            writeMat(this.signGantryPanelRInst, gantryPanelC, sg);
            gantryPanelC++;
          }
        }
      }
      for (let k = 0; k < chunk.tunnelFans.length; k++) {
        if (fanC >= MAX_TUNNEL_FANS) break;
        const fan = chunk.tunnelFans[k];
        if (this.isPropVisible(fan.absPos, 3, propMaxDist * 0.7) < 0) continue;
        const i = fanC++;
        this.activeFans.push(fan);
        writeMat(this.tunnelFanShroudInst, i, fan);
        writeMat(this.tunnelFanRotorInst, i, fan);
      }
      for (let k = 0; k < chunk.cityTowers.length; k++) {
        if (towerC >= MAX_CITY_TOWERS) break;
        const tw = chunk.cityTowers[k];
        if (this.isPropVisible(tw.absPos, 55, propMaxDist * 2.1) < 0) continue;
        const i = towerC++;
        writeMat(this.cityTowerInst, i, tw);
        this.cityTowerInst.setColorAt(i, tw.tint);
      }
      for (let k = 0; k < chunk.billboards.length; k++) {
        if (bbC >= MAX_BILLBOARDS) break;
        const bb = chunk.billboards[k];
        if (this.isPropVisible(bb.absPos, 10, propMaxDist) < 0) continue;
        const i = bbC++;
        writeMat(this.billboardInst, i, bb);
        bbTiles[i] = bb.boardIndex;
      }
      for (let k = 0; k < chunk.harborCranes.length; k++) {
        const cr = chunk.harborCranes[k];
        if (craneC < MAX_CRANES && this.isPropVisible(cr.absPos, 24, propMaxDist * 1.4) >= 0) {
          writeMat(this.craneInst, craneC++, cr);
        }
      }
      for (let k = 0; k < chunk.biomeStructs.length; k++) {
        const bs = chunk.biomeStructs[k];
        if (this.isPropVisible(bs.absPos, 12, propMaxDist * 1.1) < 0) continue;
        if (bs.kind === 'shack' && shackC < MAX_BIOME_STRUCTS) {
          writeMat(this.surfShackInst, shackC++, bs);
        } else if (bs.kind === 'lodge' && lodgeC < MAX_BIOME_STRUCTS) {
          writeMat(this.alpineLodgeInst, lodgeC++, bs);
        } else if (bs.kind === 'tank' && tankC < MAX_BIOME_STRUCTS) {
          writeMat(this.desertTankInst, tankC++, bs);
        } else if (bs.kind === 'rock_marker' && rockC < MAX_BIOME_STRUCTS) {
          writeMat(this.desertRockInst, rockC++, bs);
        } else if (bs.kind === 'snowshed' && snowC < MAX_BIOME_STRUCTS) {
          writeMat(this.snowshedInst, snowC++, bs);
        }
      }
      for (let k = 0; k < chunk.guardrailSegs.length; k++) {
        const gSeg = chunk.guardrailSegs[k];
        const dist = this.isPropVisible(gSeg.absPos, 4, propMaxDist * 0.92);
        if (dist < 0) continue;
        if ((this.mobileMode || dist > shadowLodDist) && guardLodC < MAX_GUARDRAIL_SEGS) {
          writeMat(this.guardrailLodInst, guardLodC++, gSeg);
        } else if (guardC < MAX_GUARDRAIL_SEGS) {
          writeMat(this.guardrailInst, guardC++, gSeg);
        }
      }
      for (let k = 0; k < chunk.jerseyBarriers.length; k++) {
        const jb = chunk.jerseyBarriers[k];
        const dist = this.isPropVisible(jb.absPos, 4, propMaxDist * 0.92);
        if (dist < 0) continue;
        if ((this.mobileMode || dist > shadowLodDist) && jerseyLodC < MAX_JERSEY_BARRIERS) {
          writeMat(this.jerseyBarrierLodInst, jerseyLodC++, jb);
        } else if (jerseyC < MAX_JERSEY_BARRIERS) {
          writeMat(this.jerseyBarrierInst, jerseyC++, jb);
        }
      }
      for (let k = 0; k < chunk.chevrons.length; k++) {
        const ch = chunk.chevrons[k];
        if (chevC < MAX_CHEVRONS && this.isPropVisible(ch.absPos, 3, propMaxDist * 0.85) >= 0) {
          writeMat(this.chevronInst, chevC++, ch);
        }
      }
      for (let k = 0; k < chunk.tunnelPortals.length; k++) {
        const tp = chunk.tunnelPortals[k];
        if (portalC < MAX_TUNNEL_PORTALS && this.isPropVisible(tp.absPos, 20, propMaxDist * 1.3) >= 0) {
          writeMat(this.tunnelPortalInst, portalC++, tp);
        }
      }
    }

    // String sagging catenary cables pole-to-pole per road side (zero allocations)
    const leftPoles = this.tmpWoodPolesLeft;
    const rightPoles = this.tmpWoodPolesRight;
    leftPoles.length = 0;
    rightPoles.length = 0;
    for (let i = 0; i < allWoodPoles.length; i++) {
      const p = allWoodPoles[i];
      if (p.side < 0) leftPoles.push(p);
      else rightPoles.push(p);
    }
    const sortByU = (a: WoodPolePlacement, b: WoodPolePlacement) => a.uCoord - b.uCoord;
    leftPoles.sort(sortByU);
    rightPoles.sort(sortByU);

    for (let sIdx = 0; sIdx < 2; sIdx++) {
      const sidePoles = sIdx === 0 ? leftPoles : rightPoles;
      for (let i = 0; i < sidePoles.length - 1; i++) {
        const p0 = sidePoles[i];
        const p1 = sidePoles[i + 1];
        const du = p1.uCoord - p0.uCoord;
        if (du > 85 || du < 5) continue;

        for (let wireIdx = 0; wireIdx < 3; wireIdx++) {
          if (catC >= MAX_CATENARY_CABLES) break;
          const a0 = p0.insulatorsAbs[wireIdx];
          const a1 = p1.insulatorsAbs[wireIdx];
          this.tmpDir.subVectors(a1, a0);
          const spanLen = this.tmpDir.length();
          if (spanLen < 2) continue;

          this.tmpDir.normalize();
          this.tmpPos.copy(a0).sub(origin);
          // Unit catenary geometry extends along -Z (0 -> -1), so orient -Z toward p1
          this.tmpMat4.lookAt(this.tmpZero, this.tmpDir, this.tmpUp);
          this.tmpQuat.setFromRotationMatrix(this.tmpMat4);
          this.tmpScale.set(1, 1, spanLen);
          this.tmpMat4.compose(this.tmpPos, this.tmpQuat, this.tmpScale);
          this.catenaryInst.setMatrixAt(catC++, this.tmpMat4);
        }
      }
    }

    const finalize = (im: THREE.InstancedMesh, count: number) => {
      im.count = count;
      im.visible = count > 0;
      if (count > 0) im.instanceMatrix.needsUpdate = true;
    };

    finalize(this.cobraInst, cobraC);
    finalize(this.medianGantryInst, medC);
    finalize(this.woodPoleInst, woodC);
    finalize(this.woodPoleTransInst, woodTransC);
    finalize(this.woodPoleLodInst, woodLodC);
    finalize(this.catenaryInst, catC);
    finalize(this.bollardInst, bolC);
    finalize(this.lampLensInst, lampC);
    finalize(this.lampHaloInst, lampC);
    finalize(this.groundPoolInst, lampC);
    finalize(this.reflectorInst, refC);
    finalize(this.signInst, signC);
    finalize(this.signPostInst, postC);
    finalize(this.signGantryInst, gantryC);
    finalize(this.signGantryLodInst, gantryLodC);
    finalize(this.tunnelFanShroudInst, fanC);
    finalize(this.tunnelFanRotorInst, fanC);
    finalize(this.cityTowerInst, towerC);
    finalize(this.billboardInst, bbC);
    finalize(this.craneInst, craneC);
    finalize(this.surfShackInst, shackC);
    finalize(this.alpineLodgeInst, lodgeC);
    finalize(this.desertTankInst, tankC);
    finalize(this.desertRockInst, rockC);
    finalize(this.snowshedInst, snowC);
    finalize(this.guardrailInst, this.useBlenderGuardrails ? guardC : 0);
    finalize(this.guardrailLodInst, this.useBlenderGuardrails ? guardLodC : 0);
    finalize(this.jerseyBarrierInst, this.useBlenderJerseyBarriers ? jerseyC : 0);
    finalize(this.jerseyBarrierLodInst, this.useBlenderJerseyBarriers ? jerseyLodC : 0);
    finalize(this.chevronInst, this.useBlenderChevrons ? chevC : 0);
    finalize(this.tunnelPortalInst, this.useBlenderPortals ? portalC : 0);
    finalize(this.signGantryPanelLInst, this.useBlenderGantries ? gantryPanelC : 0);
    finalize(this.signGantryPanelRInst, this.useBlenderGantries ? gantryPanelC : 0);

    if (lampC > 0) {
      this.haloColorAttr.needsUpdate = true;
      this.poolColorAttr.needsUpdate = true;
      if (this.lampLensInst.instanceColor) this.lampLensInst.instanceColor.needsUpdate = true;
    }
    if (refC > 0 && this.reflectorInst.instanceColor) {
      this.reflectorInst.instanceColor.needsUpdate = true;
    }
    if (signC > 0) {
      this.signUvAttr.needsUpdate = true;
      this.signEmitAttr.needsUpdate = true;
    }
    if (towerC > 0 && this.cityTowerInst.instanceColor) {
      this.cityTowerInst.instanceColor.needsUpdate = true;
    }
    if (bbC > 0) {
      this.billboardTileAttr.needsUpdate = true;
    }
  }

  private buildChunk(chunkIdx: number): PropsChunkData {
    const uStart = chunkIdx * HIGHWAY_CHUNK_LENGTH_M;
    const uEnd = uStart + HIGHWAY_CHUNK_LENGTH_M;
    const du = HIGHWAY_CHUNK_LENGTH_M / CHUNK_SEGMENTS;

    for (let i = 0; i <= CHUNK_SEGMENTS; i++) {
      getRoadSampleAtZ(-(uStart + i * du), this.tmpSamples[i]);
    }

    const anchorAbs = this.tmpSamples[0].pos.clone();
    const group = new THREE.Group();
    group.name = `propsChunk_${chunkIdx}`;
    group.position.copy(anchorAbs).sub(this.originSync.worldOffset);

    const geometries: THREE.BufferGeometry[] = [];
    let drawCallCount = 0;

    const data: PropsChunkData = {
      chunkIdx,
      uStart,
      uEnd,
      anchorAbs,
      group,
      geometries,
      guardrailMesh: null,
      concreteMesh: null,
      drawCallCount: 0,
      cobraPoles: [],
      medianGantries: [],
      woodPoles: [],
      bollards: [],
      lamps: [],
      reflectors: [],
      signs: [],
      signPosts: [],
      signGantries: [],
      tunnelFans: [],
      cityTowers: [],
      billboards: [],
      harborCranes: [],
      biomeStructs: [],
      guardrailSegs: [],
      jerseyBarriers: [],
      chevrons: [],
      tunnelPortals: [],
    };

    // 1. Guardrails (Blender 4m W-beam InstancedMesh when upgraded, else procedural ribbon)
    if (this.useBlenderGuardrails) {
      this.populateBlenderGuardrailSegments(uStart, du, data);
    } else {
      const guardrailGeo = this.buildChunkGuardrailGeometry(uStart, du, anchorAbs, data.reflectors);
      if (guardrailGeo) {
        const mesh = new THREE.Mesh(guardrailGeo, this.vertexColorMat);
        mesh.castShadow = !this.mobileMode;
        mesh.receiveShadow = true;
        group.add(mesh);
        geometries.push(guardrailGeo);
        data.guardrailMesh = mesh;
        drawCallCount++;
      }
    }

    // 2. Concrete Structures (Jersey Barriers, Ribbed Tunnels, Portals, Sound Walls, Stone Retaining Walls)
    const { concreteGeo, tunnelTileGeo } = this.buildChunkConcreteAndTunnelGeometry(
      uStart,
      du,
      anchorAbs,
      data
    );
    if (concreteGeo) {
      const cMesh = new THREE.Mesh(concreteGeo, this.concreteMat);
      cMesh.castShadow = !this.mobileMode;
      cMesh.receiveShadow = true;
      group.add(cMesh);
      geometries.push(concreteGeo);
      data.concreteMesh = cMesh;
      drawCallCount++;
    }
    if (tunnelTileGeo) {
      const tMesh = new THREE.Mesh(tunnelTileGeo, this.tunnelTileMat);
      tMesh.receiveShadow = true;
      group.add(tMesh);
      geometries.push(tunnelTileGeo);
      drawCallCount++;
    }

    data.drawCallCount = drawCallCount;

    // 3. Populate Instanced Props along chunk
    this.populateChunkProps(uStart, du, data);

    return data;
  }

  private isGuardrailNeededAt(sp: WorldRoadSample, side: -1 | 1): boolean {
    if (sp.isTunnel || sp.tunnelBlend > 0.35) return false;
    if (sp.isBridge || sp.bridgeGorgeDepth > 0.25) return true;
    // Open Golden Cove coastal beach access gap (mirrors RoadSpline.sampleGuardrailContact)
    if (side > 0 && sp.splineS >= 865 && sp.splineS <= 975) return false;
    if (Math.abs(sp.bankAngleRad) > 0.022) return true;

    const biome = getBiomeBlend(sp.absZ, this.tmpBiome);
    // Coastal cliff drop on +X right side, Alpine mountain drop-offs
    if (biome.coastal > 0.35 && side > 0) return true;
    if (biome.alpine > 0.38) return true;
    return false;
  }

  private buildChunkGuardrailGeometry(
    uStart: number,
    du: number,
    anchorAbs: THREE.Vector3,
    reflectorsOut: Array<PlacementRecord & { color: THREE.Color }>
  ): THREE.BufferGeometry | null {
    const parts: GeometryPart[] = [];
    const postGeo = new THREE.BoxGeometry(0.12, 1.15, 0.14);
    const spacerGeo = new THREE.BoxGeometry(0.16, 0.18, 0.12);
    const terminalGeo = new THREE.CylinderGeometry(0.16, 0.16, 0.34, 16, 1, false, 0, Math.PI);

    const basisMat = new THREE.Matrix4();
    const q = new THREE.Quaternion();
    const pVec = new THREE.Vector3();
    const sVec = new THREE.Vector3(1, 1, 1);

    for (const side of [-1, 1] as const) {
      let runStart = -1;

      for (let i = 0; i <= CHUNK_SEGMENTS; i++) {
        const active = i < CHUNK_SEGMENTS && this.isGuardrailNeededAt(this.tmpSamples[i], side);
        if (active && runStart === -1) {
          runStart = i;
        } else if (!active && runStart !== -1) {
          const runEnd = i;
          // Extrude corrugated W-beam ribbon from runStart to runEnd
          const wBeam = this.extrudeWBeamRibbon(runStart, runEnd, side, anchorAbs);
          if (wBeam) parts.push({ geo: wBeam });

          // Rounded End Terminal at runStart (if not continuing from previous chunk)
          if (runStart > 0) {
            const sp0 = this.tmpSamples[runStart];
            const railD = side * (sp0.halfAsphaltWidth + (sp0.isBridge ? 0.95 : sp0.shoulderWidth - 0.15));
            const flareD = railD + side * 0.25;
            pVec.set(
              sp0.pos.x + sp0.right.x * flareD - anchorAbs.x,
              sp0.pos.y + sp0.right.y * flareD + 0.62 - anchorAbs.y,
              sp0.pos.z + sp0.right.z * flareD - anchorAbs.z
            );
            const yaw = Math.atan2(sp0.tangent.x, sp0.tangent.z);
            q.setFromEuler(new THREE.Euler(0, yaw + (side > 0 ? 0 : Math.PI), 0));
            basisMat.compose(pVec, q, sVec);
            parts.push({ geo: terminalGeo.clone(), matrix: basisMat.clone(), color: 0xb8c0c8 });
          }

          // Rounded End Terminal at runEnd (if ending inside chunk)
          if (runEnd < CHUNK_SEGMENTS) {
            const sp1 = this.tmpSamples[runEnd];
            const railD = side * (sp1.halfAsphaltWidth + (sp1.isBridge ? 0.95 : sp1.shoulderWidth - 0.15));
            const flareD = railD + side * 0.25;
            pVec.set(
              sp1.pos.x + sp1.right.x * flareD - anchorAbs.x,
              sp1.pos.y + sp1.right.y * flareD + 0.62 - anchorAbs.y,
              sp1.pos.z + sp1.right.z * flareD - anchorAbs.z
            );
            const yaw = Math.atan2(sp1.tangent.x, sp1.tangent.z);
            q.setFromEuler(new THREE.Euler(0, yaw + (side > 0 ? 0 : Math.PI), 0));
            basisMat.compose(pVec, q, sVec);
            parts.push({ geo: terminalGeo.clone(), matrix: basisMat.clone(), color: 0xb8c0c8 });
          }

          // I-beam posts & spacer blocks every ~3.2m along this run
          const uRun0 = uStart + runStart * du;
          const uRun1 = uStart + runEnd * du;
          const firstPostU = Math.ceil(uRun0 / 3.2) * 3.2;

          for (let pu = firstPostU; pu < uRun1; pu += 3.2) {
            const sp = getRoadSampleAtZ(-pu);
            const railD = side * (sp.halfAsphaltWidth + (sp.isBridge ? 0.95 : sp.shoulderWidth - 0.15));
            const postD = railD + side * 0.16;

            const postAbsX = sp.pos.x + sp.right.x * postD;
            const postAbsZ = sp.pos.z + sp.right.z * postD;
            const roadBaseY = sp.pos.y + sp.right.y * postD;
            let baseY = roadBaseY;
            if (!sp.isBridge) {
              const terr = getTerrainHeight(postAbsX, postAbsZ, this.tmpTerrain);
              baseY = Math.min(roadBaseY, terr.height);
            }

            // I-beam post embedded into ground/curb up to rail top (0.76m above road)
            const topY = roadBaseY + 0.78;
            const postH = Math.max(0.85, topY - (baseY - 0.35));
            const postMidY = topY - postH * 0.5;

            pVec.set(postAbsX - anchorAbs.x, postMidY - anchorAbs.y, postAbsZ - anchorAbs.z);
            this.makeRoadAlignedQuat(sp.tangent, sp.normal, q);
            basisMat.compose(pVec, q, new THREE.Vector3(1, postH / 1.15, 1));
            parts.push({ geo: postGeo.clone(), matrix: basisMat.clone(), color: 0x9aa2ab });

            // Spacer block connecting post to W-beam
            const spD = railD + side * 0.08;
            pVec.set(
              sp.pos.x + sp.right.x * spD - anchorAbs.x,
              roadBaseY + 0.62 - anchorAbs.y,
              sp.pos.z + sp.right.z * spD - anchorAbs.z
            );
            basisMat.compose(pVec, q, sVec);
            parts.push({ geo: spacerGeo.clone(), matrix: basisMat.clone(), color: 0x8d959e });

            // Subtle compact retro-reflective safety tab mounted cleanly onto guardrail post
            if (Math.round(pu / 3.2) % 2 === 0) {
              const tabAbs = new THREE.Vector3(
                sp.pos.x + sp.right.x * (railD - side * 0.04),
                roadBaseY + 0.56,
                sp.pos.z + sp.right.z * (railD - side * 0.04)
              );
              const tabQ = new THREE.Quaternion();
              this.makeRoadAlignedQuat(sp.tangent, sp.normal, tabQ);
              reflectorsOut.push({
                absPos: tabAbs,
                quat: tabQ,
                scale: new THREE.Vector3(0.45, 0.14, 0.55),
                color: new THREE.Color(side < 0 ? 0xd9383a : 0xe2e8f0),
              });
            }
          }

          runStart = -1;
        }
      }
    }

    postGeo.dispose();
    spacerGeo.dispose();
    terminalGeo.dispose();

    if (parts.length === 0) return null;
    const merged = mergeGeometryParts(parts);
    for (const p of parts) p.geo.dispose();
    return merged;
  }

  private extrudeWBeamRibbon(
    i0: number,
    i1: number,
    side: -1 | 1,
    anchorAbs: THREE.Vector3
  ): THREE.BufferGeometry | null {
    if (i1 <= i0) return null;

    // Double-wave corrugated W-beam cross-section profile [lateralOffsetTowardRoad, heightAboveRoad, shade]
    // Notice: sSign = -side points inward toward the road traffic face
    const sIn = -side;
    const prof: ReadonlyArray<[number, number, number]> = [
      [0.0, 0.46, 0.72],
      [sIn * 0.085, 0.51, 0.92], // lower wave crest
      [0.015 * sIn, 0.60, 0.62], // center valley
      [sIn * 0.085, 0.69, 0.95], // upper wave crest
      [0.0, 0.75, 0.84],
      [-sIn * 0.04, 0.75, 0.68],
      [-sIn * 0.04, 0.46, 0.58],
    ];

    const ptsPerRing = prof.length;
    const pos: number[] = [];
    const col: number[] = [];
    const uv: number[] = [];
    const idx: number[] = [];

    for (let i = i0; i <= i1; i++) {
      const sp = this.tmpSamples[i];
      const lx = sp.pos.x - anchorAbs.x;
      const ly = sp.pos.y - anchorAbs.y;
      const lz = sp.pos.z - anchorAbs.z;
      const railD = side * (sp.halfAsphaltWidth + (sp.isBridge ? 0.95 : sp.shoulderWidth - 0.15));

      for (let p = 0; p < ptsPerRing; p++) {
        const [dOff, dy, shade] = prof[p];
        const d = railD + dOff;
        pos.push(
          lx + sp.right.x * d + sp.normal.x * dy,
          ly + sp.right.y * d + sp.normal.y * dy,
          lz + sp.right.z * d + sp.normal.z * dy
        );
        col.push(shade * 0.78, shade * 0.81, shade * 0.85);
        uv.push(p / ptsPerRing, i * 0.5);
      }
    }

    const rings = i1 - i0;
    for (let r = 0; r < rings; r++) {
      const a0 = r * ptsPerRing;
      const b0 = (r + 1) * ptsPerRing;
      for (let p = 0; p < ptsPerRing - 1; p++) {
        const a = a0 + p;
        const aNext = a + 1;
        const b = b0 + p;
        const bNext = b + 1;
        if (side < 0) {
          idx.push(a, b, aNext, aNext, b, bNext);
        } else {
          idx.push(a, aNext, b, aNext, bNext, b);
        }
      }
    }

    const geo = new THREE.BufferGeometry();
    geo.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3));
    geo.setAttribute('color', new THREE.Float32BufferAttribute(col, 3));
    geo.setAttribute('uv', new THREE.Float32BufferAttribute(uv, 2));
    geo.setIndex(idx);
    geo.computeVertexNormals();
    return geo;
  }

  private buildChunkConcreteAndTunnelGeometry(
    uStart: number,
    du: number,
    anchorAbs: THREE.Vector3,
    data: PropsChunkData
  ): { concreteGeo: THREE.BufferGeometry | null; tunnelTileGeo: THREE.BufferGeometry | null } {
    const concParts: GeometryPart[] = [];
    const tileParts: GeometryPart[] = [];

    // A. Concrete Jersey Barriers along Metropolis median (d = 0) & Metropolis outer borders
    let medStart = -1;
    let soundStart = -1;
    let stoneStart = -1;
    let tunStart = -1;

    for (let i = 0; i <= CHUNK_SEGMENTS; i++) {
      const sp = i < CHUNK_SEGMENTS ? this.tmpSamples[i] : null;
      const biome = sp ? getBiomeBlend(sp.absZ, this.tmpBiome) : null;

      const needMedian = Boolean(sp && biome && biome.metropolis > 0.35 && !sp.isTunnel);
      if (needMedian && medStart === -1) medStart = i;
      else if (!needMedian && medStart !== -1) {
        if (this.useBlenderJerseyBarriers) {
          this.populateBlenderJerseyBarriers(medStart, i, 0, data.jerseyBarriers);
        } else {
          const g = this.extrudeJerseyBarrier(medStart, i, 0, anchorAbs);
          if (g) concParts.push({ geo: g });
        }
        medStart = -1;
      }

      const needSound = Boolean(
        sp && biome && biome.metropolis > 0.38 && !sp.isTunnel && !sp.isBridge
      );
      if (needSound && soundStart === -1) soundStart = i;
      else if (!needSound && soundStart !== -1) {
        for (const side of [-1, 1] as const) {
          const g = this.extrudeSoundWall(soundStart, i, side, anchorAbs);
          if (g) concParts.push({ geo: g });
        }
        soundStart = -1;
      }

      const needStone = Boolean(
        sp && biome && biome.alpine > 0.45 && !sp.isTunnel && !sp.isBridge
      );
      if (needStone && stoneStart === -1) stoneStart = i;
      else if (!needStone && stoneStart !== -1) {
        const g = this.extrudeAlpineStoneWall(stoneStart, i, anchorAbs);
        if (g) concParts.push({ geo: g });
        stoneStart = -1;
      }

      const inTun = Boolean(sp && (sp.isTunnel || sp.tunnelBlend > 0.35));
      if (inTun && tunStart === -1) tunStart = i;
      else if (!inTun && tunStart !== -1) {
        const tun = this.buildTunnelSection(tunStart, i, uStart, du, anchorAbs, data);
        if (tun.archGeo) concParts.push({ geo: tun.archGeo });
        if (tun.tileGeo) tileParts.push({ geo: tun.tileGeo });
        tunStart = -1;
      }
    }

    const concreteGeo = concParts.length > 0 ? mergeGeometryParts(concParts) : null;
    for (const p of concParts) p.geo.dispose();

    const tunnelTileGeo = tileParts.length > 0 ? mergeGeometryParts(tileParts) : null;
    for (const p of tileParts) p.geo.dispose();

    return { concreteGeo, tunnelTileGeo };
  }

  private extrudeJerseyBarrier(
    i0: number,
    i1: number,
    centerD: number,
    anchorAbs: THREE.Vector3
  ): THREE.BufferGeometry | null {
    if (i1 <= i0) return null;
    // Authentic New Jersey barrier cross-section (0.56m base -> sloped foot -> 0.18m top, 0.86m tall)
    const prof: ReadonlyArray<[number, number, number]> = [
      [-0.28, -0.02, 0.72],
      [-0.28, 0.14, 0.80],
      [-0.14, 0.32, 0.88],
      [-0.09, 0.86, 0.94],
      [0.09, 0.86, 0.94],
      [0.14, 0.32, 0.88],
      [0.28, 0.14, 0.80],
      [0.28, -0.02, 0.72],
    ];
    const ptsPerRing = prof.length;
    const pos: number[] = [];
    const col: number[] = [];
    const uv: number[] = [];
    const idx: number[] = [];

    for (let i = i0; i <= i1; i++) {
      const sp = this.tmpSamples[i];
      const lx = sp.pos.x - anchorAbs.x;
      const ly = sp.pos.y - anchorAbs.y;
      const lz = sp.pos.z - anchorAbs.z;

      for (let p = 0; p < ptsPerRing; p++) {
        const [dOff, dy, shade] = prof[p];
        const d = centerD + dOff;
        pos.push(
          lx + sp.right.x * d + sp.normal.x * dy,
          ly + sp.right.y * d + sp.normal.y * dy,
          lz + sp.right.z * d + sp.normal.z * dy
        );
        col.push(shade * 0.86, shade * 0.87, shade * 0.89);
        uv.push(p / ptsPerRing, i * 0.8);
      }
    }

    const rings = i1 - i0;
    for (let r = 0; r < rings; r++) {
      const a0 = r * ptsPerRing;
      const b0 = (r + 1) * ptsPerRing;
      for (let p = 0; p < ptsPerRing - 1; p++) {
        const a = a0 + p;
        const b = b0 + p;
        idx.push(a, a + 1, b, a + 1, b + 1, b);
      }
    }

    const geo = new THREE.BufferGeometry();
    geo.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3));
    geo.setAttribute('color', new THREE.Float32BufferAttribute(col, 3));
    geo.setAttribute('uv', new THREE.Float32BufferAttribute(uv, 2));
    geo.setIndex(idx);
    geo.computeVertexNormals();
    return geo;
  }

  private extrudeSoundWall(
    i0: number,
    i1: number,
    side: -1 | 1,
    anchorAbs: THREE.Vector3
  ): THREE.BufferGeometry | null {
    if (i1 <= i0) return null;
    const pos: number[] = [];
    const col: number[] = [];
    const uv: number[] = [];
    const idx: number[] = [];

    const sIn = -side;
    const prof: ReadonlyArray<[number, number, number]> = [
      [0.0, -0.8, 0.56],
      [0.0, 3.4, 0.78],
      [-sIn * 0.35, 3.4, 0.82],
      [-sIn * 0.35, -0.8, 0.52],
    ];
    const pts = prof.length;

    for (let i = i0; i <= i1; i++) {
      const sp = this.tmpSamples[i];
      const wallD = side * (sp.halfAsphaltWidth + sp.shoulderWidth + 2.4);
      const absX = sp.pos.x + sp.right.x * wallD;
      const absZ = sp.pos.z + sp.right.z * wallD;
      const terr = getTerrainHeight(absX, absZ, this.tmpTerrain);
      const baseY = Math.min(sp.pos.y, terr.height);

      for (let p = 0; p < pts; p++) {
        const [dOff, dy, shade] = prof[p];
        const d = wallD + dOff;
        pos.push(
          sp.pos.x + sp.right.x * d - anchorAbs.x,
          baseY + dy - anchorAbs.y,
          sp.pos.z + sp.right.z * d - anchorAbs.z
        );
        col.push(shade * 0.72, shade * 0.75, shade * 0.79);
        uv.push(p * 0.25, i * 0.6);
      }
    }

    const rings = i1 - i0;
    for (let r = 0; r < rings; r++) {
      const a0 = r * pts;
      const b0 = (r + 1) * pts;
      for (let p = 0; p < pts - 1; p++) {
        const a = a0 + p;
        const b = b0 + p;
        if (side < 0) {
          idx.push(a, b, a + 1, a + 1, b, b + 1);
        } else {
          idx.push(a, a + 1, b, a + 1, b + 1, b);
        }
      }
    }

    const geo = new THREE.BufferGeometry();
    geo.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3));
    geo.setAttribute('color', new THREE.Float32BufferAttribute(col, 3));
    geo.setAttribute('uv', new THREE.Float32BufferAttribute(uv, 2));
    geo.setIndex(idx);
    geo.computeVertexNormals();
    return geo;
  }

  private extrudeAlpineStoneWall(
    i0: number,
    i1: number,
    anchorAbs: THREE.Vector3
  ): THREE.BufferGeometry | null {
    if (i1 <= i0) return null;
    const pos: number[] = [];
    const col: number[] = [];
    const uv: number[] = [];
    const idx: number[] = [];

    // Left hillside stone retaining parapet (-X)
    const prof: ReadonlyArray<[number, number, number]> = [
      [0.4, -0.6, 0.62],
      [0.2, 1.85, 0.78],
      [-0.55, 1.85, 0.74],
      [-0.75, -0.6, 0.56],
    ];
    const pts = prof.length;

    for (let i = i0; i <= i1; i++) {
      const sp = this.tmpSamples[i];
      const wallD = -(sp.halfAsphaltWidth + sp.shoulderWidth + 2.2);
      const absX = sp.pos.x + sp.right.x * wallD;
      const absZ = sp.pos.z + sp.right.z * wallD;
      const terr = getTerrainHeight(absX, absZ, this.tmpTerrain);
      const baseY = Math.min(sp.pos.y, terr.height);

      for (let p = 0; p < pts; p++) {
        const [dOff, dy, shade] = prof[p];
        const d = wallD + dOff;
        pos.push(
          sp.pos.x + sp.right.x * d - anchorAbs.x,
          baseY + dy - anchorAbs.y,
          sp.pos.z + sp.right.z * d - anchorAbs.z
        );
        col.push(shade * 0.66, shade * 0.64, shade * 0.62);
        uv.push(p * 0.25, i * 0.75);
      }
    }

    const rings = i1 - i0;
    for (let r = 0; r < rings; r++) {
      const a0 = r * pts;
      const b0 = (r + 1) * pts;
      for (let p = 0; p < pts - 1; p++) {
        const a = a0 + p;
        const b = b0 + p;
        idx.push(a, b, a + 1, a + 1, b, b + 1);
      }
    }

    const geo = new THREE.BufferGeometry();
    geo.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3));
    geo.setAttribute('color', new THREE.Float32BufferAttribute(col, 3));
    geo.setAttribute('uv', new THREE.Float32BufferAttribute(uv, 2));
    geo.setIndex(idx);
    geo.computeVertexNormals();
    return geo;
  }

  private buildTunnelSection(
    i0: number,
    i1: number,
    uStart: number,
    du: number,
    anchorAbs: THREE.Vector3,
    data: PropsChunkData
  ): { archGeo: THREE.BufferGeometry | null; tileGeo: THREE.BufferGeometry | null } {
    if (i1 <= i0) return { archGeo: null, tileGeo: null };

    const parts: GeometryPart[] = [];
    const tileParts: GeometryPart[] = [];

    // 1. Ribbed concrete arch upper vault (from wainscot top 2.5m across crown to other side 2.5m)
    // with vertex-colored exhaust soot darkening near crown
    const archPts = 13;
    const archPos: number[] = [];
    const archCol: number[] = [];
    const archUv: number[] = [];
    const archIdx: number[] = [];

    const tilePos: number[] = [];
    const tileCol: number[] = [];
    const tileUv: number[] = [];
    const tileIdx: number[] = [];

    for (let i = i0; i <= i1; i++) {
      const sp = this.tmpSamples[i];
      const lx = sp.pos.x - anchorAbs.x;
      const ly = sp.pos.y - anchorAbs.y;
      const lz = sp.pos.z - anchorAbs.z;
      const rx = sp.halfAsphaltWidth + 1.05;
      const ry = 7.45;
      const wainscotH = 2.45;

      // Upper arch ring (theta from 0.24 rad to PI - 0.24 rad)
      for (let a = 0; a < archPts; a++) {
        const t = a / (archPts - 1);
        const theta = THREE.MathUtils.lerp(0.24, Math.PI - 0.24, t);
        // Mirror so ring goes left (-X) -> crown (+Y) -> right (+X)
        const d = -Math.cos(theta) * rx;
        const h = Math.max(wainscotH, Math.sin(theta) * ry);

        archPos.push(
          lx + sp.right.x * d + sp.normal.x * h,
          ly + sp.right.y * d + sp.normal.y * h,
          lz + sp.right.z * d + sp.normal.z * h
        );

        // Exhaust soot darkening smoothly peaked at the crown (sin(theta) ~ 1)
        const crownFactor = Math.pow(Math.sin(theta), 1.8);
        const lum = THREE.MathUtils.lerp(0.68, 0.20, crownFactor);
        archCol.push(lum, lum * 0.99, lum * 0.97);
        archUv.push(t * 3.0, i * 0.5);
      }

      // Lower tiled wainscot walls (left 0..2.45m and right 0..2.45m)
      const wallProfiles: ReadonlyArray<[number, number, number]> = [
        [-rx, 0.22, 0.85],
        [-rx, wainscotH, 0.95],
        [rx, wainscotH, 0.95],
        [rx, 0.22, 0.85],
      ];
      for (let w = 0; w < 4; w++) {
        const [d, h, shade] = wallProfiles[w];
        tilePos.push(
          lx + sp.right.x * d + sp.normal.x * h,
          ly + sp.right.y * d + sp.normal.y * h,
          lz + sp.right.z * d + sp.normal.z * h
        );
        tileCol.push(shade, shade, shade);
        tileUv.push(w % 2 === 0 ? 0 : 1.0, i * 1.1);
      }
    }

    const rings = i1 - i0;
    for (let r = 0; r < rings; r++) {
      const a0 = r * archPts;
      const b0 = (r + 1) * archPts;
      // Inner ceiling faces downward/inward: (a, a+1, b) -> (right) x (-Z) = +Y? Wait:
      // a goes from -X to +X along arch! On crown, +X x -Z = +Y (upward/OUTSIDE).
      // We want inward normal (-Y at crown), so reverse winding: (a, b, a+1, a+1, b, b+1)!
      for (let p = 0; p < archPts - 1; p++) {
        const a = a0 + p;
        const b = b0 + p;
        archIdx.push(a, b, a + 1, a + 1, b, b + 1);
      }

      const ta0 = r * 4;
      const tb0 = (r + 1) * 4;
      // Left wall (0->1 goes up +Y, b goes -Z, (+Y) x (-Z) = -X, we want +X inward -> (0, 1, b0, 1, b1, b0))
      tileIdx.push(ta0, ta0 + 1, tb0, ta0 + 1, tb0 + 1, tb0);
      // Right wall (2->3 goes down -Y, b goes -Z, (-Y) x (-Z) = +X, we want -X inward -> (2, 3, b2, 3, b3, b2))
      tileIdx.push(ta0 + 2, ta0 + 3, tb0 + 2, ta0 + 3, tb0 + 3, tb0 + 2);
    }

    const rawArchGeo = new THREE.BufferGeometry();
    rawArchGeo.setAttribute('position', new THREE.Float32BufferAttribute(archPos, 3));
    rawArchGeo.setAttribute('color', new THREE.Float32BufferAttribute(archCol, 3));
    rawArchGeo.setAttribute('uv', new THREE.Float32BufferAttribute(archUv, 2));
    rawArchGeo.setIndex(archIdx);
    rawArchGeo.computeVertexNormals();
    parts.push({ geo: rawArchGeo });

    const rawTileGeo = new THREE.BufferGeometry();
    rawTileGeo.setAttribute('position', new THREE.Float32BufferAttribute(tilePos, 3));
    rawTileGeo.setAttribute('color', new THREE.Float32BufferAttribute(tileCol, 3));
    rawTileGeo.setAttribute('uv', new THREE.Float32BufferAttribute(tileUv, 2));
    rawTileGeo.setIndex(tileIdx);
    rawTileGeo.computeVertexNormals();
    tileParts.push({ geo: rawTileGeo });

    // 2. Structural Concrete Arch Ribs every 5m + Concrete Portal Facias at exact entry/exit
    const ribGeo = new THREE.TorusGeometry(8.1, 0.24, 8, 24, Math.PI);
    const portalWallGeo = new THREE.BoxGeometry(22.0, 11.5, 2.2);
    const q = new THREE.Quaternion();
    const pVec = new THREE.Vector3();
    const m = new THREE.Matrix4();

    for (let i = i0; i < i1; i++) {
      const sp = this.tmpSamples[i];
      const u = uStart + i * du;
      const rx = sp.halfAsphaltWidth + 1.05;
      this.makeRoadAlignedQuat(sp.tangent, sp.normal, q);

      // Structural Arch Rib at every 5m sample
      pVec.set(sp.pos.x - anchorAbs.x, sp.pos.y - anchorAbs.y + 0.15, sp.pos.z - anchorAbs.z);
      m.compose(pVec, q, new THREE.Vector3(rx / 8.1, 7.25 / 8.1, 1.0));
      parts.push({ geo: ribGeo.clone(), matrix: m.clone(), color: 0x454a52 });

      // Check portal boundary against +/- 5m neighbor outside sample window
      const prevTun = getRoadSampleAtZ(-(u - du)).isTunnel;
      const nextTun = getRoadSampleAtZ(-(u + du)).isTunnel;
      if (!prevTun || !nextTun) {
        if (this.useBlenderPortals) {
          const isEntry = !prevTun;
          const pQ = q.clone();
          if (!isEntry) {
            pQ.multiply(new THREE.Quaternion().setFromAxisAngle(this.tmpUp, Math.PI));
          }
          const portalAbs = sp.pos.clone().addScaledVector(sp.tangent, isEntry ? 6.0 : -6.0);
          data.tunnelPortals.push({
            absPos: portalAbs,
            quat: pQ,
            scale: new THREE.Vector3(1, 1, 1),
          });
        } else {
          // Heavy concrete portal headwall (left/right flanking piers + lintel above tunnel mouth)
          for (const side of [-1, 1] as const) {
            const pierD = side * (rx + 2.8);
            pVec.set(
              sp.pos.x + sp.right.x * pierD - anchorAbs.x,
              sp.pos.y + 4.8 - anchorAbs.y,
              sp.pos.z + sp.right.z * pierD - anchorAbs.z
            );
            m.compose(pVec, q, new THREE.Vector3(0.24, 1.0, 1.0));
            parts.push({ geo: portalWallGeo.clone(), matrix: m.clone(), color: 0x767c85 });
          }
          // Portal lintel above crown
          pVec.set(sp.pos.x - anchorAbs.x, sp.pos.y + 8.6 - anchorAbs.y, sp.pos.z - anchorAbs.z);
          m.compose(pVec, q, new THREE.Vector3(1.0, 0.28, 1.0));
          parts.push({ geo: portalWallGeo.clone(), matrix: m.clone(), color: 0x7d838c });
        }

        // Clearance 5.2M Sign mounted right over tunnel portal mouth
        const signAbs = new THREE.Vector3(sp.pos.x, sp.pos.y + 6.9, sp.pos.z).addScaledVector(
          sp.tangent,
          !prevTun ? -1.25 : 1.25
        );
        const signQ = new THREE.Quaternion();
        this.makeRoadAlignedQuat(sp.tangent, sp.normal, signQ);
        data.signs.push({
          absPos: signAbs,
          quat: signQ,
          scale: new THREE.Vector3(4.2, 1.5, 1.0),
          uvRect: SIGN_UV.CLEARANCE,
          emissiveBoost: 0.35,
        });
      }

      // Tunnel Ceiling Sodium Luminaires (every 15m)
      if (Math.round(u) % 15 === 0) {
        const lAbs = new THREE.Vector3(sp.pos.x, sp.pos.y + 7.1, sp.pos.z);
        const lQ = new THREE.Quaternion();
        this.makeRoadAlignedQuat(sp.tangent, sp.normal, lQ);
        const poolAbs = new THREE.Vector3(sp.pos.x, sp.pos.y + 0.03, sp.pos.z);
        data.lamps.push({
          absPos: lAbs,
          poolAbsPos: poolAbs,
          quat: lQ,
          poolQuat: lQ.clone(),
          color: new THREE.Color('#FF9E44'),
          isTunnel: true,
          isFlickering: false,
          flickerSeed: 0,
          lensScale: new THREE.Vector3(2.8, 1.1, 3.2),
          haloScale: 5.5,
          poolScaleX: 11.5,
          poolScaleZ: 12.5,
        });
      }

      // Overhead Spinning Jet Ventilation Fans (every 45m)
      if (Math.round(u) % 45 === 0) {
        const fQ = new THREE.Quaternion();
        this.makeRoadAlignedQuat(sp.tangent, sp.normal, fQ);
        for (const fx of [-2.4, 2.4]) {
          data.tunnelFans.push({
            absPos: new THREE.Vector3(
              sp.pos.x + sp.right.x * fx,
              sp.pos.y + 6.15,
              sp.pos.z + sp.right.z * fx
            ),
            quat: fQ,
            scale: new THREE.Vector3(1, 1, 1),
            phase: fx + u * 0.1,
            speed: 14.0,
          });
        }
      }

      // Glowing Orange Wall Emergency Exit Markers (every 50m on both walls)
      if (Math.round(u) % 50 === 0) {
        for (const side of [-1, 1] as const) {
          const exAbs = new THREE.Vector3(
            sp.pos.x + sp.right.x * (side * (rx - 0.14)),
            sp.pos.y + 1.85,
            sp.pos.z + sp.right.z * (side * (rx - 0.14))
          );
          const exQ = new THREE.Quaternion();
          this.makeRoadAlignedQuat(sp.tangent, sp.normal, exQ);
          exQ.multiply(new THREE.Quaternion().setFromAxisAngle(this.tmpUp, side < 0 ? Math.PI / 2 : -Math.PI / 2));
          data.signs.push({
            absPos: exAbs,
            quat: exQ,
            scale: new THREE.Vector3(1.15, 0.85, 1.0),
            uvRect: SIGN_UV.TUNNEL_EXIT,
            emissiveBoost: 1.45,
          });
        }
      }
    }

    ribGeo.dispose();
    portalWallGeo.dispose();

    const archGeo = mergeGeometryParts(parts);
    for (const p of parts) p.geo.dispose();
    const tileGeo = mergeGeometryParts(tileParts);
    for (const p of tileParts) p.geo.dispose();

    return { archGeo, tileGeo };
  }

  private populateChunkProps(uStart: number, du: number, data: PropsChunkData): void {
    const stepM = 10; // Evaluate prop placement every 10m
    const stepIndices = Math.round(stepM / du);

    for (let i = 0; i < CHUNK_SEGMENTS; i += stepIndices) {
      const sp = this.tmpSamples[i];
      const u = uStart + i * du;
      const biome = getBiomeBlend(sp.absZ, this.tmpBiome);
      const h = hash1D(u * 0.137 + 7.1);
      const yaw = Math.atan2(-sp.tangent.x, -sp.tangent.z);

      // 1. REGIONAL STREETLIGHTS (outside tunnels)
      if (!sp.isTunnel && sp.tunnelBlend < 0.35) {
        if (biome.metropolis > 0.42) {
          // Twin-Arm Median Expressway Gantry every 40m
          if (Math.round(u) % 40 === 0) {
            const gPos = sp.pos.clone();
            const gQ = new THREE.Quaternion();
            this.makeRoadAlignedQuat(sp.tangent, sp.normal, gQ);
            data.medianGantries.push({
              absPos: gPos,
              quat: gQ,
              scale: new THREE.Vector3(1, 1, 1),
            });

            // Twin 4500K crisp LED luminaires & ground light pools
            for (const s of [-1, 1] as const) {
              const armOffset = s * (this.useBlenderLamps ? 2.8 : 2.42);
              const bulbH = this.useBlenderLamps ? 10.62 : 9.65;
              const bulbAbs = new THREE.Vector3(
                sp.pos.x + sp.right.x * armOffset,
                sp.pos.y + sp.right.y * armOffset + bulbH,
                sp.pos.z + sp.right.z * armOffset
              );
              const poolAbs = new THREE.Vector3(
                sp.pos.x + sp.right.x * (s * 2.8),
                sp.pos.y + sp.right.y * (s * 2.8) + 0.03,
                sp.pos.z + sp.right.z * (s * 2.8)
              );
              data.lamps.push({
                absPos: bulbAbs,
                poolAbsPos: poolAbs,
                quat: gQ.clone(),
                poolQuat: gQ.clone(),
                color: new THREE.Color('#EBF4FF'),
                isTunnel: false,
                isFlickering: false,
                flickerSeed: 0,
                lensScale: new THREE.Vector3(1.15, 1.0, 1.15),
                haloScale: 6.4,
                poolScaleX: 11.0,
                poolScaleZ: 12.5,
              });
            }
          }
        } else if (Math.round(u) % 40 === 0) {
          // Galvanized Highway Cobra-Head Lamps (Coastal / Alpine / Desert / Approaches)
          const side: -1 | 1 = Math.round(u / 40) % 2 === 0 ? -1 : 1;
          const poleD = side * (sp.halfAsphaltWidth + sp.shoulderWidth + 0.65);
          const pAbsX = sp.pos.x + sp.right.x * poleD;
          const pAbsZ = sp.pos.z + sp.right.z * poleD;

          let gradeY = sp.pos.y + sp.right.y * poleD;
          if (!sp.isBridge) {
            const terr = getTerrainHeight(pAbsX, pAbsZ, this.tmpTerrain);
            gradeY = Math.min(gradeY, terr.height);
          } else {
            gradeY = sp.pos.y + sp.right.y * (side * (sp.halfAsphaltWidth + 1.0));
          }

          const pPos = new THREE.Vector3(pAbsX, gradeY, pAbsZ);
          const pQ = new THREE.Quaternion();
          this.makeRoadAlignedQuat(sp.tangent, this.tmpUp, pQ);
          if (side > 0) {
            pQ.multiply(new THREE.Quaternion().setFromAxisAngle(this.tmpUp, Math.PI));
          }
          data.cobraPoles.push({
            absPos: pPos,
            quat: pQ,
            scale: new THREE.Vector3(1, 1, 1),
          });

          // Luminaire overhang inward from pole
          const inward = -side * (this.useBlenderLamps ? 3.06 : 2.62);
          const bulbH = this.useBlenderLamps ? 9.86 : 9.22;
          const bulbAbs = new THREE.Vector3(
            pAbsX + sp.right.x * inward,
            gradeY + bulbH,
            pAbsZ + sp.right.z * inward
          );
          const poolD = side * (sp.halfAsphaltWidth * 0.55);
          const poolAbs = new THREE.Vector3(
            sp.pos.x + sp.right.x * poolD,
            sp.pos.y + sp.right.y * poolD + 0.03,
            sp.pos.z + sp.right.z * poolD
          );
          const poolQ = new THREE.Quaternion();
          this.makeRoadAlignedQuat(sp.tangent, sp.normal, poolQ);

          // ~3.5% subtle realistic bulb flicker on older rural lamps (Alpine/Desert)
          const isRural = biome.alpine + biome.desert > 0.4;
          const isFlickering = isRural && hash1D(u * 0.71) > 0.962;

          data.lamps.push({
            absPos: bulbAbs,
            poolAbsPos: poolAbs,
            quat: pQ.clone(),
            poolQuat: poolQ,
            color: new THREE.Color('#FF9E44'),
            isTunnel: false,
            isFlickering,
            flickerSeed: h,
            lensScale: new THREE.Vector3(1.1, 1.0, 1.1),
            haloScale: 6.8,
            poolScaleX: 11.5,
            poolScaleZ: 12.5,
          });
        }
      }

      // 2. WEATHERED 9m WOODEN UTILITY POLES + SAGGING CATENARY POWER CABLES (Desert & Rural Alpine)
      if (!sp.isTunnel && !sp.isBridge && biome.desert + biome.alpine > 0.45 && Math.round(u) % 60 === 0) {
        const side: -1 | 1 = biome.coastal > 0.2 ? -1 : -1;
        const poleD = side * (sp.halfAsphaltWidth + sp.shoulderWidth + 3.8);
        const absX = sp.pos.x + sp.right.x * poleD;
        const absZ = sp.pos.z + sp.right.z * poleD;
        const terr = getTerrainHeight(absX, absZ, this.tmpTerrain);
        const baseY = terr.height;

        const wPos = new THREE.Vector3(absX, baseY, absZ);
        const wQ = new THREE.Quaternion();
        this.makeRoadAlignedQuat(sp.tangent, this.tmpUp, wQ);

        const insY = baseY + (this.useBlenderUtilityPoles ? 9.14 : 8.95);
        const insLat = this.useBlenderUtilityPoles ? 1.18 : 1.1;
        const insFwd = this.useBlenderUtilityPoles ? 0.35 : 0.0;
        const ins0 = new THREE.Vector3(
          absX - sp.right.x * insLat + sp.tangent.x * insFwd,
          insY,
          absZ - sp.right.z * insLat + sp.tangent.z * insFwd
        );
        const ins1 = new THREE.Vector3(
          absX + sp.tangent.x * insFwd,
          insY,
          absZ + sp.tangent.z * insFwd
        );
        const ins2 = new THREE.Vector3(
          absX + sp.right.x * insLat + sp.tangent.x * insFwd,
          insY,
          absZ + sp.right.z * insLat + sp.tangent.z * insFwd
        );

        data.woodPoles.push({
          absPos: wPos,
          quat: wQ,
          scale: new THREE.Vector3(1, 1, 1),
          hasTransformer: Math.round(u / 60) % 3 === 0,
          uCoord: u,
          side,
          insulatorsAbs: [ins0, ins1, ins2],
        });
      }

      // 3. ARCHITECTURAL LED BOLLARDS (Coastal & Metropolis Overlooks / Shoulders)
      if (!sp.isTunnel && !sp.isBridge && (biome.coastal > 0.45 || biome.metropolis > 0.45) && Math.round(u) % 30 === 0) {
        const bSide: -1 | 1 = biome.coastal > 0.45 ? 1 : -1;
        const bD = bSide * (sp.halfAsphaltWidth + sp.shoulderWidth + 1.2);
        const absX = sp.pos.x + sp.right.x * bD;
        const absZ = sp.pos.z + sp.right.z * bD;
        const terr = getTerrainHeight(absX, absZ, this.tmpTerrain);
        const baseY = Math.min(sp.pos.y + sp.right.y * bD, terr.height);

        const bQ = new THREE.Quaternion();
        this.makeRoadAlignedQuat(sp.tangent, this.tmpUp, bQ);
        data.bollards.push({
          absPos: new THREE.Vector3(absX, baseY, absZ),
          quat: bQ,
          scale: new THREE.Vector3(1, 1, 1),
        });

        data.lamps.push({
          absPos: new THREE.Vector3(absX, baseY + 0.92, absZ),
          poolAbsPos: new THREE.Vector3(absX, baseY + 0.04, absZ),
          quat: bQ.clone(),
          poolQuat: bQ.clone(),
          color: new THREE.Color(biome.metropolis > 0.45 ? '#EBF4FF' : '#FFB96B'),
          isTunnel: false,
          isFlickering: false,
          flickerSeed: 0,
          lensScale: new THREE.Vector3(0.32, 0.85, 0.32),
          haloScale: 2.2,
          poolScaleX: 3.4,
          poolScaleZ: 3.4,
        });
      }

      // 4. OVERHEAD STEEL TRUSS SIGN GANTRIES (every ~1,800m outside tunnels/bridges)
      if (u >= 400 && !sp.isTunnel && !sp.isBridge && Math.round(u) % 1800 === 0) {
        const gQ = new THREE.Quaternion();
        this.makeRoadAlignedQuat(sp.tangent, this.tmpUp, gQ);
        // Seat legs cleanly on terrain
        const terrL = getTerrainHeight(sp.pos.x - sp.right.x * 9.4, sp.pos.z - sp.right.z * 9.4, this.tmpTerrain).height;
        const terrR = getTerrainHeight(sp.pos.x + sp.right.x * 9.4, sp.pos.z + sp.right.z * 9.4, this.tmpTerrain).height;
        const baseY = Math.min(sp.pos.y, terrL, terrR);

        data.signGantries.push({
          absPos: new THREE.Vector3(sp.pos.x, baseY, sp.pos.z),
          quat: gQ,
          scale: new THREE.Vector3(1, 1, 1),
        });

        // Mount 2 reflective green guide signs facing approaching driver (+Z direction = tangent negated)
        const signRect =
          biome.primaryId === 'coastal'
            ? SIGN_UV.OVERHEAD_PACIFIC
            : biome.primaryId === 'alpine'
              ? SIGN_UV.OVERHEAD_SUMMIT
              : biome.primaryId === 'metropolis'
                ? SIGN_UV.OVERHEAD_DOWNTOWN
                : SIGN_UV.OVERHEAD_CANYON;

        if (!this.useBlenderGantries) {
          for (const sx of [-3.4, 3.4]) {
            data.signs.push({
              absPos: new THREE.Vector3(
                sp.pos.x + sp.right.x * sx,
                baseY + 7.25,
                sp.pos.z + sp.right.z * sx
              ).addScaledVector(sp.tangent, 0.45),
              quat: gQ.clone(),
              scale: new THREE.Vector3(5.6, 2.4, 1.0),
              uvRect: sx > 0 ? signRect : SIGN_UV.OVERHEAD_DOWNTOWN,
              emissiveBoost: 0.12,
            });
          }
        }
      }

      // 5. CURVE WARNING CHEVRONS, SPEED LIMITS, MILEPOSTS, DELINEATORS (outside tunnels)
      if (!sp.isTunnel) {
        // Curve Warning Chevrons on outer shoulder of tight curves
        if (!sp.isBridge && Math.abs(sp.bankAngleRad) > 0.032 && Math.round(u) % 20 === 0) {
          const outerSide: -1 | 1 = sp.bankAngleRad > 0 ? 1 : -1;
          const chD = outerSide * (sp.halfAsphaltWidth + sp.shoulderWidth + 1.0);
          const absX = sp.pos.x + sp.right.x * chD;
          const absZ = sp.pos.z + sp.right.z * chD;
          const terr = getTerrainHeight(absX, absZ, this.tmpTerrain);
          const baseY = Math.min(sp.pos.y + sp.right.y * chD, terr.height);

          const cQ = new THREE.Quaternion();
          this.makeRoadAlignedQuat(sp.tangent, this.tmpUp, cQ);
          if (this.useBlenderChevrons) {
            data.chevrons.push({
              absPos: new THREE.Vector3(absX, baseY, absZ),
              quat: cQ,
              scale: new THREE.Vector3(1, 1, 1),
            });
          } else {
            data.signPosts.push({
              absPos: new THREE.Vector3(absX, baseY + 1.15, absZ),
              quat: cQ.clone(),
              scale: new THREE.Vector3(1, 2.5, 1),
            });
            data.signs.push({
              absPos: new THREE.Vector3(absX, baseY + 2.15, absZ),
              quat: cQ,
              scale: new THREE.Vector3(1.1, 1.1, 1.0),
              uvRect: sp.bankAngleRad > 0 ? SIGN_UV.CHEVRON_LEFT : SIGN_UV.CHEVRON_RIGHT,
              emissiveBoost: 0.18,
            });
          }
        }

        // Speed Limit Signs every 900m
        if (!sp.isBridge && u > 120 && Math.round(u) % 900 === 0) {
          const sD = sp.halfAsphaltWidth + sp.shoulderWidth + 1.4;
          const absX = sp.pos.x + sp.right.x * sD;
          const absZ = sp.pos.z + sp.right.z * sD;
          const terr = getTerrainHeight(absX, absZ, this.tmpTerrain);
          const baseY = Math.min(sp.pos.y + sp.right.y * sD, terr.height);

          const sQ = new THREE.Quaternion();
          this.makeRoadAlignedQuat(sp.tangent, this.tmpUp, sQ);
          data.signPosts.push({
            absPos: new THREE.Vector3(absX, baseY + 1.35, absZ),
            quat: sQ.clone(),
            scale: new THREE.Vector3(1, 2.9, 1),
          });
          data.signs.push({
            absPos: new THREE.Vector3(absX, baseY + 2.45, absZ),
            quat: sQ,
            scale: new THREE.Vector3(1.1, 1.35, 1.0),
            uvRect: biome.alpine > 0.4 ? SIGN_UV.SPEED_45 : SIGN_UV.SPEED_65,
            emissiveBoost: 0.1,
          });
        }

        // Mileposts every 400m
        if (!sp.isBridge && u > 80 && Math.round(u) % 400 === 0) {
          const mD = sp.halfAsphaltWidth + sp.shoulderWidth + 0.85;
          const absX = sp.pos.x + sp.right.x * mD;
          const absZ = sp.pos.z + sp.right.z * mD;
          const terr = getTerrainHeight(absX, absZ, this.tmpTerrain);
          const baseY = Math.min(sp.pos.y + sp.right.y * mD, terr.height);

          const mQ = new THREE.Quaternion();
          this.makeRoadAlignedQuat(sp.tangent, this.tmpUp, mQ);
          data.signPosts.push({
            absPos: new THREE.Vector3(absX, baseY + 0.6, absZ),
            quat: mQ.clone(),
            scale: new THREE.Vector3(0.65, 1.3, 0.65),
          });
          data.signs.push({
            absPos: new THREE.Vector3(absX, baseY + 1.15, absZ),
            quat: mQ,
            scale: new THREE.Vector3(0.45, 0.9, 1.0),
            uvRect: SIGN_UV.MILEPOST,
            emissiveBoost: 0.14,
          });
        }

        // Reflective Delineator Posts every 30m along shoulders where no guardrail is present
        if (!sp.isBridge && Math.round(u) % 30 === 0) {
          for (const side of [-1, 1] as const) {
            if (this.isGuardrailNeededAt(sp, side)) continue;
            const dOff = side * (sp.halfAsphaltWidth + sp.shoulderWidth + 0.25);
            const absX = sp.pos.x + sp.right.x * dOff;
            const absZ = sp.pos.z + sp.right.z * dOff;
            const terr = getTerrainHeight(absX, absZ, this.tmpTerrain);
            const baseY = Math.min(sp.pos.y + sp.right.y * dOff, terr.height);
            const rQ = new THREE.Quaternion();
            this.makeRoadAlignedQuat(sp.tangent, this.tmpUp, rQ);
            data.reflectors.push({
              absPos: new THREE.Vector3(absX, baseY, absZ),
              quat: rQ,
              scale: new THREE.Vector3(1, 1, 1),
              color: new THREE.Color(side < 0 ? 0xff9a2e : 0xf8fafc),
            });
          }
        }
      }

      // 6. BIOME ARCHITECTURAL SURROUNDINGS (outside bridges/tunnels & portal clearances)
      if (sp.isTunnel || sp.isBridge || sp.tunnelBlend > 0.2 || sp.bridgeGorgeDepth > 0.2) continue;

      // METROPOLIS SKYLINE, NEON BILLBOARDS & HARBOR GANTRY CRANES
      if (biome.metropolis > 0.35) {
        if (Math.round(u) % 30 === 0) {
          for (const side of [-1, 1] as const) {
            const lat = side * (36 + h * 48 + (side > 0 ? 8 : 0));
            const absX = sp.pos.x + sp.right.x * lat;
            const absZ = sp.pos.z + sp.right.z * lat;
            const terr = getTerrainHeight(absX, absZ, this.tmpTerrain);
            const w = 15 + hash1D(u + side * 13) * 18;
            const height = 34 + hash1D(u * 1.7 + side * 7) * 76;
            const tQ = new THREE.Quaternion().setFromEuler(
              new THREE.Euler(0, yaw + hash1D(u * 0.3) * 0.2, 0)
            );
            const shade = 0.72 + hash1D(u + side) * 0.28;
            data.cityTowers.push({
              absPos: new THREE.Vector3(absX, terr.height - 2.0, absZ),
              quat: tQ,
              scale: new THREE.Vector3(w, height, w),
              tint: new THREE.Color(shade, shade, shade * 1.03),
            });
          }
        }

        // Animated Neon Billboards every 110m
        if (Math.round(u) % 110 === 0) {
          const bSide: -1 | 1 = Math.round(u / 110) % 2 === 0 ? -1 : 1;
          const bLat = bSide * (sp.halfAsphaltWidth + sp.shoulderWidth + 10.5);
          const absX = sp.pos.x + sp.right.x * bLat;
          const absZ = sp.pos.z + sp.right.z * bLat;
          const terr = getTerrainHeight(absX, absZ, this.tmpTerrain);
          const bbQ = new THREE.Quaternion();
          this.makeRoadAlignedQuat(sp.tangent, this.tmpUp, bbQ);
          bbQ.multiply(new THREE.Quaternion().setFromAxisAngle(this.tmpUp, bSide * -0.25));
          data.billboards.push({
            absPos: new THREE.Vector3(absX, terr.height + 9.2, absZ),
            quat: bbQ,
            scale: new THREE.Vector3(1, 1, 1),
            boardIndex: Math.abs(Math.round(u / 110)) % 4,
          });
          data.signPosts.push({
            absPos: new THREE.Vector3(absX, terr.height + 3.8, absZ),
            quat: bbQ.clone(),
            scale: new THREE.Vector3(4.5, 9.0, 4.5),
          });
        }

        // Illuminated Harbor Gantry Cranes on right (+X) industrial waterfront
        if (Math.round(u) % 180 === 0) {
          const cLat = 56 + h * 18;
          const absX = sp.pos.x + sp.right.x * cLat;
          const absZ = sp.pos.z + sp.right.z * cLat;
          const terr = getTerrainHeight(absX, absZ, this.tmpTerrain);
          const cQ = new THREE.Quaternion().setFromEuler(new THREE.Euler(0, yaw + Math.PI * 0.5, 0));
          data.harborCranes.push({
            absPos: new THREE.Vector3(absX, Math.max(-8, terr.height - 1.0), absZ),
            quat: cQ,
            scale: new THREE.Vector3(1, 1, 1),
          });
        }
      }

      // COASTAL: Wooden Beach Overlooks / Surf Shacks on inland (-X) bluff
      if (biome.coastal > 0.45 && Math.round(u) % 240 === 0) {
        const lat = -(sp.halfAsphaltWidth + sp.shoulderWidth + 11.5 + h * 5.0);
        const absX = sp.pos.x + sp.right.x * lat;
        const absZ = sp.pos.z + sp.right.z * lat;
        const terr = getTerrainHeight(absX, absZ, this.tmpTerrain);
        if (terr.slope < 0.35) {
          const sQ = new THREE.Quaternion().setFromEuler(new THREE.Euler(0, yaw + Math.PI * 0.5, 0));
          data.biomeStructs.push({
            absPos: new THREE.Vector3(absX, terr.height - 0.38, absZ),
            quat: sQ,
            scale: new THREE.Vector3(1, 1, 1),
            kind: 'shack',
          });
        }
      }

      // ALPINE: Timber/Concrete Snowsheds on steep cliff stretches & A-Frame Lodges
      if (biome.alpine > 0.45) {
        if (Math.abs(sp.bankAngleRad) > 0.045 && Math.round(u) % 20 === 0 && h > 0.55) {
          const snQ = new THREE.Quaternion();
          this.makeRoadAlignedQuat(sp.tangent, sp.normal, snQ);
          data.biomeStructs.push({
            absPos: sp.pos.clone(),
            quat: snQ,
            scale: new THREE.Vector3(1, 1, 1),
            kind: 'snowshed',
          });
        } else if (Math.round(u) % 220 === 0) {
          const side = Math.round(u / 220) % 2 === 0 ? 1 : -1;
          const lat = side * (sp.halfAsphaltWidth + sp.shoulderWidth + 16 + h * 10);
          const absX = sp.pos.x + sp.right.x * lat;
          const absZ = sp.pos.z + sp.right.z * lat;
          const terr = getTerrainHeight(absX, absZ, this.tmpTerrain);
          if (terr.slope < 0.42) {
            const lQ = new THREE.Quaternion().setFromEuler(new THREE.Euler(0, yaw + h * 0.4, 0));
            data.biomeStructs.push({
              absPos: new THREE.Vector3(absX, terr.height - 0.42, absZ),
              quat: lQ,
              scale: new THREE.Vector3(1, 1, 1),
              kind: 'lodge',
            });
          }
        }
      }

      // DESERT: Elevated Corrugated Water Tanks & Weathered Sandstone Rock Markers
      if (biome.desert > 0.45) {
        if (Math.round(u) % 260 === 0) {
          const side = Math.round(u / 260) % 2 === 0 ? -1 : 1;
          const lat = side * (sp.halfAsphaltWidth + sp.shoulderWidth + 18 + h * 16);
          const absX = sp.pos.x + sp.right.x * lat;
          const absZ = sp.pos.z + sp.right.z * lat;
          const terr = getTerrainHeight(absX, absZ, this.tmpTerrain);
          if (terr.slope < 0.32) {
            const dQ = new THREE.Quaternion().setFromEuler(new THREE.Euler(0, yaw, 0));
            data.biomeStructs.push({
              absPos: new THREE.Vector3(absX, terr.height - 0.35, absZ),
              quat: dQ,
              scale: new THREE.Vector3(1, 1, 1),
              kind: 'tank',
            });
          }
        }
        if (Math.round(u) % 90 === 0) {
          const rSide = Math.round(u / 90) % 2 === 0 ? -1 : 1;
          const rLat = rSide * (sp.halfAsphaltWidth + sp.shoulderWidth + 4.8 + h * 4.2);
          const absX = sp.pos.x + sp.right.x * rLat;
          const absZ = sp.pos.z + sp.right.z * rLat;
          const terr = getTerrainHeight(absX, absZ, this.tmpTerrain);
          const rQ = new THREE.Quaternion().setFromEuler(new THREE.Euler(0, yaw + h * 3.1, 0));
          const rScale = 0.75 + hash1D(u * 0.41) * 0.7;
          data.biomeStructs.push({
            absPos: new THREE.Vector3(absX, terr.height - 0.15, absZ),
            quat: rQ,
            scale: new THREE.Vector3(rScale, rScale, rScale),
            kind: 'rock_marker',
          });
        }
      }
    }
  }

  private makeRoadAlignedQuat(
    tangent: THREE.Vector3,
    upVec: THREE.Vector3,
    out: THREE.Quaternion
  ): THREE.Quaternion {
    const fwd = tangent.clone().normalize();
    const right = new THREE.Vector3().crossVectors(fwd, upVec);
    if (right.lengthSq() < 1e-6) right.set(1, 0, 0);
    else right.normalize();
    const orthoUp = new THREE.Vector3().crossVectors(right, fwd).normalize();
    this.tmpMat4B.makeBasis(right, orthoUp, fwd.negate());
    return out.setFromRotationMatrix(this.tmpMat4B);
  }

  private populateBlenderGuardrailSegments(
    uStart: number,
    du: number,
    data: PropsChunkData
  ): void {
    const segLen = 4.0;
    const steps = Math.floor(HIGHWAY_CHUNK_LENGTH_M / segLen);
    const tangent = new THREE.Vector3();
    const q = new THREE.Quaternion();
    const sp0 = createEmptyRoadSample();
    const sp1 = createEmptyRoadSample();

    for (const side of [-1, 1] as const) {
      for (let s = 0; s < steps; s++) {
        const u0 = uStart + s * segLen;
        const u1 = u0 + segLen;
        getRoadSampleAtZ(-u0, sp0);
        if (!this.isGuardrailNeededAt(sp0, side)) continue;
        getRoadSampleAtZ(-u1, sp1);
        if (!this.isGuardrailNeededAt(sp1, side)) continue;

        const d0 = side * (sp0.halfAsphaltWidth + (sp0.isBridge ? 0.95 : sp0.shoulderWidth - 0.15));
        const d1 = side * (sp1.halfAsphaltWidth + (sp1.isBridge ? 0.95 : sp1.shoulderWidth - 0.15));
        const p0x = sp0.pos.x + sp0.right.x * d0;
        const p0y = sp0.pos.y + sp0.right.y * d0;
        const p0z = sp0.pos.z + sp0.right.z * d0;
        const p1x = sp1.pos.x + sp1.right.x * d1;
        const p1y = sp1.pos.y + sp1.right.y * d1;
        const p1z = sp1.pos.z + sp1.right.z * d1;

        tangent.set(p1x - p0x, p1y - p0y, p1z - p0z);
        const chordLen = tangent.length();
        if (chordLen < 0.2) continue;
        tangent.divideScalar(chordLen);

        this.makeRoadAlignedQuat(tangent, sp0.normal, q);
        q.multiply(
          new THREE.Quaternion().setFromAxisAngle(
            this.tmpUp,
            side < 0 ? Math.PI * 0.5 : -Math.PI * 0.5
          )
        );

        data.guardrailSegs.push({
          absPos: new THREE.Vector3((p0x + p1x) * 0.5, (p0y + p1y) * 0.5, (p0z + p1z) * 0.5),
          quat: q.clone(),
          scale: new THREE.Vector3(chordLen / segLen, 1, 1),
        });
      }
    }
    void du;
  }

  private populateBlenderJerseyBarriers(
    i0: number,
    i1: number,
    centerD: number,
    out: PlacementRecord[]
  ): void {
    const spStart = this.tmpSamples[i0];
    const spEnd = this.tmpSamples[Math.min(i1, CHUNK_SEGMENTS)];
    const u0 = -spStart.absZ;
    const u1 = -spEnd.absZ;
    const span = Math.abs(u1 - u0);
    const steps = Math.max(1, Math.floor(span / 4.0));
    const dirSign = u1 >= u0 ? 1 : -1;
    const tangent = new THREE.Vector3();
    const q = new THREE.Quaternion();
    const a = createEmptyRoadSample();
    const b = createEmptyRoadSample();

    for (let s = 0; s < steps; s++) {
      const su0 = u0 + dirSign * s * 4.0;
      const su1 = su0 + dirSign * 4.0;
      getRoadSampleAtZ(-su0, a);
      getRoadSampleAtZ(-su1, b);
      const ax = a.pos.x + a.right.x * centerD;
      const ay = a.pos.y + a.right.y * centerD;
      const az = a.pos.z + a.right.z * centerD;
      const bx = b.pos.x + b.right.x * centerD;
      const by = b.pos.y + b.right.y * centerD;
      const bz = b.pos.z + b.right.z * centerD;
      tangent.set(bx - ax, by - ay, bz - az);
      const chordLen = tangent.length();
      if (chordLen < 0.2) continue;
      tangent.divideScalar(chordLen);
      this.makeRoadAlignedQuat(tangent, a.normal, q);
      q.multiply(new THREE.Quaternion().setFromAxisAngle(this.tmpUp, Math.PI * 0.5));
      out.push({
        absPos: new THREE.Vector3((ax + bx) * 0.5, (ay + by) * 0.5, (az + bz) * 0.5),
        quat: q.clone(),
        scale: new THREE.Vector3(chordLen / 4.0, 1, 1),
      });
    }
  }

  private createHighwayPanelTexture(headline: string, subline: string, exitTag: string): THREE.CanvasTexture {
    const canvas = document.createElement('canvas');
    canvas.width = 512;
    canvas.height = 256;
    const ctx = canvas.getContext('2d')!;
    ctx.fillStyle = '#0c5c36';
    ctx.fillRect(0, 0, 512, 256);
    ctx.strokeStyle = '#f8fafc';
    ctx.lineWidth = 10;
    ctx.strokeRect(12, 12, 488, 232);
    ctx.fillStyle = '#eab308';
    ctx.fillRect(28, 26, 170, 44);
    ctx.fillStyle = '#111827';
    ctx.font = 'bold 26px sans-serif';
    ctx.fillText(exitTag, 40, 57);
    ctx.fillStyle = '#f8fafc';
    ctx.font = 'bold 42px sans-serif';
    ctx.fillText(headline, 28, 134);
    ctx.fillStyle = '#e2e8f0';
    ctx.font = '600 28px sans-serif';
    ctx.fillText(subline, 28, 196);
    const tex = new THREE.CanvasTexture(canvas);
    tex.colorSpace = THREE.SRGBColorSpace;
    tex.needsUpdate = true;
    return tex;
  }

  public upgradeWithBlenderAssets(
    registry: import('../../engine/assets/BlenderAssetRegistry').BlenderAssetRegistry
  ): void {
    const applyToInst = (
      im: THREE.InstancedMesh,
      assetName: string,
      opts?: { exclude?: RegExp; offset?: THREE.Vector3 }
    ): boolean => {
      const merged = registry.extractMultiMaterialMerged(assetName, opts?.exclude);
      if (!merged) return false;
      if (opts?.offset) {
        merged.geometry.translate(opts.offset.x, opts.offset.y, opts.offset.z);
        merged.geometry.computeBoundingBox();
        merged.geometry.computeBoundingSphere();
      }
      im.geometry = merged.geometry;
      im.material = merged.materials.length === 1 ? merged.materials[0] : merged.materials;
      this.extraDisposables.push(merged.geometry, ...merged.materials);
      return true;
    };

    const okCobra = applyToInst(this.cobraInst, 'lamp-cobra-highway');
    const okMedian = applyToInst(this.medianGantryInst, 'lamp-median-twin-led');
    if (okCobra || okMedian) this.useBlenderLamps = true;

    const okPole1 = applyToInst(this.woodPoleInst, 'prop-utility-pole');
    const okPole2 = applyToInst(this.woodPoleTransInst, 'prop-utility-pole');
    if (okPole1 && okPole2) this.useBlenderUtilityPoles = true;

    if (applyToInst(this.guardrailInst, 'prop-guardrail-segment')) {
      this.useBlenderGuardrails = true;
    }
    if (applyToInst(this.jerseyBarrierInst, 'prop-jersey-barrier')) {
      this.useBlenderJerseyBarriers = true;
    }
    if (applyToInst(this.chevronInst, 'prop-chevron-sign')) {
      this.useBlenderChevrons = true;
    }
    if (applyToInst(this.tunnelPortalInst, 'landmark-tunnel-portal')) {
      this.useBlenderPortals = true;
    }
    applyToInst(this.desertTankInst, 'landmark-water-tank');
    applyToInst(this.craneInst, 'landmark-port-crane');

    // Overhead Sign Gantry structure + dynamic crisp highway guide board CanvasTextures on Sign_Panel_L & Sign_Panel_R
    if (applyToInst(this.signGantryInst, 'prop-overhead-sign-gantry', { exclude: /Sign_Panel_/ })) {
      const pL = registry.extractPart('prop-overhead-sign-gantry', /Sign_Panel_L/);
      const pR = registry.extractPart('prop-overhead-sign-gantry', /Sign_Panel_R/);
      if (pL && pR) {
        const texL = this.createHighwayPanelTexture('INTERSTATE 80', 'APEX EXPRESSWAY  ↓', 'EXPRESS');
        const texR = this.createHighwayPanelTexture('PACIFIC COAST', 'GOLDEN COVE   2 KM ↗', 'EXIT 42');
        const matL = new THREE.MeshStandardMaterial({ map: texL, roughness: 0.42, metalness: 0.1 });
        const matR = new THREE.MeshStandardMaterial({ map: texR, roughness: 0.42, metalness: 0.1 });
        normalizeMaterialTextureSpaces(matL);
        normalizeMaterialTextureSpaces(matR);
        this.signGantryPanelLInst.geometry = pL.geometry;
        this.signGantryPanelLInst.material = matL;
        this.signGantryPanelRInst.geometry = pR.geometry;
        this.signGantryPanelRInst.material = matR;
        this.extraDisposables.push(pL.geometry, pR.geometry, texL, texR, matL, matR);
        this.useBlenderGantries = true;
      }
    }

    // Tunnel Fan Shroud + Pivot-centered spinning Fan_Blades
    const fanEntry = registry.getEntry('prop-tunnel-fan');
    const fanPivotArr = fanEntry?.anchors?.extra?.fanPivot as [number, number, number] | undefined;
    const pivot = fanPivotArr ? new THREE.Vector3(-fanPivotArr[0], -fanPivotArr[1], -fanPivotArr[2]) : new THREE.Vector3(0, -0.798, 0.22);
    const shroudPart = registry.extractMultiMaterialMerged('prop-tunnel-fan', /Fan_Blades/);
    const rotorPart = registry.extractPart('prop-tunnel-fan', /Fan_Blades/);
    if (shroudPart && rotorPart) {
      shroudPart.geometry.translate(pivot.x, pivot.y, pivot.z);
      shroudPart.geometry.computeBoundingSphere();
      rotorPart.geometry.translate(pivot.x, pivot.y, pivot.z);
      rotorPart.geometry.computeBoundingSphere();
      this.tunnelFanShroudInst.geometry = shroudPart.geometry;
      this.tunnelFanShroudInst.material = shroudPart.materials.length === 1 ? shroudPart.materials[0] : shroudPart.materials;
      this.tunnelFanRotorInst.geometry = rotorPart.geometry;
      this.tunnelFanRotorInst.material = rotorPart.material;
      this.extraDisposables.push(shroudPart.geometry, ...shroudPart.materials, rotorPart.geometry, rotorPart.material);
    }

    // Rebuild already streamed chunks with the new Blender props
    this.reset();
    this.needsRepack = true;
  }

  public dispose(): void {
    this.reset();
    this.container.removeFromParent();

    const instList = [
      this.cobraInst,
      this.medianGantryInst,
      this.woodPoleInst,
      this.woodPoleTransInst,
      this.woodPoleLodInst,
      this.catenaryInst,
      this.bollardInst,
      this.lampLensInst,
      this.lampHaloInst,
      this.groundPoolInst,
      this.reflectorInst,
      this.signInst,
      this.signPostInst,
      this.signGantryInst,
      this.signGantryLodInst,
      this.signGantryPanelLInst,
      this.signGantryPanelRInst,
      this.tunnelFanShroudInst,
      this.tunnelFanRotorInst,
      this.cityTowerInst,
      this.billboardInst,
      this.craneInst,
      this.surfShackInst,
      this.alpineLodgeInst,
      this.desertTankInst,
      this.desertRockInst,
      this.snowshedInst,
      this.guardrailInst,
      this.guardrailLodInst,
      this.jerseyBarrierInst,
      this.jerseyBarrierLodInst,
      this.chevronInst,
      this.tunnelPortalInst,
    ];
    for (const im of instList) {
      im.dispose();
    }
    for (const d of this.extraDisposables) {
      d.dispose();
    }
    this.lampHaloInst.geometry.dispose();
    this.groundPoolInst.geometry.dispose();
    this.signInst.geometry.dispose();
    this.billboardInst.geometry.dispose();

    this.geoLib.dispose();
    this.atlas.dispose();

    this.vertexColorMat.dispose();
    this.concreteMat.dispose();
    this.tunnelTileMat.dispose();
    this.catenaryMat.dispose();
    this.lampLensMat.dispose();
    this.lampHaloMat.dispose();
    this.groundPoolMat.dispose();
    this.reflectorMat.dispose();
    this.signAtlasMat.dispose();
    this.cityTowerMat.dispose();
    this.neonBillboardMat.dispose();
  }
}
