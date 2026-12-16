import * as THREE from 'three';
import { Reflector } from 'three/examples/jsm/objects/Reflector.js';
import type { GraphicsPreset, ShowroomCameraPreset } from '../types/sim';

interface PresetPose {
  azimuth: number;
  polar: number;
  distance: number;
  fov: number;
  target: THREE.Vector3;
}

const DEFAULT_CAR_ANCHOR_Y = 0.386;

const PRESET_POSES: Record<ShowroomCameraPreset, PresetPose> = {
  hero: {
    azimuth: -Math.PI * 0.76,
    polar: 1.32,
    distance: 4.75,
    fov: 38,
    target: new THREE.Vector3(0.08, 0.21, -0.04),
  },
  rear_diffuser: {
    azimuth: 0.44,
    polar: 1.36,
    distance: 3.15,
    fov: 40,
    target: new THREE.Vector3(0, 0.16, 1.36),
  },
  wheel_brake: {
    azimuth: -1.82,
    polar: 1.43,
    distance: 1.62,
    fov: 35,
    target: new THREE.Vector3(-0.78, -0.02, -1.26),
  },
  cockpit: {
    azimuth: 0.42,
    polar: 1.29,
    distance: 0.74,
    fov: 52,
    target: new THREE.Vector3(-0.24, 0.44, -0.44),
  },
};

function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function wrapAngleDelta(target: number, current: number): number {
  let delta = (target - current) % (Math.PI * 2);
  if (delta > Math.PI) delta -= Math.PI * 2;
  if (delta < -Math.PI) delta += Math.PI * 2;
  return delta;
}

/**
 * Generates seamless procedural brushed-concrete albedo, roughness, and normal maps
 * plus a soft oval car contact-shadow decal texture (zero external asset URLs).
 */
function createStudioConcreteTextures(maxAnisotropy: number): {
  concreteAlbedo: THREE.CanvasTexture;
  concreteRoughness: THREE.CanvasTexture;
  concreteNormal: THREE.CanvasTexture;
  contactShadow: THREE.CanvasTexture;
  wallGrain: THREE.CanvasTexture;
} {
  const rand = mulberry32(90210);
  const size = 512;

  const albCanvas = document.createElement('canvas');
  albCanvas.width = size;
  albCanvas.height = size;
  const albCtx = albCanvas.getContext('2d')!;
  const albImg = albCtx.createImageData(size, size);

  const roughCanvas = document.createElement('canvas');
  roughCanvas.width = size;
  roughCanvas.height = size;
  const roughCtx = roughCanvas.getContext('2d')!;
  const roughImg = roughCtx.createImageData(size, size);

  const normCanvas = document.createElement('canvas');
  normCanvas.width = size;
  normCanvas.height = size;
  const normCtx = normCanvas.getContext('2d')!;
  const normImg = normCtx.createImageData(size, size);

  const heightBuf = new Float32Array(size * size);

  for (let y = 0; y < size; y++) {
    const v = (y / size) * Math.PI * 2;
    for (let x = 0; x < size; x++) {
      const u = (x / size) * Math.PI * 2;
      const idx = y * size + x;
      const p = idx * 4;

      // Seamless multi-frequency concrete trowel mottling + fine mineral speckle
      const cloud =
        0.5 +
        0.24 * Math.sin(u * 2 + Math.cos(v * 2) * 0.8) +
        0.16 * Math.cos(v * 3 - Math.sin(u * 3) * 0.7) +
        0.10 * Math.sin(u * 7 + v * 5);
      const grain = (rand() - 0.5) * 0.14;
      const val = THREE.MathUtils.clamp(cloud + grain, 0, 1);
      heightBuf[idx] = val;

      const base = Math.round(178 + val * 62);
      albImg.data[p] = base;
      albImg.data[p + 1] = Math.min(255, Math.round(base * 1.02));
      albImg.data[p + 2] = Math.min(255, Math.round(base * 1.06));
      albImg.data[p + 3] = 255;

      const roughByte = Math.round(THREE.MathUtils.clamp(0.24 + (1 - val) * 0.34, 0.14, 0.72) * 255);
      roughImg.data[p] = roughByte;
      roughImg.data[p + 1] = roughByte;
      roughImg.data[p + 2] = roughByte;
      roughImg.data[p + 3] = 255;
    }
  }

  for (let y = 0; y < size; y++) {
    const ym = (y - 1 + size) % size;
    const yp = (y + 1) % size;
    for (let x = 0; x < size; x++) {
      const xm = (x - 1 + size) % size;
      const xp = (x + 1) % size;
      const dx = (heightBuf[y * size + xm] - heightBuf[y * size + xp]) * 1.4;
      const dy = (heightBuf[ym * size + x] - heightBuf[yp * size + x]) * 1.4;
      const invLen = 1 / Math.sqrt(dx * dx + dy * dy + 1);
      const p = (y * size + x) * 4;
      normImg.data[p] = Math.round((dx * invLen * 0.5 + 0.5) * 255);
      normImg.data[p + 1] = Math.round((dy * invLen * 0.5 + 0.5) * 255);
      normImg.data[p + 2] = Math.round((invLen * 0.5 + 0.5) * 255);
      normImg.data[p + 3] = 255;
    }
  }

  albCtx.putImageData(albImg, 0, 0);
  roughCtx.putImageData(roughImg, 0, 0);
  normCtx.putImageData(normImg, 0, 0);

  const configure = (canvas: HTMLCanvasElement, isColor: boolean, rx: number, ry: number) => {
    const tex = new THREE.CanvasTexture(canvas);
    tex.wrapS = THREE.RepeatWrapping;
    tex.wrapT = THREE.RepeatWrapping;
    tex.repeat.set(rx, ry);
    tex.anisotropy = maxAnisotropy;
    tex.colorSpace = isColor ? THREE.SRGBColorSpace : THREE.NoColorSpace;
    tex.needsUpdate = true;
    return tex;
  };

  // Soft studio car contact shadow
  const shSize = 256;
  const shCanvas = document.createElement('canvas');
  shCanvas.width = shSize;
  shCanvas.height = shSize;
  const shCtx = shCanvas.getContext('2d')!;
  const shImg = shCtx.createImageData(shSize, shSize);
  for (let y = 0; y < shSize; y++) {
    const ny = (y / (shSize - 1)) * 2 - 1;
    for (let x = 0; x < shSize; x++) {
      const nx = (x / (shSize - 1)) * 2 - 1;
      // Rounded-rectangle supercar footprint distance field
      const ax = Math.max(0, Math.abs(nx) - 0.34) / 0.62;
      const ay = Math.max(0, Math.abs(ny) - 0.44) / 0.52;
      const d = Math.hypot(ax, ay);
      const alpha = Math.pow(THREE.MathUtils.clamp(1 - d, 0, 1), 1.9);
      const p = (y * shSize + x) * 4;
      shImg.data[p] = 2;
      shImg.data[p + 1] = 3;
      shImg.data[p + 2] = 6;
      shImg.data[p + 3] = Math.round(alpha * 215);
    }
  }
  shCtx.putImageData(shImg, 0, 0);
  const contactShadow = new THREE.CanvasTexture(shCanvas);
  contactShadow.colorSpace = THREE.SRGBColorSpace;
  contactShadow.wrapS = THREE.ClampToEdgeWrapping;
  contactShadow.wrapT = THREE.ClampToEdgeWrapping;
  contactShadow.needsUpdate = true;

  // Matte cyclorama anti-banding micro-grain texture
  const wgSize = 256;
  const wgCanvas = document.createElement('canvas');
  wgCanvas.width = wgSize;
  wgCanvas.height = wgSize;
  const wgCtx = wgCanvas.getContext('2d')!;
  const wgImg = wgCtx.createImageData(wgSize, wgSize);
  for (let i = 0; i < wgSize * wgSize; i++) {
    const g = Math.round(212 + rand() * 36);
    const p = i * 4;
    wgImg.data[p] = g;
    wgImg.data[p + 1] = Math.min(255, Math.round(g * 1.02));
    wgImg.data[p + 2] = Math.min(255, Math.round(g * 1.05));
    wgImg.data[p + 3] = 255;
  }
  wgCtx.putImageData(wgImg, 0, 0);
  const wallGrain = configure(wgCanvas, true, 12, 4);

  return {
    concreteAlbedo: configure(albCanvas, true, 6, 6),
    concreteRoughness: configure(roughCanvas, false, 6, 6),
    concreteNormal: configure(normCanvas, false, 6, 6),
    contactShadow,
    wallGrain,
  };
}

/**
 * Creates a seamless 360-degree architectural infinity cyclorama cove with inward-facing normals.
 */
function createCycloramaCoveGeometry(
  outerRadius: number,
  coveRadius: number,
  wallHeight: number,
  radialSegs = 64,
  coveSegs = 12
): THREE.BufferGeometry {
  const profile: Array<{ r: number; y: number }> = [];
  const innerFloorR = outerRadius - coveRadius;

  // Floor fillet transition curving smoothly from horizontal floor into vertical wall
  for (let i = 0; i <= coveSegs; i++) {
    const t = i / coveSegs;
    const angle = -Math.PI / 2 + t * (Math.PI / 2);
    const r = innerFloorR + Math.cos(angle) * coveRadius;
    const y = coveRadius + Math.sin(angle) * coveRadius;
    profile.push({ r, y });
  }
  profile.push({ r: outerRadius, y: wallHeight });
  profile.push({ r: outerRadius - 2.6, y: wallHeight + 0.6 });

  const positions: number[] = [];
  const uvs: number[] = [];
  const indices: number[] = [];

  for (let p = 0; p < profile.length; p++) {
    const v = p / (profile.length - 1);
    const { r, y } = profile[p];
    for (let s = 0; s <= radialSegs; s++) {
      const u = s / radialSegs;
      const theta = u * Math.PI * 2;
      positions.push(Math.cos(theta) * r, y, Math.sin(theta) * r);
      uvs.push(u, v);
    }
  }

  const stride = radialSegs + 1;
  for (let p = 0; p < profile.length - 1; p++) {
    for (let s = 0; s < radialSegs; s++) {
      const a = p * stride + s;
      const b = a + stride;
      const c = b + 1;
      const d = a + 1;
      // Inward-facing winding
      indices.push(a, d, b);
      indices.push(b, d, c);
    }
  }

  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
  geo.setAttribute('uv', new THREE.Float32BufferAttribute(uvs, 2));
  geo.setIndex(indices);
  geo.computeVertexNormals();
  return geo;
}

/**
 * Isolated photorealistic architectural automotive photo studio for the 3D Garage Showroom.
 */
export class ShowroomStudio {
  public static readonly STUDIO_EXPOSURE = 0.88;

  public readonly scene: THREE.Scene;
  public readonly camera: THREE.PerspectiveCamera;
  public readonly carOrigin = new THREE.Vector3(0, DEFAULT_CAR_ANCHOR_Y, 0);

  private readonly pmrem: THREE.PMREMGenerator;
  private readonly iblScene: THREE.Scene;
  private envRenderTarget: THREE.WebGLRenderTarget | null = null;
  private reflector: Reflector;
  private keyLight: THREE.DirectionalLight;

  private readonly ownedGeos: THREE.BufferGeometry[] = [];
  private readonly ownedMats: THREE.Material[] = [];
  private readonly ownedTexs: THREE.Texture[] = [];

  private activePreset: ShowroomCameraPreset = 'hero';
  private carCenterY = DEFAULT_CAR_ANCHOR_Y;

  private currentAzimuth = PRESET_POSES.hero.azimuth;
  private targetAzimuth = PRESET_POSES.hero.azimuth;
  private currentPolar = PRESET_POSES.hero.polar;
  private targetPolar = PRESET_POSES.hero.polar;
  private currentDistance = PRESET_POSES.hero.distance;
  private targetDistance = PRESET_POSES.hero.distance;
  private currentFov = PRESET_POSES.hero.fov;
  private targetFov = PRESET_POSES.hero.fov;
  private readonly currentTargetOffset = PRESET_POSES.hero.target.clone();
  private readonly targetTargetOffset = PRESET_POSES.hero.target.clone();

  private attachedCanvas: HTMLCanvasElement | null = null;
  private isDragging = false;
  private activePointerId: number | null = null;
  private lastPointerX = 0;
  private lastPointerY = 0;
  private disposed = false;

  private readonly onPointerDown: (e: PointerEvent) => void;
  private readonly onPointerMove: (e: PointerEvent) => void;
  private readonly onPointerUp: (e: PointerEvent) => void;
  private readonly onWheel: (e: WheelEvent) => void;

  constructor(
    private readonly renderer: THREE.WebGLRenderer,
    aspect = window.innerWidth / Math.max(1, window.innerHeight)
  ) {
    this.scene = new THREE.Scene();
    this.scene.background = new THREE.Color('#090b10');
    this.scene.fog = new THREE.FogExp2('#090b10', 0.022);

    this.camera = new THREE.PerspectiveCamera(this.currentFov, aspect, 0.1, 80);

    const trackGeo = <T extends THREE.BufferGeometry>(g: T): T => {
      this.ownedGeos.push(g);
      return g;
    };
    const trackMat = <T extends THREE.Material>(m: T): T => {
      this.ownedMats.push(m);
      return m;
    };
    const trackTex = <T extends THREE.Texture>(t: T): T => {
      this.ownedTexs.push(t);
      return t;
    };

    const maxAniso = Math.min(8, this.renderer.capabilities.getMaxAnisotropy());
    const tex = createStudioConcreteTextures(maxAniso);
    trackTex(tex.concreteAlbedo);
    trackTex(tex.concreteRoughness);
    trackTex(tex.concreteNormal);
    trackTex(tex.contactShadow);
    trackTex(tex.wallGrain);

    // 1. Procedural PMREM Studio Softbox IBL Environment
    this.pmrem = new THREE.PMREMGenerator(this.renderer);
    this.pmrem.compileEquirectangularShader();
    this.iblScene = this.buildStudioIblScene(trackGeo, trackMat);
    this.envRenderTarget = this.pmrem.fromScene(this.iblScene, 0.024);
    this.scene.environment = this.envRenderTarget.texture;
    this.scene.environmentIntensity = 1.15;

    // 2. Reflective Polished Concrete Floor (Reflector + semi-transparent brushed concrete clearcoat)
    const dpr = Math.min(window.devicePixelRatio || 1, 1.5);
    const reflW = Math.min(1024, Math.max(512, Math.round(window.innerWidth * dpr * 0.7)));
    const reflH = Math.min(1024, Math.max(512, Math.round(window.innerHeight * dpr * 0.7)));
    const floorGeo = trackGeo(new THREE.CircleGeometry(13.4, 64));

    this.reflector = new Reflector(floorGeo, {
      color: 0x4b5362,
      textureWidth: reflW,
      textureHeight: reflH,
      clipBias: 0.003,
      multisample: 2,
    });
    this.reflector.rotation.x = -Math.PI / 2;
    this.reflector.position.y = 0;
    this.scene.add(this.reflector);

    const concreteOverlayMat = trackMat(
      new THREE.MeshPhysicalMaterial({
        map: tex.concreteAlbedo,
        roughnessMap: tex.concreteRoughness,
        normalMap: tex.concreteNormal,
        normalScale: new THREE.Vector2(0.16, 0.16),
        color: 0x1e222c,
        roughness: 0.34,
        metalness: 0.08,
        clearcoat: 0.58,
        clearcoatRoughness: 0.26,
        transparent: true,
        opacity: 0.72,
        depthWrite: false,
      })
    );
    const concreteOverlay = new THREE.Mesh(floorGeo, concreteOverlayMat);
    concreteOverlay.rotation.x = -Math.PI / 2;
    concreteOverlay.position.y = 0.0018;
    concreteOverlay.receiveShadow = true;
    this.scene.add(concreteOverlay);

    // Subtle grounded contact shadow & brushed titanium turntable inlay rings
    const contactPlane = new THREE.Mesh(
      trackGeo(new THREE.PlaneGeometry(2.65, 4.95)),
      trackMat(
        new THREE.MeshBasicMaterial({
          map: tex.contactShadow,
          transparent: true,
          opacity: 0.78,
          depthWrite: false,
        })
      )
    );
    contactPlane.rotation.x = -Math.PI / 2;
    contactPlane.position.y = 0.0024;
    this.scene.add(contactPlane);

    const inlayMat = trackMat(
      new THREE.MeshStandardMaterial({
        color: 0x2c3340,
        metalness: 0.82,
        roughness: 0.34,
      })
    );
    const innerRing = new THREE.Mesh(trackGeo(new THREE.RingGeometry(2.86, 2.91, 80)), inlayMat);
    innerRing.rotation.x = -Math.PI / 2;
    innerRing.position.y = 0.0028;
    const outerRing = new THREE.Mesh(trackGeo(new THREE.RingGeometry(3.48, 3.505, 80)), inlayMat);
    outerRing.rotation.x = -Math.PI / 2;
    outerRing.position.y = 0.0028;
    this.scene.add(innerRing, outerRing);

    // 3. Matte Charcoal Curved Cyclorama Walls & Architectural Concrete Beams
    const cycloramaMat = trackMat(
      new THREE.MeshStandardMaterial({
        map: tex.wallGrain,
        color: 0x1c202a,
        roughness: 0.9,
        metalness: 0.05,
      })
    );
    const cycloramaGeo = trackGeo(createCycloramaCoveGeometry(14.8, 2.7, 8.8, 64, 12));
    const cycloramaMesh = new THREE.Mesh(cycloramaGeo, cycloramaMat);
    cycloramaMesh.receiveShadow = true;
    this.scene.add(cycloramaMesh);

    const beamMat = trackMat(
      new THREE.MeshStandardMaterial({
        map: tex.concreteAlbedo,
        roughnessMap: tex.concreteRoughness,
        color: 0x282e3b,
        roughness: 0.78,
        metalness: 0.14,
      })
    );
    const pillarGeo = trackGeo(new THREE.BoxGeometry(0.46, 8.8, 0.58));
    const pillarTrimGeo = trackGeo(new THREE.BoxGeometry(0.06, 8.4, 0.04));
    const trimMat = trackMat(
      new THREE.MeshStandardMaterial({ color: 0x333c4d, metalness: 0.75, roughness: 0.28 })
    );

    const pillarCount = 12;
    for (let i = 0; i < pillarCount; i++) {
      const a = (i / pillarCount) * Math.PI * 2 + Math.PI / 12;
      const r = 13.75;
      const pillarGroup = new THREE.Group();
      pillarGroup.position.set(Math.cos(a) * r, 4.4, Math.sin(a) * r);
      pillarGroup.rotation.y = -a + Math.PI / 2;

      const pillar = new THREE.Mesh(pillarGeo, beamMat);
      const trim = new THREE.Mesh(pillarTrimGeo, trimMat);
      trim.position.set(0, 0, 0.29);
      pillarGroup.add(pillar, trim);
      this.scene.add(pillarGroup);
    }

    // Architectural concrete ceiling girder frame & soffit ring (elevated well clear of Hero 3/4 view)
    const ceilingSoffit = new THREE.Mesh(
      trackGeo(new THREE.RingGeometry(8.2, 15.0, 48)),
      trackMat(new THREE.MeshStandardMaterial({ color: 0x0d1016, roughness: 0.9, metalness: 0.08, side: THREE.DoubleSide }))
    );
    ceilingSoffit.rotation.x = Math.PI / 2;
    ceilingSoffit.position.y = 7.4;
    this.scene.add(ceilingSoffit);

    const longGirderGeo = trackGeo(new THREE.BoxGeometry(0.36, 0.48, 24.0));
    const crossGirderGeo = trackGeo(new THREE.BoxGeometry(24.0, 0.48, 0.36));
    for (const gx of [-7.2, 7.2]) {
      const g = new THREE.Mesh(longGirderGeo, beamMat);
      g.position.set(gx, 7.0, 0);
      this.scene.add(g);
    }
    for (const gz of [-7.2, 0, 7.2]) {
      const g = new THREE.Mesh(crossGirderGeo, beamMat);
      g.position.set(0, 7.2, gz);
      this.scene.add(g);
    }

    // 4. Overhead Suspended Softbox Light Strips & Side Accent Light Bars
    // Emissive color tuned just below PostProcessing Bloom threshold (1.18) to stay razor-sharp
    const softboxFaceMat = trackMat(
      new THREE.MeshBasicMaterial({
        color: new THREE.Color(1.04, 1.07, 1.12),
        toneMapped: false,
      })
    );
    const housingMat = trackMat(
      new THREE.MeshStandardMaterial({ color: 0x0f1218, metalness: 0.65, roughness: 0.42 })
    );

    const softboxHousingGeo = trackGeo(new THREE.BoxGeometry(0.66, 0.11, 6.8));
    const softboxDiffuserGeo = trackGeo(new THREE.PlaneGeometry(0.58, 6.66));
    const hangerRodGeo = trackGeo(new THREE.CylinderGeometry(0.014, 0.014, 1.65, 8));

    const overheadStrips: Array<{ x: number; y: number; tiltZ: number }> = [
      { x: -1.75, y: 4.18, tiltZ: -0.26 },
      { x: 0, y: 4.35, tiltZ: 0 },
      { x: 1.75, y: 4.18, tiltZ: 0.26 },
    ];
    for (const strip of overheadStrips) {
      const rig = new THREE.Group();
      rig.position.set(strip.x, strip.y, 0);
      rig.rotation.z = strip.tiltZ;

      const box = new THREE.Mesh(softboxHousingGeo, housingMat);
      const face = new THREE.Mesh(softboxDiffuserGeo, softboxFaceMat);
      face.rotation.x = Math.PI / 2;
      face.position.y = -0.058;
      rig.add(box, face);

      for (const rz of [-2.4, 2.4]) {
        const rod = new THREE.Mesh(hangerRodGeo, trimMat);
        rod.position.set(0, 0.85, rz);
        rig.add(rod);
      }
      this.scene.add(rig);
    }

    // Side architectural light blades (give crisp horizontal body-crease highlights)
    const sideBarBoxGeo = trackGeo(new THREE.BoxGeometry(0.10, 0.28, 5.4));
    const sideBarFaceGeo = trackGeo(new THREE.PlaneGeometry(0.22, 5.26));
    for (const side of [-1, 1]) {
      const sideBar = new THREE.Group();
      sideBar.position.set(side * 5.6, 1.45, 0);
      sideBar.rotation.z = side * 0.22;

      const box = new THREE.Mesh(sideBarBoxGeo, housingMat);
      const face = new THREE.Mesh(sideBarFaceGeo, softboxFaceMat);
      face.rotation.y = side > 0 ? -Math.PI / 2 : Math.PI / 2;
      face.position.x = -side * 0.054;
      sideBar.add(box, face);
      this.scene.add(sideBar);
    }

    // 5. Studio Direct Lighting (Key, Rim, Fill & Wheel Well Accent)
    const hemiLight = new THREE.HemisphereLight(0xdbeafe, 0x161b24, 0.65);
    this.scene.add(hemiLight);

    this.keyLight = new THREE.DirectionalLight(0xf8fafc, 2.35);
    this.keyLight.position.set(5.2, 8.2, -4.6);
    this.keyLight.castShadow = true;
    this.keyLight.shadow.mapSize.set(2048, 2048);
    this.keyLight.shadow.camera.near = 1.0;
    this.keyLight.shadow.camera.far = 24.0;
    this.keyLight.shadow.camera.left = -4.6;
    this.keyLight.shadow.camera.right = 4.6;
    this.keyLight.shadow.camera.top = 4.6;
    this.keyLight.shadow.camera.bottom = -4.6;
    this.keyLight.shadow.bias = -0.00025;
    this.keyLight.shadow.normalBias = 0.02;
    this.keyLight.shadow.radius = 2.5;
    this.scene.add(this.keyLight, this.keyLight.target);

    const coolRimLight = new THREE.DirectionalLight(0x93c5fd, 1.45);
    coolRimLight.position.set(-5.8, 3.8, 6.4);
    this.scene.add(coolRimLight);

    const frontFillSpot = new THREE.SpotLight(0xfff4e6, 16, 18, Math.PI / 3.2, 0.72, 1.35);
    frontFillSpot.position.set(-3.8, 2.2, -5.6);
    this.scene.add(frontFillSpot, frontFillSpot.target);

    const rearFillSpot = new THREE.SpotLight(0xcbd5e1, 13, 18, Math.PI / 3.0, 0.75, 1.35);
    rearFillSpot.position.set(4.1, 2.0, 5.4);
    this.scene.add(rearFillSpot, rearFillSpot.target);

    // Interior cockpit subtle reading fill so dash & carbon tunnel read crisply in cockpit preset
    const cockpitFill = new THREE.PointLight(0xe2e8f0, 0.75, 3.2, 1.8);
    cockpitFill.position.set(0, 1.45, -0.2);
    this.scene.add(cockpitFill);

    // 6. Pointer & Wheel Event Handlers
    this.onPointerDown = (e: PointerEvent) => {
      if (e.button !== 0 || !this.attachedCanvas) return;
      this.isDragging = true;
      this.activePointerId = e.pointerId;
      this.lastPointerX = e.clientX;
      this.lastPointerY = e.clientY;
      try {
        this.attachedCanvas.setPointerCapture(e.pointerId);
      } catch {
        // Ignore if pointer capture is unavailable
      }
    };

    this.onPointerMove = (e: PointerEvent) => {
      if (!this.isDragging || (this.activePointerId !== null && e.pointerId !== this.activePointerId)) {
        return;
      }
      const dx = e.clientX - this.lastPointerX;
      const dy = e.clientY - this.lastPointerY;
      this.lastPointerX = e.clientX;
      this.lastPointerY = e.clientY;

      this.targetAzimuth -= dx * 0.0068;
      this.targetPolar = THREE.MathUtils.clamp(this.targetPolar - dy * 0.0056, 0.24, Math.PI * 0.482);
    };

    this.onPointerUp = (e: PointerEvent) => {
      if (this.activePointerId !== null && e.pointerId !== this.activePointerId) return;
      this.isDragging = false;
      if (this.attachedCanvas && this.activePointerId !== null) {
        try {
          this.attachedCanvas.releasePointerCapture(this.activePointerId);
        } catch {
          // Ignore if already released
        }
      }
      this.activePointerId = null;
    };

    this.onWheel = (e: WheelEvent) => {
      e.preventDefault();
      const factor = 1 + THREE.MathUtils.clamp(e.deltaY, -240, 240) * 0.0011;
      this.targetDistance = THREE.MathUtils.clamp(this.targetDistance * factor, 0.58, 8.6);
    };

    this.applyCameraImmediate();
  }

  private buildStudioIblScene(
    trackGeo: <T extends THREE.BufferGeometry>(g: T) => T,
    trackMat: <T extends THREE.Material>(m: T) => T
  ): THREE.Scene {
    const ibl = new THREE.Scene();

    const domeMat = trackMat(
      new THREE.MeshBasicMaterial({ color: 0x05070c, side: THREE.BackSide })
    );
    ibl.add(new THREE.Mesh(trackGeo(new THREE.SphereGeometry(38, 24, 16)), domeMat));

    const floorBounce = new THREE.Mesh(
      trackGeo(new THREE.CircleGeometry(30, 32)),
      trackMat(new THREE.MeshBasicMaterial({ color: 0x151922 }))
    );
    floorBounce.rotation.x = -Math.PI / 2;
    floorBounce.position.y = -2.2;
    ibl.add(floorBounce);

    const overheadBandMat = trackMat(
      new THREE.MeshBasicMaterial({ color: new THREE.Color(4.4, 4.5, 4.9), toneMapped: false })
    );
    const sideBandMat = trackMat(
      new THREE.MeshBasicMaterial({ color: new THREE.Color(2.9, 3.1, 3.6), toneMapped: false })
    );
    const warmAccentMat = trackMat(
      new THREE.MeshBasicMaterial({ color: new THREE.Color(2.5, 2.2, 1.9), toneMapped: false })
    );

    const bandGeo = trackGeo(new THREE.PlaneGeometry(2.1, 22.0));
    for (const bx of [-5.2, 0, 5.2]) {
      const p = new THREE.Mesh(bandGeo, overheadBandMat);
      p.position.set(bx, 13.5, 0);
      p.rotation.x = Math.PI / 2;
      p.rotation.y = bx === 0 ? 0 : bx < 0 ? 0.32 : -0.32;
      ibl.add(p);
    }

    const sideBandGeo = trackGeo(new THREE.PlaneGeometry(18.0, 2.4));
    for (const sx of [-13.5, 13.5]) {
      const p = new THREE.Mesh(sideBandGeo, sideBandMat);
      p.position.set(sx, 3.6, 0);
      p.rotation.y = sx > 0 ? -Math.PI / 2 : Math.PI / 2;
      ibl.add(p);
    }

    const endRimGeo = trackGeo(new THREE.PlaneGeometry(14.0, 1.8));
    const frontCard = new THREE.Mesh(endRimGeo, sideBandMat);
    frontCard.position.set(0, 4.2, -14.5);
    ibl.add(frontCard);

    const rearCard = new THREE.Mesh(endRimGeo, warmAccentMat);
    rearCard.position.set(0, 3.8, 14.5);
    rearCard.rotation.y = Math.PI;
    ibl.add(rearCard);

    return ibl;
  }

  public setAspect(aspect: number): void {
    this.camera.aspect = Math.max(0.1, aspect);
    this.camera.updateProjectionMatrix();
  }

  public applyQuality(preset: GraphicsPreset): void {
    const mapSize = preset === 'ultra' ? 2048 : preset === 'high' ? 2048 : 1024;
    if (this.keyLight.shadow.mapSize.x !== mapSize) {
      this.keyLight.shadow.mapSize.set(mapSize, mapSize);
      this.keyLight.shadow.map?.dispose();
      this.keyLight.shadow.map = null;
    }
  }

  public attachCanvasListeners(canvas: HTMLCanvasElement): void {
    if (this.disposed) return;
    if (this.attachedCanvas === canvas) return;
    this.detachCanvasListeners();

    this.attachedCanvas = canvas;
    canvas.addEventListener('pointerdown', this.onPointerDown);
    canvas.addEventListener('pointermove', this.onPointerMove);
    canvas.addEventListener('pointerup', this.onPointerUp);
    canvas.addEventListener('pointercancel', this.onPointerUp);
    canvas.addEventListener('wheel', this.onWheel, { passive: false });
  }

  public detachCanvasListeners(): void {
    if (!this.attachedCanvas) return;
    this.attachedCanvas.removeEventListener('pointerdown', this.onPointerDown);
    this.attachedCanvas.removeEventListener('pointermove', this.onPointerMove);
    this.attachedCanvas.removeEventListener('pointerup', this.onPointerUp);
    this.attachedCanvas.removeEventListener('pointercancel', this.onPointerUp);
    this.attachedCanvas.removeEventListener('wheel', this.onWheel);
    this.attachedCanvas = null;
    this.isDragging = false;
    this.activePointerId = null;
  }

  public setPreset(preset: ShowroomCameraPreset): void {
    this.activePreset = preset;
    const pose = PRESET_POSES[preset];
    // Adjust targetAzimuth by shortest wrapped delta so smooth slerp never spins 300+ degrees
    this.targetAzimuth = this.currentAzimuth + wrapAngleDelta(pose.azimuth, this.currentAzimuth);
    this.targetPolar = pose.polar;
    this.targetDistance = pose.distance;
    this.targetFov = pose.fov;
    this.targetTargetOffset.copy(pose.target);
  }

  public getPreset(): ShowroomCameraPreset {
    return this.activePreset;
  }

  public applyStudioExposure(): void {
    if (this.disposed) return;
    this.renderer.toneMappingExposure = ShowroomStudio.STUDIO_EXPOSURE;
  }

  public update(dt: number, carCenterY?: number): void {
    if (this.disposed) return;
    this.renderer.toneMappingExposure = ShowroomStudio.STUDIO_EXPOSURE;
    if (carCenterY !== undefined && Number.isFinite(carCenterY)) {
      this.carCenterY = carCenterY;
    }

    const alpha = 1 - Math.exp(-9.5 * Math.min(0.05, Math.max(0.001, dt)));
    this.currentAzimuth += (this.targetAzimuth - this.currentAzimuth) * alpha;
    this.currentPolar += (this.targetPolar - this.currentPolar) * alpha;
    this.currentDistance += (this.targetDistance - this.currentDistance) * alpha;
    this.currentTargetOffset.lerp(this.targetTargetOffset, alpha);

    const prevFov = this.currentFov;
    this.currentFov += (this.targetFov - this.currentFov) * alpha;
    if (Math.abs(this.currentFov - prevFov) > 0.01) {
      this.camera.fov = this.currentFov;
      this.camera.updateProjectionMatrix();
    }

    this.applyCameraImmediate();
  }

  private applyCameraImmediate(): void {
    const lookX = this.currentTargetOffset.x;
    const lookY = this.carCenterY + this.currentTargetOffset.y;
    const lookZ = this.currentTargetOffset.z;

    const sinP = Math.sin(this.currentPolar);
    const cosP = Math.cos(this.currentPolar);
    const sinA = Math.sin(this.currentAzimuth);
    const cosA = Math.cos(this.currentAzimuth);

    const camX = lookX + this.currentDistance * sinP * sinA;
    const camY = Math.max(0.14, lookY + this.currentDistance * cosP);
    const camZ = lookZ + this.currentDistance * sinP * cosA;

    this.camera.position.set(camX, camY, camZ);
    this.camera.lookAt(lookX, lookY, lookZ);
    this.camera.updateMatrixWorld();
  }

  public dispose(): void {
    if (this.disposed) return;
    this.disposed = true;
    this.detachCanvasListeners();

    this.scene.environment = null;
    if (this.envRenderTarget) {
      this.envRenderTarget.dispose();
      this.envRenderTarget = null;
    }
    this.pmrem.dispose();

    this.reflector.getRenderTarget().dispose();
    this.reflector.dispose();

    for (const g of this.ownedGeos) g.dispose();
    for (const m of this.ownedMats) m.dispose();
    for (const t of this.ownedTexs) t.dispose();

    this.ownedGeos.length = 0;
    this.ownedMats.length = 0;
    this.ownedTexs.length = 0;
  }
}
