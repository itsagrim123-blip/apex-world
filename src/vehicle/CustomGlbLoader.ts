import * as THREE from 'three';
import { GLTFLoader } from 'three/examples/jsm/loaders/GLTFLoader.js';
import { normalizeMaterialTextureSpaces } from '../core/PerfAndLookSpec';
import { fixPlayerCarMesh } from '../engine/car/CarMeshFixer';

export interface LoadedCustomCar {
  group: THREE.Group;
  name: string;
  dispose: () => void;
}

/**
 * Parses a local .glb/.gltf File via ArrayBuffer (zero external network URLs),
 * normalizes its bounding box to supercar scale (~4.5m length) and grounds it cleanly.
 */
export async function loadCustomGlbCar(file: File): Promise<LoadedCustomCar> {
  const buffer = await file.arrayBuffer();
  const loader = new GLTFLoader();

  const gltf = await new Promise<{ scene: THREE.Group }>((resolve, reject) => {
    loader.parse(
      buffer,
      '',
      (result) => resolve(result),
      (err) => reject(err instanceof Error ? err : new Error('Failed to parse GLB file'))
    );
  });

  const wrapper = new THREE.Group();
  const model = gltf.scene;

  // Measure original bounding box
  const box = new THREE.Box3().setFromObject(model);
  const size = new THREE.Vector3();
  const center = new THREE.Vector3();
  box.getSize(size);
  box.getCenter(center);

  // Align longest horizontal dimension to Z (supercar length ~ 4.45m)
  const needsRotate90 = size.x > size.z * 1.15;
  if (needsRotate90) {
    model.rotation.y = Math.PI / 2;
    model.updateMatrixWorld(true);
    box.setFromObject(model);
    box.getSize(size);
    box.getCenter(center);
  }

  const maxSpan = Math.max(0.01, size.z);
  const targetLength = 4.45;
  const scale = targetLength / maxSpan;
  model.scale.setScalar(scale);

  // Re-center horizontally and rest bottom at y = -0.52 relative to chassisGroup
  model.updateMatrixWorld(true);
  const scaledBox = new THREE.Box3().setFromObject(model);
  const scaledCenter = new THREE.Vector3();
  scaledBox.getCenter(scaledCenter);

  model.position.x -= scaledCenter.x;
  model.position.z -= scaledCenter.z;
  model.position.y -= scaledBox.min.y + 0.42;

  model.traverse((obj) => {
    if ((obj as THREE.Mesh).isMesh) {
      const mesh = obj as THREE.Mesh;
      mesh.castShadow = true;
      mesh.receiveShadow = true;
      const mats = Array.isArray(mesh.material) ? mesh.material : [mesh.material];
      for (const m of mats) {
        if (m) normalizeMaterialTextureSpaces(m);
      }
    }
  });

  wrapper.add(model);
  fixPlayerCarMesh(wrapper, { isCustomGlb: true, disposeReplacedGeometries: true });

  return {
    group: wrapper,
    name: file.name,
    dispose: () => {
      wrapper.traverse((obj) => {
        if ((obj as THREE.Mesh).isMesh) {
          const m = obj as THREE.Mesh;
          m.geometry.dispose();
          if (Array.isArray(m.material)) {
            m.material.forEach((mat) => mat.dispose());
          } else {
            m.material.dispose();
          }
        }
      });
    },
  };
}
