import * as THREE from 'three';

export interface GeometryPart {
  geo: THREE.BufferGeometry;
  matrix?: THREE.Matrix4;
  color?: THREE.ColorRepresentation;
}

const tmpPos = new THREE.Vector3();
const tmpNorm = new THREE.Vector3();
const tmpCol = new THREE.Color();
const tmpNormalMat = new THREE.Matrix3();

/**
 * Applies a uniform vertex color attribute to a BufferGeometry in place.
 */
export function paintGeometryVertexColor(
  geo: THREE.BufferGeometry,
  color: THREE.ColorRepresentation
): THREE.BufferGeometry {
  const posAttr = geo.getAttribute('position');
  if (!posAttr) return geo;
  tmpCol.set(color);
  const count = posAttr.count;
  const colors = new Float32Array(count * 3);
  for (let i = 0; i < count; i++) {
    colors[i * 3] = tmpCol.r;
    colors[i * 3 + 1] = tmpCol.g;
    colors[i * 3 + 2] = tmpCol.b;
  }
  geo.setAttribute('color', new THREE.BufferAttribute(colors, 3));
  return geo;
}

/**
 * Applies a vertical gradient vertex color attribute based on local Y in [minY, maxY].
 */
export function paintGeometryVerticalGradient(
  geo: THREE.BufferGeometry,
  bottomColor: THREE.ColorRepresentation,
  topColor: THREE.ColorRepresentation,
  minY: number,
  maxY: number
): THREE.BufferGeometry {
  const posAttr = geo.getAttribute('position');
  if (!posAttr) return geo;
  const c0 = new THREE.Color(bottomColor);
  const c1 = new THREE.Color(topColor);
  const cOut = new THREE.Color();
  const count = posAttr.count;
  const colors = new Float32Array(count * 3);
  const span = Math.max(1e-4, maxY - minY);

  for (let i = 0; i < count; i++) {
    const t = THREE.MathUtils.clamp((posAttr.getY(i) - minY) / span, 0, 1);
    cOut.copy(c0).lerp(c1, t);
    colors[i * 3] = cOut.r;
    colors[i * 3 + 1] = cOut.g;
    colors[i * 3 + 2] = cOut.b;
  }
  geo.setAttribute('color', new THREE.BufferAttribute(colors, 3));
  return geo;
}

/**
 * Merges multiple BufferGeometries (with optional transform matrices & per-part tint)
 * into a single indexed BufferGeometry carrying `position`, `normal`, `uv`, and `color`.
 */
export function mergeGeometryParts(parts: ReadonlyArray<GeometryPart>): THREE.BufferGeometry {
  if (parts.length === 0) {
    const empty = new THREE.BufferGeometry();
    empty.setAttribute('position', new THREE.Float32BufferAttribute([], 3));
    empty.setAttribute('normal', new THREE.Float32BufferAttribute([], 3));
    empty.setAttribute('uv', new THREE.Float32BufferAttribute([], 2));
    empty.setAttribute('color', new THREE.Float32BufferAttribute([], 3));
    empty.setIndex([]);
    return empty;
  }

  let totalVerts = 0;
  let totalIndices = 0;

  for (let i = 0; i < parts.length; i++) {
    const geo = parts[i].geo;
    const pos = geo.getAttribute('position');
    if (!pos) continue;
    totalVerts += pos.count;
    totalIndices += geo.index ? geo.index.count : pos.count;
  }

  const positions = new Float32Array(totalVerts * 3);
  const normals = new Float32Array(totalVerts * 3);
  const uvs = new Float32Array(totalVerts * 2);
  const colors = new Float32Array(totalVerts * 3);
  const indices = totalVerts > 65535 ? new Uint32Array(totalIndices) : new Uint16Array(totalIndices);

  let vOffset = 0;
  let iOffset = 0;

  for (let p = 0; p < parts.length; p++) {
    const part = parts[p];
    const geo = part.geo;
    const posAttr = geo.getAttribute('position');
    if (!posAttr || posAttr.count === 0) continue;

    if (!geo.getAttribute('normal')) {
      geo.computeVertexNormals();
    }
    const normAttr = geo.getAttribute('normal');
    const uvAttr = geo.getAttribute('uv');
    const colAttr = geo.getAttribute('color');

    const hasMat = part.matrix !== undefined;
    if (hasMat && part.matrix) {
      tmpNormalMat.getNormalMatrix(part.matrix);
    }

    const hasTint = part.color !== undefined;
    if (hasTint && part.color !== undefined) {
      tmpCol.set(part.color);
    }

    const vCount = posAttr.count;
    for (let v = 0; v < vCount; v++) {
      const dst3 = (vOffset + v) * 3;
      const dst2 = (vOffset + v) * 2;

      tmpPos.fromBufferAttribute(posAttr, v);
      if (hasMat && part.matrix) tmpPos.applyMatrix4(part.matrix);
      positions[dst3] = tmpPos.x;
      positions[dst3 + 1] = tmpPos.y;
      positions[dst3 + 2] = tmpPos.z;

      if (normAttr) {
        tmpNorm.fromBufferAttribute(normAttr, v);
        if (hasMat) tmpNorm.applyMatrix3(tmpNormalMat).normalize();
      } else {
        tmpNorm.set(0, 1, 0);
      }
      normals[dst3] = tmpNorm.x;
      normals[dst3 + 1] = tmpNorm.y;
      normals[dst3 + 2] = tmpNorm.z;

      if (uvAttr) {
        uvs[dst2] = uvAttr.getX(v);
        uvs[dst2 + 1] = uvAttr.getY(v);
      }

      if (hasTint) {
        if (colAttr) {
          colors[dst3] = colAttr.getX(v) * tmpCol.r;
          colors[dst3 + 1] = colAttr.getY(v) * tmpCol.g;
          colors[dst3 + 2] = colAttr.getZ(v) * tmpCol.b;
        } else {
          colors[dst3] = tmpCol.r;
          colors[dst3 + 1] = tmpCol.g;
          colors[dst3 + 2] = tmpCol.b;
        }
      } else if (colAttr) {
        colors[dst3] = colAttr.getX(v);
        colors[dst3 + 1] = colAttr.getY(v);
        colors[dst3 + 2] = colAttr.getZ(v);
      } else {
        colors[dst3] = 1;
        colors[dst3 + 1] = 1;
        colors[dst3 + 2] = 1;
      }
    }

    if (geo.index) {
      const idxArr = geo.index.array;
      for (let k = 0; k < idxArr.length; k++) {
        indices[iOffset + k] = idxArr[k] + vOffset;
      }
      iOffset += idxArr.length;
    } else {
      for (let k = 0; k < vCount; k++) {
        indices[iOffset + k] = vOffset + k;
      }
      iOffset += vCount;
    }

    vOffset += vCount;
  }

  const merged = new THREE.BufferGeometry();
  merged.setAttribute('position', new THREE.BufferAttribute(positions, 3));
  merged.setAttribute('normal', new THREE.BufferAttribute(normals, 3));
  merged.setAttribute('uv', new THREE.BufferAttribute(uvs, 2));
  merged.setAttribute('color', new THREE.BufferAttribute(colors, 3));
  merged.setIndex(new THREE.BufferAttribute(indices, 1));
  merged.computeBoundingSphere();
  return merged;
}

/**
 * Computes a clean orthogonal basis matrix oriented along a forward vector and up normal
 * (with -Z aligned to `forward`, +X aligned to `right`).
 */
export function composeRoadBasisMatrix(
  pos: THREE.Vector3,
  forward: THREE.Vector3,
  upHint: THREE.Vector3,
  scaleX = 1,
  scaleY = 1,
  scaleZ = 1,
  out = new THREE.Matrix4()
): THREE.Matrix4 {
  const fwd = new THREE.Vector3().copy(forward).normalize();
  const right = new THREE.Vector3().crossVectors(fwd, upHint);
  if (right.lengthSq() < 1e-6) {
    right.set(1, 0, 0);
  } else {
    right.normalize();
  }
  const orthoUp = new THREE.Vector3().crossVectors(right, fwd).normalize();
  const zAxis = fwd.clone().negate();

  out.makeBasis(right.multiplyScalar(scaleX), orthoUp.multiplyScalar(scaleY), zAxis.multiplyScalar(scaleZ));
  out.setPosition(pos);
  return out;
}
