import * as THREE from 'three';

export interface ChunkMemoryPoolOptions {
  maxPooledBytes?: number;
  maxArraysPerBucket?: number;
  maxGroupsPerKey?: number;
}

export interface ChunkMemoryPoolStats {
  float32Hits: number;
  float32Misses: number;
  float32PooledCount: number;
  float32ActiveCount: number;
  uint16Hits: number;
  uint16Misses: number;
  uint16PooledCount: number;
  uint16ActiveCount: number;
  uint32Hits: number;
  uint32Misses: number;
  uint32PooledCount: number;
  uint32ActiveCount: number;
  groupHits: number;
  groupMisses: number;
  groupPooledCount: number;
  groupActiveCount: number;
  pooledBytes: number;
  activeBytes: number;
  peakPooledBytes: number;
  hitRate: number;
}

function nextPow2(v: number): number {
  let n = Math.max(1, v | 0);
  n--;
  n |= n >> 1;
  n |= n >> 2;
  n |= n >> 4;
  n |= n >> 8;
  n |= n >> 16;
  return n + 1;
}

function disposeObjectGeometries(root: THREE.Object3D): void {
  root.traverse((obj) => {
    const isRenderable =
      (obj as THREE.Mesh).isMesh === true ||
      (obj as THREE.Points).isPoints === true ||
      (obj as THREE.Line).isLine === true;
    if (!isRenderable) return;
    const renderable = obj as THREE.Mesh | THREE.Points | THREE.Line;
    if (renderable.geometry && !renderable.userData?.sharedGeometry) {
      renderable.geometry.dispose();
    }
  });
}

/**
 * Typed-array and Three.js Group memory pool for infinite terrain, highway,
 * and foliage chunk streaming. Recycles vertex/index/instance-matrix buffers
 * across chunk churn to eliminate garbage-collection spikes on mobile GPUs.
 */
export class ChunkMemoryPool {
  private readonly maxPooledBytes: number;
  private readonly maxArraysPerBucket: number;
  private readonly maxGroupsPerKey: number;

  private readonly exactFloat32 = new Map<number, Float32Array[]>();
  private readonly slabFloat32 = new Map<number, ArrayBuffer[]>();
  private readonly exactUint16 = new Map<number, Uint16Array[]>();
  private readonly slabUint16 = new Map<number, ArrayBuffer[]>();
  private readonly exactUint32 = new Map<number, Uint32Array[]>();
  private readonly slabUint32 = new Map<number, ArrayBuffer[]>();
  private readonly groupPools = new Map<string, THREE.Group[]>();

  private readonly pooledViews = new WeakSet<ArrayBufferView>();
  private readonly pooledBuffers = new WeakSet<ArrayBuffer>();
  private readonly pooledGroups = new WeakSet<THREE.Group>();

  private float32Hits = 0;
  private float32Misses = 0;
  private float32PooledCount = 0;
  private float32ActiveCount = 0;

  private uint16Hits = 0;
  private uint16Misses = 0;
  private uint16PooledCount = 0;
  private uint16ActiveCount = 0;

  private uint32Hits = 0;
  private uint32Misses = 0;
  private uint32PooledCount = 0;
  private uint32ActiveCount = 0;

  private groupHits = 0;
  private groupMisses = 0;
  private groupPooledCount = 0;
  private groupActiveCount = 0;

  private pooledBytes = 0;
  private activeBytes = 0;
  private peakPooledBytes = 0;

  constructor(options: ChunkMemoryPoolOptions = {}) {
    this.maxPooledBytes = Math.max(4 * 1024 * 1024, options.maxPooledBytes ?? 48 * 1024 * 1024);
    this.maxArraysPerBucket = Math.max(4, options.maxArraysPerBucket ?? 24);
    this.maxGroupsPerKey = Math.max(4, options.maxGroupsPerKey ?? 32);
  }

  private trackPooledBytes(delta: number): void {
    this.pooledBytes = Math.max(0, this.pooledBytes + delta);
    if (this.pooledBytes > this.peakPooledBytes) {
      this.peakPooledBytes = this.pooledBytes;
    }
  }

  public acquireFloat32(len: number, zeroFill = false): Float32Array {
    const safeLen = Math.max(0, len | 0);
    if (safeLen === 0) return new Float32Array(0);

    const exactBucket = this.exactFloat32.get(safeLen);
    if (exactBucket && exactBucket.length > 0) {
      const arr = exactBucket.pop()!;
      this.pooledViews.delete(arr);
      this.float32Hits++;
      this.float32PooledCount--;
      this.float32ActiveCount++;
      this.trackPooledBytes(-arr.byteLength);
      this.activeBytes += arr.byteLength;
      if (zeroFill) arr.fill(0);
      return arr;
    }

    const requiredBytes = safeLen * 4;
    const capBytes = nextPow2(requiredBytes);
    const slabBucket = this.slabFloat32.get(capBytes);
    if (slabBucket && slabBucket.length > 0) {
      const buf = slabBucket.pop()!;
      this.pooledBuffers.delete(buf);
      this.float32Hits++;
      this.float32PooledCount--;
      this.float32ActiveCount++;
      this.trackPooledBytes(-buf.byteLength);
      const view = new Float32Array(buf, 0, safeLen);
      this.activeBytes += view.byteLength;
      if (zeroFill) view.fill(0);
      return view;
    }

    this.float32Misses++;
    this.float32ActiveCount++;
    const fresh = new Float32Array(safeLen);
    this.activeBytes += fresh.byteLength;
    return fresh;
  }

  public releaseFloat32(arr: Float32Array): void {
    if (!arr || arr.length === 0 || arr.buffer.byteLength === 0) return;
    if (this.pooledViews.has(arr) || this.pooledBuffers.has(arr.buffer as ArrayBuffer)) return;

    this.float32ActiveCount = Math.max(0, this.float32ActiveCount - 1);
    this.activeBytes = Math.max(0, this.activeBytes - arr.byteLength);

    const backingBuf = arr.buffer as ArrayBuffer;
    if (this.pooledBytes + backingBuf.byteLength > this.maxPooledBytes) {
      return;
    }

    if (arr.byteOffset === 0 && backingBuf.byteLength === arr.length * 4) {
      let bucket = this.exactFloat32.get(arr.length);
      if (!bucket) {
        bucket = [];
        this.exactFloat32.set(arr.length, bucket);
      }
      if (bucket.length >= this.maxArraysPerBucket) return;
      this.pooledViews.add(arr);
      bucket.push(arr);
      this.float32PooledCount++;
      this.trackPooledBytes(arr.byteLength);
      return;
    }

    if (arr.byteOffset === 0) {
      const capBytes = nextPow2(backingBuf.byteLength);
      let slabBucket = this.slabFloat32.get(capBytes);
      if (!slabBucket) {
        slabBucket = [];
        this.slabFloat32.set(capBytes, slabBucket);
      }
      if (slabBucket.length >= this.maxArraysPerBucket) return;
      this.pooledBuffers.add(backingBuf);
      slabBucket.push(backingBuf);
      this.float32PooledCount++;
      this.trackPooledBytes(backingBuf.byteLength);
    }
  }

  public acquireUint16(len: number, zeroFill = false): Uint16Array {
    const safeLen = Math.max(0, len | 0);
    if (safeLen === 0) return new Uint16Array(0);

    const exactBucket = this.exactUint16.get(safeLen);
    if (exactBucket && exactBucket.length > 0) {
      const arr = exactBucket.pop()!;
      this.pooledViews.delete(arr);
      this.uint16Hits++;
      this.uint16PooledCount--;
      this.uint16ActiveCount++;
      this.trackPooledBytes(-arr.byteLength);
      this.activeBytes += arr.byteLength;
      if (zeroFill) arr.fill(0);
      return arr;
    }

    const requiredBytes = safeLen * 2;
    const capBytes = nextPow2(requiredBytes);
    const slabBucket = this.slabUint16.get(capBytes);
    if (slabBucket && slabBucket.length > 0) {
      const buf = slabBucket.pop()!;
      this.pooledBuffers.delete(buf);
      this.uint16Hits++;
      this.uint16PooledCount--;
      this.uint16ActiveCount++;
      this.trackPooledBytes(-buf.byteLength);
      const view = new Uint16Array(buf, 0, safeLen);
      this.activeBytes += view.byteLength;
      if (zeroFill) view.fill(0);
      return view;
    }

    this.uint16Misses++;
    this.uint16ActiveCount++;
    const fresh = new Uint16Array(safeLen);
    this.activeBytes += fresh.byteLength;
    return fresh;
  }

  public releaseUint16(arr: Uint16Array): void {
    if (!arr || arr.length === 0 || arr.buffer.byteLength === 0) return;
    if (this.pooledViews.has(arr) || this.pooledBuffers.has(arr.buffer as ArrayBuffer)) return;

    this.uint16ActiveCount = Math.max(0, this.uint16ActiveCount - 1);
    this.activeBytes = Math.max(0, this.activeBytes - arr.byteLength);

    const backingBuf = arr.buffer as ArrayBuffer;
    if (this.pooledBytes + backingBuf.byteLength > this.maxPooledBytes) {
      return;
    }

    if (arr.byteOffset === 0 && backingBuf.byteLength === arr.length * 2) {
      let bucket = this.exactUint16.get(arr.length);
      if (!bucket) {
        bucket = [];
        this.exactUint16.set(arr.length, bucket);
      }
      if (bucket.length >= this.maxArraysPerBucket) return;
      this.pooledViews.add(arr);
      bucket.push(arr);
      this.uint16PooledCount++;
      this.trackPooledBytes(arr.byteLength);
      return;
    }

    if (arr.byteOffset === 0) {
      const capBytes = nextPow2(backingBuf.byteLength);
      let slabBucket = this.slabUint16.get(capBytes);
      if (!slabBucket) {
        slabBucket = [];
        this.slabUint16.set(capBytes, slabBucket);
      }
      if (slabBucket.length >= this.maxArraysPerBucket) return;
      this.pooledBuffers.add(backingBuf);
      slabBucket.push(backingBuf);
      this.uint16PooledCount++;
      this.trackPooledBytes(backingBuf.byteLength);
    }
  }

  public acquireUint32(len: number, zeroFill = false): Uint32Array {
    const safeLen = Math.max(0, len | 0);
    if (safeLen === 0) return new Uint32Array(0);

    const exactBucket = this.exactUint32.get(safeLen);
    if (exactBucket && exactBucket.length > 0) {
      const arr = exactBucket.pop()!;
      this.pooledViews.delete(arr);
      this.uint32Hits++;
      this.uint32PooledCount--;
      this.uint32ActiveCount++;
      this.trackPooledBytes(-arr.byteLength);
      this.activeBytes += arr.byteLength;
      if (zeroFill) arr.fill(0);
      return arr;
    }

    const requiredBytes = safeLen * 4;
    const capBytes = nextPow2(requiredBytes);
    const slabBucket = this.slabUint32.get(capBytes);
    if (slabBucket && slabBucket.length > 0) {
      const buf = slabBucket.pop()!;
      this.pooledBuffers.delete(buf);
      this.uint32Hits++;
      this.uint32PooledCount--;
      this.uint32ActiveCount++;
      this.trackPooledBytes(-buf.byteLength);
      const view = new Uint32Array(buf, 0, safeLen);
      this.activeBytes += view.byteLength;
      if (zeroFill) view.fill(0);
      return view;
    }

    this.uint32Misses++;
    this.uint32ActiveCount++;
    const fresh = new Uint32Array(safeLen);
    this.activeBytes += fresh.byteLength;
    return fresh;
  }

  public releaseUint32(arr: Uint32Array): void {
    if (!arr || arr.length === 0 || arr.buffer.byteLength === 0) return;
    if (this.pooledViews.has(arr) || this.pooledBuffers.has(arr.buffer as ArrayBuffer)) return;

    this.uint32ActiveCount = Math.max(0, this.uint32ActiveCount - 1);
    this.activeBytes = Math.max(0, this.activeBytes - arr.byteLength);

    const backingBuf = arr.buffer as ArrayBuffer;
    if (this.pooledBytes + backingBuf.byteLength > this.maxPooledBytes) {
      return;
    }

    if (arr.byteOffset === 0 && backingBuf.byteLength === arr.length * 4) {
      let bucket = this.exactUint32.get(arr.length);
      if (!bucket) {
        bucket = [];
        this.exactUint32.set(arr.length, bucket);
      }
      if (bucket.length >= this.maxArraysPerBucket) return;
      this.pooledViews.add(arr);
      bucket.push(arr);
      this.uint32PooledCount++;
      this.trackPooledBytes(arr.byteLength);
      return;
    }

    if (arr.byteOffset === 0) {
      const capBytes = nextPow2(backingBuf.byteLength);
      let slabBucket = this.slabUint32.get(capBytes);
      if (!slabBucket) {
        slabBucket = [];
        this.slabUint32.set(capBytes, slabBucket);
      }
      if (slabBucket.length >= this.maxArraysPerBucket) return;
      this.pooledBuffers.add(backingBuf);
      slabBucket.push(backingBuf);
      this.uint32PooledCount++;
      this.trackPooledBytes(backingBuf.byteLength);
    }
  }

  public acquireGroup(key: string, factory: () => THREE.Group): THREE.Group {
    const bucket = this.groupPools.get(key);
    if (bucket && bucket.length > 0) {
      const group = bucket.pop()!;
      this.pooledGroups.delete(group);
      group.visible = true;
      group.position.set(0, 0, 0);
      group.rotation.set(0, 0, 0);
      group.quaternion.identity();
      group.scale.set(1, 1, 1);
      group.matrixAutoUpdate = true;
      this.groupHits++;
      this.groupPooledCount--;
      this.groupActiveCount++;
      return group;
    }

    this.groupMisses++;
    this.groupActiveCount++;
    return factory();
  }

  public releaseGroup(key: string, group: THREE.Group): void {
    if (!group || this.pooledGroups.has(group)) return;
    group.removeFromParent();
    group.visible = false;
    this.groupActiveCount = Math.max(0, this.groupActiveCount - 1);

    let bucket = this.groupPools.get(key);
    if (!bucket) {
      bucket = [];
      this.groupPools.set(key, bucket);
    }
    if (bucket.length >= this.maxGroupsPerKey) {
      return;
    }

    this.pooledGroups.add(group);
    bucket.push(group);
    this.groupPooledCount++;
  }

  public getStats(): ChunkMemoryPoolStats {
    const totalHits =
      this.float32Hits + this.uint16Hits + this.uint32Hits + this.groupHits;
    const totalMisses =
      this.float32Misses + this.uint16Misses + this.uint32Misses + this.groupMisses;
    const totalAcquires = totalHits + totalMisses;

    return {
      float32Hits: this.float32Hits,
      float32Misses: this.float32Misses,
      float32PooledCount: this.float32PooledCount,
      float32ActiveCount: this.float32ActiveCount,
      uint16Hits: this.uint16Hits,
      uint16Misses: this.uint16Misses,
      uint16PooledCount: this.uint16PooledCount,
      uint16ActiveCount: this.uint16ActiveCount,
      uint32Hits: this.uint32Hits,
      uint32Misses: this.uint32Misses,
      uint32PooledCount: this.uint32PooledCount,
      uint32ActiveCount: this.uint32ActiveCount,
      groupHits: this.groupHits,
      groupMisses: this.groupMisses,
      groupPooledCount: this.groupPooledCount,
      groupActiveCount: this.groupActiveCount,
      pooledBytes: this.pooledBytes,
      activeBytes: this.activeBytes,
      peakPooledBytes: this.peakPooledBytes,
      hitRate: totalAcquires > 0 ? totalHits / totalAcquires : 0,
    };
  }

  public clear(disposeGroupGeometries = false): void {
    this.exactFloat32.clear();
    this.slabFloat32.clear();
    this.exactUint16.clear();
    this.slabUint16.clear();
    this.exactUint32.clear();
    this.slabUint32.clear();

    if (disposeGroupGeometries) {
      this.groupPools.forEach((groups) => {
        for (let i = 0; i < groups.length; i++) {
          disposeObjectGeometries(groups[i]);
        }
      });
    }
    this.groupPools.clear();

    this.float32PooledCount = 0;
    this.uint16PooledCount = 0;
    this.uint32PooledCount = 0;
    this.groupPooledCount = 0;
    this.pooledBytes = 0;
  }

  public dispose(): void {
    this.clear(true);
    this.float32Hits = 0;
    this.float32Misses = 0;
    this.float32ActiveCount = 0;
    this.uint16Hits = 0;
    this.uint16Misses = 0;
    this.uint16ActiveCount = 0;
    this.uint32Hits = 0;
    this.uint32Misses = 0;
    this.uint32ActiveCount = 0;
    this.groupHits = 0;
    this.groupMisses = 0;
    this.groupActiveCount = 0;
    this.activeBytes = 0;
    this.peakPooledBytes = 0;
  }
}

export const chunkMemoryPool = new ChunkMemoryPool();
