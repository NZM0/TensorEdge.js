/**
 * @license
 * Copyright 2019 Google LLC. All Rights Reserved.
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 * =============================================================================
 */

import {TensorEdgeError} from './storage_error';

type BufferKind = 'uniform'|'upload'|'readback'|'storage'|'other';

function kindOf(usage: GPUBufferUsageFlags): BufferKind {
  if (usage & GPUBufferUsage.UNIFORM) return 'uniform';
  if (usage & GPUBufferUsage.MAP_READ) return 'readback';
  if (usage & GPUBufferUsage.MAP_WRITE) return 'upload';
  if (usage & GPUBufferUsage.STORAGE) return 'storage';
  return 'other';
}

function category() {
  return {
    usedBytes: 0, peakUsedBytes: 0, created: 0, createdBytes: 0,
    reused: 0, released: 0, destroyed: 0, destroyedBytes: 0
  };
}

/** Keep a size/usage key only while it owns at least one buffer. */
interface BufferGroup {
  used: GPUBuffer[];
  free: GPUBuffer[];
}

/** One bounded observation window. No GPU queries, readbacks or fences. */
class AllocationWindow {
  readonly byUsage = {
    uniform: category(), upload: category(), readback: category(),
    storage: category(), other: category()
  };
  submissions = 0;
  directUploads = 0;
  directUploadBytes = 0;
  trimmedBytes = 0;
  peakAllocatedBytes = 0;
  peakUsedBytes = 0;
  peakPooledBytes = 0;
  peakBuffers = 0;
  atPeak = this.breakdown(0);
  readonly start;
  private startTime = performance.now();

  constructor(pool: BufferManager, groups: Map<string, BufferGroup>) {
    this.start = this.snapshot(pool);
    for (const group of groups.values()) {
      for (const buffer of group.used) {
        const c = this.byUsage[kindOf(buffer.usage)];
        c.usedBytes += buffer.size;
        c.peakUsedBytes = c.usedBytes;
      }
    }
    this.sample(pool);
  }

  private snapshot(pool: BufferManager) {
    return {
      allocatedBytes: pool.numBytesAllocated, usedBytes: pool.numBytesUsed,
      pooledBytes: pool.numBytesAllocated - pool.numBytesUsed,
      usedBuffers: pool.getNumUsedBuffers(), pooledBuffers: pool.getNumFreeBuffers()
    };
  }

  private breakdown(pooledBytes: number) {
    const b = this.byUsage;
    return {
      uniform: b.uniform.usedBytes, upload: b.upload.usedBytes,
      readback: b.readback.usedBytes, storage: b.storage.usedBytes,
      other: b.other.usedBytes, pooled: pooledBytes
    };
  }

  private sample(pool: BufferManager) {
    const free = pool.numBytesAllocated - pool.numBytesUsed;
    this.peakUsedBytes = Math.max(this.peakUsedBytes, pool.numBytesUsed);
    this.peakPooledBytes = Math.max(this.peakPooledBytes, free);
    this.peakBuffers = Math.max(this.peakBuffers,
        pool.getNumUsedBuffers() + pool.getNumFreeBuffers());
    if (pool.numBytesAllocated > this.peakAllocatedBytes) {
      this.peakAllocatedBytes = pool.numBytesAllocated;
      this.atPeak = this.breakdown(free);
    }
  }

  acquire(pool: BufferManager, buffer: GPUBuffer, reused: boolean) {
    const c = this.byUsage[kindOf(buffer.usage)];
    c.usedBytes += buffer.size;
    c.peakUsedBytes = Math.max(c.peakUsedBytes, c.usedBytes);
    if (reused) {
      c.reused++;
    } else {
      c.created++;
      c.createdBytes += buffer.size;
    }
    this.sample(pool);
  }

  release(pool: BufferManager, buffer: GPUBuffer) {
    const c = this.byUsage[kindOf(buffer.usage)];
    c.usedBytes -= buffer.size;
    c.released++;
    this.sample(pool);
  }

  destroy(buffer: GPUBuffer) {
    const c = this.byUsage[kindOf(buffer.usage)];
    c.destroyed++;
    c.destroyedBytes += buffer.size;
  }

  report(pool: BufferManager) {
    const totals = {created: 0, reused: 0, released: 0, destroyed: 0};
    for (const c of Object.values(this.byUsage)) {
      totals.created += c.created;
      totals.reused += c.reused;
      totals.released += c.released;
      totals.destroyed += c.destroyed;
    }
    return {
      start: this.start, end: this.snapshot(pool), elapsedMs: performance.now() - this.startTime,
      peakAllocatedBytes: this.peakAllocatedBytes, peakUsedBytes: this.peakUsedBytes,
      peakPooledBytes: this.peakPooledBytes, peakBuffers: this.peakBuffers,
      directUploads: this.directUploads, directUploadBytes: this.directUploadBytes,
      trimmedBytes: this.trimmedBytes,
      bytesAtPeak: this.atPeak, submissions: this.submissions, totals, byUsage: this.byUsage
    };
  }
}

export class BufferManager {
  private numUsedBuffers = 0;
  private numFreeBuffers = 0;
  private readonly groups = new Map<string, BufferGroup>();

  // TensorEdge.js diagnostics: cumulative counters for this pool only.
  public bufferAcquisitions = 0;
  public bufferReuses = 0;
  public peakAllocatedBytes = 0;
  private observation?: AllocationWindow;

  /** Observe this manager only. Call end exactly once, including on errors. */
  beginMemoryProfile() {
    if (this.observation) throw new Error('A memory profile is already active.');
    const window = this.observation = new AllocationWindow(this, this.groups);
    return {
      end: () => {
        if (this.observation !== window) throw new Error('Memory profile is closed.');
        this.observation = undefined;
        return window.report(this);
      }
    };
  }

  recordDirectUpload(size: number) {
    if (this.observation) {
      this.observation.directUploads++;
      this.observation.directUploadBytes += size;
    }
  }

  recordSubmission() {
    if (this.observation) this.observation.submissions++;
  }

  public peakBytesUsed = 0;
  public numBytesUsed = 0;
  public numBytesAllocated = 0;

  maxCPUCacheBytes = 64 * 1024 * 1024;
  maxGPUCacheBytes = 16 * 1024 * 1024;
  maxPoolBytes = 64 * 1024 * 1024;
  maxBufferBytes = 128 * 1024 * 1024;
  transferBytes = 4 * 1024 * 1024;

  directUploadBytes = 0;
  trimAboveBytes = 0;
  trimReserveBytes = 0;
  private idleOrder?: Set<GPUBuffer>;

  /** Track idle buffers by release order only when LRU is enabled. */
  get poolEviction(): 'bucket'|'lru' {
    return this.idleOrder ? 'lru' : 'bucket';
  }

  set poolEviction(mode: 'bucket'|'lru') {
    if (mode === this.poolEviction) return;
    if (mode === 'bucket') {
      this.idleOrder = undefined;
      return;
    }
    // Before activation, only the order within each bucket is known.
    this.idleOrder = new Set();
    for (const group of this.groups.values()) {
      for (const buffer of group.free) this.idleOrder.add(buffer);
    }
  }

  /** Make room before allocating, never evict live or pending resources. */
  private makeRoom(size: number) {
    if (!this.numFreeBuffers ||
        this.numBytesAllocated + size <= this.trimAboveBytes) return;
    const before = this.numBytesAllocated;
    const reserve = Math.min(this.trimReserveBytes, this.maxPoolBytes);
    this.trimPool(Math.max(reserve, this.trimAboveBytes - this.numBytesUsed - size));
    if (this.observation) this.observation.trimmedBytes += before - this.numBytesAllocated;
  }

  private forgetIfEmpty(key: string, group: BufferGroup) {
    if (!group.used.length && !group.free.length) this.groups.delete(key);
  }

  private discardIdle(buffer: GPUBuffer) {
    this.numBytesAllocated -= buffer.size;
    this.numFreeBuffers--;
    this.observation?.destroy(buffer);
    buffer.destroy();
  }

  /** Explicit limits bypass the soft reserve. Never inspect in-use buffers. */
  trimPool(limit = 0) {
    if (this.idleOrder) {
      for (const buffer of this.idleOrder) {
        if (limit > 0 && this.numBytesAllocated - this.numBytesUsed <= limit) break;
        const key = getBufferKey(buffer.size, buffer.usage);
        const group = this.groups.get(key)!;
        // Releases append, exact-match reuse pops, oldest idle is first.
        group.free.shift();
        this.forgetIfEmpty(key, group);
        this.idleOrder.delete(buffer);
        this.discardIdle(buffer);
      }
      return;
    }
    for (const [key, group] of this.groups) {
      if (limit > 0 && this.numBytesAllocated - this.numBytesUsed <= limit) break;
      while (group.free.length &&
             (!limit || this.numBytesAllocated - this.numBytesUsed > limit)) {
        this.discardIdle(group.free.pop()!);
      }
      this.forgetIfEmpty(key, group);
    }
  }

  constructor(private device: GPUDevice) {}

  acquireBuffer(
      size: number, usage: GPUBufferUsageFlags, mappedAtCreation = false,
      reuse = true) {
    const limits = this.device.limits;
    const limit = usage & GPUBufferUsage.STORAGE ?
        Math.min(limits.maxBufferSize, limits.maxStorageBufferBindingSize) :
        limits.maxBufferSize;
    if (size > limit) {
      throw new TensorEdgeError('TE_BUFFER_LIMIT_EXCEEDED', 'acquireBuffer',
          'Reduce the allocation or use row chunks.', {size, limit, usage});
    }
    let buffer;
    const priorReuses = this.bufferReuses;
    const key = getBufferKey(size, usage);

    let group = this.groups.get(key);
    if (reuse && group?.free.length) {
      buffer = group.free.pop()!;
      this.idleOrder?.delete(buffer);
      this.numFreeBuffers--;
      this.bufferReuses++;
    } else {
      if (this.trimAboveBytes) {
        this.makeRoom(size);
        // Trimming can remove this key when acquisition bypasses reuse.
        group = this.groups.get(key);
      }
      buffer = this.device.createBuffer({size, usage, mappedAtCreation});
      this.numBytesAllocated += size;
    }

    if (!group) {
      group = {used: [], free: []};
      this.groups.set(key, group);
    }
    group.used.push(buffer);
    this.numUsedBuffers++;
    this.numBytesUsed += size;
    this.bufferAcquisitions++;
    this.peakBytesUsed = Math.max(this.peakBytesUsed, this.numBytesUsed);

    this.peakAllocatedBytes = Math.max(this.peakAllocatedBytes, this.numBytesAllocated);
    this.observation?.acquire(this, buffer, this.bufferReuses !== priorReuses);
    return buffer;
  }

  releaseBuffer(buffer: GPUBuffer, reuse = true) {
    const size = buffer.size;
    const usage = buffer.usage;

    const key = getBufferKey(size, usage);
    const group = this.groups.get(key);
    const index = group?.used.indexOf(buffer) ?? -1;
    if (!group || index < 0) {
      throw new Error('Cannot find the buffer in buffer manager');
    }
    // Trim before detaching the last user so same-key eviction cannot orphan
    // the returning buffer. Only idle buffers are eligible for eviction.
    const retain = reuse && this.maxPoolBytes > 0 && size <= this.maxPoolBytes;
    if (this.idleOrder && retain &&
        this.numBytesAllocated - this.numBytesUsed + size > this.maxPoolBytes) {
      this.trimPool(this.maxPoolBytes - size);
    }
    const bufferArray = group.used;
    bufferArray[index] = bufferArray[bufferArray.length - 1];
    bufferArray.pop();
    this.numUsedBuffers--;
    this.numBytesUsed -= size;

    if (retain && (this.maxPoolBytes === Infinity ||
        this.numBytesAllocated - this.numBytesUsed <= this.maxPoolBytes)) {
      group.free.push(buffer);
      this.idleOrder?.add(buffer);
      this.numFreeBuffers++;
    } else {
      this.forgetIfEmpty(key, group);
      this.observation?.destroy(buffer);
      buffer.destroy();
      this.numBytesAllocated -= size;
    }
    this.observation?.release(this, buffer);
  }

  getNumUsedBuffers(): number {
    return this.numUsedBuffers;
  }

  getNumFreeBuffers(): number {
    return this.numFreeBuffers;
  }

  dispose() {
    this.observation = undefined;
    this.peakAllocatedBytes = 0;
    for (const group of this.groups.values()) {
      for (const buffer of group.free) buffer.destroy();
      for (const buffer of group.used) buffer.destroy();
    }
    this.idleOrder?.clear();
    this.groups.clear();
    this.numUsedBuffers = 0;
    this.numFreeBuffers = 0;
    this.bufferAcquisitions = 0;
    this.bufferReuses = 0;
    this.peakBytesUsed = 0;
    this.numBytesUsed = 0;
    this.numBytesAllocated = 0;
  }
}

function getBufferKey(size: number, usage: GPUBufferUsageFlags) {
  return `${size}_${usage}`;
}
