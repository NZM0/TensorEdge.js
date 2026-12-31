import {backend, engine, getBackend, Tensor, util} from '@tensorflow/tfjs-core';
import type {WebGPUBackend} from './backend_webgpu';
import {decodeHalf} from './half_program';
import {invalid, packedBytes, PackedWeight, QuantFormat, QuantizationOptions, QuantSpec, quantSpec} from './quantization';
import {TensorEdgeError} from './storage_error';

import {cachePools} from './weight_cache';

export {TensorEdgeError};

export interface ManagedStorageInfo {
    shape: number[];
    dtype: 'float32'|'float16';
    layout: 'chunked'|'contiguous';
    format: QuantFormat|'float32'|'float16';
    groupSize?: number;
    scaleDtype?: QuantSpec['scaleDtype'];
    scaleBytes?: number;
    packedBytes?: number;
    residency: 'resident';
    transferBytes: number;
    chunkCount: number;
    chunkRows: number[];
    allocatedBytes: number;
}

/** WebGPU limits in bytes. The CPU and GPU cache budgets are shared across weights. */
export interface MemoryPolicy {
    maxBufferBytes: number;
    transferBytes: number;
    /** Idle GPU buffer budget. Default 64 MiB. Zero disables retention.
     * Infinity removes only this cap. Device limits and explicit trimming remain.
     */
    maxPoolBytes: number;
    maxCPUCacheBytes: number;
    maxGPUCacheBytes: number;
    /** Max size of a reused standard tensor upload via writeBuffer. Zero disables. */
    directUploadBytes?: number;
    /** Soft target for managed GPU allocation. Zero disables proactive trimming. */
    trimAboveBytes?: number;
    /** Idle bytes allowed during soft trimming. No preallocation. Default zero. */
    trimReserveBytes?: number;
    /** Evict by bucket (legacy) or oldest idle release first. */
    poolEviction?: 'bucket'|'lru';
}

/** Creation options for a resident matrix. The logical dtype and storage format are independent. */
export interface WeightOptions {
    dtype?: 'float32'|'float16';
    storage?: Partial<Pick<MemoryPolicy, 'maxBufferBytes'|'transferBytes'>> & {
        layout?: 'auto'|'contiguous'|'chunked';
        residency?: 'resident';
        chunkRows?: number;
        format?: QuantFormat|'float32'|'float16';
        quantization?: QuantizationOptions;
    };
}

interface Chunk {
    buffer: GPUBuffer;
    scales?: GPUBuffer;
    retained?: Tensor;
    elements: number;
}

function active(): WebGPUBackend {
    if (getBackend() !== 'webgpu') {
        throw new TensorEdgeError('TE_BACKEND_REQUIRED', 'storage', 'Select webgpu first.');
    }
    return backend() as WebGPUBackend;
}

function options(value: object, names: string[]) {
    if (!value || typeof value !== 'object' || Array.isArray(value) ||
        Object.keys(value).some(key => !names.includes(key))) {
        throw new TensorEdgeError('TE_STORAGE_CONFIG', 'options', 'Expected keys: ' + names.join(', '));
    }
}

function bytes(name: string, value: number, zero = false) {
    if (!Number.isSafeInteger(value) || value < (zero ? 0 : 4) || value % 4) {
        throw new TensorEdgeError('TE_STORAGE_CONFIG', name,
            'Expected a multiple of 4 bytes.', {value, minimum: zero ? 0 : 4});
    }
    return value;
}

/** Returns a snapshot of the active WebGPU memory limits in bytes. */
export function getMemoryPolicy(): Required<MemoryPolicy> {
    const {maxBufferBytes, transferBytes, maxPoolBytes, maxCPUCacheBytes, maxGPUCacheBytes} = active().bufferManager;
    const {directUploadBytes, trimAboveBytes, trimReserveBytes, poolEviction} = active().bufferManager;
    return {maxBufferBytes, transferBytes, maxPoolBytes, maxCPUCacheBytes, maxGPUCacheBytes,
        directUploadBytes, trimAboveBytes, trimReserveBytes, poolEviction};
}

/**
 * Changes only the specified backend limits. Existing matrices keep their layout.
 * Lowering the pool or cache budgets can immediately release unused buffers or rows.
 * Soft trimming may retain up to min(trimReserveBytes, maxPoolBytes) even
 * above trimAboveBytes. Explicit clearBufferPool() ignores this allowance.
 * @param policy Memory limits and idle eviction order. Use getMemoryPolicy() to save and restore all settings.
 */
export function setMemoryPolicy(policy: Partial<MemoryPolicy> = {}) {
    options(policy, ['maxBufferBytes', 'transferBytes', 'maxPoolBytes', 'maxCPUCacheBytes', 'maxGPUCacheBytes',
        'directUploadBytes', 'trimAboveBytes', 'trimReserveBytes', 'poolEviction']);
    if (!Object.keys(policy).length) return;
    const next = {...getMemoryPolicy(), ...policy};
    bytes('maxBufferBytes', next.maxBufferBytes);
    bytes('transferBytes', next.transferBytes);
    if (next.maxPoolBytes !== Infinity) {
        bytes('maxPoolBytes', next.maxPoolBytes, true);
    }
    bytes('maxCPUCacheBytes', next.maxCPUCacheBytes, true);
    bytes('maxGPUCacheBytes', next.maxGPUCacheBytes, true);
    bytes('directUploadBytes', next.directUploadBytes, true);
    bytes('trimAboveBytes', next.trimAboveBytes, true);
    bytes('trimReserveBytes', next.trimReserveBytes, true);
    if (next.poolEviction !== 'bucket' && next.poolEviction !== 'lru') {
        throw new TensorEdgeError('TE_STORAGE_CONFIG', 'poolEviction', 'Expected bucket or lru.');
    }
    const pool = active().bufferManager;
    if (next.maxCPUCacheBytes !== pool.maxCPUCacheBytes) cachePools(pool).cpu.setLimit(next.maxCPUCacheBytes);
    if (next.maxGPUCacheBytes !== pool.maxGPUCacheBytes) cachePools(pool).gpu.setLimit(next.maxGPUCacheBytes);
    const trim = next.maxPoolBytes < pool.maxPoolBytes;
    Object.assign(pool, next);
    if (trim) pool.trimPool(next.maxPoolBytes);
}

/**
 * Let resident weight kernels share submissions with adjacent WebGPU operations.
 * Use a synchronous callback. Readbacks, streaming and the backend batch threshold
 * can flush earlier. The outer scope submits remaining work even on exceptions.
 * No GPU completion wait is added. Deferred disposal may increase peak usage.
 * @example
 * const y = tf.webgpu.withStorageBatch(() => tf.tidy(() => model.apply(x)));
 */
export function withStorageBatch<T>(fn: () => T): T {
    return active().withStorageBatch(fn);
}

/**
 * Start an opt-in WebGPU allocation interval on the active backend.
 * Only one interval may be active per backend. End it before backend disposal.
 * Includes all managed work on that backend, even across awaits.
 * The sum of bytesAtPeak is the first simultaneous peak, including free pool.
 * Storage includes weights, KV and intermediates. No OS footprint is inferred.
 * @example
 * const monitor = tf.webgpu.beginMemoryProfile();
 * try {
 *     await runInference();
 * } finally {
 *     console.log(monitor.end());
 * }
 */
export function beginMemoryProfile() {
    return active().bufferManager.beginMemoryProfile();
}

/** Reports managed buffer and cache accounting. Device-wide memory usage is outside this API. */
export function memory() {
    const pool = active().bufferManager;
    return {
        cpuCacheBytes: cachePools(pool).cpu.bytes,
        gpuCacheBytes: cachePools(pool).gpu.bytes,
        usedBytes: pool.numBytesUsed,
        pooledBytes: pool.numBytesAllocated - pool.numBytesUsed,
        allocatedBytes: pool.numBytesAllocated,
        peakUsedBytes: pool.peakBytesUsed,
        peakAllocatedBytes: pool.peakAllocatedBytes,
        usedBuffers: pool.getNumUsedBuffers(),
        pooledBuffers: pool.getNumFreeBuffers()
    };
}

/** Releases free pooled buffers. Live tensors and cached weight rows remain valid. */
export function clearBufferPool() {
    active().bufferManager.trimPool();
}

// A single dataId owns the chunks. Views only change their logical shape.
// An outstanding asynchronous download keeps the buffers alive after dispose().
export class RowStorage {
    readonly chunks: Chunk[] = [];
    private readers = 0;
    private disposed = false;

    constructor(
        private readonly gpu: WebGPUBackend,
        readonly dtype: 'float16'|'float32',
        readonly layout: 'chunked'|'contiguous',
        readonly transferBytes: number,
        readonly shape: number[],
        readonly quant?: QuantSpec
    ) {}

    info(shape: number[]): ManagedStorageInfo {
        const width = shape[shape.length - 1];
        return {
            shape: shape.slice(), dtype: this.dtype, layout: this.layout,
            format: this.quant?.format ?? this.dtype,
            ...(this.quant && {
                groupSize: this.quant.groupSize, scaleDtype: this.quant.scaleDtype,
                scaleBytes: this.chunks.reduce((n, c) => n + c.scales!.size, 0),
                packedBytes: this.chunks.reduce((n, c) => n + c.buffer.size, 0)
            }),
            residency: 'resident', transferBytes: this.transferBytes,
            chunkCount: this.chunks.length,
            chunkRows: this.chunks.map(c => c.elements / width),
            allocatedBytes: this.chunks.reduce((n, c) => n + c.buffer.size + (c.scales?.size ?? 0), 0)
        };
    }

    fail(operation: string, reason: string, details = {}): never {
        throw new TensorEdgeError('TE_STORAGE_OP_UNSUPPORTED', operation, reason,
            {...this.info(this.shape), ...details});
    }

    viewShape(input: number[], shape: number[]) {
        let requested: number[];
        try {
            requested = util.inferFromImplicitShape(shape, util.sizeFromShape(input));
        } catch (error) {
            throw new TensorEdgeError('TE_STORAGE_RESHAPE_UNSUPPORTED', 'reshape',
                String(error), {...this.info(input), requested: shape});
        }
        const width = requested[requested.length - 1];
        if (this.quant && (requested.length !== 2 || width !== this.shape[1])) {
            throw new TensorEdgeError('TE_STORAGE_RESHAPE_UNSUPPORTED', 'reshape',
                'Quantized rows must keep their scale groups. Dequantize before reshaping.',
                {...this.info(input), requested});
        }
        if (!requested.length || requested.some(n => !Number.isSafeInteger(n) || n < 0) ||
            util.sizeFromShape(requested) !== util.sizeFromShape(input) ||
            this.chunks.some(chunk => chunk.elements % width !== 0)) {
            throw new TensorEdgeError('TE_STORAGE_RESHAPE_UNSUPPORTED', 'reshape',
                'Keep the same element count and align rows to every chunk boundary.',
                {...this.info(input), requested});
        }
        return requested;
    }

    release() {
        this.disposed = true;
        if (this.readers === 0) {
            for (const chunk of this.chunks) {
                if (chunk.retained) {
                    chunk.retained.dispose();
                    continue;
                }
                this.gpu.bufferManager.releaseBuffer(chunk.buffer);
                if (chunk.scales) this.gpu.bufferManager.releaseBuffer(chunk.scales);
            }
            this.chunks.length = 0;
        }
    }

    async visit(write: (offset: number, data: Uint8Array) => void|Promise<void>,
                part?: 'packed'|'scales') {
        if (!!this.quant !== !!part || (part && part !== 'packed' && part !== 'scales')) {
            invalid('For quantized storage specify packed or scales. For plain storage omit part.');
        }
        this.readers++;
        try {
            let offset = 0;
            for (const chunk of this.chunks) {
                const buffer = part === 'scales' ? chunk.scales! : chunk.buffer;
                const length = this.quant ? chunk.elements / this.shape[1] *
                    (part === 'scales' ? this.quant.scaleRowBytes : this.quant.rowBytes) :
                    chunk.elements * util.bytesPerElement(this.dtype);
                for (let start = 0; start < length; start += this.transferBytes) {
                    const count = Math.min(length - start, this.transferBytes);
                    const block = await this.gpu.getBufferData(buffer, start, Math.ceil(count / 4) * 4);
                    await write(offset, new Uint8Array(block, 0, count));
                    offset += count;
                }
            }
        } finally {
            this.readers--;
            if (this.disposed) this.release();
        }
    }

    async read() {
        const values = new Float32Array(util.sizeFromShape(this.shape));
        if (this.quant) {
            this.readers++;
            try {
                let offset = 0;
                const width = this.shape[1];
                for (const chunk of this.chunks) {
                    const rows = chunk.elements / width;
                    const packed = await this.gpu.getBufferData(chunk.buffer);
                    const scales = await this.gpu.getBufferData(chunk.scales!);
                    decodeBytes(this.quant, width, rows, packed, scales, values, offset);
                    offset += chunk.elements;
                }
                if (this.dtype === 'float16') {
                    return decodeHalf(util.binary16Bits(values).buffer as ArrayBuffer, values.length);
                }
                return values;
            } finally {
                this.readers--;
                if (this.disposed) this.release();
            }
        }
        await this.visit((offset, block) => {
            const size = util.bytesPerElement(this.dtype);
            values.set(size === 2 ?
                decodeHalf(block.buffer as ArrayBuffer, block.byteLength / 2) :
                new Float32Array(block.buffer), offset / size);
        });
        return values;
    }
}

/** Returns the logical shape and physical storage metadata of a live WebGPU tensor. */
export function storageInfo(t: Tensor) {
    const gpu = active();
    if (t.isDisposed || !gpu.tensorMap.has(t.dataId)) {
        throw new TensorEdgeError('TE_STORAGE_INVALID', 'storageInfo', 'Expected a live WebGPU tensor.');
    }
    const data = gpu.tensorMap.get(t.dataId);
    return data.storage?.info(t.shape) ?? {
        shape: t.shape.slice(), dtype: t.dtype, format: t.dtype, layout: 'standard' as const,
        allocatedBytes: data.resource instanceof GPUBuffer ? data.resource.size : 0
    };
}

/**
 * Reads a managed weight in transfer-sized blocks, in byte offset order.
 * @param t Live managed weight. Keep it alive until the read finishes.
 * @param write Consumer called with a byte offset and a block. May return a Promise.
 * @param part Required for quantized weights (packed or scales). Omit for plain weights.
 */
export function readWeightChunks(
    t: Tensor, write: (offset: number, data: Uint8Array) => void|Promise<void>,
    part?: 'packed'|'scales'
) {
    storageInfo(t);
    const store = active().tensorMap.get(t.dataId).storage;
    if (!store) {
        throw new TensorEdgeError('TE_STORAGE_INVALID', 'readWeightChunks', 'Expected a managed weight.');
    }
    return store.visit(write, part);
}

/**
 * Creates a resident WebGPU weight matrix in [output, input] order.
 * Use tf.matMul(x, w, false, true) with x of the same logical dtype.
 *
 * ```js
 * const w = tf.webgpu.weight([1, 2, 3, 4], [2, 2]);
 * const y = tf.tidy(() => tf.matMul(tf.tensor2d([[1, 2]]), w, false, true));
 * try {
 *     console.log(await y.array());  // [[5, 11]]
 * } finally {
 *     y.dispose();
 *     w.dispose();
 * }
 * ```
 *
 * @param values Row-major numbers or prepacked codes and scales.
 * @param shape Matrix dimensions [rows, width].
 * @param config Defaults to float32. Packed inputs require an explicit storage format,
 *     quantization groupSize and scaleDtype.
 * @returns A caller-owned tensor. Dispose it after use.
 */
export function weight(values: Float32Array|number[]|PackedWeight, shape: [number, number],
                       config: WeightOptions = {}): Tensor {
    return createWeight(values, shape, config);
}

function createWeight(values: Float32Array|number[]|PackedWeight|Tensor,
                      shape: [number, number], config: WeightOptions): Tensor {
    const gpu = active();
    options(config, ['dtype', 'storage']);
    const {dtype = 'float32', storage = {}} = config;
    options(storage, ['layout', 'residency', 'maxBufferBytes', 'transferBytes', 'chunkRows', 'format', 'quantization']);
    const {layout = 'auto', residency = 'resident', chunkRows} = storage;
    if (!['auto', 'chunked', 'contiguous'].includes(layout) || residency !== 'resident' ||
        (chunkRows !== undefined && (!Number.isSafeInteger(chunkRows) || chunkRows < 1 ||
                                    layout === 'contiguous'))) {
        throw new TensorEdgeError('TE_STORAGE_CONFIG', 'weight', 'Invalid layout, residency or chunkRows.');
    }
    if (dtype !== 'float32' && dtype !== 'float16' ||
        dtype === 'float16' && !gpu.device.features.has('shader-f16')) {
        throw new TensorEdgeError('TE_DTYPE_UNSUPPORTED', 'weight', 'Check dtype and shader-f16.', {dtype});
    }
    if (!Array.isArray(shape) || shape.length !== 2 ||
        shape.some(n => !Number.isSafeInteger(n) || n < 0 || n > 0xffffffff) ||
        !Number.isSafeInteger(shape[0] * shape[1])) {
        throw new TensorEdgeError('TE_STORAGE_CONFIG', 'weight', 'Expected flat data matching [rows, width].', {shape});
    }
    const defaults = getMemoryPolicy();
    const limits = gpu.device.limits;
    const limit = Math.min(limits.maxStorageBufferBindingSize, limits.maxBufferSize,
        bytes('maxBufferBytes', storage.maxBufferBytes ?? defaults.maxBufferBytes));
    const transfer = bytes('transferBytes', storage.transferBytes ?? defaults.transferBytes);
    const [rows, width] = shape;
    const plain = values instanceof Float32Array || Array.isArray(values);
    const tensor = values instanceof Tensor;
    const raw = !plain && !tensor;
    const {format, quantization} = storage;
    if (raw && (!values || typeof values !== 'object' || !('packed' in values) ||
                !('scales' in values))) invalid('Expected {packed, scales}.');
    if (raw || tensor || (format !== undefined && format !== dtype)) {
        const q = quantSpec(format, width, quantization, raw);
        return createQuantized(gpu, values, shape, dtype, storage, q, limit, transfer);
    }
    if (quantization !== undefined) invalid('Specify a quantized format.');
    if (!plain || values.length !== rows * width) invalid('Data length does not match shape.');
    const size = util.bytesPerElement(dtype);
    const capacity = width ? Math.floor(limit / (width * size)) : rows;
    const step = layout === 'contiguous' ? rows : Math.min(rows, chunkRows ?? capacity);
    if (values.length && (step < 1 || step > capacity)) {
        throw new TensorEdgeError('TE_BUFFER_LIMIT_EXCEEDED', 'weight',
            'Use chunked layout, reduce chunkRows or raise maxBufferBytes.',
            {shape, dtype, limit, rowBytes: width * size, capacity});
    }
    const store = new RowStorage(gpu, dtype,
        layout === 'chunked' || step < rows ? 'chunked' : 'contiguous', transfer, shape.slice());
    try {
        for (let row = 0; values.length && row < rows; row += step) {
            const elements = Math.min(rows - row, step) * width;
            const buffer = gpu.bufferManager.acquireBuffer(Math.ceil(elements * size / 4) * 4,
                GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST);
            store.chunks.push({buffer, elements});
            for (let i = 0; i < elements; i += transfer / size) {
                const start = row * width + i;
                const end = row * width + Math.min(elements, i + transfer / size);
                const part = values instanceof Float32Array ?
                    values.subarray(start, end) : new Float32Array(values.slice(start, end));
                if (dtype === 'float32') {
                    gpu.queue.writeBuffer(buffer, i * size, part);
                } else {
                    const words = util.binary16Bits(part);
                    const aligned = words.length % 2 ? new Uint16Array(words.length + 1) : words;
                    if (aligned !== words) aligned.set(words);
                    gpu.queue.writeBuffer(buffer, i * size, aligned);
                }
            }
        }
        return gpu.registerWeight(store);
    } catch (error) {
        store.release();
        throw error;
    }
}

// Host-side decoding is used only when .data() explicitly requests CPU values.
function decodeBytes(q: QuantSpec, width: number, rows: number, packed: ArrayBuffer,
                     scales: ArrayBuffer, out: Float32Array, offset: number) {
    const data = new Uint8Array(packed);
    const count = rows * q.groups;
    let factors: Float32Array;
    if (q.scaleDtype === 'float16') {
        factors = decodeHalf(scales, count);
    } else if (q.scaleDtype === 'bfloat16') {
        const words = new Uint16Array(scales);
        factors = new Float32Array(count);
        const bits = new Uint32Array(factors.buffer);
        for (let i = 0; i < count; i++) bits[i] = words[i] << 16;
    } else {
        factors = new Float32Array(scales);
    }
    for (let r = 0; r < rows; r++) {
        for (let c = 0; c < width; c++) {
            const base = r * q.rowBytes;
            let value: number;
            if (q.format === 'int8-signed') {
                value = (data[base + c] << 24) >> 24;
            } else {
                const nibble = (data[base + (c >> 1)] >> ((c & 1) * 4)) & 15;
                value = q.format === 'int4-offset' ? nibble - 8 : (nibble << 28) >> 28;
            }
            out[offset++] = value * factors[r * q.groups + Math.floor(c / q.groupSize)];
        }
    }
}

function upload(gpu: WebGPUBackend, buffer: GPUBuffer, data: Uint8Array, transfer: number) {
    for (let i = 0; i < data.length; i += transfer) {
        const part = data.subarray(i, i + transfer);
        if (part.length % 4) {
            const aligned = new Uint8Array(Math.ceil(part.length / 4) * 4);
            aligned.set(part);
            gpu.queue.writeBuffer(buffer, i, aligned);
        } else {
            gpu.queue.writeBuffer(buffer, i, part);
        }
    }
}

function createQuantized(
    gpu: WebGPUBackend, values: Float32Array|number[]|PackedWeight|Tensor,
    shape: [number, number], dtype: 'float16'|'float32',
    storage: WeightOptions['storage'], q: QuantSpec, limit: number, transfer: number
) {
    const [rows, width] = shape;
    const source = values instanceof Tensor ? values : undefined;
    const array = values instanceof Float32Array || Array.isArray(values) ? values : undefined;
    const raw = !source && !array ? packedBytes(values as PackedWeight, q, rows) : undefined;
    if (array && array.length !== rows * width) invalid('Data length does not match shape.');
    if (source && (source.isDisposed || !gpu.tensorMap.has(source.dataId))) {
        invalid('Expected a live WebGPU tensor.');
    }
    const original = source && gpu.tensorMap.get(source.dataId).storage;
    if (original?.quant) invalid('Dequantize before changing quantization.');
    const deviceLimit = Math.min(gpu.device.limits.maxBufferSize,
        gpu.device.limits.maxStorageBufferBindingSize);
    // Each chunk owns two separate bindings. The temporary float upload also
    // has to fit the device when encoding a CPU array.
    const capacity = width ? Math.min(
        Math.floor(limit / Math.max(q.rowBytes, q.scaleRowBytes)),
        Math.floor(0xffffffff / width),
        array ? Math.floor(deviceLimit / (width * 4)) : rows
    ) : rows;
    const step = storage.layout === 'contiguous' ? rows : Math.min(rows, storage.chunkRows ?? capacity);
    if (width && rows && (!step || step > capacity)) {
        throw new TensorEdgeError('TE_BUFFER_LIMIT_EXCEEDED', 'quantize',
            'Reduce chunkRows or raise maxBufferBytes.', {shape, limit, capacity});
    }
    if (original && original.chunks.length > 1 && storage.layout === 'contiguous') {
        invalid('Split input requires split output.');
    }
    const split = storage.layout === 'chunked' || step < rows || original?.chunks.length > 1;
    const store = new RowStorage(gpu, dtype, split ? 'chunked' : 'contiguous',
        transfer, shape.slice(), q);
    const acquire = (length: number) => gpu.bufferManager.acquireBuffer(
        Math.ceil(length / 4) * 4,
        GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST);
    try {
        if (source && !original && source.size) gpu.uploadToGPU(source.dataId);
        let index = 0;
        let first = 0;
        for (let row = 0; width && row < rows;) {
            const current = original?.chunks[index];
            const end = current ? first + current.elements / width : rows;
            const n = Math.min(step, end - row);
            const chunk: Chunk = {buffer: acquire(n * q.rowBytes), elements: n * width};
            store.chunks.push(chunk);
            const scales = chunk.scales = acquire(n * q.scaleRowBytes);
            if (raw) {
                upload(gpu, chunk.buffer, raw.packed.subarray(row * q.rowBytes,
                    (row + n) * q.rowBytes), transfer);
                upload(gpu, scales, raw.scales.subarray(row * q.scaleRowBytes,
                    (row + n) * q.scaleRowBytes), transfer);
            } else {
                let temp: GPUBuffer|undefined;
                try {
                    let input: GPUBuffer;
                    if (array) {
                        const start = row * width;
                        const stop = start + n * width;
                        const part = array instanceof Float32Array ?
                            array.subarray(start, stop) : new Float32Array(array.slice(start, stop));
                        if (!part.every(Number.isFinite)) invalid('Expected finite weights.', {row});
                        input = temp = acquire(part.byteLength);
                        upload(gpu, input, new Uint8Array(part.buffer, part.byteOffset, part.byteLength), transfer);
                    } else {
                        input = current?.buffer ?? gpu.tensorMap.get(source!.dataId).resource as GPUBuffer;
                    }
                    const offset = array ? 0 : (row - first) * width;
                    const half = source?.dtype === 'float16';
                    gpu.convertWeight('scale', q, half, [input, scales], n, width, offset);
                    gpu.convertWeight('pack', q, half, [input, scales, chunk.buffer], n, width, offset);
                } finally {
                    if (temp) gpu.bufferManager.releaseBuffer(temp, false);
                }
            }
            row += n;
            if (row === end) {
                first = end;
                index++;
            }
        }
        return gpu.registerWeight(store);
    } catch (error) {
        store.release();
        throw error;
    }
}

/** Checks whether a live tensor uses managed quantized storage on the active WebGPU backend. */
export function isQuantized(t: Tensor): boolean {
    const gpu = active();
    return !t.isDisposed && gpu.tensorMap.has(t.dataId) && !!gpu.tensorMap.get(t.dataId).storage?.quant;
}

/**
 * Quantizes a live rank-2 WebGPU tensor on the GPU. The source remains caller-owned.
 * @param t Unquantized float32 or float16 matrix.
 * @param config Choose int8-signed, int4-signed or int4-offset explicitly.
 * @returns A new managed matrix with the original logical dtype.
 */
export function quantize(t: Tensor, config: QuantizationOptions & {
    format: QuantFormat;
    storage?: Omit<WeightOptions['storage'], 'format'|'quantization'>;
}): Tensor {
    if (engine().isTapeOn()) invalid('Quantize outside the tape or use fakeQuantize for QAT.');
    options(config, ['format', 'groupSize', 'scaleDtype', 'storage']);
    const {format, groupSize, scaleDtype, storage = {}} = config;
    options(storage, ['layout', 'residency', 'maxBufferBytes', 'transferBytes', 'chunkRows']);
    if (t.dtype !== 'float16' && t.dtype !== 'float32') invalid('Expected float16 or float32.');
    return createWeight(t, t.shape as [number, number], {
        dtype: t.dtype, storage: {...storage, format, quantization: {groupSize, scaleDtype}}
    });
}

/**
 * Expands a quantized weight into a dense tensor. Budget for the full output.
 * @param t A live quantized WebGPU matrix.
 * @param config Optional destination dtype.
 * @returns A new tensor owned by the caller.
 */
export function dequantize(t: Tensor, config: {dtype?: 'float16'|'float32'} = {}): Tensor {
    if (engine().isTapeOn()) invalid('Dequantize frozen weights before recording gradients.');
    options(config, ['dtype']);
    if (!isQuantized(t)) invalid('Expected a live quantized weight.');
    const gpu = active();
    const store = gpu.tensorMap.get(t.dataId).storage!;
    const {dtype = store.dtype} = config;
    if (dtype !== 'float32' && (dtype !== 'float16' || !gpu.device.features.has('shader-f16'))) {
        throw new TensorEdgeError('TE_DTYPE_UNSUPPORTED', 'dequantize', 'Check dtype and shader-f16.', {dtype});
    }
    const size = Math.ceil(t.size * util.bytesPerElement(dtype) / 4) * 4;
    const limit = Math.min(gpu.device.limits.maxBufferSize, gpu.device.limits.maxStorageBufferBindingSize);
    if (size > limit) {
        throw new TensorEdgeError('TE_BUFFER_LIMIT_EXCEEDED', 'dequantize',
            'Expansion needs a single output buffer. Use fused MatMul or Gather.', {size, limit});
    }
    const result = gpu.makeTensorInfo(t.shape.slice(), dtype, t.size ? undefined : new Float32Array(0));
    try {
        if (t.size) {
            gpu.uploadToGPU(result.dataId);
            const out = gpu.tensorMap.get(result.dataId).resource as GPUBuffer;
            const width = t.shape[1];
            let start = 0;
            for (const chunk of store.chunks) {
                gpu.convertWeight('expand', store.quant!, dtype === 'float16',
                    [chunk.buffer, chunk.scales!, out], chunk.elements / width, width, start);
                start += chunk.elements;
            }
        }
        return engine().makeTensorFromTensorInfo(result, gpu);
    } catch (error) {
        gpu.disposeData(result.dataId);
        throw error;
    }
}

/**
 * Create a model-local CPU LRU for immutable, numbered rows. All owners
 * share maxCPUCacheBytes with paged weights. Only payload bytes are charged.
 * Use one instance per source and layout. Call clear() on model disposal.
 * @param maxBytes Local payload ceiling, in multiples of four. Zero disables.
 */
export function createRowCache(maxBytes: number) {
    bytes('maxBytes', maxBytes, true);
    const pool = cachePools(active().bufferManager).cpu;
    const rows = new Map<number, Uint8Array>();
    const owner = {
        limits: {cpu: maxBytes, gpu: 0},
        sizes: {cpu: 0, gpu: 0},
        stats: {evictions: 0, hits: 0, misses: 0}
    };

    function validate(id: number, parts: Uint8Array[]) {
        if (!Number.isSafeInteger(id) || id < 0 || !parts.length ||
            parts.some(part => !(part instanceof Uint8Array) || !part.byteLength)) {
            throw new TensorEdgeError('TE_STORAGE_CONFIG', 'rowCache',
                'Expected a non-negative row ID and nonempty Uint8Array parts.');
        }
        return parts.reduce((sum, part) => sum + part.byteLength, 0);
    }

    return {
        /** Copy an existing row into caller-owned views. A miss leaves them untouched. */
        readInto(id: number, ...parts: Uint8Array[]): boolean {
            const size = validate(id, parts);
            const row = rows.get(id);
            if (!row) {
                owner.stats.misses++;
                return false;
            }
            if (size !== row.byteLength) {
                throw new TensorEdgeError('TE_STORAGE_CONFIG', 'rowCache',
                    'Destination size differs from stored row.', {id, size, expected: row.byteLength});
            }
            pool.touch(row);
            owner.stats.hits++;
            let offset = 0;
            for (const part of parts) {
                part.set(row.subarray(offset, offset + part.byteLength));
                offset += part.byteLength;
            }
            return true;
        },

        /** Copy a complete row once. Existing immutable IDs keep their original bytes. */
        put(id: number, ...parts: Uint8Array[]) {
            const size = validate(id, parts);
            if (size > maxBytes || rows.has(id)) return;
            const row = new Uint8Array(size);
            let offset = 0;
            for (const part of parts) {
                row.set(part, offset);
                offset += part.byteLength;
            }
            rows.set(id, row);
            pool.add(row, {owner, bytes: size, release: () => { rows.delete(id); }});
        },

        /** Snapshot cumulative counts. Clearing rows does not reset counters. */
        info() {
            return {...owner.stats, rows: rows.size, bytes: owner.sizes.cpu, maxBytes};
        },

        /** Release this owner's rows only. */
        clear() {
            pool.clear(owner);
        }
    };
}
