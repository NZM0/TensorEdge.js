import {backend, engine, gather, getBackend, matMul, tensor, tensor1d, Tensor, util} from '@tensorflow/tfjs-core';
import type {WebGPUBackend} from './backend_webgpu';
import {getPrecision} from './precision';
import {decodeHalf} from './half_program';
import {RowStorage, weight} from './storage';
import {TensorEdgeError} from './storage_error';
import {cachePools} from './weight_cache';
import {Archive, entries, Entry, OpenOptions} from './weight_formats';
import {DataSource, Input, ioError} from './weight_io';

/** Metadata for one named weight. Quantization fields are absent for floating weights. */
export interface WeightInfo {
    name: string;
    shape: number[];
    dtype: 'float32'|'float16';
    format: string;
    byteLength: number;
    groupSize?: number;
    scaleDtype?: 'float32'|'float16'|'bfloat16';
}

/** Logical dtype, placement, chunking and cache options for one weight. */
export interface LoadOptions {
    dtype?: 'float32'|'float16';
    storage?: {
        residency?: 'resident'|'paged'|'streaming';
        maxBufferBytes?: number;
        transferBytes?: number;
        layout?: 'auto'|'chunked'|'contiguous';
        chunkRows?: number;
        cache?: {cpuBytes?: number, gpuBytes?: number, policy?: 'lru'};
    };
}

type IDs = number[]|Int32Array;
type Row = {packed: Uint8Array, scales?: Uint8Array};
const aligned = (n: number) => Math.ceil(n / 4) * 4;

function config(message: string, details = {}): never {
    throw new TensorEdgeError('TE_STORAGE_CONFIG', 'Weight', message, details);
}

function normalize(gpu: WebGPUBackend, entry: Entry, opt: LoadOptions, resident: boolean) {
    const {dtype = entry.dtype, storage = {}} = opt;
    const pool = gpu.bufferManager;
    const {residency = resident ? 'resident' : 'paged', transferBytes = pool.transferBytes,
        maxBufferBytes = pool.maxBufferBytes, layout = 'auto', chunkRows, cache = {}} = storage;
    const {cpuBytes = Number.MAX_SAFE_INTEGER, gpuBytes = Number.MAX_SAFE_INTEGER, policy = 'lru'} = cache;
    if (Object.keys(opt).some(k => !['dtype', 'storage'].includes(k)) ||
        Object.keys(storage).some(k => !['residency', 'transferBytes', 'maxBufferBytes', 'layout',
            'chunkRows', 'cache'].includes(k)) ||
        Object.keys(cache).some(k => !['cpuBytes', 'gpuBytes', 'policy'].includes(k)) ||
        !['resident', 'paged', 'streaming'].includes(residency) || policy !== 'lru' ||
        !['auto', 'chunked', 'contiguous'].includes(layout) ||
        ![cpuBytes, gpuBytes].every(n => Number.isSafeInteger(n) && n >= 0) ||
        ![transferBytes, maxBufferBytes].every(n => Number.isSafeInteger(n) && n >= 4 && n % 4 === 0) ||
        (chunkRows !== undefined && (layout === 'contiguous' || !Number.isSafeInteger(chunkRows) || chunkRows < 1))) {
        config('Invalid storage options.', {name: entry.name});
    }
    if (dtype !== 'float32' && (dtype !== 'float16' || !gpu.device.features.has('shader-f16'))) {
        throw new TensorEdgeError('TE_DTYPE_UNSUPPORTED', 'Weight', 'Check shader-f16 or select float32.', {dtype});
    }
    return {dtype, residency, transferBytes, maxBufferBytes, layout, chunkRows, cpuBytes, gpuBytes};
}

function floats(format: string, data: Uint8Array) {
    if (format === 'float32') return new Float32Array(data.buffer, data.byteOffset, data.length / 4);
    if (format === 'float16') return decodeHalf(data.slice().buffer, data.length / 2);
    const words = new Uint16Array(data.buffer, data.byteOffset, data.length / 2);
    const bits = new Uint32Array(words.length);
    for (let i = 0; i < words.length; i++) bits[i] = words[i] << 16;
    return new Float32Array(bits.buffer);
}

function validateScales(bytes: Uint8Array, type: string, offset: number) {
    const data = new DataView(bytes.buffer, bytes.byteOffset, bytes.length);
    const stride = type === 'float32' ? 4 : 2;
    for (let i = 0; i < bytes.length; i += stride) {
        if (data.getUint16(i + stride - 2, true) >= (type === 'float16' ? 0x7c00 : 0x7f80)) {
            ioError('Invalid scale.', {offset: offset + i});
        }
    }
}

class SharedWeight {
    readonly cpu = new Map<number, Row>();
    readonly gpuRows = new Map<number, Tensor>();
    readonly pending = new Map<number, Promise<Row>>();
    readonly stats = {cpuHits: 0, gpuHits: 0, misses: 0, sharedReads: 0, evictions: 0,
        bytesRead: 0, bytesUploaded: 0, reads: 0};
    readonly sizes = {cpu: 0, gpu: 0};
    readonly limits: {cpu: number, gpu: number};
    private loading?: Promise<Tensor>;
    private resident?: Tensor;
    private generation = 0;
    closed = false;
    refs = 0;
    constructor(readonly gpu: WebGPUBackend, readonly entry: Entry,
                readonly opt: ReturnType<typeof normalize>) {
        const enabled = opt.residency === 'paged';
        this.limits = {cpu: enabled ? opt.cpuBytes : 0, gpu: enabled ? opt.gpuBytes : 0};
    }

    check(generation = this.generation) {
        if (this.closed || generation !== this.generation || getBackend() !== 'webgpu' || backend() !== this.gpu) {
            throw new TensorEdgeError('TE_WEIGHT_INACTIVE', 'Weight',
                'Weight closed, evicted during use, or backend changed.', {name: this.entry.name});
        }
    }

    evict() {
        this.generation++;
        this.pending.clear();
        const pool = cachePools(this.gpu.bufferManager);
        pool.cpu.clear(this);
        pool.gpu.clear(this);
        this.resident?.dispose();
        this.resident = undefined;
        this.loading = undefined;
    }

    async read(src: DataSource, offset: number, n: number) {
        const generation = this.generation;
        const data = new Uint8Array(n);
        for (let i = 0; i < n; i += this.opt.transferBytes) {
            const length = Math.min(this.opt.transferBytes, n - i);
            const block = await src.read(offset + i, length);
            this.check(generation);
            data.set(new Uint8Array(block), i);
            this.stats.bytesRead += length;
            this.stats.reads++;
        }
        return data;
    }

    // No full-matrix CPU allocation. Conversion uses bounded staging blocks.
    private async upload(dst: GPUBuffer, src: DataSource, offset: number, n: number, scale = false) {
        const {dtype, transferBytes} = this.opt;
        const {quant, format} = this.entry;
        const convert = !quant && format !== dtype;
        const input = format === 'float32' ? 4 : 2;
        const output = dtype === 'float32' ? 4 : 2;
        const step = convert ? Math.max(8, Math.floor(transferBytes / 8) * 8) : transferBytes;
        let pos = 0;
        for (let i = 0; i < n; i += step) {
            const bytes = await this.read(src, offset + i, Math.min(n - i, step));
            if (scale) validateScales(bytes, quant!.scaleDtype, offset + i);
            let out = bytes;
            if (convert) {
                const values = floats(format, bytes);
                out = new Uint8Array(dtype === 'float32' ? values.buffer : util.binary16Bits(values).buffer);
                if (out.length !== bytes.length / input * output) ioError('Conversion length mismatch.');
            }
            if (out.length % 4) {
                const padded = new Uint8Array(aligned(out.length));
                padded.set(out);
                out = padded;
            }
            for (let j = 0; j < out.length; j += transferBytes) {
                this.gpu.queue.writeBuffer(dst, pos + j, out.subarray(j, j + transferBytes));
            }
            pos += out.length;
            this.stats.bytesUploaded += out.length;
        }
    }

    private async build(first = 0, rows = this.entry.rows) {
        const {gpu, entry, opt} = this;
        const {shape, packed, quant, width, rowBytes, scales} = entry;
        if (shape.length !== 2) {
            const bytes = await this.read(packed, 0, packed.byteLength);
            return tensor(floats(entry.format, bytes), shape.slice(), opt.dtype);
        }
        const limit = Math.min(opt.maxBufferBytes, gpu.device.limits.maxBufferSize,
            gpu.device.limits.maxStorageBufferBindingSize);
        const stride = quant ? rowBytes : width * util.bytesPerElement(opt.dtype);
        const capacity = width ? Math.floor(limit / Math.max(stride, quant?.scaleRowBytes ?? 0)) : rows;
        const step = opt.layout === 'contiguous' ? rows : Math.min(rows, opt.chunkRows ?? capacity);
        if (rows && width && (step < 1 || step > capacity)) {
            throw new TensorEdgeError('TE_BUFFER_LIMIT_EXCEEDED', 'load', 'Reduce chunkRows or increase maxBufferBytes.',
                {name: entry.name, capacity, limit});
        }
        const store = new RowStorage(gpu, opt.dtype, step < rows || opt.layout === 'chunked' ?
            'chunked' : 'contiguous', opt.transferBytes, [rows, width], quant);
        const alloc = (size: number) => gpu.bufferManager.acquireBuffer(aligned(size),
            GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST);
        try {
            for (let r = 0; width && r < rows; r += step) {
                const n = Math.min(rows - r, step);
                const chunk = {buffer: alloc(n * stride), elements: n * width, scales: undefined as GPUBuffer};
                store.chunks.push(chunk);
                await this.upload(chunk.buffer, packed, (first + r) * rowBytes, n * rowBytes);
                if (quant) {
                    const bytes = n * quant.scaleRowBytes;
                    chunk.scales = alloc(bytes);
                    await this.upload(chunk.scales, scales!, (first + r) * quant.scaleRowBytes, bytes, true);
                }
            }
            return gpu.registerWeight(store);
        } catch (error) {
            store.release();
            throw error;
        }
    }

    async load() {
        const generation = this.generation;
        if (!this.loading) {
            this.loading = this.build().then(t => {
                if (generation !== this.generation || this.closed) {
                    t.dispose();
                    this.check(generation);
                }
                this.resident = t;
                return t;
            }).catch(error => {
                if (generation === this.generation) this.loading = undefined;
                throw error;
            });
        }
        const t = await this.loading;
        this.check(generation);
        return t.clone();
    }

    async multiply(x: Tensor) {
        const {gpu, entry, opt} = this;
        const {rows, width, quant} = entry;
        if (entry.shape.length !== 2 || x.rank !== 2 || x.dtype !== opt.dtype ||
            x.shape[1] !== width || x.isDisposed || !gpu.tensorMap.has(x.dataId) ||
            gpu.tensorMap.get(x.dataId).storage) {
            config('Expected a standard [batch, width] WebGPU tensor of matching dtype.');
        }
        const input = x.clone();
        try {
            if (opt.residency === 'resident' || this.resident || !x.size || !rows) {
                const w = await this.load();
                try { return matMul(input, w, false, true); } finally { w.dispose(); }
            }
            // Stream output columns into one GPU result. Never read partial sums
            // back to the host or wait for the GPU queue between weight tiles.
            const generation = this.generation;
            const mixed = getPrecision().auto;
            const size = util.bytesPerElement(opt.dtype);
            const limit = Math.min(gpu.device.limits.maxBufferSize, gpu.device.limits.maxStorageBufferBindingSize);
            const stride = quant ? Math.max(quant.rowBytes, quant.scaleRowBytes) : width * size;
            const capacity = Math.floor(Math.min(opt.maxBufferBytes, limit) / stride);
            const step = Math.min(rows, opt.layout === 'contiguous' ? rows : opt.chunkRows ?? capacity);
            if (!step || step > capacity || aligned(input.shape[0] * rows * size) > limit) {
                throw new TensorEdgeError('TE_BUFFER_LIMIT_EXCEEDED', 'Weight.matMul',
                    'Reduce the batch or chunkRows.', {limit, capacity, step});
            }
            const result = gpu.makeTensorInfo([input.shape[0], rows], opt.dtype);
            try {
                for (let first = 0; first < rows; first += step) {
                    const tile = await this.build(first, Math.min(step, rows - first));
                    try {
                        this.check(generation);
                        gpu.runStorage(tile, input, false, mixed, {result, first});
                    } finally {
                        tile.dispose();
                    }
                }
                return engine().makeTensorFromTensorInfo(result, gpu);
            } catch (error) {
                gpu.disposeData(result.dataId);
                throw error;
            }
        } finally {
            input.dispose();
        }
    }

    private async interval(first: number, count: number) {
        const {packed, scales, rowBytes, quant} = this.entry;
        const stride = quant?.scaleRowBytes ?? 0;
        const [data, factors] = await Promise.all([
            this.read(packed, first * rowBytes, count * rowBytes),
            scales && this.read(scales, first * stride, count * stride)
        ]);
        if (factors) validateScales(factors, quant!.scaleDtype, first * stride);
        return Array.from({length: count}, (_, i) => ({
            packed: data.slice(i * rowBytes, (i + 1) * rowBytes),
            scales: factors?.slice(i * stride, (i + 1) * stride)
        }));
    }

    private fetch(ids: number[]) {
        const pool = cachePools(this.gpu.bufferManager).cpu;
        const jobs = new Map<number, Promise<Row>>();
        const missing: number[] = [];
        for (const id of ids) {
            const row = this.cpu.get(id);
            const job = this.pending.get(id);
            if (row) {
                this.stats.cpuHits++;
                pool.touch(row);
                jobs.set(id, Promise.resolve(row));
            } else if (job) {
                this.stats.sharedReads++;
                jobs.set(id, job);
            } else {
                this.stats.misses++;
                missing.push(id);
            }
        }
        const generation = this.generation;
        const lanes: Promise<void>[] = [];
        let turn = 0;
        for (let a = 0; a < missing.length;) {
            let b = a + 1;
            while (b < missing.length && missing[b] === missing[b - 1] + 1) b++;
            const first = missing[a];
            const count = b - a;
            const lane = turn++ % 4;
            const group = (lanes[lane] ?? Promise.resolve()).then(() => {
                this.check(generation);
                return this.interval(first, count);
            });
            lanes[lane] = group.then((): void => undefined, (): void => undefined);
            for (let i = a; i < b; i++) {
                const id = missing[i];
                const index = i - a;
                const job = group.then(rows => {
                    this.check(generation);
                    const row = rows[index];
                    this.cpu.set(id, row);
                    pool.add(row, {owner: this, bytes: row.packed.length + (row.scales?.length ?? 0),
                        release: () => { this.cpu.delete(id); }});
                    return row;
                }).finally(() => {
                    if (generation === this.generation) this.pending.delete(id);
                });
                this.pending.set(id, job);
                jobs.set(id, job);
            }
            a = b;
        }
        return Promise.all(ids.map(id => jobs.get(id)!));
    }

    private materialize(rows: Row[]) {
        const {entry, opt} = this;
        const {quant, width, rowBytes} = entry;
        const packed = new Uint8Array(rows.length * rowBytes);
        const scales = new Uint8Array(rows.length * (quant?.scaleRowBytes ?? 0));
        rows.forEach((row, i) => {
            packed.set(row.packed, i * rowBytes);
            if (row.scales) scales.set(row.scales, i * quant!.scaleRowBytes);
        });
        const storage = {maxBufferBytes: opt.maxBufferBytes, transferBytes: opt.transferBytes};
        const t = weight(quant ? {packed, scales} : floats(entry.format, packed), [rows.length, width], {
            dtype: opt.dtype,
            storage: quant ? {...storage, format: quant.format, quantization: {
                groupSize: quant.groupSize, scaleDtype: quant.scaleDtype
            }} : storage
        });
        this.stats.bytesUploaded += this.gpu.tensorMap.get(t.dataId).storage!.info(t.shape).allocatedBytes;
        return t;
    }

    async prepare(ids: number[], warmOnly = false) {
        const {gpu, entry, opt} = this;
        const generation = this.generation;
        if (entry.shape.length !== 2 || ids.some(n => !Number.isSafeInteger(n) || n < 0 || n >= entry.rows)) {
            config('Expected valid matrix row IDs.', {name: entry.name, rows: entry.rows});
        }
        if (opt.residency === 'resident' || this.resident) return {tensor: await this.load(), indices: ids};
        const unique = Array.from(new Set(ids)).sort((a, b) => a - b);
        const positions = new Map(unique.map((id, i) => [id, i]));
        const indices = ids.map(id => positions.get(id)!);
        if (!this.limits.gpu || !gpu.bufferManager.maxGPUCacheBytes || !entry.width || !ids.length) {
            const rows = await this.fetch(unique);
            this.check(generation);
            if (warmOnly) return undefined;
            return {tensor: this.materialize(rows), indices};
        }
        const pool = cachePools(gpu.bufferManager).gpu;
        const store = new RowStorage(gpu, opt.dtype, 'chunked', opt.transferBytes,
            [unique.length, entry.width], entry.quant);
        const missing: number[] = [];
        const attach = (id: number, t: Tensor) => {
            const chunk = gpu.tensorMap.get(t.dataId).storage!.chunks[0];
            store.chunks[positions.get(id)!] = {...chunk, retained: t.clone()};
        };
        try {
            for (const id of unique) {
                const cached = this.gpuRows.get(id);
                if (!cached) { missing.push(id); continue; }
                this.stats.gpuHits++;
                pool.touch(cached);
                attach(id, cached);
            }
            const rows = await this.fetch(missing);
            this.check(generation);
            missing.forEach((id, i) => {
                const cached = this.gpuRows.get(id);
                if (cached) {
                    pool.touch(cached);
                    attach(id, cached);
                    return;
                }
                const t = this.materialize([rows[i]]);
                const bytes = gpu.tensorMap.get(t.dataId).storage!.info(t.shape).allocatedBytes;
                this.gpuRows.set(id, t);
                attach(id, t);
                pool.add(t, {owner: this, bytes, release: () => {
                    this.gpuRows.delete(id);
                    t.dispose();
                }});
            });
            return {tensor: gpu.registerWeight(store), indices};
        } catch (error) {
            store.chunks.forEach(c => c.retained?.dispose());
            throw error;
        }
    }
}

/** An asynchronous weight handle. Dispose each handle independently of tensors it returns. */
export class Weight {
    private disposed = false;
    constructor(private readonly state: SharedWeight) { state.refs++; }

    get name() { return this.state.entry.name; }
    get shape() { return this.state.entry.shape.slice(); }
    get format() { return this.state.entry.format; }
    get dtype() { return this.state.opt.dtype; }
    get byteLength() {
        const {packed, scales} = this.state.entry;
        return packed.byteLength + (scales?.byteLength ?? 0);
    }
    private check() {
        if (this.disposed) config('Weight already disposed.');
        this.state.check();
    }
    /** Returns row counts, byte usage and I/O counters for the shared weight state. */
    cacheInfo() {
        return {...this.state.stats, cpuBytes: this.state.sizes.cpu, gpuBytes: this.state.sizes.gpu,
            cpuRows: this.state.cpu.size, gpuRows: this.state.gpuRows.size};
    }
    /** Materializes the complete weight and returns a caller-owned tensor. */
    async load() {
        this.check();
        return this.state.load();
    }
    /**
     * Computes x times the transposed weight, streaming tiles when needed.
     * @param x Ordinary rank-2 WebGPU tensor with matching dtype and width.
     * @param options transposeWeight must be true if specified.
     * @returns A caller-owned output tensor. GPU execution may still be pending.
     */
    async matMul(x: Tensor, options: {transposeWeight?: boolean} = {}) {
        this.check();
        if (options.transposeWeight !== undefined && options.transposeWeight !== true) {
            config('Only x times transposed weight is supported.');
        }
        return this.state.multiply(x);
    }
    /** Prepares rows and remapped indices. Dispose the returned pair after use. */
    async prepare({rows}: {rows: IDs}) {
        this.check();
        const prepared = (await this.state.prepare(Array.from(rows)))!;
        const indices = tensor1d(prepared.indices, 'int32');
        return {tensor: prepared.tensor, indices, dispose() {
            indices.dispose();
            prepared.tensor.dispose();
        }};
    }
    /** Loads selected rows in request order, including duplicates. Dispose the returned tensor. */
    async gather(rows: IDs) {
        const prepared = await this.prepare({rows});
        try {
            return gather(prepared.tensor, prepared.indices);
        } finally {
            prepared.dispose();
        }
    }
    /** Warms weight storage. Pass row IDs for a nonresident handle. Cache eviction remains possible. */
    async prefetch(rows?: IDs) {
        this.check();
        if (rows === undefined) {
            if (this.state.opt.residency !== 'resident') config('Pass row IDs for paged prefetch.');
            (await this.load()).dispose();
        } else {
            const ready = await this.state.prepare(Array.from(rows), true);
            ready?.tensor.dispose();
        }
    }
    /** Evicts storage shared by matching handles and invalidates pending work. */
    evict() {
        this.check();
        this.state.evict();
    }
    /** Releases this handle. The last handle evicts its shared state. */
    dispose() {
        if (!this.disposed && --this.state.refs === 0) {
            this.state.closed = true;
            this.state.evict();
        }
        this.disposed = true;
    }
}

/** Weight directory returned by openWeights. Dispose after the last lookup. */
export class WeightModel {
    private states = new Map<string, SharedWeight>();
    private loaded = new Map<string, Weight>();
    private disposed = false;
    constructor(private readonly records: Map<string, Entry>) {}
    /** Lists the registered weight names. */
    keys() { return Array.from(this.records.keys()); }
    private get(name: string) {
        if (this.disposed) config('Model already disposed.');
        const entry = this.records.get(name);
        if (!entry) ioError('Unknown weight.', {name});
        return entry;
    }
    /** Reads metadata without loading the matrix payload. */
    info(name: string): WeightInfo {
        const e = this.get(name);
        return {name, shape: e.shape.slice(), dtype: e.dtype, format: e.format,
            byteLength: e.packed.byteLength + (e.scales?.byteLength ?? 0),
            groupSize: e.quant?.groupSize, scaleDtype: e.quant?.scaleDtype};
    }
    private handle(name: string, opt: LoadOptions, resident: boolean) {
        const entry = this.get(name);
        if (getBackend() !== 'webgpu') config('Select webgpu first.');
        const gpu = backend() as WebGPUBackend;
        const settings = normalize(gpu, entry, opt, resident);
        if (resident && settings.residency !== 'resident') config('Use open() for paged weights.');
        const key = JSON.stringify([name, settings]);
        let state = this.states.get(key);
        if (!state || state.closed) {
            state = new SharedWeight(gpu, entry, settings);
            this.states.set(key, state);
        }
        state.check();
        return {key, state};
    }
    /**
     * Opens a caller-owned handle. The default residency is paged.
     * @param name A name from keys().
     * @param opt Optional per-weight storage and logical dtype overrides.
     */
    async open(name: string, opt: LoadOptions = {}) {
        return new Weight(this.handle(name, opt, false).state);
    }
    /** Loads a complete resident tensor. Dispose both the tensor and the model when done. */
    async load(name: string, opt: LoadOptions = {}) {
        const {key, state} = this.handle(name, opt, true);
        if (!this.loaded.has(key)) this.loaded.set(key, new Weight(state));
        return this.loaded.get(key)!.load();
    }
    /** Releases internally cached handles. Explicitly opened handles remain caller-owned. */
    dispose() {
        if (this.disposed) return;
        this.disposed = true;
        for (const handle of this.loaded.values()) handle.dispose();
        this.loaded.clear();
        this.states.clear();
        this.records.clear();
    }
}

/**
 * Opens a weight directory for selective asynchronous loading.
 *
 * ```js
 * const model = await tf.openWeights('/model.safetensors');
 * try {
 *     const name = model.keys()[0];
 *     console.log(model.info(name));
 * } finally {
 *     model.dispose();
 * }
 * ```
 *
 * @param input Source or archive. HTTP sources must support exact byte ranges.
 * @param options Optional format, manifest and file mapping.
 * @returns A caller-owned WeightModel.
 */
export async function openWeights(input: Input|Archive, options: OpenOptions = {}) {
    try {
        return new WeightModel(await entries(input, options));
    } catch (error) {
        if (error instanceof TensorEdgeError) throw error;
        ioError(String(error));
    }
}

/**
 * Loads every entry into memory. Prefer openWeights for large models.
 * @param input Source or archive.
 * @param options Optional format, manifest and file mapping.
 * @returns Named tensors. Dispose every tensor after use.
 */
export async function loadWeights(input: Input|Archive, options: OpenOptions = {}) {
    const model = await openWeights(input, options);
    const output: Record<string, Tensor> = Object.create(null);
    try {
        for (const name of model.keys()) output[name] = await model.load(name);
        return output;
    } catch (error) {
        for (const tensor of Object.values(output)) tensor.dispose();
        throw error;
    } finally {
        model.dispose();
    }
}
