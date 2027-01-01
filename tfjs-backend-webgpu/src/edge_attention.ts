/** TensorEdge attention. Layout: [tokens, heads, width] or [batch, tokens, heads, width]. */
import {
    add, backend, concat, engine, getBackend, keep, matMul, mul, neg, pad, slice, registerGradient,
    registerKernel, reshape, softmax, split, sub, sum, Tensor, tensor2d, tensor3d, tidy, transpose
} from '@tensorflow/tfjs-core';
import type {WebGPUBackend} from './backend_webgpu';
import type {WebGPUProgram} from './webgpu_program';

function device(): WebGPUBackend {
    if (getBackend() !== 'webgpu') throw Error('Select the WebGPU backend first.');
    return backend() as WebGPUBackend;
}

function dense(t: Tensor, gpu: WebGPUBackend, rank = 3) {
    if (!t || t.isDisposed || !t.size || t.rank !== rank || t.dtype !== 'float32' ||
        !gpu.tensorMap.has(t.dataId) || gpu.tensorMap.get(t.dataId).storage) {
        throw Error('Expected a live dense rank-' + rank + ' FP32 WebGPU tensor.');
    }
}

function options(value: object, keys: string[]) {
    if (!value || typeof value !== 'object' || Array.isArray(value) ||
        Object.keys(value).some(k => !keys.includes(k))) throw Error('Expected options: ' + keys.join(', '));
}

export interface RopeOptions {
    /** Precomputed per-token factors, [T,1,D], [1,T,1,D] or [B,T,1,D]. */
    cos: Tensor;
    sin: Tensor;
}

const ROTARY = 'TensorEdgeRotary';

/** Split-half rotary embedding. Use cos=1, sin=0 on dimensions left unchanged. */
export function rope(x: Tensor, factors: RopeOptions): Tensor {
    const gpu = device();
    const batched = x?.rank === 4;
    dense(x, gpu, batched ? 4 : 3);
    const [n, , d] = x.shape.slice(-3);
    const {cos, sin} = factors;
    for (const t of [cos, sin]) {
        dense(t, gpu, batched && t?.rank === 4 ? 4 : 3);
        const [tokens, heads, width] = t.shape.slice(-3);
        if (tokens !== n || heads !== 1 || width !== d || d % 2 ||
            (t.rank === 4 && t.shape[0] !== 1 && t.shape[0] !== x.shape[0])) {
            throw Error('RoPE requires even width and matching per-token factors.');
        }
    }
    if (cos.rank !== sin.rank || cos.shape[0] !== sin.shape[0]) {
        throw Error('RoPE requires matching cosine and sine shapes.');
    }
    return engine().runKernel<Tensor>(ROTARY, {x, cos, sin});
}

registerKernel({
    kernelName: ROTARY, backendName: 'webgpu',
    kernelFunc: ({backend, inputs}) => {
        const {x, cos, sin} = inputs;
        const [, h, d] = x.shape.slice(-3);
        const shared = x.shape.length === 4 && (cos.shape.length === 3 || cos.shape[0] === 1);
        const token = shared ? '(i / ' + (h * d) + ') % uniforms.aShape.y' : 'i / ' + (h * d);
        return (backend as WebGPUBackend).runWebGPUProgram({
            shaderKey: 'edge_rope_' + h + '_' + d + '_' + shared,
            outputShape: x.shape,
            dispatchLayout: {x: x.shape.map((_, i) => i)},
            dispatch: [Math.ceil(x.shape.reduce((a, b) => a * b, 1) / 128), 1, 1],
            workgroupSize: [128, 1, 1],
            variableNames: ['A', 'Cosine', 'Sine'],
            size: true,
            getUserCode: () => `
                fn main(i: i32) {
                    if (i >= uniforms.size) { return; }
                    let j = i % ${d};
                    let f = (${token}) * ${d} + j;
                    let b = A[i - j + (j + ${d / 2}) % ${d}];
                    setOutputAtIndex(i, A[i] * Cosine[f] + select(b, -b, j < ${d / 2}) * Sine[f]);
                }`
        }, [x, cos, sin], 'float32');
    }
});

function rotate(x: Tensor) {
    const [a, b] = split(x, 2, -1);
    return concat([neg(b), a], -1);
}

// Shared factors receive the sum over heads and over examples.
function factorGradient(product: Tensor, factor: Tensor) {
    const axes = [product.rank - 2];
    if (product.rank === 4 && (factor.rank === 3 || factor.shape[0] === 1)) axes.unshift(0);
    return reshape(sum(product, axes, true), factor.shape);
}

registerGradient({
    kernelName: ROTARY, inputsToSave: ['x', 'cos', 'sin'],
    gradFunc: (dy: Tensor, [x, cos, sin]) => ({
        x: () => sub(mul(dy, cos), rotate(mul(dy, sin))),
        cos: () => factorGradient(mul(dy, x), cos),
        sin: () => factorGradient(mul(dy, rotate(x)), sin)
    })
});

export interface AttentionOptions {
    /** Default true. With false every query sees all available keys. */
    causal?: boolean;
    /** Absolute position of the first query. Defaults to key count minus query count. */
    start?: number;
    /** Maximum visible keys per causal query, including itself. */
    windowSize?: number;
    /** Multiply dot products before softmax. Defaults to 1/sqrt(width). */
    scale?: number;
}

function bounds(q: Tensor, length: number, heads: number, width: number, config: AttentionOptions) {
    options(config, ['causal', 'start', 'windowSize', 'scale']);
    const [n, h, d] = q.shape.slice(-3);
    const {causal = true, start = causal ? length - n : 0, windowSize = length,
        scale = 1 / Math.sqrt(d)} = config;
    if (!length || h % heads || d !== width || typeof causal !== 'boolean' ||
        !Number.isSafeInteger(start) || start < 0 || (causal && start + n > length) ||
        (!causal && (config.start !== undefined || config.windowSize !== undefined)) ||
        !Number.isSafeInteger(windowSize) || windowSize < 1 ||
        typeof scale !== 'number' || !Number.isFinite(Math.fround(scale))) {
        throw Error('Invalid attention heads, width, scale, window or query position.');
    }
    return {causal, start, span: Math.min(length, windowSize), scale: Math.fround(scale)};
}

export interface TrainingAttentionOptions extends AttentionOptions {
    /** Valid token counts for right-padded batched self-attention. Padded query rows return zero. */
    lengths?: readonly number[];
}

/** Differentiable MHA, GQA and MQA. Batch and KV heads form independent matMul groups. */
export function attention(q: Tensor, k: Tensor, v: Tensor, config: TrainingAttentionOptions = {}): Tensor {
    const gpu = device();
    const batched = q?.rank === 4;
    const rank = batched ? 4 : 3;
    for (const t of [q, k, v]) dense(t, gpu, rank);
    if ((batched && q.shape[0] !== k.shape[0]) || k.shape.some((size, i) => size !== v.shape[i])) {
        throw Error('Attention batch or K/V shape mismatch.');
    }
    const batch = batched ? q.shape[0] : 1;
    const [n, h, d] = q.shape.slice(-3);
    const [length, heads, width] = k.shape.slice(-3);
    options(config, ['causal', 'start', 'windowSize', 'scale', 'lengths']);
    const {lengths, ...common} = config;
    const {causal, start, span, scale} = bounds(q, length, heads, width, common);
    if (lengths !== undefined && (!batched || n !== length || !Array.isArray(lengths) ||
        lengths.length !== batch || !Array.from(lengths).every(x => Number.isSafeInteger(x) && x > 0 && x <= n))) {
        throw Error('Expected one positive valid length per batch item for padded self-attention.');
    }
    return tidy(() => {
        const perm = batched ? [0, 2, 1, 3] : [1, 0, 2];
        const keys = (x: Tensor) => batched ?
            reshape(transpose(x, perm), [batch * heads, length, d]) : transpose(x, perm);
        const grouped = reshape(transpose(q, perm), [batch * heads, h / heads * n, d]);
        let logits = mul(matMul(grouped, keys(k), false, true), scale);
        let valid: Tensor|undefined;
        if (causal || lengths) {
            const copies = lengths ? batch : 1;
            const mask = new Float32Array(copies * n * length);
            const rows = lengths ? new Float32Array(batch * n) : undefined;
            for (let b = 0; b < copies; b++) {
                const count = lengths ? lengths[b] : length;
                for (let i = 0; i < n; i++) {
                    const row = b * n + i;
                    const offset = row * length;
                    if (rows && i >= count) {
                        // A fully masked softmax would be NaN. Leave key zero visible
                        // and zero out the corresponding context and adjoint below.
                        mask.fill(-Infinity, offset + 1, offset + length);
                        continue;
                    }
                    if (rows) rows[row] = 1;
                    const end = causal ? start + i + 1 : count;
                    if (causal) mask.fill(-Infinity, offset, offset + Math.max(0, end - span));
                    mask.fill(-Infinity, offset + end, offset + length);
                }
            }
            if (rows) {
                const bias = tensor3d(mask, [batch, 1, n * length]);
                logits = reshape(add(reshape(logits, [batch, h, n * length]), bias), logits.shape);
                valid = tensor3d(rows, [batch, 1, n]);
            } else {
                logits = reshape(add(reshape(logits, [batch * h, n, length]),
                    tensor2d(mask, [n, length])), logits.shape);
            }
        }
        const context = matMul(softmax(logits), keys(v));
        const output = transpose(reshape(context, batched ? [batch, h, n, d] : [h, n, d]), perm);
        return valid ? mul(output, reshape(valid, [batch, n, 1, 1])) : output;
    });
}

export interface KVCacheOptions {
    capacity: number;
    /** Number of key/value heads. Query heads must be a multiple of this. */
    numHeads: number;
    /** Positive logical width. Wide heads use multiple output workgroups. */
    headDim: number;
    dtype?: 'float32'|'float16'|'int8';
    /** Maximum tokens per lazy allocation. Zero selects automatic layout. */
    pageSize?: number;
    /** Evict whole pages outside this causal window after each append. */
    retentionWindow?: number;
    /** Allow explicit expansion if native half storage is unavailable. */
    fallback?: 'error'|'float32';
}

export interface KVCache extends Readonly<Required<Pick<KVCacheOptions, 'capacity'|'numHeads'|'headDim'|'dtype'>>> {
    readonly length: number;
    readonly pageSize: number;
    readonly pageCount: number;
    readonly retainedStart: number;
    readonly allocatedBytes: number;
    /** Rewind to a known matching prefix. Cannot restore evicted rows. */
    truncate(length: number): void;
    /** Logical storage size at capacity, including INT8 scales. */
    readonly capacityBytes: number;
    readonly disposed: boolean;
    /** Append matching dense FP32 [tokens, numHeads, headDim] tensors. */
    append(k: Tensor, v: Tensor): void;
    /** Discard the logical sequence. Paged caches release pages. Fixed caches reuse the allocation. */
    reset(): void;
    /** Release the allocation. Safe to repeat. */
    dispose(): void;
    /** Diagnostic copy of the populated INT8 rows only. Caller disposes the result. */
    snapshotInt8(): Tensor;
}

interface State {
    gpu: WebGPUBackend;
    buffer?: Tensor;
    pages?: Array<{start: number, cache: KVCache}>;
    retention?: number;
    length: number;
    disposed: boolean;
}

const states = new WeakMap<KVCache, State>();

function inference() {
    if (engine().isTapeOn()) throw Error('Mutable KV cache is inference only. Use attention(q, k, v) for training.');
}

function checked(cache: KVCache): State {
    inference();
    const state = states.get(cache);
    if (!state || state.disposed || device() !== state.gpu) throw Error('Invalid, disposed or foreign KV cache.');
    return state;
}

/**
 * Single-sequence cache. Small aligned caches default to a single allocation.
 * The cache survives tidy. Call cache.dispose() explicitly in a finally block.
 */
export function createKVCache(config: KVCacheOptions): KVCache {
    inference();
    options(config, ['capacity', 'numHeads', 'headDim', 'dtype', 'pageSize', 'retentionWindow', 'fallback']);
    const {capacity, numHeads, headDim: d, pageSize = 0, retentionWindow,
        fallback = 'error', dtype: requested = 'float32'} = config;
    const gpu = device();
    const limits = gpu.device.limits;
    const noHalf = requested === 'float16' && !gpu.device.features.has('shader-f16');
    if (![capacity, numHeads, d].every(x => Number.isSafeInteger(x) && x > 0) ||
        !Number.isSafeInteger(pageSize) || pageSize < 0 ||
        (retentionWindow !== undefined && (!Number.isSafeInteger(retentionWindow) || retentionWindow < 1)) ||
        !['float32', 'float16', 'int8'].includes(requested) ||
        !['error', 'float32'].includes(fallback)) {
        throw Error('Invalid cache shape, page size, retention or storage precision.');
    }
    if (noHalf && fallback === 'error') throw Error('KV float16 requires shader-f16.');
    const dtype = noHalf ? 'float32' : requested;
    const physical = Math.ceil(d / 4) * 4;
    const stride = dtype === 'int8' ? physical / 4 + 1 : physical;
    const bytes = numHeads * 2 * stride * (dtype === 'float16' ? 2 : 4);
    const capacityBytes = capacity * bytes;
    const limit = Math.min(limits.maxBufferSize, limits.maxStorageBufferBindingSize, 0x7fffffff);
    const maxRows = Math.floor(limit / bytes);
    if (!maxRows || !Number.isSafeInteger(capacityBytes)) throw Error('KV row or logical size exceeds limits.');
    const paged = !!pageSize || !!retentionWindow || physical !== d || capacity > maxRows;
    const rowsPerPage = Math.min(capacity, maxRows, pageSize || retentionWindow ||
        (capacity > maxRows ? Math.max(1, Math.floor(16777216 / bytes)) : capacity));
    const shape = [capacity * numHeads, 2 * stride];
    const state: State = {gpu, length: 0, disposed: false, retention: retentionWindow,
        pages: paged ? [] : undefined};
    const cache: KVCache = {
        capacity, numHeads, headDim: d, dtype, capacityBytes, pageSize: rowsPerPage,
        get pageCount() { return state.pages?.length ?? Number(!!state.buffer); },
        get allocatedBytes() {
            return state.pages?.reduce((n, p) => n + p.cache.allocatedBytes, 0) ??
                (state.buffer ? capacityBytes : 0);
        },
        get retainedStart() { return state.pages?.[0]?.start ?? (state.pages ? state.length : 0); },
        truncate(length) {
            checked(cache);
            const earliest = cache.retainedStart;
            if (!Number.isSafeInteger(length) || length < 0 || length > state.length ||
                (earliest && length < earliest + retentionWindow - 1)) {
                throw Error('Invalid prefix length or required history evicted.');
            }
            const pages = state.pages;
            if (pages) {
                while (pages.length && pages[pages.length - 1].start >= length) pages.pop().cache.dispose();
                const tail = pages[pages.length - 1];
                if (tail) tail.cache.truncate(length - tail.start);
            }
            state.length = length;
        },
        get length() { return state.length; },
        get disposed() { return state.disposed; },
        append(k, v) {
            checked(cache);
            dense(k, gpu);
            dense(v, gpu);
            const [n, h, width] = k.shape;
            const rows = n * h;
            const packed = dtype === 'int8';
            if (h !== numHeads || width !== d || k.shape.some((size, i) => size !== v.shape[i]) ||
                state.length + n > capacity) {
                throw Error('KV shape mismatch or capacity exceeded.');
            }
            const pages = state.pages;
            if (pages) {
                const oldLength = state.length;
                try {
                    for (let offset = 0; offset < n;) {
                        let page = pages[pages.length - 1];
                        if (!page || page.cache.length === page.cache.capacity) {
                            const start = oldLength + offset;
                            page = {start, cache: createKVCache({
                                capacity: Math.min(rowsPerPage, capacity - start),
                                numHeads, headDim: physical, dtype
                            })};
                            pages.push(page);
                        }
                        const count = Math.min(n - offset, page.cache.capacity - page.cache.length);
                        tidy(() => {
                            const part = (x: Tensor) => {
                                const t = count === n ? x : slice(x, [offset, 0, 0], [count, h, d]);
                                return physical === d ? t : pad(t, [[0, 0], [0, 0], [0, physical - d]]);
                            };
                            page.cache.append(part(k), part(v));
                        });
                        offset += count;
                    }
                } catch (error) {
                    cache.truncate(oldLength);
                    throw error;
                }
                state.length += n;
                // Keep history for the first query of this entire append.
                if (retentionWindow) {
                    const first = oldLength + 1 - retentionWindow;
                    while (pages.length && pages[0].start + pages[0].cache.length <= first) {
                        pages.shift().cache.dispose();
                    }
                }
                return;
            }
            const format = packed ? 'int32' : dtype;
            const buffer = state.buffer ?? engine().makeTensorFromTensorInfo(gpu.makeTensorInfo(shape, format), gpu);
            try {
                const program = packed ? packedAppend(d, rows, shape) : plainAppend(d, rows, shape, dtype);
                gpu.runWebGPUProgram(program, [k, v], format,
                    [{type: 'int32', data: [state.length * h]}], buffer);
                if (!state.buffer) state.buffer = keep(buffer);
                state.length += n;
            } catch (error) {
                if (!state.buffer) buffer.dispose();
                throw error;
            }
        },
        reset() {
            checked(cache);
            state.pages?.splice(0).forEach(page => page.cache.dispose());
            state.length = 0;
        },
        dispose() {
            if (state.disposed) return;
            inference();
            state.buffer?.dispose();
            state.buffer = undefined;
            state.pages?.splice(0).forEach(page => page.cache.dispose());
            state.length = 0;
            state.disposed = true;
        },
        snapshotInt8() {
            checked(cache);
            if (!state.length || dtype !== 'int8') throw Error('Expected populated INT8 cache.');
            if (state.pages) {
                if (cache.retainedStart || state.length * bytes > limit) {
                    throw Error('Full INT8 snapshot unavailable after eviction or beyond a single binding.');
                }
                return tidy(() => concat(state.pages.map(p => p.cache.snapshotInt8()), 0));
            }
            const count = state.length * numHeads * 2 * stride;
            const info = gpu.runWebGPUProgram({
                shaderKey: 'edge_kv_words',
                outputShape: [state.length, numHeads, 2 * stride],
                dispatchLayout: {x: [0, 1, 2]},
                dispatch: [Math.ceil(count / 128), 1, 1],
                workgroupSize: [128, 1, 1],
                variableNames: ['Cache'],
                size: true,
                getUserCode: () => 'fn main(i: i32) { if (i < uniforms.size) { result[i] = Cache[i]; } }'
            }, [state.buffer], 'int32');
            return engine().makeTensorFromTensorInfo(info, gpu);
        }
    };
    states.set(cache, state);
    return Object.freeze(cache);
}

/** Turbo 1.1.0 signed INT8 row. K and V have independent FP32 scales.
 * Each workgroup handles one vector. Write both rows in one dispatch.
 */
function packedAppend(d: number, n: number, shape: number[]): WebGPUProgram {
    // Keep the small-head fast path. Re-read wide inputs after reducing
    // their scale instead of generating an unbounded private array per lane.
    const small = d <= 512;
    return {
        shaderKey: "edge_append_int8_v1_" + d,
        outputShape: shape,
        dispatchLayout: {x: [0, 1]},
        dispatch: [2 * n, 1, 1],
        workgroupRows: '2 * uniforms.kShape.x * uniforms.kShape.y',
        workgroupSize: [64, 1, 1],
        variableNames: ["K", "V"],
        variableComponents: [4, 4],
        uniforms: "startRow : i32,",
        getUserCode: () => `
            var<workgroup> peaks: array<f32, 64>;
            var<workgroup> invalid: array<u32, 64>;

            fn main(row: i32) {
                let lane = i32(localId.x);
                let src = (row / 2) * ${d / 4};
                let dst = (2 * uniforms.startRow + row) * ${d / 4 + 1};
                var peak = 0.0;
                var bad = 0u;
                ${small ? `var values: array<vec4<f32>, ${Math.ceil(d / 256)}>;` : ''}
                for (var j = lane; j < ${d / 4}; j += 64) {
                    var x: vec4<f32>;
                    if (row % 2 == 0) {
                        x = K[src + j];
                    } else {
                        x = V[src + j];
                    }
                    ${small ? 'values[j / 64] = x;' : ''}
                    let mask = vec4<u32>(0x7f800000u);
                    if (any((bitcast<vec4<u32>>(x) & mask) == mask)) {
                        bad = 1u;
                    } else {
                        let a = abs(x);
                        peak = max(peak, max(max(a.x, a.y), max(a.z, a.w)));
                    }
                }
                peaks[lane] = peak;
                invalid[lane] = bad;
                workgroupBarrier();
                for (var step = 32; step > 0; step /= 2) {
                    if (lane < step) {
                        peaks[lane] = max(peaks[lane], peaks[lane + step]);
                        invalid[lane] |= invalid[lane + step];
                    }
                    workgroupBarrier();
                }
                let scale = select(max(peaks[0] / 127.0, 1e-30), 1.0, peaks[0] == 0.0);
                if (lane == 0) {
                    result[dst] = select(bitcast<i32>(scale), 0x7fc00000, invalid[0] != 0u);
                }
                for (var j = lane; j < ${d / 4}; j += 64) {
                    var q = vec4<i32>(0);
                    if (invalid[0] == 0u) {
                        let value = ${small ? 'values[j / 64]' : 'select(V[src + j], K[src + j], row % 2 == 0)'};
                        q = vec4<i32>(clamp(round(value / scale),
                            vec4<f32>(-127.0), vec4<f32>(127.0)));
                    }
                    let b = bitcast<vec4<u32>>(q) & vec4<u32>(255u);
                    let word = b.x | (b.y << 8u) | (b.z << 16u) | (b.w << 24u);
                    result[dst + 1 + j] = bitcast<i32>(word);
                }
            }
        `
    };
}

function plainAppend(d: number, n: number, shape: number[], storage: string): WebGPUProgram {
    return {
        nativeHalfStorage: storage === "float16",
        shaderKey: "edge_append_v2_" + d,
        outputShape: shape,
        dispatchLayout: {x: [0, 1]},
        dispatch: [Math.ceil(n * d / 128), 1, 1],
        workgroupSize: [128, 1, 1],
        variableNames: ["K", "V"],
        uniforms: "startRow : i32,",
        getUserCode: () => `
            fn main(i : i32) {
                if (i < uniforms.kShape.x * uniforms.kShape.y * ${d}) {
                    let offset = (uniforms.startRow + i / ${d}) * ${2 * d} + i % ${d};
                    setOutputAtIndex(offset, K[i]);
                    setOutputAtIndex(offset + ${d}, V[i]);
                }
            }
        `
    };
}

/**
 * Fused FP32 attention over the populated prefix, for inference only.
 * Tiling bounds scratch space without limiting the number of visible keys.
 * A causal window is optional. Cache capacity and device limits still apply.
 */
export function cachedAttention(q: Tensor, cache: KVCache, config: AttentionOptions = {}): Tensor {
    const state = checked(cache);
    dense(q, state.gpu);
    const {pages, retention, length} = state;
    options(config, ['causal', 'start', 'windowSize', 'scale']);
    if (retention && (config.causal === false ||
        (config.windowSize !== undefined && config.windowSize > retention))) {
        throw Error('Attention exceeds configured retention window.');
    }
    const range = bounds(q, length, cache.numHeads, cache.headDim,
        retention && config.windowSize === undefined ? {...config, windowSize: retention} : config);
    if (!pages) return attendPage(q, cache, range);
    const first = range.causal ? Math.max(0, range.start + 1 - range.span) : 0;
    const end = range.causal ? range.start + q.shape[0] : length;
    if (first < cache.retainedStart) throw Error('Required KV history was evicted.');
    const visible = pages.filter(p => p.start < end && p.start + p.cache.length > first);
    return tidy(() => {
        const extra = visible[0].cache.headDim - cache.headDim;
        const query = extra ? pad(q, [[0, 0], [0, 0], [0, extra]]) : q;
        let result: Tensor;
        for (let i = 0; i < visible.length; i++) {
            const page = visible[i];
            const previous = result;
            // Keep absolute positions in JS. Clamp only page-local shader bounds.
            const local = range.causal ? range.start - page.start : 0;
            const span = Math.min(range.span, page.cache.length + q.shape[0]);
            const start = Math.min(local, page.cache.length);
            result = attendPage(query, page.cache, {...range, start, span},
                previous, i + 1 < visible.length, true, range.start + 1 - range.span - page.start);
            previous?.dispose();
        }
        return extra ? slice(result, [0, 0, 0], q.shape) : result;
    });
}

function attendPage(q: Tensor, cache: KVCache, range: ReturnType<typeof bounds>,
    previous?: Tensor, more = false, paged = false, lower = 0): Tensor {
    const {gpu, buffer, length} = checked(cache);
    const [n, heads, d] = q.shape;
    const {numHeads, dtype} = cache;
    const {causal, start, span, scale} = range;
    // The tile is a workgroup storage budget, not a sequence cap.
    const tile = 1024;
    const lanes = 128;
    const slices = Math.ceil(d / (4 * lanes));
    const tiled = paged || span > tile || slices > 1;
    const groups = n * heads * slices;
    if (!Number.isSafeInteger(groups) || groups > 0x7fffffff ||
        n * heads * (d + 4) > 0x7fffffff) {
        throw Error('Cached attention exceeds signed shader indexing. Split the query batch.');
    }
    const packed = dtype === 'int8';
    const stride = packed ? d / 4 + 1 : d;
    const width = d / 4;
    const keyWord = packed ?
        `vec4<f32>(unpack4xI8(bitcast<u32>(Cache[(p * ${numHeads} + kvHead) * ${2 * stride} + 1 + j])))` :
        `vec4<f32>(Cache[(p * ${numHeads} + kvHead) * ${2 * width} + j])`;
    const column = tiled ? 'column' : 'lane';
    const valueWord = packed ?
        `(vec4<f32>(unpack4xI8(bitcast<u32>(Cache[(p * ${numHeads} + kvHead) * ${2 * stride} + ${stride + 1} + ${column}]))) *
            bitcast<f32>(Cache[(p * ${numHeads} + kvHead) * ${2 * stride} + ${stride}]))` :
        `vec4<f32>(Cache[(p * ${numHeads} + kvHead) * ${2 * width} + ${width} + ${column}])`;
    const info = gpu.runWebGPUProgram({
        nativeHalfStorage: dtype === "float16",
        shaderKey: ["edge_attention_v5", paged, !!previous, more, tiled, d, heads, numHeads, causal, dtype].join("_"),
        outputShape: [n, heads, more ? d + 4 : d],
        dispatchLayout: {x: [0, 1, 2]},
        dispatch: [groups, 1, 1],
        workgroupRows: `uniforms.qShape.x * uniforms.qShape.y * ${slices}`,
        workgroupSize: [128, 1, 1],
        variableNames: previous ? ["Q", "Cache", "Previous"] : ["Q", "Cache"],
        variableComponents: previous ? [4, packed ? 1 : 4, 4] : [4, packed ? 1 : 4],
        outputComponent: 4,
        uniforms: "startRow : i32, span : i32, scoreScale : f32, pageLength : i32, lower : i32,",
        getUserCode: () => tiled ? `
            var<workgroup> scores: array<f32, ${tile}>;
            var<workgroup> partial: array<f32, ${lanes}>;

            fn main(groupIndex: i32) {
                let row = groupIndex / ${slices};
                let lane = i32(localId.x);
                let column = (groupIndex % ${slices}) * ${lanes} + lane;
                let end = ${causal ? `min(uniforms.pageLength, uniforms.startRow + row / ${heads} + 1)` : 'uniforms.pageLength'};
                let kvHead = (row % ${heads}) / ${heads / numHeads};
                let first = ${causal ? `max(0, uniforms.lower + row / ${heads})` : '0'};
                var runningMax = -3.402823e38;
                var denominator = 0.0;
                var numerator = vec4<f32>(0.0);

                ${previous ? `
                let stats = Previous[row * ${width + 1} + ${width}];
                runningMax = stats.x;
                denominator = stats.y;
                if (column < ${width}) {
                    numerator = Previous[row * ${width + 1} + column];
                }` : ''}

                // Online softmax. Every lane reaches every barrier, including
                // the inactive output lanes of the last head slice.
                for (var base = first; base < end; base += ${tile}) {
                    let last = min(end, base + ${tile});
                    var peak = runningMax;
                    for (var p = base + lane; p < last; p += ${lanes}) {
                        var score = 0.0;
                        for (var j = 0; j < ${width}; j++) {
                            score += dot(Q[row * ${width} + j], ${keyWord});
                        }
                        ${packed ? `score *= bitcast<f32>(Cache[(p * ${numHeads} + kvHead) * ${2 * stride}]);` : ''}
                        score *= uniforms.scoreScale;
                        scores[p - base] = score;
                        peak = max(peak, score);
                    }
                    partial[lane] = peak;
                    workgroupBarrier();
                    for (var step = ${lanes / 2}; step > 0; step /= 2) {
                        if (lane < step) {
                            partial[lane] = max(partial[lane], partial[lane + step]);
                        }
                        workgroupBarrier();
                    }
                    let shift = partial[0];
                    workgroupBarrier();
                    let rescale = exp(runningMax - shift);
                    runningMax = shift;
                    var sum = 0.0;
                    for (var p = base + lane; p < last; p += ${lanes}) {
                        let weight = exp(scores[p - base] - shift);
                        scores[p - base] = weight;
                        sum += weight;
                    }
                    partial[lane] = sum;
                    workgroupBarrier();
                    for (var step = ${lanes / 2}; step > 0; step /= 2) {
                        if (lane < step) {
                            partial[lane] += partial[lane + step];
                        }
                        workgroupBarrier();
                    }
                    denominator = denominator * rescale + partial[0];
                    numerator *= rescale;
                    if (column < ${width}) {
                        for (var p = base; p < last; p++) {
                            numerator += scores[p - base] * ${valueWord};
                        }
                    }
                    workgroupBarrier();
                }
                if (column < ${width}) {
                    ${more ? `
                    setOutputAtIndex(row * ${width + 1} + column, numerator);
                    if (column == 0) {
                        setOutputAtIndex(row * ${width + 1} + ${width}, vec4<f32>(runningMax, denominator, 0.0, 0.0));
                    }` : `setOutputAtIndex(row * ${width} + column, numerator / denominator);`}
                }
            }
        ` :
        `
            var<workgroup> scores: array<f32, ${tile}>;
            var<workgroup> partial: array<f32, 128>;
            var<workgroup> query: array<vec4<f32>, ${width}>;

            fn main(row : i32) {
                let lane = i32(localId.x);
                let end = ${causal ? `uniforms.startRow + row / ${heads} + 1` : 'uniforms.span'};
                let kvHead = (row % ${heads}) / ${heads / numHeads};
                let first = max(0, end - uniforms.span);
                if (lane < ${width}) {
                    query[lane] = Q[row * ${width} + lane];
                }
                workgroupBarrier();
                var peak = -3.402823e38;
                for (var p = first + lane; p < end; p += 128) {
                    var score = 0.0;
                    for (var j = 0; j < ${width}; j++) {
                        score += dot(query[j], ${keyWord});
                    }
                    ${packed ? `score *= bitcast<f32>(Cache[(p * ${numHeads} + kvHead) * ${2 * stride}]);` : ""}
                    score *= uniforms.scoreScale;
                    scores[p - first] = score;
                    peak = max(peak, score);
                }
                partial[lane] = peak;
                workgroupBarrier();
                for (var stride = 64; stride > 0; stride /= 2) {
                    if (lane < stride) {
                        partial[lane] = max(partial[lane], partial[lane + stride]);
                    }
                    workgroupBarrier();
                }
                let shift = partial[0];
                workgroupBarrier();
                var sum = 0.0;
                for (var p = first + lane; p < end; p += 128) {
                    let e = exp(scores[p - first] - shift);
                    scores[p - first] = e;
                    sum += e;
                }
                partial[lane] = sum;
                workgroupBarrier();
                for (var stride = 64; stride > 0; stride /= 2) {
                    if (lane < stride) {
                        partial[lane] += partial[lane + stride];
                    }
                    workgroupBarrier();
                }
                if (lane < ${width}) {
                    var out = vec4<f32>(0.0);
                    for (var p = first; p < end; p++) {
                        out += scores[p - first] * ${valueWord};
                    }
                    setOutputAtIndex(row * ${width} + lane, out / partial[0]);
                }
            }
        `
    }, previous ? [q, buffer, previous] : [q, buffer], 'float32', [
        {type: 'int32', data: [start]}, {type: 'int32', data: [span]}, {type: 'float32', data: [scale]},
        {type: 'int32', data: [length]},
        {type: 'int32', data: [paged ? Math.max(-n, lower) : start + 1 - span]}
    ]);
    return engine().makeTensorFromTensorInfo(info, gpu);
}
