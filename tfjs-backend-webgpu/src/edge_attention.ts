/** TensorEdge attention. Layout: [tokens, heads, width] or [batch, tokens, heads, width]. */
import {
    add, backend, concat, engine, getBackend, keep, matMul, mul, neg, registerGradient,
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
    headDim: number;
    dtype?: 'float32'|'float16'|'int8';
}

export interface KVCache extends Readonly<Required<KVCacheOptions>> {
    readonly length: number;
    /** Logical storage size at capacity, including INT8 scales. */
    readonly capacityBytes: number;
    readonly disposed: boolean;
    /** Append matching dense FP32 [tokens, numHeads, headDim] tensors. */
    append(k: Tensor, v: Tensor): void;
    /** Discard the logical sequence. Does not clear or release the allocation. */
    reset(): void;
    /** Release the allocation. Safe to repeat. */
    dispose(): void;
    /** Diagnostic copy of the populated INT8 rows only. Caller disposes the result. */
    snapshotInt8(): Tensor;
}

interface State {
    gpu: WebGPUBackend;
    buffer?: Tensor;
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
 * Single-sequence, append-only cache. First append allocates the full capacity.
 * The cache survives tidy. Call cache.dispose() explicitly in a finally block.
 */
export function createKVCache(config: KVCacheOptions): KVCache {
    inference();
    options(config, ['capacity', 'numHeads', 'headDim', 'dtype']);
    const {capacity, numHeads, headDim: d, dtype = 'float32'} = config;
    const gpu = device();
    const limits = gpu.device.limits;
    const stride = dtype === 'int8' ? d / 4 + 1 : d;
    const shape = [capacity * numHeads, 2 * stride];
    const capacityBytes = shape[0] * shape[1] * (dtype === 'float16' ? 2 : 4);
    if (![capacity, numHeads, d].every(x => Number.isSafeInteger(x) && x > 0) ||
        d % 4 || d > 512 || !['float32', 'float16', 'int8'].includes(dtype) ||
        (dtype === 'float16' && !gpu.device.features.has('shader-f16')) ||
        capacityBytes > Math.min(limits.maxBufferSize, limits.maxStorageBufferBindingSize, 0x7fffffff)) {
        throw Error('Invalid cache capacity, heads, width, device limits or storage precision.');
    }
    const state: State = {gpu, length: 0, disposed: false};
    const cache: KVCache = {
        capacity, numHeads, headDim: d, dtype, capacityBytes,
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
            state.length = 0;
        },
        dispose() {
            if (state.disposed) return;
            inference();
            state.buffer?.dispose();
            state.buffer = undefined;
            state.length = 0;
            state.disposed = true;
        },
        snapshotInt8() {
            checked(cache);
            if (!state.length || dtype !== 'int8') throw Error('Expected populated INT8 cache.');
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
                var values: array<vec4<f32>, ${Math.ceil(d / 256)}>;
                for (var j = lane; j < ${d / 4}; j += 64) {
                    var x: vec4<f32>;
                    if (row % 2 == 0) {
                        x = K[src + j];
                    } else {
                        x = V[src + j];
                    }
                    values[j / 64] = x;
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
                        q = vec4<i32>(clamp(round(values[j / 64] / scale),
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
 * Fused FP32 attention over the populated prefix. At most 1024 visible keys
 * per query. Longer sequences require a bounded causal window. Inference only.
 */
export function cachedAttention(q: Tensor, cache: KVCache, config: AttentionOptions = {}): Tensor {
    const {gpu, buffer, length} = checked(cache);
    dense(q, gpu);
    const [n, heads, d] = q.shape;
    const {numHeads, dtype} = cache;
    const {causal, start, span, scale} = bounds(q, length, numHeads, cache.headDim, config);
    if (span > 1024) {
        throw Error('Cached attention supports at most 1024 visible keys.');
    }
    const packed = dtype === 'int8';
    const stride = packed ? d / 4 + 1 : d;
    const width = d / 4;
    const keyWord = packed ?
        `vec4<f32>(unpack4xI8(bitcast<u32>(Cache[(p * ${numHeads} + kvHead) * ${2 * stride} + 1 + j])))` :
        `vec4<f32>(Cache[(p * ${numHeads} + kvHead) * ${2 * width} + j])`;
    const valueWord = packed ?
        `(vec4<f32>(unpack4xI8(bitcast<u32>(Cache[(p * ${numHeads} + kvHead) * ${2 * stride} + ${stride + 1} + lane]))) *
            bitcast<f32>(Cache[(p * ${numHeads} + kvHead) * ${2 * stride} + ${stride}]))` :
        `vec4<f32>(Cache[(p * ${numHeads} + kvHead) * ${2 * width} + ${width} + lane])`;
    const info = gpu.runWebGPUProgram({
        nativeHalfStorage: dtype === "float16",
        shaderKey: ["edge_attention_v3", d, heads, numHeads, causal, dtype].join("_"),
        outputShape: [n, heads, d],
        dispatchLayout: {x: [0, 1, 2]},
        dispatch: [n * heads, 1, 1],
        workgroupRows: 'uniforms.qShape.x * uniforms.qShape.y',
        workgroupSize: [128, 1, 1],
        variableNames: ["Q", "Cache"],
        variableComponents: [4, packed ? 1 : 4],
        outputComponent: 4,
        uniforms: "startRow : i32, span : i32, scoreScale : f32,",
        getUserCode: () => `
            var<workgroup> scores: array<f32, 1024>;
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
    }, [q, buffer], 'float32', [
        {type: 'int32', data: [start]}, {type: 'int32', data: [span]}, {type: 'float32', data: [scale]}
    ]);
    return engine().makeTensorFromTensorInfo(info, gpu);
}
