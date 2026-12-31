import {tileEligible} from './prefill_tile';
import {gelu} from './edge_nn';
import {backend, getBackend, engine, matMul, mul, tidy, Tensor} from '@tensorflow/tfjs-core';

import {WebGPUBackend} from './backend_webgpu';

export interface PrecisionOptions {
    /** Use the predefined mixed-precision rules for supported FP16 kernels. Defaults to true. */
    auto?: boolean;
    /** FP32 input/output for plain managed half weights. Defaults to off. */
    mixedStorage?: 'off'|'round'|'fp32';
}

const modes = new WeakMap<WebGPUBackend, boolean>();

function activeBackend(): WebGPUBackend {
    if (getBackend() !== 'webgpu') {
        throw new Error('TensorEdge.js: await tf.setBackend("webgpu") first.');
    }
    const current = backend();
    if (!(current instanceof WebGPUBackend)) {
        throw new Error('TensorEdge.js: a different WebGPU backend is active.');
    }
    return current;
}

/**
 * Sets the policy for subsequent FP16 operations on the active WebGPU backend.
 * Existing tensors keep their dtype. With auto enabled, mixedStorage accepts
 * float32 x managed float16 (transposeB) and returns float32, including
 * float32 output for managed FP16 row gather. Quantized weights are excluded.
 * Round requests half rounding at both boundaries without promising bitwise
 * equality. fp32 skips those intermediate casts. Managed Gather also applies
 * to rows prepared from Weight handles. Caller owns returned tensors.
 * For RMSNorm, cast large inputs to float32 before squaring even in auto mode.
 *
 * ```js
 * await tf.setBackend('webgpu');
 * tf.webgpu.setPrecision({auto: true});
 * const policy = tf.webgpu.getPrecision();
 * console.log(policy.nativeF16);
 * ```
 *
 * @param options Omitted fields reset to auto=true and mixedStorage=off.
 * @throws If WebGPU is inactive or the options are invalid.
 */
export function setPrecision(options: PrecisionOptions = {}): void {
    const current = activeBackend();
    if (!options || typeof options !== 'object' || Array.isArray(options) ||
        Object.keys(options).some(key => key !== 'auto' && key !== 'mixedStorage') ||
        (options.auto !== undefined && typeof options.auto !== 'boolean')) {
        throw new TypeError('Invalid WebGPU precision options.');
    }
    const mode = options.mixedStorage === undefined ? 'off' : options.mixedStorage;
    if (!['off', 'round', 'fp32'].includes(mode) ||
        (mode !== 'off' && (options.auto === false || !current.device.features.has('shader-f16')))) {
        throw new TypeError('Mixed storage requires auto=true and shader-f16. Use off, round or fp32.');
    }
    current.mixedStorage = mode;
    modes.set(current, options.auto ?? true);
}

/**
 * Reads a snapshot of the active WebGPU precision policy.
 * @returns The auto flag, mixedStorage policy and whether shader-f16 is enabled on the device.
 */
export function getPrecision() {
    const current = activeBackend();
    return {
        auto: modes.get(current) ?? true,
        mixedStorage: current.mixedStorage,
        nativeF16: current.device.features.has('shader-f16')
    };
}

/**
 * Resolves scalar storage and accumulator types before pipeline lookup.
 * @param dtype Logical matrix dtype. float16 requires shader-f16.
 * @returns A snapshot with the storage type, accumulator type and cache key.
 */
export function matMulPlan(dtype: 'float16'|'float32') {
    const {auto, nativeF16} = getPrecision();
    if (dtype !== 'float16' && dtype !== 'float32') {
        throw new TypeError('Unsupported matrix dtype: ' + dtype);
    }
    if (dtype === 'float16' && !nativeF16) {
        throw new Error('TensorEdge.js: shader-f16 is unavailable.');
    }
    const storage = dtype === 'float16' ? 'f16' : 'f32';
    const accumulator = auto ? 'f32' : storage;
    return {storage, accumulator, key: [storage, accumulator].join('/')};
}
export {
    beginMemoryProfile, clearBufferPool, createRowCache, dequantize, getMemoryPolicy,
    isQuantized, memory, quantize, readWeightChunks, setMemoryPolicy, storageInfo,
    weight, withStorageBatch, RowStorage, TensorEdgeError
} from './storage';
export type {MemoryPolicy, WeightOptions, ManagedStorageInfo} from './storage';
export type {QuantFormat, QuantizationOptions, PackedWeight} from './quantization';
/** Returns the cache usage and counters of a file-backed weight handle. */
export function cacheInfo(weight: import('./weights').Weight) {
    return weight.cacheInfo();
}

/**
 * Selects the WebGPU implementation for subsequent quantized projections.
 * Packed uses aligned INT8/INT4 groups of 32 and float32 activations. Other
 * shapes, streaming targets and formats retain the scalar implementation.
 * Resets tuning, including Auto and grouped scaling. Does not repack weights or change dtype.
 * @param mode Use scalar (default) or packed. Requires the WebGPU backend.
 * @throws If the backend is inactive or the mode is invalid.
 */
export function setQuantizedMatMul(mode: 'scalar'|'packed'): void {
    if (mode !== 'scalar' && mode !== 'packed') {
        throw new TypeError('Expected scalar or packed for quantized MatMul.');
    }
    setOptimizationPolicy({
        prefill: 'off',
        quantizedMatMul: {
            packed: mode === 'packed', vectorWidth: 1, threadsPerOutput: 1, groupScale: false
        }
    });
}

/** Returns the requested policy, including when a shape requires fallback. */
export function getQuantizedMatMul(): 'scalar'|'packed' {
    return activeBackend().quantizedMatMul;
}

/** Optional overrides for resident group-32 projections. Omitted fields are preserved. */
export interface OptimizationPolicy {
    /** Experimental inference policy. Off by default. Auto permits gated fusion. */
    prefill?: 'off'|'tile'|'auto';
    quantizedMatMul?: 'auto'|{
        packed?: boolean;
        vectorWidth?: 1|4|'auto';
        /** Power of two up to the 64 lanes in a workgroup. */
        threadsPerOutput?: 1|2|4|8|16|32|64|'auto';
        /** Sum each group of 32 products before multiplying by its shared scale. */
        groupScale?: boolean|'auto';
    };
}

/** Copy the active backend's requested policy. Safe to serialize with JSON.stringify. */
export function getOptimizationPolicy() {
    const gpu = activeBackend();
    return {
        prefill: gpu.prefill,
        quantizedMatMul: {
            packed: gpu.quantizedMatMul === 'packed',
            vectorWidth: gpu.quantizedVectorWidth,
            threadsPerOutput: gpu.quantizedThreadsPerOutput,
            groupScale: gpu.quantizedGroupScale
        }
    };
}

/**
 * Return a copy of the last nonempty quantized projection selection, or null.
 * This is a kernel selection, not evidence of GPU completion. Gather is excluded.
 */
export function getLastQuantizedMatMul(): WebGPUBackend['lastQuantizedSelection'] {
    const selected = activeBackend().lastQuantizedSelection;
    return selected ? {...selected} : null;
}

/**
 * Configure subsequent resident quantized MatMul calls. Use {quantizedMatMul: 'auto'}
 * to select all three tuning fields by shape, or 'auto' on individual fields.
 * Auto uses T8 V4 grouped from width 256 on compatible projections. It never
 * benchmarks, changes memory limits, or silently weakens explicit tuning.
 * Tuning selects packed
 * unless packed is explicitly false. Restore by passing a previous snapshot.
 * A nontrivial tuning requires FP32, group size 32 and a multiple-of-32 width.
 * Gather and ordinary float weights are unaffected. The setting is backend-wide.
 * @example
 * tf.webgpu.setOptimizationPolicy({
 *     quantizedMatMul: {vectorWidth: 4, threadsPerOutput: 8}
 * });
 * @throws TypeError for unsupported settings, without changing the current policy.
 */
export function setOptimizationPolicy(options: OptimizationPolicy): void {
    const gpu = activeBackend();
    const validate = (value: unknown, keys: string[]) => {
        if (!value || typeof value !== 'object' || Array.isArray(value) ||
            (Object.getPrototypeOf(value) !== Object.prototype && Object.getPrototypeOf(value) !== null) ||
            Object.keys(value).some(key => !keys.includes(key))) {
            throw new TypeError('Invalid WebGPU optimization policy.');
        }
    };
    validate(options, ['quantizedMatMul', 'prefill']);
    const prefill = Object.prototype.hasOwnProperty.call(options, 'prefill') ? options.prefill : gpu.prefill;
    if (prefill !== 'off' && prefill !== 'tile' && prefill !== 'auto') {
        throw new TypeError('Expected prefill off, tile or auto.');
    }
    if (!Object.prototype.hasOwnProperty.call(options, 'quantizedMatMul')) {
        gpu.prefill = prefill;
        return;
    }
    const overrides = options.quantizedMatMul === 'auto' ?
        {packed: true, vectorWidth: 'auto', threadsPerOutput: 'auto', groupScale: 'auto'} as const :
        options.quantizedMatMul;
    validate(overrides, ['packed', 'vectorWidth', 'threadsPerOutput', 'groupScale']);
    const current = getOptimizationPolicy().quantizedMatMul;
    const {vectorWidth, threadsPerOutput, groupScale} = {...current, ...overrides};
    const tuned = vectorWidth !== 1 || threadsPerOutput !== 1 || groupScale;
    const packed = Object.prototype.hasOwnProperty.call(overrides, 'packed') ?
        overrides!.packed : tuned || current.packed;
    if ((vectorWidth !== 'auto' && vectorWidth !== 1 && vectorWidth !== 4) ||
        (threadsPerOutput !== 'auto' && ![1, 2, 4, 8, 16, 32, 64].includes(threadsPerOutput)) ||
        (groupScale !== 'auto' && typeof groupScale !== 'boolean') ||
        typeof packed !== 'boolean' || (tuned && !packed)) {
        throw new TypeError('Use auto or explicit vectorWidth 1/4 and threadsPerOutput 1/2/4/8/16/32/64, boolean groupScale. Tuning requires packed=true.');
    }
    gpu.quantizedMatMul = packed ? 'packed' : 'scalar';
    gpu.quantizedVectorWidth = vectorWidth;
    gpu.quantizedThreadsPerOutput = threadsPerOutput;
    gpu.quantizedGroupScale = groupScale;
    gpu.prefill = prefill;
}

export {gelu, rmsNorm} from './edge_nn';
export type {FusedOptions, RmsNormOptions} from './edge_nn';

export {rope, attention, createKVCache, cachedAttention} from './edge_attention';
export type {RopeOptions, AttentionOptions, TrainingAttentionOptions, KVCacheOptions, KVCache} from './edge_attention';
export {fakeQuantize, loraLinear} from './edge_quant_grad';
export type {FakeQuantOptions, LoraOptions} from './edge_quant_grad';


/** Cumulative dispatch counters on this backend, independent of timing. */
export function getPrefillStats() {
    return {...activeBackend().prefillCounts};
}

/** GELU(x gate^T) * (x up^T). On tape use the original differentiable ops. */
export function gatedGelu(x: Tensor, gate: Tensor, up: Tensor): Tensor {
    const gpu = activeBackend();
    if ([x, gate, up].some(t => t.isDisposed || t.rank !== 2 || t.dtype !== 'float32') ||
        gate.shape[0] !== up.shape[0] || gate.shape[1] !== up.shape[1] || x.shape[1] !== gate.shape[1]) {
        throw Error('Expected FP32 x[M,K] and gate/up[N,K].');
    }
    if (gpu.prefill === 'auto' && gpu.quantizedMatMul === 'packed' &&
        !engine().state.gradientDepth && [x, gate, up].every(t => gpu.tensorMap.has(t.dataId))) {
        const other = gpu.tensorMap.get(up.dataId).storage;
        if (other && !gpu.tensorMap.get(x.dataId).storage &&
            tileEligible(gpu.tensorMap.get(gate.dataId).storage, gate, x, gpu.device.limits, other)) {
            const result = gpu.runStorage(gate, x, false, true, undefined, false, up);
            return engine().makeTensorFromTensorInfo(result, gpu);
        }
    }
    return tidy(() => mul(gelu(matMul(x, gate, false, true)), matMul(x, up, false, true)));
}
