import {backend, getBackend} from '@tensorflow/tfjs-core';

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
        throw new Error('TensorGPU.js: await tf.setBackend("webgpu") first.');
    }
    const current = backend();
    if (!(current instanceof WebGPUBackend)) {
        throw new Error('TensorGPU.js: a different WebGPU backend is active.');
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
        throw new Error('TensorGPU.js: shader-f16 is unavailable.');
    }
    const storage = dtype === 'float16' ? 'f16' : 'f32';
    const accumulator = auto ? 'f32' : storage;
    return {storage, accumulator, key: [storage, accumulator].join('/')};
}
export * from './storage';
/** Returns the cache usage and counters of a file-backed weight handle. */
export function cacheInfo(weight: import('./weights').Weight) {
    return weight.cacheInfo();
}

/**
 * Selects the WebGPU implementation for subsequent quantized projections.
 * Packed uses aligned INT8/INT4 groups of 32 and float32 activations. Other
 * shapes, streaming targets and formats retain the scalar implementation.
 * This does not repack weights or change their dtype.
 * @param mode Use scalar (default) or packed. Requires the WebGPU backend.
 * @throws If the backend is inactive or the mode is invalid.
 */
export function setQuantizedMatMul(mode: 'scalar'|'packed'): void {
    if (mode !== 'scalar' && mode !== 'packed') {
        throw new TypeError('Expected scalar or packed for quantized MatMul.');
    }
    activeBackend().quantizedMatMul = mode;
}

/** Returns the requested policy, including when a shape requires fallback. */
export function getQuantizedMatMul(): 'scalar'|'packed' {
    return activeBackend().quantizedMatMul;
}
