/** TensorEdge frozen projection and explicit straight-through fake quantization. */
import {add, clone, engine, getBackend, matMul, mul, tidy, registerGradient, registerKernel, Tensor, TensorInfo} from '@tensorflow/tfjs-core';
import type {WebGPUBackend} from './backend_webgpu';
import {dequantize, isQuantized, quantize, storageInfo} from './storage';
import {quantSpec, QuantFormat, QuantizationOptions} from './quantization';

const FORWARD = 'TensorEdgeFrozenProjection';
const INPUT_GRAD = 'TensorEdgeFrozenInputGrad';
const FAKE = 'TensorEdgeFakeQuantize';

// The adjoint of dY -> dY W is X -> X W^T. Saving only W retains
// a reference to packed storage, not a copy of X or an expanded W.
for (const kernelName of [FORWARD, INPUT_GRAD]) {
    const backward = kernelName === INPUT_GRAD;
    registerKernel({
        kernelName, backendName: 'webgpu',
        kernelFunc: ({backend, inputs, attrs}) => {
            const gpu = backend as WebGPUBackend;
            const a = inputs.a as TensorInfo;
            const b = inputs.b as TensorInfo;
            if (attrs?.transposeA || attrs?.transposeB !== true ||
                a.dtype !== 'float32' || b.dtype !== 'float32' ||
                a.shape.length !== 2 || b.shape.length !== 2 ||
                !a.shape[0] || !b.shape[0] || !b.shape[1] ||
                !gpu.tensorMap.get(b.dataId).storage?.quant) {
                throw Error('Use matMul(x, frozen, false, true) with nonempty FP32 matrices.');
            }
            return gpu.runStorage(b, a, false, true, undefined, backward);
        }
    });
    registerGradient({
        kernelName, inputsToSave: ['b'],
        gradFunc: (dy: Tensor, [b]) => ({
            a: () => engine().runKernel<Tensor>(backward ? FORWARD : INPUT_GRAD,
                {a: dy, b}, {transposeA: false, transposeB: true}),
            b: () => { throw Error('Frozen quantized weights have no gradient. Use fakeQuantize on an FP32 master.'); }
        })
    });
}

export type FakeQuantOptions = QuantizationOptions & {format: QuantFormat};

/**
 * Simulate the deployment quantizer on a dense FP32 matrix. Returns dense
 * FP32, using a straight-through identity surrogate for the input gradient.
 * Scales are recomputed per forward and have no trainable gradient.
 */
export function fakeQuantize(x: Tensor, config: FakeQuantOptions): Tensor {
    if (getBackend() !== 'webgpu' || !x || x.isDisposed || x.rank !== 2 ||
        !x.size || x.dtype !== 'float32' || !config || typeof config !== 'object' ||
        Array.isArray(config) || Object.keys(config).some(k =>
            !['format', 'groupSize', 'scaleDtype'].includes(k))) {
        throw Error('Expected a dense FP32 matrix and explicit fakeQuantize options.');
    }
    const {format, groupSize, scaleDtype} = quantSpec(config.format, x.shape[1],
        {groupSize: config.groupSize, scaleDtype: config.scaleDtype});
    return engine().runKernel<Tensor>(FAKE, {x}, {format, groupSize, scaleDtype});
}

registerKernel({
    kernelName: FAKE, backendName: 'webgpu',
    kernelFunc: ({inputs, attrs}) => {
        const packed = quantize(inputs.x as Tensor, attrs as unknown as FakeQuantOptions);
        try {
            return dequantize(packed);
        } finally {
            packed.dispose();
        }
    }
});
registerGradient({
    kernelName: FAKE,
    gradFunc: (dy: Tensor) => ({x: () => clone(dy)})
});

export interface LoraOptions {
    /** [rank, inputWidth] */
    a: Tensor;
    /** [outputWidth, rank] */
    b: Tensor;
    /** Effective residual multiplier is alpha / rank. Defaults to 1 after division. */
    alpha?: number;
}

/**
 * X W^T + (alpha / r) X A^T B^T. Pass [a, b] to the optimizer explicitly.
 * Accepts a standard FP32 W or a resident packed FP32-logical W. No hidden
 * variables, allocations of merged weights or automatic optimizer updates.
 */
export function loraLinear(x: Tensor, weight: Tensor, options: LoraOptions): Tensor {
    if (!options || typeof options !== 'object' ||
        Object.keys(options).some(k => !['a', 'b', 'alpha'].includes(k))) {
        throw Error('Expected LoRA options {a, b, alpha?}.');
    }
    const {a, b, alpha = a?.shape?.[0]} = options;
    if (![x, weight, a, b].every(t => t && !t.isDisposed && t.rank === 2 &&
            t.size && t.dtype === 'float32' &&
            (storageInfo(t).layout === 'standard' || (t === weight && isQuantized(t)))) ||
        x.shape[1] !== weight.shape[1] || a.shape[1] !== x.shape[1] ||
        b.shape[1] !== a.shape[0] || b.shape[0] !== weight.shape[0] ||
        typeof alpha !== 'number' || !Number.isFinite(Math.fround(alpha / a.shape[0]))) {
        throw Error('Expected FP32 X[m,k], W[n,k], A[r,k], B[n,r] and finite alpha/r.');
    }
    return tidy(() => {
        const base = matMul(x, weight, false, true);
        const low = matMul(x, a, false, true);
        const delta = matMul(low, b, false, true);
        return add(base, mul(delta, alpha / a.shape[0]));
    });
}
