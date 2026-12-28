/** TensorEdge FP32 projections. Engine.runKernel keeps the TF.js tape in charge. */
import {
    add, clipByValue, engine, getBackend, mean, mul, registerGradient, registerKernel,
    rsqrt, square, sub, sum, tanh, Tensor, TensorInfo, util
} from '@tensorflow/tfjs-core';
import type {WebGPUBackend} from './backend_webgpu';

const GELU = 'TensorEdgeGelu';
const RMS = 'TensorEdgeRmsNorm';
const SCALED = 'TensorEdgeScaledRmsNorm';
const DX = 'TensorEdgeRmsInputGrad';
const DG = 'TensorEdgeGeluGrad';

export interface FusedOptions {
    /** First-order gradient implementation. Higher derivatives use recorded ops. */
    backward?: 'ops'|'fused';
}
export interface RmsNormOptions extends FusedOptions {
    /** Optional trainable scale with shape [last dimension]. */
    weight?: Tensor;
    /** Positive representable FP32 constant under the square root. Default 1e-6. */
    epsilon?: number;
}

function validate(x: Tensor, options: FusedOptions) {
    if (getBackend() !== 'webgpu' || x.dtype !== 'float32' ||
        x.rank < 1 || x.rank > 4 || !x.size) {
        throw Error('Expected a nonempty rank 1–4 FP32 tensor on WebGPU.');
    }
    const backward = options.backward === undefined ? 'ops' : options.backward;
    if (backward !== 'ops' && backward !== 'fused') throw Error('Invalid backward implementation.');
    return backward;
}

/**
 * Tanh-approximate GELU with the Gemma clamp at ±10. Returns a new FP32 tensor.
 * @example tf.webgpu.gelu(x, {backward: 'fused'})
 */
export function gelu(x: Tensor, options: FusedOptions = {}): Tensor {
    const backward = validate(x, options);
    if (Math.ceil(x.size / 128) > 65535) throw Error('GELU exceeds one-dimensional dispatch.');
    return engine().runKernel<Tensor>(GELU, {x}, {backward});
}

/**
 * Normalize each last-axis row using FP32 statistics, optionally multiplying
 * by a trainable vector. Up to 65535 rows. Caller owns the returned tensor.
 * @example tf.webgpu.rmsNorm(x, {weight, epsilon: 1e-6})
 */
export function rmsNorm(x: Tensor, options: RmsNormOptions = {}): Tensor {
    const backward = validate(x, options);
    const {weight, epsilon = 1e-6} = options;
    const width = x.shape[x.rank - 1];
    if (typeof epsilon !== 'number' || !Number.isFinite(Math.fround(epsilon)) ||
        Math.fround(epsilon) < 1.1754943508222875e-38 || x.size / width > 65535) {
        throw Error('Expected positive normal FP32 epsilon and at most 65535 rows.');
    }
    if (weight !== undefined && (!weight || weight.dtype !== 'float32' ||
        weight.rank !== 1 || weight.size !== width)) throw Error('Expected FP32 weight [width].');
    const attrs = {epsilon: Math.fround(epsilon), backward};
    return weight ? engine().runKernel<Tensor>(SCALED, {x, weight}, attrs) :
                    engine().runKernel<Tensor>(RMS, {x}, attrs);
}

function geluProgram(gpu: WebGPUBackend, x: TensorInfo, dy?: TensorInfo) {
    return gpu.runWebGPUProgram({
        shaderKey: dy ? 'edge_gelu_dx' : 'edge_gelu',
        outputShape: x.shape,
        dispatchLayout: {x: x.shape.map((_, i) => i)},
        dispatch: [Math.ceil(util.sizeFromShape(x.shape) / 128), 1, 1],
        workgroupSize: [128, 1, 1],
        variableNames: dy ? ['A', 'Upstream'] : ['A'],
        size: true,
        getUserCode: () => `
            fn main(index: i32) {
                if (index >= uniforms.size) { return; }
                let x = A[index];
                let z = clamp((x + x * x * x * 0.044715) * 0.7978845608028654, -10.0, 10.0);
                let e = exp(-2.0 * abs(z));
                let t = sign(z) * (1.0 - e) / (1.0 + e);
                ${dy ? `
                var grad = 0.5 * (1.0 + t);
                if (abs(z) < 10.0) {
                    grad += 0.5 * x * (1.0 - t * t) * 0.7978845608028654 * (1.0 + 0.134145 * x * x);
                }
                setOutputAtIndex(index, Upstream[index] * grad);` :
                'setOutputAtIndex(index, (x * 0.5) * (t + 1.0));'}
            }`
    }, dy ? [x, dy] : [x], 'float32');
}

function rmsProgram(gpu: WebGPUBackend, x: TensorInfo, epsilon: number,
                    weight?: TensorInfo, dy?: TensorInfo) {
    const width = x.shape[x.shape.length - 1];
    const lanes = Math.min(128, 2 ** Math.ceil(Math.log2(width)));
    const names = ['A'];
    const inputs = [x];
    if (weight) {
        names.push('Scale');
        inputs.push(weight);
    }
    if (dy) {
        names.push('Upstream');
        inputs.push(dy);
    }
    const scale = weight ? ' * Scale[j]' : '';
    const pair = dy ? 'vec2<f32>' : 'f32';
    return gpu.runWebGPUProgram({
        shaderKey: ['edge_rms', width, names.join('_')].join('_'),
        outputShape: x.shape,
        size: true,
        uniforms: 'epsilon : f32,',
        dispatchLayout: {x: x.shape.map((_, i) => i)},
        dispatch: [util.sizeFromShape(x.shape) / width, 1, 1],
        workgroupSize: [lanes, 1, 1],
        variableNames: names,
        getUserCode: () => `
            var<workgroup> sums: array<${pair}, ${lanes}>;
            fn main(index: i32) {
                let lane = i32(localId.x);
                let base = (index / ${lanes}) * ${width};
                var total = ${pair}(0.0);
                for (var j = lane; j < ${width}; j += ${lanes}) {
                    let v = A[base + j];
                    total += ${dy ? `vec2<f32>(v * v, v * Upstream[base + j]${scale})` : 'v * v'};
                }
                sums[lane] = total;
                workgroupBarrier();
                for (var stride = ${Math.floor(lanes / 2)}; stride > 0; stride /= 2) {
                    if (lane < stride) { sums[lane] += sums[lane + stride]; }
                    workgroupBarrier();
                }
                let inv = inverseSqrt(sums[0]${dy ? '.x' : ''} / ${width}.0 + uniforms.epsilon);
                for (var j = lane; j < ${width}; j += ${lanes}) {
                    let normalized = A[base + j] * inv;
                    if (base + j >= uniforms.size) { continue; }
                    ${dy ? `
                    let g = Upstream[base + j]${scale};
                    let correction = normalized * (sums[0].y / ${width}.0) * inv;
                    setOutputAtIndex(base + j, inv * (g - correction));` :
                    `setOutputAtIndex(base + j, normalized${scale});`}
                }
            }`
    }, inputs, 'float32', [{type: 'float32', data: [epsilon]}]);
}

for (const kernelName of [GELU, DG]) {
    registerKernel({kernelName, backendName: 'webgpu', kernelFunc: ({backend, inputs}) =>
        geluProgram(backend as WebGPUBackend, inputs.x, inputs.dy)});
}
for (const kernelName of [RMS, SCALED, DX]) {
    registerKernel({kernelName, backendName: 'webgpu', kernelFunc: ({backend, inputs, attrs}) =>
        rmsProgram(backend as WebGPUBackend, inputs.x, attrs.epsilon as number, inputs.weight, inputs.dy)});
}

// Do not insert opaque derivative kernels into an enclosing higher-order tape.
registerGradient({
    kernelName: GELU, inputsToSave: ['x'],
    gradFunc: (dy: Tensor, [x], attrs) => ({
        x: () => {
            if (attrs.backward === 'fused' && !engine().isTapeOn()) {
                return engine().runKernel<Tensor>(DG, {x, dy});
            }
            const x2 = square(x);
            const c = Math.sqrt(2 / Math.PI);
            const z = mul(add(x, mul(mul(x2, x), 0.044715)), c);
            const t = tanh(clipByValue(z, -10, 10));
            const slope = mul(add(1, mul(x2, 0.134145)), c);
            // tanh(±10) rounds to ±1 in FP32.
            return mul(mul(dy, 0.5), add(add(1, t), mul(mul(x, sub(1, square(t))), slope)));
        }
    })
});

for (const kernelName of [RMS, SCALED]) {
    registerGradient({
        kernelName, inputsToSave: kernelName === RMS ? ['x'] : ['x', 'weight'],
        gradFunc: (dy: Tensor, [x, weight], attrs) => {
            const epsilon = attrs.epsilon as number;
            const inverse = () => rsqrt(add(mean(square(x), -1, true), epsilon));
            const fused = attrs.backward === 'fused' && !engine().isTapeOn();
            return {
                x: () => {
                    if (fused) {
                        const inputs = weight ? {x, dy, weight} : {x, dy};
                        return engine().runKernel<Tensor>(DX, inputs, {epsilon});
                    }
                    const inv = inverse();
                    const normalized = mul(x, inv);
                    const g = weight ? mul(dy, weight) : dy;
                    return mul(inv, sub(g, mul(normalized, mean(mul(g, normalized), -1, true))));
                },
                weight: () => {
                    const normalized = fused ? rmsNorm(x, {epsilon}) : mul(x, inverse());
                    const contributions = mul(dy, normalized);
                    return x.rank === 1 ? contributions : sum(contributions, x.shape.slice(1).map((_, i) => i));
                }
            };
        }
    });
}
