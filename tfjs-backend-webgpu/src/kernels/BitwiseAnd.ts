// TensorEdge.js, Apache-2.0
import {BitwiseAnd, KernelConfig, util} from '@tensorflow/tfjs-core';
import {WebGPUBackend} from '../backend_webgpu';

export const bitwiseAndConfig: KernelConfig = {
    kernelName: BitwiseAnd,
    backendName: 'webgpu',
    kernelFunc: ({inputs, backend}) => {
        const {a, b} = inputs;
        if (a.dtype !== 'int32' || b.dtype !== 'int32' ||
            !util.arraysEqual(a.shape, b.shape)) {
            throw Error('BitwiseAnd requires equal shapes and int32 inputs.');
        }
        const gpu = backend as WebGPUBackend;
        const size = util.sizeFromShape(a.shape);
        if (size === 0) return gpu.makeTensorInfo(a.shape, 'int32', new Int32Array(0));
        return gpu.runWebGPUProgram({
            shaderKey: 'edge_bitwise_and_i32',
            outputShape: a.shape,
            dispatchLayout: {x: a.shape.map((_, i) => i)},
            dispatch: [Math.ceil(size / 128), 1, 1],
            workgroupSize: [128, 1, 1],
            variableNames: ['A', 'B'],
            size: true,
            // Keep all 32 bits, including the sign bit. Avoid float accessors.
            getUserCode: () => `
                fn main(index: i32) {
                    if (index < uniforms.size) {
                        result[index] = A[index] & B[index];
                    }
                }`
        }, [a, b], 'int32');
    }
};
