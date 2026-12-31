// TensorEdge.js, Apache-2.0
import {KernelConfig, StaticRegexReplace, StaticRegexReplaceAttrs, util} from '@tensorflow/tfjs-core';
import {WebGPUBackend} from '../backend_webgpu';

export const staticRegexReplaceConfig: KernelConfig = {
    kernelName: StaticRegexReplace,
    backendName: 'webgpu',
    kernelFunc: ({inputs, backend, attrs}) => {
        const {x} = inputs;
        const gpu = backend as WebGPUBackend;
        const {pattern, rewrite, replaceGlobal} = attrs as unknown as StaticRegexReplaceAttrs;
        const re = new RegExp(pattern, replaceGlobal ? 'g' : '');
        const values = gpu.readSync(x.dataId) as Uint8Array[];
        const output = values.map(bytes => util.encodeString(util.decodeString(bytes).replace(re, rewrite)));
        return gpu.makeTensorInfo(x.shape, 'string', output);
    }
};
