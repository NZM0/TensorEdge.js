import {TensorInfo, util} from '@tensorflow/tfjs-core';
import {decoder} from './quantization';
import type {RowStorage} from './storage';
import {TensorGPUError} from './storage_error';

// Read one scale per group and unpack one word at a time. Preserve the
// scalar reduction order to isolate memory access from numerical changes.
function packedLoop(bits: 4|8, offsetBinary: boolean): string {
    const lanes = 32 / bits;
    const terms = Array.from({length: lanes}, (_, i) => `
                let value${i} = ${offsetBinary ?
                    `i32(extractBits(raw, ${i * bits}u, 4u)) - 8` :
                    `extractBits(word, ${i * bits}u, ${bits}u)`};
                sum += input[offset + ${i}u] * (f32(value${i}) * scale);`).join('');
    return `
        for (var start = 0u; start < width; start += 32u) {
            let index = col * width + start;
            let scale = scaleAt(index / 32u);
            for (var j = 0u; j < 32u; j += ${lanes}u) {
                let raw = weights[(index + j) / ${lanes}u];
                let word = bitcast<i32>(raw);
                let offset = row * width + start + j;${terms}
            }
        }`;
}

// Dispatch over the local weight rows for MatMul, or requested elements
// for Gather. Only the owning chunk writes each valid output element.
export function storageProgram(
    store: RowStorage, weight: TensorInfo, input: TensorInfo,
    gather: boolean, mixed: boolean, limits: GPUSupportedLimits,
    mode: 'off'|'round'|'fp32' = 'off', packed = false
) {
    const wide = mode !== 'off';
    const dtype = wide ? 'float32' : store.dtype;
    const operation = gather ? 'GatherV2' : 'BatchMatMul';
    const [rows, width] = weight.shape;
    if (weight.shape.length !== 2 || (gather ? input.dtype !== 'int32' :
        input.shape.length !== 2 || input.shape[1] !== width || input.dtype !== dtype)) {
        store.fail(operation, 'Expected a matrix weight and compatible input.', {
            weightShape: weight.shape, inputShape: input.shape, inputDtype: input.dtype
        });
    }
    const shape = gather ? [...input.shape, width] : [input.shape[0], rows];
    const count = util.sizeFromShape(shape);
    const outputBytes = Math.ceil(count * util.bytesPerElement(dtype) / 4) * 4;
    const limit = Math.min(limits.maxStorageBufferBindingSize, limits.maxBufferSize);
    if (outputBytes > limit || count > 0xffffffff) {
        throw new TensorGPUError('TG_BUFFER_LIMIT_EXCEEDED', operation,
            'Output needs a single buffer. Reduce batch size.', {shape, outputBytes, limit});
    }
    const type = store.dtype === 'float16' ? 'f16' : 'f32';
    const output = wide ? 'f32' : type;
    const acc = wide || mixed ? 'f32' : type;
    // Keep the legacy cast boundaries in registers when compatibility is requested.
    const operand = mode === 'round' ? 'halfRound(input[row * width + k])' :
        acc + '(input[row * width + k])';
    const result = mode === 'round' ? 'halfRound(sum)' : output + '(sum)';
    const q = store.quant;
    const fast = packed && !gather && type === 'f32' && q?.groupSize === 32 &&
        width % 32 === 0 && (q.format === 'int4-signed' || q.format === 'int8-signed' ||
            q.format === 'int4-offset');
    const key = ['storage', operation, type, acc, mode, fast, q?.format, q?.scaleDtype].join('/');
    let base = 0;
    const passes = store.chunks.map(({buffer, scales, elements}) => {
        const localRows = elements / width;
        const work = gather ? count : input.shape[0] * localRows;
        const x = Math.min(limits.maxComputeWorkgroupsPerDimension, Math.ceil(work / 64));
        const y = x ? Math.ceil(work / (x * 64)) : 0;
        if (y > limits.maxComputeWorkgroupsPerDimension) {
            store.fail(operation, 'Dispatch exceeds device limits.', {x, y});
        }
        const dims = [base, localRows, rows, width];
        base += localRows;
        return {buffer, scales, dims, work, x, y};
    });
    const body = gather ? `
        let row = u32(input[i / width]);
        if (row >= base && row - base < localRows) {
            output[i] = ${q ? type + '(decode(row - base, i % width, width, dims[1].z))' : output + '(weights[(row - base) * width + i % width])'};
        } else if (base == 0u && row >= rows) {
            output[i] = ${output}(0);
        }` : `
        let row = i / localRows;
        let col = i % localRows;
        var sum = ${acc}(0);
        ${fast ? packedLoop(q.format === 'int8-signed' ? 8 : 4, q.format === 'int4-offset') : `
        for (var k = 0u; k < width; k++) {
            sum += ${operand} * ${acc}(${q ? 'decode(col, k, width, dims[1].z)' : 'weights[col * width + k]'});
        }`}
        output[row * rows + base + col] = ${result};`;
    const code = `
        ${type === 'f16' ? 'enable f16;' : ''}
        @group(0) @binding(0) var<storage, read> input: array<${gather ? 'i32' : output}>;
        @group(0) @binding(1) var<storage, read> weights: array<${q ? 'u32' : type}>;
        ${q ? '@group(0) @binding(4) var<storage, read> scales: array<u32>;' + decoder(q) : ''}
        @group(0) @binding(2) var<storage, read_write> output: array<${output}>;
        @group(0) @binding(3) var<uniform> dims: array<vec4<u32>, 2>;

        ${mode === "round" && !gather ? `
        fn halfRound(value: f32) -> f32 {
            return quantizeToF16(value);
        }` : ""}
        @compute @workgroup_size(64)
        fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
            let i = gid.y * dims[1].y + gid.x;
            if (i >= dims[1].x) { return; }
            let base = dims[0].x;
            let localRows = dims[0].y;
            let rows = dims[0].z;
            let width = dims[0].w;
            ${body}
        }`;
    return {shape, count, key, code, passes, dtype};
}
