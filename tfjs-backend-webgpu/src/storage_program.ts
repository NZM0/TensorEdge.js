import {TensorInfo, util} from '@tensorflow/tfjs-core';
import {decoder} from './quantization';
import type {RowStorage} from './storage';
import {TensorEdgeError} from './storage_error';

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

// Split either whole packed words or whole quantization groups among lanes.
// Grouped accumulation changes summation order and is strictly opt-in.
function tunedLoop(bits: 4|8, offsetBinary: boolean, vector: boolean, threads: number, grouped: boolean) {
    const parallel = threads > 1;
    const start = parallel ? 'part' : '0u';
    const dest = grouped ? 'subtotal' : 'sum';
    const factor = grouped ? '' : ' * scale';
    const values = 32 / bits;
    const words = 32 / values;
    const scalar = Array.from({length: values}, (_, i) => {
        const val = offsetBinary ? `i32(extractBits(raw, ${i * bits}u, 4u)) - 8` :
            `extractBits(bitcast<i32>(raw), ${i * bits}u, ${bits}u)`;
        return `${dest} += input[offset + ${i}u] * (f32(${val})${factor});`;
    }).join('\n                ');
    const dot = bits === 8 ?
        `${dest} += dot(input[offset], vec4<f32>(unpack4xI8(raw))${factor});` :
        `${dest} += dot(input[offset], unpackNibbles(raw)${factor});
                ${dest} += dot(input[offset + 1u], unpackNibbles(raw >> 16u)${factor});`;
    const product = `
                let index = col * rowWords + j;
                ${grouped ? '' : `let scale = scaleAt(index / ${words}u);`}
                let raw = weights[index];
                let offset = (row * rowWords + j) * ${values / (vector ? 4 : 1)}u;
                ${vector ? dot : scalar}`;
    const loop = grouped ? `
            for (var g = ${start}; g < width / 32u; g += ${threads}u) {
                var subtotal = 0.0;
                for (var k = 0u; k < ${words}u; k++) {
                    let j = g * ${words}u + k;
                    ${product}
                }
                sum += subtotal * scaleAt(col * (width / 32u) + g);
            }` : `
            for (var j = ${start}; j < rowWords; j += ${threads}u) {
                ${product}
            }`;
    return `
        var sum = 0.0;
        if (i < dims[1].x) {
            let row = i / localRows;
            let col = i % localRows;
            let rowWords = width / ${values}u;
            ${loop}
        }
        ${parallel ? `
        // Tail lanes must reach every barrier, even for partial workgroups.
        partial[lane] = sum;
        workgroupBarrier();
        for (var stride = ${threads / 2}u; stride > 0u; stride >>= 1u) {
            if (part < stride) {
                partial[lane] += partial[lane + stride];
            }
            workgroupBarrier();
        }
        if (part != 0u) { return; }
        sum = partial[lane];` : ''}
        if (i < dims[1].x) {
            output[(i / localRows) * rows + base + i % localRows] = sum;
        }`;
}

// Dispatch over the local weight rows for MatMul, or requested elements
// for Gather. Only the owning chunk writes each valid output element.
export function storageProgram(
    store: RowStorage, weight: TensorInfo, input: TensorInfo,
    gather: boolean, mixed: boolean, limits: GPUSupportedLimits,
    mode: 'off'|'round'|'fp32' = 'off', packed = false,
    vectorWidth: 1|4|'auto' = 1,
    threadsPerOutput: 1|2|4|8|16|32|64|'auto' = 1,
    groupScale: boolean|'auto' = false, inputGrad = false
) {
    const wide = mode !== 'off';
    const dtype = wide ? 'float32' : store.dtype;
    const operation = inputGrad ? 'FrozenInputGrad' : gather ? 'GatherV2' : 'BatchMatMul';
    const [rows, width] = weight.shape;
    if (weight.shape.length !== 2 || (gather ? input.dtype !== 'int32' :
        input.shape.length !== 2 || input.shape[1] !== (inputGrad ? rows : width) || input.dtype !== dtype)) {
        store.fail(operation, 'Expected a matrix weight and compatible input.', {
            weightShape: weight.shape, inputShape: input.shape, inputDtype: input.dtype
        });
    }
    const shape = gather ? [...input.shape, width] : [input.shape[0], inputGrad ? width : rows];
    const count = util.sizeFromShape(shape);
    const outputBytes = Math.ceil(count * util.bytesPerElement(dtype) / 4) * 4;
    const limit = Math.min(limits.maxStorageBufferBindingSize, limits.maxBufferSize);
    if (outputBytes > limit || count > 0xffffffff) {
        throw new TensorEdgeError('TE_BUFFER_LIMIT_EXCEEDED', operation,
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
    if (inputGrad && (!q || gather || type !== 'f32' || !rows || !width)) {
        store.fail(operation, 'Expected nonempty quantized FP32 projection.');
    }
    const fast = !inputGrad && packed && !gather && type === 'f32' && q?.groupSize === 32 &&
        width % 32 === 0 && (q.format === 'int4-signed' || q.format === 'int8-signed' ||
            q.format === 'int4-offset');
    const projection = !!q && !gather && !inputGrad;
    // At least eight complete groups per dot keeps all eight lanes productive.
    // Round the dispatch up in two dimensions before checking the device limit.
    const groups = Math.ceil(count / 8);
    const dimension = limits.maxComputeWorkgroupsPerDimension;
    const fits = groups <= dimension * dimension &&
        (groups <= dimension || Math.ceil(groups / dimension) * dimension * 8 <= 0x100000000);
    const wideDot = fast && width >= 256 && fits;
    const vector = projection && (vectorWidth === 'auto' ? wideDot : vectorWidth === 4);
    const threads = !projection ? 1 : threadsPerOutput === 'auto' ? (wideDot ? 8 : 1) : threadsPerOutput;
    const parallel = threads > 1;
    const grouped = projection && (groupScale === 'auto' ? wideDot : groupScale);
    const tuned = vector || parallel || grouped;
    if (tuned && !fast) {
        store.fail(operation, 'Vector/parallel requires a resident packed FP32 projection, group 32 and width divisible by 32.',
            {width, groupSize: q?.groupSize, type});
    }
    const outputsPerGroup = 64 / threads;
    const key = ['storage', vector, threads, grouped, operation, type, acc, mode, fast, q?.format, q?.scaleDtype].join('/');
    let base = 0;
    const passes = store.chunks.map(({buffer, scales, elements}) => {
        const localRows = elements / width;
        const work = gather || inputGrad ? count : input.shape[0] * localRows;
        if (work > 0xffffffff) {
            store.fail(operation, 'Parallel dispatch exceeds 32-bit indexing.', {work});
        }
        const x = Math.min(limits.maxComputeWorkgroupsPerDimension, Math.ceil(work / outputsPerGroup));
        const y = x ? Math.ceil(work / (x * outputsPerGroup)) : 0;
        if (y > limits.maxComputeWorkgroupsPerDimension || x * y * outputsPerGroup > 0x100000000) {
            store.fail(operation, 'Dispatch exceeds device limits.', {x, y});
        }
        const dims = [base, localRows, rows, width];
        base += localRows;
        return {buffer, scales, dims, work, x, y};
    });
    // dX = dY W. Each invocation owns one output element. Passes are
    // ordered by row chunk, so no atomics or dense W temporary are needed.
    const body = inputGrad ? `
        let batchRow = i / width;
        let col = i % width;
        var total = 0.0;
        if (base != 0u) { total = output[i]; }
        for (var k = 0u; k < localRows; k++) {
            total += input[batchRow * rows + base + k] * decode(k, col, width, dims[1].z);
        }
        output[i] = total;` : tuned ? tunedLoop(q!.format === 'int8-signed' ? 8 : 4,
        q!.format === 'int4-offset', vector, threads, grouped) : gather ? `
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
        @group(0) @binding(0) var<storage, read> input: array<${gather ? 'i32' : vector ? 'vec4<f32>' : output}>;
        @group(0) @binding(1) var<storage, read> weights: array<${q ? 'u32' : type}>;
        ${q ? '@group(0) @binding(4) var<storage, read> scales: array<u32>;' + decoder(q) : ''}
        @group(0) @binding(2) var<storage, read_write> output: array<${output}>;
        @group(0) @binding(3) var<uniform> dims: array<vec4<u32>, 2>;

        ${mode === "round" && !gather ? `
        fn halfRound(value: f32) -> f32 {
            return quantizeToF16(value);
        }` : ""}
        ${vector && q?.format !== 'int8-signed' ? `
        fn unpackNibbles(word: u32) -> vec4<f32> {
            let n = vec4<u32>(word, word >> 4u, word >> 8u, word >> 12u) & vec4<u32>(15u);
            return vec4<f32>(${q?.format === 'int4-offset' ? 'n' : 'n ^ vec4<u32>(8u)'}) - vec4<f32>(8.0);
        }` : ''}
        ${parallel ? 'var<workgroup> partial: array<f32, 64>;' : ''}
        @compute @workgroup_size(64)
        fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
            ${parallel ? `
            let lane = gid.x % 64u;
            let part = lane % ${threads}u;
            let i = gid.y * (dims[1].y / ${threads}u) + gid.x / ${threads}u;` : `
            let i = gid.y * dims[1].y + gid.x;
            if (i >= dims[1].x) { return; }`}
            let base = dims[0].x;
            let localRows = dims[0].y;
            let rows = dims[0].z;
            let width = dims[0].w;
            ${body}
        }`;
    // Only scalar metadata is retained. Never keep a reference to the weight.
    const selection = projection ? {
        width, rows, batch: input.shape[0], packed: fast, vectorWidth: vector ? 4 : 1,
        threadsPerOutput: threads, groupScale: grouped
    } : null;
    return {shape, count, key, code, passes, dtype, selection};
}
