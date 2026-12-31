import {TensorEdgeError} from './storage_error';

export type QuantFormat = 'int4-signed'|'int4-offset'|'int8-signed';
export interface QuantizationOptions {
    groupSize?: number;
    scaleDtype?: 'float32'|'float16'|'bfloat16';
}

export interface PackedWeight {
    packed: Uint8Array|ArrayBuffer;
    scales: Uint8Array|ArrayBuffer;
}

export interface QuantSpec extends Required<QuantizationOptions> {
    format: QuantFormat;
    rowBytes: number;
    scaleRowBytes: number;
    groups: number;
}

export function invalid(reason: string, details = {}): never {
    throw new TensorEdgeError('TE_QUANTIZATION_CONFIG', 'quantize', reason, details);
}

export function quantSpec(format: string, width: number, opt: QuantizationOptions = {},
                          packed = false): QuantSpec {
    if (format !== 'int4-signed' && format !== 'int4-offset' && format !== 'int8-signed') {
        invalid('Specify int4-signed, int4-offset or int8-signed explicitly.', {format});
    }
    if (!opt || typeof opt !== 'object' || Array.isArray(opt) ||
        Object.keys(opt).some(k => k !== 'groupSize' && k !== 'scaleDtype')) {
        invalid('Expected groupSize and scaleDtype.');
    }
    if (packed && (opt.groupSize === undefined || opt.scaleDtype === undefined)) {
        invalid('Packed input requires explicit groupSize and scaleDtype.');
    }
    const {groupSize = 32, scaleDtype = 'float32'} = opt;
    if (!Number.isSafeInteger(groupSize) || groupSize < 1 || groupSize > 0x7fffffff ||
        !['float32', 'float16', 'bfloat16'].includes(scaleDtype)) {
        invalid('Invalid groupSize or scaleDtype.', {groupSize, scaleDtype});
    }
    const groups = Math.ceil(width / groupSize);
    const rowBytes = format === 'int8-signed' ? width : Math.ceil(width / 2);
    const scaleRowBytes = groups * (scaleDtype === 'float32' ? 4 : 2);
    return {format, groupSize, scaleDtype, groups, rowBytes, scaleRowBytes};
}

// All file bytes are little endian. Each row starts at a byte boundary.
// Unused high nibbles and GPU alignment padding are never addressed as values.
export function packedBytes(value: PackedWeight, spec: QuantSpec, rows: number) {
    function view(data: ArrayBuffer|Uint8Array, name: string, expected: number) {
        const array = data instanceof ArrayBuffer ? new Uint8Array(data) : data;
        if (!(array instanceof Uint8Array) || array.byteLength !== expected) {
            invalid('Expected exact-length Uint8Array or ArrayBuffer.', {
                name, expected, actual: array?.byteLength
            });
        }
        return array;
    }
    if (Object.keys(value).some(k => k !== "packed" && k !== "scales")) {
        invalid("Only packed and scales are accepted. Specify metadata in storage.");
    }
    const packed = view(value.packed, 'packed', rows * spec.rowBytes);
    const scales = view(value.scales, 'scales', rows * spec.scaleRowBytes);
    const dv = new DataView(scales.buffer, scales.byteOffset, scales.byteLength);
    const stride = spec.scaleDtype === 'float32' ? 4 : 2;
    const infinity = spec.scaleDtype === 'float16' ? 0x7c00 : 0x7f80;
    for (let i = 0; i < scales.length; i += stride) {
        const high = dv.getUint16(i + stride - 2, true);
        if (high >= infinity) invalid('Expected finite nonnegative scales.', {offset: i});
    }
    return {packed, scales};
}

function scaleReader(q: QuantSpec) {
    if (q.scaleDtype === 'float32') return 'return bitcast<f32>(scales[i]);';
    return `
        let word = scales[i >> 1u];
        let bits = (word >> ((i & 1u) * 16u)) & 65535u;
        return ${q.scaleDtype === 'float16' ?
            'unpack2x16float(bits).x' : 'bitcast<f32>(bits << 16u)'};`;
}

// Shared between explicit expansion and fused Gather / MatMul.
export function decoder(q: QuantSpec) {
    const eight = q.format === 'int8-signed';
    const bits = eight ? 8 : 4;
    const sign = 1 << (bits - 1);
    const decode = q.format === 'int4-offset' ? 'i32(raw) - 8' :
        `i32(raw ^ ${sign}u) - ${sign}`;
    return `
        fn scaleAt(i: u32) -> f32 { ${scaleReader(q)} }
        fn decode(row: u32, col: u32, width: u32, groupSize: u32) -> f32 {
            let stride = ${eight ? 'width' : '(width + 1u) / 2u'};
            let pos = row * stride + ${eight ? 'col' : 'col / 2u'};
            let shift = (pos % 4u) * 8u ${eight ? '' : '+ (col % 2u) * 4u'};
            let raw = (weights[pos / 4u] >> shift) & ${2 * sign - 1}u;
            let groups = (width - 1u) / groupSize + 1u;
            return f32(${decode}) * scaleAt(row * groups + col / groupSize);
        }`;
}

export type QuantStage = 'scale'|'pack'|'expand';

export function quantShader(q: QuantSpec, stage: QuantStage, half: boolean) {
    const type = half ? 'f16' : 'f32';
    const eight = q.format === 'int8-signed';
    const max = eight ? 127 : 7;
    const wide = q.scaleDtype === 'float32';
    // A single invocation writes the entire word, including two 16-bit scales
    // or up to eight quantized values. No shared read-modify-write.
    const header = `
        ${half ? 'enable f16;' : ''}
        @group(0) @binding(0) var<uniform> dims: array<vec4<u32>, 2>;
        ${stage === 'expand' ? `
        @group(0) @binding(1) var<storage, read> weights: array<u32>;
        @group(0) @binding(2) var<storage, read> scales: array<u32>;
        @group(0) @binding(3) var<storage, read_write> result: array<${type}>;
        ${decoder(q)}` : `
        @group(0) @binding(1) var<storage, read> src: array<${type}>;
        @group(0) @binding(2) var<storage, ${stage === 'scale' ? 'read_write' : 'read'}> scales: array<u32>;
        ${stage === 'pack' ? `
        @group(0) @binding(3) var<storage, read_write> weights: array<u32>;
        fn scaleAt(i: u32) -> f32 { ${scaleReader(q)} }` : ''}`}
        @compute @workgroup_size(64)
        fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
            let i = gid.y * dims[1].y + gid.x;
            if (i >= dims[1].x) { return; }
            let width = dims[0].x;
            let groupSize = dims[0].y;
            let groups = dims[0].z;
            let start = dims[0].w;
            let rows = dims[1].z;
            let stride = dims[1].w;
    `;
    if (stage === 'expand') return header + `
        result[start + i] = ${type}(decode(i / width, i % width, width, groupSize));
    }`;
    if (stage === 'scale') {
        const encode = wide ? 'bitcast<u32>(s)' : q.scaleDtype === 'float16' ?
            'pack2x16float(vec2<f32>(clamp(s, 5.960464477539063e-8, 65504.0), 0.0))' :
            '(bits + 32767u + ((bits >> 16u) & 1u)) >> 16u';
        return header + `
            var word = 0u;
            for (var j = 0u; j < ${wide ? 1 : 2}u; j++) {
                let index = i * ${wide ? 1 : 2}u + j;
                if (index >= rows * groups) { break; }
                let col = (index % groups) * groupSize;
                let base = start + (index / groups) * width + col;
                var peak = 0.0;
                for (var k = 0u; k < min(groupSize, width - col); k++) {
                    peak = max(peak, abs(f32(src[base + k])));
                }
                let s = select(max(peak / ${max}.0, 1.17549435e-38), 1.0, peak == 0.0);
                let bits = bitcast<u32>(s);
                let encoded = ${encode};
                word |= encoded << (j * 16u);
            }
            scales[i] = word;
        }`;
    }
    return header + `
        var word = 0u;
        for (var j = 0u; j < 4u; j++) {
            let pos = i * 4u + j;
            let row = pos / stride;
            if (row >= rows) { break; }
            for (var n = 0u; n < ${eight ? 1 : 2}u; n++) {
                let col = (pos % stride) * ${eight ? 1 : 2}u + n;
                if (col >= width) { break; }
                let s = scaleAt(row * groups + col / groupSize);
                let x = f32(src[start + row * width + col]);
                ${q.scaleDtype === 'bfloat16' ? `
                // The division estimates the bin only. A BF16 scale times an
                // 8-bit half-step is exact in normal FP32 range. Compare before
                // division so reciprocal approximations cannot move a tie.
                let magnitude = abs(x);
                let low = u32(min(magnitude / s, ${max}.0));
                let boundary = (f32(low) + 0.5) * s;
                let up = magnitude > boundary ||
                    (magnitude == boundary && (low & 1u) != 0u);
                let nearest = i32(min(low + select(0u, 1u, up), ${max}u));
                let v = select(nearest, -nearest, x < 0.0);` : `
                let v = i32(clamp(round(x / s), -${max}.0, ${max}.0));`}
                let encoded = u32(v ${q.format === 'int4-offset' ? '+ 8' : ''}) & ${2 * max + 1}u;
                word |= encoded << (j * 8u + n * 4u);
            }
        }
        weights[i] = word;
    }`;
}
