import {DataType, TensorInfo, util} from '@tensorflow/tfjs-core';

export function decodeHalf(data: ArrayBuffer, count: number): Float32Array {
    const words = new Uint16Array(data, 0, count);
    const values = new Float32Array(count);
    for (let i = 0; i < count; i++) {
        const bits = words[i];
        const sign = bits & 0x8000 ? -1 : 1;
        const exponent = (bits >> 10) & 31;
        const fraction = bits & 1023;
        if (exponent === 31) {
            values[i] = fraction ? NaN : sign * Infinity;
        } else {
            values[i] = sign * (exponent === 0 ? fraction * 2 ** -24 :
                (1 + fraction / 1024) * 2 ** (exponent - 15));
        }
    }
    return values;
}

export interface HalfProgram {
    key: string;
    code: string;
    inputs: TensorInfo[];
    shape: number[];
    dtype: DataType;
    dims: number[];
    groups: [number, number];
}

export function castProgram(x: TensorInfo, dtype: DataType): HalfProgram {
    const from = x.dtype === 'float16' ? 'f16' : 'f32';
    const to = dtype === 'float16' ? 'f16' : 'f32';
    const count = util.sizeFromShape(x.shape);
    const width = Math.min(65535, Math.ceil(count / 64));
    return {
        key: 'half/cast/' + from + '/' + to,
        inputs: [x], shape: x.shape, dtype,
        dims: [count, width * 64, 0, 0],
        groups: [width, width ? Math.ceil(count / (64 * width)) : 0],
        code: `
            enable f16;
            @group(0) @binding(0) var<storage, read> x: array<${from}>;
            @group(0) @binding(1) var<storage, read_write> y: array<${to}>;
            @group(0) @binding(2) var<uniform> dims: vec4<u32>;

            @compute @workgroup_size(64)
            fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
                let i = gid.y * dims.y + gid.x;
                if (i < dims.x) { y[i] = ${to}(x[i]); }
            }
        `
    };
}

// Rank-2 only. Tile boundaries are zero-filled, including transposed inputs.
export function halfMatMulProgram(
    a: TensorInfo, b: TensorInfo, ta: boolean, tb: boolean, acc: string
): HalfProgram {
    if (a.shape.length !== 2 || b.shape.length !== 2 ||
        a.dtype !== 'float16' || b.dtype !== 'float16') {
        throw new Error('float16 MatMul requires two rank-2 float16 tensors.');
    }
    const m = a.shape[ta ? 1 : 0];
    const k = a.shape[ta ? 0 : 1];
    const n = b.shape[tb ? 0 : 1];
    if (k !== b.shape[tb ? 1 : 0]) throw new Error('float16 MatMul: inner dimensions differ.');
    return {
        key: ['half/matmul', acc, ta, tb].join('/'),
        inputs: [a, b], shape: [m, n], dtype: 'float16',
        dims: [m, n, k, 0], groups: [Math.ceil(n / 8), Math.ceil(m / 8)],
        code: `
            enable f16;
            @group(0) @binding(0) var<storage, read> a: array<f16>;
            @group(0) @binding(1) var<storage, read> b: array<f16>;
            @group(0) @binding(2) var<storage, read_write> y: array<f16>;
            @group(0) @binding(3) var<uniform> dims: vec4<u32>;
            var<workgroup> left: array<f16, 64>;
            var<workgroup> right: array<f16, 64>;

            @compute @workgroup_size(8, 8)
            fn main(@builtin(global_invocation_id) gid: vec3<u32>,
                    @builtin(local_invocation_id) lid: vec3<u32>) {
                let m = dims.x;
                let n = dims.y;
                let k = dims.z;
                let row = gid.y;
                let col = gid.x;
                let slot = lid.y * 8u + lid.x;
                var sum = ${acc}(0);
                for (var start = 0u; start < k; start += 8u) {
                    let ka = start + lid.x;
                    let kb = start + lid.y;
                    left[slot] = 0.0h;
                    right[slot] = 0.0h;
                    if (row < m && ka < k) {
                        left[slot] = a[${ta ? 'ka * m + row' : 'row * k + ka'}];
                    }
                    if (col < n && kb < k) {
                        right[slot] = b[${tb ? 'col * k + kb' : 'kb * n + col'}];
                    }
                    workgroupBarrier();
                    for (var j = 0u; j < 8u; j++) {
                        sum += ${acc}(left[lid.y * 8u + j]) * ${acc}(right[j * 8u + lid.x]);
                    }
                    workgroupBarrier();
                }
                if (row < m && col < n) { y[row * n + col] = f16(sum); }
            }
        `
    };
}
