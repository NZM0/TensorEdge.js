import {broadcast_util, TensorInfo, util} from '@tensorflow/tfjs-core';

import {BinaryOpType} from './binary_op_util';
import {HalfProgram} from './half_program';
import {getPrecision} from './precision';
import {UnaryOpType} from './unary_op_util';

const unary = new Map<UnaryOpType, string>([
    [UnaryOpType.ABS, 'abs(x)'],
    [UnaryOpType.NEG, '-x'],
    [UnaryOpType.RELU, 'max(x, 0.0)'],
    [UnaryOpType.SQUARE, 'x * x'],
    [UnaryOpType.SQRT, 'sqrt(x)'],
    [UnaryOpType.RSQRT, 'inverseSqrt(x)'],
    [UnaryOpType.LOG, 'log(x)'],
    [UnaryOpType.EXP, 'exp(x)'],
    [UnaryOpType.TANH, 'tanh(x)'],
    [UnaryOpType.SIGMOID, 'select(t / (1.0 + t), 1.0 / (1.0 + t), x >= 0.0)']
]);

const binary = new Map<BinaryOpType, string>([
    [BinaryOpType.ADD, 'x + y'],
    [BinaryOpType.SUB, 'x - y'],
    [BinaryOpType.MUL, 'x * y'],
    [BinaryOpType.DIV, 'x / y']
]);

function layout(shape: number[]) {
    const size = util.sizeFromShape(shape);
    const width = Math.min(65535, Math.ceil(size / 64));
    const height = width ? Math.ceil(size / (64 * width)) : 0;
    const groups: [number, number] = [width, height];
    return {shape, groups, dims: [size, width * 64, 0, 0]};
}

export function halfUnary(a: TensorInfo, op: UnaryOpType): HalfProgram {
    const expression = unary.get(op);
    if (!expression) throw new Error('Unsupported float16 unary op: ' + op);
    const widen = [UnaryOpType.LOG, UnaryOpType.EXP, UnaryOpType.TANH,
        UnaryOpType.SIGMOID, UnaryOpType.RSQRT, UnaryOpType.SQRT].includes(op);
    const type = widen && getPrecision().auto ? 'f32' : 'f16';
    return {
        ...layout(a.shape), inputs: [a], dtype: 'float16',
        key: 'half/unary/' + op + '/' + type,
        code: `
            enable f16;
            @group(0) @binding(0) var<storage, read> a: array<f16>;
            @group(0) @binding(1) var<storage, read_write> out: array<f16>;
            @group(0) @binding(2) var<uniform> dims: vec4<u32>;
            @compute @workgroup_size(64)
            fn main(@builtin(global_invocation_id) id: vec3<u32>) {
                let i = id.x + id.y * dims.y;
                if (i >= dims.x) { return; }
                let x = ${type}(a[i]);
                ${op === UnaryOpType.SIGMOID ? 'let t = exp(-abs(x));' : ''}
                out[i] = f16(${expression});
            }
        `
    };
}

export function halfBinary(a: TensorInfo, b: TensorInfo, op: BinaryOpType): HalfProgram {
    const expression = binary.get(op);
    if (!expression || a.dtype !== 'float16' || b.dtype !== 'float16') {
        throw new Error('Unsupported float16 binary operands: ' + op);
    }
    const shape = broadcast_util.assertAndGetBroadcastShape(a.shape, b.shape);
    const info = layout(shape);
    const broadcast = !util.arraysEqual(a.shape, b.shape);
    const rank = broadcast ? shape.length : 0;
    if (rank > 6) throw new Error('float16 broadcasting supports up to rank 6.');

    // Align trailing dimensions. Singleton axes use a zero stride.
    let sa = 1;
    let sb = 1;
    for (let j = 1; j <= rank; j++) {
        const da = a.shape[a.shape.length - j] ?? 1;
        const db = b.shape[b.shape.length - j] ?? 1;
        info.dims.push(shape[rank - j], da === 1 ? 0 : sa, db === 1 ? 0 : sb, 0);
        sa *= da;
        sb *= db;
    }
    return {
        ...info, inputs: [a, b], dtype: 'float16',
        key: 'half/binary/' + op + '/' + rank,
        code: `
            enable f16;
            @group(0) @binding(0) var<storage, read> a: array<f16>;
            @group(0) @binding(1) var<storage, read> b: array<f16>;
            @group(0) @binding(2) var<storage, read_write> out: array<f16>;
            @group(0) @binding(3) var<uniform> dims: array<vec4<u32>, ${rank + 1}>;
            @compute @workgroup_size(64)
            fn main(@builtin(global_invocation_id) id: vec3<u32>) {
                let i = id.x + id.y * dims[0].y;
                if (i >= dims[0].x) { return; }
                ${rank === 0 ? 'let x = a[i]; let y = b[i];' : `
                var remaining = i;
                var indices = vec2<u32>(0);
                for (var j = 1u; j <= ${rank}u; j++) {
                    let axis = dims[j];
                    indices += (remaining % axis.x) * axis.yz;
                    remaining /= axis.x;
                }
                let x = a[indices.x];
                let y = b[indices.y];`}
                out[i] = ${expression};
            }
        `
    };
}
