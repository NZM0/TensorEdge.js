import {TensorInfo, util} from '@tensorflow/tfjs-core';

import {HalfProgram} from './half_program';
import {getPrecision} from './precision';

export function halfReduce(
    x: TensorInfo, axes: number[], keep: boolean, op: 'sum'|'mean'|'softmax'
): HalfProgram {
    const softmax = op === 'softmax';
    const ordered = axes.length ? [...axes].sort((a, b) => a - b) :
        x.shape.map((_, i) => i);
    const first = ordered[0] ?? 0;
    if (first < 0 || ordered.some((axis, i) => axis !== first + i)) {
        throw new Error('float16 reductions require contiguous axes.');
    }
    const end = first + ordered.length;
    const prefix = x.shape.slice(0, first);
    const suffix = x.shape.slice(end);
    const length = util.sizeFromShape(x.shape.slice(first, end));
    const stride = util.sizeFromShape(suffix);
    const rows = util.sizeFromShape(prefix) * stride;
    if (!length && op === 'mean' && rows) {
        throw new Error('float16 mean of an empty axis is unsupported.');
    }
    const shape = softmax ? x.shape :
        prefix.concat(keep ? ordered.map(() => 1) : [], suffix);
    const width = Math.min(rows, 65535);
    const acc = getPrecision().auto ? 'f32' : 'f16';
    if (op === 'mean' && acc === 'f16' && length > 65504) {
        throw new Error('float16 mean divisor overflow. Use auto: true.');
    }

    // One workgroup per output row. Max subtraction keeps softmax stable.
    function tree(maximum: boolean) {
        return `
            scratch[lane] = value;
            workgroupBarrier();
            for (var s = 32u; s > 0u; s >>= 1u) {
                if (lane < s) {
                    let p = scratch[lane];
                    let q = scratch[lane + s];
                    scratch[lane] = ${maximum ? 'max(p, q)' : 'p + q'};
                }
                workgroupBarrier();
            }
        `;
    }

    return {
        inputs: [x], dtype: 'float16', shape,
        groups: [width, width ? Math.ceil(rows / width) : 0],
        dims: [rows, width, length, stride],
        key: 'half/reduce/' + op + '/' + acc,
        code: `
            enable f16;
            @group(0) @binding(0) var<storage, read> a: array<f16>;
            @group(0) @binding(1) var<storage, read_write> out: array<f16>;
            @group(0) @binding(2) var<uniform> dims: vec4<u32>;
            var<workgroup> scratch: array<${acc}, 64>;

            @compute @workgroup_size(64)
            fn main(@builtin(workgroup_id) group: vec3<u32>,
                    @builtin(local_invocation_index) lane: u32) {
                let row = group.x + group.y * dims.y;
                if (row >= dims.x) { return; }
                let length = dims.z;
                let stride = dims.w;
                let start = (row / stride) * length * stride + row % stride;
                var value = ${acc}(0);
                ${softmax ? `
                value = ${acc}(-65504.0);
                for (var i = lane; i < length; i += 64u) {
                    value = max(value, ${acc}(a[start + i]));
                }
                ${tree(true)}
                let peak = scratch[0];
                workgroupBarrier();
                value = ${acc}(0);` : ''}
                for (var i = lane; i < length; i += 64u) {
                    let term = ${acc}(a[start + i * stride]);
                    value += ${softmax ? 'exp(term - peak)' : 'term'};
                }
                ${tree(false)}
                ${softmax ? `
                for (var j = lane; j < length; j += 64u) {
                    let numerator = exp(${acc}(a[start + j]) - peak);
                    out[start + j] = f16(numerator / scratch[0]);
                }` : `
                if (lane == 0u) {
                    out[row] = f16(scratch[0]${op === 'mean' ? ' / ' + acc + '(length)' : ''});
                }`}
            }
        `
    };
}
