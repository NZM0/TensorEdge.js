import type {TensorInfo} from '@tensorflow/tfjs-core';
import type {RowStorage} from './storage';

// 16 token rows x 32 output columns. Each lane accumulates four dots.
// Offset INT4, group size 32, two BF16 scale words per u32.
export function tileEligible(s: RowStorage|undefined, w: TensorInfo, x: TensorInfo,
                             limits: GPUSupportedLimits, other?: RowStorage): boolean {
    const [cols, width] = w.shape;
    const rows = x.shape[0];
    const valid = (a: RowStorage|undefined) => a && a.dtype === 'float32' &&
        a.quant?.format === 'int4-offset' && a.quant.scaleDtype === 'bfloat16' &&
        a.quant.groupSize === 32 && a.shape.length === 2 &&
        a.shape[0] === cols && a.shape[1] === width && a.chunks.length > 0;
    if (!s || !valid(s) || w.shape.length !== 2 || x.shape.length !== 2 ||
        x.dtype !== 'float32' || x.shape[1] !== width || width < 256 ||
        width % 32 || rows < 16 || !cols || rows * width > 0xffffffff ||
        Math.ceil(rows / 16) > limits.maxComputeWorkgroupsPerDimension ||
        limits.maxComputeWorkgroupSizeX < 128 || limits.maxComputeInvocationsPerWorkgroup < 128 ||
        limits.maxStorageBuffersPerShaderStage < (other ? 6 : 4) ||
        limits.maxComputeWorkgroupStorageSize < (other ? 10240 : 6144)) return false;
    if (other && (!valid(other) || s.chunks.length !== other.chunks.length)) return false;
    return s.chunks.every((c, i) => !!c.scales && c.elements % width === 0 &&
        Math.ceil(c.elements / width / 32) <= limits.maxComputeWorkgroupsPerDimension &&
        (!other || (!!other.chunks[i].scales && other.chunks[i].elements === c.elements)));
}

export function tileShader(fused: boolean): string {
    const load = (w: string, b: number, scaleBinding: number) => `
        @group(0) @binding(${b}) var<storage,read> ${w}:array<u32>;
        @group(0) @binding(${scaleBinding}) var<storage,read> ${w}Scale:array<u32>;
        var<workgroup> ${w}Tile:array<vec4<f32>,256>;
        fn load${w}(i:u32, scaleIndex:u32, lane:u32, valid:bool) {
            var a = vec4<f32>(0.0);
            var b = vec4<f32>(0.0);
            if (valid) {
                let bits = ${w}Scale[scaleIndex / 2u];
                let s = bitcast<f32>((bits >> ((scaleIndex % 2u) * 16u)) << 16u);
                let raw = ${w}[i];
                a = unpack(raw) * s;
                b = unpack(raw >> 16u) * s;
            }
            ${w}Tile[2u * lane] = a;
            ${w}Tile[2u * lane + 1u] = b;
        }`;
    return `
        @group(0) @binding(0) var<storage,read> X:array<vec4<f32>>;
        @group(0) @binding(2) var<storage,read_write> Y:array<f32>;
        @group(0) @binding(3) var<uniform> dims:array<vec4<u32>,2>;
        var<workgroup> blockX:array<vec4<f32>,128>;
        fn unpack(word:u32) -> vec4<f32> {
            let n = (vec4<u32>(word) >> vec4<u32>(0u,4u,8u,12u)) & vec4<u32>(15u);
            return vec4<f32>(n) - vec4<f32>(8.0);
        }
        ${load('W', 1, 4)}
        ${fused ? load('U', 5, 6) : ''}
        @compute @workgroup_size(128)
        fn main(@builtin(workgroup_id) g:vec3<u32>, @builtin(local_invocation_index) lane:u32) {
            let width = dims[0].w;
            let rows = dims[1].w;
            let col = g.x * 32u + lane % 32u;
            let row = g.y * 16u + lane / 32u;
            var gate = vec4<f32>(0.0);
            ${fused ? 'var up = vec4<f32>(0.0);' : ''}
            for (var k = 0u; k < width / 32u; k++) {
                let r = g.y * 16u + lane / 8u;
                var x = vec4<f32>(0.0);
                if (r < rows) { x = X[r * (width / 4u) + k * 8u + lane % 8u]; }
                blockX[lane] = x;
                let c = g.x * 32u + lane / 4u;
                let si = c * (width / 32u) + k;
                let i = si * 4u + lane % 4u;
                loadW(i, si, lane, c < dims[0].y);
                ${fused ? 'loadU(i, si, lane, c < dims[0].y);' : ''}
                workgroupBarrier();
                for (var j = 0u; j < 8u; j++) {
                    let wi = (lane % 32u) * 8u + j;
                    let xi = (lane / 32u) * 8u + j;
                    ${['x','y','z','w'].map((ch, t) => `
                    gate.${ch} += dot(blockX[xi + ${32*t}u], WTile[wi]);
                    ${fused ? `up.${ch} += dot(blockX[xi + ${32*t}u], UTile[wi]);` : ''}`).join('')}
                }
                workgroupBarrier();
            }
            ${fused ? `
            let z = clamp((gate + gate * gate * gate * 0.044715) * 0.7978845608028654,
                          vec4<f32>(-10.0), vec4<f32>(10.0));
            let e = exp(-2.0 * abs(z));
            gate = (gate * 0.5) * (sign(z) * (1.0 - e) / (1.0 + e) + 1.0) * up;` : ''}
            for (var t = 0u; t < 4u; t++) {
                if (row + 4u * t < rows && col < dims[0].y) {
                    Y[(row + 4u * t) * dims[0].z + dims[0].x + col] = gate[t];
                }
            }
        }`;
}
