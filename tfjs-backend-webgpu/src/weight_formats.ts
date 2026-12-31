import {QuantSpec, quantSpec} from './quantization';
import {checkRange, dataSource, DataSource, fileResolver, Files, Input, ioError, joinSources} from './weight_io';

export type FileFormat = 'tensoredge'|'safetensors'|'tfjs'|'raw';
export interface OpenOptions {
    format?: FileFormat;
    files?: Files;
    manifest?: object;
}

export interface Entry {
    name: string;
    shape: number[];
    dtype: 'float32'|'float16';
    format: string;
    quant?: QuantSpec;
    packed: DataSource;
    scales?: DataSource;
    rowBytes: number;
    width: number;
    rows: number;
}

const maxHeader = 64 * 1024 * 1024;
const decode = (data: ArrayBuffer) => JSON.parse(new TextDecoder('utf-8', {fatal: true}).decode(data));

function slice(src: DataSource, offset: number, length: number): DataSource {
    checkRange(src.byteLength, offset, length);
    return {
        byteLength: length,
        read(start, count) {
            checkRange(length, start, count);
            return src.read(start + offset, count);
        }
    };
}

function geometry(shape: number[]) {
    if (!Array.isArray(shape) || shape.some(n => !Number.isSafeInteger(n) || n < 0 || n > 0x7fffffff)) {
        ioError('Invalid shape.', {shape});
    }
    const rows = shape.length === 2 ? shape[0] : 1;
    const width = shape.length === 2 ? shape[1] : shape.reduce((n, d) => n * d, 1);
    if (!Number.isSafeInteger(rows * width * 4)) ioError('Invalid element count.');
    return {width, rows};
}

function plain(name: string, shape: number[], format: string, packed: DataSource): Entry {
    if (!['float32', 'float16', 'bfloat16'].includes(format)) ioError('Unsupported dtype.', {name, format});
    const {rows, width} = geometry(shape);
    const rowBytes = width * (format === 'float32' ? 4 : 2);
    if (packed.byteLength !== rows * rowBytes) ioError('Incorrect weight length.', {name});
    return {name, shape: shape.slice(), dtype: format === 'float16' ? 'float16' : 'float32',
        format, packed, rowBytes, width, rows};
}

async function safe(src: DataSource) {
    const view = new DataView(await src.read(0, 8));
    const length = view.getUint32(0, true);
    if (view.getUint32(4, true) || length > maxHeader || !length) ioError('Invalid Safetensors header size.');
    const headerBytes = await src.read(8, length);
    if (new Uint8Array(headerBytes)[0] !== 123) ioError('Invalid Safetensors header.');
    const header = decode(headerBytes);
    const start = 8 + length;
    const formats: Record<string, string> = {F32: 'float32', F16: 'float16', BF16: 'bfloat16'};
    const result = new Map<string, Entry>();
    const ranges: number[][] = [];
    for (const name of Object.keys(header)) {
        if (name === '__metadata__') continue;
        const {shape, dtype, data_offsets: offsets} = header[name];
        if (!Array.isArray(offsets) || offsets.length !== 2 || !offsets.every(Number.isSafeInteger)) ioError('Invalid data_offsets.', {name});
        const [a, b] = offsets;
        checkRange(src.byteLength - start, a, b - a);
        ranges.push([a, b]);
        result.set(name, plain(name, shape, formats[dtype], slice(src, start + a, b - a)));
    }
    let last = 0;
    for (const [a, b] of ranges.sort((x, y) => x[0] - y[0] || x[1] - y[1])) {
        if (a !== last) ioError('Overlapping or missing Safetensors data.');
        last = b;
    }
    if (last !== src.byteLength - start) ioError('Unindexed Safetensors bytes.');
    return result;
}

export type Archive = {manifest: object, files: Files};

export async function entries(input: Input|Archive, opt: OpenOptions) {
    const archive = typeof input === 'object' && input && 'manifest' in input ? input : undefined;
    const base = typeof input === 'string' ? input : undefined;
    const resolve = fileResolver(opt.files ?? archive?.files, base);
    let manifest: any = opt.manifest ?? archive?.manifest;
    if (!manifest) {
        const json = opt.format ? opt.format !== 'safetensors' :
            /\.json($|[?#])/i.test(base ?? (input as File)?.name ?? '');
        if (!json) return safe(await dataSource(input as Input));
        if (base) {
            const response = await fetch(base);
            if (!response.ok || Number(response.headers.get('Content-Length')) > maxHeader) {
                ioError('Cannot read manifest.', {status: response.status});
            }
            const bytes = await response.arrayBuffer();
            if (bytes.byteLength > maxHeader) ioError('Manifest too large.');
            manifest = decode(bytes);
        } else {
            const src = await dataSource(input as Input);
            if (src.byteLength > maxHeader) ioError('Manifest too large.');
            manifest = decode(await src.read(0, src.byteLength));
        }
    }
    if (opt.format && !['tfjs', 'raw', 'tensoredge', 'safetensors'].includes(opt.format)) {
        ioError('Unrecognized file format.');
    }
    const result = new Map<string, Entry>();
    function add(entry: Entry) {
        if (!entry.name || result.has(entry.name)) ioError('Missing or duplicate weight name.');
        result.set(entry.name, entry);
    }
    if (manifest.weight_map) {
        const shards = new Map<string, Map<string, Entry>>();
        for (const name of Object.keys(manifest.weight_map)) {
            const file = manifest.weight_map[name];
            if (!shards.has(file)) shards.set(file, await safe(await resolve(file)));
            const entry = shards.get(file)!.get(name);
            if (!entry) ioError('Missing indexed weight.', {name, file});
            add(entry);
        }
    } else if (manifest.weightsManifest || Array.isArray(manifest)) {
        for (const group of manifest.weightsManifest ?? manifest) {
            const parts: DataSource[] = [];
            for (const path of group.paths) parts.push(await resolve(path));
            const src = joinSources(parts);
            let offset = 0;
            for (const {name, shape, dtype, quantization} of group.weights) {
                if (dtype !== 'float32' || quantization) ioError('Expected TF.js float32 weights.', {name});
                const {rows, width} = geometry(shape);
                const length = rows * width * 4;
                add(plain(name, shape, dtype, slice(src, offset, length)));
                offset += length;
            }
            if (offset !== src.byteLength) ioError('TF.js weight group length mismatch.');
        }
    } else {
        // Read v1 archives created before the public API was frozen.
        const native = manifest.format === 'tensoredge' || manifest.format === 'tensorgpu';
        if (!(native && manifest.version === 1) &&
            manifest.format !== 'raw') ioError('Unsupported manifest format or version.');
        async function part(spec: any) {
            const items = Array.isArray(spec) ? spec : [spec];
            const parts: DataSource[] = [];
            for (const item of items) {
                const src = item.file === undefined && opt.manifest ?
                    await dataSource(input as Input) : await resolve(item.file);
                parts.push(slice(src, item.offset ?? 0, item.length ?? src.byteLength));
            }
            return joinSources(parts);
        }
        for (const name of Object.keys(manifest.weights)) {
            const spec = manifest.weights[name];
            const {shape, dtype, format, quantization} = spec;
            const {width, rows} = geometry(shape);
            const packed = await part(spec.packed);
            if (spec.scales !== undefined || quantization !== undefined || format?.startsWith('int')) {
                if (shape.length !== 2 || !['float32', 'float16'].includes(dtype) || !spec.scales) {
                    ioError('Expected rank-2 quantized weight with scales and logical dtype.', {name});
                }
                const quant = quantSpec(format, width, quantization, true);
                const scales = await part(spec.scales);
                if (packed.byteLength !== rows * quant.rowBytes ||
                    scales.byteLength !== rows * quant.scaleRowBytes) ioError('Packed length mismatch.', {name});
                add({name, dtype, format, shape: shape.slice(), quant, width, rows,
                    rowBytes: quant.rowBytes, packed, scales});
            } else {
                if (dtype && format && dtype !== format && !(dtype === 'float32' && format === 'bfloat16')) {
                    ioError('Inconsistent dtype and format.', {name});
                }
                add(plain(name, shape, format ?? dtype, packed));
            }
        }
    }
    return result;
}
