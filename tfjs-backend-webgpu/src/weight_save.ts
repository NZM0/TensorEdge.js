import {backend, Tensor, util} from '@tensorflow/tfjs-core';
import type {WebGPUBackend} from './backend_webgpu';
import {getMemoryPolicy, readWeightChunks, storageInfo} from './storage';
import {TensorEdgeError} from './storage_error';
import {DataSink, MemorySink} from './weight_io';
import type {FileFormat} from './weight_formats';

/** Metadata returned after the destination has committed the weights. */
export interface SavedWeights {
    /** Embedded formats carry their metadata in the payload. */
    manifest: object|undefined;
    /** Present only for MemorySink, including the default destination. */
    data: Blob|undefined;
    files: Record<string, Blob>;
    byteLength: number;
}

/** Output format, data file name and transfer budget in bytes. */
export interface SaveOptions {
    format?: FileFormat;
    dataFile?: string;
    transferBytes?: number;
}

// The numeric payload is written first for manifest-based formats. Only
// return the manifest once the caller's sink has committed successfully.
/**
 * Writes named tensors and closes the sink before returning metadata.
 * Keep tensors alive until the Promise settles. Use tensoredge for packed weights.
 * @param weights Named tensors on the current WebGPU backend.
 * @param destination Optional sink. Omitting it uses an in-memory Blob.
 * @param options Format and transfer options. Defaults to tensoredge.
 * @returns Manifest when applicable, byte length and in-memory data when available.
 */
export function saveWeights(
    weights: Record<string, Tensor>, destination?: MemorySink|null, options?: SaveOptions
): Promise<SavedWeights & {data: Blob}>;
export function saveWeights(
    weights: Record<string, Tensor>, destination?: DataSink|null, options?: SaveOptions
): Promise<SavedWeights>;
export async function saveWeights(weights: Record<string, Tensor>, destination?: DataSink|null,
                                  options: SaveOptions = {}): Promise<SavedWeights> {
    const {format = 'tensoredge', dataFile = 'weights.bin',
        transferBytes = getMemoryPolicy().transferBytes} = options;
    const sink = destination ?? new MemorySink();
    let cursor = 0;
    const write = async (bytes: Uint8Array) => {
        for (let i = 0; i < bytes.length; i += transferBytes) {
            const block = bytes.subarray(i, i + transferBytes);
            await sink.write(cursor, block);
            cursor += block.length;
        }
    };
    try {
        if (!['tensoredge', 'safetensors', 'tfjs', 'raw'].includes(format) ||
            !dataFile || !Number.isSafeInteger(transferBytes) || transferBytes < 4 || transferBytes % 4) {
            throw new Error('Invalid save options.');
        }
        const specs: Record<string, object> = Object.create(null);
        const safe: Record<string, object> = Object.create(null);
        const tfjs: object[] = [];
        const jobs: Array<() => Promise<void>> = [];
        const gpu = backend() as WebGPUBackend;
        let offset = 0;
        for (const [name, t] of Object.entries(weights)) {
            const {dtype, shape} = t;
            const info = storageInfo(t);
            const store = gpu.tensorMap.get(t.dataId).storage;
            const q = store?.quant;
            if (!name || name === '__metadata__' || (dtype !== 'float32' && dtype !== 'float16') ||
                (format === 'tfjs' && dtype !== 'float32') ||
                (q && (format === 'tfjs' || format === 'safetensors'))) {
                throw new Error('Unsupported export for ' + name + '. Use tensoredge or dequantize explicitly.');
            }
            const segment = (length: number, part?: 'packed'|'scales') => {
                const field = {file: dataFile, offset, length};
                offset += length;
                jobs.push(async () => {
                    const start = cursor;
                    if (store) {
                        await readWeightChunks(t, (_, block) => write(block), part);
                    } else {
                        const source = gpu.tensorMap.get(t.dataId);
                        if (source.resource instanceof GPUBuffer) {
                            for (let i = 0; i < length; i += transferBytes) {
                                const count = Math.min(length - i, transferBytes);
                                const block = await gpu.getBufferData(source.resource, i, Math.ceil(count / 4) * 4);
                                await write(new Uint8Array(block, 0, count));
                            }
                        } else {
                            const data = await t.data() as Float32Array;
                            const out = dtype === 'float16' ? util.binary16Bits(data) : data;
                            await write(new Uint8Array(out.buffer, out.byteOffset, out.byteLength));
                        }
                    }
                    if (cursor - start !== length) throw new Error('Length mismatch for ' + name);
                });
                return field;
            };
            const packed = q ? segment(shape[0] * q.rowBytes, 'packed') :
                segment(t.size * util.bytesPerElement(dtype));
            specs[name] = {dtype, shape: shape.slice(), format: info.format, packed,
                ...(q && {quantization: {groupSize: q.groupSize, scaleDtype: q.scaleDtype},
                    scales: segment(shape[0] * q.scaleRowBytes, 'scales')})};
            safe[name] = {dtype: dtype === 'float32' ? 'F32' : 'F16', shape,
                data_offsets: [packed.offset, packed.offset + packed.length]};
            tfjs.push({name, shape, dtype});
        }
        let manifest: object|undefined;
        if (format === 'safetensors') {
            const json = new TextEncoder().encode(JSON.stringify(safe));
            const length = Math.ceil(json.length / 8) * 8;
            if (length > 64 * 1024 * 1024) throw new Error('Header too large.');
            const header = new Uint8Array(8 + length);
            new DataView(header.buffer).setUint32(0, length, true);
            header.fill(32, 8);
            header.set(json, 8);
            await write(header);
        } else if (format === 'tfjs') {
            manifest = {weightsManifest: [{paths: [dataFile], weights: tfjs}]};
        } else {
            manifest = {format, version: 1, weights: specs};
        }
        for (const job of jobs) await job();
        await sink.close();
        const data = sink instanceof MemorySink ? sink.blob() : undefined;
        const files: Record<string, Blob> = data ? {[dataFile]: data} : {};
        return {manifest, data, files, byteLength: cursor};
    } catch (error) {
        try { await sink.abort(); } catch (_) { /* Preserve first error. */ }
        throw new TensorEdgeError('TE_IO_WRITE_FAILED', 'saveWeights', String(error), {format, offset: cursor});
    }
}
