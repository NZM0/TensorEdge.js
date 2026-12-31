import {TensorEdgeError} from './storage_error';

/** Random-access source. Each read must return an ArrayBuffer of exactly the requested byte length. */
export interface DataSource {
    readonly byteLength: number;
    read(offset: number, length: number): Promise<ArrayBuffer>;
}

/** Asynchronous writer. close commits the output and abort discards incomplete data. */
export interface DataSink {
    write(offset: number, data: Uint8Array): Promise<void>;
    close(): Promise<void>;
    abort(): Promise<void>;
}

export type Input = DataSource|ArrayBuffer|Uint8Array|Blob|string;
export type Files = Record<string, Input>|Map<string, Input>;

export function ioError(message: string, details = {}): never {
    throw new TensorEdgeError('TE_IO_READ_FAILED', 'weights', message, details);
}

export function checkRange(size: number, start: number, length: number) {
    if (![size, start, length].every(n => Number.isSafeInteger(n) && n >= 0) ||
        start > size - length) ioError('Invalid byte range.', {size, start, length});
}

async function httpSource(url: string): Promise<DataSource> {
    let total: number|undefined;
    let tag: string|null = null;
    async function read(start: number, length: number) {
        const end = start + length - 1;
        const headers: Record<string, string> = {Range: 'bytes=' + start + '-' + end};
        if (tag) headers['If-Range'] = tag;
        const res = await fetch(url, {headers});
        const range = /^bytes (\d+)-(\d+)\/(\d+)$/.exec(res.headers.get('Content-Range') || '');
        const etag = res.headers.get('ETag');
        if (res.status !== 206 || !range || +range[1] !== start || +range[2] !== end ||
            !Number.isSafeInteger(+range[3]) || +range[3] <= end ||
            (total !== undefined && total !== +range[3]) || (tag && etag !== tag) ||
            (res.headers.has('Content-Length') && Number(res.headers.get('Content-Length')) !== length)) {
            await res.body?.cancel();
            ioError('Expected a matching HTTP 206 Content-Range.', {start, length, status: res.status});
        }
        total = +range[3];
        tag = etag?.startsWith('"') ? etag : null;
        const data = await res.arrayBuffer();
        if (data.byteLength !== length) ioError('Short HTTP read.');
        return data;
    }
    await read(0, 1);
    return {byteLength: total!, read};
}

/** Wraps local bytes, a Blob, a range-capable URL or a custom source with bounds checks. */
export async function dataSource(input: Input): Promise<DataSource> {
    let source: DataSource;
    if (typeof input === 'string') {
        source = await httpSource(input);
    } else if (input instanceof ArrayBuffer || input instanceof Uint8Array) {
        const bytes = input instanceof Uint8Array ? input : new Uint8Array(input);
        source = {
            byteLength: bytes.length,
            read: async (start, n) => new Uint8Array(bytes.subarray(start, start + n)).buffer
        };
    } else if (typeof Blob !== 'undefined' && input instanceof Blob) {
        source = {byteLength: input.size, read: (start, n) => input.slice(start, start + n).arrayBuffer()};
    } else {
        source = input as DataSource;
    }
    if (!source || typeof source.read !== 'function') ioError('Missing DataSource.');
    const size = source.byteLength;
    checkRange(size, 0, 0);
    return {
        byteLength: size,
        async read(offset, length) {
            checkRange(size, offset, length);
            if (!length) return new ArrayBuffer(0);
            try {
                const result = await source.read(offset, length);
                if (!(result instanceof ArrayBuffer) || result.byteLength !== length) {
                    ioError('Expected exact-length ArrayBuffer.', {offset, length, actual: result?.byteLength});
                }
                return result;
            } catch (error) {
                if (error instanceof TensorEdgeError) throw error;
                ioError(String(error), {offset, length});
            }
        }
    };
}

export function joinSources(parts: DataSource[]): DataSource {
    if (!parts.length) ioError('No shards.');
    if (parts.length === 1) return parts[0];
    const size = parts.reduce((sum, p) => sum + p.byteLength, 0);
    checkRange(size, 0, 0);
    return {
        byteLength: size,
        async read(offset, length) {
            checkRange(size, offset, length);
            const out = new Uint8Array(length);
            let cursor = 0;
            for (const part of parts) {
                const start = Math.max(cursor, offset);
                const end = Math.min(cursor + part.byteLength, offset + length);
                if (start < end) {
                    out.set(new Uint8Array(await part.read(start - cursor, end - start)), start - offset);
                }
                cursor += part.byteLength;
                if (cursor >= offset + length) break;
            }
            return out.buffer;
        }
    };
}

export function fileResolver(files?: Files, base?: string) {
    const loaded = new Map<string, Promise<DataSource>>();
    return (name: string) => {
        if (typeof name !== 'string' || !name) ioError('Invalid shard name.');
        if (!loaded.has(name)) {
            let input = files instanceof Map ? files.get(name) :
                files && Object.prototype.hasOwnProperty.call(files, name) ? files[name] : undefined;
            if (input === undefined && base) {
                if (!/^[a-zA-Z0-9_.\-/]+$/.test(name) || name.startsWith('/') ||
                    name.split('/').includes('..')) ioError('Expected relative shard name.', {name});
                input = new URL(name, new URL(base, globalThis.location?.href)).href;
            }
            if (input === undefined) ioError('Missing shard.', {name});
            loaded.set(name, dataSource(input));
        }
        return loaded.get(name)!;
    };
}

// Append-only default destination. Supply a file-backed DataSink for large exports.
/** Collects output chunks in memory for retrieval as a Blob after close(). */
export class MemorySink implements DataSink {
    private parts: Uint8Array[] = [];
    private size = 0;
    private closed = false;
    async write(offset: number, data: Uint8Array) {
        if (this.closed || offset !== this.size) throw new Error('Unexpected write offset.');
        this.parts.push(new Uint8Array(data));
        this.size += data.length;
    }
    async close() { this.closed = true; }
    async abort() { this.closed = true; this.parts = []; this.size = 0; }
    blob() { return new Blob(this.parts); }
}
