/** Run from tensorgpu with node tests/buffer-lifecycle.mjs. No GPU or weights required. */
import assert from "node:assert/strict";
import {fileURLToPath} from "node:url";
import {build} from "esbuild";

const source = new URL("../../tfjs-backend-webgpu/src/buffer_manager.ts", import.meta.url);
const bundle = await build({
    entryPoints: [fileURLToPath(source)],
    bundle: true,
    write: false,
    format: "esm",
    platform: "node"
});
const url = "data:text/javascript;base64," + Buffer.from(bundle.outputFiles[0].contents).toString("base64");
const {BufferManager} = await import(url);
globalThis.GPUBufferUsage = {STORAGE: 128, UNIFORM: 64, MAP_READ: 1, MAP_WRITE: 2};
const live = new Set();
const device = {
    limits: {maxBufferSize: 1 << 24, maxStorageBufferBindingSize: 1 << 24},
    createBuffer({size, usage}) {
        const buffer = {
            size,
            usage,
            destroy() {
                assert(live.delete(this), "double destroy");
            }
        };
        live.add(buffer);
        return buffer;
    }
};

function check(pool) {
    const all = new Set();
    let bytes = 0;
    let usedBytes = 0;
    let idle = 0;
    for (const [key, group] of pool.groups) {
        assert(group.used.length + group.free.length > 0, "orphan key");
        for (const buffer of [...group.used, ...group.free]) {
            assert.equal(key, buffer.size + "_" + buffer.usage);
            assert(!all.has(buffer));
            all.add(buffer);
            bytes += buffer.size;
        }
        for (const buffer of group.used) usedBytes += buffer.size;
        for (const buffer of group.free) {
            if (pool.idleOrder) assert(pool.idleOrder.has(buffer));
            idle++;
        }
    }
    assert.deepEqual(all, live);
    assert.equal(pool.numBytesAllocated, bytes);
    assert.equal(pool.numBytesUsed, usedBytes);
    assert.equal(pool.getNumFreeBuffers(), idle);
    assert.equal(pool.getNumUsedBuffers(), all.size - idle);
    if (pool.idleOrder) assert.equal(pool.idleOrder.size, idle);
}

for (const mode of ["bucket", "lru"]) {
    const pool = new BufferManager(device);
    pool.poolEviction = mode;
    pool.maxPoolBytes = 0;
    for (let i = 1; i <= 4096; i++) {
        pool.releaseBuffer(pool.acquireBuffer(i * 4, 128));
    }
    check(pool);
    assert.equal(pool.groups.size, 0);

    pool.maxPoolBytes = 64;
    const a = pool.acquireBuffer(64, 128);
    const b = pool.acquireBuffer(64, 128);
    const profile = pool.beginMemoryProfile();
    pool.releaseBuffer(a);
    pool.releaseBuffer(b);
    check(pool);
    const survivor = pool.acquireBuffer(64, 128);
    assert.equal(survivor, mode === "lru" ? b : a);
    pool.trimPool();
    check(pool);
    pool.releaseBuffer(survivor, false);
    assert.throws(() => pool.releaseBuffer(survivor));
    assert.equal(profile.end().totals.destroyed, 2);
    check(pool);

    pool.maxPoolBytes = Infinity;
    for (let i = 1; i <= 64; i++) pool.releaseBuffer(pool.acquireBuffer(i * 4, 128));
    assert.equal(pool.groups.size, 64);
    pool.trimPool(512);
    check(pool);
    pool.trimPool();
    check(pool);

    pool.trimAboveBytes = 32;
    pool.releaseBuffer(pool.acquireBuffer(32, 128));
    const other = pool.acquireBuffer(32, 128, false, false);
    check(pool);
    pool.releaseBuffer(other, false);
    pool.releaseBuffer(pool.acquireBuffer(16, 64));
    pool.poolEviction = mode === "lru" ? "bucket" : "lru";
    pool.acquireBuffer(16, 128);
    check(pool);
    pool.dispose();
    check(pool);
    assert.equal(live.size, 0);
    console.log(mode, "PASS");
}
