// Run after npm run build via localhost. No model or external dependencies.
const line = text => document.querySelector("#report").textContent += text + "\n";
const assert = (ok, message) => { if (!ok) throw Error(message); };
const gpu = tf.webgpu;
let fault;
let checks = 0;

async function exercise(dtype, width, length, heads, queries, options, layout = {}) {
    const cache = gpu.createKVCache({capacity: length, numHeads: heads, headDim: width, dtype, ...layout});
    const keys = new Float32Array(length * width * heads);
    const values = new Float32Array(keys.length);
    // Exact INT8 rows. A per-column sign change catches a duplicated output slice.
    const key = (p, h) => p === 0 ? 10 : p === 1024 ? -15 : (p + h) % 5 - 2;
    const value = (p, h) => p === 0 ? 5 : p === 1024 ? -4 : (p + 3 * h) % 7 - 3;
    const sign = j => (j % 3 === 0 ? 1 : -1);
    for (let p = 0; p < length; p++) {
        for (let h = 0; h < heads; h++) {
            const base = (p * heads + h) * width;
            keys[base + width - 1] = key(p, h);
            for (let j = 0; j < width; j++) values[base + j] = value(p, h) * sign(j);
        }
    }
    const qHeads = heads * 3;
    const q = new Float32Array(queries * qHeads * width);
    for (let i = 0; i < queries * qHeads; i++) q[(i + 1) * width - 1] = i % 3 - 1;
    try {
        const append = (first, end) => tf.tidy(() => {
            const part = array => tf.tensor3d(array.subarray(first * heads * width, end * heads * width),
                [end - first, heads, width]);
            cache.append(part(keys), part(values));
        });
        const split = Math.min(1024, length - 1);
        append(0, split);
        append(split, length);
        if (layout.pageSize) {
            cache.truncate(length - 1);
            append(length - 1, length);
        }
        const y = tf.tidy(() => gpu.cachedAttention(tf.tensor3d(q, [queries, qHeads, width]), cache,
            {scale: 1, ...options}));
        let output;
        try {
            output = await y.data();
        } finally {
            y.dispose();
        }
        if (fault) throw Error(fault);
        let error = 0;
        for (let i = 0; i < queries * qHeads; i++) {
            const h = Math.floor(i % qHeads / 3);
            const end = options.causal === false ? length :
                (options.start ?? length - queries) + Math.floor(i / qHeads) + 1;
            const first = Math.max(0, end - (options.windowSize ?? length));
            let sum = 0;
            let denominator = 0;
            for (let p = first; p < end; p++) {
                const weight = Math.exp(key(p, h) * (i % 3 - 1));
                sum += value(p, h) * weight;
                denominator += weight;
            }
            for (let j = 0; j < width; j++) {
                error = Math.max(error, Math.abs(output[i * width + j] - sign(j) * sum / denominator));
            }
        }
        assert(error < 0.001, JSON.stringify({dtype, width, length, options, error}));
        checks++;
        line([dtype, width, length, JSON.stringify({options, layout}), error.toExponential(3)].join(" "));
        cache.reset();
        assert(cache.length === 0, "Reset");
    } finally {
        cache.dispose();
    }
}

try {
    tf.env().set("WEBGPU_CPU_FORWARD", false);
    assert(await tf.setBackend("webgpu"), "No WebGPU");
    await tf.ready();
    const device = tf.backend().device;
    device.addEventListener("uncapturederror", e => { fault ??= e.error.message; });
    const before = tf.memory().numTensors;
    for (const type of ["float32", "int8", "float16"]) {
        if (type === "float16" && !device.features.has("shader-f16")) {
            line("SKIP float16 (shader-f16 unavailable)");
            continue;
        }
        await exercise(type, 3, 13, 1, 5, {}, {pageSize: 2});
        await exercise(type, 63, 19, 2, 7, {windowSize: 5, start: 3}, {pageSize: 4});
        await exercise(type, 517, 12, 2, 3, {causal: false}, {pageSize: 5});
        await exercise(type, 32, 2200, 1, 4, {}, {pageSize: 1100});
        await exercise(type, 7, 25, 1, 1, {windowSize: 6}, {pageSize: 4, retentionWindow: 6});
        for (const length of [1024, 1025, 2048, 4096, 8192, 8193, 16384]) {
            await exercise(type, 64, length, 1, 2, {});
        }
        await exercise(type, 512, 1025, 1, 3, {});
        await exercise(type, 516, 7, 2, 2, {});
        await exercise(type, 768, 1027, 2, 2, {causal: false});
        await exercise(type, 1028, 1100, 1, 2, {windowSize: 1025});
        await exercise(type, 64, 1300, 2, 4, {windowSize: 1025, start: 1022});
        await exercise(type, 64, 1300, 2, 4, {windowSize: 512});
    }
    const rejects = fn => {
        try {
            fn();
        } catch {
            return;
        }
        throw Error("Expected rejection");
    };
    const shape = {capacity: 100000000, numHeads: 1, headDim: 4};
    if (!device.features.has("shader-f16")) {
        rejects(() => gpu.createKVCache({...shape, dtype: "float16"}));
        const expanded = gpu.createKVCache({...shape, dtype: "float16", fallback: "float32"});
        assert(expanded.dtype === "float32", "Explicit fallback");
        expanded.dispose();
    }
    const big = gpu.createKVCache(shape);
    assert(big.capacityBytes === 3200000000 && !big.allocatedBytes && big.pageSize < big.capacity, "Lazy shape");
    big.dispose();
    const c = gpu.createKVCache({...shape, retentionWindow: 3, pageSize: 2});
    try {
        tf.tidy(() => {
            for (let i = 0; i < 9; i++) {
                const x = tf.fill([1, 1, 4], i);
                c.append(x, x);
            }
            assert(c.retainedStart === 6 && c.pageCount === 2 && c.allocatedBytes === 128, "Eviction");
            rejects(() => c.truncate(7));
            rejects(() => gpu.cachedAttention(tf.ones([1, 1, 4]), c, {start: 6}));
            rejects(() => gpu.cachedAttention(tf.ones([1, 1, 4]), c, {causal: false}));
        });
        const result = tf.tidy(() => gpu.cachedAttention(tf.zeros([1, 1, 4]), c));
        const data = await result.data();
        result.dispose();
        assert(data.every(x => Math.abs(x - 7) < 1e-5), "Retained mean");
        c.reset();
        assert(!c.allocatedBytes && !c.pageCount && !c.length, "Release");
    } finally {
        c.dispose();
    }
    line("PASS layout, retention, rewind and storage checks");
    assert(!fault && tf.memory().numTensors === before, fault || "Tensor leak");
    line("PASS " + checks);
    document.documentElement.dataset.status = "PASS";
} catch (error) {
    line(fault || error.stack || String(error));
    document.documentElement.dataset.status = "FAIL";
}
