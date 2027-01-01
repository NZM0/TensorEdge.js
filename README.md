# TensorEdge.js

Run inference and fine-tune models on a device with JavaScript and WebGPU.
TensorEdge.js is an independent fork of TensorFlow.js with quantized weights,
attention, low-rank adapters, memory controls and training checkpoints.

## Browser with a bundler

```sh
npm install tensoredge@1.1.0
```

```js
import * as tf from "tensoredge";

async function example() {
    if (!await tf.setBackend("webgpu")) throw Error("WebGPU unavailable");
    await tf.ready();
    const y = tf.tidy(() => tf.webgpu.gelu(tf.tensor1d([-1, 0, 1])));
    try {
        console.log(await y.data());
    } finally {
        y.dispose();
    }
}

example().catch(console.error);
```

## Classic browser script

```html
<script src="https://cdn.jsdelivr.net/npm/tensoredge@1.1.0/tensoredge.min.js"></script>
```

Use the same example without the import. The classic script provides global
`tf`. To work offline, serve the script from your own app. Use HTTPS or
localhost and a WebGPU-capable browser. Do not load another TensorFlow.js
runtime alongside this package. No model weights are included.

## Training

Keep asynchronous data loading outside the synchronous gradient callback.
Train FP32 variables or LoRA matrices on a frozen quantized base. Checkpoint
restoration requires matching keys, shapes and variable order. Use the
restored optimizer. Complex autodiff is unsupported. GPU pool limits do
not cap the memory of an entire browser tab.

This distribution targets browsers. It includes the TensorFlow.js 4.22.0
JavaScript packages with customized Core and WebGPU code. Full compatibility
with every upstream operation or device is not guaranteed. The upstream
version reported by tf.version.tfjs is distinct from the TensorEdge.js version.

[Source](https://github.com/NZM0/TensorEdge.js) · Apache-2.0 · See NOTICE and THIRD_PARTY.txt.

## Build from source

Use Node.js 22.12 or newer and npm. Run these commands in this checkout.

```sh
cd tensorgpu
npm ci --ignore-scripts --include=optional
npm ci --prefix editor --ignore-scripts
npm run release:prepare
python3 distribution/preview.py --serve
```

Open http://127.0.0.1:8182/ for the reference and the curve-fitting demo.
The build stages local files only. Do not publish the root or the development package.
See [changes](CHANGELOG-TensorEdge.md) and the [upstream project](https://github.com/tensorflow/tfjs).

## Inference KV storage in 1.1

```js
const cache = tf.webgpu.createKVCache({
    capacity: 32768,
    numHeads: 2,
    headDim: 64,
    dtype: "int8",
    pageSize: 256
});

try {
    cache.append(k, v);
    const y = tf.webgpu.cachedAttention(q, cache);
    try {
        console.log(cache.pageCount, cache.allocatedBytes, await y.data());
    } finally {
        y.dispose();
    }
} finally {
    cache.dispose();
}
```

Use dense FP32 inputs [tokens, heads, width]. Aligned caches fitting one binding
default to one allocation on first append. Oversized caches split automatically.
Page size is a token ceiling, bounded by device limits. Widths are padded
internally to four channels. The default score scale uses the logical width.
Half storage requires shader-f16 unless fallback is explicitly set to "float32".
Read cache.dtype for the actual format. allocatedBytes counts live cache storage
excluding temporary tensors and pooled buffers. capacityBytes includes padding.

For sliding layers only, set retentionWindow to the model's causal window.
Eviction preserves the entire latest append plus its required history. Chunk
prefill to bound peak memory. Logical length still advances to capacity.
Full attention layers must retain their history. Snapshotting INT8 requires
the full prefix and a single output binding. Paged reset releases all pages.
Fixed reset reuses its buffer. Neither guarantees physical GPU memory reclamation.

Call cache.truncate(commonLength) only after checking the matching token prefix,
model, adapters and positions for every layer. Evicted history cannot be restored.
Rebuild from tokens if a rewind needs missing rows. This is an inference API.
The training attention path and dense query/output tensors retain device limits.
