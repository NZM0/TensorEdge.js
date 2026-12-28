# TensorEdge.js — Phase 9.6.1

Development snapshot on `develop`. APIs may change.

## FP32 training on WebGPU

The WebGPU backend registers RMSNorm and tanh-approximate GELU with the
TensorFlow.js gradient tape. Both take nonempty FP32 inputs of rank 1–4.
RMSNorm normalizes the last dimension and accepts an optional trainable
scale vector of that width. Default epsilon is 1e-6. The dispatch limits
are 65,535 rows for RMSNorm and 65,535 × 128 elements for GELU.

With the TensorEdge WebGPU extensions loaded as `tf.webgpu`:

```js
await tf.setBackend("webgpu");
await tf.ready();

const x = tf.tensor2d([[1, 2, 3], [2, -1, 1]]);
const weight = tf.tidy(() => tf.variable(tf.ones([3])));
const optimizer = tf.train.sgd(0.1);

try {
    const loss = optimizer.minimize(() => {
        const h = tf.webgpu.rmsNorm(x, {weight, backward: "fused"});
        return tf.webgpu.gelu(h, {backward: "fused"}).square().mean();
    }, true, [weight]);

    try {
        console.log(await loss.data());
    } finally {
        loss.dispose();
    }
} finally {
    optimizer.dispose();
    tf.dispose([x, weight]);
}
```

The default `backward: "ops"` composes basic operations. The optional
`"fused"` path computes first-order input gradients in dedicated WGSL.
The scale gradient still uses a reduction. An enclosing tape selects basic
operations for higher derivatives. This example trains a floating-point
scale vector. Quantized weight training is outside this snapshot.

## Execution policies

- Inspect backend settings with `tf.webgpu.getOptimizationPolicy()` and
  `tf.webgpu.getMemoryPolicy()`. Avoid changing shared settings during concurrent work.
- `tf.webgpu.setOptimizationPolicy({quantizedMatMul: "auto"})` opts into
  shape-based selection for supported resident quantized projections.
  Inspect the last choice with `tf.webgpu.getLastQuantizedMatMul()`.
- The default idle GPU buffer budget is 64 MiB. Set `maxPoolBytes` with
  `tf.webgpu.setMemoryPolicy()` to change it. Zero disables retention.
  This budget does not bound live tensors or total process memory.

## Maintenance notes

- `tfjs-core/src/engine.ts` covers tape ownership, saved tensors on errors
  and replacement of saved tensors in custom gradients. Regression checks
  should include nested differentiation, failure before tape registration,
  failed backward calls and training immediately after a failure.
- `tfjs-backend-webgpu/src/edge_nn.ts` contains the new kernels and gradients.
  Compare input and scale gradients with finite differences and include a residual path.
- `buffer_manager.ts`, `backend_webgpu.ts` and `storage.ts` handle reuse,
  uploads and memory policy. Check idle and live allocation separately.
- `precision.ts`, `storage_program.ts` and `webgpu_program.ts` cover policy,
  dispatch and shader selection. Check both supported and fallback shapes.
