# TensorEdge.js changes

## 1.1.0

- Tile cached attention across visible keys and output columns. The former 1024-key and 512-channel ceilings no longer apply. Unaligned head dimensions use internal zero padding.
- Add lazy KV pages, sliding retention, prefix truncation, storage counters and explicit FP16 fallback. Device limits apply to individual pages and dense tensors.
- Retain the existing short-path arithmetic and memory policy defaults. Floating point reduction order can differ on the tiled path.

## 1.0.0

- Initial independent distribution under the npm name `tensoredge`, based on TensorFlow.js.
- Added WebGPU memory policies, paged row access, quantized weights, profiling and matrix multiplication tuning.
- Added RoPE, attention, inference KV caching, RMS normalization, GELU, LoRA, fake quantization and checkpoint support.
- Updated WebGPU kernels, gradient handling, asynchronous readback and buffer lifetime management.
- Corrected optimizer behavior including Adadelta, Momentum and centered RMSProp. Updated trajectories can differ from upstream.
- Includes an English and Japanese API reference and curve-fitting demo.

Device limits vary. Complex autodiff is unsupported. Train floating-point variables or adapters with frozen compressed weights. Do not assume bitwise agreement across devices.
