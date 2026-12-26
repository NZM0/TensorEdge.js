# TensorEdge.js

TensorEdge.js is an experimental fork of [TensorFlow.js](https://github.com/tensorflow/tfjs) for running neural networks on memory-constrained devices with WebGPU. It keeps the familiar TensorFlow.js tensor API and adds control over how model weights are stored, loaded and used in computation.

The long-term goal is local inference and training on phones. The current focus is transformer inference in the browser.

**Development happens on [`develop`](https://github.com/NZM0/TensorEdge.js/tree/develop).** This is a source preview. The published TensorFlow.js packages do not include these extensions.

## What changes for model authors?

| Need | TensorEdge.js support |
| --- | --- |
| Reduce weight memory | Store weights in FP16 or quantize them to INT8 or INT4. Specify the encoding when loading packed data. |
| Keep sensitive calculations in FP32 | Use the WebGPU precision policy for supported kernels. For example, cast large activations to FP32 before squaring them in RMSNorm. |
| Work with large files | Read weights in chunks, prepare selected rows and share a cache budget across weights. |
| Save weights | Use a data sink to write supported combinations of format and dtype. |

A tensor's logical dtype and a weight's storage format are separate choices. A packed INT4 weight can participate in a floating-point calculation without introducing an INT4 activation dtype.

## Try the precision policy

Check out the development branch.

```sh
git clone --branch develop https://github.com/NZM0/TensorEdge.js.git
cd TensorEdge.js
```

For a browser build, resolve both imports below to the local packages in this checkout. The backend and application must use the same instance of TensorFlow.js Core. See the [upstream build notes](DEVELOPMENT.md) for the repository layout and build tools.

```js
import * as tf from '@tensorflow/tfjs-core';
import {webgpu} from '@tensorflow/tfjs-backend-webgpu';

if (!await tf.setBackend('webgpu')) {
    throw new Error('WebGPU initialization failed');
}
await tf.ready();

webgpu.setPrecision({auto: true});
console.log(webgpu.getPrecision());
```

The policy applies to subsequent supported operations. Existing tensors keep their dtype. Ordinary tensor operations return tensors synchronously. Await file-backed weight preparation and CPU reads such as `tensor.data()` when their results are needed.

## Explore the implementation

- [WebGPU exports](tfjs-backend-webgpu/src/webgpu.ts) and [precision settings](tfjs-backend-webgpu/src/precision.ts)
- [Storage](tfjs-backend-webgpu/src/storage.ts) and [quantization](tfjs-backend-webgpu/src/quantization.ts)
- [Weight loading](tfjs-backend-webgpu/src/weights.ts), [caching](tfjs-backend-webgpu/src/weight_cache.ts) and [saving](tfjs-backend-webgpu/src/weight_save.ts)
- [TensorFlow.js API reference](https://js.tensorflow.org/api/latest/) for the shared API

## Validation and limits

Development tests on a Mac browser have run SmolLM2 135M Instruct and Gemma 4 inference. In one Gemma 4 check using a packed INT8 output head, the reference implementation, full-input run and split-input run predicted the same next token for a fixed 16-token input. This checks one prediction. Longer sequences, other devices and training workloads require separate validation.

The model weights and local test applications are outside this repository. WebGPU extensions have limited operator coverage. Check device capabilities and measure memory use on the target device before deployment. End-to-end training on iPhone remains a development goal.

## Credits and license

TensorEdge.js is an independent fork maintained by [NZM0](https://github.com/NZM0). It builds on the work of the TensorFlow.js authors and contributors. The original project is available at [tensorflow/tfjs](https://github.com/tensorflow/tfjs).

[Apache License 2.0](LICENSE)
