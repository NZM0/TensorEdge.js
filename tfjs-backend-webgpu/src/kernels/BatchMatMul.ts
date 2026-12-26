/**
 * @license
 * Copyright 2021 Google LLC. All Rights Reserved.
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 * =============================================================================
 */

import {BatchMatMul, BatchMatMulAttrs, BatchMatMulInputs, KernelConfig, KernelFunc} from '@tensorflow/tfjs-core';

import {WebGPUBackend} from '../backend_webgpu';
import {halfMatMulProgram} from '../half_program';
import {matMulPlan} from '../precision';
import {batchMatMulImpl} from './BatchMatMul_impl';

export function batchMatMul(args: {
  inputs: BatchMatMulInputs,
  attrs: BatchMatMulAttrs,
  backend: WebGPUBackend
}) {
  const {inputs, backend, attrs} = args;
  const {a, b} = inputs;
  const {transposeA, transposeB} = attrs;

  const storage = backend.tensorMap.get(b.dataId).storage;
  if (storage) {
    if (transposeA || !transposeB) {
      storage.fail('BatchMatMul', 'Use matMul(x, w, false, true).', {transposeA, transposeB});
    }
    return backend.runStorage(b, a, false, matMulPlan(storage.dtype).accumulator === 'f32');
  }

  if (a.dtype === 'float16' || b.dtype === 'float16') {
    const plan = matMulPlan('float16');
    return backend.runHalfProgram(halfMatMulProgram(
        a, b, transposeA, transposeB, plan.accumulator));
  }
  return batchMatMulImpl({a, b, transposeA, transposeB, backend});
}

export const batchMatMulConfig: KernelConfig = {
  kernelName: BatchMatMul,
  backendName: 'webgpu',
  kernelFunc: batchMatMul as unknown as KernelFunc,
};
