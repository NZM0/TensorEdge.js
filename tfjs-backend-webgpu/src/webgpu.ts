/**
 * @license
 * Copyright 2020 Google LLC. All Rights Reserved.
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

import * as webgpu_util from './webgpu_util';
export {WebGPUBackend} from './backend_webgpu';
export type {WebGPUProgram} from './webgpu_program';
export {webgpu_util};

// TensorEdge.js extension. Keep the original exports intact.
export * as webgpu from './precision';
export {openWeights, loadWeights, Weight, WeightModel} from './weights';
export {saveWeights} from './weight_save';
export {MemorySink, dataSource} from './weight_io';
export type {DataSource, DataSink} from './weight_io';
export {saveCheckpoint, restoreCheckpoint} from './checkpoint';
export type {CheckpointTarget, CheckpointOptions} from './checkpoint';

export type {LoadOptions, WeightInfo} from './weights';
export type {SaveOptions, SavedWeights} from './weight_save';
export type {Input as WeightInput, Files as WeightFiles} from './weight_io';
export type {FileFormat as WeightFileFormat, OpenOptions, Archive as WeightArchive} from './weight_formats';
