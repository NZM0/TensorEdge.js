/**
 * @license
 * Copyright 2018 Google LLC. All Rights Reserved.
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

import * as tf from '../index';
import {ALL_ENVS, describeWithFlags} from '../jasmine_util';
import {expectArraysClose} from '../test_util';

describeWithFlags('AdadeltaOptimizer', ALL_ENVS, () => {
  it('basic', async () => {
    const initialTensors = tf.memory().numTensors;
    const learningRate = .1;
    const rho = .95;
    const optimizer = tf.train.adadelta(learningRate, rho, 0.01);

    const x = tf.tidy(() => tf.tensor1d([1, 2]).variable());

    const f: () => tf.Scalar = () => x.square().sum();

    let numTensors = tf.memory().numTensors;

    let cost = optimizer.minimize(f, /* returnCost */ true);

    // Cost & 2 accumulators should be the only additional arrays.
    expect(tf.memory().numTensors).toBe(numTensors + 3);

    // Algorithm 1, epsilon = 0.01. First gradients [2, 4] give G1 = [0.2, 0.8].
    // Multiply each gradient by sqrt(epsilon / (G1 + epsilon)) before scaling.
    expectArraysClose(await x.data(), [0.95635642, 1.95555556]);

    cost.dispose();
    numTensors = tf.memory().numTensors;

    cost = optimizer.minimize(f, /* returnCost */ false);

    // The second update uses U1 in the numerator and G2 in the denominator.
    expectArraysClose(await x.data(), [0.91316714, 1.91104745]);

    // There should be no new additional Tensors.
    expect(tf.memory().numTensors).toBe(numTensors);

    expect(cost).toBe(null);

    x.dispose();
    optimizer.dispose();

    expect(tf.memory().numTensors).toBe(initialTensors);
  });

  it('Save, load weights and continue training', async () => {
    const learningRate = .1;
    const rho = .95;
    const optimizer1 = tf.train.adadelta(learningRate, rho, 0.01);

    const x = tf.tidy(() => tf.tensor1d([1, 2]).variable());
    const f: () => tf.Scalar = () => x.square().sum();

    let cost = optimizer1.minimize(f, /* returnCost */ true);
    expectArraysClose(await cost.data(), 5);
    expectArraysClose(await x.data(), [0.95635642, 1.95555556]);

    cost.dispose();
    const weights = await optimizer1.getWeights();
    expect(weights.length).toEqual(3);
    expect(weights[0].name).toEqual('iter');
    expectArraysClose(await weights[1].tensor.data(), [0.2, 0.8]);
    expectArraysClose(await weights[2].tensor.data(), [0.00952381, 0.00987654]);

    const optimizer2 = tf.train.adadelta(learningRate, rho, 0.01);
    await optimizer2.setWeights(weights);

    cost = optimizer2.minimize(f, /* returnCost */ true);
    expectArraysClose(await cost.data(), 4.73881514);
    expectArraysClose(await x.data(), [0.91316714, 1.91104745]);
    expect(optimizer2.iterations).toEqual(2);
    cost.dispose();
    weights[0].tensor.dispose();
    optimizer1.dispose();
    optimizer2.dispose();
    x.dispose();
  });

  it('serialization round-trip', () => {
    const originalOpt = tf.train.adadelta(0.1, 0.2, 2e-8);
    const reserialized = tf.AdadeltaOptimizer.fromConfig(
        tf.AdadeltaOptimizer, originalOpt.getConfig());
    expect(reserialized.getConfig()).toEqual(originalOpt.getConfig());
  });
});
