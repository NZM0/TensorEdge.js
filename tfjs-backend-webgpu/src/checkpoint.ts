/** TensorEdge training checkpoint v1. Save at a completed step, outside a tape. */
import {
    AdadeltaOptimizer, AdagradOptimizer, AdamaxOptimizer, RMSPropOptimizer,
    AdamOptimizer, engine, MomentumOptimizer, Optimizer, scalar, SGDOptimizer,
    tensor, Tensor, Variable
} from '@tensorflow/tfjs-core';

export interface CheckpointTarget {
    /** Stable identifier including architecture and any frozen base revision. */
    modelId: string;
    /** Same order as the explicit varList passed to minimize. */
    variables: Variable[];
    /** Stable keys when runtime names are generated. Defaults to Variable.name. */
    keys?: string[];
}

export interface CheckpointOptions extends CheckpointTarget {
    optimizer: Optimizer;
    /** User-owned data position, RNG state, etc. JSON data only. */
    metadata?: unknown;
}

const signature = 0x31434554; // TEC1, little endian
const maxHeader = 4 * 1024 * 1024;
const digestSize = 32;

function check(ok: unknown, reason: string): asserts ok {
    if (!ok) throw Error('Checkpoint: ' + reason);
}

function describe(target: CheckpointTarget) {
    check(!engine().state.gradientDepth, 'use outside gradient recording');
    check(new Uint8Array(new Uint32Array([1]).buffer)[0] === 1, 'little endian required');
    check(typeof target.modelId === 'string' && target.modelId.length, 'modelId required');
    const vars = target.variables;
    check(Array.isArray(vars) && vars.length && new Set(vars).size === vars.length,
          'expected unique variables');
    const keys = target.keys ?? vars.map(v => v.name);
    check(Array.isArray(keys) && keys.length === vars.length &&
          new Set(keys).size === keys.length, 'invalid keys');
    return vars.map((v, i) => {
        check(v instanceof Variable && v.trainable && !v.isDisposed &&
              v.dtype === 'float32' && engine().registeredVariables[v.name] === v,
              'expected live trainable FP32 variables');
        check(typeof keys[i] === 'string' && keys[i].length, 'invalid key');
        return [keys[i], v.shape];
    });
}

function layout(kind: string, config: any, step: number, powers: unknown) {
    check(Number.isInteger(step) && step >= 0 && step <= 0x7fffffff, 'invalid step');
    check(config && Number.isFinite(config.learningRate), 'invalid learning rate');
    if (kind === 'Adam') {
        check([config.beta1, config.beta2].every(x => Number.isFinite(x) && x >= 0 && x < 1) &&
              Number.isFinite(config.epsilon) && config.epsilon > 0 &&
              Array.isArray(powers) && powers.length === 2 &&
              powers.every(x => Number.isFinite(x) && x >= 0 && x < 1), 'invalid Adam state');
        return step ? ['m', 'v'] : [];
    }
    check(powers === null, 'unexpected bias correction');
    const unit = (x: number) => Number.isFinite(x) && x >= 0 && x < 1;
    const positive = (x: number) => Number.isFinite(x) && x > 0;
    if (kind === 'Adamax') {
        check(unit(config.beta1) && unit(config.beta2) && positive(config.epsilon) &&
              Number.isFinite(config.decay) && config.decay >= 0, 'invalid Adamax state');
        return step ? ['m', 'v'] : [];
    }
    if (kind === 'Adagrad') {
        check(Number.isFinite(config.initialAccumulatorValue) &&
              config.initialAccumulatorValue >= 0, 'invalid Adagrad state');
        return step ? ['accumulator'] : [];
    }
    if (kind === 'Adadelta') {
        check(unit(config.rho) && positive(config.epsilon), 'invalid Adadelta state');
        return step ? ['accum_grad', 'accum_var'] : [];
    }
    if (kind === 'RMSProp') {
        check(unit(config.decay) && Number.isFinite(config.momentum) &&
              positive(config.epsilon) && typeof config.centered === 'boolean', 'invalid RMSProp state');
        if (!step) return [];
        return config.centered ? ['rms', 'momentum', 'mg'] : ['rms', 'momentum'];
    }
    if (kind === 'Momentum') {
        check(Number.isFinite(config.momentum) && typeof config.useNesterov === 'boolean',
              'invalid Momentum state');
        return step ? ['momentum'] : [];
    }
    check(kind === 'SGD', 'unsupported optimizer');
    return [];
}

function metadataJSON(value: unknown): string {
    return JSON.stringify(value, function(key, v) {
        const raw = this[key];
        check(raw === null || typeof raw === 'boolean' || typeof raw === 'string' ||
              (typeof raw === 'number' && Number.isFinite(raw)) || Array.isArray(raw) ||
              (typeof raw === 'object' && Object.getPrototypeOf(raw) === Object.prototype),
              'expected plain JSON metadata');
        return v;
    });
}

async function digest(data: Uint8Array) {
    return new Uint8Array(await globalThis.crypto.subtle.digest('SHA-256', data));
}

/** Returns an independent binary snapshot. Pause training until the promise resolves. */
export async function saveCheckpoint(options: CheckpointOptions): Promise<Blob> {
    const spec = describe(options);
    const vars = options.variables.slice();
    const ids = vars.map(v => v.dataId);
    const opt = options.optimizer;
    check([AdamOptimizer, SGDOptimizer, MomentumOptimizer, AdamaxOptimizer, AdagradOptimizer,
           AdadeltaOptimizer, RMSPropOptimizer].some(c => opt.constructor === c),
          'unsupported optimizer');
    const kind = opt.getClassName();
    const config = opt.getConfig();
    const step = opt.iterations;
    const metadata = metadataJSON(options.metadata === undefined ? null : options.metadata);
    const modelId = options.modelId;
    const powers = kind === 'Adam' ? await (opt as AdamOptimizer).getCheckpointPowers() : null;
    const slots = layout(kind, config, step, powers);
    const header = new TextEncoder().encode(JSON.stringify({
        modelId, spec, kind, config, step, powers, metadata: JSON.parse(metadata)
    }));
    check(header.length <= maxHeader, 'header too large');
    const state = await opt.getWeights();
    try {
        const extras = kind === 'Adamax' ? 2 : 0;
        check(state.length === 1 + extras + slots.length * vars.length && state[0].name === 'iter',
              'incomplete optimizer state');
        const list: Tensor[] = vars.slice();
        if (extras) list.push(state[1].tensor, state[2].tensor);
        for (const suffix of slots) {
            for (const v of vars) {
                const item = state[1 + list.length - vars.length];
                check(item.name === v.name + '/' + suffix && item.tensor.dtype === 'float32' &&
                      String(item.tensor.shape) === String(v.shape), 'optimizer order or shape mismatch');
                list.push(item.tensor);
            }
        }
        const start = 8 + Math.ceil(header.length / 4) * 4;
        const size = start + list.reduce((sum, v) => sum + v.size * 4, 0);
        const data = new Uint8Array(size);
        const view = new DataView(data.buffer);
        view.setUint32(0, signature, true);
        view.setUint32(4, header.length, true);
        data.set(header, 8);
        let offset = start;
        for (let i = 0; i < list.length; i += 16) {
            const group = await Promise.all(list.slice(i, i + 16).map(t => t.data()));
            for (const values of group) {
                check(values instanceof Float32Array && values.every(Number.isFinite),
                      'nonfinite or invalid data');
                data.set(new Uint8Array(values.buffer, values.byteOffset, values.byteLength), offset);
                offset += values.byteLength;
            }
        }
        check(opt.iterations === step && vars.every((v, i) => !v.isDisposed && ids[i] === v.dataId),
              'training changed during save');
        return new Blob([data, await digest(data)], {type: 'application/octet-stream'});
    } finally {
        // Slot variables belong to the running optimizer, not to this snapshot.
        state[0].tensor.dispose();
    }
}

/** Restore into a matching graph and return a newly owned optimizer. */
export async function restoreCheckpoint(file: Blob, target: CheckpointTarget) {
    const spec = describe(target);
    const vars = target.variables.slice();
    const ids = vars.map(v => v.dataId);
    const bytes = vars.reduce((n, v) => n + v.size * 4, 0);
    check(file.size >= 8 + digestSize && file.size <= 8 + maxHeader + bytes * 3 + bytes + 8 + digestSize,
          'invalid file length');
    const buffer = await file.arrayBuffer();
    const size = buffer.byteLength - digestSize;
    const view = new DataView(buffer);
    check(view.getUint32(0, true) === signature, 'unknown format');
    const hash = await digest(new Uint8Array(buffer, 0, size));
    check(hash.every((b, i) => b === view.getUint8(size + i)), 'checksum mismatch');
    const n = view.getUint32(4, true);
    check(n <= maxHeader && n <= size - 8, 'bad header');
    const data = JSON.parse(new TextDecoder('utf-8', {fatal: true}).decode(new Uint8Array(buffer, 8, n)));
    check(target.modelId === data.modelId && JSON.stringify(spec) === JSON.stringify(data.spec),
          'model, keys, shape or order mismatch');
    const {kind, config: c, step, powers} = data;
    const slots = layout(kind, c, step, powers);
    let offset = 8 + Math.ceil(n / 4) * 4;
    check(size === offset + bytes * (slots.length + 1) + (kind === 'Adamax' ? 8 : 0), 'payload length mismatch');
    check(new Float32Array(buffer, offset, (size - offset) / 4).every(Number.isFinite),
          'nonfinite weights');
    const optimizer: Optimizer = kind === 'Adagrad' ?
        new AdagradOptimizer(c.learningRate, c.initialAccumulatorValue) :
        kind === 'Adadelta' ? new AdadeltaOptimizer(c.learningRate, c.rho, c.epsilon) :
        kind === 'RMSProp' ? new RMSPropOptimizer(c.learningRate, c.decay, c.momentum, c.epsilon, c.centered) :
        kind === 'Adamax' ? new AdamaxOptimizer(c.learningRate, c.beta1, c.beta2, c.epsilon, c.decay) :
        kind === 'Adam' ?
        new AdamOptimizer(c.learningRate, c.beta1, c.beta2, c.epsilon) :
        kind === 'Momentum' ? new MomentumOptimizer(c.learningRate, c.momentum, c.useNesterov) :
        new SGDOptimizer(c.learningRate);
    const owned: Tensor[] = [];
    function read(v: {size: number, shape: number[]}) {
        const result = tensor(new Float32Array(buffer, offset, v.size).slice(), v.shape, 'float32');
        offset += v.size * 4;
        owned.push(result);
        return result;
    }
    try {
        const weights = vars.map(read);
        const iter = scalar(step, 'int32');
        owned.push(iter);
        const state: Array<{name: string, tensor: Tensor}> = [{name: 'iter', tensor: iter}];
        if (kind === 'Adamax') {
            for (const name of ['accBeta1', 'iteration']) {
                state.push({name, tensor: read({size: 1, shape: []})});
            }
        }
        for (const suffix of slots) {
            for (const v of vars) state.push({name: v.name + '/' + suffix, tensor: read(v)});
        }
        await optimizer.setWeights(state);
        if (kind === 'Adam') (optimizer as AdamOptimizer).setCheckpointPowers(powers);
        check(!engine().state.gradientDepth && vars.every((v, i) => !v.isDisposed && ids[i] === v.dataId),
              'target changed during restore');
        const previous = vars.map(v => {
            const old = v.clone();
            owned.push(old);
            return old;
        });
        let i = 0;
        try {
            for (; i < vars.length; i++) vars[i].assign(weights[i]);
        } catch (e) {
            while (i > 0) {
                i--;
                vars[i].assign(previous[i]);
            }
            throw e;
        }
        return {optimizer, step: optimizer.iterations, metadata: data.metadata as unknown};
    } catch (e) {
        optimizer.dispose();
        throw e;
    } finally {
        owned.forEach(t => t.dispose());
    }
}
