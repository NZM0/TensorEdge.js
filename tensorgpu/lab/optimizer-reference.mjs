// Scalar reference in JS double precision. No TF ops in the expected values.
const gradients = [2, -0.5, 3, -1, 0.25, -4, 1.5, 0.125];
const names = ["sgd", "momentum", "nesterov", "adagrad", "adadelta",
    "rmsprop", "centered", "adam", "adamax"];

function makeOptimizer(train, name, p) {
    const {lr, rho, mu, eps, start, decay} = p;
    switch (name) {
        case "sgd": return train.sgd(lr);
        case "momentum":
        case "nesterov": return train.momentum(lr, mu, name === "nesterov");
        case "adagrad": return train.adagrad(lr, start);
        case "adadelta": return train.adadelta(lr, rho, eps);
        case "rmsprop":
        case "centered": return train.rmsprop(lr, rho, mu, eps, name === "centered");
        case "adam": return train.adam(lr, mu, rho, eps);
        case "adamax": return train.adamax(lr, mu, rho, eps, decay);
    }
}

function reference(name, p) {
    const {lr, rho, mu, eps, decay} = p;
    let x = 1;
    let m = 0;
    let v = name === "adagrad" ? p.start : 0;
    let u = 0;
    return (g, t) => {
        const avg = (a, b) => rho * a + (1 - rho) * b;
        switch (name) {
            case "sgd":
                x -= lr * g;
                break;
            case "momentum":
            case "nesterov":
                m = mu * m + g;
                x -= lr * (name === "nesterov" ? g + mu * m : m);
                break;
            case "adagrad":
                v += g * g;
                x -= lr * g / Math.sqrt(v + p.backendEpsilon);
                break;
            case "adadelta": {
                v = avg(v, g * g);
                const h = g * Math.sqrt((u + eps) / (v + eps));
                u = avg(u, h * h);
                x -= lr * h;
                break;
            }
            case "rmsprop":
            case "centered":
                v = avg(v, g * g);
                if (name === "centered") m = avg(m, g);
                u = mu * u + lr * g / Math.sqrt(v - m * m + eps);
                x -= u;
                break;
            case "adam":
            case "adamax": {
                m = mu * m + (1 - mu) * g;
                const corrected = m / (1 - mu ** t);
                if (name === "adam") {
                    v = avg(v, g * g);
                    x -= lr * corrected / (Math.sqrt(v / (1 - rho ** t)) + eps);
                } else {
                    v = Math.max(rho * v, Math.abs(g));
                    x -= lr * corrected / ((1 + (t - 1) * decay) * (v + eps));
                }
                break;
            }
        }
        return {x, v, u};
    };
}

async function run(tf, name, p) {
    const expected = reference(name, p);
    const w = tf.tidy(() => tf.variable(tf.scalar(1)));
    const optimizer = makeOptimizer(tf.train, name, p);
    let maxError = 0;
    function compare(actual, target, label) {
        const error = Math.abs(actual - target);
        if (!(error <= 0.000005 * Math.max(1, Math.abs(target)))) {
            throw Error(name + " " + label + " expected " + target + " got " + actual);
        }
        maxError = Math.max(maxError, error);
    }
    try {
        for (let step = 1; step <= 32; step++) {
            const g = gradients[(step - 1) % gradients.length];
            const ref = expected(g, step);
            tf.tidy(() => optimizer.applyGradients({[w.name]: tf.scalar(g)}));
            compare((await w.data())[0], ref.x, "step " + step);
            if (name === "adadelta" && [1, 2, 32].includes(step)) {
                const [iteration, grad, update] = await optimizer.getWeights();
                try {
                    compare((await grad.tensor.data())[0], ref.v, "G" + step);
                    compare((await update.tensor.data())[0], ref.u, "U" + step);
                } finally {
                    iteration.tensor.dispose();
                }
            }
        }
        if (optimizer.iterations !== 32) throw Error(name + " iterations");
        return {name, ...p, steps: optimizer.iterations, maxError};
    } finally {
        optimizer.dispose();
        w.dispose();
    }
}

export async function verifyOptimizers(tf) {
    const results = [];
    const before = tf.memory();
    for (const config of [
        {lr: 0.01, rho: 0.95, mu: 0.9, eps: 1e-6, start: 0.1, decay: 0},
        {lr: 0.04, rho: 0.72, mu: 0.4, eps: 0.01, start: 0.7, decay: 0.03}
    ]) {
        for (const name of names) {
            results.push(await run(tf, name, {...config, backendEpsilon: tf.backend().epsilon()}));
        }
    }
    const after = tf.memory();
    for (const key of ["numTensors", "numDataBuffers", "numBytes"]) {
        if (after[key] !== before[key]) throw Error("Optimizer leak " + key + " " + (after[key] - before[key]));
    }
    return results;
}
