const tf = globalThis.tf;
const el = id => document.getElementById(id);
const inputs = Array.from({length: 65}, (_, i) => i / 32 - 1);
const goals = inputs.map(x => 0.63 * Math.sin(Math.PI * x) - 0.27 * Math.cos(2 * Math.PI * x));
const delay = () => new Promise(resolve => setTimeout(resolve, 30));
let model, running = false, stopped = false, busy = false;

function create() {
    const tensors = tf.tidy(() => {
        const x = tf.tensor2d(inputs.map(x => [
            1, x, x * x, Math.sin(Math.PI * x), Math.cos(Math.PI * x),
            Math.sin(2 * Math.PI * x), Math.cos(2 * Math.PI * x), x ** 3
        ]));
        const target = tf.tensor2d(goals, [65, 1]);
        const w = tf.webgpu.quantize(tf.tensor2d([[0, -0.3, 0.1, 0, 0, 0, 0, 0.1]]),
            {format: "int4-signed", groupSize: 8});
        const a = tf.variable(tf.tensor2d(Array.from({length: 16}, (_, i) => Math.sin(i + 1) / 8), [2, 8]));
        const b = tf.variable(tf.zeros([1, 2]));
        return {x, target, w, a, b};
    });
    const {x, target, w, a, b} = tensors;
    return {
        state: {modelId: "curve-int4-v1", keys: ["a", "b"], variables: [a, b]},
        optimizer: tf.train.adam(0.035),
        predict: () => tf.webgpu.loraLinear(x, w, {a, b}),
        train() {
            this.optimizer.minimize(() => this.predict().sub(target).square().mean(), false, [a, b]);
        },
        dispose() {
            this.optimizer.dispose();
            tf.dispose(tensors);
        }
    };
}

function plot(id, values) {
    const points = values.map((y, i) => [12 + i * 776 / 64, 148 - y * 118].join(","));
    el(id).setAttribute("points", points.join(" "));
}

async function render() {
    const prediction = tf.tidy(() => model.predict());
    try {
        const values = Array.from(await prediction.data());
        const mse = values.reduce((s, v, i) => s + (v - goals[i]) ** 2, 0) / goals.length;
        if (!Number.isFinite(mse)) throw Error("Values diverged. Reset the demo.");
        plot("curve", values);
        el("loss").textContent = mse.toPrecision(4);
        el("step").textContent = model.optimizer.iterations;
    } finally {
        prediction.dispose();
    }
}

function lock() {
    el("run").disabled = !model || (busy && !running);
    el("run").textContent = running ? "Ⅱ Pause" : "▶ Train";
    for (const id of ["reset", "save", "load"]) el(id).disabled = !model || busy;
    el("save").disabled ||= !model?.optimizer.iterations;
}

async function perform(fn) {
    if (busy) return;
    busy = true;
    lock();
    try {
        el("status").textContent = await fn();
    } catch (error) {
        el("status").textContent = "Could not complete the operation. " + error.message;
    } finally {
        running = false;
        busy = false;
        lock();
    }
}

el("run").onclick = () => {
    if (running) {
        stopped = true;
        return;
    }
    perform(async () => {
        running = true;
        stopped = false;
        lock();
        el("status").textContent = "Training…";
        for (let i = 0; i < 80 && !stopped; i++) {
            model.train();
            await render();
            await delay();
        }
        return stopped ? "Paused." : "80 steps complete. Save or continue training.";
    });
};
el("reset").onclick = () => perform(async () => {
    const old = model;
    model = create();
    old.dispose();
    await render();
    return "Reset to initial state.";
});
el("save").onclick = () => perform(async () => {
    const blob = await tf.saveCheckpoint({...model.state, optimizer: model.optimizer});
    const link = document.createElement("a");
    link.href = URL.createObjectURL(blob);
    link.download = "curve-" + model.optimizer.iterations + ".tec";
    link.click();
    setTimeout(() => URL.revokeObjectURL(link.href), 30000);
    return "Checkpoint ready.";
});
el("load").onclick = () => el("file").click();
el("file").onchange = () => perform(async () => {
    const file = el("file").files[0];
    el("file").value = "";
    if (!file || file.size > 65536) throw Error("Select a checkpoint saved by this demo.");
    const candidate = create();
    try {
        const restored = await tf.restoreCheckpoint(file, candidate.state);
        candidate.optimizer.dispose();
        candidate.optimizer = restored.optimizer;
        if (candidate.optimizer.getClassName() !== "Adam") throw Error("Adam state required.");
    } catch (error) {
        candidate.dispose();
        throw error;
    }
    model.dispose();
    model = candidate;
    await render();
    return "Training state restored.";
});

plot("target", goals);
perform(async () => {
    if (!navigator.gpu || !await tf.setBackend("webgpu")) {
        throw Error("Use HTTPS or localhost in a WebGPU browser.");
    }
    await tf.ready();
    tf.env().set("WEBGPU_CPU_FORWARD", false);
    model = create();
    await render();
    return "Ready. Press Train to start.";
});
