import {verifyOptimizers} from "../lab/optimizer-reference.mjs";
import assert from "node:assert/strict";
import {execFileSync} from "node:child_process";
import {existsSync, mkdtempSync, readFileSync, rmSync, writeFileSync} from "node:fs";
import {createRequire} from "node:module";
import {tmpdir} from "node:os";
import {join} from "node:path";
import {fileURLToPath} from "node:url";
import vm from "node:vm";

process.chdir(fileURLToPath(new URL("..", import.meta.url)));
const read = path => readFileSync(path, "utf8");
const run = (...args) => execFileSync(process.execPath, args, {stdio: "inherit"});
const compiler = "editor/node_modules/typescript/bin/tsc";
if (!existsSync(compiler)) {
    throw Error("Install the local compiler with npm ci --prefix editor --ignore-scripts");
}
run("tests/buffer-lifecycle.mjs");
run("dev.mjs", "--build");
const contract = JSON.parse(read("lab/api-contract.json"));
globalThis.require = createRequire(import.meta.url);
vm.runInThisContext(read("dist/tf.js"));
const core = new Set(Object.keys(globalThis.tf));
vm.runInThisContext(read("dist/backend.js"));
const backend = globalThis.TensorEdgeWebGPU;
assert.deepEqual(Object.keys(backend).sort(), contract.root);
assert.deepEqual(Object.keys(backend.webgpu).sort(), contract.webgpu);
for (const key of contract.root) {
    assert(!core.has(key), "Core collision " + key);
    assert(backend[key] != null && globalThis.tf[key] === backend[key], key);
}
for (const key of contract.webgpu) {
    assert.equal(typeof backend.webgpu[key], "function", key);
}
assert.equal(backend.webgpu.TensorEdgeError.name, "TensorEdgeError");
assert(!("TensorGPUError" in backend.webgpu));
assert.doesNotMatch(read("dist/backend.js"), /TensorGPUError|TensorGPUWebGPU|\bTG_[A-Z_]+/);
console.log("PASS exports", contract.root.length, contract.webgpu.length);

const dir = mkdtempSync(join(tmpdir(), "te-api-"));
try {
    run(compiler, "-p", "../tfjs-backend-webgpu/src", "--noEmit", "false",
        "--declaration", "--emitDeclarationOnly", "--outDir", dir);
    writeFileSync(join(dir, "consumer.ts"), `
import type {Tensor} from "@tensorflow/tfjs-core";
import {webgpu, saveWeights, MemorySink, DataSink, WeightModel, SavedWeights,
    WeightInfo, LoadOptions, SaveOptions, WeightInput, WeightFiles,
    WeightFileFormat, OpenOptions, WeightArchive} from "./tfjs-backend-webgpu/src/index";

async function check(t: Tensor, sink: DataSink, model: WeightModel) {
    const policy: webgpu.OptimizationPolicy = webgpu.getOptimizationPolicy();
    webgpu.setOptimizationPolicy(policy);
    const saved: SavedWeights = await saveWeights({t}, sink);
    saved.data?.size;
    // @ts-expect-error external sinks need not provide a Blob
    (await saveWeights({t}, sink)).data.size;
    (await saveWeights({t})).data.size;
    (await saveWeights({t}, new MemorySink())).data.size;
    // @ts-expect-error embedded metadata needs no standalone manifest
    const manifest: object = saved.manifest;
    const info: WeightInfo = model.info("t");
    info.groupSize?.toFixed();
    // @ts-expect-error floating weights do not specify a group size
    model.info("t").groupSize.toFixed();
    const meta = webgpu.storageInfo(t);
    if (meta.layout !== "standard") {
        const managed: webgpu.ManagedStorageInfo = meta;
        // @ts-expect-error quantization is optional
        managed.packedBytes.toFixed();
    }
    // @ts-expect-error no selection before the first projection
    const last: object = webgpu.getLastQuantizedMatMul();
    const error: Error = new webgpu.TensorEdgeError("TE_TEST", "test", "message");
    // @ts-expect-error retired before 1.0
    webgpu.TensorGPUError;
}
`);
    writeFileSync(join(dir, "tsconfig.json"), JSON.stringify({
        compilerOptions: {
            strict: true, skipLibCheck: true, noEmit: true, target: "ES2020",
            module: "ESNext", moduleResolution: "bundler", types: [],
            paths: {"@tensorflow/tfjs-core": ["./tfjs-core/src/index.d.ts"]}
        },
        files: ["consumer.ts"]
    }));
    run(compiler, "-p", dir);
    console.log("PASS declarations and strict consumer");
} finally {
    rmSync(dir, {recursive: true, force: true});
}

assert(await globalThis.tf.setBackend("cpu"));
await globalThis.tf.ready();
const report = await verifyOptimizers(globalThis.tf);
console.log("PASS optimizer equations", report.length, "cases", Math.max(...report.map(c => c.maxError)));
