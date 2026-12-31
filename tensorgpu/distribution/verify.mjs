import assert from "node:assert/strict";
import {execFileSync} from "node:child_process";
import {readFileSync, writeFileSync, mkdirSync, readdirSync, statSync} from "node:fs";
import {join, resolve} from "node:path";
import {pathToFileURL} from "node:url";
import {createHash} from "node:crypto";
import {verifyOptimizers} from "../lab/optimizer-reference.mjs";

export const read = path => readFileSync(path, "utf8");
export const digest = path => createHash("sha256").update(readFileSync(path)).digest("hex");

export function files(root, prefix = "") {
    return readdirSync(join(root, prefix)).sort().flatMap(item => {
        const path = join(prefix, item);
        return statSync(join(root, path)).isDirectory() ? files(root, path) : [path];
    });
}

export async function checkPackage(pkg, target, sandbox, meta) {
    const npm = (cwd, ...args) => execFileSync("npm", [...args, "--offline", "--ignore-scripts",
        "--no-fund", "--no-audit", "--loglevel=error"], {cwd, encoding: "utf8"});
    const [tar] = JSON.parse(npm(pkg, "pack", "--json", "--pack-destination", target));
    const paths = files(pkg);
    assert.deepEqual(tar.files.map(item => item.path).sort(), [...paths].sort());
    const allowed = ["package.json", "LICENSE", "NOTICE", "THIRD_PARTY.txt", "README.md",
        "tensoredge.min.js", "tensoredge.mjs", "index.d.ts"];
    for (const file of paths) {
        assert(allowed.includes(file) || /^types\/.+\.d\.ts$/.test(file), file);
        const src = read(join(pkg, file));
        assert(!src.includes(resolve("..")) && !src.includes("/Users/"), file);
        assert(!src.includes("sourceMappingURL="), file);
    }
    const consumer = join(sandbox, "consumer");
    mkdirSync(consumer);
    writeFileSync(join(consumer, "package.json"), '{"name":"test-app","private":true,"type":"module"}');
    const archive = join(target, tar.filename);
    npm(consumer, "install", "--no-package-lock", archive);
    const installed = join(consumer, "node_modules", meta.name);
    for (const file of paths) assert.equal(digest(join(installed, file)), digest(join(pkg, file)), file);
    const source = 'import * as tf from "' + meta.name + '";\n';
    writeFileSync(join(consumer, "test.ts"), source + `
const x: tf.Tensor = tf.tensor([1, 2]);
const y = tf.webgpu.gelu(x);
const v = tf.variable(tf.scalar(1));
tf.train.adam().minimize(() => v.square() as tf.Scalar);
tf.saveCheckpoint({modelId: "sample", keys: ["v"], variables: [v], optimizer: tf.train.adam()});
const dims: number[] = y.shape;
// @ts-expect-error reject an invalid activation input
tf.webgpu.gelu("x");
`);
    execFileSync(process.execPath, [resolve("editor/node_modules/typescript/bin/tsc"), "--noEmit",
        "--strict", "--target", "es2022", "--module", "esnext", "--moduleResolution", "bundler",
        "test.ts"], {cwd: consumer, stdio: "inherit"});
    writeFileSync(join(consumer, "test.mjs"), source + "export {tf};");
    const {tf} = await import(pathToFileURL(join(consumer, "test.mjs")));
    const contract = JSON.parse(read("lab/api-contract.json"));
    for (const key of contract.root) assert(tf[key] != null, key);
    assert.deepEqual(Object.keys(tf.webgpu).sort(), contract.webgpu);
    assert.equal(tf.webgpu.TensorEdgeError.name, "TensorEdgeError");
    assert(await tf.setBackend("cpu"));
    await tf.ready();
    assert.deepEqual(Array.from(tf.tidy(() => tf.tensor([2, 3]).square().dataSync())), [4, 9]);
    const cases = await verifyOptimizers(tf);
    assert.equal(cases.length, 18);
    console.log("PASS packed npm archive, offline install, TypeScript strict, ESM exports and optimizers");
    return {filename: tar.filename, integrity: tar.integrity, bytes: tar.size,
        unpacked: tar.unpackedSize, fileCount: paths.length, sha256: digest(archive)};
}
