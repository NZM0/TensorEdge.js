import {execFileSync} from "node:child_process";
import {cpSync, mkdirSync, mkdtempSync, rmSync, writeFileSync, copyFileSync, existsSync} from "node:fs";
import {join, resolve} from "node:path";
import {tmpdir} from "node:os";
import {fileURLToPath} from "node:url";
import assert from "node:assert/strict";
import {bundle} from "./bundle.mjs";
import {declarations} from "./types.mjs";
import {read, digest, files, checkPackage} from "./verify.mjs";

process.chdir(fileURLToPath(new URL("..", import.meta.url)));
if (!process.getBuiltinModule) throw Error("Use Node 22.12 or newer");
const meta = JSON.parse(read("distribution/package.template.json"));
const spec = meta.name + "@" + meta.version;
const cdn = "https://cdn.jsdelivr.net/npm/" + spec + "/tensoredge.min.js";
const temp = mkdtempSync(join(tmpdir(), "tensoredge-"));
const pkg = join(temp, "package");
const compiled = join(temp, "decl");
const node = (...args) => execFileSync(process.execPath, args, {stdio: "inherit"});
const oldSite = resolve("../website/build/site");
const output = resolve("../website/build/candidates");
const save = (file, str) => writeFileSync(join(pkg, file), str);

function notices(names) {
    const licenses = {
        "@types/long": "LICENSE", "node-fetch": "LICENSE.md", string_decoder: "LICENSE",
        "@webgpu/types": "LICENSE", long: "LICENSE"
    };
    const texts = [];
    for (const name of [...names].sort()) {
        const path = resolve("node_modules", name);
        const info = JSON.parse(read(join(path, "package.json")));
        texts.push(name + " " + info.version + " (" + info.license + ")");
        if (name.startsWith("@tensorflow/")) {
            assert.equal(info.version, "4.22.0");
            texts.push("Copyright Google LLC and TensorFlow.js contributors. See LICENSE.");
        } else if (name === "seedrandom") {
            const header = read(join(path, "seedrandom.js")).split("*/")[0].slice(2);
            const alea = read(join(path, "lib/alea.js")).split("function Alea")[0].split("\n").slice(0, 25);
            texts.push(header, alea.join("\n"));
        } else {
            assert(licenses[name], "Review dependency " + name);
            texts.push(read(join(path, licenses[name])));
        }
        for (const file of ["NOTICE", "NOTICE.txt"]) {
            if (existsSync(join(path, file))) texts.push(read(join(path, file)));
        }
    }
    save("THIRD_PARTY.txt", texts.join("\n\n"));
    save("NOTICE", `TensorEdge.js ${meta.version}
Independent fork of TensorFlow.js (https://github.com/tensorflow/tfjs).
Copyright Google LLC and the TensorFlow.js contributors.
TensorEdge.js contributors modified Core, optimizers, WebGPU kernels, memory
management, quantization, training and checkpoint support. The bundles and
declarations were transformed for browser distribution and standalone type
resolution. Keras optional dictionary keys and symbolic shapes allow missing
values and unknown dimensions in the packaged types.
See LICENSE and THIRD_PARTY.txt for the bundled software.
`);
}

try {
    mkdirSync(pkg);
    // The ordinary docs build runs the full release gate before rendering.
    node("../website/build.mjs");
    node("editor/node_modules/typescript/bin/tsc", "-p", "../tfjs-backend-webgpu/src",
        "--noEmit", "false", "--declaration", "--emitDeclarationOnly", "--outDir", compiled);
    const names = await bundle(pkg, meta.version);
    for (const name of declarations(pkg, compiled)) names.add(name);
    notices(names);
    copyFileSync("../LICENSE", join(pkg, "LICENSE"));
    save("package.json", JSON.stringify(meta, null, 4) + "\n");
    save("README.md", read("distribution/npm.md").replaceAll("@PACKAGE@", spec).replaceAll("@NAME@", meta.name));
    const target = join(temp, "result");
    mkdirSync(target);
    const npm = await checkPackage(pkg, target, temp, meta);
    const site = join(target, "site");
    cpSync(oldSite, site, {recursive: true});
    const asset = "tensoredge.min.js";
    for (const name of ["tf.js", "backend.js"]) rmSync(join(site, "assets", name));
    copyFileSync(join(pkg, asset), join(site, "assets", asset));
    for (const file of ["NOTICE", "THIRD_PARTY.txt"]) copyFileSync(join(pkg, file), join(site, file));
    for (const file of files(site)) {
        assert(!/gemma|\.map$|\.py$|\.bin$|\.ts$/i.test(file), file);
        if (!file.endsWith(".html")) continue;
        const path = join(site, file);
        const html = read(path)
            .replace(/<script src="\.\.\/assets\/tf\.js"><\/script>\s*<script src="\.\.\/assets\/backend\.js"><\/script>/,
                '<script src="../assets/tensoredge.min.js"></script>')
            .replace(/<p>[^<]*<code>assets\/tf\.js<\/code>.*?<\/p>/,
                file === "ja.html" ? "<p>HTTPS または localhost で同梱のスクリプトを読み込みます。</p>" :
                    "<p>Load the bundled script over HTTPS or localhost.</p>")
            .replace(/&lt;script src="\.\/assets\/tf\.js".*\n&lt;script src="\.\/assets\/backend\.js".*/,
                '&lt;script src="./assets/tensoredge.min.js"&gt;&lt;/script&gt;')
            .replace("DEVELOPER PREVIEW", "v" + meta.version);
        assert(!/assets\/(tf|backend)\.js|gemma/i.test(html), file);
        if (!file.startsWith("api/")) assert(html.includes(asset), file);
        writeFileSync(path, html);
    }
    const report = {spec, npm, cdn, node: process.version, scriptBytes: 0,
        site: Object.fromEntries(files(site).map(file => [file, digest(join(site, file))]))};
    report.scriptBytes = Buffer.byteLength(read(join(pkg, asset)));
    writeFileSync(join(target, "report.json"), JSON.stringify(report, null, 4) + "\n");
    mkdirSync(output, {recursive: true});
    const final = mkdtempSync(join(output, meta.version + "-"));
    cpSync(target, final, {recursive: true});
    console.log("READY (local only)", final, npm, cdn);
} finally {
    rmSync(temp, {force: true, recursive: true});
}
