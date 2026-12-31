import {build} from "esbuild";
import {resolve} from "node:path";
import {writeFileSync, readFileSync, existsSync} from "node:fs";
import assert from "node:assert/strict";

export async function bundle(dest, version) {
    const packages = new Set();
    const contract = JSON.parse(readFileSync("lab/api-contract.json"));
    for (const format of ["esm", "iife"]) {
        const file = format === "esm" ? "tensoredge.mjs" : "tensoredge.min.js";
        const result = await build({
            stdin: {
                contents: 'export * from "./node_modules/@tensorflow/tfjs/dist/index.js";\n' +
                    'export * from "../tfjs-backend-webgpu/src/index.ts";',
                resolveDir: process.cwd(), sourcefile: "tensoredge-entry.js"
            },
            outfile: resolve(dest, file),
            bundle: true, platform: "browser", target: "es2020", format,
            globalName: format === "iife" ? "tf" : undefined,
            tsconfigRaw: {compilerOptions: {useDefineForClassFields: false}},
            keepNames: true, minify: true, ignoreAnnotations: true, metafile: true,
            legalComments: "eof",
            banner: {js: "/*! TensorEdge.js " + version + " | modified TensorFlow.js | Apache-2.0 | see THIRD_PARTY.txt */"},
            nodePaths: [resolve("node_modules")],
            plugins: [{
                name: "single-core",
                setup(ctx) {
                    ctx.onResolve({filter: /^util$/}, () => ({path: "util", namespace: "node-only"}));
                    ctx.onLoad({filter: /.*/, namespace: "node-only"}, () => ({
                        contents: 'module.exports = globalThis.process.getBuiltinModule("util");'
                    }));
                    ctx.onResolve({filter: /^@tensorflow\/tfjs-core($|\/dist\/)/}, ({path}) => {
                        const name = path.split("/dist/")[1] ?? "index";
                        return {path: resolve("../tfjs-core/src", name.replace(/\.js$/, "") + ".ts")};
                    });
                    ctx.onResolve({filter: /^@tensorflow\/tfjs-backend-cpu\/dist\//}, ({path}) => ({
                        path: resolve("node_modules", path.replace(/\.js$/, "") + ".js")
                    }));
                }
            }]
        });
        const output = Object.values(result.metafile.outputs)[0];
        const paths = Object.keys(output.inputs);
        for (const suffix of ["tfjs-core/src/register_all_gradients.ts", "tfjs-core/src/base_side_effects.ts",
            "tfjs-core/src/public/chained_ops/mat_mul.ts", "tfjs-backend-webgpu/src/register_all_kernels.ts"]) {
            assert(paths.some(path => path.endsWith(suffix)), suffix);
        }
        for (const path of paths) {
            const name = path.match(/node_modules\/((?:@[^/]+\/)?[^/]+)/)?.[1];
            if (name) packages.add(name);
        }
        assert(!packages.has("@tensorflow/tfjs-core"));
        for (const key of contract.root) assert(format === "iife" || output.exports.includes(key), key);
        assert(output.imports.every(item => item.kind === "require-call" && item.path === "util"));
    }
    return packages;
}
