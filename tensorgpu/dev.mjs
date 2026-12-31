import { fileURLToPath } from "node:url";
import { join } from "node:path";
import { mkdir, writeFile } from "node:fs/promises";
import { createHash } from "node:crypto";

const here = fileURLToPath(new URL(".", import.meta.url));
const repo = join(here, "..");
const src = join(repo, "tfjs-backend-webgpu/src");
const core = join(repo, "tfjs-core/src");
const output = join(here, "dist");
import {build} from "esbuild";

async function bundle() {
    const prefix = "";
    const overlay = [];
    const meta = {};
    // All packages and chained ops must share one Engine and one Tensor class.
    const coreBuild = await build({
        absWorkingDir: here,
        // The upstream sideEffects list covers dist/*.js and src/*.mjs,
        // not our direct src/*.ts imports. Preserve registration modules.
        ignoreAnnotations: true,
        metafile: true,
        logOverride: { "ignored-bare-import": "error" },
        external: ["util"],
        entryPoints: [join(here, "node_modules/@tensorflow/tfjs/dist/index.js")],
        bundle: true,
        platform: "browser",
        format: "iife",
        globalName: "tf",
        target: "es2020",
        write: false,
        sourcemap: "linked",
        tsconfigRaw: { compilerOptions: { useDefineForClassFields: false } },
        outfile: join(output, prefix + "tf.js"),
        nodePaths: [join(here, "node_modules")],
        plugins: [...overlay, {
            name: "local-core",
            setup(ctx) {
                ctx.onResolve({ filter: /^@tensorflow\/tfjs-core($|\/dist\/)/ }, ({path}) => {
                    const name = path.split("/dist/")[1] ?? "index";
                    return { path: join(core, name.replace(/\.js$/, "") + ".ts") };
                });
            }
        }]
    });
    // Do not publish a broken bundle even if the source layout changes.
    const script = Object.entries(coreBuild.metafile.outputs)
        .find(([name]) => name.endsWith("tf.js"))?.[1];
    const retained = Object.entries(script?.inputs ?? {})
        .filter(([, info]) => info.bytesInOutput > 0)
        .map(([path]) => path.replaceAll("\\", "/"));
    for (const file of [
        "base_side_effects.ts", "flags.ts", "platforms/platform_browser.ts",
        "register_all_gradients.ts", "public/chained_ops/mat_mul.ts"
    ]) {
        if (!retained.some(path => path.endsWith("tfjs-core/src/" + file))) {
            throw new Error("Missing TF.js Core registration: " + file);
        }
    }
    meta.coreInitChecked = true;

    const result = await build({
        absWorkingDir: repo,
        entryPoints: [join(src, "index.ts")],
        bundle: true,
        format: "iife",
        platform: "browser",
        target: "es2017",
        globalName: "TensorEdgeWebGPU",
        footer: { js: "Object.assign(globalThis.tf, TensorEdgeWebGPU);" },
        tsconfigRaw: { compilerOptions: { useDefineForClassFields: false } },
        write: false,
        sourcemap: "linked",
        outfile: join(output, prefix + "backend.js"),
        plugins: [...overlay, {
            name: "tfjs-singleton",
            setup(ctx) {
                ctx.onResolve({ filter: /^@tensorflow\/tfjs-core$/ }, () => ({
                    path: "tf", namespace: "browser"
                }));
                ctx.onLoad({ filter: /.*/, namespace: "browser" }, () => ({
                    contents: "module.exports = globalThis.tf;", loader: "js"
                }));
                ctx.onResolve({ filter: /^@tensorflow\/tfjs-backend-cpu\/dist\// }, ({ path }) => ({
                    path: join(here, "node_modules", path + ".js")
                }));
            }
        }]
    });

    await mkdir(output, { recursive: true });
    for (const file of result.outputFiles) {
        await writeFile(file.path, file.contents);
        if (file.path.endsWith(".js")) {
            meta.sha256 = createHash("sha256").update(file.contents).digest("hex");
        }
    }
    for (const file of coreBuild.outputFiles) {
        await writeFile(file.path, file.contents);
        if (file.path.endsWith(".js")) {
            meta.coreSha256 = createHash("sha256").update(file.contents).digest("hex");
        }
    }
    console.log("Build OK", meta);
}

await bundle();
