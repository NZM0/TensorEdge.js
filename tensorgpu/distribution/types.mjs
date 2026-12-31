import {readFileSync, mkdirSync, writeFileSync} from "node:fs";
import {resolve, relative, dirname, join} from "node:path";
import ts from "../editor/node_modules/typescript/lib/typescript.js";

export function declarations(dest, compiled) {
    const packages = new Set();
    const options = {
        moduleResolution: ts.ModuleResolutionKind.Node10,
        paths: {
            "@tensorflow/tfjs-core": [resolve(compiled, "tfjs-core/src/index.d.ts")],
            "@tensorflow/tfjs-core/dist/ops/ops_for_converter": [resolve(compiled, "tfjs-core/src/ops/ops.d.ts")],
            "@tensorflow/tfjs-core/dist/*": [resolve(compiled, "tfjs-core/src/*")],
            "@tensorflow/*": [resolve("node_modules/@tensorflow/*")],
            long: [resolve("node_modules/@types/long/index.d.ts")],
            seedrandom: [resolve("node_modules/@types/seedrandom/index.d.ts")]
        }
    };
    const paths = new Map();
    function visit(src) {
        if (paths.has(src)) return paths.get(src);
        if (!src.endsWith(".d.ts")) throw Error(src);
        const vendor = src.startsWith(resolve("node_modules") + "/");
        const local = relative(vendor ? resolve("node_modules") : compiled, src);
        if (local.startsWith("..")) throw Error(src);
        if (vendor) packages.add(local.split("/").slice(0, local.startsWith("@") ? 2 : 1).join("/"));
        const target = join(dest, "types", vendor ? "vendor" : "local", local);
        paths.set(src, target);
        let source = readFileSync(src, "utf8").replace(/^\/\/# sourceMappingURL=.*$/gm, "");
        // Upstream Keras JSON dictionaries contain optional keys. Symbolic shapes
        // can include an unknown dimension. Keep strict consumers type-safe.
        if (local.endsWith("tfjs-layers/dist/keras_format/types.d.ts")) {
            source = source.replace("[key: string]: PyJsonValue;", "[key: string]: PyJsonValue | undefined;");
        }
        if (local === "tfjs-core/src/model_types.d.ts") {
            source = source.replace("shape?: number[];", "shape?: (number | null)[];");
        }
        if (local === "@types/long/index.d.ts") {
            source = source.replace("export = Long;", "export default Long;")
                .replace("export as namespace Long;", "");
        }
        if (local === "tfjs-core/src/hash_util.d.ts") {
            source = 'import type Long from "long";\n' + source;
        }
        const file = ts.createSourceFile(src, source, ts.ScriptTarget.Latest);
        const refs = [];
        function collect(node) {
            if (ts.isImportDeclaration(node) || ts.isExportDeclaration(node)) {
                if (node.moduleSpecifier) refs.push(node.moduleSpecifier);
            } else if (ts.isImportTypeNode(node)) {
                refs.push(node.argument.literal);
            } else if (ts.isModuleDeclaration(node) && ts.isStringLiteral(node.name) &&
                node.name.text.startsWith(".")) {
                refs.push(node.name);
            } else if (ts.isExternalModuleReference(node)) {
                refs.push(node.expression);
            }
            ts.forEachChild(node, collect);
        }
        collect(file);
        for (const literal of refs.reverse()) {
            const ref = {fileName: literal.text, pos: literal.getStart(file)};
            const found = ts.resolveModuleName(ref.fileName, src, options, ts.sys).resolvedModule;
            if (!found) throw Error(ref.fileName + " from " + src);
            const other = visit(found.resolvedFileName);
            const path = relative(dirname(target), other).replace(/\.d\.ts$/, ".js");
            const offset = ref.pos + 1;
            if (!source.startsWith(ref.fileName, offset)) throw Error("Invalid declaration offset " + src);
            source = source.slice(0, offset) + (path.startsWith(".") ? path : "./" + path) +
                source.slice(offset + ref.fileName.length);
        }
        mkdirSync(dirname(target), {recursive: true});
        writeFileSync(target, "// Modified and repackaged by TensorEdge.js for standalone type resolution.\n" + source);
        return target;
    }
    const tf = visit(resolve("node_modules/@tensorflow/tfjs/dist/index.d.ts"));
    const gpu = visit(resolve(compiled, "tfjs-backend-webgpu/src/index.d.ts"));
    const web = visit(resolve("node_modules/@webgpu/types/dist/index.d.ts"));
    const index = '/// <reference path="./' + relative(dest, web) + '" />\n' +
        [tf, gpu].map(p => 'export * from "./' + relative(dest, p).replace(/\.d\.ts$/, ".js") + '";\n').join("");
    writeFileSync(join(dest, "index.d.ts"), index);
    console.log("Declaration files", paths.size);
    return packages;
}
