import {page, englishScript, englishCatalog} from "./localize.mjs";
import {execFileSync} from "node:child_process";
import {readFileSync, writeFileSync, mkdirSync, copyFileSync, existsSync, rmSync, renameSync} from "node:fs";
import {fileURLToPath} from "node:url";
import {resolve, join} from "node:path";
import {createRequire} from "node:module";
import {groups} from "./catalog.mjs";

process.chdir(fileURLToPath(new URL(".", import.meta.url)));
const read = name => readFileSync(name, "utf8");
const lab = resolve("../tensorgpu");
const fromLab = createRequire(join(lab, "package.json"));
const ts = fromLab("./editor/node_modules/typescript");
const contract = JSON.parse(read(join(lab, "lab/api-contract.json")));
execFileSync(process.execPath, ["tests/release.mjs"], {cwd: lab, stdio: "inherit"});
const out = "build/site";
const stage = out + "-staging";
rmSync(stage, {recursive: true, force: true});
for (const dir of ["", "api", "learn", "assets"]) {
    mkdirSync(join(stage, dir), {recursive: true});
}
function emit(name, data) {
    writeFileSync(join(stage, name), data);
}
const src = resolve("../tfjs-backend-webgpu/src");
const config = ts.readConfigFile(join(src, "tsconfig.json"), ts.sys.readFile);
const options = ts.parseJsonConfigFileContent(config.config, ts.sys, src).options;
const program = ts.createProgram([join(src, "index.ts")], options);
const checker = program.getTypeChecker();
function exportsOf(file) {
    const symbol = checker.getSymbolAtLocation(program.getSourceFile(join(src, file)));
    return new Map(checker.getExportsOfModule(symbol).map(item => [
        item.name, item.flags & ts.SymbolFlags.Alias ? checker.getAliasedSymbol(item) : item
    ]));
}
const modules = [exportsOf("index.ts"), exportsOf("precision.ts")];
const expected = [
    ...contract.root.map(name => "tf." + name),
    ...contract.webgpu.map(name => "tf.webgpu." + name)
];
const flags = ts.TypeFormatFlags.NoTruncation | ts.TypeFormatFlags.UseAliasDefinedOutsideCurrentScope;
function signature(s) {
    return checker.signatureToString(s, s.declaration, flags)
        .replace(/import\("[^"]+"\)\./g, "");
}
function describe(id) {
    const name = id.split(".").at(-1);
    const symbol = modules[Number(id.startsWith("tf.webgpu."))].get(name);
    if (!symbol) throw Error("Missing symbol " + id);
    const node = symbol.valueDeclaration || symbol.declarations[0];
    const type = checker.getTypeOfSymbolAtLocation(symbol, node);
    const calls = type.getCallSignatures().map(s => id + signature(s));
    if (["Weight", "WeightModel", "MemorySink"].includes(name)) {
        const instance = checker.getDeclaredTypeOfSymbol(symbol);
        for (const member of instance.getProperties()) {
            const declaration = member.valueDeclaration;
            if (!declaration || ts.getCombinedModifierFlags(declaration) &
                (ts.ModifierFlags.Private | ts.ModifierFlags.Protected)) continue;
            const property = checker.getTypeOfSymbolAtLocation(member, declaration);
            const method = property.getCallSignatures()[0];
            calls.push(member.name + (method ? signature(method) : ": " + checker.typeToString(property)));
        }
    }
    if (name === "TensorEdgeError") calls.push("new " + id + signature(type.getConstructSignatures()[0]));
    return calls.join("\n") || id;
}
const entries = [];
for (const [group, items] of Object.entries(groups)) {
    for (const [name, description] of Object.entries(items)) {
        const id = (contract.root.includes(name) ? "tf." : "tf.webgpu.") + name;
        if (!expected.includes(id) || entries.some(item => item.id === id)) throw Error("Unexpected " + id);
        entries.push({id, description, group, signature: describe(id)});
    }
}
if (entries.length !== expected.length) throw Error("Incomplete API coverage");
const types = {};
for (const mod of modules) {
    for (const [key, symbol] of mod) {
        const node = symbol.declarations?.[0];
        if (!node || !(ts.isInterfaceDeclaration(node) || ts.isTypeAliasDeclaration(node))) continue;
        if (!node.getSourceFile().fileName.startsWith(src) || key === "WebGPUProgram") continue;
        types[key] = node.getText().replace(/^export /, "").replace(/^(type|interface) \w+/, "$1 " + key);
    }
}
// The backend re-exports several types under public names.
function publicNames(text) {
    return text.replace(/\b(Input|Files|FileFormat|Archive)\b/g, "Weight$1")
        .replace(/\bIDs\b/g, "number[] | Int32Array")
        .replace(/QuantSpec\['scaleDtype'\]/g, "QuantizationOptions['scaleDtype']");
}
for (const entry of entries) entry.signature = publicNames(entry.signature);
for (const key of Object.keys(types)) types[key] = publicNames(types[key]);
const payload = JSON.stringify({entries, types}, null, 4);
if (payload.includes(resolve("..")) || payload.includes("/Users/")) throw Error("Local path in API");
emit("api/entries.json", payload);
emit("api/entries-en.json", englishCatalog(entries, types));
for (const dir of ["", "api/", "learn/"]) {
    const html = read(dir + "index.html");
    const en = page(html, true);
    emit(dir + "index.html", en);
    emit(dir + "en.html", en);
    emit(dir + "ja.html", page(html, false));
}
for (const file of ["style.css", "api/search.js", "learn/train.js"]) {
    copyFileSync(file, join(stage, file));
}
emit("api/search-en.js", englishScript(read("api/search.js")).replace('"entries.json"', '"entries-en.json"'));
emit("learn/train-en.js", englishScript(read("learn/train.js")));
for (const file of ["tf.js", "backend.js"]) {
    const js = read(join(lab, "dist", file)).replace(/^\/\/# sourceMappingURL=.*$/gm, "");
    emit("assets/" + file, js);
}
copyFileSync("../LICENSE", join(stage, "LICENSE.txt"));
emit(".nojekyll", "");
if (existsSync(out)) rmSync(out, {recursive: true});
renameSync(stage, out);
console.log("Site ready", out, entries.length, "API entries,", Object.keys(types).length, "types");
