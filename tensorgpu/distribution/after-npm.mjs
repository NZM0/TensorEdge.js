// Read-only remote checks. Produce a local Pages folder only after the exact npm and CDN build exists.
import {readFileSync, writeFileSync, cpSync, mkdtempSync} from "node:fs";
import {createHash} from "node:crypto";
import {join} from "node:path";
import assert from "node:assert/strict";
import {files, digest} from "./verify.mjs";

export async function preparePages(dir, get = fetch) {
    const report = JSON.parse(readFileSync(join(dir, "report.json")));
    const meta = JSON.parse(readFileSync(new URL("package.template.json", import.meta.url)));
    const {name, version} = meta;
    assert.equal(report.spec, name + "@" + version);
    const cdn = "https://cdn.jsdelivr.net/npm/" + report.spec + "/tensoredge.min.js";
    assert.equal(report.cdn, cdn);
    const archive = readFileSync(join(dir, name + "-" + version + ".tgz"));
    const integrity = "sha512-" + createHash("sha512").update(archive).digest("base64");
    assert.equal(integrity, report.npm.integrity);
    const site = join(dir, "site");
    assert.deepEqual(Object.fromEntries(files(site).map(p => [p, digest(join(site, p))])), report.site);
    const registry = await get("https://registry.npmjs.org/" + name + "/" + version);
    assert(registry.ok, "npm record unavailable");
    assert.equal((await registry.json()).dist.integrity, integrity);
    const response = await get(cdn);
    assert(response.ok, "CDN unavailable");
    assert.equal(createHash("sha256").update(new Uint8Array(await response.arrayBuffer())).digest("hex"),
        report.site["assets/tensoredge.min.js"]);
    const pages = mkdtempSync(join(dir, "pages-"));
    cpSync(site, pages, {recursive: true});
    for (const page of ["index.html", "en.html", "ja.html"]) {
        const path = join(pages, page);
        const html = readFileSync(path, "utf8");
        assert(html.includes("</footer>"));
        writeFileSync(path, html.replace("</footer>",
            ' / <a href="https://www.npmjs.com/package/' + name + '">npm</a></footer>'));
    }
    return pages;
}
