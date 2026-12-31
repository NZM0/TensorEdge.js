import assert from "node:assert/strict";
import {readFileSync, cpSync, mkdtempSync, rmSync} from "node:fs";
import {join} from "node:path";
import {tmpdir} from "node:os";
import {preparePages} from "./after-npm.mjs";

if (!process.argv[2]) throw Error("Specify candidate directory");
const dir = mkdtempSync(join(tmpdir(), "te-pages-"));
try {
    cpSync(process.argv[2], dir, {recursive: true});
    const report = JSON.parse(readFileSync(join(dir, "report.json")));
    const npm = () => Response.json({dist: {integrity: report.npm.integrity}});
    await assert.rejects(preparePages(dir, () => new Response("", {status: 404})), /unavailable/);
    await assert.rejects(preparePages(dir, url => url === report.cdn ? new Response("mismatch") : npm()));
    const pages = await preparePages(dir, url => url === report.cdn ?
        new Response(readFileSync(join(dir, "site/assets/tensoredge.min.js"))) : npm());
    for (const page of ["index.html", "ja.html", "en.html"]) {
        assert(readFileSync(join(pages, page), "utf8").includes(">npm</a>"));
        assert(!readFileSync(join(dir, "site", page), "utf8").includes(">npm</a>"));
    }
    console.log("PASS simulated registry + CDN checks. No network.");
} finally {
    rmSync(dir, {force: true, recursive: true});
}
