import {resolve} from "node:path";
import {preparePages} from "./after-npm.mjs";

if (process.argv.length !== 3) throw Error("Specify one candidate directory");
console.log("Verified. Local Pages files only:", await preparePages(resolve(process.argv[2])));
