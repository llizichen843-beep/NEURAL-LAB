// Loads engine.wasm (built by `make wasm`) and checks the exported scorer
// against the specification formula computed in JavaScript.
import { readFileSync } from "node:fs";

const bytes = readFileSync(new URL("./engine.wasm", import.meta.url));
const { instance } = await WebAssembly.instantiate(bytes, {});
const score = instance.exports.bm25_term_score;

const idf = 1.25, tf = 3, docLen = 40, avgLen = 35;
const expected = (idf * tf * 2.5) / (tf + 1.5 * (1 - 0.75 + (0.75 * docLen) / avgLen));
const actual = score(idf, tf, docLen, avgLen);
if (Math.abs(actual - expected) > 1e-9) {
  console.error(`WASM mismatch: got ${actual}, want ${expected}`);
  process.exit(1);
}
console.log(`WASM bm25_term_score OK (${actual.toFixed(6)})`);
