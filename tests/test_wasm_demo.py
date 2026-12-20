"""WASM browser demo: JS search logic must match the Python reference engine.

Runs polyglot-lab/web/search.js under Node over the golden queries and
compares full rankings/scores with polyglot-lab/python/engine.py.
The demo page itself is not exercised in a real browser here; only the
shared search module and (when built) the WASM scorer are verified.
"""
from __future__ import annotations

import importlib.util
import json
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
LAB = ROOT / "polyglot-lab"
WEB = LAB / "web"

spec = importlib.util.spec_from_file_location("polyglot_engine", LAB / "python" / "engine.py")
engine = importlib.util.module_from_spec(spec)
spec.loader.exec_module(engine)

NODE = shutil.which("node")
needs_node = pytest.mark.skipif(NODE is None, reason="node not available")


def _golden_queries() -> list[tuple[str, str]]:
    rows = []
    for line in (LAB / "data" / "queries.tsv").read_text(encoding="utf-8").splitlines():
        if line.strip():
            query, expected = line.split("\t")
            rows.append((query, expected))
    return rows


def test_demo_files_exist_and_reference_wasm():
    assert (WEB / "index.html").is_file()
    assert (WEB / "search.js").is_file()
    html = (WEB / "index.html").read_text(encoding="utf-8")
    assert "engine.wasm" in html
    assert "search.js" in html
    # Fallback must be labelled, never passed off as WASM.
    assert "fallback" in html.lower()


@needs_node
def test_js_search_matches_python_reference():
    queries = [q for q, _ in _golden_queries()]
    script = """
import { readFileSync } from "node:fs";
import { search } from %s;
const corpus = readFileSync(%s, "utf8");
const queries = JSON.parse(process.argv[1]);
const out = queries.map((q) => search(corpus, q, 5));
console.log(JSON.stringify(out));
""" % (
        json.dumps(str(WEB / "search.js")),
        json.dumps(str(LAB / "data" / "corpus.tsv")),
    )
    proc = subprocess.run(
        [NODE, "--input-type=module", "-e", script, json.dumps(queries)],
        capture_output=True, text=True, timeout=60,
    )
    assert proc.returncode == 0, proc.stderr
    js_results = json.loads(proc.stdout)
    for (query, expected_top1), js in zip(_golden_queries(), js_results):
        py = engine.search(str(LAB / "data" / "corpus.tsv"), query, 5)
        assert [r["id"] for r in js] == [doc_id for doc_id, _ in py], query
        assert js and js[0]["id"] == expected_top1, query
        for r, (_, py_score) in zip(js, py):
            assert abs(r["score"] - py_score) < 1e-9, query


@needs_node
def test_wasm_scorer_matches_js_when_built():
    wasm = LAB / "cpp" / "engine.wasm"
    if not wasm.is_file():
        pytest.skip("engine.wasm not built (make -C polyglot-lab/cpp wasm)")
    script = """
import { readFileSync } from "node:fs";
import { search, jsTermScore } from %s;
const corpus = readFileSync(%s, "utf8");
const bytes = readFileSync(%s);
const { instance } = await WebAssembly.instantiate(bytes, {});
const wasmScore = instance.exports.bm25_term_score;
const queries = JSON.parse(process.argv[1]);
const out = queries.map((q) => ({
  js: search(corpus, q, 5, jsTermScore),
  wasm: search(corpus, q, 5, wasmScore),
}));
console.log(JSON.stringify(out));
""" % (
        json.dumps(str(WEB / "search.js")),
        json.dumps(str(LAB / "data" / "corpus.tsv")),
        json.dumps(str(wasm)),
    )
    queries = [q for q, _ in _golden_queries()]
    proc = subprocess.run(
        [NODE, "--input-type=module", "-e", script, json.dumps(queries)],
        capture_output=True, text=True, timeout=60,
    )
    assert proc.returncode == 0, proc.stderr
    for query, pair in zip(queries, json.loads(proc.stdout)):
        assert [r["id"] for r in pair["wasm"]] == [r["id"] for r in pair["js"]], query
        for w, j in zip(pair["wasm"], pair["js"]):
            assert abs(w["score"] - j["score"]) < 1e-9, query
