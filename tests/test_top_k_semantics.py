"""top_k boundary semantics must agree across every Polyglot implementation.

Spec (polyglot-lab/spec/SPEC.md): default 5; top_k <= 0 returns no
results (never slice-from-end, panic, or default fallback); a top_k
larger than the match count returns every match, and a numeric value
too large for the parser's integer type clamps instead of erroring.

Before this was unified: Python/TypeScript/web-JS sliced from the end
for negative top_k, Go panicked, Rust fell back to the default 5, and
C++ aborted on std::stoi overflow for huge values. Python and Go have
native regression tests (polyglot-lab/python/test_engine.py,
polyglot-lab/go/main_test.go; the Go suite runs via
tests/test_go_concurrent_index.py); this file covers the web JS,
TypeScript, C++ and Rust engines. Missing toolchains skip locally;
CI runners ship node, g++ and cargo, so they run there.
"""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
LAB = ROOT / "polyglot-lab"
CORPUS = LAB / "data" / "corpus.tsv"
QUERY = "检索"
HUGE = "99999999999999999999999"  # overflows 64-bit integer parsers

NODE = shutil.which("node")
needs_node = pytest.mark.skipif(NODE is None, reason="node not available")


def _cli(command: list[str], top_k: str) -> list[str]:
    proc = subprocess.run(
        command + [str(CORPUS), QUERY, top_k],
        capture_output=True, text=True, timeout=120,
    )
    assert proc.returncode == 0, f"{command} top_k={top_k}: {proc.stderr}"
    return [line.split("\t")[0] for line in proc.stdout.splitlines() if line]


def _assert_boundaries(command: list[str]) -> None:
    for top_k in ("-1", "0", f"-{HUGE}"):
        assert _cli(command, top_k) == [], f"{command} top_k={top_k}"
    capped = _cli(command, "100000")
    assert capped, f"{command} top_k=100000 returned nothing"
    assert _cli(command, HUGE) == capped


@needs_node
def test_web_search_js_top_k_boundaries():
    script = """
import { readFileSync } from "node:fs";
import { search } from %s;
const corpus = readFileSync(%s, "utf8");
const ks = [-1, 0, -100, 100000, 1e30];
console.log(JSON.stringify(ks.map((k) => search(corpus, %s, k).map((r) => r.id))));
""" % (
        json.dumps(str(LAB / "web" / "search.js")),
        json.dumps(str(CORPUS)),
        json.dumps(QUERY),
    )
    proc = subprocess.run(
        [NODE, "--input-type=module", "-e", script],
        capture_output=True, text=True, timeout=60,
    )
    assert proc.returncode == 0, proc.stderr
    neg, zero, neg_huge, capped, huge = json.loads(proc.stdout)
    assert neg == zero == neg_huge == []
    assert capped and huge == capped


@needs_node
def test_typescript_engine_top_k_boundaries():
    _assert_boundaries([NODE, str(LAB / "typescript" / "engine.ts")])


@pytest.mark.skipif(shutil.which("g++") is None, reason="g++ not available")
def test_cpp_engine_top_k_boundaries(tmp_path):
    binary = tmp_path / "engine"
    proc = subprocess.run(
        ["g++", "-O2", "-std=c++17", "-o", str(binary),
         str(LAB / "cpp" / "engine.cpp")],
        capture_output=True, text=True, timeout=300,
    )
    assert proc.returncode == 0, proc.stderr
    _assert_boundaries([str(binary)])


@pytest.mark.skipif(shutil.which("cargo") is None, reason="cargo not available")
def test_rust_engine_top_k_boundaries():
    # Runs the #[cfg(test)] boundary tests in polyglot-lab/rust/src/main.rs
    # (parse_top_k clamping + search with 0 / usize::MAX).
    proc = subprocess.run(
        ["cargo", "test", "--quiet"],
        cwd=LAB / "rust",
        capture_output=True, text=True, timeout=600,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
