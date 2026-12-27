#!/usr/bin/env python3
"""Cross-language conformance runner for Polyglot BM25 Specification v1.

Builds each engine (when its toolchain exists), runs the shared queries,
checks expected top-1 hits, and cross-checks rankings/scores between engines.
Use --require-all in CI so a missing toolchain fails instead of skipping.
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CORPUS = ROOT / "data" / "corpus.tsv"
QUERIES = ROOT / "data" / "queries.tsv"


def run(cmd: list[str], cwd: Path | None = None) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, timeout=300)


def build_engines() -> dict[str, list[str] | None]:
    engines: dict[str, list[str] | None] = {
        "python": [sys.executable, str(ROOT / "python" / "engine.py")],
    }
    if shutil.which("bun"):
        engines["typescript"] = ["bun", "run", str(ROOT / "typescript" / "engine.ts")]
    elif shutil.which("node"):
        engines["typescript"] = ["node", str(ROOT / "typescript" / "engine.ts")]
    else:
        engines["typescript"] = None

    cpp_binary = ROOT / "cpp" / "engine"
    if shutil.which("g++") or shutil.which("c++"):
        result = run(["make", "-C", str(ROOT / "cpp"), "engine"])
        engines["cpp"] = [str(cpp_binary)] if result.returncode == 0 else None
    else:
        engines["cpp"] = None

    go_binary = ROOT / "go" / "engine"
    if shutil.which("go"):
        result = run(["go", "build", "-o", "engine", "."], cwd=ROOT / "go")
        engines["go"] = [str(go_binary)] if result.returncode == 0 else None
    else:
        engines["go"] = None

    rust_binary = ROOT / "rust" / "target" / "release" / "polyglot-engine"
    if shutil.which("cargo"):
        result = run(["cargo", "build", "--release", "--quiet"], cwd=ROOT / "rust")
        engines["rust"] = [str(rust_binary)] if result.returncode == 0 else None
    else:
        engines["rust"] = None
    return engines


def query_engine(
    command: list[str], query: str, top_k: str = "5"
) -> list[tuple[str, float]]:
    result = run(command + [str(CORPUS), query, top_k])
    if result.returncode != 0:
        raise RuntimeError(f"{command[0]} failed: {result.stderr.strip()}")
    parsed = []
    for line in result.stdout.splitlines():
        doc_id, score = line.split("\t")
        parsed.append((doc_id, float(score)))
    return parsed


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--require-all", action="store_true")
    args = parser.parse_args()

    queries = []
    for line in QUERIES.read_text(encoding="utf-8").splitlines():
        if line.strip():
            query, expected = line.split("\t")
            queries.append((query, expected))

    engines = build_engines()
    failures: list[str] = []
    all_results: dict[str, dict[str, list[tuple[str, float]]]] = {}
    for name, command in engines.items():
        if command is None:
            print(f"SKIP {name}: toolchain unavailable or build failed")
            if args.require_all:
                failures.append(f"{name} unavailable")
            continue
        all_results[name] = {}
        for query, expected in queries:
            results = query_engine(command, query)
            all_results[name][query] = results
            top = results[0][0] if results else "<none>"
            status = "OK " if top == expected else "FAIL"
            if top != expected:
                failures.append(f"{name}: {query!r} top={top}, want {expected}")
            print(f"{status} {name:10s} {query} -> {top}")

    # top_k boundary semantics (spec): <= 0 returns nothing in every
    # engine (no slice-from-end, panic, or default fallback); a huge
    # value -- including one that overflows 64-bit parsers -- returns
    # every match, identically across engines.
    if queries:
        boundary_query = queries[0][0]
        huge_rankings: dict[str, list[tuple[str, float]]] = {}
        for name, command in engines.items():
            if command is None:
                continue
            for top_k in ("-1", "0", "-99999999999999999999999"):
                try:
                    got = query_engine(command, boundary_query, top_k)
                except RuntimeError as exc:
                    failures.append(f"{name}: top_k={top_k} errored: {exc}")
                    continue
                if got:
                    failures.append(
                        f"{name}: top_k={top_k} returned {len(got)} results, want 0"
                    )
            try:
                huge = query_engine(
                    command, boundary_query, "99999999999999999999999"
                )
                capped = query_engine(command, boundary_query, "100000")
            except RuntimeError as exc:
                failures.append(f"{name}: huge top_k errored: {exc}")
                continue
            if [doc for doc, _ in huge] != [doc for doc, _ in capped] or not huge:
                failures.append(f"{name}: huge top_k ranking != top_k=100000")
            huge_rankings[name] = huge
        rankings = list(huge_rankings.values())
        if rankings and any(
            [doc for doc, _ in r] != [doc for doc, _ in rankings[0]]
            for r in rankings[1:]
        ):
            failures.append("huge top_k ranking mismatch between engines")
        print(f"checked top_k boundaries on {len(huge_rankings)} engines")
        # Non-numeric top_k (spec): keeps the default of 5 in every
        # engine -- never an error, a numeric-prefix parse, or the
        # empty result a NaN/0 fallback would give.
        for name, command in engines.items():
            if command is None:
                continue
            try:
                default = query_engine(command, boundary_query, "5")
                for top_k in ("abc", "3.5", "3abc", " 3", "1_0", ""):
                    got = query_engine(command, boundary_query, top_k)
                    if [doc for doc, _ in got] != [doc for doc, _ in default]:
                        failures.append(
                            f"{name}: top_k={top_k!r} != default 5 ranking"
                        )
            except RuntimeError as exc:
                failures.append(f"{name}: non-numeric top_k errored: {exc}")
        print("checked non-numeric top_k on available engines")

    names = list(all_results)
    if len(names) > 1:
        reference = names[0]
        for other in names[1:]:
            for query, _ in queries:
                ref = all_results[reference][query]
                got = all_results[other][query]
                if [doc for doc, _ in ref] != [doc for doc, _ in got]:
                    failures.append(f"ranking mismatch {reference} vs {other}: {query!r}")
                    continue
                for (doc, ref_score), (_, got_score) in zip(ref, got):
                    if abs(ref_score - got_score) > 1e-4:
                        failures.append(
                            f"score mismatch {reference} vs {other} {query!r} {doc}: "
                            f"{ref_score} vs {got_score}"
                        )
        print(f"cross-checked {len(names)} engines over {len(queries)} queries")

    if failures:
        print("\nFAILURES:")
        for failure in failures:
            print(f"  - {failure}")
        return 1
    print("\nAll conformance checks passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
