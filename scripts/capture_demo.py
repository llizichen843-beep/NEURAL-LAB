#!/usr/bin/env python3
"""Capture a real, reproducible demo transcript for NEURAL-LAB.

This is deliberately *not* a browser screenshot. It runs two existing,
offline demos for real and records their exact output:

1. The embedding comparison scaffold on the bundled synthetic dataset
   (``evaluation.embedding_benchmark``).
2. The Polyglot BM25 Python reference engine over the golden queries
   (the same corpus/queries the WASM browser demo page uses), plus the
   Node WASM scorer check when ``polyglot-lab/cpp/engine.wasm`` has been
   built locally. When the wasm file is absent that line says so
   explicitly instead of implying WASM was exercised.

Outputs (UTF-8 text, so they can be committed and diffed):

- ``docs/demo/demo-transcript.txt`` -- the captured terminal output.
- ``docs/demo/demo-output.svg`` -- a terminal-style rendering of exactly
  those transcript lines. It is a rendering of real output, not a
  screenshot of a browser or GUI, and is labelled as such in the SVG.

Usage:
    python scripts/capture_demo.py [--date YYYY-MM-DD] [--commit SHA]
                                   [--output-dir docs/demo]
"""

from __future__ import annotations

import argparse
import importlib.util
import shutil
import subprocess
import sys
import unicodedata
from datetime import date
from pathlib import Path
from xml.sax.saxutils import escape as xml_escape

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from evaluation.embedding_benchmark import (  # noqa: E402
    format_markdown,
    load_dataset,
    run_comparison,
)


def _load_polyglot_engine():
    path = ROOT / "polyglot-lab" / "python" / "engine.py"
    spec = importlib.util.spec_from_file_location("polyglot_engine", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def embedding_demo_lines() -> list[str]:
    dataset = load_dataset(ROOT / "evaluation" / "data" / "embedding_synthetic.json")
    report = run_comparison(
        dataset["documents"],
        dataset["cases"],
        providers=("tfidf", "hashing"),
        source=dataset["source"],
    )
    lines = [
        "$ python -m evaluation.embedding_benchmark \\",
        "    --dataset evaluation/data/embedding_synthetic.json",
        "",
    ]
    lines.extend(format_markdown(report).rstrip("\n").splitlines())
    return lines


def bm25_demo_lines() -> list[str]:
    engine = _load_polyglot_engine()
    corpus = ROOT / "polyglot-lab" / "data" / "corpus.tsv"
    queries = []
    for row in (ROOT / "polyglot-lab" / "data" / "queries.tsv").read_text(
        encoding="utf-8"
    ).splitlines():
        if row.strip():
            query, expected = row.split("\t")
            queries.append((query, expected))
    lines = [
        "$ # Polyglot BM25 reference engine, golden queries",
        "$ # (same corpus/queries as polyglot-lab/web/ browser demo)",
    ]
    for query, expected in queries:
        results = engine.search(str(corpus), query, 3)
        rendered = ", ".join(f"{doc_id}={score:.4f}" for doc_id, score in results)
        top1 = results[0][0] if results else "<none>"
        mark = "OK" if top1 == expected else f"MISMATCH expected {expected}"
        lines.append(f"query={query!r} top1={top1} [{mark}]  {rendered}")
    return lines


def wasm_status_lines() -> list[str]:
    wasm = ROOT / "polyglot-lab" / "cpp" / "engine.wasm"
    if not wasm.is_file():
        return [
            "$ node polyglot-lab/cpp/wasm_test.mjs",
            "engine.wasm not built locally; WASM scorer NOT exercised in",
            "this capture (build: make -C polyglot-lab/cpp wasm).",
        ]
    node = shutil.which("node")
    if node is None:
        return [
            "$ node polyglot-lab/cpp/wasm_test.mjs",
            "engine.wasm present but node not available; WASM scorer NOT",
            "exercised in this capture.",
        ]
    proc = subprocess.run(
        [node, str(ROOT / "polyglot-lab" / "cpp" / "wasm_test.mjs")],
        capture_output=True,
        text=True,
        timeout=60,
    )
    output = (proc.stdout + proc.stderr).strip().splitlines()
    return ["$ node polyglot-lab/cpp/wasm_test.mjs", *output]


def build_transcript(capture_date: str, commit: str) -> str:
    lines = [
        "NEURAL-LAB demo capture (real terminal output, not a screenshot)",
        f"date: {capture_date}  base commit: {commit}",
        "offline: no API key, no network; synthetic data labelled as such",
        "",
        *embedding_demo_lines(),
        "",
        *bm25_demo_lines(),
        "",
        *wasm_status_lines(),
        "",
        "Browser page polyglot-lab/web/ was NOT rendered for this capture;",
        "see docs/demo/README.md for how to run and screenshot it for real.",
    ]
    return "\n".join(lines) + "\n"


def _display_width(text: str) -> int:
    return sum(
        2 if unicodedata.east_asian_width(ch) in ("W", "F") else 1 for ch in text
    )


def render_svg(transcript: str) -> str:
    """Render transcript lines as a terminal-style SVG (text, diffable)."""
    lines = transcript.rstrip("\n").splitlines()
    char_w, line_h, pad = 7.2, 18, 16
    width = int(max(_display_width(line) for line in lines) * char_w) + pad * 2
    height = len(lines) * line_h + pad * 2
    text_elems = []
    for i, line in enumerate(lines):
        y = pad + (i + 1) * line_h - 5
        text_elems.append(
            f'<text x="{pad}" y="{y}" xml:space="preserve">'
            f"{xml_escape(line)}</text>"
        )
    body = "\n".join(text_elems)
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" '
        f'height="{height}" viewBox="0 0 {width} {height}" role="img" '
        f'aria-label="NEURAL-LAB demo terminal output (rendering of real '
        f'captured output, not a browser screenshot)">\n'
        f"<title>NEURAL-LAB demo output — rendering of real captured "
        f"terminal output, not a browser screenshot</title>\n"
        f'<rect width="{width}" height="{height}" rx="8" fill="#111827"/>\n'
        f'<g font-family="ui-monospace, SFMono-Regular, Menlo, Consolas, '
        f'monospace" font-size="12" fill="#e5e7eb">\n{body}\n</g>\n</svg>\n'
    )


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--date", default=date.today().isoformat())
    parser.add_argument("--commit", default="unknown")
    parser.add_argument(
        "--output-dir", default=str(ROOT / "docs" / "demo"),
        help="directory for demo-transcript.txt and demo-output.svg",
    )
    args = parser.parse_args(argv)
    transcript = build_transcript(args.date, args.commit)
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "demo-transcript.txt").write_text(transcript, encoding="utf-8")
    (out / "demo-output.svg").write_text(render_svg(transcript), encoding="utf-8")
    print(transcript, end="")
    print(f"wrote {out / 'demo-transcript.txt'} and {out / 'demo-output.svg'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
