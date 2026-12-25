"""Demo capture artifacts must be real, reproducible, and honestly labelled."""

from __future__ import annotations

import importlib.util
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEMO = ROOT / "docs" / "demo"

spec = importlib.util.spec_from_file_location(
    "capture_demo", ROOT / "scripts" / "capture_demo.py"
)
capture = importlib.util.module_from_spec(spec)
spec.loader.exec_module(capture)


def test_transcript_is_real_demo_output_not_screenshot_claim():
    transcript = (DEMO / "demo-transcript.txt").read_text(encoding="utf-8")
    assert "not a screenshot" in transcript
    assert "NOT rendered" in transcript
    # Real embedding-scaffold output on the bundled synthetic dataset.
    assert "Embedding 对照报告" in transcript
    assert "| hashing |" in transcript
    assert "合成" in transcript  # synthetic-data honesty note preserved
    # Real BM25 golden-query output, every top-1 checked.
    golden = [
        row
        for row in (ROOT / "polyglot-lab" / "data" / "queries.tsv")
        .read_text(encoding="utf-8")
        .splitlines()
        if row.strip()
    ]
    assert transcript.count("[OK]") == len(golden)
    assert "MISMATCH" not in transcript


def test_svg_renders_exactly_the_transcript_lines():
    transcript = (DEMO / "demo-transcript.txt").read_text(encoding="utf-8")
    svg_text = (DEMO / "demo-output.svg").read_text(encoding="utf-8")
    assert "not a browser screenshot" in svg_text
    root = ET.fromstring(svg_text)
    ns = {"svg": "http://www.w3.org/2000/svg"}
    rendered = [elem.text or "" for elem in root.findall(".//svg:text", ns)]
    assert rendered == transcript.rstrip("\n").splitlines()


def test_capture_is_reproducible_apart_from_header_and_wasm():
    fresh = capture.build_transcript("2026-12-25", "a4dc81b")
    committed = (DEMO / "demo-transcript.txt").read_text(encoding="utf-8")

    def core(text: str) -> list[str]:
        lines = text.splitlines()
        start = lines.index("")  # end of header block
        wasm = next(
            i for i, line in enumerate(lines) if "wasm_test.mjs" in line
        )
        return lines[start:wasm]

    assert core(fresh) == core(committed)


def test_release_prep_states_no_tag_yet_and_decision_needed():
    prep = (ROOT / "docs" / "RELEASE_PREP.md").read_text(encoding="utf-8")
    assert "v0.1.0" in prep
    assert "未打标签" in prep
    assert "git tag -a v0.1.0" in prep
    # App version the suggested tag aligns with.
    assert 'version="0.1.0"' in (ROOT / "app" / "main.py").read_text(
        encoding="utf-8"
    )
