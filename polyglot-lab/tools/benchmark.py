#!/usr/bin/env python3
"""Benchmark every engine on a generated corpus (process start included).

This measures end-to-end CLI latency: start process, load corpus, build the
index in memory, answer one query. That is the honest number for a CLI tool,
and it is where compiled languages should shine.
"""
from __future__ import annotations

import argparse
import random
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from conformance import build_engines  # noqa: E402

WORDS = (
    "检索 排序 向量 模型 训练 数据 索引 查询 文档 知识 智能体 记忆 规划 "
    "rust golang python typescript wasm bm25 embedding agent rag search index"
).split()


def generate_corpus(path: Path, documents: int, seed: int = 42) -> None:
    rng = random.Random(seed)
    with path.open("w", encoding="utf-8") as handle:
        for i in range(documents):
            title = " ".join(rng.choices(WORDS, k=3))
            body = " ".join(rng.choices(WORDS, k=60))
            handle.write(f"doc{i}\t{title}\t{body}\n")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--documents", type=int, default=5000)
    parser.add_argument("--rounds", type=int, default=5)
    args = parser.parse_args()

    engines = build_engines()
    with tempfile.TemporaryDirectory() as tmp:
        corpus = Path(tmp) / "corpus.tsv"
        generate_corpus(corpus, args.documents)
        print(f"corpus: {args.documents} documents, {args.rounds} rounds each")
        print(f"{'engine':12s} {'median ms':>10s} {'min ms':>10s}")
        for name, command in engines.items():
            if command is None:
                print(f"{name:12s} {'SKIP':>10s}")
                continue
            timings = []
            for _ in range(args.rounds):
                start = time.perf_counter()
                subprocess.run(
                    command + [str(corpus), "检索 向量 模型", "5"],
                    capture_output=True, text=True, timeout=300, check=True,
                )
                timings.append((time.perf_counter() - start) * 1000)
            print(f"{name:12s} {statistics.median(timings):10.1f} {min(timings):10.1f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
