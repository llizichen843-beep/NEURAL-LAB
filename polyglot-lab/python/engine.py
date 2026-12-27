#!/usr/bin/env python3
"""Reference implementation of Polyglot BM25 Specification v1."""
from __future__ import annotations

import math
import re
import sys
from collections import Counter
from pathlib import Path

TOKEN_RE = re.compile(r"[a-z0-9]+|[\u3400-\u4dbf\u4e00-\u9fff]+")
K1, B = 1.5, 0.75


def tokenize(text: str) -> list[str]:
    tokens: list[str] = []
    for match in TOKEN_RE.finditer(text.lower()):
        raw = match.group(0)
        if raw.isascii():
            tokens.append(raw)
        else:
            tokens.extend(raw)
            tokens.extend(raw[i : i + 2] for i in range(len(raw) - 1))
    return tokens


def load_corpus(path: str) -> list[tuple[str, Counter[str], int]]:
    documents = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        doc_id, title, text = line.split("\t", 2)
        tokens = tokenize(title) * 2 + tokenize(text)
        documents.append((doc_id, Counter(tokens), len(tokens)))
    return documents


def search(corpus_path: str, query: str, top_k: int = 5) -> list[tuple[str, float]]:
    documents = load_corpus(corpus_path)
    if not documents:
        return []
    avg_len = sum(length for _, _, length in documents) / len(documents)
    df: Counter[str] = Counter()
    for _, counts, _ in documents:
        df.update(counts.keys())
    total = len(documents)
    # Tokenise the query and compute each term's IDF once, not once per
    # document: neither depends on the document being scored. Term order
    # (sorted unique terms) and the score arithmetic are unchanged, so
    # rankings and scores are identical to the per-document version.
    query_terms = sorted(set(tokenize(query)))
    idf_by_term = {
        term: math.log(1 + (total - df[term] + 0.5) / (df[term] + 0.5))
        for term in query_terms
    }
    results: list[tuple[str, float]] = []
    for doc_id, counts, length in documents:
        score = 0.0
        for term in query_terms:
            tf = counts.get(term, 0)
            if not tf:
                continue
            idf = idf_by_term[term]
            score += idf * tf * (K1 + 1) / (tf + K1 * (1 - B + B * length / avg_len))
        if score > 0:
            results.append((doc_id, score))
    results.sort(key=lambda item: (-item[1], item[0]))
    # Spec: top_k <= 0 means no results. Clamp instead of slicing with a
    # negative index, which would silently drop results from the end.
    return results[: max(top_k, 0)]


def parse_top_k(arg: str | None) -> int:
    """Spec: missing or non-numeric top_k keeps the default of 5.

    Only an optional sign followed by ASCII digits is numeric (so
    "3.5", "3abc", " 3", "1_0" and "" are non-numeric, matching the
    Rust engine's historical parse_top_k). A numeric value with more
    digits than any corpus could need clamps instead of tripping
    Python's int-string digit limit.
    """
    if arg is None or not re.fullmatch(r"[+-]?[0-9]+", arg):
        return 5
    digits = arg.lstrip("+-").lstrip("0")
    if len(digits) > 15:
        return -(10**15) if arg.startswith("-") else 10**15
    return int(arg)


def main(argv: list[str]) -> int:
    if len(argv) < 3:
        print("usage: engine.py <corpus.tsv> <query> [top_k]", file=sys.stderr)
        return 2
    top_k = parse_top_k(argv[3] if len(argv) > 3 else None)
    for doc_id, score in search(argv[1], argv[2], top_k):
        print(f"{doc_id}\t{score:.6f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
