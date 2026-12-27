"""Repeatable evaluation over a fixed case set.

A case is a dict with:
- ``query``: retrieval query (required)
- ``expected_titles``: document titles that should be retrieved (required)
- ``prediction`` / ``reference``: optional answer pair scored with the
  token precision/recall/F1 and exact-match metrics.

Scoring is deterministic: retrieval order comes from the knowledge base's
stable sort, and aggregation is a plain macro-average, so rerunning the
same cases against the same knowledge base yields the same report.
"""

import re
from collections.abc import Callable

from evaluation.metrics import (
    aggregate,
    exact_match,
    recall_at_k,
    reciprocal_rank,
    token_precision_recall_f1,
)

SearchFn = Callable[[str, int], list[dict]]


def evaluate_case(search: SearchFn, case: dict, top_k: int = 3) -> dict:
    query = str(case.get("query", "")).strip()
    if not query:
        raise ValueError("评测用例 query 不能为空")
    expected = [str(title).strip() for title in case.get("expected_titles", [])]
    expected = [title for title in expected if title]
    if not expected:
        raise ValueError("评测用例 expected_titles 不能为空")
    results = search(query, top_k)
    retrieved_titles = [str(item.get("title", "")) for item in results]
    # Knowledge-base chunks are titled "<document title> · <n>"; map a chunk
    # title back to its document title when it matches an expected title, so
    # cases are written against document titles, not chunk titles.
    def document_title(chunk_title: str) -> str:
        for title in expected:
            if re.fullmatch(rf"{re.escape(title)} · \d+", chunk_title):
                return title
        return chunk_title

    retrieved_documents = [document_title(t) for t in retrieved_titles]
    row = {
        "query": query,
        "expected_titles": expected,
        "retrieved_titles": retrieved_titles,
        "recall_at_k": recall_at_k(retrieved_documents, expected, top_k),
        "reciprocal_rank": reciprocal_rank(retrieved_documents, expected),
        "hit": 1.0 if set(retrieved_documents[:top_k]) & set(expected) else 0.0,
    }
    prediction = case.get("prediction")
    reference = case.get("reference")
    if prediction is not None and reference is not None:
        row["text"] = {
            **token_precision_recall_f1(str(prediction), str(reference)),
            "exact_match": exact_match(str(prediction), str(reference)),
        }
    return row


def evaluate_cases(search: SearchFn, cases: list[dict], top_k: int = 3) -> dict:
    if not cases:
        raise ValueError("评测用例不能为空")
    if (
        isinstance(top_k, bool)
        or not isinstance(top_k, int)
        or not 1 <= top_k <= 100
    ):
        raise ValueError("top_k 必须在 1 到 100 之间")
    rows = [evaluate_case(search, case, top_k=top_k) for case in cases]
    summary = aggregate(
        [
            {
                "recall_at_k": row["recall_at_k"],
                "mrr": row["reciprocal_rank"],
                "hit_rate": row["hit"],
            }
            for row in rows
        ]
    )
    text_rows = [row["text"] for row in rows if "text" in row]
    if text_rows:
        summary["text"] = aggregate(text_rows)
    return {"top_k": top_k, "case_count": len(rows), "summary": summary, "cases": rows}
