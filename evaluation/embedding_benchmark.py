"""Side-by-side embedding comparison scaffold (TF-IDF vs hashing vs real).

This module exists so a *real* corpus can be dropped in later without
rewriting evaluation glue: load a labelled dataset, run each retrieval
variant over exactly the same documents/cases/top_k, and report
recall@k / MRR / hit-rate plus deltas against the TF-IDF baseline.

Honesty boundaries:

- The bundled dataset (``evaluation/data/embedding_synthetic.json``) is
  synthetic and tiny. It only proves the harness and the morphological
  -variant mechanism work; its numbers must not be generalised into a
  retrieval-quality claim.
- ``hashing`` is a deterministic offline subword vector, not a neural
  semantic model.
- ``openai_compatible`` talks to a real embedding endpoint and needs
  ``EMBEDDING_MODEL`` plus ``EMBEDDING_API_KEY`` (or ``LLM_API_KEY``);
  ``EMBEDDING_BASE_URL`` falls back to ``LLM_BASE_URL``. Requesting it
  without that configuration is an explicit error -- never a silent
  fallback to another provider. The provider interface is covered by
  mock-transport tests; it has not been verified against a real
  service in this repository.

Dataset formats
---------------
JSON: ``{"source": "...", "documents": [{"title", "text"}],
"cases": [{"query", "expected_titles": [...]}]}``

JSONL: one record per line, ``{"kind": "document", "title", "text"}``
or ``{"kind": "case", "query", "expected_titles"}``. Records without
``kind`` are classified by their fields (title/text vs query).

See ``docs/EMBEDDING_BENCHMARK.md`` for how to build a real corpus.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from evaluation.runner import evaluate_cases
from rag.embeddings import EmbeddingError, build_embedder
from rag.retriever import KnowledgeBase
from rag.vector_store import TfidfStore

PROVIDERS = ("tfidf", "hashing", "openai_compatible")
_METRICS = ("recall_at_k", "mrr", "hit_rate")


def validate_dataset(documents, cases) -> tuple[list[dict], list[dict]]:
    """Normalise and validate a corpus; raise ValueError on any defect.

    Expected titles must reference real documents -- a typo there would
    silently score every variant 0 on that case and poison the deltas.
    """
    if not isinstance(documents, list) or not documents:
        raise ValueError("documents 不能为空")
    if not isinstance(cases, list) or not cases:
        raise ValueError("cases 不能为空")
    docs: list[dict] = []
    titles: set[str] = set()
    for doc in documents:
        if not isinstance(doc, dict):
            raise ValueError("document 必须是对象")
        # Reject non-strings instead of str()-coercing them: a numeric
        # title/text in a dataset file is a defect, not a document
        # literally titled "123".
        if not isinstance(doc.get("title", ""), str) or not isinstance(
            doc.get("text", ""), str
        ):
            raise ValueError("document title/text 必须是字符串")
        title = doc.get("title", "").strip()
        text = doc.get("text", "").strip()
        if not title or not text:
            raise ValueError("document title/text 不能为空")
        if title in titles:
            raise ValueError(f"重复标题: {title}")
        titles.add(title)
        docs.append({"title": title, "text": text})
    normalised_cases: list[dict] = []
    for case in cases:
        if not isinstance(case, dict):
            raise ValueError("case 必须是对象")
        if not isinstance(case.get("query", ""), str):
            raise ValueError("case query 必须是字符串")
        query = case.get("query", "").strip()
        raw_expected = case.get("expected_titles", [])
        # A bare string here used to be iterated character by
        # character ("甲乙" silently became expected titles 甲 and
        # 乙), a dict silently became its keys, and a number/None
        # raised TypeError past main()'s ValueError handling.
        if not isinstance(raw_expected, list) or not all(
            isinstance(t, str) for t in raw_expected
        ):
            raise ValueError("case expected_titles 必须是字符串列表")
        expected = [t.strip() for t in raw_expected]
        expected = [t for t in expected if t]
        if not query or not expected:
            raise ValueError("case query/expected_titles 不能为空")
        if len(set(expected)) != len(expected):
            raise ValueError(f"expected_titles 重复: {query}")
        missing = [t for t in expected if t not in titles]
        if missing:
            raise ValueError(f"expected_titles 不存在于语料: {missing}")
        normalised_cases.append(
            {"query": query, "expected_titles": expected}
        )
    return docs, normalised_cases


def load_dataset(path: str | Path) -> dict:
    """Load a .json or .jsonl dataset and validate it."""
    path = Path(path)
    text = path.read_text(encoding="utf-8")
    if path.suffix == ".jsonl":
        documents, cases = [], []
        for lineno, line in enumerate(text.splitlines(), start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"第 {lineno} 行不是有效 JSON") from exc
            if not isinstance(record, dict):
                raise ValueError(f"第 {lineno} 行必须是 JSON 对象")
            kind = record.get("kind")
            if kind == "document" or (kind is None and "title" in record):
                documents.append(
                    {"title": record.get("title", ""), "text": record.get("text", "")}
                )
            elif kind == "case" or (kind is None and "query" in record):
                cases.append(
                    {
                        "query": record.get("query", ""),
                        "expected_titles": record.get("expected_titles", []),
                    }
                )
            else:
                raise ValueError(f"第 {lineno} 行 kind 未知: {kind!r}")
        docs, normalised = validate_dataset(documents, cases)
        return {"documents": docs, "cases": normalised, "source": f"jsonl:{path.name}"}
    try:
        payload = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError("数据集不是有效 JSON") from exc
    if not isinstance(payload, dict):
        raise ValueError("JSON 数据集必须是对象")
    docs, normalised = validate_dataset(
        payload.get("documents"), payload.get("cases")
    )
    return {
        "documents": docs,
        "cases": normalised,
        "source": str(payload.get("source", f"json:{path.name}")),
    }


def _build_embedder(provider: str, *, dimension: int, env) -> object | None:
    if provider == "tfidf":
        return None
    if provider == "hashing":
        return build_embedder(provider="hashing", dimension=dimension)
    # openai_compatible: explicit config or explicit failure.
    model = (env.get("EMBEDDING_MODEL") or "").strip()
    api_key = (
        env.get("EMBEDDING_API_KEY") or env.get("LLM_API_KEY") or ""
    ).strip()
    base_url = (
        env.get("EMBEDDING_BASE_URL") or env.get("LLM_BASE_URL") or ""
    ).strip()
    if not model or not api_key or not base_url:
        raise ValueError(
            "openai_compatible 需要 EMBEDDING_MODEL、"
            "EMBEDDING_API_KEY（或 LLM_API_KEY）与 "
            "EMBEDDING_BASE_URL（或 LLM_BASE_URL）；未配置时不静默回退"
        )
    return build_embedder(
        provider="openai_compatible",
        dimension=dimension,
        base_url=base_url,
        api_key=api_key,
        model=model,
    )


def run_comparison(
    documents,
    cases,
    *,
    providers=("tfidf", "hashing"),
    top_k: int = 3,
    embedding_weight: float = 0.5,
    embedding_dimension: int = 384,
    source: str = "unspecified",
    env=None,
) -> dict:
    """Run each provider over the identical corpus and diff vs baseline.

    The baseline is ``tfidf`` when present, else the first provider.
    Every variant gets a fresh in-memory knowledge base built from the
    same documents, so no variant can inherit another's state.
    """
    docs, normalised_cases = validate_dataset(documents, cases)
    providers = [str(p).strip() for p in providers]
    if not providers or any(not p for p in providers):
        raise ValueError("providers 不能为空")
    unknown = [p for p in providers if p not in PROVIDERS]
    if unknown:
        raise ValueError(f"未知 provider: {unknown}（可选 {list(PROVIDERS)}）")
    if len(set(providers)) != len(providers):
        raise ValueError("providers 重复")
    if not 0.0 <= embedding_weight <= 1.0:
        raise ValueError("embedding_weight 必须在 0 到 1 之间")
    env = os.environ if env is None else env

    variants: dict[str, dict] = {}
    for provider in providers:
        embedder = _build_embedder(
            provider, dimension=embedding_dimension, env=env
        )
        kb = KnowledgeBase(
            store=TfidfStore(
                embedder=embedder, embedding_weight=embedding_weight
            )
        )
        for doc in docs:
            kb.add_document(doc["title"], doc["text"])
        result = evaluate_cases(kb.search, normalised_cases, top_k=top_k)
        variants[provider] = {
            "summary": result["summary"],
            "cases": result["cases"],
        }

    baseline = "tfidf" if "tfidf" in variants else providers[0]
    base_summary = variants[baseline]["summary"]
    deltas = {
        name: {
            metric: round(
                variant["summary"].get(metric, 0.0)
                - base_summary.get(metric, 0.0),
                4,
            )
            for metric in _METRICS
        }
        for name, variant in variants.items()
    }
    return {
        "source": source,
        "document_count": len(docs),
        "case_count": len(normalised_cases),
        "top_k": top_k,
        "embedding_weight": embedding_weight,
        "baseline": baseline,
        "variants": variants,
        "deltas_vs_baseline": deltas,
    }


def format_markdown(report: dict) -> str:
    top_k = report["top_k"]
    lines = [
        "# Embedding 对照报告",
        "",
        f"- 数据来源: {report['source']}",
        f"- 文档 {report['document_count']} 篇，用例 {report['case_count']} 条，"
        f"top_k={top_k}，embedding_weight={report['embedding_weight']}",
        f"- 基线: {report['baseline']}",
        "",
        f"| provider | recall@{top_k} | MRR | hit_rate | "
        f"Δrecall | ΔMRR | Δhit |",
        "|---|---|---|---|---|---|---|",
    ]
    for name, variant in report["variants"].items():
        s = variant["summary"]
        d = report["deltas_vs_baseline"][name]
        lines.append(
            f"| {name} | {s.get('recall_at_k', 0):.4f} | {s.get('mrr', 0):.4f} "
            f"| {s.get('hit_rate', 0):.4f} | {d['recall_at_k']:+.4f} "
            f"| {d['mrr']:+.4f} | {d['hit_rate']:+.4f} |"
        )
    lines += [
        "",
        "> 合成/小样本数据只验证机制，不能推广为检索质量结论；"
        "hashing 是离线子词向量、不是神经语义模型；"
        "真实语料与真实模型结论须以真实数据集复跑为准。",
        "",
    ]
    return "\n".join(lines)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="TF-IDF / hashing / openai_compatible embedding 对照"
    )
    parser.add_argument("--dataset", required=True, help=".json 或 .jsonl 数据集")
    parser.add_argument(
        "--providers",
        default="tfidf,hashing",
        help="逗号分隔，可选 tfidf,hashing,openai_compatible",
    )
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--embedding-weight", type=float, default=0.5)
    parser.add_argument("--embedding-dimension", type=int, default=384)
    parser.add_argument("--output", help="JSON 报告输出路径")
    parser.add_argument("--markdown-output", help="Markdown 报告输出路径")
    args = parser.parse_args(argv)
    try:
        dataset = load_dataset(args.dataset)
        report = run_comparison(
            dataset["documents"],
            dataset["cases"],
            providers=[p for p in args.providers.split(",") if p.strip()],
            top_k=args.top_k,
            embedding_weight=args.embedding_weight,
            embedding_dimension=args.embedding_dimension,
            source=dataset["source"],
        )
    except (ValueError, EmbeddingError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    markdown = format_markdown(report)
    if args.output:
        Path(args.output).write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
    if args.markdown_output:
        Path(args.markdown_output).write_text(markdown, encoding="utf-8")
    print(markdown)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
