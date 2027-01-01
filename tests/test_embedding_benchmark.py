import json

import pytest

from evaluation.embedding_benchmark import (
    format_markdown,
    load_dataset,
    main,
    run_comparison,
    validate_dataset,
)

DOCS = [
    {"title": "Retrieval", "text": "The retriever ranks documents by relevance scores."},
    {"title": "Cooking", "text": "Simmer tomatoes with basil and garlic for dinner."},
    {"title": "Running", "text": "Morning runners train along the river path."},
    {"title": "Vectors", "text": "向量检索使用余弦相似度对文档排序。"},
]
CASES = [
    {"query": "retrieval ranking", "expected_titles": ["Retrieval"]},
    {"query": "runner training", "expected_titles": ["Running"]},
    {"query": "向量检索排序", "expected_titles": ["Vectors"]},
]


def test_run_comparison_reports_variants_and_deltas_vs_tfidf():
    report = run_comparison(DOCS, CASES, providers=["tfidf", "hashing"], top_k=3)
    assert report["document_count"] == 4
    assert report["case_count"] == 3
    assert report["baseline"] == "tfidf"
    assert set(report["variants"]) == {"tfidf", "hashing"}
    hashing = report["variants"]["hashing"]["summary"]
    assert hashing["recall_at_k"] == 1.0
    delta = report["deltas_vs_baseline"]["hashing"]
    assert delta["recall_at_k"] == round(
        hashing["recall_at_k"]
        - report["variants"]["tfidf"]["summary"]["recall_at_k"],
        4,
    )
    assert report["deltas_vs_baseline"]["tfidf"]["recall_at_k"] == 0.0


def test_run_comparison_rejects_unknown_or_duplicate_providers():
    with pytest.raises(ValueError, match="未知 provider"):
        run_comparison(DOCS, CASES, providers=["bogus"])
    with pytest.raises(ValueError, match="重复"):
        run_comparison(DOCS, CASES, providers=["hashing", "hashing"])
    with pytest.raises(ValueError, match="不能为空"):
        run_comparison(DOCS, CASES, providers=[])


def test_validate_dataset_rejects_bad_corpus():
    with pytest.raises(ValueError, match="重复标题"):
        validate_dataset(DOCS + [DOCS[0]], CASES)
    with pytest.raises(ValueError, match="不存在"):
        validate_dataset(DOCS, [{"query": "x", "expected_titles": ["Nope"]}])
    with pytest.raises(ValueError, match="不能为空"):
        validate_dataset([], CASES)
    with pytest.raises(ValueError, match="不能为空"):
        validate_dataset(DOCS, [])
    with pytest.raises(ValueError, match="不能为空"):
        validate_dataset([{"title": "A", "text": "  "}], CASES)
    with pytest.raises(ValueError, match="重复"):
        validate_dataset(
            DOCS, [{"query": "x", "expected_titles": ["Cooking", "Cooking"]}]
        )


@pytest.mark.parametrize(
    "expected_titles",
    # A bare string was iterated per character, a dict became its
    # keys, and a number/None raised TypeError instead of ValueError.
    ["Cooking", {"Cooking": 1}, 123, None, [123], [None]],
)
def test_validate_dataset_rejects_non_list_expected_titles(expected_titles):
    with pytest.raises(ValueError, match="expected_titles"):
        validate_dataset(
            DOCS, [{"query": "x", "expected_titles": expected_titles}]
        )


def test_validate_dataset_rejects_non_string_fields():
    with pytest.raises(ValueError, match="title/text"):
        validate_dataset([{"title": 123, "text": "x"}], CASES)
    with pytest.raises(ValueError, match="title/text"):
        validate_dataset([{"title": "A", "text": 456}], CASES)
    with pytest.raises(ValueError, match="query"):
        validate_dataset(DOCS, [{"query": 123, "expected_titles": ["Cooking"]}])


def test_load_dataset_json_and_jsonl(tmp_path):
    payload = {"documents": DOCS, "cases": CASES, "source": "synthetic-test"}
    json_path = tmp_path / "data.json"
    json_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    loaded = load_dataset(json_path)
    assert loaded["documents"] == DOCS
    assert loaded["source"] == "synthetic-test"

    jsonl_path = tmp_path / "data.jsonl"
    lines = [json.dumps({"kind": "document", **d}, ensure_ascii=False) for d in DOCS]
    lines += [json.dumps({"kind": "case", **c}, ensure_ascii=False) for c in CASES]
    jsonl_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    loaded = load_dataset(jsonl_path)
    assert loaded["documents"] == DOCS
    assert loaded["cases"] == CASES


def test_load_dataset_rejects_malformed_with_line_number(tmp_path):
    path = tmp_path / "bad.jsonl"
    path.write_text('{"kind": "document", "title": "A", "text": "x"}\nnot json\n')
    with pytest.raises(ValueError, match="第 2 行"):
        load_dataset(path)
    path2 = tmp_path / "bad.json"
    path2.write_text('{"documents": []}')
    with pytest.raises(ValueError):
        load_dataset(path2)


def test_bundled_synthetic_dataset_runs_and_is_labeled_synthetic():
    from pathlib import Path

    path = (
        Path(__file__).resolve().parents[1]
        / "evaluation"
        / "data"
        / "embedding_synthetic.json"
    )
    dataset = load_dataset(path)
    assert "synthetic" in dataset["source"]
    report = run_comparison(
        dataset["documents"],
        dataset["cases"],
        providers=["tfidf", "hashing"],
        top_k=3,
        source=dataset["source"],
    )
    assert report["source"] == dataset["source"]
    assert report["variants"]["hashing"]["summary"]["recall_at_k"] == 1.0
    assert (
        report["variants"]["hashing"]["summary"]["recall_at_k"]
        >= report["variants"]["tfidf"]["summary"]["recall_at_k"]
    )


def test_format_markdown_includes_table_deltas_and_caveat():
    report = run_comparison(
        DOCS, CASES, providers=["tfidf", "hashing"], source="synthetic-test"
    )
    md = format_markdown(report)
    assert "| tfidf |" in md
    assert "| hashing |" in md
    assert "synthetic-test" in md
    assert "不能推广" in md


def test_cli_writes_json_and_markdown(tmp_path, capsys):
    dataset = tmp_path / "data.json"
    dataset.write_text(
        json.dumps(
            {"documents": DOCS, "cases": CASES, "source": "synthetic-cli"},
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    out = tmp_path / "report.json"
    md_out = tmp_path / "report.md"
    code = main(
        [
            "--dataset",
            str(dataset),
            "--providers",
            "tfidf,hashing",
            "--output",
            str(out),
            "--markdown-output",
            str(md_out),
        ]
    )
    assert code == 0
    report = json.loads(out.read_text(encoding="utf-8"))
    assert report["variants"]["hashing"]["summary"]["recall_at_k"] == 1.0
    assert "hashing" in md_out.read_text(encoding="utf-8")
    assert "hashing" in capsys.readouterr().out


def test_cli_openai_without_config_fails_explicitly_without_key_leak(
    tmp_path, monkeypatch, capsys
):
    for var in (
        "EMBEDDING_MODEL",
        "EMBEDDING_API_KEY",
        "EMBEDDING_BASE_URL",
        "LLM_API_KEY",
        "LLM_BASE_URL",
    ):
        monkeypatch.delenv(var, raising=False)
    dataset = tmp_path / "data.json"
    dataset.write_text(
        json.dumps({"documents": DOCS, "cases": CASES}, ensure_ascii=False),
        encoding="utf-8",
    )
    code = main(
        ["--dataset", str(dataset), "--providers", "tfidf,openai_compatible"]
    )
    assert code == 2
    err = capsys.readouterr().err
    assert "EMBEDDING_MODEL" in err
