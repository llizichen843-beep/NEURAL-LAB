import pytest
from fastapi.testclient import TestClient

from app.main import app
from evaluation.metrics import (
    aggregate,
    exact_match,
    recall_at_k,
    reciprocal_rank,
    token_precision_recall_f1,
)
from evaluation.runner import evaluate_cases

client = TestClient(app)


def test_token_metrics_boundaries():
    assert token_precision_recall_f1("", "")["f1"] == 1.0
    assert token_precision_recall_f1("hello", "")["f1"] == 0.0
    assert token_precision_recall_f1("", "hello")["f1"] == 0.0
    # Repeated tokens are counted with multiplicity, not as a set.
    scores = token_precision_recall_f1("a a a", "a")
    assert scores["precision"] == round(1 / 3, 4)
    assert scores["recall"] == 1.0


def test_exact_match_normalizes_case_and_punctuation():
    assert exact_match("Hello, World!", "hello world") == 1.0
    assert exact_match("hello", "hello world") == 0.0


def test_retrieval_metrics_deduplicate_titles():
    retrieved = ["A", "A", "B", "C"]
    assert recall_at_k(retrieved, ["B"], 2) == 1.0
    assert reciprocal_rank(retrieved, ["B"]) == 0.5
    assert recall_at_k(retrieved, ["Z"], 3) == 0.0
    assert reciprocal_rank(retrieved, ["Z"]) == 0.0
    assert recall_at_k([], [], 3) == 1.0
    with pytest.raises(ValueError):
        recall_at_k(retrieved, ["A"], 0)


def test_aggregate_macro_average():
    assert aggregate([]) == {}
    assert aggregate([{"f1": 1.0}, {"f1": 0.0}]) == {"f1": 0.5}


def test_runner_is_deterministic_and_validates():
    def fake_search(query, top_k):
        return [{"title": "甲"}, {"title": "乙"}][:top_k]

    cases = [{"query": "q", "expected_titles": ["乙"],
              "prediction": "hello world", "reference": "hello"}]
    first = evaluate_cases(fake_search, cases, top_k=2)
    assert first == evaluate_cases(fake_search, cases, top_k=2)
    assert first["summary"]["recall_at_k"] == 1.0
    assert first["summary"]["mrr"] == 0.5
    assert first["summary"]["text"]["f1"] == 0.6667
    with pytest.raises(ValueError):
        evaluate_cases(fake_search, [])
    with pytest.raises(ValueError):
        evaluate_cases(fake_search, [{"query": " ", "expected_titles": ["甲"]}])


def test_evaluate_endpoint_scores_against_knowledge_base():
    client.post("/documents", json={
        "title": "评测样例文档",
        "text": "量子纠缠是量子力学中的非定域关联现象，评测用例专用文本。",
    })
    response = client.post("/evaluate", json={
        "top_k": 3,
        "cases": [
            {"query": "量子纠缠 非定域关联", "expected_titles": ["评测样例文档"]},
            {"query": "量子纠缠", "expected_titles": ["不存在的文档"]},
        ],
    })
    assert response.status_code == 200
    body = response.json()
    assert body["case_count"] == 2
    assert body["cases"][0]["recall_at_k"] == 1.0
    assert body["cases"][1]["recall_at_k"] == 0.0
    assert body["summary"]["hit_rate"] == 0.5


def test_evaluate_endpoint_embedding_failure_is_502(monkeypatch):
    # /evaluate searches through the same knowledge base as /retrieve,
    # so an embedding provider failure must surface as 502 there too,
    # not as an unhandled 500.
    import app.main as main
    from rag.embeddings import EmbeddingError

    def failing_search(query, top_k=3):
        raise EmbeddingError("embedding provider 请求失败（ConnectError）")

    monkeypatch.setattr(main.knowledge_base, "search", failing_search)
    response = client.post("/evaluate", json={
        "cases": [{"query": "q", "expected_titles": ["甲"]}],
    })
    assert response.status_code == 502
    assert "embedding provider" in response.json()["detail"]


def test_evaluate_endpoint_rejects_invalid_input():
    assert client.post("/evaluate", json={"cases": []}).status_code == 422
    assert client.post("/evaluate", json={
        "cases": [{"query": "q", "expected_titles": []}],
    }).status_code == 422
    assert client.post("/evaluate", json={
        "top_k": 0,
        "cases": [{"query": "q", "expected_titles": ["甲"]}],
    }).status_code == 422


@pytest.mark.parametrize("bad_k", [1.5, 2.0, True, "2", None])
def test_recall_at_k_rejects_non_integer_k(bad_k):
    with pytest.raises(ValueError):
        recall_at_k(["A", "B"], ["B"], bad_k)


@pytest.mark.parametrize("bad_top_k", [2.5, 2.0, True, "2", None])
def test_evaluate_cases_rejects_non_integer_top_k(bad_top_k):
    def fake_search(query, top_k):
        return [{"title": "甲"}]

    cases = [{"query": "q", "expected_titles": ["甲"]}]
    with pytest.raises(ValueError):
        evaluate_cases(fake_search, cases, top_k=bad_top_k)
