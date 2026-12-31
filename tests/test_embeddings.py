import math

import httpx
import pytest

from evaluation.runner import evaluate_cases
from rag.embeddings import (
    EmbeddingError,
    HashingEmbedder,
    OpenAICompatibleEmbedder,
    build_embedder,
    cosine_similarity,
)
from rag.retriever import KnowledgeBase
from rag.vector_store import TfidfStore


def test_hashing_embedder_is_deterministic_normalized_and_offline():
    embedder = HashingEmbedder(dimension=128)
    first, second = embedder.embed(["向量检索系统", "向量检索系统"])
    assert first == second
    assert len(first) == 128
    assert math.isclose(math.sqrt(sum(v * v for v in first)), 1.0, abs_tol=1e-9)
    assert embedder.name == "hashing"
    assert embedder.dimension == 128


def test_hashing_embedder_subword_similarity_beats_unrelated():
    embedder = HashingEmbedder()
    query, related, unrelated = embedder.embed(
        [
            "retrieval ranking",
            "The retriever ranks documents by relevance.",
            "Simmer tomatoes with basil and garlic for dinner.",
        ]
    )
    assert cosine_similarity(query, related) > cosine_similarity(
        query, unrelated
    )
    assert cosine_similarity(query, related) > 0.1


def test_cosine_similarity_is_scale_invariant_at_float_extremes():
    # Squaring raw components overflowed/underflowed: identical huge
    # vectors scored nan and identical tiny vectors scored 0.0.
    assert cosine_similarity([1e308, 1e308], [1e308, 1e308]) == pytest.approx(1.0)
    assert cosine_similarity([1e-200, 1e-200], [1e-200, 1e-200]) == pytest.approx(1.0)
    assert cosine_similarity([1e308, 1e308], [1e-308, 1e-308]) == pytest.approx(1.0)
    assert cosine_similarity([1e308, 0.0], [0.0, 1e308]) == 0.0
    assert cosine_similarity([1e308, -1e308], [-1e308, 1e308]) == pytest.approx(-1.0)
    assert cosine_similarity([0.0, 0.0], [1e308, 1e308]) == 0.0


def test_cosine_similarity_rejects_non_finite_components():
    with pytest.raises(EmbeddingError):
        cosine_similarity([float("inf"), 1.0], [1.0, 1.0])
    with pytest.raises(EmbeddingError):
        cosine_similarity([1.0, 1.0], [float("nan"), 1.0])


def test_hashing_embedder_rejects_bad_dimension_and_empty_batch_is_empty():
    with pytest.raises(ValueError):
        HashingEmbedder(dimension=4)
    # Float dimensions pass a bare range check and used to crash
    # inside embed() when sizing the vector.
    for bad_dimension in (384.0, 16.5, "384", True):
        with pytest.raises(ValueError):
            HashingEmbedder(dimension=bad_dimension)
    assert HashingEmbedder().embed([]) == []
    assert HashingEmbedder().embed(["   "]) == [[0.0] * 384]


def test_hybrid_search_finds_morphological_variant_tfidf_misses():
    store = TfidfStore(embedder=HashingEmbedder(), embedding_weight=0.5)
    store.add("Notes", "The retriever ranks documents by relevance.")
    store.add("Cooking", "Simmer tomatoes with basil and garlic.")
    results = store.search("retrieval ranking")
    assert results
    assert results[0]["title"] == "Notes"
    assert results[0]["retrieval"] == "hybrid"
    assert results[0]["embedding_score"] > 0
    assert "tfidf_score" in results[0]


def test_no_embedder_preserves_pure_tfidf_scores_and_shape():
    plain = TfidfStore()
    plain.add("AI", "Transformer 使用自注意力机制处理序列。")
    plain.add("Cooking", "番茄和罗勒一起炖煮。")
    results = plain.search("自注意力机制")
    assert results[0]["title"] == "AI"
    assert results[0]["retrieval"] == "tfidf"
    assert results[0]["embedding_score"] is None
    assert results[0]["score"] == results[0]["tfidf_score"]


def test_zero_embedding_weight_matches_tfidf_ranking():
    docs = [
        ("A", "向量检索使用余弦相似度排序。"),
        ("B", "向量数据库保存文档片段。"),
        ("C", "今天的天气晴朗适合跑步。"),
    ]
    plain = TfidfStore()
    weighted = TfidfStore(embedder=HashingEmbedder(), embedding_weight=0.0)
    for title, text in docs:
        plain.add(title, text)
        weighted.add(title, text)
    assert [r["title"] for r in weighted.search("向量检索", top_k=3)] == [
        r["title"] for r in plain.search("向量检索", top_k=3)
    ]


def test_store_rejects_invalid_embedding_weight():
    with pytest.raises(ValueError):
        TfidfStore(embedder=HashingEmbedder(), embedding_weight=1.5)
    # True would silently mean weight 1.0; a string crashed the
    # range comparison with TypeError instead of ValueError.
    for bad_weight in (True, "0.5", float("nan")):
        with pytest.raises(ValueError):
            TfidfStore(embedder=HashingEmbedder(), embedding_weight=bad_weight)
    for bad_minimum in (True, "0.08", float("nan")):
        with pytest.raises(ValueError):
            TfidfStore(embedding_min_similarity=bad_minimum)
    # Plain int weights remain valid and normalize to float.
    assert TfidfStore(embedding_weight=1).embedding_weight == 1.0


def test_openai_embedder_rejects_non_finite_timeout():
    # NaN slips past a plain <= 0 check; inf disables the timeout.
    for bad_timeout in (float("nan"), float("inf"), "30", True, 0):
        with pytest.raises(ValueError):
            OpenAICompatibleEmbedder(
                base_url="https://example.test/v1",
                api_key="x",
                model="m",
                timeout_seconds=bad_timeout,
            )


class _FailingEmbedder:
    name = "failing"
    dimension = 8

    def embed(self, texts):
        raise EmbeddingError("provider unavailable")


def test_embedding_failure_is_explicit_not_silent_fallback():
    store = TfidfStore(embedder=_FailingEmbedder())
    store.add("AI", "Transformer 使用自注意力机制。")
    with pytest.raises(EmbeddingError):
        store.search("自注意力")


def test_openai_compatible_embedder_orders_by_index_and_sends_auth():
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["auth"] = request.headers.get("authorization")
        seen["url"] = str(request.url)
        return httpx.Response(
            200,
            json={
                "data": [
                    {"index": 1, "embedding": [0.0, 1.0]},
                    {"index": 0, "embedding": [1.0, 0.0]},
                ]
            },
        )

    embedder = OpenAICompatibleEmbedder(
        base_url="https://example.test/v1",
        api_key="secret-key",
        model="embed-model",
        transport=httpx.MockTransport(handler),
    )
    vectors = embedder.embed(["first", "second"])
    assert vectors == [[1.0, 0.0], [0.0, 1.0]]
    assert seen["auth"] == "Bearer secret-key"
    assert seen["url"].endswith("/embeddings")
    assert embedder.dimension == 2


def test_openai_compatible_embedder_error_does_not_leak_key_or_body():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, text="upstream secret detail")

    embedder = OpenAICompatibleEmbedder(
        base_url="https://example.test/v1",
        api_key="secret-key",
        model="embed-model",
        transport=httpx.MockTransport(handler),
    )
    with pytest.raises(EmbeddingError) as excinfo:
        embedder.embed(["hello"])
    assert "secret-key" not in str(excinfo.value)
    assert "upstream secret detail" not in str(excinfo.value)


def test_openai_compatible_embedder_rejects_dimension_mismatch():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "data": [
                    {"index": 0, "embedding": [1.0, 0.0]},
                    {"index": 1, "embedding": [1.0, 0.0, 0.0]},
                ]
            },
        )

    embedder = OpenAICompatibleEmbedder(
        base_url="https://example.test/v1",
        api_key="k",
        model="m",
        transport=httpx.MockTransport(handler),
    )
    with pytest.raises(EmbeddingError):
        embedder.embed(["a", "b"])


def test_build_embedder_modes():
    assert build_embedder(provider="none") is None
    assert isinstance(build_embedder(provider="hashing"), HashingEmbedder)
    with pytest.raises(ValueError):
        build_embedder(provider="openai_compatible", model="", api_key="")
    with pytest.raises(ValueError):
        build_embedder(provider="bogus")


def test_knowledge_base_defaults_to_hybrid_and_can_disable():
    hybrid = KnowledgeBase()
    assert hybrid.store.embedder is not None
    plain = KnowledgeBase(embedding_provider="none")
    assert plain.store.embedder is None


def test_hybrid_vs_tfidf_on_small_synthetic_evaluation():
    """6 docs / 4 queries, synthetic only -- not a quality claim."""
    docs = [
        ("Retrieval", "The retriever ranks documents by relevance scores."),
        ("Cooking", "Simmer tomatoes with basil and garlic for dinner."),
        ("Running", "Morning runners train along the river path."),
        ("Gardening", "Gardeners prune roses in early spring."),
        ("Vectors", "向量检索使用余弦相似度对文档排序。"),
        ("Weather", "明天青岛晴间多云，北风三到四级。"),
    ]
    cases = [
        {"query": "retrieval ranking", "expected_titles": ["Retrieval"]},
        {"query": "runner training", "expected_titles": ["Running"]},
        {"query": "向量检索排序", "expected_titles": ["Vectors"]},
        {"query": "青岛天气", "expected_titles": ["Weather"]},
    ]

    def build(embedder):
        kb = KnowledgeBase(
            store=TfidfStore(embedder=embedder, embedding_weight=0.5)
        )
        for title, text in docs:
            kb.add_document(title, text)
        return kb

    tfidf = evaluate_cases(build(None).search, cases, top_k=3)
    hybrid = evaluate_cases(build(HashingEmbedder()).search, cases, top_k=3)
    assert hybrid["summary"]["recall_at_k"] >= tfidf["summary"]["recall_at_k"]
    assert hybrid["summary"]["recall_at_k"] == 1.0


def test_openai_compatible_embedder_invalid_url_is_embedding_error():
    # httpx.InvalidURL is not an HTTPError subclass; a malformed
    # base_url (or proxy env) must not escape as a raw traceback.
    embedder = OpenAICompatibleEmbedder(
        base_url="http://[::1",
        api_key="secret-key",
        model="m",
    )
    with pytest.raises(EmbeddingError) as excinfo:
        embedder.embed(["hello"])
    assert "secret-key" not in str(excinfo.value)
