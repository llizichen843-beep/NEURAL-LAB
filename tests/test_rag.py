import pytest

from rag.chunking import split_text
from rag.retriever import KnowledgeBase
from rag.vector_store import TfidfStore


def test_split_text_overlap():
    chunks = split_text("abcdefghij", chunk_size=5, overlap=1)
    assert chunks == ["abcde", "efghi", "ij"]


@pytest.mark.parametrize(
    ("chunk_size", "overlap"),
    [(True, 0), (500.5, 80), (float("nan"), 80), (500, True), (500, 80.5)],
)
def test_split_text_rejects_non_integer_sizes(chunk_size, overlap):
    # bool/float/NaN used to slip past the range checks: True became
    # chunk_size 1, NaN crashed with TypeError on slicing.
    with pytest.raises(ValueError):
        split_text("hello world " * 20, chunk_size=chunk_size, overlap=overlap)


def test_knowledge_search():
    kb = KnowledgeBase()
    kb.add_document("AI", "Transformer 使用自注意力机制处理序列。")
    results = kb.search("自注意力机制")
    assert results
    assert "Transformer" in results[0]["text"]


def test_knowledge_base_persists_chunks_and_ids_across_rebuild(tmp_path):
    database_path = tmp_path / "nested" / "neural_lab.db"
    knowledge_base = KnowledgeBase(database_path=str(database_path))

    first_id = knowledge_base.add_document(
        "Transformer 笔记", "Transformer 使用自注意力机制处理序列。"
    )
    # Re-submitting the same title and content is deduplicated
    # instead of storing a second copy.
    duplicate_id = knowledge_base.add_document(
        "Transformer 笔记", "Transformer 使用自注意力机制处理序列。"
    )
    assert duplicate_id == first_id

    rebuilt = KnowledgeBase(database_path=str(database_path))
    results = rebuilt.search("自注意力机制", top_k=10)
    assert [result["chunk_id"] for result in results] == [first_id]

    next_id = rebuilt.add_document("RAG 笔记", "RAG 会先检索证据再生成回答。")
    assert next_id > first_id

    rebuilt_again = KnowledgeBase(database_path=str(database_path))
    rag_results = rebuilt_again.search("检索证据")
    assert rag_results[0]["chunk_id"] == next_id


def test_persistent_store_add_many_is_atomic(tmp_path):
    database_path = tmp_path / "neural_lab.db"
    store = TfidfStore(database_path=str(database_path))

    with pytest.raises(ValueError):
        store.add_many(
            [
                ("有效文档", "这段内容不应在整批失败后残留。"),
                ("无效文档", "   "),
            ]
        )

    rebuilt = TfidfStore(database_path=str(database_path))
    assert rebuilt.search("残留") == []


def test_upsert_updates_document_and_delete_removes_it(tmp_path):
    database_path = tmp_path / "neural_lab.db"
    kb = KnowledgeBase(database_path=str(database_path))

    created = kb.upsert_document("笔记", "旧版本讲的是苹果种植。")
    assert created["status"] == "created"
    unchanged = kb.upsert_document("笔记", "旧版本讲的是苹果种植。")
    assert unchanged["status"] == "unchanged"
    assert unchanged["first_chunk_id"] == created["first_chunk_id"]

    updated = kb.upsert_document("笔记", "新版本讲的是香蕉种植。")
    assert updated["status"] == "updated"
    assert updated["removed_chunks"] == 1
    assert kb.search("苹果") == []
    assert kb.search("香蕉")[0]["chunk_id"] == updated["first_chunk_id"]

    # The replacement, not the old copy, survives a rebuild.
    rebuilt = KnowledgeBase(database_path=str(database_path))
    assert rebuilt.search("苹果") == []
    assert rebuilt.search("香蕉")

    assert rebuilt.delete_document("笔记") == 1
    assert rebuilt.search("香蕉") == []
    assert rebuilt.delete_document("笔记") == 0
    assert KnowledgeBase(database_path=str(database_path)).search("香蕉") == []


def test_upsert_replacing_long_document_leaves_no_stale_chunks():
    kb = KnowledgeBase()
    long_text = "紫色河马在河边散步。" * 120  # spans several chunks
    created = kb.upsert_document("长文档", long_text)
    assert len(created["chunk_ids"]) > 1
    kb.upsert_document("其他文档", "蓝色鲸鱼在海里游泳。")

    updated = kb.upsert_document("长文档", "绿色青蛙在池塘边跳跃。")
    assert updated["status"] == "updated"
    assert updated["removed_chunks"] == len(created["chunk_ids"])
    assert len(updated["chunk_ids"]) == 1
    # Single-character tokens can still match other documents, so
    # check the stale text itself is gone rather than an empty result.
    assert all("紫色河马" not in r["text"] for r in kb.search("紫色河马", top_k=10))
    assert kb.search("绿色青蛙")
    # A different document is untouched by the replacement.
    assert kb.search("蓝色鲸鱼")


def test_delete_document_rejects_empty_title():
    kb = KnowledgeBase()
    with pytest.raises(ValueError):
        kb.delete_document("   ")


@pytest.mark.parametrize("bad_top_k", [2.5, 2.0, True, "2", None])
def test_search_rejects_non_integer_top_k(bad_top_k):
    # The range check alone let floats through to crash in slicing
    # (or silently return [] on an empty store), treated True as 1,
    # and raised TypeError instead of ValueError for str/None.
    store = TfidfStore()
    store.add("甲", "橙子 香蕉")
    with pytest.raises(ValueError):
        store.search("橙子", top_k=bad_top_k)
    with pytest.raises(ValueError):
        TfidfStore().search("橙子", top_k=bad_top_k)
