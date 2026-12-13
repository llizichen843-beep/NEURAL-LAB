import pytest

from rag.chunking import split_text
from rag.retriever import KnowledgeBase
from rag.vector_store import TfidfStore


def test_split_text_overlap():
    chunks = split_text("abcdefghij", chunk_size=5, overlap=1)
    assert chunks == ["abcde", "efghi", "ij"]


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
    duplicate_id = knowledge_base.add_document(
        "Transformer 笔记", "Transformer 使用自注意力机制处理序列。"
    )
    assert duplicate_id > first_id

    rebuilt = KnowledgeBase(database_path=str(database_path))
    results = rebuilt.search("自注意力机制", top_k=10)
    assert [result["chunk_id"] for result in results] == [
        first_id,
        duplicate_id,
    ]

    next_id = rebuilt.add_document("RAG 笔记", "RAG 会先检索证据再生成回答。")
    assert next_id > duplicate_id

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
