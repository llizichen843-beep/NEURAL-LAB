from rag.chunking import split_text
from rag.retriever import KnowledgeBase


def test_split_text_overlap():
    chunks = split_text("abcdefghij", chunk_size=5, overlap=1)
    assert chunks == ["abcde", "efghi", "ij"]


def test_knowledge_search():
    kb = KnowledgeBase()
    kb.add_document("AI", "Transformer 使用自注意力机制处理序列。")
    results = kb.search("自注意力机制")
    assert results
    assert "Transformer" in results[0]["text"]
