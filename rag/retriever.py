from rag.chunking import split_text
from rag.vector_store import TfidfStore


class KnowledgeBase:
    def __init__(self, store: TfidfStore | None = None):
        self.store = store or TfidfStore()

    def add_document(self, title: str, text: str) -> int:
        title = title.strip()
        text = text.strip()
        if not title:
            raise ValueError("文档标题不能为空")
        if not text:
            raise ValueError("文档内容不能为空")
        chunks = split_text(text)
        if not chunks:
            raise ValueError("文档内容不能为空")
        first_id = 0
        for index, chunk in enumerate(chunks):
            chunk_id = self.store.add(f"{title} · {index + 1}", chunk)
            if index == 0:
                first_id = chunk_id
        return first_id

    def search(self, query: str, top_k: int = 3) -> list[dict]:
        query = query.strip()
        if not query:
            raise ValueError("检索查询不能为空")
        return self.store.search(query, top_k=top_k)
