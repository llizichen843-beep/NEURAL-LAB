from pathlib import Path

from rag.chunking import split_text
from rag.vector_store import TfidfStore


class KnowledgeBase:
    def __init__(
        self,
        store: TfidfStore | None = None,
        database_path: str | Path | None = None,
    ):
        if store is not None and database_path is not None:
            raise ValueError("store 与 database_path 不能同时指定")
        self.store = store or TfidfStore(database_path=database_path)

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
        chunk_ids = self.store.add_many(
            [
                (f"{title} · {index + 1}", chunk)
                for index, chunk in enumerate(chunks)
            ]
        )
        return chunk_ids[0]

    def search(self, query: str, top_k: int = 3) -> list[dict]:
        query = query.strip()
        if not query:
            raise ValueError("检索查询不能为空")
        return self.store.search(query, top_k=top_k)
