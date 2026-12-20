from pathlib import Path

from rag.chunking import split_text
from rag.embeddings import build_embedder
from rag.vector_store import TfidfStore


class KnowledgeBase:
    def __init__(
        self,
        store: TfidfStore | None = None,
        database_path: str | Path | None = None,
        embedding_provider: str = "hashing",
        embedding_weight: float = 0.5,
        embedding_dimension: int = 384,
        embedding_base_url: str = "",
        embedding_api_key: str = "",
        embedding_model: str = "",
        embedding_timeout_seconds: float = 30.0,
    ):
        if store is not None and database_path is not None:
            raise ValueError("store 与 database_path 不能同时指定")
        if store is not None:
            self.store = store
        else:
            # Default "hashing": offline subword vectors fused with
            # TF-IDF. "none" restores the pure TF-IDF baseline;
            # "openai_compatible" uses a real embedding model.
            self.store = TfidfStore(
                database_path=database_path,
                embedder=build_embedder(
                    provider=embedding_provider,
                    dimension=embedding_dimension,
                    base_url=embedding_base_url,
                    api_key=embedding_api_key,
                    model=embedding_model,
                    timeout_seconds=embedding_timeout_seconds,
                ),
                embedding_weight=embedding_weight,
            )

    def upsert_document(self, title: str, text: str) -> dict:
        """Add a document, or replace it if the title already exists.

        The title identifies a document: identical re-submissions are
        deduplicated (``"unchanged"``) and changed content replaces
        the old chunks (``"updated"``) instead of piling up copies.
        """

        title = title.strip()
        text = text.strip()
        if not title:
            raise ValueError("文档标题不能为空")
        if not text:
            raise ValueError("文档内容不能为空")
        chunks = split_text(text)
        if not chunks:
            raise ValueError("文档内容不能为空")
        result = self.store.upsert_document(title, chunks)
        return {
            "status": result["status"],
            "title": title,
            "first_chunk_id": result["chunk_ids"][0],
            "chunk_ids": result["chunk_ids"],
            "removed_chunks": result["removed_chunks"],
        }

    def add_document(self, title: str, text: str) -> int:
        return self.upsert_document(title, text)["first_chunk_id"]

    def delete_document(self, title: str) -> int:
        """Delete the document with this title; return chunks removed."""

        title = title.strip()
        if not title:
            raise ValueError("文档标题不能为空")
        return self.store.delete_document(title)

    def search(self, query: str, top_k: int = 3) -> list[dict]:
        query = query.strip()
        if not query:
            raise ValueError("检索查询不能为空")
        return self.store.search(query, top_k=top_k)
