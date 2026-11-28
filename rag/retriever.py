from rag.chunking import split_text
from rag.vector_store import TfidfStore


class KnowledgeBase:
    def __init__(self, store: TfidfStore | None = None):
        self.store = store or TfidfStore()

    def add_document(self, title: str, text: str) -> int:
        chunks = split_text(text)
        first_id = 0
        for index, chunk in enumerate(chunks):
            chunk_id = self.store.add(f"{title} · {index + 1}", chunk)
            if index == 0:
                first_id = chunk_id
        return first_id

    def search(self, query: str, top_k: int = 3) -> list[dict]:
        return self.store.search(query, top_k=top_k)
