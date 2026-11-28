import math
import re
from collections import Counter
from dataclasses import dataclass


def tokenize(text: str) -> list[str]:
    # Keep Chinese character bigrams and English/numeric tokens.
    compact = re.sub(r"\s+", "", text.lower())
    tokens = re.findall(r"[a-z0-9_]+|[\u4e00-\u9fff]", compact)
    bigrams = [compact[i:i + 2] for i in range(max(0, len(compact) - 1))
               if "\u4e00" <= compact[i] <= "\u9fff" and "\u4e00" <= compact[i + 1] <= "\u9fff"]
    return tokens + bigrams


@dataclass
class Chunk:
    chunk_id: int
    title: str
    text: str


class TfidfStore:
    """Small in-memory TF-IDF baseline. Data is lost when the process restarts."""

    def __init__(self):
        self.chunks: list[Chunk] = []
        self._next_id = 1

    def add(self, title: str, text: str) -> int:
        chunk = Chunk(self._next_id, title, text)
        self._next_id += 1
        self.chunks.append(chunk)
        return chunk.chunk_id

    def search(self, query: str, top_k: int = 3) -> list[dict]:
        query_terms = set(tokenize(query))
        if not query_terms or not self.chunks:
            return []
        docs = [set(tokenize(chunk.text)) for chunk in self.chunks]
        n = len(docs)
        df = Counter(term for doc in docs for term in doc)
        scored = []
        for chunk, terms in zip(self.chunks, docs):
            common = query_terms & terms
            score = sum((1 + math.log((n + 1) / (df[t] + 1))) for t in common)
            if score > 0:
                scored.append((score, chunk))
        scored.sort(key=lambda item: item[0], reverse=True)
        return [
            {"chunk_id": c.chunk_id, "title": c.title, "text": c.text, "score": round(s, 4)}
            for s, c in scored[:top_k]
        ]
