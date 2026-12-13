import math
import re
from collections import Counter
from dataclasses import dataclass
from threading import Lock


def tokenize(text: str) -> list[str]:
    # Keep Chinese character bigrams and English/numeric tokens.
    compact = re.sub(r"\s+", "", text.lower())
    tokens = re.findall(r"[a-z0-9_]+|[\u4e00-\u9fff]", compact)
    bigrams = [
        compact[i : i + 2]
        for i in range(max(0, len(compact) - 1))
        if "\u4e00" <= compact[i] <= "\u9fff"
        and "\u4e00" <= compact[i + 1] <= "\u9fff"
    ]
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
        self._lock = Lock()

    def add(self, title: str, text: str) -> int:
        title = title.strip()
        text = text.strip()
        if not title:
            raise ValueError("文档标题不能为空")
        if not text:
            raise ValueError("文档内容不能为空")
        with self._lock:
            chunk = Chunk(self._next_id, title, text)
            self._next_id += 1
            self.chunks.append(chunk)
            return chunk.chunk_id

    def search(self, query: str, top_k: int = 3) -> list[dict]:
        if not 1 <= top_k <= 100:
            raise ValueError("top_k 必须在 1 到 100 之间")
        query_counts = Counter(tokenize(query))
        if not query_counts:
            return []

        with self._lock:
            chunks = list(self.chunks)
        if not chunks:
            return []

        # Titles are part of the searchable document and receive extra weight.
        documents = []
        for chunk in chunks:
            counts = Counter(tokenize(chunk.text))
            counts.update({term: count * 2 for term, count in Counter(tokenize(chunk.title)).items()})
            documents.append(counts)

        document_frequency = Counter(
            term for counts in documents for term in counts
        )
        total_documents = len(documents)
        scored = []
        for chunk, counts in zip(chunks, documents):
            score = 0.0
            for term, query_count in query_counts.items():
                document_count = counts.get(term, 0)
                if not document_count:
                    continue
                term_frequency = 1 + math.log(document_count)
                inverse_document_frequency = (
                    math.log((total_documents + 1) / (document_frequency[term] + 1))
                    + 1
                )
                query_weight = 1 + math.log(query_count)
                score += term_frequency * inverse_document_frequency * query_weight
            if score > 0:
                # Mild length normalization prevents long chunks from winning
                # merely because they contain more words.
                score /= math.sqrt(max(1, sum(counts.values())))
                scored.append((score, chunk))

        scored.sort(key=lambda item: (-item[0], item[1].chunk_id))
        return [
            {
                "chunk_id": chunk.chunk_id,
                "title": chunk.title,
                "text": chunk.text,
                "score": round(score, 4),
            }
            for score, chunk in scored[:top_k]
        ]
