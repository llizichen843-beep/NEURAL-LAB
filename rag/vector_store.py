import math
import re
import sqlite3
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from threading import Lock

from rag.embeddings import Embedder, EmbeddingError, cosine_similarity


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
    """TF-IDF store with optional embedding fusion and SQLite persistence.

    Without an ``embedder`` (or with ``embedding_weight=0``) search is
    exactly the original TF-IDF baseline. With one, the TF-IDF score
    (max-normalized) and the embedding cosine similarity are fused
    as ``(1-w) * tfidf + w * cosine``; embedding-only candidates
    must clear ``embedding_min_similarity`` so hash collisions do
    not surface unrelated chunks. Provider failures propagate as
    ``EmbeddingError`` -- there is no silent fallback to TF-IDF.

    Without ``database_path`` the store remains purely in memory, preserving
    the lightweight behavior used by isolated tests and experiments. With a
    path, chunks are stored in the same SQLite database as conversation
    memory and restored in ID order whenever the store is rebuilt.
    """

    def __init__(
        self,
        database_path: str | Path | None = None,
        embedder: Embedder | None = None,
        embedding_weight: float = 0.5,
        embedding_min_similarity: float = 0.08,
    ):
        # bool is an int subclass: True would silently mean weight
        # 1.0 (pure embedding, TF-IDF ignored); strings crash the
        # range comparison with TypeError instead of ValueError.
        if (
            isinstance(embedding_weight, bool)
            or not isinstance(embedding_weight, (int, float))
            or not 0.0 <= embedding_weight <= 1.0
        ):
            raise ValueError("embedding_weight 必须在 0 到 1 之间")
        if (
            isinstance(embedding_min_similarity, bool)
            or not isinstance(embedding_min_similarity, (int, float))
            or not -1.0 <= embedding_min_similarity <= 1.0
        ):
            raise ValueError("embedding_min_similarity 必须在 -1 到 1 之间")
        self.embedder = embedder
        self.embedding_weight = float(embedding_weight)
        self.embedding_min_similarity = float(embedding_min_similarity)
        if isinstance(database_path, str):
            database_path = database_path.strip()
            if not database_path:
                raise ValueError("database_path 不能为空")
        self.database_path = (
            str(database_path).strip() if database_path is not None else None
        )
        if self.database_path == "":
            raise ValueError("database_path 不能为空")
        self.chunks: list[Chunk] = []
        self._next_id = 1
        self._lock = Lock()
        self._memory_connection: sqlite3.Connection | None = None

        if self.database_path is not None:
            if self.database_path != ":memory:":
                Path(self.database_path).parent.mkdir(
                    parents=True, exist_ok=True
                )
            with self._connect() as conn:
                conn.execute(
                    """CREATE TABLE IF NOT EXISTS knowledge_chunks (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        title TEXT NOT NULL,
                        text TEXT NOT NULL,
                        created_at DATETIME DEFAULT CURRENT_TIMESTAMP
                    )"""
                )
                self.chunks = self._load_chunks(conn)
            if self.chunks:
                self._next_id = self.chunks[-1].chunk_id + 1

    def _connect(self) -> sqlite3.Connection:
        if self.database_path is None:
            raise RuntimeError("内存模式没有 SQLite 连接")
        if self.database_path == ":memory:":
            # Each new connection would see a different empty database, so
            # keep one connection for the lifetime of this store instance.
            if self._memory_connection is None:
                self._memory_connection = sqlite3.connect(
                    self.database_path,
                    timeout=30,
                    check_same_thread=False,
                )
            return self._memory_connection
        return sqlite3.connect(
            self.database_path,
            timeout=30,
            check_same_thread=False,
        )

    @staticmethod
    def _load_chunks(conn: sqlite3.Connection) -> list[Chunk]:
        rows = conn.execute(
            "SELECT id, title, text FROM knowledge_chunks ORDER BY id"
        ).fetchall()
        return [
            Chunk(chunk_id=row[0], title=row[1], text=row[2]) for row in rows
        ]

    def _refresh_locked(self) -> None:
        """Reload persisted chunks while ``self._lock`` is held."""

        if self.database_path is None:
            return
        with self._connect() as conn:
            self.chunks = self._load_chunks(conn)
        if self.chunks:
            self._next_id = max(
                self._next_id, self.chunks[-1].chunk_id + 1
            )

    @staticmethod
    def _validate_chunk(title: str, text: str) -> tuple[str, str]:
        title = title.strip()
        text = text.strip()
        if not title:
            raise ValueError("文档标题不能为空")
        if not text:
            raise ValueError("文档内容不能为空")
        return title, text

    def add(self, title: str, text: str) -> int:
        return self.add_many([(title, text)])[0]

    def add_many(self, chunks: list[tuple[str, str]]) -> list[int]:
        """Add chunks atomically and return their stable IDs.

        Validation happens before any write. In persistent mode all inserts
        share one SQLite transaction, so a document split into several
        chunks cannot leave a partial document behind if a later insert
        fails.
        """

        validated = [
            self._validate_chunk(title, text) for title, text in chunks
        ]
        if not validated:
            return []

        with self._lock:
            if self.database_path is None:
                added = []
                for title, text in validated:
                    chunk = Chunk(self._next_id, title, text)
                    self._next_id += 1
                    added.append(chunk)
                self.chunks.extend(added)
                return [chunk.chunk_id for chunk in added]

            added_ids: list[int] = []
            with self._connect() as conn:
                for title, text in validated:
                    cursor = conn.execute(
                        "INSERT INTO knowledge_chunks(title, text) VALUES (?, ?)",
                        (title, text),
                    )
                    added_ids.append(cursor.lastrowid)

            # Refresh after the transaction commits so the in-memory view
            # also includes chunks written by another store instance.
            self._refresh_locked()
            return added_ids

    @staticmethod
    def _document_chunks(chunks: list[Chunk], title: str) -> list[Chunk]:
        """Chunks belonging to document ``title``, in chunk order.

        A document's chunks are titled ``"<title> · <n>"`` with ``n``
        starting at 1. Matching the full pattern (rather than a prefix)
        keeps a document literally titled e.g. ``"笔记 · 2"`` distinct
        from chunk 2 of ``"笔记"``.
        """

        pattern = re.compile(rf"^{re.escape(title)} · (\d+)$")
        matched = []
        for chunk in chunks:
            match = pattern.match(chunk.title)
            if match:
                matched.append((int(match.group(1)), chunk.chunk_id, chunk))
        matched.sort(key=lambda item: (item[0], item[1]))
        return [chunk for _, _, chunk in matched]

    def upsert_document(self, title: str, chunk_texts: list[str]) -> dict:
        """Insert or replace a whole document, keyed by its title.

        Re-submitting identical content is a no-op (``"unchanged"``)
        instead of creating duplicate chunks. Submitting different
        content under an existing title atomically replaces all of its
        old chunks (``"updated"``), so stale chunks from a longer
        earlier version cannot survive. A new title is ``"created"``.
        Duplicates left by older versions under the same title are
        collapsed by the same replacement.
        """

        title = title.strip()
        if not title:
            raise ValueError("文档标题不能为空")
        validated = [
            self._validate_chunk(f"{title} · {index + 1}", text)
            for index, text in enumerate(chunk_texts)
        ]
        if not validated:
            raise ValueError("文档内容不能为空")
        new_texts = [text for _, text in validated]

        with self._lock:
            if self.database_path is None:
                existing = self._document_chunks(self.chunks, title)
                if [chunk.text for chunk in existing] == new_texts and [
                    chunk.title for chunk in existing
                ] == [chunk_title for chunk_title, _ in validated]:
                    return {
                        "status": "unchanged",
                        "chunk_ids": [chunk.chunk_id for chunk in existing],
                        "removed_chunks": 0,
                    }
                removed_ids = {chunk.chunk_id for chunk in existing}
                self.chunks = [
                    chunk
                    for chunk in self.chunks
                    if chunk.chunk_id not in removed_ids
                ]
                added = []
                for chunk_title, text in validated:
                    chunk = Chunk(self._next_id, chunk_title, text)
                    self._next_id += 1
                    added.append(chunk)
                self.chunks.extend(added)
                return {
                    "status": "updated" if existing else "created",
                    "chunk_ids": [chunk.chunk_id for chunk in added],
                    "removed_chunks": len(existing),
                }

            with self._connect() as conn:
                existing = self._document_chunks(
                    self._load_chunks(conn), title
                )
                if [chunk.text for chunk in existing] == new_texts and [
                    chunk.title for chunk in existing
                ] == [chunk_title for chunk_title, _ in validated]:
                    result = {
                        "status": "unchanged",
                        "chunk_ids": [chunk.chunk_id for chunk in existing],
                        "removed_chunks": 0,
                    }
                else:
                    conn.executemany(
                        "DELETE FROM knowledge_chunks WHERE id = ?",
                        [(chunk.chunk_id,) for chunk in existing],
                    )
                    added_ids = []
                    for chunk_title, text in validated:
                        cursor = conn.execute(
                            "INSERT INTO knowledge_chunks(title, text)"
                            " VALUES (?, ?)",
                            (chunk_title, text),
                        )
                        added_ids.append(cursor.lastrowid)
                    result = {
                        "status": "updated" if existing else "created",
                        "chunk_ids": added_ids,
                        "removed_chunks": len(existing),
                    }
            self._refresh_locked()
            return result

    def delete_document(self, title: str) -> int:
        """Delete every chunk of document ``title``; return the count."""

        title = title.strip()
        if not title:
            raise ValueError("文档标题不能为空")

        with self._lock:
            if self.database_path is None:
                existing = self._document_chunks(self.chunks, title)
                removed_ids = {chunk.chunk_id for chunk in existing}
                self.chunks = [
                    chunk
                    for chunk in self.chunks
                    if chunk.chunk_id not in removed_ids
                ]
                return len(existing)

            with self._connect() as conn:
                existing = self._document_chunks(
                    self._load_chunks(conn), title
                )
                conn.executemany(
                    "DELETE FROM knowledge_chunks WHERE id = ?",
                    [(chunk.chunk_id,) for chunk in existing],
                )
            self._refresh_locked()
            return len(existing)

    def search(self, query: str, top_k: int = 3) -> list[dict]:
        # Reject bool/float/str explicitly: the range check alone let
        # 2.5 through to crash in slicing (or silently return [] on an
        # empty store), treated True as 1, and raised TypeError for
        # non-numeric values instead of the documented ValueError.
        if (
            isinstance(top_k, bool)
            or not isinstance(top_k, int)
            or not 1 <= top_k <= 100
        ):
            raise ValueError("top_k 必须在 1 到 100 之间")
        query_counts = Counter(tokenize(query))
        if not query_counts:
            return []

        with self._lock:
            self._refresh_locked()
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
        tfidf_scores: dict[int, float] = {}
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
                tfidf_scores[chunk.chunk_id] = score

        if self.embedder is None or self.embedding_weight == 0.0:
            ranked = sorted(
                ((score, chunk) for chunk in chunks
                 if (score := tfidf_scores.get(chunk.chunk_id, 0.0)) > 0),
                key=lambda item: (-item[0], item[1].chunk_id),
            )
            return [
                {
                    "chunk_id": chunk.chunk_id,
                    "title": chunk.title,
                    "text": chunk.text,
                    "score": round(score, 4),
                    "tfidf_score": round(score, 4),
                    "embedding_score": None,
                    "retrieval": "tfidf",
                }
                for score, chunk in ranked[:top_k]
            ]

        texts = [query] + [
            f"{chunk.title}\n{chunk.title}\n{chunk.text}" for chunk in chunks
        ]
        vectors = self.embedder.embed(texts)
        if len(vectors) != len(texts):
            raise EmbeddingError("embedding 返回数量与输入不一致")
        query_vector, document_vectors = vectors[0], vectors[1:]
        max_tfidf = max(tfidf_scores.values(), default=0.0)
        weight = self.embedding_weight
        scored = []
        for chunk, vector in zip(chunks, document_vectors):
            cosine = cosine_similarity(query_vector, vector)
            tfidf = tfidf_scores.get(chunk.chunk_id, 0.0)
            if tfidf <= 0 and cosine < self.embedding_min_similarity:
                continue
            normalized_tfidf = tfidf / max_tfidf if max_tfidf > 0 else 0.0
            fused = (1 - weight) * normalized_tfidf + weight * max(0.0, cosine)
            if fused > 0:
                scored.append((fused, tfidf, cosine, chunk))
        scored.sort(key=lambda item: (-item[0], item[3].chunk_id))
        return [
            {
                "chunk_id": chunk.chunk_id,
                "title": chunk.title,
                "text": chunk.text,
                "score": round(fused, 4),
                "tfidf_score": round(tfidf, 4),
                "embedding_score": round(cosine, 4),
                "retrieval": "hybrid",
            }
            for fused, tfidf, cosine, chunk in scored[:top_k]
        ]
