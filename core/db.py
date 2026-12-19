"""Shared SQLite connection handling for the persisted stores.

Conversation memory (``core/memory.py``) and the knowledge base
(``rag/vector_store.py``) already share the ``DATABASE_PATH`` SQLite
file. Usage records (``core/usage.py``) and the budget window state
(``core/budget.py``) now live in the same file, so the connection
rules are factored out here instead of being copied a third time:

* the parent directory is created on demand (same as the existing
  stores);
* file databases run in WAL mode with a 30 s busy timeout, so several
  processes/instances sharing one database file serialize writers
  instead of failing with ``database is locked`` on first contention;
* write transactions use ``BEGIN IMMEDIATE`` so a read-modify-write
  (e.g. reserving a budget call) is atomic against other writers;
* ``:memory:`` keeps one connection for the store's lifetime, because
  each new connection would see a different empty database (the same
  approach as ``rag/vector_store.py``). Separate ``:memory:`` stores
  therefore do *not* share state.

WAL is a property of the database file, so enabling it here also
applies to the memory/knowledge tables in the same file; that is
compatible with their existing connections. ``synchronous=FULL`` is
kept explicit: a committed usage/budget write must survive a process
crash, and at this scale the fsync cost is irrelevant.
"""

from __future__ import annotations

import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path


def normalize_database_path(database_path: str | Path | None) -> str | None:
    """Validate a configured path; ``None`` means in-memory only."""
    if database_path is None:
        return None
    path = str(database_path).strip()
    if not path:
        raise ValueError("database_path 不能为空")
    return path


class SqliteDatabase:
    """Connection factory for one SQLite database file (or ``:memory:``)."""

    def __init__(self, database_path: str | Path):
        normalized = normalize_database_path(database_path)
        assert normalized is not None  # None is rejected by the caller path
        self.path = normalized
        self._memory_connection: sqlite3.Connection | None = None
        if self.path != ":memory:":
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)

    def _connect(self) -> sqlite3.Connection:
        if self.path == ":memory:":
            if self._memory_connection is None:
                self._memory_connection = self._open()
            return self._memory_connection
        return self._open()

    def _open(self) -> sqlite3.Connection:
        conn = sqlite3.connect(
            self.path,
            timeout=30,
            check_same_thread=False,
            # Autocommit; write transactions are opened explicitly with
            # BEGIN IMMEDIATE in connection() below.
            isolation_level=None,
        )
        conn.execute("PRAGMA busy_timeout = 30000")
        if self.path != ":memory:":
            conn.execute("PRAGMA journal_mode = WAL")
            conn.execute("PRAGMA synchronous = FULL")
        return conn

    @contextmanager
    def connection(self, *, write: bool = False) -> Iterator[sqlite3.Connection]:
        """Yield a connection, optionally inside a write transaction.

        With ``write=True`` the transaction is ``BEGIN IMMEDIATE``: the
        database write lock is taken up front, so concurrent writers
        (threads, instances, or processes sharing the file) serialize
        and a read-modify-write inside the block cannot lose updates.
        The transaction commits on clean exit and rolls back on error;
        SQLite errors propagate to the caller rather than being
        swallowed, so a failed accounting write is never silent.
        """
        conn = self._connect()
        try:
            if write:
                conn.execute("BEGIN IMMEDIATE")
            yield conn
            if write:
                conn.execute("COMMIT")
        except BaseException:
            if conn.in_transaction:
                conn.execute("ROLLBACK")
            raise
        finally:
            if self.path != ":memory:":
                conn.close()
