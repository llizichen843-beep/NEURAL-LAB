import sqlite3
from pathlib import Path
from threading import Lock


class ConversationMemory:
    def __init__(self, database_path: str):
        self.database_path = database_path
        self._lock = Lock()
        Path(database_path).parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as conn:
            conn.execute(
                """CREATE TABLE IF NOT EXISTS messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    created_at DATETIME DEFAULT CURRENT_TIMESTAMP
                )"""
            )
            conn.execute("CREATE INDEX IF NOT EXISTS idx_messages_session ON messages(session_id, id)")

    def _connect(self):
        return sqlite3.connect(self.database_path, check_same_thread=False)

    def add(self, session_id: str, role: str, content: str) -> None:
        self.add_many(session_id, [(role, content)])

    def add_many(
        self, session_id: str, messages: list[tuple[str, str]]
    ) -> None:
        if not session_id.strip():
            raise ValueError("session_id 不能为空")
        if not messages:
            return
        for role, content in messages:
            if role not in {"user", "assistant", "system"}:
                raise ValueError("不支持的消息角色")
            if not content.strip():
                raise ValueError("消息内容不能为空")
        with self._lock, self._connect() as conn:
            conn.executemany(
                "INSERT INTO messages(session_id, role, content) VALUES (?, ?, ?)",
                [
                    (session_id, role, content)
                    for role, content in messages
                ],
            )

    def get_recent(self, session_id: str, limit: int = 12) -> list[dict[str, str]]:
        # bool/float slip past the range check (True == 1, 1.0 in range)
        # and a fractional float then crashes inside SQLite with an
        # IntegrityError instead of this ValueError; require a real int,
        # matching split_text/recall_at_k validation.
        if isinstance(limit, bool) or not isinstance(limit, int):
            raise ValueError("limit 必须是整数")
        if not 1 <= limit <= 100:
            raise ValueError("limit 必须在 1 到 100 之间")
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT role, content FROM messages WHERE session_id=? ORDER BY id DESC LIMIT ?",
                (session_id, limit),
            ).fetchall()
        return [{"role": role, "content": content} for role, content in reversed(rows)]
