"""Provider call latency / token / cost recording.

Every model call that goes through ``ModelRouter`` is recorded here:
provider, model, wall-clock duration, token usage *as reported by the
provider* (never estimated locally), and an estimated cost that is
computed only when the operator has configured a real price table via
``LLM_PRICING_JSON``. Without a configured price -- or without
provider-reported token counts -- the cost is recorded as unknown
(``None``); prices are never invented.

Records are deliberately content-free: prompt and response are stored
as character lengths only, failures as the exception type only, so no
API key, prompt, or response text can leak into usage data (the same
redaction stance as ``agents/audit.py``).

With ``database_path`` (the app passes ``DATABASE_PATH``, shared with
conversation memory and the knowledge base) records are persisted to
SQLite and restored on restart; without it the store is the original
in-process bounded ring buffer and resets on restart. Either way
retention is bounded by ``max_records``: the oldest records are pruned
on write (and on startup, if the bound was lowered). It is still not
a billing ledger -- pruned history is gone.

Instances sharing one database file see each other's records:
``records()``/``summary()`` reload the retained tail from SQLite, and
insert+prune runs in one ``BEGIN IMMEDIATE`` transaction (WAL mode,
see ``core/db.py``) so concurrent writers serialize. Instances
sharing a file should use the same ``max_records``: a smaller bound
prunes shared history for everyone. ``reset()``
clears the shared table for every instance. A failed SQLite write
propagates instead of silently dropping the record.
"""

from __future__ import annotations

import json
import math
import threading
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path

from core.db import SqliteDatabase, normalize_database_path
from core.identity import LOCAL_USER_ID


@dataclass(frozen=True)
class TokenUsage:
    """Token counts reported by a provider; ``None`` means unreported."""

    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    total_tokens: int | None = None

    @classmethod
    def from_provider_payload(cls, payload) -> "TokenUsage | None":
        """Parse an OpenAI-style ``usage`` object, tolerating gaps.

        Returns ``None`` when the provider reported nothing usable;
        individual fields that are missing or malformed stay ``None``
        rather than being guessed.
        """
        if not isinstance(payload, dict):
            return None

        def _count(value) -> int | None:
            if isinstance(value, bool) or not isinstance(value, int):
                return None
            return value if value >= 0 else None

        prompt = _count(payload.get("prompt_tokens"))
        completion = _count(payload.get("completion_tokens"))
        total = _count(payload.get("total_tokens"))
        if total is None and prompt is not None and completion is not None:
            total = prompt + completion
        if prompt is None and completion is None and total is None:
            return None
        return cls(
            prompt_tokens=prompt,
            completion_tokens=completion,
            total_tokens=total,
        )


@dataclass(frozen=True)
class ModelPrice:
    """Operator-configured price per 1,000 tokens for one model."""

    input_per_1k_tokens: float
    output_per_1k_tokens: float
    currency: str

    def cost(self, usage: TokenUsage | None) -> float | None:
        """Cost for ``usage``, or ``None`` if it cannot be known.

        Both prompt and completion counts are required: a total-only
        report cannot be split into input/output prices honestly.
        """
        if usage is None:
            return None
        if usage.prompt_tokens is None or usage.completion_tokens is None:
            return None
        return (
            usage.prompt_tokens / 1000 * self.input_per_1k_tokens
            + usage.completion_tokens / 1000 * self.output_per_1k_tokens
        )


class PriceTable:
    """Configured model prices, keyed by ``provider/model`` or ``model``.

    Built from the ``LLM_PRICING_JSON`` setting, e.g.::

        {"openai_compatible/gpt-4o-mini":
            {"input_per_1k_tokens": 0.00015,
             "output_per_1k_tokens": 0.0006,
             "currency": "USD"}}

    An empty setting means no prices are known and every cost stays
    unknown. Malformed configuration raises ``ValueError`` at startup
    instead of silently producing wrong costs later.
    """

    def __init__(self, prices: dict[str, ModelPrice] | None = None):
        self._prices = dict(prices or {})

    @classmethod
    def from_json(cls, raw: str) -> "PriceTable":
        raw = (raw or "").strip()
        if not raw:
            return cls()
        try:
            data = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise ValueError(f"LLM_PRICING_JSON 不是合法 JSON：{exc}") from exc
        if not isinstance(data, dict):
            raise ValueError("LLM_PRICING_JSON 必须是 JSON 对象")
        prices: dict[str, ModelPrice] = {}
        for key, entry in data.items():
            if not isinstance(key, str) or not key.strip():
                raise ValueError("LLM_PRICING_JSON 的键必须是非空模型名")
            prices[key.strip()] = cls._parse_entry(key, entry)
        return cls(prices)

    @staticmethod
    def _parse_entry(key: str, entry) -> ModelPrice:
        if not isinstance(entry, dict):
            raise ValueError(f"LLM_PRICING_JSON[{key!r}] 必须是对象")

        def _price(field: str) -> float:
            value = entry.get(field)
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
                or value < 0
            ):
                raise ValueError(
                    f"LLM_PRICING_JSON[{key!r}].{field} 必须是非负数"
                )
            return float(value)

        currency = entry.get("currency")
        if not isinstance(currency, str) or not currency.strip():
            raise ValueError(
                f"LLM_PRICING_JSON[{key!r}].currency 必须是非空字符串"
                "（成本币种必须由配置明确给出，不做默认假设）"
            )
        return ModelPrice(
            input_per_1k_tokens=_price("input_per_1k_tokens"),
            output_per_1k_tokens=_price("output_per_1k_tokens"),
            currency=currency.strip(),
        )

    def lookup(self, provider: str, model: str) -> ModelPrice | None:
        """Exact ``provider/model`` entry wins over a bare ``model`` one."""
        return self._prices.get(f"{provider}/{model}") or self._prices.get(model)

    def currencies(self) -> set[str]:
        """Currencies present in the table (for budget denomination)."""
        return {price.currency for price in self._prices.values()}

    def __bool__(self) -> bool:
        return bool(self._prices)


@dataclass(frozen=True)
class ModelCallRecord:
    """One recorded model call. Content-free by construction."""

    provider: str
    model: str
    duration_ms: float
    success: bool
    error_type: str | None
    prompt_chars: int
    response_chars: int | None
    usage: TokenUsage | None
    # None means the cost is unknown (no configured price, or the
    # provider did not report the token counts needed to price it).
    estimated_cost: float | None
    cost_currency: str | None
    recorded_at: float
    # Authenticated caller (core/users.py); "local" in no-auth mode.
    # A user id is an operator-chosen name, never a key.
    user_id: str = LOCAL_USER_ID


_USAGE_TABLE = """
CREATE TABLE IF NOT EXISTS usage_records (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    provider TEXT NOT NULL,
    model TEXT NOT NULL,
    duration_ms REAL NOT NULL CHECK (duration_ms >= 0),
    success INTEGER NOT NULL CHECK (success IN (0, 1)),
    error_type TEXT,
    prompt_chars INTEGER NOT NULL CHECK (prompt_chars >= 0),
    response_chars INTEGER CHECK (response_chars IS NULL OR response_chars >= 0),
    has_token_usage INTEGER NOT NULL CHECK (has_token_usage IN (0, 1)),
    prompt_tokens INTEGER CHECK (prompt_tokens IS NULL OR prompt_tokens >= 0),
    completion_tokens INTEGER CHECK (completion_tokens IS NULL OR completion_tokens >= 0),
    total_tokens INTEGER CHECK (total_tokens IS NULL OR total_tokens >= 0),
    estimated_cost REAL CHECK (estimated_cost IS NULL OR estimated_cost >= 0),
    cost_currency TEXT,
    recorded_at REAL NOT NULL,
    user_id TEXT NOT NULL DEFAULT 'local'
)
"""

# Unknown token counts / cost stay SQL NULL, exactly as they are None
# in memory: persistence must not turn "unknown" into zero.
_INSERT_USAGE = """
INSERT INTO usage_records (
    provider, model, duration_ms, success, error_type, prompt_chars,
    response_chars, has_token_usage, prompt_tokens, completion_tokens,
    total_tokens, estimated_cost, cost_currency, recorded_at, user_id
) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
"""

_SELECT_USAGE = """
SELECT provider, model, duration_ms, success, error_type, prompt_chars,
       response_chars, has_token_usage, prompt_tokens, completion_tokens,
       total_tokens, estimated_cost, cost_currency, recorded_at, user_id
FROM usage_records ORDER BY id DESC LIMIT ?
"""


class UsageRecorder:
    """Thread-safe bounded store of model call records.

    In-memory only by default; pass ``database_path`` to persist to
    SQLite (see the module docstring for the sharing/retention rules).
    """

    def __init__(
        self,
        price_table: PriceTable | None = None,
        max_records: int = 1000,
        database_path: str | Path | None = None,
    ):
        # bool slips past the range check (True == 1) and a float/str
        # crashes the comparison or deque(maxlen=...) with TypeError
        # instead of this ValueError; require a real int first,
        # matching memory limit validation.
        if isinstance(max_records, bool) or not isinstance(
            max_records, int
        ):
            raise ValueError("USAGE_MAX_RECORDS 必须是整数")
        if max_records < 1:
            raise ValueError("USAGE_MAX_RECORDS 必须至少为 1")
        self.price_table = price_table or PriceTable()
        self.max_records = max_records
        self._lock = threading.Lock()
        self._records: deque[ModelCallRecord] = deque(maxlen=max_records)
        path = normalize_database_path(database_path)
        self._db = SqliteDatabase(path) if path is not None else None
        if self._db is not None:
            # CREATE TABLE IF NOT EXISTS is the migration: databases
            # from before this feature simply gain the new table,
            # existing memory/knowledge tables are untouched.
            with self._db.connection(write=True) as conn:
                conn.execute(_USAGE_TABLE)
                # Pre-multi-user databases lack user_id; existing rows
                # belong to the local user by definition.
                columns = {
                    row[1]
                    for row in conn.execute(
                        "PRAGMA table_info(usage_records)"
                    ).fetchall()
                }
                if "user_id" not in columns:
                    conn.execute(
                        "ALTER TABLE usage_records ADD COLUMN user_id "
                        "TEXT NOT NULL DEFAULT 'local'"
                    )
                self._prune_locked(conn)
                self._records = deque(
                    self._load_locked(conn), maxlen=max_records
                )

    @property
    def persistent(self) -> bool:
        return self._db is not None

    def _prune_locked(self, conn) -> None:
        """Keep only the newest ``max_records`` rows (bounded retention)."""
        conn.execute(
            "DELETE FROM usage_records WHERE id NOT IN "
            "(SELECT id FROM usage_records ORDER BY id DESC LIMIT ?)",
            (self.max_records,),
        )

    def _load_locked(self, conn) -> list[ModelCallRecord]:
        rows = conn.execute(_SELECT_USAGE, (self.max_records,)).fetchall()
        return [self._row_to_record(row) for row in reversed(rows)]

    @staticmethod
    def _row_to_record(row) -> ModelCallRecord:
        (
            provider, model, duration_ms, success, error_type,
            prompt_chars, response_chars, has_token_usage,
            prompt_tokens, completion_tokens, total_tokens,
            estimated_cost, cost_currency, recorded_at, user_id,
        ) = row
        return ModelCallRecord(
            provider=provider,
            model=model,
            duration_ms=duration_ms,
            success=bool(success),
            error_type=error_type,
            prompt_chars=prompt_chars,
            response_chars=response_chars,
            usage=(
                TokenUsage(
                    prompt_tokens=prompt_tokens,
                    completion_tokens=completion_tokens,
                    total_tokens=total_tokens,
                )
                if has_token_usage
                else None
            ),
            estimated_cost=estimated_cost,
            cost_currency=cost_currency,
            recorded_at=recorded_at,
            user_id=user_id,
        )

    @staticmethod
    def _record_params(record: ModelCallRecord) -> tuple:
        usage = record.usage
        return (
            record.provider,
            record.model,
            record.duration_ms,
            1 if record.success else 0,
            record.error_type,
            record.prompt_chars,
            record.response_chars,
            1 if usage is not None else 0,
            usage.prompt_tokens if usage is not None else None,
            usage.completion_tokens if usage is not None else None,
            usage.total_tokens if usage is not None else None,
            record.estimated_cost,
            record.cost_currency,
            record.recorded_at,
            record.user_id,
        )

    def record(
        self,
        *,
        provider: str,
        model: str,
        duration_ms: float,
        success: bool,
        error_type: str | None = None,
        prompt_chars: int = 0,
        response_chars: int | None = None,
        usage: TokenUsage | None = None,
        user_id: str = LOCAL_USER_ID,
    ) -> ModelCallRecord:
        price = self.price_table.lookup(provider, model)
        cost = price.cost(usage) if price is not None else None
        record = ModelCallRecord(
            provider=provider,
            model=model,
            duration_ms=duration_ms,
            success=success,
            error_type=error_type,
            prompt_chars=prompt_chars,
            response_chars=response_chars,
            usage=usage,
            estimated_cost=cost,
            cost_currency=price.currency if cost is not None else None,
            recorded_at=time.time(),
            user_id=user_id or LOCAL_USER_ID,
        )
        with self._lock:
            if self._db is not None:
                # Persist first: if the write fails the error
                # propagates and the record is not half-retained.
                with self._db.connection(write=True) as conn:
                    conn.execute(_INSERT_USAGE, self._record_params(record))
                    self._prune_locked(conn)
            self._records.append(record)
        return record

    def records(self) -> list[ModelCallRecord]:
        with self._lock:
            if self._db is not None:
                # Reload so records written by another instance
                # sharing the database file are visible without a
                # restart (and pruned/reset state is honoured).
                with self._db.connection() as conn:
                    self._records = deque(
                        self._load_locked(conn), maxlen=self.max_records
                    )
            return list(self._records)

    def reset(self) -> None:
        """Clear retained records; persistent mode clears the shared table."""
        with self._lock:
            if self._db is not None:
                with self._db.connection(write=True) as conn:
                    conn.execute("DELETE FROM usage_records")
            self._records.clear()

    def summary(self, user_id: str | None = None) -> dict:
        """Aggregate retained records by provider/model.

        Token totals sum only provider-reported counts;
        ``calls_without_token_usage`` says how many calls reported
        none, so a total is never mistaken for complete coverage.
        ``known_cost_total`` sums only calls whose cost could be
        computed from the configured price table, with
        ``cost_unknown_calls`` counting the rest; it is ``None`` when
        no call has a known cost (or when known costs span multiple
        currencies -- see ``known_cost_by_currency`` then).
        """
        records = self.records()
        if user_id is not None:
            # Per-user isolation: a caller sees only their own calls.
            records = [r for r in records if r.user_id == user_id]
        groups: dict[tuple[str, str], dict] = {}
        for record in records:
            group = groups.setdefault(
                (record.provider, record.model),
                {
                    "provider": record.provider,
                    "model": record.model,
                    "calls": 0,
                    "successes": 0,
                    "failures": 0,
                    "total_duration_ms": 0.0,
                    "prompt_tokens": 0,
                    "completion_tokens": 0,
                    "total_tokens": 0,
                    "calls_with_token_usage": 0,
                    "calls_without_token_usage": 0,
                    "known_cost_by_currency": {},
                    "cost_unknown_calls": 0,
                },
            )
            group["calls"] += 1
            group["successes" if record.success else "failures"] += 1
            group["total_duration_ms"] += record.duration_ms
            if record.usage is None:
                group["calls_without_token_usage"] += 1
            else:
                group["calls_with_token_usage"] += 1
                group["prompt_tokens"] += record.usage.prompt_tokens or 0
                group["completion_tokens"] += (
                    record.usage.completion_tokens or 0
                )
                group["total_tokens"] += record.usage.total_tokens or 0
            if record.estimated_cost is None:
                group["cost_unknown_calls"] += 1
            else:
                by_currency = group["known_cost_by_currency"]
                by_currency[record.cost_currency] = (
                    by_currency.get(record.cost_currency, 0.0)
                    + record.estimated_cost
                )
        by_model = []
        for key in sorted(groups):
            group = groups[key]
            by_currency = {
                currency: round(total, 10)
                for currency, total in sorted(
                    group["known_cost_by_currency"].items()
                )
            }
            if len(by_currency) == 1:
                (currency, known_total), = by_currency.items()
            else:
                currency, known_total = None, None
            by_model.append(
                {
                    **group,
                    "total_duration_ms": round(group["total_duration_ms"], 3),
                    "avg_duration_ms": round(
                        group["total_duration_ms"] / group["calls"], 3
                    ),
                    "known_cost_by_currency": by_currency,
                    "known_cost_total": known_total,
                    "cost_currency": currency,
                }
            )
        return {
            "user_id": user_id,
            "total_calls": len(records),
            "retained_records": len(records),
            "max_records": self.max_records,
            "persistent": self.persistent,
            "pricing_configured": bool(self.price_table),
            "by_model": by_model,
        }
