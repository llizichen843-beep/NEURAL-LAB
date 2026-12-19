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

Storage is an in-process bounded ring buffer, appropriate for a single
instance (like the rate limiter in ``app/security.py``); it resets on
restart and is not a billing ledger.
"""

from __future__ import annotations

import json
import math
import threading
import time
from collections import deque
from dataclasses import dataclass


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


class UsageRecorder:
    """Thread-safe bounded in-memory store of model call records."""

    def __init__(
        self,
        price_table: PriceTable | None = None,
        max_records: int = 1000,
    ):
        if max_records < 1:
            raise ValueError("USAGE_MAX_RECORDS 必须至少为 1")
        self.price_table = price_table or PriceTable()
        self.max_records = max_records
        self._lock = threading.Lock()
        self._records: deque[ModelCallRecord] = deque(maxlen=max_records)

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
        )
        with self._lock:
            self._records.append(record)
        return record

    def records(self) -> list[ModelCallRecord]:
        with self._lock:
            return list(self._records)

    def reset(self) -> None:
        with self._lock:
            self._records.clear()

    def summary(self) -> dict:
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
        with self._lock:
            records = list(self._records)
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
            "total_calls": len(records),
            "retained_records": len(records),
            "max_records": self.max_records,
            "pricing_configured": bool(self.price_table),
            "by_model": by_model,
        }
