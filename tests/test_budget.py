import asyncio
import json
import logging

import pytest
from fastapi.testclient import TestClient

import app.main as main
from agents.executor import AgentExecutor
from agents.tools import ToolRegistry
from app.config import Settings
from core.budget import BudgetExceededError, BudgetGuard, BudgetLimits
from core.llm_engine import GenerationResult, LLMProvider
from core.model_router import ModelRouter, build_model_router
from core.usage import PriceTable, TokenUsage, UsageRecorder

client = TestClient(main.app)

# fake/fake-model: input 2.0/1k, output 4.0/1k -> usage (1000, 500)
# costs exactly 4.0 USD.
PRICING_JSON = json.dumps(
    {
        "fake/fake-model": {
            "input_per_1k_tokens": 2.0,
            "output_per_1k_tokens": 4.0,
            "currency": "USD",
        }
    }
)
USAGE = TokenUsage(prompt_tokens=1000, completion_tokens=500, total_tokens=1500)


class _CountingProvider(LLMProvider):
    name = "fake"
    model = "fake-model"

    def __init__(self, usage=USAGE, text="回答"):
        self.usage = usage
        self.text = text
        self.calls = 0

    async def generate(self, prompt, system=None, user_id=None):
        return self.text

    async def generate_detailed(self, prompt, system=None):
        self.calls += 1
        return GenerationResult(text=self.text, usage=self.usage)


class _FakeKnowledgeBase:
    def search(self, query, top_k=3):
        return []


def _router(provider=None, guard=None, pricing=PRICING_JSON):
    provider = provider or _CountingProvider()
    recorder = UsageRecorder(price_table=PriceTable.from_json(pricing))
    if guard is None:
        guard = BudgetGuard(price_table=recorder.price_table)
    else:
        # Guard and recorder must agree on pricing (as in production
        # wiring), so tests configure it in exactly one place.
        guard.price_table = recorder.price_table
    return ModelRouter(provider, usage_recorder=recorder, budget_guard=guard)


def _guard(**kwargs):
    kwargs.setdefault("price_table", PriceTable.from_json(PRICING_JSON))
    return BudgetGuard(**kwargs)


# --- Call-count limits ---------------------------------------------------


def test_window_call_limit_rejects_before_provider():
    provider = _CountingProvider()
    router = _router(
        provider, _guard(window_limits=BudgetLimits(max_calls=2))
    )
    assert asyncio.run(router.generate("一")) == "回答"
    assert asyncio.run(router.generate("二")) == "回答"
    with pytest.raises(BudgetExceededError) as caught:
        asyncio.run(router.generate("三"))
    error = caught.value
    assert (error.scope, error.resource) == ("window", "calls")
    assert error.limit == 2 and error.used == 2
    assert error.retry_after_seconds is not None
    # Rejected before the provider: no third provider call, and the
    # rejection is not recorded as a provider usage record.
    assert provider.calls == 2
    assert router.usage_summary()["total_calls"] == 2
    assert router.budget_guard.status()["rejected_calls"] == 1


def test_run_call_limit_shared_across_steps_in_one_run():
    provider = _CountingProvider()
    router = _router(provider, _guard(run_limits=BudgetLimits(max_calls=2)))

    async def two_steps_then_third():
        with router.budget_guard.run_scope():
            await router.generate("一")
            await router.generate("二")
            await router.generate("三")

    with pytest.raises(BudgetExceededError) as caught:
        asyncio.run(two_steps_then_third())
    assert (caught.value.scope, caught.value.resource) == ("run", "calls")
    assert provider.calls == 2
    # A new run starts with a fresh per-run budget.
    assert asyncio.run(router.generate("新运行")) == "回答"


def test_bare_calls_are_separate_runs():
    provider = _CountingProvider()
    router = _router(provider, _guard(run_limits=BudgetLimits(max_calls=1)))
    assert asyncio.run(router.generate("一")) == "回答"
    assert asyncio.run(router.generate("二")) == "回答"
    assert provider.calls == 2


# --- Token limits ----------------------------------------------------------


def test_run_token_limit_aborts_call_that_crosses_it():
    provider = _CountingProvider()  # 1500 tokens per call
    router = _router(
        provider, _guard(run_limits=BudgetLimits(max_tokens=1000))
    )
    with pytest.raises(BudgetExceededError) as caught:
        asyncio.run(router.generate("问题"))
    assert (caught.value.scope, caught.value.resource) == ("run", "tokens")
    assert caught.value.used == 1500
    # The provider really ran, so usage is recorded even though the
    # result is discarded.
    assert provider.calls == 1
    assert router.usage_summary()["total_calls"] == 1


def test_window_token_limit_exact_boundary_then_reject():
    provider = _CountingProvider()
    router = _router(
        provider, _guard(window_limits=BudgetLimits(max_tokens=3000))
    )
    # 1500 + 1500 == limit exactly: both allowed (cap is inclusive).
    assert asyncio.run(router.generate("一")) == "回答"
    assert asyncio.run(router.generate("二")) == "回答"
    with pytest.raises(BudgetExceededError) as caught:
        asyncio.run(router.generate("三"))
    assert caught.value.resource == "tokens"
    assert provider.calls == 2  # pre-call rejection


def test_unknown_tokens_reject_by_default_and_allow_when_configured():
    provider = _CountingProvider(usage=None)
    router = _router(
        provider,
        _guard(window_limits=BudgetLimits(max_tokens=1000)),
        pricing="",
    )
    with pytest.raises(BudgetExceededError) as caught:
        asyncio.run(router.generate("问题"))
    assert caught.value.resource == "unknown_tokens"
    status = router.budget_guard.status()
    assert status["window_usage"]["unknown_token_calls"] == 1
    assert status["window_usage"]["tokens"] == 0

    provider2 = _CountingProvider(usage=None)
    router2 = _router(
        provider2,
        _guard(
            window_limits=BudgetLimits(max_tokens=1000),
            unknown_token_policy="allow",
        ),
        pricing="",
    )
    assert asyncio.run(router2.generate("问题")) == "回答"
    # Allowed, but still visibly unknown -- never counted as coverage.
    assert (
        router2.budget_guard.status()["window_usage"]["unknown_token_calls"]
        == 1
    )


# --- Cost limits: known, unknown, currency ---------------------------------


def test_window_cost_limit_known_cost():
    provider = _CountingProvider()  # 4.0 USD per call
    router = _router(
        provider,
        _guard(
            window_limits=BudgetLimits(max_cost=8.0), cost_currency="USD"
        ),
    )
    assert asyncio.run(router.generate("一")) == "回答"
    assert asyncio.run(router.generate("二")) == "回答"  # exactly 8.0
    with pytest.raises(BudgetExceededError) as caught:
        asyncio.run(router.generate("三"))
    assert caught.value.resource == "cost"
    assert caught.value.used == pytest.approx(8.0)
    assert provider.calls == 2


def test_run_cost_limit_aborts_crossing_call():
    provider = _CountingProvider()
    router = _router(
        provider,
        _guard(run_limits=BudgetLimits(max_cost=3.0), cost_currency="USD"),
    )
    with pytest.raises(BudgetExceededError) as caught:
        asyncio.run(router.generate("问题"))
    assert (caught.value.scope, caught.value.resource) == ("run", "cost")
    assert caught.value.used == pytest.approx(4.0)


def test_unknown_cost_without_price_rejects_before_provider():
    provider = _CountingProvider()
    router = _router(
        provider,
        _guard(window_limits=BudgetLimits(max_cost=10.0)),
        pricing="",  # no prices known at all
    )
    with pytest.raises(BudgetExceededError) as caught:
        asyncio.run(router.generate("问题"))
    assert caught.value.resource == "unknown_cost"
    assert provider.calls == 0  # knowable in advance: fail closed early


def test_unknown_cost_allow_policy_counts_unknown_not_zero():
    provider = _CountingProvider()
    router = _router(
        provider,
        _guard(
            window_limits=BudgetLimits(max_cost=10.0),
            unknown_cost_policy="allow",
        ),
        pricing="",
    )
    assert asyncio.run(router.generate("一")) == "回答"
    assert asyncio.run(router.generate("二")) == "回答"
    usage = router.budget_guard.status()["window_usage"]
    assert usage["known_cost"] == 0.0
    assert usage["unknown_cost_calls"] == 2


def test_unknown_cost_when_provider_reports_no_tokens():
    # Price exists, but without the token split cost cannot be known;
    # discovered after the call, so the call is aborted.
    provider = _CountingProvider(usage=TokenUsage(total_tokens=1500))
    router = _router(
        provider,
        _guard(window_limits=BudgetLimits(max_cost=10.0), cost_currency="USD"),
    )
    with pytest.raises(BudgetExceededError) as caught:
        asyncio.run(router.generate("问题"))
    assert caught.value.resource == "unknown_cost"
    assert provider.calls == 1


def test_cost_in_other_currency_is_unknown_for_budget():
    provider = _CountingProvider()  # priced in USD
    router = _router(
        provider,
        _guard(window_limits=BudgetLimits(max_cost=10.0), cost_currency="CNY"),
    )
    with pytest.raises(BudgetExceededError) as caught:
        asyncio.run(router.generate("问题"))
    assert caught.value.resource == "unknown_cost"
    usage = router.budget_guard.status()["window_usage"]
    assert usage["known_cost"] == 0.0
    assert usage["unknown_cost_calls"] == 1


# --- Window reset / boundary -------------------------------------------------


def test_window_resets_at_boundary():
    now = [1000.0]
    provider = _CountingProvider()
    router = _router(
        provider,
        _guard(
            window_limits=BudgetLimits(max_calls=1),
            window_seconds=60,
            clock=lambda: now[0],
        ),
    )
    assert asyncio.run(router.generate("一")) == "回答"
    now[0] += 59.9
    with pytest.raises(BudgetExceededError) as caught:
        asyncio.run(router.generate("二"))
    assert caught.value.retry_after_seconds == 1
    now[0] += 0.1  # exactly at expiry: window resets
    assert asyncio.run(router.generate("三")) == "回答"
    assert provider.calls == 2
    status = router.budget_guard.status()
    assert status["window_usage"]["calls"] == 1


def test_no_limits_configured_is_unchanged_behaviour():
    provider = _CountingProvider(usage=None)
    router = _router(provider, _guard(), pricing="")
    for _ in range(5):
        assert asyncio.run(router.generate("问题")) == "回答"
    assert router.budget_guard.status()["configured"] is False


def test_failed_call_counts_and_tallies_unknown():
    class _Failing(LLMProvider):
        name = "fake"
        model = "fake-model"

        async def generate(self, prompt, system=None, user_id=None):
            raise RuntimeError("upstream down")

    router = _router(
        _Failing(), _guard(window_limits=BudgetLimits(max_calls=1))
    )
    with pytest.raises(RuntimeError, match="upstream down"):
        asyncio.run(router.generate("问题"))
    usage = router.budget_guard.status()["window_usage"]
    assert usage["calls"] == 1
    assert usage["unknown_token_calls"] == 1
    assert usage["unknown_cost_calls"] == 1
    with pytest.raises(BudgetExceededError):
        asyncio.run(router.generate("再试"))


# --- Audit redaction ---------------------------------------------------------


def test_budget_audit_event_is_content_free(caplog):
    secret = "sk-1234567890abcdef"
    provider = _CountingProvider()
    router = _router(
        provider, _guard(window_limits=BudgetLimits(max_calls=1))
    )
    asyncio.run(router.generate("第一问"))
    with caplog.at_level(logging.INFO, logger="neural_lab.budget.audit"):
        with pytest.raises(BudgetExceededError):
            asyncio.run(router.generate(f"prompt 里有 api_key={secret}"))
    assert secret not in caplog.text
    assert "prompt 里有" not in caplog.text
    (record,) = [json.loads(r.message) for r in caplog.records]
    assert record["event"] == "budget_exceeded"
    assert record["code"] == "budget_exceeded"
    assert record["scope"] == "window"
    assert record["resource"] == "calls"
    assert record["prompt_chars"] > 0


def test_agent_budget_exceeded_audit_redacted(caplog):
    secret = "sk-1234567890abcdef"
    provider = _CountingProvider()
    router = _router(
        provider, _guard(run_limits=BudgetLimits(max_tokens=1000))
    )
    executor = AgentExecutor(ToolRegistry(_FakeKnowledgeBase()), router)
    with caplog.at_level(logging.INFO, logger="neural_lab.agent.audit"):
        with pytest.raises(BudgetExceededError):
            asyncio.run(executor.run(f"解释 api_key={secret} 的原理"))
    assert secret not in caplog.text
    events = [json.loads(r.message)["event"] for r in caplog.records]
    assert "budget_exceeded" in events
    budget_event = next(
        json.loads(r.message)
        for r in caplog.records
        if json.loads(r.message)["event"] == "budget_exceeded"
    )
    assert budget_event["scope"] == "run"
    assert budget_event["resource"] == "tokens"


# --- Configuration validation ------------------------------------------------


@pytest.mark.parametrize(
    "kwargs",
    [
        {"max_calls": 0},
        {"max_calls": -1},
        {"max_calls": True},
        {"max_tokens": 0},
        {"max_tokens": -5},
        {"max_cost": 0},
        {"max_cost": -1.0},
        {"max_cost": float("inf")},
        {"max_cost": float("nan")},
    ],
)
def test_budget_limits_reject_invalid_values(kwargs):
    with pytest.raises(ValueError):
        BudgetLimits(**kwargs)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"window_seconds": 0},
        {"window_seconds": -60},
        {"window_seconds": float("inf")},
        {"unknown_token_policy": "ignore"},
        {"unknown_cost_policy": ""},
        {"cost_currency": "  "},
    ],
)
def test_budget_guard_rejects_invalid_configuration(kwargs):
    with pytest.raises(ValueError):
        BudgetGuard(**kwargs)


def test_settings_validate_budget_values():
    settings = Settings()
    assert settings.budget_run_max_calls == 0  # unlimited by default
    assert settings.budget_unknown_cost_policy == "reject"
    for kwargs in (
        {"budget_run_max_calls": -1},
        {"budget_window_max_tokens": -1},
        {"budget_run_max_cost": -0.5},
        {"budget_window_seconds": 0},
        {"budget_unknown_cost_policy": "ignore"},
        {"budget_unknown_token_policy": "sometimes"},
    ):
        with pytest.raises(ValueError):
            Settings(**kwargs)


def test_build_router_wires_budget_and_derives_currency():
    router = build_model_router(
        Settings(
            llm_provider="mock",
            llm_pricing_json=json.dumps(
                {
                    "mock/mock": {
                        "input_per_1k_tokens": 1.0,
                        "output_per_1k_tokens": 1.0,
                        "currency": "USD",
                    }
                }
            ),
            budget_window_max_cost=5.0,
            budget_window_max_calls=10,
        )
    )
    status = router.budget_guard.status()
    assert status["configured"] is True
    assert status["cost_currency"] == "USD"
    assert status["window_limits"] == {
        "max_calls": 10,
        "max_tokens": None,
        "max_cost": 5.0,
    }
    # Mock reports no tokens, so cost is unknown and reject fails closed.
    with pytest.raises(BudgetExceededError) as caught:
        asyncio.run(router.generate("你好"))
    assert caught.value.resource == "unknown_cost"


def test_build_router_rejects_ambiguous_multi_currency_budget():
    pricing = json.dumps(
        {
            "a/m1": {
                "input_per_1k_tokens": 1.0,
                "output_per_1k_tokens": 1.0,
                "currency": "USD",
            },
            "b/m2": {
                "input_per_1k_tokens": 1.0,
                "output_per_1k_tokens": 1.0,
                "currency": "CNY",
            },
        }
    )
    with pytest.raises(ValueError, match="BUDGET_CURRENCY"):
        build_model_router(
            Settings(
                llm_provider="mock",
                llm_pricing_json=pricing,
                budget_run_max_cost=5.0,
            )
        )
    # Explicit denomination resolves the ambiguity.
    router = build_model_router(
        Settings(
            llm_provider="mock",
            llm_pricing_json=pricing,
            budget_run_max_cost=5.0,
            budget_currency="CNY",
        )
    )
    assert router.budget_guard.status()["cost_currency"] == "CNY"


# --- API surface ---------------------------------------------------------------


def test_usage_endpoint_reports_budget_status():
    body = client.get("/usage").json()
    assert "budget" in body
    assert body["budget"]["configured"] is False
    assert body["budget"]["unknown_cost_policy"] == "reject"
    assert body["budget"]["window_usage"]["calls"] >= 0


def test_chat_budget_exceeded_returns_structured_429(monkeypatch):
    guard = BudgetGuard(window_limits=BudgetLimits(max_calls=1))
    guard.begin_call(provider="mock", model="mock", prompt_chars=1)
    monkeypatch.setattr(main.model_router, "budget_guard", guard)
    response = client.post(
        "/chat", json={"message": "你好", "session_id": "budget-test"}
    )
    assert response.status_code == 429
    detail = response.json()["detail"]
    assert detail["code"] == "budget_exceeded"
    assert detail["scope"] == "window"
    assert detail["resource"] == "calls"
    assert response.headers.get("retry-after") is not None


def test_agent_budget_exceeded_returns_structured_429(monkeypatch):
    # Pre-exhaust a window limit; the agent endpoint must map the
    # budget error the same way /chat does. (Run-scope enforcement
    # itself is covered at executor level above.)
    guard = BudgetGuard(window_limits=BudgetLimits(max_calls=1))
    guard.begin_call(provider="mock", model="mock", prompt_chars=1)
    monkeypatch.setattr(main.model_router, "budget_guard", guard)
    monkeypatch.setattr(main.agent, "budget_guard", guard)
    response = client.post("/agent", json={"task": "解释 Transformer"})
    assert response.status_code == 429
    assert response.json()["detail"]["code"] == "budget_exceeded"
