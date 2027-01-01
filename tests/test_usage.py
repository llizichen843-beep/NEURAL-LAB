import asyncio
import json

import pytest
from fastapi.testclient import TestClient

import app.main as main
import core.llm_engine as llm_engine
from app.config import Settings
from core.llm_engine import (
    GenerationResult,
    LLMProvider,
    MockProvider,
    OpenAICompatibleProvider,
)
from core.model_router import ModelRouter, build_model_router
from core.usage import PriceTable, TokenUsage, UsageRecorder

client = TestClient(main.app)

PRICING_JSON = json.dumps(
    {
        "fake/fake-model": {
            "input_per_1k_tokens": 2.0,
            "output_per_1k_tokens": 4.0,
            "currency": "USD",
        }
    }
)


class _UsageProvider(LLMProvider):
    name = "fake"
    model = "fake-model"

    def __init__(self, usage):
        self._usage = usage

    async def generate(self, prompt, system=None, user_id=None):
        return "回答"

    async def generate_detailed(self, prompt, system=None):
        return GenerationResult(text="回答", usage=self._usage)


class _FailingProvider(LLMProvider):
    name = "fake"
    model = "fake-model"

    async def generate(self, prompt, system=None, user_id=None):
        raise RuntimeError("upstream failed with api_key=sk-secretvalue123")


# --- TokenUsage parsing -------------------------------------------------


def test_token_usage_parses_provider_payload():
    usage = TokenUsage.from_provider_payload(
        {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}
    )
    assert usage == TokenUsage(10, 5, 15)


def test_token_usage_derives_total_only_from_both_parts():
    assert TokenUsage.from_provider_payload(
        {"prompt_tokens": 10, "completion_tokens": 5}
    ) == TokenUsage(10, 5, 15)
    # Total-only stays total-only; the split is never guessed.
    assert TokenUsage.from_provider_payload({"total_tokens": 15}) == (
        TokenUsage(None, None, 15)
    )


def test_token_usage_missing_or_malformed_is_unknown():
    assert TokenUsage.from_provider_payload(None) is None
    assert TokenUsage.from_provider_payload({}) is None
    assert TokenUsage.from_provider_payload("usage") is None
    assert TokenUsage.from_provider_payload(
        {"prompt_tokens": -1, "completion_tokens": "5", "total_tokens": True}
    ) is None


# --- PriceTable ----------------------------------------------------------


def test_price_table_empty_means_no_prices_known():
    table = PriceTable.from_json("")
    assert not table
    assert table.lookup("fake", "fake-model") is None


def test_price_table_lookup_prefers_provider_model_key():
    table = PriceTable.from_json(
        json.dumps(
            {
                "fake-model": {
                    "input_per_1k_tokens": 1.0,
                    "output_per_1k_tokens": 1.0,
                    "currency": "CNY",
                },
                "fake/fake-model": {
                    "input_per_1k_tokens": 2.0,
                    "output_per_1k_tokens": 4.0,
                    "currency": "USD",
                },
            }
        )
    )
    assert table.lookup("fake", "fake-model").currency == "USD"
    assert table.lookup("other", "fake-model").currency == "CNY"
    assert table.lookup("fake", "unknown-model") is None


@pytest.mark.parametrize(
    "raw",
    [
        "not json",
        "[1, 2]",
        json.dumps({"m": {"input_per_1k_tokens": 1, "currency": "USD"}}),
        json.dumps(
            {
                "m": {
                    "input_per_1k_tokens": -1,
                    "output_per_1k_tokens": 1,
                    "currency": "USD",
                }
            }
        ),
        # Currency must be explicit; no silent default assumption.
        json.dumps(
            {"m": {"input_per_1k_tokens": 1, "output_per_1k_tokens": 1}}
        ),
        '{"m": {"input_per_1k_tokens": NaN, "output_per_1k_tokens": 1,'
        ' "currency": "USD"}}',
    ],
)
def test_price_table_rejects_malformed_configuration(raw):
    with pytest.raises(ValueError):
        PriceTable.from_json(raw)


# --- Recorder: cost known vs unknown ------------------------------------


def test_cost_computed_only_with_price_and_token_split():
    recorder = UsageRecorder(price_table=PriceTable.from_json(PRICING_JSON))
    known = recorder.record(
        provider="fake",
        model="fake-model",
        duration_ms=12.5,
        success=True,
        usage=TokenUsage(1000, 500, 1500),
    )
    # 1000/1000*2.0 + 500/1000*4.0 = 4.0
    assert known.estimated_cost == pytest.approx(4.0)
    assert known.cost_currency == "USD"

    no_usage = recorder.record(
        provider="fake", model="fake-model", duration_ms=1.0, success=True
    )
    assert no_usage.estimated_cost is None
    assert no_usage.cost_currency is None

    total_only = recorder.record(
        provider="fake",
        model="fake-model",
        duration_ms=1.0,
        success=True,
        usage=TokenUsage(None, None, 1500),
    )
    assert total_only.estimated_cost is None

    unpriced_model = recorder.record(
        provider="fake",
        model="other-model",
        duration_ms=1.0,
        success=True,
        usage=TokenUsage(1000, 500, 1500),
    )
    assert unpriced_model.estimated_cost is None


def test_cost_unknown_without_configured_pricing():
    recorder = UsageRecorder()
    record = recorder.record(
        provider="fake",
        model="fake-model",
        duration_ms=3.0,
        success=True,
        usage=TokenUsage(1000, 500, 1500),
    )
    assert record.estimated_cost is None
    summary = recorder.summary()
    assert summary["pricing_configured"] is False
    (group,) = summary["by_model"]
    assert group["known_cost_total"] is None
    assert group["cost_currency"] is None
    assert group["known_cost_by_currency"] == {}
    assert group["cost_unknown_calls"] == 1


def test_summary_aggregates_by_provider_and_model():
    recorder = UsageRecorder(price_table=PriceTable.from_json(PRICING_JSON))
    recorder.record(
        provider="fake", model="fake-model", duration_ms=10.0,
        success=True, usage=TokenUsage(1000, 500, 1500),
    )
    recorder.record(
        provider="fake", model="fake-model", duration_ms=30.0,
        success=True, usage=TokenUsage(2000, 1000, 3000),
    )
    recorder.record(
        provider="fake", model="fake-model", duration_ms=20.0,
        success=False, error_type="RuntimeError",
    )
    recorder.record(
        provider="mock", model="mock", duration_ms=1.0, success=True
    )
    summary = recorder.summary()
    assert summary["total_calls"] == 4
    assert summary["pricing_configured"] is True
    fake, mock = summary["by_model"]  # sorted by (provider, model)
    assert (fake["provider"], fake["model"]) == ("fake", "fake-model")
    assert fake["calls"] == 3
    assert fake["successes"] == 2
    assert fake["failures"] == 1
    assert fake["total_duration_ms"] == pytest.approx(60.0)
    assert fake["avg_duration_ms"] == pytest.approx(20.0)
    assert fake["prompt_tokens"] == 3000
    assert fake["completion_tokens"] == 1500
    assert fake["total_tokens"] == 4500
    assert fake["calls_with_token_usage"] == 2
    assert fake["calls_without_token_usage"] == 1
    # (2.0 + 2.0) + (4.0 + 4.0) = 12.0; the failed call is unknown.
    assert fake["known_cost_total"] == pytest.approx(12.0)
    assert fake["cost_currency"] == "USD"
    assert fake["cost_unknown_calls"] == 1
    assert mock["calls_without_token_usage"] == 1
    assert mock["known_cost_total"] is None


def test_recorder_is_bounded():
    recorder = UsageRecorder(max_records=2)
    for _ in range(3):
        recorder.record(
            provider="mock", model="mock", duration_ms=1.0, success=True
        )
    assert len(recorder.records()) == 2
    assert recorder.summary()["max_records"] == 2
    with pytest.raises(ValueError):
        UsageRecorder(max_records=0)


@pytest.mark.parametrize(
    "bad_max_records", [True, 1.5, 2.0, "3", None, float("nan")]
)
def test_recorder_rejects_non_integer_max_records(bad_max_records):
    # bool must not silently mean 1, and float/str/None must raise the
    # documented ValueError instead of crashing with TypeError in the
    # range comparison or deque(maxlen=...).
    with pytest.raises(ValueError, match="USAGE_MAX_RECORDS 必须是整数"):
        UsageRecorder(max_records=bad_max_records)


# --- Router recording ----------------------------------------------------


def test_router_records_mock_call_with_unknown_usage_and_cost():
    router = ModelRouter(MockProvider())
    answer = asyncio.run(router.generate("你好，api_key=sk-secretvalue123"))
    assert answer
    (record,) = router.usage_recorder.records()
    assert record.provider == "mock"
    assert record.model == "mock"
    assert record.success is True
    assert record.duration_ms >= 0
    assert record.prompt_chars == len("你好，api_key=sk-secretvalue123")
    assert record.response_chars == len(answer)
    # Mock reports no tokens; nothing is estimated locally.
    assert record.usage is None
    assert record.estimated_cost is None
    # Neither the prompt nor its secret appears in records or summary.
    assert "sk-secretvalue123" not in repr(record)
    assert "sk-secretvalue123" not in json.dumps(router.usage_summary())


def test_router_records_provider_usage_and_priced_cost():
    recorder = UsageRecorder(price_table=PriceTable.from_json(PRICING_JSON))
    router = ModelRouter(
        _UsageProvider(TokenUsage(1000, 500, 1500)),
        usage_recorder=recorder,
    )
    assert asyncio.run(router.generate("问题")) == "回答"
    (record,) = recorder.records()
    assert record.usage == TokenUsage(1000, 500, 1500)
    assert record.estimated_cost == pytest.approx(4.0)


def test_router_records_failure_by_error_type_only_and_reraises():
    router = ModelRouter(_FailingProvider())
    with pytest.raises(RuntimeError):
        asyncio.run(router.generate("问题"))
    (record,) = router.usage_recorder.records()
    assert record.success is False
    assert record.error_type == "RuntimeError"
    assert record.response_chars is None
    assert record.usage is None
    assert record.estimated_cost is None
    # The exception message (with its secret) is never stored.
    assert "sk-secretvalue123" not in repr(record)
    assert "sk-secretvalue123" not in json.dumps(router.usage_summary())


# --- OpenAI-compatible provider usage parsing ----------------------------


class _FakeResponse:
    def __init__(self, payload):
        self._payload = payload

    def raise_for_status(self):
        pass

    def json(self):
        return self._payload


class _FakeAsyncClient:
    payload = {}

    def __init__(self, timeout=None):
        pass

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False

    async def post(self, url, headers=None, json=None):
        return _FakeResponse(self.payload)


def _openai_provider(monkeypatch, payload):
    _FakeAsyncClient.payload = payload
    monkeypatch.setattr(llm_engine.httpx, "AsyncClient", _FakeAsyncClient)
    return OpenAICompatibleProvider(
        base_url="https://example.invalid/v1",
        api_key="test-key",
        model="fake-model",
    )


def test_openai_provider_reports_usage(monkeypatch):
    provider = _openai_provider(
        monkeypatch,
        {
            "choices": [{"message": {"content": "你好"}}],
            "usage": {
                "prompt_tokens": 11,
                "completion_tokens": 7,
                "total_tokens": 18,
            },
        },
    )
    result = asyncio.run(provider.generate_detailed("问题"))
    assert result.text == "你好"
    assert result.usage == TokenUsage(11, 7, 18)
    # Plain generate() keeps its original str contract.
    assert asyncio.run(provider.generate("问题")) == "你好"


def test_openai_provider_without_usage_reports_unknown(monkeypatch):
    provider = _openai_provider(
        monkeypatch, {"choices": [{"message": {"content": "你好"}}]}
    )
    result = asyncio.run(provider.generate_detailed("问题"))
    assert result.usage is None


# --- Configuration and API ------------------------------------------------


def test_build_model_router_wires_pricing_and_rejects_bad_pricing():
    router = build_model_router(
        Settings(llm_provider="mock", llm_pricing_json=PRICING_JSON)
    )
    assert router.usage_summary()["pricing_configured"] is True
    with pytest.raises(ValueError):
        build_model_router(
            Settings(llm_provider="mock", llm_pricing_json="{broken")
        )


def test_usage_endpoint_summarizes_chat_calls():
    main.app.state.usage_recorder.reset()
    try:
        response = client.post(
            "/chat", json={"message": "你好", "session_id": "usage-test"}
        )
        assert response.status_code == 200
        summary = client.get("/usage")
        assert summary.status_code == 200
        body = summary.json()
        assert body["total_calls"] == 1
        assert body["pricing_configured"] is False
        (group,) = body["by_model"]
        assert group["provider"] == "mock"
        assert group["calls"] == 1
        assert group["successes"] == 1
        assert group["avg_duration_ms"] >= 0
        assert group["calls_without_token_usage"] == 1
        assert group["known_cost_total"] is None
        assert group["cost_unknown_calls"] == 1
    finally:
        main.app.state.usage_recorder.reset()
