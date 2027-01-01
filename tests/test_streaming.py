import asyncio
import json

import pytest
from fastapi.testclient import TestClient

import app.main as main
from core.budget import BudgetGuard, BudgetLimits
from core.llm_engine import LLMProvider, StreamChunk
from core.model_router import ModelRouter
from core.usage import TokenUsage, UsageRecorder

client = TestClient(main.app)


def parse_sse(text):
    events = []
    for block in text.strip().split("\n\n"):
        lines = block.splitlines()
        name = next(l[7:] for l in lines if l.startswith("event: "))
        data = json.loads(next(l[6:] for l in lines if l.startswith("data: ")))
        events.append((name, data))
    return events


def test_chat_stream_sse_simulated_for_mock_and_persists():
    r = client.post("/chat", json={"message": "你好流式", "session_id": "stream-test", "stream": True})
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("text/event-stream")
    events = parse_sse(r.text)
    assert events[0][0] == "start"
    # Mock has no native streaming: must be honestly labelled simulated.
    assert events[0][1]["streaming"] == "simulated"
    assert events[0][1]["provider"] == "mock"
    deltas = [d["delta"] for n, d in events if n == "delta"]
    assert len(deltas) > 1
    assert "你好流式" in "".join(deltas)
    assert events[-1][0] == "done"
    assert events[-1][1]["session_id"] == "stream-test"


def test_chat_non_stream_unchanged():
    r = client.post("/chat", json={"message": "普通", "session_id": "plain-test"})
    assert r.status_code == 200
    assert set(r.json()) == {"answer", "session_id", "provider"}


def test_chat_stream_requires_auth_when_key_configured(monkeypatch):
    monkeypatch.setattr(main.settings, "api_key", "test-only-key")
    main.rate_limiter.reset()
    r = client.post("/chat", json={"message": "x", "stream": True})
    assert r.status_code == 401
    monkeypatch.setattr(main.settings, "api_key", "")


class NativeProvider(LLMProvider):
    name = "native"
    model = "native-1"
    supports_streaming = True

    def __init__(self, fail=False):
        self.fail = fail

    async def generate(self, prompt, system=None, user_id=None):
        return "unused"

    async def stream(self, prompt, system=None):
        yield StreamChunk(text="你")
        if self.fail:
            raise RuntimeError("upstream secret body should not leak")
        yield StreamChunk(text="好", usage=TokenUsage(prompt_tokens=3, completion_tokens=2, total_tokens=5))


def collect(router):
    async def run():
        return [e async for e in router.generate_stream("问题", system="s")]
    return asyncio.run(run())


def test_router_native_stream_records_usage():
    recorder = UsageRecorder()
    router = ModelRouter(NativeProvider(), usage_recorder=recorder)
    events = collect(router)
    assert [e["type"] for e in events] == ["start", "delta", "delta", "done"]
    assert events[0]["streaming"] == "native"
    assert events[-1]["answer"] == "你好"
    summary = recorder.summary()
    assert summary["by_model"][0]["calls"] == 1
    assert summary["by_model"][0]["total_tokens"] == 5


def test_router_upstream_error_event_redacted_and_recorded():
    recorder = UsageRecorder()
    router = ModelRouter(NativeProvider(fail=True), usage_recorder=recorder)
    events = collect(router)
    assert events[-1]["type"] == "error"
    assert events[-1]["code"] == "provider_error"
    assert "secret" not in json.dumps(events)
    assert recorder.summary()["by_model"][0]["failures"] == 1


def test_router_budget_reject_before_provider_and_unknown_fail_closed():
    # Call limit 0 via run max_calls already used: use token limit + unknown usage (mock-like native without usage)
    class NoUsage(NativeProvider):
        async def stream(self, prompt, system=None):
            yield StreamChunk(text="x")
    recorder = UsageRecorder()
    guard = BudgetGuard(run_limits=BudgetLimits(max_tokens=10))
    router = ModelRouter(NoUsage(), usage_recorder=recorder, budget_guard=guard)
    events = collect(router)
    assert events[-1]["type"] == "error"
    assert events[-1]["code"] == "budget_exceeded"


def test_router_disconnect_records_failure():
    class Slow(NativeProvider):
        async def stream(self, prompt, system=None):
            yield StreamChunk(text="a")
            await asyncio.sleep(10)
            yield StreamChunk(text="b")
    recorder = UsageRecorder()
    router = ModelRouter(Slow(), usage_recorder=recorder)

    async def run():
        agen = router.generate_stream("q")
        assert (await agen.__anext__())["type"] == "start"
        assert (await agen.__anext__())["type"] == "delta"
        await agen.aclose()
    asyncio.run(run())
    assert recorder.summary()["by_model"][0]["failures"] == 1


def test_openai_sse_line_parser():
    from core.llm_engine import parse_openai_stream_line
    assert parse_openai_stream_line('data: {"choices":[{"delta":{"content":"hi"}}]}').text == "hi"
    chunk = parse_openai_stream_line('data: {"choices":[],"usage":{"prompt_tokens":1,"completion_tokens":2,"total_tokens":3}}')
    assert chunk.usage.total_tokens == 3
    assert parse_openai_stream_line("data: [DONE]") is None
    assert parse_openai_stream_line(": comment") is None
    with pytest.raises(RuntimeError):
        parse_openai_stream_line("data: {bad json")


def test_openai_sse_error_event_raises_without_leaking_upstream():
    from core.llm_engine import parse_openai_stream_line
    # Mid-stream provider failures arrive as an SSE data event with
    # an "error" object after HTTP 200; it must not parse as an
    # empty chunk (which ended the stream as a partial/empty
    # "successful" answer that then got persisted).
    with pytest.raises(RuntimeError) as excinfo:
        parse_openai_stream_line(
            'data: {"error": {"message": "upstream secret detail",'
            ' "type": "server_error"}}'
        )
    assert "secret" not in str(excinfo.value)
    # An explicit null error on a normal chunk stays a normal chunk.
    chunk = parse_openai_stream_line(
        'data: {"error": null, "choices": [{"delta": {"content": "hi"}}]}'
    )
    assert chunk.text == "hi"


def test_openai_sse_malformed_shapes_raise_runtime_error():
    from core.llm_engine import parse_openai_stream_line
    for line in (
        'data: [1, 2]',
        'data: "text"',
        'data: {"choices": {"0": {"delta": {"content": "hi"}}}}',
        'data: {"choices": ["nope"]}',
        'data: {"choices": [{"delta": "nope"}]}',
        'data: {"choices": [{"delta": {"content": 42}}]}',
    ):
        with pytest.raises(RuntimeError):
            parse_openai_stream_line(line)
    # A finishing chunk without "delta" is legitimate, not malformed.
    chunk = parse_openai_stream_line(
        'data: {"choices": [{"index": 0, "finish_reason": "stop"}]}'
    )
    assert chunk.text == ""


def test_openai_provider_stream_partial_then_error_event():
    import httpx
    from core.llm_engine import OpenAICompatibleProvider

    body = (
        'data: {"choices": [{"delta": {"content": "partial"}}]}\n\n'
        'data: {"error": {"message": "upstream secret detail"}}\n\n'
    )

    def handler(request):
        return httpx.Response(
            200, text=body,
            headers={"content-type": "text/event-stream"},
        )

    provider = OpenAICompatibleProvider(
        "https://example.invalid/v1", "test-key", "m",
        transport=httpx.MockTransport(handler),
    )

    async def run():
        chunks = []
        with pytest.raises(RuntimeError) as excinfo:
            async for chunk in provider.stream("q"):
                chunks.append(chunk.text)
        assert "secret" not in str(excinfo.value)
        return chunks

    assert asyncio.run(run()) == ["partial"]


def test_router_empty_stream_is_provider_error_not_done():
    class Empty(NativeProvider):
        async def stream(self, prompt, system=None):
            return
            yield  # pragma: no cover - makes this an async generator

    recorder = UsageRecorder()
    router = ModelRouter(Empty(), usage_recorder=recorder)
    events = collect(router)
    assert [e["type"] for e in events] == ["start", "error"]
    assert events[-1]["code"] == "provider_error"
    summary = recorder.summary()["by_model"][0]
    assert summary["successes"] == 0
    assert summary["failures"] == 1


def test_router_whitespace_only_stream_is_provider_error():
    class Whitespace(NativeProvider):
        async def stream(self, prompt, system=None):
            yield StreamChunk(text="  \n")

    recorder = UsageRecorder()
    guard = BudgetGuard(window_limits=BudgetLimits(max_calls=5))
    router = ModelRouter(
        Whitespace(), usage_recorder=recorder, budget_guard=guard
    )
    events = collect(router)
    assert events[-1]["type"] == "error"
    assert events[-1]["code"] == "provider_error"
    # Settled as a failed call: counted once at begin, usage unknown
    # rather than settled as a zero-token success.
    window = guard.status()["window_usage"]
    assert window["calls"] == 1
    assert window["unknown_token_calls"] == 1


def test_router_simulated_empty_answer_is_provider_error():
    class EmptyGenerate(NativeProvider):
        supports_streaming = False

        async def generate(self, prompt, system=None):
            return ""

    recorder = UsageRecorder()
    router = ModelRouter(EmptyGenerate(), usage_recorder=recorder)
    events = collect(router)
    assert events[0]["streaming"] == "simulated"
    assert events[-1]["type"] == "error"
    assert recorder.summary()["by_model"][0]["failures"] == 1
