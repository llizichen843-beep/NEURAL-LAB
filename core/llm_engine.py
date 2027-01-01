from abc import ABC, abstractmethod
from dataclasses import dataclass
import json
from typing import AsyncIterator
from urllib.parse import urlparse

import httpx

from core.usage import TokenUsage


@dataclass(frozen=True)
class GenerationResult:
    """Generated text plus provider-reported token usage, if any.

    ``usage`` is ``None`` when the provider did not report token
    counts (always the case for the mock provider); counts are never
    estimated locally.
    """

    text: str
    usage: TokenUsage | None = None


@dataclass(frozen=True)
class StreamChunk:
    """One streamed delta; usage rides the final chunk when reported."""
    text: str = ""
    usage: TokenUsage | None = None


def parse_openai_stream_line(line: str) -> StreamChunk | None:
    """Parse one OpenAI-compatible SSE line; None for comments/[DONE]."""
    line = line.strip()
    if not line or line.startswith(":") or not line.startswith("data:"):
        return None
    payload = line[5:].strip()
    if payload == "[DONE]":
        return None
    try:
        data = json.loads(payload)
    except json.JSONDecodeError as exc:
        raise RuntimeError("模型服务流式返回的数据格式不符合 Chat Completions 规范") from exc
    text = ""
    try:
        choices = data.get("choices") or []
        if choices:
            text = choices[0].get("delta", {}).get("content") or ""
    except (AttributeError, IndexError, TypeError) as exc:
        raise RuntimeError("模型服务流式返回的数据格式不符合 Chat Completions 规范") from exc
    if not isinstance(text, str):
        raise RuntimeError("模型服务流式返回了非文本内容")
    return StreamChunk(text=text, usage=TokenUsage.from_provider_payload(data.get("usage")))


class LLMProvider(ABC):
    name = "base"
    model = "unknown"
    supports_streaming = False

    async def stream(self, prompt: str, system: str | None = None) -> AsyncIterator[StreamChunk]:
        raise NotImplementedError("provider does not support native streaming")
        yield  # pragma: no cover - makes this an async generator

    @abstractmethod
    async def generate(self, prompt: str, system: str | None = None) -> str:
        raise NotImplementedError

    async def generate_detailed(
        self, prompt: str, system: str | None = None
    ) -> GenerationResult:
        """Generate with usage metadata; default reports no usage."""
        text = await self.generate(prompt, system=system)
        return GenerationResult(text=text, usage=None)


class MockProvider(LLMProvider):
    name = "mock"
    model = "mock"

    async def generate(self, prompt: str, system: str | None = None) -> str:
        # Deterministic local response for setup, tests, and demonstrations.
        return (
            "【NEURAL-LAB Mock 模式】\n"
            "当前没有连接真实语言模型，因此这是一条本地演示回复。\n\n"
            f"你提出的问题是：{prompt}\n\n"
            "你可以在 .env 中配置兼容 Chat Completions API 的模型服务，"
            "再重新启动应用以获得真实模型生成结果。"
        )


class OpenAICompatibleProvider(LLMProvider):
    name = "openai_compatible"
    supports_streaming = True

    def __init__(self, base_url: str, api_key: str, model: str, timeout: float = 30.0):
        api_key = api_key.strip()
        if not api_key or api_key == "replace_with_your_api_key":
            raise ValueError("LLM_API_KEY 未配置")
        parsed_url = urlparse(base_url.strip())
        if parsed_url.scheme not in {"http", "https"} or not parsed_url.netloc:
            raise ValueError("LLM_BASE_URL 必须是有效的 http/https 地址")
        model = model.strip()
        if not model:
            raise ValueError("LLM_MODEL 不能为空")
        # Bool is an int subclass (True == 1s) and a string/None
        # timeout crashes the range comparison with TypeError instead
        # of the documented ValueError; require a real number first,
        # matching the embedding provider's timeout validation.
        if (
            isinstance(timeout, bool)
            or not isinstance(timeout, (int, float))
            or not 0 < timeout <= 300
        ):
            raise ValueError("LLM_TIMEOUT_SECONDS 必须在 0 到 300 之间")
        self.base_url = base_url.strip().rstrip("/")
        self.api_key = api_key
        self.model = model
        self.timeout = timeout

    async def generate(self, prompt: str, system: str | None = None) -> str:
        result = await self.generate_detailed(prompt, system=system)
        return result.text

    async def generate_detailed(
        self, prompt: str, system: str | None = None
    ) -> GenerationResult:
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})
        url = f"{self.base_url}/chat/completions"
        headers = {"Authorization": f"Bearer {self.api_key}"}
        payload = {"model": self.model, "messages": messages, "temperature": 0.3}
        async with httpx.AsyncClient(timeout=self.timeout) as client:
            response = await client.post(url, headers=headers, json=payload)
            response.raise_for_status()
            data = response.json()
        try:
            content = data["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise RuntimeError("模型服务返回的数据格式不符合 Chat Completions 规范") from exc
        if not isinstance(content, str) or not content.strip():
            raise RuntimeError("模型服务返回了空内容或非文本内容")
        return GenerationResult(
            text=content,
            usage=TokenUsage.from_provider_payload(data.get("usage")),
        )


    async def stream(self, prompt: str, system: str | None = None) -> AsyncIterator[StreamChunk]:
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})
        url = f"{self.base_url}/chat/completions"
        headers = {"Authorization": f"Bearer {self.api_key}"}
        payload = {
            "model": self.model, "messages": messages, "temperature": 0.3,
            "stream": True, "stream_options": {"include_usage": True},
        }
        async with httpx.AsyncClient(timeout=self.timeout) as client:
            async with client.stream("POST", url, headers=headers, json=payload) as response:
                response.raise_for_status()
                async for line in response.aiter_lines():
                    chunk = parse_openai_stream_line(line)
                    if chunk is not None and (chunk.text or chunk.usage is not None):
                        yield chunk
