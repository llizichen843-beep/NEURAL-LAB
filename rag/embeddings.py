"""Embedding providers for hybrid retrieval.

Two providers, no new dependencies:

- ``HashingEmbedder`` (default): a deterministic, fully offline
  signed-hashing vector over tokens, Chinese bigrams and Latin
  character n-grams. It captures lexical/subword similarity (e.g.
  "retrieval" vs "retriever") but it is *not* a neural semantic
  model and is never presented as one.
- ``OpenAICompatibleEmbedder`` (opt-in): calls an OpenAI-compatible
  ``POST /embeddings`` endpoint via httpx (already a dependency).
  Configure it with ``EMBEDDING_PROVIDER=openai_compatible`` plus a
  model and API key; failures raise :class:`EmbeddingError` without
  leaking the key or the upstream response body.

``EMBEDDING_PROVIDER=none`` disables embeddings entirely and
restores the pure TF-IDF baseline exactly.
"""

import hashlib
import math
import re
from collections import Counter
from typing import Protocol, runtime_checkable

import httpx


class EmbeddingError(RuntimeError):
    """Embedding provider failed or returned an invalid response."""


@runtime_checkable
class Embedder(Protocol):
    name: str
    dimension: int | None

    def embed(self, texts: list[str]) -> list[list[float]]:
        ...


def cosine_similarity(a: list[float], b: list[float]) -> float:
    if len(a) != len(b):
        raise EmbeddingError("embedding 维度不一致")

    def scaled(vector: list[float]) -> list[float] | None:
        # Cosine is scale-invariant, so divide by the largest component
        # first: squaring raw components overflows to inf (identical
        # 1e308 vectors scored nan) or underflows to 0 (identical
        # 1e-200 vectors scored 0.0) even though every component is
        # finite -- a provider may return unnormalized vectors.
        scale = max((abs(value) for value in vector), default=0.0)
        if scale == 0.0:
            return None
        result = [value / scale for value in vector]
        if not all(math.isfinite(value) for value in result):
            raise EmbeddingError("embedding 包含非有限数值")
        return result

    scaled_a, scaled_b = scaled(a), scaled(b)
    if scaled_a is None or scaled_b is None:
        return 0.0
    dot = sum(x * y for x, y in zip(scaled_a, scaled_b))
    norm_a = math.sqrt(sum(x * x for x in scaled_a))
    norm_b = math.sqrt(sum(y * y for y in scaled_b))
    # Clamp rounding overshoot: cosine is mathematically in [-1, 1].
    return max(-1.0, min(1.0, dot / (norm_a * norm_b)))


def _features(text: str) -> Counter:
    compact = re.sub(r"\s+", "", text.lower())
    features: Counter = Counter()
    for token in re.findall(r"[a-z0-9_]+|[\u4e00-\u9fff]", compact):
        features[token] += 1.0
        if re.fullmatch(r"[a-z0-9_]+", token) and len(token) >= 3:
            padded = f"^{token}$"
            for size in (3, 4, 5):
                for i in range(len(padded) - size + 1):
                    features[padded[i : i + size]] += 0.5
    for i in range(max(0, len(compact) - 1)):
        pair = compact[i : i + 2]
        if all("\u4e00" <= char <= "\u9fff" for char in pair):
            features[pair] += 1.0
    return features


class HashingEmbedder:
    """Deterministic offline subword hashing vectors (not neural)."""

    name = "hashing"

    def __init__(self, dimension: int = 384):
        # A float dimension (384.0, 16.5) passes the range check below
        # and only crashes later in embed() when sizing the vector;
        # reject non-integers (bool included) at construction.
        if isinstance(dimension, bool) or not isinstance(dimension, int):
            raise ValueError("embedding dimension 必须在 16 到 8192 之间")
        if not 16 <= dimension <= 8192:
            raise ValueError("embedding dimension 必须在 16 到 8192 之间")
        self.dimension = dimension

    def embed(self, texts: list[str]) -> list[list[float]]:
        vectors = []
        for text in texts:
            vector = [0.0] * self.dimension
            for feature, count in _features(text).items():
                digest = hashlib.blake2b(
                    feature.encode("utf-8"), digest_size=8
                ).digest()
                value = int.from_bytes(digest, "little")
                index = value % self.dimension
                sign = 1.0 if (value >> 63) == 0 else -1.0
                vector[index] += sign * (1.0 + math.log(count))
            norm = math.sqrt(sum(v * v for v in vector))
            if norm > 0:
                vector = [v / norm for v in vector]
            vectors.append(vector)
        return vectors


class OpenAICompatibleEmbedder:
    """Opt-in neural embeddings via an OpenAI-compatible endpoint."""

    name = "openai_compatible"

    def __init__(
        self,
        *,
        base_url: str,
        api_key: str,
        model: str,
        timeout_seconds: float = 30.0,
        transport: httpx.BaseTransport | None = None,
    ):
        base_url = base_url.strip().rstrip("/")
        if not base_url:
            raise ValueError("embedding base_url 不能为空")
        if not api_key.strip():
            raise ValueError("embedding api_key 不能为空")
        if not model.strip():
            raise ValueError("embedding model 不能为空")
        # NaN slips past a plain <= 0 check and inf means no timeout
        # at all; both must fail here instead of inside httpx.
        if (
            isinstance(timeout_seconds, bool)
            or not isinstance(timeout_seconds, (int, float))
            or not math.isfinite(timeout_seconds)
            or timeout_seconds <= 0
        ):
            raise ValueError("embedding timeout 必须为正数")
        self.base_url = base_url
        self._api_key = api_key.strip()
        self.model = model.strip()
        self.timeout_seconds = timeout_seconds
        self._transport = transport
        self.dimension: int | None = None

    def embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        try:
            with httpx.Client(
                timeout=self.timeout_seconds, transport=self._transport
            ) as client:
                response = client.post(
                    f"{self.base_url}/embeddings",
                    headers={
                        "Authorization": f"Bearer {self._api_key}",
                        "Content-Type": "application/json",
                    },
                    json={"model": self.model, "input": texts},
                )
                response.raise_for_status()
                payload = response.json()
        except (httpx.HTTPError, httpx.InvalidURL) as exc:
            # InvalidURL (bad base_url or malformed proxy env) is not an
            # HTTPError subclass; it must surface as EmbeddingError too,
            # not as a raw traceback. Verified 2026-12-27 against a real
            # local embedding endpoint with a malformed NO_PROXY.
            # Never echo the key or upstream body.
            raise EmbeddingError(
                f"embedding provider 请求失败（{type(exc).__name__}）"
            ) from None
        except ValueError:
            raise EmbeddingError("embedding provider 返回了无效 JSON") from None

        data = payload.get("data") if isinstance(payload, dict) else None
        if not isinstance(data, list) or len(data) != len(texts):
            raise EmbeddingError("embedding provider 返回数量与输入不一致")
        vectors: list[list[float] | None] = [None] * len(texts)
        for item in data:
            if not isinstance(item, dict):
                raise EmbeddingError("embedding provider 返回格式无效")
            index = item.get("index")
            embedding = item.get("embedding")
            if (
                not isinstance(index, int)
                or not 0 <= index < len(texts)
                or vectors[index] is not None
                or not isinstance(embedding, list)
                or not embedding
                or not all(
                    isinstance(v, (int, float)) and math.isfinite(v)
                    for v in embedding
                )
            ):
                raise EmbeddingError("embedding provider 返回格式无效")
            vectors[index] = [float(v) for v in embedding]
        if any(vector is None for vector in vectors):
            raise EmbeddingError("embedding provider 返回缺少条目")
        dimensions = {len(vector) for vector in vectors if vector is not None}
        if len(dimensions) != 1:
            raise EmbeddingError("embedding 维度不一致")
        dimension = dimensions.pop()
        if self.dimension is None:
            self.dimension = dimension
        elif self.dimension != dimension:
            raise EmbeddingError("embedding 维度与此前不一致")
        return [vector for vector in vectors if vector is not None]


def build_embedder(
    *,
    provider: str = "hashing",
    dimension: int = 384,
    base_url: str = "",
    api_key: str = "",
    model: str = "",
    timeout_seconds: float = 30.0,
) -> Embedder | None:
    provider = provider.strip().lower()
    if provider == "none":
        return None
    if provider == "hashing":
        return HashingEmbedder(dimension=dimension)
    if provider == "openai_compatible":
        if not model.strip() or not api_key.strip():
            raise ValueError(
                "EMBEDDING_PROVIDER=openai_compatible 需要配置 "
                "EMBEDDING_MODEL 与 API key（EMBEDDING_API_KEY 或 LLM_API_KEY）"
            )
        return OpenAICompatibleEmbedder(
            base_url=base_url,
            api_key=api_key,
            model=model,
            timeout_seconds=timeout_seconds,
        )
    raise ValueError(
        "EMBEDDING_PROVIDER 必须是 hashing、openai_compatible 或 none"
    )
