"""API-key authentication and per-client rate limiting.

Design notes
------------
* Authentication is opt-in: when ``API_KEY`` is empty/unset the service
  keeps its previous local-development behaviour (no key required).
  As soon as a key is configured, every non-exempt endpoint requires it.
* Only ``/health`` is exempt (from both auth and rate limiting) so that
  container/orchestrator health probes keep working without a secret.
  The OpenAPI docs are *not* exempt when a key is configured.
* Rate limiting runs before authentication so that unauthenticated
  key-guessing is throttled too.
* Client identity is the direct peer IP (``request.client.host``).
  ``X-Forwarded-For`` is deliberately ignored: it is spoofable unless a
  trusted reverse proxy overwrites it. Deployments behind such a proxy
  should enforce limits at the proxy or extend this deliberately.
* The limiter is an in-process fixed-window counter. It is appropriate
  for a single instance; multi-instance deployments need a shared store
  (e.g. Redis) or gateway-level limiting.
"""

from __future__ import annotations

import hmac
import math
import threading
import time
from typing import Callable

from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import JSONResponse

EXEMPT_PATHS = frozenset({"/health"})


class FixedWindowRateLimiter:
    """Thread-safe fixed-window counter keyed by client identity."""

    def __init__(self, clock: Callable[[], float] = time.monotonic) -> None:
        self._clock = clock
        self._lock = threading.Lock()
        # key -> (window_start, count)
        self._windows: dict[str, tuple[float, int]] = {}

    def check(self, key: str, limit: int, window_seconds: float) -> tuple[bool, int]:
        """Record one request; return ``(allowed, retry_after_seconds)``."""
        now = self._clock()
        with self._lock:
            if len(self._windows) > 1024:
                self._prune_locked(now, window_seconds)
            start, count = self._windows.get(key, (now, 0))
            if now - start >= window_seconds:
                start, count = now, 0
            if count >= limit:
                retry_after = max(1, math.ceil(window_seconds - (now - start)))
                self._windows[key] = (start, count)
                return False, retry_after
            self._windows[key] = (start, count + 1)
            return True, 0

    def _prune_locked(self, now: float, window_seconds: float) -> None:
        expired = [
            key
            for key, (start, _count) in self._windows.items()
            if now - start >= window_seconds
        ]
        for key in expired:
            del self._windows[key]

    def reset(self) -> None:
        with self._lock:
            self._windows.clear()


def _presented_key(request: Request) -> str | None:
    """Extract the caller's key from X-API-Key or Authorization: Bearer."""
    header_key = request.headers.get("x-api-key")
    if header_key:
        return header_key.strip()
    authorization = request.headers.get("authorization", "")
    scheme, _, token = authorization.partition(" ")
    if scheme.lower() == "bearer" and token.strip():
        return token.strip()
    return None


class ApiSecurityMiddleware(BaseHTTPMiddleware):
    """Rate-limit first, then enforce the configured API key (if any).

    ``settings`` is read on every request (not captured by value) so
    configuration changes and tests take effect without rebuilding the app.
    """

    def __init__(self, app, settings, rate_limiter: FixedWindowRateLimiter) -> None:
        super().__init__(app)
        self._settings = settings
        self._rate_limiter = rate_limiter

    async def dispatch(self, request: Request, call_next):
        if request.url.path in EXEMPT_PATHS:
            return await call_next(request)

        settings = self._settings
        if settings.rate_limit_enabled:
            client = request.client.host if request.client else "unknown"
            allowed, retry_after = self._rate_limiter.check(
                client,
                settings.rate_limit_requests,
                settings.rate_limit_window_seconds,
            )
            if not allowed:
                return JSONResponse(
                    status_code=429,
                    content={"detail": "请求过于频繁，请稍后再试"},
                    headers={"Retry-After": str(retry_after)},
                )

        configured_key = (settings.api_key or "").strip()
        if configured_key:
            presented = _presented_key(request)
            if presented is None or not hmac.compare_digest(
                presented, configured_key
            ):
                return JSONResponse(
                    status_code=401,
                    content={"detail": "缺少或无效的 API Key"},
                    headers={"WWW-Authenticate": "ApiKey"},
                )

        return await call_next(request)
