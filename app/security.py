"""API-key authentication and per-client rate limiting.

Design notes
------------
* Authentication is opt-in: when neither ``API_KEY`` nor
  ``API_USERS_JSON`` is configured the service keeps its previous
  local-development behaviour (no key required, user ``local``).
  As soon as any key is configured, every non-exempt endpoint
  requires one. ``API_KEY`` authenticates as user ``default``;
  ``API_USERS_JSON`` gives each user an independent key (see
  ``core/users.py`` -- only SHA-256 digests are kept, compared in
  constant time). The authenticated user id lands on
  ``request.state.user_id`` and drives usage/budget isolation.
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

import math
import threading
import time
from typing import Callable

from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import JSONResponse

from core.identity import LOCAL_USER_ID, user_scope
from core.users import authenticate_key, parse_user_keys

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
        # Fail closed on invalid configuration instead of silently
        # disabling the limiter: a NaN limit never satisfies
        # ``count >= limit``, a non-positive window resets on every
        # request, and a NaN/inf window crashes math.ceil on the
        # rejection path. Bool is an int subclass (True == limit 1).
        # Settings already bounds these, but the limiter must not
        # depend on every caller doing so. Reject before recording
        # anything so an invalid call consumes no budget.
        if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
            raise ValueError("rate limit must be a positive integer")
        if (
            isinstance(window_seconds, bool)
            or not isinstance(window_seconds, (int, float))
            or not math.isfinite(window_seconds)
            or window_seconds <= 0
        ):
            raise ValueError("rate limit window must be a positive finite number")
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
        # (api_key, api_users_json) -> {user_id: digest}; rebuilt only
        # when the live settings actually change.
        self._registry_cache: tuple[tuple[str, str], dict[str, str]] | None = None

    def _registry(self, settings) -> dict[str, str]:
        cache_key = (settings.api_key or "", settings.api_users_json or "")
        if self._registry_cache is None or self._registry_cache[0] != cache_key:
            self._registry_cache = (
                cache_key,
                parse_user_keys(settings.api_key, settings.api_users_json),
            )
        return self._registry_cache[1]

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

        registry = self._registry(settings)
        if registry:
            user_id = authenticate_key(_presented_key(request), registry)
            if user_id is None:
                return JSONResponse(
                    status_code=401,
                    content={"detail": "缺少或无效的 API Key"},
                    headers={"WWW-Authenticate": "ApiKey"},
                )
        else:
            user_id = LOCAL_USER_ID
        request.state.user_id = user_id
        with user_scope(user_id):
            return await call_next(request)
