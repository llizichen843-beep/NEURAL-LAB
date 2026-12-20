"""Caller identity propagation (multi-user auth).

The security middleware authenticates each request to a user id and
stores it on ``request.state``; handlers pass it explicitly to the
model router / agent executor. This context variable carries the same
id to code that cannot take a parameter everywhere (audit emission),
and defaults to the local-development user when no key is configured.
User ids are operator-chosen names -- never keys -- so they are safe
in usage records, budget state and audit logs.
"""

from __future__ import annotations

import contextvars
from collections.abc import Iterator
from contextlib import contextmanager

# No API key configured: local development, auth disabled.
LOCAL_USER_ID = "local"
# The legacy single API_KEY authenticates as this user.
DEFAULT_USER_ID = "default"

_current_user: contextvars.ContextVar[str] = contextvars.ContextVar(
    "neural_lab_user_id", default=LOCAL_USER_ID
)


def current_user_id() -> str:
    return _current_user.get()


@contextmanager
def user_scope(user_id: str) -> Iterator[None]:
    token = _current_user.set(user_id or LOCAL_USER_ID)
    try:
        yield
    finally:
        _current_user.reset(token)
