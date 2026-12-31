import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

import app.main as main
from app.config import Settings
from app.security import FixedWindowRateLimiter

client = TestClient(main.app)
TEST_KEY = "test-only-key-not-a-real-secret"


@pytest.fixture(autouse=True)
def _reset_security_state(monkeypatch):
    """Start each test from the shipped defaults and clean counters."""
    monkeypatch.setattr(main.settings, "api_key", "")
    monkeypatch.setattr(main.settings, "rate_limit_enabled", True)
    monkeypatch.setattr(main.settings, "rate_limit_requests", 120)
    monkeypatch.setattr(main.settings, "rate_limit_window_seconds", 60)
    main.rate_limiter.reset()
    yield
    main.rate_limiter.reset()


# --- Authentication -------------------------------------------------------


def test_no_key_configured_keeps_local_access_open():
    assert client.get("/tools").status_code == 200
    assert client.get("/health").status_code == 200


def test_configured_key_rejects_missing_and_wrong_key(monkeypatch):
    monkeypatch.setattr(main.settings, "api_key", TEST_KEY)

    missing = client.get("/tools")
    assert missing.status_code == 401
    assert missing.headers.get("www-authenticate") == "ApiKey"

    wrong = client.get("/tools", headers={"X-API-Key": "wrong-key"})
    assert wrong.status_code == 401

    wrong_bearer = client.get(
        "/tools", headers={"Authorization": "Bearer wrong-key"}
    )
    assert wrong_bearer.status_code == 401


def test_configured_key_accepts_x_api_key_and_bearer(monkeypatch):
    monkeypatch.setattr(main.settings, "api_key", TEST_KEY)

    assert (
        client.get("/tools", headers={"X-API-Key": TEST_KEY}).status_code == 200
    )
    assert (
        client.get(
            "/tools", headers={"Authorization": f"Bearer {TEST_KEY}"}
        ).status_code
        == 200
    )


def test_health_is_exempt_but_docs_are_not(monkeypatch):
    monkeypatch.setattr(main.settings, "api_key", TEST_KEY)

    assert client.get("/health").status_code == 200
    assert client.get("/openapi.json").status_code == 401
    assert (
        client.get("/openapi.json", headers={"X-API-Key": TEST_KEY}).status_code
        == 200
    )


def test_api_key_setting_is_stripped_and_blank_disables_auth():
    assert Settings(api_key="  abc  ").api_key == "abc"
    assert Settings(api_key="   ").api_key == ""


# --- Rate limiting --------------------------------------------------------


def test_rate_limit_returns_429_with_retry_after(monkeypatch):
    monkeypatch.setattr(main.settings, "rate_limit_requests", 3)

    for _ in range(3):
        assert client.get("/tools").status_code == 200
    limited = client.get("/tools")
    assert limited.status_code == 429
    assert int(limited.headers["retry-after"]) >= 1


def test_health_does_not_consume_rate_limit_budget(monkeypatch):
    monkeypatch.setattr(main.settings, "rate_limit_requests", 1)

    for _ in range(5):
        assert client.get("/health").status_code == 200
    assert client.get("/tools").status_code == 200
    assert client.get("/tools").status_code == 429
    # Health probes keep working even while the client is limited.
    assert client.get("/health").status_code == 200


def test_rate_limit_can_be_disabled(monkeypatch):
    monkeypatch.setattr(main.settings, "rate_limit_enabled", False)
    monkeypatch.setattr(main.settings, "rate_limit_requests", 1)

    for _ in range(5):
        assert client.get("/tools").status_code == 200


def test_unauthenticated_requests_are_rate_limited_too(monkeypatch):
    # Limiting runs before auth so key guessing is throttled.
    monkeypatch.setattr(main.settings, "api_key", TEST_KEY)
    monkeypatch.setattr(main.settings, "rate_limit_requests", 2)

    assert client.get("/tools").status_code == 401
    assert client.get("/tools").status_code == 401
    assert client.get("/tools").status_code == 429


def test_limiter_window_expiry_and_per_client_isolation():
    now = [1000.0]
    limiter = FixedWindowRateLimiter(clock=lambda: now[0])

    assert limiter.check("10.0.0.1", limit=2, window_seconds=60)[0]
    assert limiter.check("10.0.0.1", limit=2, window_seconds=60)[0]
    allowed, retry_after = limiter.check("10.0.0.1", limit=2, window_seconds=60)
    assert not allowed
    assert retry_after == 60

    # A different client has its own budget.
    assert limiter.check("10.0.0.2", limit=2, window_seconds=60)[0]

    # After the window passes the first client is allowed again.
    now[0] += 61
    assert limiter.check("10.0.0.1", limit=2, window_seconds=60)[0]


@pytest.mark.parametrize(
    "limit,window_seconds",
    [
        (float("nan"), 60),  # count >= nan is never true: limiter disabled
        (True, 60),  # bool silently meant limit 1
        (1.5, 60),
        ("2", 60),
        (None, 60),
        (0, 60),
        (-1, 60),
        (2, float("nan")),  # crashed math.ceil on the rejection path
        (2, float("inf")),
        (2, True),
        (2, "60"),
        (2, None),
        (2, 0),  # window reset on every request: limiter disabled
        (2, -60),
    ],
)
def test_limiter_rejects_invalid_limit_and_window(limit, window_seconds):
    limiter = FixedWindowRateLimiter(clock=lambda: 1000.0)
    with pytest.raises(ValueError):
        limiter.check("10.0.0.1", limit=limit, window_seconds=window_seconds)
    # The invalid call recorded nothing: a limit of 1 still allows
    # the first valid request, then blocks.
    assert limiter.check("10.0.0.1", limit=1, window_seconds=60)[0]
    assert not limiter.check("10.0.0.1", limit=1, window_seconds=60)[0]


def test_rate_limit_settings_are_validated():
    with pytest.raises(ValidationError):
        Settings(rate_limit_requests=0)
    with pytest.raises(ValidationError):
        Settings(rate_limit_window_seconds=0)
