import hashlib
import json
import logging

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

import app.main as main
from app.config import Settings
from core.budget import BudgetExceededError, BudgetGuard, BudgetLimits
from core.usage import UsageRecorder

client = TestClient(main.app)
ALICE_KEY = "alice-test-key-not-a-real-secret"
BOB_KEY = "bob-test-key-not-a-real-secret"
USERS_JSON = json.dumps({"alice": ALICE_KEY, "bob": BOB_KEY})


@pytest.fixture(autouse=True)
def _reset_state(monkeypatch):
    monkeypatch.setattr(main.settings, "api_key", "")
    monkeypatch.setattr(main.settings, "api_users_json", "", raising=False)
    monkeypatch.setattr(main.settings, "rate_limit_enabled", True)
    monkeypatch.setattr(main.settings, "rate_limit_requests", 120)
    main.rate_limiter.reset()
    main.app.state.usage_recorder.reset()
    main.app.state.budget_guard.reset_window()
    yield
    main.rate_limiter.reset()
    main.app.state.usage_recorder.reset()
    main.app.state.budget_guard.reset_window()


def _as(key):
    return {"X-API-Key": key}


# --- configuration --------------------------------------------------------


def test_api_users_json_accepts_plain_and_prehashed_keys():
    digest = hashlib.sha256(BOB_KEY.encode()).hexdigest()
    settings = Settings(
        api_users_json=json.dumps(
            {"alice": ALICE_KEY, "bob": {"sha256": digest}}
        )
    )
    assert settings.api_users_json


@pytest.mark.parametrize(
    "raw",
    [
        "not-json",
        "[]",
        '{"alice": ""}',
        '{"bad user!": "some-key"}',
        '{"alice": "same-key", "bob": "same-key"}',
        '{"alice": {"sha256": "xyz"}}',
        '{"alice": {"unknown": "x"}}',
    ],
)
def test_api_users_json_rejects_invalid_config(raw):
    with pytest.raises(ValidationError):
        Settings(api_users_json=raw)


def test_default_user_conflicts_with_single_api_key():
    with pytest.raises(ValidationError):
        Settings(api_key="single-key", api_users_json='{"default": "k"}')


# --- authentication ---------------------------------------------------------


def test_each_user_key_authenticates_and_wrong_key_rejected(monkeypatch):
    monkeypatch.setattr(main.settings, "api_users_json", USERS_JSON)
    assert client.get("/tools", headers=_as(ALICE_KEY)).status_code == 200
    assert client.get(
        "/tools", headers={"Authorization": f"Bearer {BOB_KEY}"}
    ).status_code == 200
    assert client.get("/tools").status_code == 401
    assert client.get("/tools", headers=_as("wrong")).status_code == 401
    assert client.get("/health").status_code == 200


def test_prehashed_key_authenticates(monkeypatch):
    digest = hashlib.sha256(ALICE_KEY.encode()).hexdigest()
    monkeypatch.setattr(
        main.settings,
        "api_users_json",
        json.dumps({"alice": {"sha256": digest}}),
    )
    assert client.get("/tools", headers=_as(ALICE_KEY)).status_code == 200
    assert client.get("/tools", headers=_as(BOB_KEY)).status_code == 401


def test_single_api_key_still_works_as_default_user(monkeypatch):
    monkeypatch.setattr(main.settings, "api_key", "single-test-key")
    monkeypatch.setattr(main.settings, "api_users_json", USERS_JSON)
    assert client.get("/tools", headers=_as("single-test-key")).status_code == 200
    usage = client.get("/usage", headers=_as("single-test-key")).json()
    assert usage["user_id"] == "default"


def test_no_keys_keeps_local_mode(monkeypatch):
    usage = client.get("/usage").json()
    assert usage["user_id"] == "local"


# --- usage isolation --------------------------------------------------------


def test_usage_is_isolated_per_user_and_keys_never_shown(monkeypatch):
    monkeypatch.setattr(main.settings, "api_users_json", USERS_JSON)
    response = client.post(
        "/chat",
        json={"message": "你好", "session_id": "multiuser-test"},
        headers=_as(ALICE_KEY),
    )
    assert response.status_code == 200

    alice = client.get("/usage", headers=_as(ALICE_KEY))
    bob = client.get("/usage", headers=_as(BOB_KEY))
    assert alice.json()["user_id"] == "alice"
    assert alice.json()["total_calls"] == 1
    assert bob.json()["user_id"] == "bob"
    assert bob.json()["total_calls"] == 0
    assert ALICE_KEY not in alice.text
    assert BOB_KEY not in bob.text


def test_usage_recorder_persists_user_and_filters(tmp_path):
    db = tmp_path / "usage.db"
    recorder = UsageRecorder(database_path=db)
    recorder.record(
        provider="mock", model="m", duration_ms=1.0, success=True,
        user_id="alice",
    )
    recorder.record(
        provider="mock", model="m", duration_ms=1.0, success=True,
        user_id="bob",
    )
    reopened = UsageRecorder(database_path=db)
    assert reopened.summary(user_id="alice")["total_calls"] == 1
    assert reopened.summary(user_id="bob")["total_calls"] == 1
    assert reopened.summary()["total_calls"] == 2
    assert {r.user_id for r in reopened.records()} == {"alice", "bob"}


# --- budget isolation -------------------------------------------------------


def test_budget_window_is_isolated_per_user():
    guard = BudgetGuard(window_limits=BudgetLimits(max_calls=1))
    guard.begin_call(provider="mock", model="m", prompt_chars=1,
                     user_id="alice")
    with pytest.raises(BudgetExceededError):
        guard.begin_call(provider="mock", model="m", prompt_chars=1,
                         user_id="alice")
    # Bob has his own window.
    guard.begin_call(provider="mock", model="m", prompt_chars=1,
                     user_id="bob")
    assert guard.status(user_id="alice")["window_usage"]["calls"] == 1
    assert guard.status(user_id="alice")["rejected_calls"] == 1
    assert guard.status(user_id="bob")["window_usage"]["calls"] == 1
    assert guard.status(user_id="bob")["rejected_calls"] == 0


def test_budget_window_per_user_persists(tmp_path):
    db = tmp_path / "budget.db"
    guard = BudgetGuard(
        window_limits=BudgetLimits(max_calls=1), database_path=db
    )
    guard.begin_call(provider="mock", model="m", prompt_chars=1,
                     user_id="alice")
    reopened = BudgetGuard(
        window_limits=BudgetLimits(max_calls=1), database_path=db
    )
    with pytest.raises(BudgetExceededError):
        reopened.begin_call(provider="mock", model="m", prompt_chars=1,
                            user_id="alice")
    reopened.begin_call(provider="mock", model="m", prompt_chars=1,
                        user_id="bob")


# --- audit ------------------------------------------------------------------


def test_agent_audit_carries_user_id_without_key(monkeypatch, caplog):
    monkeypatch.setattr(main.settings, "api_users_json", USERS_JSON)
    with caplog.at_level(logging.INFO, logger="neural_lab.agent.audit"):
        response = client.post(
            "/agent",
            json={"task": "计算 12 * 8"},
            headers=_as(ALICE_KEY),
        )
    assert response.status_code == 200
    assert ALICE_KEY not in caplog.text
    events = [json.loads(r.message) for r in caplog.records]
    assert events
    assert all(e.get("user_id") == "alice" for e in events)
