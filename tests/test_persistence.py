"""Usage/budget SQLite persistence: restart, sharing, bounds, migration.

Restart is simulated by building a fresh recorder/guard on the same
database file, which is exactly what a process restart does.
"""

import asyncio
import sqlite3
import threading

import pytest

from app.config import Settings
from core.budget import BudgetExceededError, BudgetGuard, BudgetLimits
from core.model_router import build_model_router
from core.usage import PriceTable, TokenUsage, UsageRecorder

PRICING_JSON = (
    '{"mock/mock": {"input_per_1k_tokens": 1.0,'
    ' "output_per_1k_tokens": 2.0, "currency": "USD"}}'
)


def _record(recorder, **overrides):
    kwargs = dict(
        provider="mock",
        model="mock",
        duration_ms=12.5,
        success=True,
        prompt_chars=10,
        response_chars=20,
        usage=TokenUsage(prompt_tokens=100, completion_tokens=50, total_tokens=150),
    )
    kwargs.update(overrides)
    return recorder.record(**kwargs)


# --- Usage persistence -------------------------------------------------------


def test_usage_records_survive_restart_with_unknowns_intact(tmp_path):
    db = str(tmp_path / "lab.db")
    recorder = UsageRecorder(
        price_table=PriceTable.from_json(PRICING_JSON), database_path=db
    )
    _record(recorder)  # priced: 0.1 + 0.1 = 0.2 USD
    _record(recorder, usage=None, response_chars=None)  # unknown tokens/cost
    _record(
        recorder,
        success=False,
        error_type="TimeoutError",
        response_chars=None,
        usage=None,
    )

    restored = UsageRecorder(
        price_table=PriceTable.from_json(PRICING_JSON), database_path=db
    )
    records = restored.records()
    assert [r.success for r in records] == [True, True, False]
    assert records[0].usage == TokenUsage(100, 50, 150)
    assert records[0].estimated_cost == pytest.approx(0.2)
    assert records[0].cost_currency == "USD"
    # Unknown stays unknown after the round trip, never zero.
    assert records[1].usage is None
    assert records[1].estimated_cost is None
    assert records[1].cost_currency is None
    assert records[2].error_type == "TimeoutError"
    assert records[2].response_chars is None

    summary = restored.summary()
    assert summary["persistent"] is True
    assert summary["total_calls"] == 3
    (group,) = summary["by_model"]
    assert group["calls_without_token_usage"] == 2
    assert group["cost_unknown_calls"] == 2
    assert group["known_cost_total"] == pytest.approx(0.2)


def test_usage_table_stores_no_content_columns(tmp_path):
    db = str(tmp_path / "lab.db")
    recorder = UsageRecorder(database_path=db)
    _record(recorder, prompt_chars=7)
    with sqlite3.connect(db) as conn:
        columns = {
            row[1] for row in conn.execute("PRAGMA table_info(usage_records)")
        }
        row = conn.execute("SELECT prompt_chars FROM usage_records").fetchone()
    assert columns == {
        "id", "provider", "model", "duration_ms", "success", "error_type",
        "prompt_chars", "response_chars", "has_token_usage",
        "prompt_tokens", "completion_tokens", "total_tokens",
        "estimated_cost", "cost_currency", "recorded_at", "user_id",
    }
    assert row == (7,)


def test_usage_retention_bounded_in_db_and_on_restart(tmp_path):
    db = str(tmp_path / "lab.db")
    recorder = UsageRecorder(max_records=3, database_path=db)
    for i in range(5):
        _record(recorder, prompt_chars=i)
    with sqlite3.connect(db) as conn:
        assert conn.execute("SELECT COUNT(*) FROM usage_records").fetchone()[0] == 3
    restored = UsageRecorder(max_records=3, database_path=db)
    assert [r.prompt_chars for r in restored.records()] == [2, 3, 4]
    # Lowering the bound prunes on startup.
    shrunk = UsageRecorder(max_records=1, database_path=db)
    assert [r.prompt_chars for r in shrunk.records()] == [4]
    with sqlite3.connect(db) as conn:
        assert conn.execute("SELECT COUNT(*) FROM usage_records").fetchone()[0] == 1


def test_usage_reset_clears_persisted_records(tmp_path):
    db = str(tmp_path / "lab.db")
    recorder = UsageRecorder(database_path=db)
    _record(recorder)
    recorder.reset()
    assert UsageRecorder(database_path=db).records() == []


def test_usage_instances_sharing_file_see_each_other(tmp_path):
    db = str(tmp_path / "lab.db")
    first = UsageRecorder(database_path=db)
    second = UsageRecorder(database_path=db)
    _record(first)
    assert second.summary()["total_calls"] == 1
    _record(second)
    assert first.summary()["total_calls"] == 2
    first.reset()
    assert second.summary()["total_calls"] == 0


def test_usage_concurrent_writers_lose_nothing(tmp_path):
    db = str(tmp_path / "lab.db")
    recorders = [UsageRecorder(max_records=1000, database_path=db) for _ in range(2)]

    def write(recorder):
        for _ in range(25):
            _record(recorder)

    threads = [threading.Thread(target=write, args=(r,)) for r in recorders]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert UsageRecorder(database_path=db).summary()["total_calls"] == 50


def test_usage_in_memory_default_unchanged():
    recorder = UsageRecorder()
    _record(recorder)
    assert recorder.persistent is False
    assert recorder.summary()["persistent"] is False
    assert UsageRecorder().records() == []


def test_invalid_database_path_rejected():
    with pytest.raises(ValueError):
        UsageRecorder(database_path="  ")
    with pytest.raises(ValueError):
        BudgetGuard(database_path="")


def test_memory_database_works_within_instance_only():
    recorder = UsageRecorder(database_path=":memory:")
    _record(recorder)
    assert recorder.summary()["total_calls"] == 1
    # A separate :memory: store is a separate database.
    assert UsageRecorder(database_path=":memory:").records() == []


# --- Budget window persistence -----------------------------------------------


def _guard(db, wall, **kwargs):
    kwargs.setdefault("window_limits", BudgetLimits(max_calls=2))
    kwargs.setdefault("window_seconds", 3600)
    return BudgetGuard(database_path=db, wall_clock=lambda: wall[0], **kwargs)


def test_budget_window_survives_restart_and_still_enforces(tmp_path):
    db = str(tmp_path / "lab.db")
    wall = [1_000_000.0]
    guard = _guard(db, wall)
    guard.begin_call(provider="mock", model="mock", prompt_chars=1)
    guard.settle_call(
        provider="mock", model="mock", prompt_chars=1,
        usage=TokenUsage(10, 5, 15), estimated_cost=0.3, cost_currency="USD",
    )
    wall[0] += 600  # 10 minutes pass, then "restart"
    restored = _guard(db, wall)
    status = restored.status()
    assert status["persistent"] is True
    assert status["window_usage"] == {
        "calls": 1,
        "tokens": 15,
        "known_cost": 0.3,
        "unknown_token_calls": 0,
        "unknown_cost_calls": 0,
    }
    assert status["window_resets_in_seconds"] == pytest.approx(3000)
    # One more call fits, the next is rejected by the restored window.
    restored.begin_call(provider="mock", model="mock", prompt_chars=1)
    with pytest.raises(BudgetExceededError) as caught:
        restored.begin_call(provider="mock", model="mock", prompt_chars=1)
    assert caught.value.scope == "window"
    assert caught.value.resource == "calls"
    assert caught.value.retry_after_seconds == 3000
    # The rejection itself is persisted.
    assert _guard(db, wall).status()["rejected_calls"] == 1


def test_budget_window_expired_during_downtime_rolls_on_restart(tmp_path):
    db = str(tmp_path / "lab.db")
    wall = [1_000_000.0]
    guard = _guard(db, wall)
    guard.begin_call(provider="mock", model="mock", prompt_chars=1)
    guard.begin_call(provider="mock", model="mock", prompt_chars=1)
    wall[0] += 3600  # exactly at expiry while "down"
    restored = _guard(db, wall)
    assert restored.status()["window_usage"]["calls"] == 0
    restored.begin_call(provider="mock", model="mock", prompt_chars=1)
    assert restored.status()["window_usage"]["calls"] == 1


def test_budget_unknown_tallies_and_failures_persist(tmp_path):
    db = str(tmp_path / "lab.db")
    wall = [1_000_000.0]
    guard = _guard(
        db, wall,
        window_limits=BudgetLimits(max_calls=10, max_tokens=100, max_cost=5.0),
        unknown_token_policy="allow",
        unknown_cost_policy="allow",
        cost_currency="USD",
    )
    guard.begin_call(provider="mock", model="mock", prompt_chars=1)
    guard.settle_call(
        provider="mock", model="mock", prompt_chars=1,
        usage=None, estimated_cost=None, cost_currency=None,
    )
    guard.begin_call(provider="mock", model="mock", prompt_chars=1)
    guard.settle_failed_call()
    usage = _guard(db, wall).status()["window_usage"]
    assert usage["calls"] == 2
    assert usage["tokens"] == 0
    assert usage["known_cost"] == 0.0
    assert usage["unknown_token_calls"] == 2
    assert usage["unknown_cost_calls"] == 2


def test_budget_reset_window_persists(tmp_path):
    db = str(tmp_path / "lab.db")
    wall = [1_000_000.0]
    guard = _guard(db, wall)
    guard.begin_call(provider="mock", model="mock", prompt_chars=1)
    guard.reset_window()
    status = _guard(db, wall).status()
    assert status["window_usage"]["calls"] == 0
    assert status["rejected_calls"] == 0
    assert status["window_resets_in_seconds"] == pytest.approx(3600)


def test_budget_instances_sharing_file_share_window(tmp_path):
    db = str(tmp_path / "lab.db")
    wall = [1_000_000.0]
    first, second = _guard(db, wall), _guard(db, wall)
    first.begin_call(provider="mock", model="mock", prompt_chars=1)
    second.begin_call(provider="mock", model="mock", prompt_chars=1)
    # Limit is 2 across both instances, not 2 each.
    with pytest.raises(BudgetExceededError):
        first.begin_call(provider="mock", model="mock", prompt_chars=1)
    assert second.status()["window_usage"]["calls"] == 2


def test_budget_concurrent_reservations_never_overshoot(tmp_path):
    db = str(tmp_path / "lab.db")
    wall = [1_000_000.0]
    guards = [
        _guard(db, wall, window_limits=BudgetLimits(max_calls=10))
        for _ in range(2)
    ]
    accepted = []
    lock = threading.Lock()

    def attempt(guard):
        try:
            guard.begin_call(provider="mock", model="mock", prompt_chars=1)
        except BudgetExceededError:
            return
        with lock:
            accepted.append(1)

    threads = [
        threading.Thread(target=attempt, args=(guards[i % 2],))
        for i in range(30)
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(accepted) == 10
    assert guards[0].status()["window_usage"]["calls"] == 10
    assert guards[0].status()["rejected_calls"] == 20


def test_budget_wall_clock_backwards_never_resets_early(tmp_path):
    db = str(tmp_path / "lab.db")
    wall = [1_000_000.0]
    guard = _guard(db, wall)
    guard.begin_call(provider="mock", model="mock", prompt_chars=1)
    wall[0] -= 7200  # clock jumps backwards across the restart
    status = _guard(db, wall).status()
    assert status["window_usage"]["calls"] == 1
    assert status["window_resets_in_seconds"] <= 3600


def test_budget_window_seconds_change_applies_to_stored_start(tmp_path):
    db = str(tmp_path / "lab.db")
    wall = [1_000_000.0]
    _guard(db, wall).begin_call(provider="mock", model="mock", prompt_chars=1)
    wall[0] += 1800
    # Shortened window: already expired relative to the stored start.
    short = _guard(db, wall, window_seconds=900)
    assert short.status()["window_usage"]["calls"] == 0
    # Lengthened window on a fresh state keeps counting.
    _guard(db, wall).begin_call(provider="mock", model="mock", prompt_chars=1)
    wall[0] += 1800
    long = _guard(db, wall, window_seconds=7200)
    assert long.status()["window_usage"]["calls"] == 1
    assert long.status()["window_resets_in_seconds"] == pytest.approx(5400)


def test_budget_in_memory_default_unchanged():
    guard = BudgetGuard(window_limits=BudgetLimits(max_calls=1))
    guard.begin_call(provider="mock", model="mock", prompt_chars=1)
    assert guard.persistent is False
    assert guard.status()["persistent"] is False
    # A fresh in-memory guard starts from zero (old behaviour).
    fresh = BudgetGuard(window_limits=BudgetLimits(max_calls=1))
    assert fresh.status()["window_usage"]["calls"] == 0


# --- Migration / wiring --------------------------------------------------------


def test_old_database_gains_tables_without_touching_existing_data(tmp_path):
    db = str(tmp_path / "lab.db")
    with sqlite3.connect(db) as conn:
        conn.execute(
            "CREATE TABLE messages (id INTEGER PRIMARY KEY AUTOINCREMENT,"
            " session_id TEXT NOT NULL, role TEXT NOT NULL,"
            " content TEXT NOT NULL,"
            " created_at DATETIME DEFAULT CURRENT_TIMESTAMP)"
        )
        conn.execute(
            "INSERT INTO messages(session_id, role, content)"
            " VALUES ('s', 'user', '旧消息')"
        )
        conn.execute(
            "CREATE TABLE knowledge_chunks (id INTEGER PRIMARY KEY"
            " AUTOINCREMENT, title TEXT NOT NULL, text TEXT NOT NULL,"
            " created_at DATETIME DEFAULT CURRENT_TIMESTAMP)"
        )
        conn.execute(
            "INSERT INTO knowledge_chunks(title, text) VALUES ('旧文档', '正文')"
        )
    recorder = UsageRecorder(database_path=db)
    _record(recorder)
    wall = [1_000_000.0]
    _guard(db, wall).begin_call(provider="mock", model="mock", prompt_chars=1)
    with sqlite3.connect(db) as conn:
        assert conn.execute("SELECT content FROM messages").fetchone() == ("旧消息",)
        assert conn.execute("SELECT title FROM knowledge_chunks").fetchone() == ("旧文档",)
        tables = {
            row[0]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            )
        }
    assert {"usage_records", "budget_window_state_by_user"} <= tables
    assert UsageRecorder(database_path=db).summary()["total_calls"] == 1


def test_build_model_router_persists_usage_and_window_across_restart(tmp_path):
    settings = Settings(
        _env_file=None,
        llm_provider="mock",
        database_path=str(tmp_path / "lab.db"),
        budget_window_max_calls=1,
    )
    router = build_model_router(settings)
    asyncio.run(router.generate("你好"))
    assert router.usage_summary()["total_calls"] == 1
    assert router.usage_summary()["persistent"] is True
    assert router.usage_summary()["budget"]["persistent"] is True

    # "Restart": a rebuilt router on the same DATABASE_PATH sees the
    # recorded call and the exhausted window.
    rebuilt = build_model_router(settings)
    assert rebuilt.usage_summary()["total_calls"] == 1
    assert rebuilt.usage_summary()["budget"]["window_usage"]["calls"] == 1
    with pytest.raises(BudgetExceededError) as caught:
        asyncio.run(rebuilt.generate("你好"))
    assert caught.value.scope == "window"
    # The rejected call never reached the provider, so no new record.
    assert rebuilt.usage_summary()["total_calls"] == 1


def test_unconfigured_guard_does_not_anchor_window(tmp_path):
    db = str(tmp_path / "lab.db")
    wall = [1_000_000.0]
    idle = BudgetGuard(database_path=db, wall_clock=lambda: wall[0])
    idle.status()
    with sqlite3.connect(db) as conn:
        assert conn.execute(
            "SELECT COUNT(*) FROM budget_window_state_by_user"
        ).fetchone()[0] == 0
    # Enabling limits later anchors the window at that start, not at
    # the earlier unconfigured run.
    wall[0] += 1800
    guard = _guard(db, wall)
    assert guard.status()["window_resets_in_seconds"] == pytest.approx(3600)
