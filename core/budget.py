"""Model-call budget guard: per-run and fixed-window limits.

Limits cover three resources -- call count, provider-reported tokens,
and estimated cost -- at two scopes:

* **per run**: one agent run (all its model steps share the budget),
  or a single ``/chat`` call when no agent run is active;
* **per window**: a configurable fixed window per user (multi-user
  auth: each authenticated user has an isolated window; the legacy
  single key is user ``default``, no-auth local mode is ``local``).
  With ``database_path`` (the app passes ``DATABASE_PATH``) the window
  state -- start time, counters, unknown tallies and the rejected
  count -- is persisted to SQLite and restored on restart, so a
  restart does not reset the window. Without it the window is
  in-process only and resets on restart. The per-run scope is always
  transient: a run does not survive a restart, so there is nothing
  meaningful to persist for it.

  Instances sharing one database file share the window: every
  begin/settle/status reloads the stored state and writes it back in
  one ``BEGIN IMMEDIATE`` transaction (WAL mode, see ``core/db.py``),
  so the call-count reservation check-and-increment is atomic across
  instances/processes on that file. That is the sharing boundary --
  separate database files (or ``:memory:``) do not share a window,
  and this is not a distributed budget service. Instances sharing a
  file should use the same limits/window length; each guard enforces
  its own configured limits against the shared counters. Window expiry in
  persistent mode is anchored to wall-clock time (``window_start`` is
  stored as epoch seconds); if the wall clock moves backwards the
  window simply lasts longer, it never resets early. Changing
  ``window_seconds`` between restarts applies the new length to the
  stored start time. A failed SQLite write propagates (fail closed:
  a reservation that cannot be persisted never reaches the provider).

Every limit is opt-in: ``None`` (config value ``0``) means unlimited,
and with no limits configured behaviour is unchanged.

Enforcement happens at call boundaries, because token/cost usage is
only known after the provider responds:

* call count is reserved *before* the provider is contacted, so a
  call that would exceed the count limit is rejected without ever
  reaching the provider (and is not recorded as a provider call in
  usage stats);
* token/cost totals are checked before the call (already at/over the
  limit -> reject) and settled after it: if the settled total exceeds
  the limit the call is aborted with :class:`BudgetExceededError`
  and its result discarded, even though the provider already ran.
  A single call (or concurrent calls settling together) can therefore
  overshoot a token/cost limit by that call's usage; the guard cannot
  pre-empt an in-flight provider request.

Unknown usage is never treated as zero-cost/zero-token coverage:

* if a token limit is set and the provider reports no usable total,
  or a cost limit is set and the cost cannot be computed (no
  configured price, missing token split, or a price in a different
  currency than the budget), the call counts toward the call limit
  and is tallied as unknown in the budget status. What happens then
  is explicit configuration (``*_UNKNOWN_*_POLICY``): ``reject``
  (the default) fails closed -- pre-call when the missing price is
  knowable in advance, otherwise by aborting after the call -- while
  ``allow`` lets the call through and the corresponding budget then
  bounds only the *known* portion, which is not a hard cap on actual
  spend. Unknown counts stay visible either way.

Audit events go to the ``neural_lab.budget.audit`` logger as
single-line JSON and are content-free by construction: scope,
resource, limit, used amounts, provider/model and prompt *length*
only -- never prompt/response text or credentials.
"""

from __future__ import annotations

import contextvars
import json
import logging
import math
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path

from core.db import SqliteDatabase, normalize_database_path
from core.identity import LOCAL_USER_ID
from core.usage import PriceTable, TokenUsage

logger = logging.getLogger("neural_lab.budget.audit")

UNKNOWN_POLICIES = ("allow", "reject")

# One row per user: the shared fixed-window state. Unknown tallies
# are stored as counts, never folded into tokens/cost, so the
# unknown-usage semantics survive a restart unchanged. The legacy
# single-row budget_window_state table (pre-multi-user) is migrated
# into this table as the "local" user on first open.
_BUDGET_TABLE = """
CREATE TABLE IF NOT EXISTS budget_window_state_by_user (
    user_id TEXT PRIMARY KEY,
    window_start REAL NOT NULL,
    calls INTEGER NOT NULL CHECK (calls >= 0),
    tokens INTEGER NOT NULL CHECK (tokens >= 0),
    known_cost REAL NOT NULL CHECK (known_cost >= 0),
    unknown_token_calls INTEGER NOT NULL CHECK (unknown_token_calls >= 0),
    unknown_cost_calls INTEGER NOT NULL CHECK (unknown_cost_calls >= 0),
    rejected_calls INTEGER NOT NULL CHECK (rejected_calls >= 0)
)
"""


class BudgetExceededError(RuntimeError):
    """A model call was rejected or aborted by the budget guard.

    ``scope`` is ``"run"`` or ``"window"``; ``resource`` is one of
    ``"calls"``, ``"tokens"``, ``"cost"``, ``"unknown_tokens"`` or
    ``"unknown_cost"``. ``retry_after_seconds`` is set only for
    window-scope rejections. The message contains amounts only, never
    prompt/response text, so it is safe to return to API callers and
    to write to audit logs.
    """

    code = "budget_exceeded"

    def __init__(
        self,
        *,
        scope: str,
        resource: str,
        limit: float | None,
        used: float,
        retry_after_seconds: int | None = None,
    ):
        self.scope = scope
        self.resource = resource
        self.limit = limit
        self.used = used
        self.retry_after_seconds = retry_after_seconds
        scope_label = "单次运行" if scope == "run" else "当前窗口"
        if resource == "unknown_tokens":
            message = (
                f"模型调用预算超限：{scope_label}设置了 token 上限，"
                "但服务商未上报 token 用量，无法确认未超限，已中止"
                "（BUDGET_UNKNOWN_TOKEN_POLICY=reject）"
            )
        elif resource == "unknown_cost":
            message = (
                f"模型调用预算超限：{scope_label}设置了成本上限，"
                "但本次调用成本未知（未配置价格、服务商未上报 "
                "token 明细或币种不一致），无法确认未超限，已拒绝/中止"
                "（BUDGET_UNKNOWN_COST_POLICY=reject）"
            )
        else:
            resource_label = {
                "calls": "调用次数",
                "tokens": "token 用量",
                "cost": "已知成本",
            }[resource]
            message = (
                f"模型调用预算超限：{scope_label}{resource_label}"
                f"已达 {used:g}，上限 {limit:g}"
            )
        super().__init__(message)

    def to_detail(self) -> dict:
        """Structured API error detail (distinguishable from 429 rate limits)."""
        detail = {
            "code": self.code,
            "scope": self.scope,
            "resource": self.resource,
            "limit": self.limit,
            "used": self.used,
            "message": str(self),
        }
        if self.retry_after_seconds is not None:
            detail["retry_after_seconds"] = self.retry_after_seconds
        return detail


def _check_count_limit(name: str, value) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} 必须是至少为 1 的整数，或不设置（不限）")
    return value


def _check_cost_limit(name: str, value) -> float | None:
    if value is None:
        return None
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or value <= 0
    ):
        raise ValueError(f"{name} 必须是正的有限数，或不设置（不限）")
    return float(value)


@dataclass(frozen=True)
class BudgetLimits:
    """One scope's limits; ``None`` means that resource is unlimited."""

    max_calls: int | None = None
    max_tokens: int | None = None
    max_cost: float | None = None

    def __post_init__(self):
        object.__setattr__(
            self, "max_calls", _check_count_limit("max_calls", self.max_calls)
        )
        object.__setattr__(
            self,
            "max_tokens",
            _check_count_limit("max_tokens", self.max_tokens),
        )
        object.__setattr__(
            self, "max_cost", _check_cost_limit("max_cost", self.max_cost)
        )

    @property
    def configured(self) -> bool:
        return (
            self.max_calls is not None
            or self.max_tokens is not None
            or self.max_cost is not None
        )

    def to_dict(self) -> dict:
        return {
            "max_calls": self.max_calls,
            "max_tokens": self.max_tokens,
            "max_cost": self.max_cost,
        }


@dataclass
class _Usage:
    """Mutable counters for one scope (run or window)."""

    calls: int = 0
    tokens: int = 0
    known_cost: float = 0.0
    unknown_token_calls: int = 0
    unknown_cost_calls: int = 0

    def to_dict(self) -> dict:
        return {
            "calls": self.calls,
            "tokens": self.tokens,
            "known_cost": round(self.known_cost, 10),
            "unknown_token_calls": self.unknown_token_calls,
            "unknown_cost_calls": self.unknown_cost_calls,
        }


@dataclass
class _RunState:
    usage: _Usage = field(default_factory=_Usage)
    user_id: str = LOCAL_USER_ID


class BudgetGuard:
    """Thread-safe budget accounting shared by all model calls.

    ``price_table`` is used only to decide, before a call, whether a
    cost can possibly be known for that provider/model (the settled
    cost itself comes from the usage recorder, so pricing logic lives
    in exactly one place). ``cost_currency`` denominates the cost
    limits; a known cost in any other currency is treated as unknown
    for budget purposes rather than silently summed across currencies.
    """

    def __init__(
        self,
        *,
        run_limits: BudgetLimits | None = None,
        window_limits: BudgetLimits | None = None,
        window_seconds: float = 3600.0,
        unknown_token_policy: str = "reject",
        unknown_cost_policy: str = "reject",
        cost_currency: str | None = None,
        price_table: PriceTable | None = None,
        clock: Callable[[], float] = time.monotonic,
        database_path: str | Path | None = None,
        wall_clock: Callable[[], float] = time.time,
    ):
        if (
            isinstance(window_seconds, bool)
            or not isinstance(window_seconds, (int, float))
            or not math.isfinite(window_seconds)
            or window_seconds <= 0
        ):
            raise ValueError("BUDGET_WINDOW_SECONDS 必须是正的有限数")
        for name, policy in (
            ("BUDGET_UNKNOWN_TOKEN_POLICY", unknown_token_policy),
            ("BUDGET_UNKNOWN_COST_POLICY", unknown_cost_policy),
        ):
            if policy not in UNKNOWN_POLICIES:
                raise ValueError(
                    f"{name} 必须是 {' 或 '.join(UNKNOWN_POLICIES)}，"
                    f"收到 {policy!r}"
                )
        if cost_currency is not None:
            if not isinstance(cost_currency, str) or not cost_currency.strip():
                raise ValueError("BUDGET_CURRENCY 必须是非空字符串或不设置")
            cost_currency = cost_currency.strip()
        self.run_limits = run_limits or BudgetLimits()
        self.window_limits = window_limits or BudgetLimits()
        self.window_seconds = float(window_seconds)
        self.unknown_token_policy = unknown_token_policy
        self.unknown_cost_policy = unknown_cost_policy
        self.cost_currency = cost_currency
        self.price_table = price_table or PriceTable()
        self._clock = clock
        self._wall_clock = wall_clock
        self._lock = threading.Lock()
        self._windows: dict[str, _Usage] = {}
        self._window_starts: dict[str, float] = {}
        self._rejected_by_user: dict[str, int] = {}
        path = normalize_database_path(database_path)
        self._db = SqliteDatabase(path) if path is not None else None
        # Persistent windows are anchored to wall-clock epoch seconds
        # so expiry survives restarts; in-memory windows keep using
        # the monotonic clock, immune to wall-clock adjustments.
        self._initial_window_start = (
            wall_clock() if self._db is not None else clock()
        )
        if self._db is not None:
            with self._db.connection(write=True) as conn:
                conn.execute(_BUDGET_TABLE)
                self._migrate_legacy_locked(conn)
                if self._reload_locked(conn, LOCAL_USER_ID, self._wall_clock()):
                    # Persist a possible roll of the stored window.
                    # With no stored row, nothing is written yet: an
                    # unconfigured guard must not anchor a window that
                    # a later, configured start would inherit.
                    self._save_locked(conn, LOCAL_USER_ID)
        self._current_run: contextvars.ContextVar[_RunState | None] = (
            contextvars.ContextVar("neural_lab_budget_run", default=None)
        )

    @property
    def configured(self) -> bool:
        return self.run_limits.configured or self.window_limits.configured

    @property
    def persistent(self) -> bool:
        return self._db is not None

    # -- run scope ----------------------------------------------------

    @contextmanager
    def run_scope(self, user_id: str = LOCAL_USER_ID) -> Iterator[None]:
        """Share one per-run budget across nested model calls.

        Re-entering while a run is already active (agent executor
        wrapping, then each model step) keeps the outer run's
        counters instead of resetting them.
        """
        if self._current_run.get() is not None:
            yield
            return
        token = self._current_run.set(
            _RunState(user_id=user_id or LOCAL_USER_ID)
        )
        try:
            yield
        finally:
            self._current_run.reset(token)

    def _run_state(self, user_id: str | None = None) -> _RunState:
        state = self._current_run.get()
        if state is None or (
            user_id is not None and state.user_id != user_id
        ):
            # A bare model call is its own single-call run; a call
            # for a different user never inherits another user's run.
            state = _RunState(user_id=user_id or LOCAL_USER_ID)
            self._current_run.set(state)
        return state

    # -- per-user window state -------------------------------------------

    def _window_for(self, user_id: str) -> _Usage:
        return self._windows.setdefault(user_id, _Usage())

    def _window_start_for(self, user_id: str) -> float:
        return self._window_starts.setdefault(
            user_id, self._initial_window_start
        )

    # -- window ---------------------------------------------------------

    def _roll_window_locked(self, user_id: str, now: float) -> None:
        # Boundary matches the rate limiter: exactly at expiry resets.
        # ``now``/``_window_start`` are monotonic in in-memory mode and
        # wall-clock epoch seconds in persistent mode. A negative
        # elapsed (wall clock moved backwards) never rolls early.
        # Note rejected_calls is cumulative and is *not* reset by a
        # window roll, only by reset_window().
        if now - self._window_start_for(user_id) >= self.window_seconds:
            self._windows[user_id] = _Usage()
            self._window_starts[user_id] = now

    def _retry_after_locked(self, user_id: str, now: float) -> int:
        remaining = self.window_seconds - (
            now - self._window_start_for(user_id)
        )
        return max(1, min(math.ceil(self.window_seconds), math.ceil(remaining)))

    def _migrate_legacy_locked(self, conn) -> None:
        """Copy the pre-multi-user single-row window to user 'local'."""
        legacy = conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' "
            "AND name='budget_window_state'"
        ).fetchone()
        if legacy is None:
            return
        row = conn.execute(
            "SELECT window_start, calls, tokens, known_cost, "
            "unknown_token_calls, unknown_cost_calls, rejected_calls "
            "FROM budget_window_state WHERE id = 1"
        ).fetchone()
        if row is not None:
            conn.execute(
                "INSERT OR IGNORE INTO budget_window_state_by_user ("
                "user_id, window_start, calls, tokens, known_cost, "
                "unknown_token_calls, unknown_cost_calls, rejected_calls"
                ") VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (LOCAL_USER_ID, *row),
            )

    def _reload_locked(self, conn, user_id: str, wall_now: float) -> bool:
        """Load the stored window (persistent mode), rolling if expired.

        Returns whether a stored row existed. With no row yet, the
        in-memory initial state (anchored at construction) stands.
        """
        row = conn.execute(
            "SELECT window_start, calls, tokens, known_cost, "
            "unknown_token_calls, unknown_cost_calls, rejected_calls "
            "FROM budget_window_state_by_user WHERE user_id = ?",
            (user_id,),
        ).fetchone()
        if row is not None:
            self._window_starts[user_id] = row[0]
            self._windows[user_id] = _Usage(
                calls=row[1],
                tokens=row[2],
                known_cost=row[3],
                unknown_token_calls=row[4],
                unknown_cost_calls=row[5],
            )
            self._rejected_by_user[user_id] = row[6]
        self._roll_window_locked(user_id, wall_now)
        return row is not None

    def _save_locked(self, conn, user_id: str) -> None:
        window = self._window_for(user_id)
        conn.execute(
            "INSERT OR REPLACE INTO budget_window_state_by_user ("
            "user_id, window_start, calls, tokens, known_cost, "
            "unknown_token_calls, unknown_cost_calls, rejected_calls"
            ") VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (
                user_id,
                self._window_start_for(user_id),
                window.calls,
                window.tokens,
                window.known_cost,
                window.unknown_token_calls,
                window.unknown_cost_calls,
                self._rejected_by_user.get(user_id, 0),
            ),
        )

    @contextmanager
    def _locked_window(self, user_id: str) -> Iterator[float]:
        """Hold the lock with a current window; yield ``now``.

        In persistent mode the stored state is reloaded and written
        back inside one ``BEGIN IMMEDIATE`` transaction, making the
        caller's check-and-mutate atomic against other instances
        sharing the database file. If the caller raises, the
        transaction rolls back and the in-memory copy may be stale --
        it is reloaded on the next operation before use.
        """
        with self._lock:
            if self._db is None:
                now = self._clock()
                self._roll_window_locked(user_id, now)
                yield now
            else:
                wall_now = self._wall_clock()
                with self._db.connection(write=True) as conn:
                    existed = self._reload_locked(conn, user_id, wall_now)
                    yield wall_now
                    # Write back when there is stored state to update
                    # or this guard actually accounts calls; a purely
                    # observational unconfigured guard leaves no row.
                    if existed or self.configured:
                        self._save_locked(conn, user_id)

    # -- enforcement ----------------------------------------------------

    def begin_call(
        self, *, provider: str, model: str, prompt_chars: int,
        user_id: str = LOCAL_USER_ID,
    ) -> None:
        """Reserve one call, or raise before the provider is contacted."""
        if not self.configured:
            return
        run = self._run_state(user_id)
        user_id = run.user_id
        price_known = self.price_table.lookup(provider, model) is not None
        with self._locked_window(user_id) as now:
            error = self._precheck_locked(
                run, price_known=price_known, now=now
            )
            if error is not None:
                self._rejected_by_user[user_id] = (
                    self._rejected_by_user.get(user_id, 0) + 1
                )
            else:
                run.usage.calls += 1
                self._window_for(user_id).calls += 1
        if error is not None:
            self._emit_rejected(error, provider, model, prompt_chars, user_id)
            raise error

    def _precheck_locked(
        self, run: _RunState, *, price_known: bool, now: float
    ) -> BudgetExceededError | None:
        scopes = (
            ("run", self.run_limits, run.usage, None),
            (
                "window",
                self.window_limits,
                self._window_for(run.user_id),
                self._retry_after_locked(run.user_id, now),
            ),
        )
        for scope, limits, usage, retry_after in scopes:
            if limits.max_calls is not None and usage.calls >= limits.max_calls:
                return BudgetExceededError(
                    scope=scope,
                    resource="calls",
                    limit=limits.max_calls,
                    used=usage.calls,
                    retry_after_seconds=retry_after,
                )
            if limits.max_tokens is not None and usage.tokens >= limits.max_tokens:
                return BudgetExceededError(
                    scope=scope,
                    resource="tokens",
                    limit=limits.max_tokens,
                    used=usage.tokens,
                    retry_after_seconds=retry_after,
                )
            if limits.max_cost is not None:
                if usage.known_cost >= limits.max_cost:
                    return BudgetExceededError(
                        scope=scope,
                        resource="cost",
                        limit=limits.max_cost,
                        used=round(usage.known_cost, 10),
                        retry_after_seconds=retry_after,
                    )
                if not price_known and self.unknown_cost_policy == "reject":
                    # Knowable in advance: no price configured, so the
                    # cost can never be confirmed within budget.
                    return BudgetExceededError(
                        scope=scope,
                        resource="unknown_cost",
                        limit=limits.max_cost,
                        used=round(usage.known_cost, 10),
                        retry_after_seconds=retry_after,
                    )
        return None

    def settle_call(
        self,
        *,
        provider: str,
        model: str,
        prompt_chars: int,
        usage: TokenUsage | None,
        estimated_cost: float | None,
        cost_currency: str | None,
        user_id: str | None = None,
    ) -> None:
        """Account a completed call; abort if it pushed a scope over."""
        if not self.configured:
            return
        tokens = _effective_total_tokens(usage)
        cost_known = estimated_cost is not None and (
            self.cost_currency is None
            or (cost_currency or "").upper() == self.cost_currency.upper()
        )
        run = self._run_state(user_id)
        user_id = run.user_id
        with self._locked_window(user_id) as now:
            for counters in (run.usage, self._window_for(user_id)):
                if tokens is None:
                    counters.unknown_token_calls += 1
                else:
                    counters.tokens += tokens
                if cost_known:
                    counters.known_cost += estimated_cost
                else:
                    counters.unknown_cost_calls += 1
            error = self._postcheck_locked(
                run,
                tokens_known=tokens is not None,
                cost_known=cost_known,
                now=now,
            )
            if error is not None:
                self._rejected_by_user[user_id] = (
                    self._rejected_by_user.get(user_id, 0) + 1
                )
        if error is not None:
            self._emit_rejected(error, provider, model, prompt_chars, user_id)
            raise error

    def settle_failed_call(self, user_id: str | None = None) -> None:
        """Account a provider failure/timeout without masking its error.

        The call already counted at ``begin_call``; its token/cost
        usage is unknown (a failed or timed-out call may still be
        billed upstream), so it is tallied as unknown rather than
        silently treated as free.
        """
        if not self.configured:
            return
        run = self._run_state(user_id)
        with self._locked_window(run.user_id):
            for counters in (run.usage, self._window_for(run.user_id)):
                counters.unknown_token_calls += 1
                counters.unknown_cost_calls += 1

    def _postcheck_locked(
        self,
        run: _RunState,
        *,
        tokens_known: bool,
        cost_known: bool,
        now: float,
    ) -> BudgetExceededError | None:
        scopes = (
            ("run", self.run_limits, run.usage, None),
            (
                "window",
                self.window_limits,
                self._window_for(run.user_id),
                self._retry_after_locked(run.user_id, now),
            ),
        )
        for scope, limits, usage, retry_after in scopes:
            if limits.max_tokens is not None:
                if not tokens_known and self.unknown_token_policy == "reject":
                    return BudgetExceededError(
                        scope=scope,
                        resource="unknown_tokens",
                        limit=limits.max_tokens,
                        used=usage.tokens,
                        retry_after_seconds=retry_after,
                    )
                if usage.tokens > limits.max_tokens:
                    return BudgetExceededError(
                        scope=scope,
                        resource="tokens",
                        limit=limits.max_tokens,
                        used=usage.tokens,
                        retry_after_seconds=retry_after,
                    )
            if limits.max_cost is not None:
                if not cost_known and self.unknown_cost_policy == "reject":
                    return BudgetExceededError(
                        scope=scope,
                        resource="unknown_cost",
                        limit=limits.max_cost,
                        used=round(usage.known_cost, 10),
                        retry_after_seconds=retry_after,
                    )
                if usage.known_cost > limits.max_cost:
                    return BudgetExceededError(
                        scope=scope,
                        resource="cost",
                        limit=limits.max_cost,
                        used=round(usage.known_cost, 10),
                        retry_after_seconds=retry_after,
                    )
        return None

    # -- status / audit ---------------------------------------------------

    def status(self, user_id: str = LOCAL_USER_ID) -> dict:
        """Content-free budget status for ``GET /usage``.

        In persistent mode this reflects the stored window (including
        writes by other instances sharing the database file), rolling
        and persisting it first if it has expired.
        """
        user_id = user_id or LOCAL_USER_ID
        with self._locked_window(user_id) as now:
            window_usage = self._window_for(user_id).to_dict()
            resets_in = min(
                self.window_seconds,
                max(
                    0.0,
                    self.window_seconds
                    - (now - self._window_start_for(user_id)),
                ),
            )
            rejected = self._rejected_by_user.get(user_id, 0)
        return {
            "user_id": user_id,
            "configured": self.configured,
            "persistent": self.persistent,
            "run_limits": self.run_limits.to_dict(),
            "window_limits": self.window_limits.to_dict(),
            "window_seconds": self.window_seconds,
            "window_usage": window_usage,
            "window_resets_in_seconds": round(resets_in, 3),
            "cost_currency": self.cost_currency,
            "unknown_token_policy": self.unknown_token_policy,
            "unknown_cost_policy": self.unknown_cost_policy,
            "rejected_calls": rejected,
        }

    def reset_window(self, user_id: str | None = None) -> None:
        """Clear window counters (tests/ops; run scopes are transient).

        In persistent mode the cleared state is written back, so the
        reset applies to every instance sharing the database file.
        """
        if user_id is None:
            # Ops/test reset: clear every known user's window. In
            # persistent mode rows are deleted so other instances
            # sharing the file see the reset too.
            with self._lock:
                self._windows.clear()
                self._window_starts.clear()
                self._rejected_by_user.clear()
                if self._db is not None:
                    with self._db.connection(write=True) as conn:
                        conn.execute(
                            "DELETE FROM budget_window_state_by_user"
                        )
            return
        with self._locked_window(user_id) as now:
            self._windows[user_id] = _Usage()
            self._window_starts[user_id] = now
            self._rejected_by_user[user_id] = 0

    def _emit_rejected(
        self,
        error: BudgetExceededError,
        provider: str,
        model: str,
        prompt_chars: int,
        user_id: str = LOCAL_USER_ID,
    ) -> None:
        record = {
            "event": "budget_exceeded",
            "user_id": user_id,
            "code": error.code,
            "scope": error.scope,
            "resource": error.resource,
            "limit": error.limit,
            "used": error.used,
            "provider": provider,
            "model": model,
            "prompt_chars": prompt_chars,
        }
        if error.retry_after_seconds is not None:
            record["retry_after_seconds"] = error.retry_after_seconds
        logger.info(json.dumps(record, ensure_ascii=False, default=str))


def _effective_total_tokens(usage: TokenUsage | None) -> int | None:
    """Provider-reported total, or prompt+completion; never estimated."""
    if usage is None:
        return None
    if usage.total_tokens is not None:
        return usage.total_tokens
    if usage.prompt_tokens is not None and usage.completion_tokens is not None:
        return usage.prompt_tokens + usage.completion_tokens
    return None
