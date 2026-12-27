import asyncio
import json
import logging
import time

import pytest
from fastapi.testclient import TestClient

import app.main as main
from agents.executor import AgentExecutor, AgentTimeoutError
from agents.planner import (
    Plan,
    PlanStep,
    PlanValidationError,
    StepCondition,
    StepKind,
    evaluate_condition,
    validate_plan,
)
from agents.tools import ToolRegistry
from core.budget import BudgetExceededError, BudgetGuard, BudgetLimits
from core.llm_engine import GenerationResult, LLMProvider
from core.model_router import ModelRouter
from core.usage import PriceTable, TokenUsage, UsageRecorder

client = TestClient(main.app)
ALLOWED = ["calculator", "knowledge_search"]


class _FakeKnowledgeBase:
    def search(self, query, top_k=3):
        return []


class _ConcurrencyRouter:
    def __init__(self, delay=0.2):
        self.delay = delay
        self.prompts = []
        self.active = 0
        self.max_active = 0

    async def generate(self, prompt, system=None, user_id=None):
        self.prompts.append(prompt)
        self.active += 1
        self.max_active = max(self.max_active, self.active)
        try:
            await asyncio.sleep(self.delay)
        finally:
            self.active -= 1
        return f"回答:{prompt}"


def _executor(router=None, **kwargs):
    return AgentExecutor(
        ToolRegistry(_FakeKnowledgeBase()),
        router or _ConcurrencyRouter(delay=0),
        **kwargs,
    )


# --- Parallel groups ----------------------------------------------------------


def test_parallel_group_steps_run_concurrently():
    router = _ConcurrencyRouter(delay=0.25)
    started = time.perf_counter()
    result = asyncio.run(
        _executor(router).run(
            "并行两问",
            steps=[
                {"step_id": "a", "kind": "model", "argument": "甲",
                 "parallel_group": "g1"},
                {"step_id": "b", "kind": "model", "argument": "乙",
                 "parallel_group": "g1"},
                {"step_id": "join", "kind": "model",
                 "argument": "合并 {{a.result}} 与 {{b.result}}",
                 "depends_on": ["a", "b"]},
            ],
        )
    )
    elapsed = time.perf_counter() - started
    assert router.max_active == 2
    # Two 0.25s steps overlapped; the join step adds its own 0.25s.
    assert elapsed < 0.7
    assert [s["status"] for s in result["steps"]] == ["succeeded"] * 3
    assert result["steps"][0]["parallel_group"] == "g1"
    assert result["steps"][2]["parallel_group"] is None
    assert result["result"] == "回答:合并 回答:甲 与 回答:乙"


def test_steps_without_parallel_group_stay_sequential():
    router = _ConcurrencyRouter(delay=0.05)
    result = asyncio.run(_executor(router).run("解释甲 -> 解释乙"))
    assert router.max_active == 1
    assert [s["status"] for s in result["steps"]] == ["succeeded"] * 2


def test_parallel_failure_cancels_siblings_and_aborts_rest():
    router = _ConcurrencyRouter(delay=5.0)
    started = time.perf_counter()
    with pytest.raises(ZeroDivisionError) as caught:
        asyncio.run(
            _executor(router).run(
                "并行失败",
                steps=[
                    {"step_id": "slow", "kind": "model", "argument": "慢",
                     "parallel_group": "g"},
                    {"step_id": "boom", "kind": "tool", "tool": "calculator",
                     "argument": "1 / 0", "parallel_group": "g"},
                    {"step_id": "after", "kind": "tool",
                     "tool": "calculator", "argument": "1 + 1"},
                ],
            )
        )
    assert time.perf_counter() - started < 2.0
    statuses = [s.status.value for s in caught.value.plan.steps]
    assert statuses == ["skipped", "failed", "skipped"]
    assert caught.value.plan.steps[0].skip_reason == "run_aborted"


def test_parallel_timeout_aborts_rest():
    router = _ConcurrencyRouter(delay=0.5)
    executor = _executor(router, model_timeout_seconds=0.05)
    with pytest.raises(AgentTimeoutError) as caught:
        asyncio.run(
            executor.run(
                "并行超时",
                steps=[
                    {"step_id": "slow", "kind": "model", "argument": "慢",
                     "parallel_group": "g"},
                    {"step_id": "fast", "kind": "tool",
                     "tool": "calculator", "argument": "2 + 2",
                     "parallel_group": "g"},
                    {"step_id": "after", "kind": "tool",
                     "tool": "calculator", "argument": "1 + 1"},
                ],
            )
        )
    statuses = [s.status.value for s in caught.value.plan.steps]
    assert statuses == ["timed_out", "succeeded", "skipped"]


class _CountingProvider(LLMProvider):
    name = "fake"
    model = "fake-model"

    def __init__(self, usage):
        self.usage = usage
        self.calls = 0

    async def generate(self, prompt, system=None, user_id=None):
        return "回答"

    async def generate_detailed(self, prompt, system=None):
        self.calls += 1
        await asyncio.sleep(0.05)
        return GenerationResult(text="回答", usage=self.usage)


def test_parallel_model_steps_share_one_run_budget():
    usage = TokenUsage(prompt_tokens=10, completion_tokens=5, total_tokens=15)
    provider = _CountingProvider(usage)
    recorder = UsageRecorder(price_table=PriceTable.from_json(""))
    guard = BudgetGuard(
        run_limits=BudgetLimits(max_calls=1),
        price_table=recorder.price_table,
    )
    router = ModelRouter(provider, usage_recorder=recorder, budget_guard=guard)
    executor = AgentExecutor(ToolRegistry(_FakeKnowledgeBase()), router)
    with pytest.raises(BudgetExceededError) as caught:
        asyncio.run(
            executor.run(
                "并行预算",
                steps=[
                    {"step_id": "a", "kind": "model", "argument": "甲",
                     "parallel_group": "g"},
                    {"step_id": "b", "kind": "model", "argument": "乙",
                     "parallel_group": "g"},
                    {"step_id": "after", "kind": "tool",
                     "tool": "calculator", "argument": "1 + 1"},
                ],
            )
        )
    # Reservation is atomic: exactly one of the concurrent steps
    # reaches the provider, the other is rejected by the budget
    # before contacting it. Fail-fast then cancels the in-flight
    # sibling (its result would be discarded with the aborted run),
    # so it ends skipped rather than succeeded.
    assert provider.calls == 1
    statuses = [s.status.value for s in caught.value.plan.steps]
    assert sorted(statuses[:2]) == ["failed", "skipped"]
    assert statuses[2] == "skipped"


# --- Conditional branches -----------------------------------------------------


def test_condition_selects_one_branch_and_join_runs():
    result = asyncio.run(
        _executor().run(
            "分支",
            steps=[
                {"step_id": "check", "kind": "tool", "tool": "calculator",
                 "argument": "12 * 8"},
                {"step_id": "big", "kind": "tool", "tool": "calculator",
                 "argument": "{{check.result}} + 4",
                 "depends_on": ["check"],
                 "condition": {"step_id": "check", "operator": "gt",
                               "value": "50"}},
                {"step_id": "small", "kind": "tool", "tool": "calculator",
                 "argument": "{{check.result}} + 1",
                 "depends_on": ["check"],
                 "condition": {"step_id": "check", "operator": "lte",
                               "value": "50"}},
                {"step_id": "join", "kind": "model",
                 "argument": "大:[{{big.result}}] 小:[{{small.result}}]",
                 "depends_on_any": ["big", "small"]},
            ],
        )
    )
    by_id = {s["step_id"]: s for s in result["steps"]}
    assert by_id["big"]["status"] == "succeeded"
    assert by_id["big"]["result"] == "100"
    assert by_id["small"]["status"] == "skipped"
    assert by_id["small"]["skip_reason"] == "condition_not_met"
    assert by_id["small"]["condition"] == {
        "step_id": "check", "operator": "lte", "value": "50",
    }
    # A reference to a branch that was not taken resolves to "".
    assert by_id["join"]["resolved_argument"] == "大:[100] 小:[]"
    assert result["result"] == "回答:大:[100] 小:[]"


def test_skipped_dependency_propagates_without_aborting():
    result = asyncio.run(
        _executor().run(
            "传播",
            steps=[
                {"step_id": "check", "kind": "tool", "tool": "calculator",
                 "argument": "1 + 1"},
                {"step_id": "branch", "kind": "model", "argument": "不走",
                 "depends_on": ["check"],
                 "condition": {"step_id": "check", "operator": "equals",
                               "value": "999"}},
                {"step_id": "child", "kind": "model", "argument": "也不走",
                 "depends_on": ["branch"]},
                {"step_id": "tail", "kind": "tool", "tool": "calculator",
                 "argument": "3 + 3"},
            ],
        )
    )
    by_id = {s["step_id"]: s for s in result["steps"]}
    assert by_id["branch"]["skip_reason"] == "condition_not_met"
    assert by_id["child"]["status"] == "skipped"
    assert by_id["child"]["skip_reason"] == "dependency_skipped"
    assert by_id["tail"]["status"] == "succeeded"
    assert result["result"] == "6"


def test_depends_on_any_all_skipped_skips_join_but_completes():
    result = asyncio.run(
        _executor().run(
            "全跳过",
            steps=[
                {"step_id": "check", "kind": "tool", "tool": "calculator",
                 "argument": "1 + 1"},
                {"step_id": "a", "kind": "model", "argument": "甲",
                 "depends_on": ["check"],
                 "condition": {"step_id": "check", "operator": "equals",
                               "value": "x"}},
                {"step_id": "b", "kind": "model", "argument": "乙",
                 "depends_on": ["check"],
                 "condition": {"step_id": "check", "operator": "equals",
                               "value": "y"}},
                {"step_id": "join", "kind": "model", "argument": "合并",
                 "depends_on_any": ["a", "b"]},
            ],
        )
    )
    by_id = {s["step_id"]: s for s in result["steps"]}
    assert by_id["join"]["status"] == "skipped"
    assert by_id["join"]["skip_reason"] == "dependency_skipped"
    # Result falls back to the last succeeded step in listed order.
    assert result["result"] == "2"


@pytest.mark.parametrize(
    "operator,value,result,expected",
    [
        ("equals", "96", "96", True),
        ("equals", "96", "97", False),
        ("not_equals", "96", "97", True),
        ("contains", "ell", "hello", True),
        ("not_contains", "z", "hello", True),
        ("gt", "50", "96", True),
        ("gte", "96", "96", True),
        ("lt", "50", "96", False),
        ("lte", "96", "96", True),
        ("gt", "50", "不是数字", False),
        # Non-finite on either side never matches (a model step can
        # return the text "inf"/"nan"; validate_plan rejects such
        # thresholds, evaluate_condition stays defensive).
        ("gt", "50", "inf", False),
        ("lt", "50", "-inf", False),
        ("gt", "0", "nan", False),
        ("lt", "inf", "2", False),
        ("gt", "-inf", "2", False),
        ("gte", "nan", "2", False),
        ("is_empty", None, "  ", True),
        ("is_not_empty", None, "x", True),
    ],
)
def test_evaluate_condition_operators(operator, value, result, expected):
    condition = StepCondition(step_id="s", operator=operator, value=value)
    assert evaluate_condition(condition, result) is expected


# --- Validation -----------------------------------------------------------------


def _step(step_id, **kwargs):
    kwargs.setdefault("kind", StepKind.MODEL)
    kwargs.setdefault("argument", "x")
    kwargs.setdefault("explanation", "")
    return PlanStep(step_id=step_id, **kwargs)


@pytest.mark.parametrize(
    "steps",
    [
        # condition step not declared in depends_on
        [_step("s1"), _step("s2", condition=StepCondition("s1", "equals", "x"))],
        # unknown operator
        [_step("s1"), _step("s2", depends_on=["s1"],
                            condition=StepCondition("s1", "regex", "x"))],
        # numeric condition with non-numeric value
        [_step("s1"), _step("s2", depends_on=["s1"],
                            condition=StepCondition("s1", "gt", "abc"))],
        # numeric condition with non-finite value: float() accepts
        # these (and overflows 1e999 to inf), but as a threshold
        # they would silently never/always match
        [_step("s1"), _step("s2", depends_on=["s1"],
                            condition=StepCondition("s1", "gt", "nan"))],
        [_step("s1"), _step("s2", depends_on=["s1"],
                            condition=StepCondition("s1", "lt", "inf"))],
        [_step("s1"), _step("s2", depends_on=["s1"],
                            condition=StepCondition("s1", "gt", "-inf"))],
        [_step("s1"), _step("s2", depends_on=["s1"],
                            condition=StepCondition("s1", "lt", "1e999"))],
        # value missing where required / present where forbidden
        [_step("s1"), _step("s2", depends_on=["s1"],
                            condition=StepCondition("s1", "equals", None))],
        [_step("s1"), _step("s2", depends_on=["s1"],
                            condition=StepCondition("s1", "is_empty", "x"))],
        # depends_on_any: unknown / self / duplicate / overlaps depends_on
        [_step("s1"), _step("s2", depends_on_any=["nope"])],
        [_step("s1"), _step("s2", depends_on_any=["s2"])],
        [_step("s1"), _step("s2", depends_on_any=["s1", "s1"])],
        [_step("s1"), _step("s2", depends_on=["s1"], depends_on_any=["s1"])],
        # parallel group: bad name / non-consecutive / intra-group dependency
        [_step("s1", parallel_group="bad group!")],
        [_step("s1", parallel_group="g"), _step("s2"),
         _step("s3", parallel_group="g")],
        [_step("s1", parallel_group="g"),
         _step("s2", parallel_group="g", depends_on=["s1"])],
        [_step("s1", parallel_group="g"),
         _step("s2", parallel_group="g", depends_on_any=["s1"])],
    ],
)
def test_validate_plan_rejects_bad_branch_and_parallel_specs(steps):
    with pytest.raises(PlanValidationError):
        validate_plan(Plan(task="x", steps=steps), ALLOWED)


def test_step_limit_counts_branch_steps_before_execution():
    router = _ConcurrencyRouter(delay=0)
    executor = _executor(router, max_steps=2)
    with pytest.raises(PlanValidationError, match="超过上限 2"):
        asyncio.run(
            executor.run(
                "分支超限",
                steps=[
                    {"step_id": "check", "kind": "tool",
                     "tool": "calculator", "argument": "1 + 1"},
                    {"step_id": "a", "kind": "model", "argument": "甲",
                     "depends_on": ["check"],
                     "condition": {"step_id": "check",
                                   "operator": "equals", "value": "2"}},
                    {"step_id": "b", "kind": "model", "argument": "乙",
                     "depends_on": ["check"],
                     "condition": {"step_id": "check",
                                   "operator": "equals", "value": "3"}},
                ],
            )
        )
    assert router.prompts == []


def test_audit_step_skipped_without_condition_value(caplog):
    secret = "sk-" + "b" * 24
    with caplog.at_level(logging.INFO, logger="neural_lab.agent.audit"):
        asyncio.run(
            _executor().run(
                "审计分支",
                steps=[
                    {"step_id": "check", "kind": "tool",
                     "tool": "calculator", "argument": "1 + 1"},
                    {"step_id": "branch", "kind": "model", "argument": "甲",
                     "depends_on": ["check"],
                     "condition": {"step_id": "check",
                                   "operator": "equals", "value": secret}},
                ],
            )
        )
    assert secret not in caplog.text
    events = [json.loads(r.message) for r in caplog.records]
    skipped = next(e for e in events if e["event"] == "step_skipped")
    assert skipped["step_id"] == "branch"
    assert skipped["skip_reason"] == "condition_not_met"
    assert skipped["condition_operator"] == "equals"


# --- API and backward compatibility ----------------------------------------------


def test_agent_api_parallel_and_condition_steps():
    response = client.post(
        "/agent",
        json={
            "task": "并行加分支",
            "steps": [
                {"step_id": "a", "kind": "tool", "tool": "calculator",
                 "argument": "12 * 8", "parallel_group": "g"},
                {"step_id": "b", "kind": "tool", "tool": "calculator",
                 "argument": "1 + 1", "parallel_group": "g"},
                {"step_id": "big", "kind": "tool", "tool": "calculator",
                 "argument": "{{a.result}} + 4", "depends_on": ["a"],
                 "condition": {"step_id": "a", "operator": "gt",
                               "value": "50"}},
                {"step_id": "small", "kind": "tool", "tool": "calculator",
                 "argument": "{{a.result}} + 1", "depends_on": ["a"],
                 "condition": {"step_id": "a", "operator": "lte",
                               "value": "50"}},
            ],
        },
    )
    assert response.status_code == 200
    body = response.json()
    assert body["result"] == "100"
    statuses = {s["step_id"]: s["status"] for s in body["steps"]}
    assert statuses == {
        "a": "succeeded", "b": "succeeded",
        "big": "succeeded", "small": "skipped",
    }


def test_agent_api_rejects_bad_condition():
    response = client.post(
        "/agent",
        json={
            "task": "坏条件",
            "steps": [
                {"step_id": "a", "kind": "tool", "tool": "calculator",
                 "argument": "1 + 1"},
                {"step_id": "b", "kind": "model", "argument": "甲",
                 "condition": {"step_id": "a", "operator": "equals",
                               "value": "2"}},
            ],
        },
    )
    assert response.status_code == 400


def test_single_step_new_fields_default():
    result = asyncio.run(_executor().run("计算 12 * 8"))
    (step,) = result["steps"]
    assert step["parallel_group"] is None
    assert step["condition"] is None
    assert step["depends_on_any"] == []
    assert step["skip_reason"] is None
    assert result["result"] == "96"
