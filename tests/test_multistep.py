import asyncio
import json
import logging

import pytest
from fastapi.testclient import TestClient

import app.main as main
from agents.executor import AgentExecutor, AgentTimeoutError
from agents.planner import (
    Plan,
    PlanStep,
    PlanValidationError,
    StepKind,
    make_plan,
    validate_plan,
)
from agents.tools import ToolRegistry
from app.config import Settings
from core.budget import BudgetExceededError, BudgetGuard, BudgetLimits
from core.llm_engine import GenerationResult, LLMProvider
from core.model_router import ModelRouter
from core.usage import PriceTable, TokenUsage, UsageRecorder

client = TestClient(main.app)

ALLOWED = ["calculator", "knowledge_search"]


class _FakeKnowledgeBase:
    def __init__(self, results=None):
        self.results = results or []

    def search(self, query, top_k=3):
        return self.results


class _RecordingRouter:
    def __init__(self, answer="模型回答", delay=0.0):
        self.answer = answer
        self.delay = delay
        self.prompts = []

    async def generate(self, prompt, system=None, user_id=None):
        self.prompts.append(prompt)
        if self.delay:
            await asyncio.sleep(self.delay)
        return self.answer


def _executor(router=None, kb=None, **kwargs):
    return AgentExecutor(
        ToolRegistry(kb or _FakeKnowledgeBase()),
        router or _RecordingRouter(),
        **kwargs,
    )


# --- Multi-step success and result passing -----------------------------------


def test_chain_task_passes_result_between_tool_steps():
    result = asyncio.run(
        _executor().run("计算 12 * 8 -> 计算 {{step-1.result}} + 4")
    )
    assert result["result"] == "100"
    # Legacy fields keep their single-step meaning: first step's
    # explanation/tool, last step's result.
    assert result["tool"] == "calculator"
    assert "计算器" in result["plan"]
    first, second = result["steps"]
    assert first["status"] == second["status"] == "succeeded"
    assert first["result"] == "96"
    assert first["depends_on"] == []
    assert second["depends_on"] == ["step-1"]
    assert second["argument"] == "{{step-1.result}} + 4"
    assert second["resolved_argument"] == "96 + 4"
    assert second["result"] == "100"


def test_explicit_steps_pass_tool_result_to_model_step():
    router = _RecordingRouter("结论")
    result = asyncio.run(
        _executor(router).run(
            "先算后答",
            steps=[
                {
                    "step_id": "calc",
                    "kind": "tool",
                    "tool": "calculator",
                    "argument": "6 * 7",
                },
                {
                    "step_id": "answer",
                    "kind": "model",
                    "argument": "用一句话解释 {{calc.result}} 的含义",
                    "depends_on": ["calc"],
                },
            ],
        )
    )
    assert result["result"] == "结论"
    assert router.prompts == ["用一句话解释 42 的含义"]
    assert [s["step_id"] for s in result["steps"]] == ["calc", "answer"]
    assert result["steps"][1]["resolved_argument"] == router.prompts[0]


def test_independent_steps_run_in_order_without_dependency():
    router = _RecordingRouter()
    result = asyncio.run(
        _executor(router).run("计算 1 + 1 -> 解释加法 -> 计算 2 + 2")
    )
    assert [s["result"] for s in result["steps"]] == ["2", "模型回答", "4"]
    assert all(s["depends_on"] == [] for s in result["steps"])
    assert result["result"] == "4"


def test_agent_api_explicit_steps_and_chain_task():
    response = client.post(
        "/agent",
        json={
            "task": "链式计算",
            "steps": [
                {"kind": "tool", "tool": "calculator", "argument": "12 * 8"},
                {
                    "kind": "tool",
                    "tool": "calculator",
                    "argument": "{{step-1.result}} + 4",
                    "depends_on": ["step-1"],
                },
            ],
        },
    )
    assert response.status_code == 200
    body = response.json()
    assert body["result"] == "100"
    assert [s["status"] for s in body["steps"]] == ["succeeded", "succeeded"]

    response = client.post(
        "/agent", json={"task": "计算 12 * 8 -> 计算 {{step-1.result}} + 4"}
    )
    assert response.status_code == 200
    assert response.json()["result"] == "100"


# --- Failure abort semantics ---------------------------------------------------


def test_middle_failure_aborts_and_skips_remaining_steps():
    router = _RecordingRouter()
    with pytest.raises(ZeroDivisionError) as caught:
        asyncio.run(
            _executor(router).run(
                "三步链",
                steps=[
                    {"kind": "tool", "tool": "calculator", "argument": "1 + 1"},
                    {"kind": "tool", "tool": "calculator", "argument": "1 / 0"},
                    {"kind": "model", "argument": "不应执行"},
                ],
            )
        )
    statuses = [s.status.value for s in caught.value.plan.steps]
    assert statuses == ["succeeded", "failed", "skipped"]
    assert router.prompts == []  # the skipped model step never ran


def test_timeout_aborts_and_skips_remaining_steps(caplog):
    router = _RecordingRouter(delay=0.5)
    executor = _executor(router, model_timeout_seconds=0.05)
    with caplog.at_level(logging.INFO, logger="neural_lab.agent.audit"):
        with pytest.raises(AgentTimeoutError) as caught:
            asyncio.run(
                executor.run("计算 1 + 1 -> 解释加法 -> 计算 2 + 2")
            )
    statuses = [s.status.value for s in caught.value.plan.steps]
    assert statuses == ["succeeded", "timed_out", "skipped"]
    events = [json.loads(r.message) for r in caplog.records]
    aborted = next(e for e in events if e["event"] == "run_aborted")
    assert aborted["failed_step_id"] == "step-2"
    assert aborted["skipped_step_ids"] == ["step-3"]
    assert "run_completed" not in [e["event"] for e in events]


def test_agent_api_middle_failure_keeps_error_contract():
    response = client.post(
        "/agent",
        json={"task": "计算 1 + 1 -> 计算 1 / 0 -> 计算 2 + 2"},
    )
    assert response.status_code == 400


# --- Step limit ------------------------------------------------------------------


def test_step_limit_rejects_before_any_execution():
    router = _RecordingRouter()
    executor = _executor(router, max_steps=2)
    with pytest.raises(PlanValidationError, match="超过上限 2"):
        asyncio.run(
            executor.run("解释一 -> 解释二 -> 解释三")
        )
    assert router.prompts == []


def test_step_limit_configuration_bounds():
    with pytest.raises(ValueError):
        _executor(max_steps=0)
    with pytest.raises(ValueError):
        _executor(max_steps=21)
    assert Settings().agent_max_steps == 20
    assert Settings(agent_max_steps=3).agent_max_steps == 3
    with pytest.raises(ValueError):
        Settings(agent_max_steps=0)
    with pytest.raises(ValueError):
        Settings(agent_max_steps=21)
    plan = make_plan("计算 1 + 1 -> 计算 2 + 2")
    validate_plan(plan, ALLOWED, max_steps=2)
    with pytest.raises(PlanValidationError):
        validate_plan(plan, ALLOWED, max_steps=1)


def test_agent_api_step_limit_returns_400(monkeypatch):
    monkeypatch.setattr(main.agent, "max_steps", 1)
    response = client.post(
        "/agent", json={"task": "计算 1 + 1 -> 计算 2 + 2"}
    )
    assert response.status_code == 400
    assert "超过上限 1" in response.json()["detail"]


# --- Dependency validation ---------------------------------------------------------


def _plan_with(step2_kwargs):
    return Plan(
        task="x",
        steps=[
            PlanStep(
                step_id="s1", kind=StepKind.MODEL, argument="a", explanation=""
            ),
            PlanStep(step_id="s2", kind=StepKind.MODEL, explanation="", **step2_kwargs),
        ],
    )


@pytest.mark.parametrize(
    "step2_kwargs",
    [
        {"argument": "b", "depends_on": ["nope"]},  # unknown dependency
        {"argument": "b", "depends_on": ["s2"]},  # self dependency
        {"argument": "b", "depends_on": ["s1", "s1"]},  # duplicate
        {"argument": "{{s1.result}}"},  # reference without declaration
        {"argument": "{{s1}}", "depends_on": ["s1"]},  # malformed reference
        {"argument": "{{ }}", "depends_on": ["s1"]},  # malformed reference
    ],
)
def test_validate_plan_rejects_bad_dependencies(step2_kwargs):
    with pytest.raises(PlanValidationError):
        validate_plan(_plan_with(step2_kwargs), ALLOWED)


def test_validate_plan_rejects_forward_dependency():
    plan = Plan(
        task="x",
        steps=[
            PlanStep(
                step_id="s1",
                kind=StepKind.MODEL,
                argument="a",
                explanation="",
                depends_on=["s2"],
            ),
            PlanStep(
                step_id="s2", kind=StepKind.MODEL, argument="b", explanation=""
            ),
        ],
    )
    with pytest.raises(PlanValidationError):
        validate_plan(plan, ALLOWED)


def test_chain_reference_to_later_step_rejected_before_execution():
    router = _RecordingRouter()
    with pytest.raises(PlanValidationError):
        asyncio.run(
            _executor(router).run("解释 {{step-2.result}} -> 解释二")
        )
    assert router.prompts == []


# --- Backward compatibility ---------------------------------------------------------


def test_single_step_response_shape_unchanged():
    result = asyncio.run(_executor().run("计算 12 * 8"))
    assert set(result) == {"task", "plan", "tool", "result", "steps"}
    assert result["result"] == "96"
    (step,) = result["steps"]
    # Every pre-existing step field is still present with its old
    # meaning; depends_on/resolved_argument are additive.
    for key in (
        "step_id", "kind", "tool", "argument", "explanation",
        "status", "result", "error", "duration_ms",
    ):
        assert key in step
    assert step["depends_on"] == []
    assert step["resolved_argument"] == "12 * 8"
    plan = make_plan("计算12*8")
    assert len(plan.steps) == 1
    assert plan.tool_name == "calculator"
    assert plan.argument == "12*8"


def test_bare_arrow_without_spaces_stays_single_step():
    plan = make_plan("解释 a->b 的含义")
    assert len(plan.steps) == 1
    assert plan.steps[0].kind is StepKind.MODEL


# --- Audit redaction and budget semantics --------------------------------------------


def test_audit_redacts_substituted_result(caplog):
    secret = "sk-abcdefgh12345678"
    kb = _FakeKnowledgeBase(
        results=[{"title": "笔记", "text": f"api_key={secret}"}]
    )
    router = _RecordingRouter("已总结")
    with caplog.at_level(logging.INFO, logger="neural_lab.agent.audit"):
        result = asyncio.run(
            _executor(router, kb=kb).run(
                "搜索知识库 密钥 -> 总结 {{step-1.result}}"
            )
        )
    assert result["result"] == "已总结"
    # The model receives the real substituted text, but the audit log
    # (which summarizes the resolved argument) never contains it.
    assert secret in router.prompts[0]
    assert secret not in caplog.text
    events = [json.loads(r.message)["event"] for r in caplog.records]
    assert events == [
        "plan_created",
        "step_started",
        "step_succeeded",
        "step_started",
        "step_succeeded",
        "run_completed",
    ]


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
        return GenerationResult(text="回答", usage=self.usage)


def test_budget_shared_across_model_steps_and_aborts_rest():
    pricing = json.dumps(
        {
            "fake/fake-model": {
                "input_per_1k_tokens": 2.0,
                "output_per_1k_tokens": 4.0,
                "currency": "USD",
            }
        }
    )
    usage = TokenUsage(prompt_tokens=1000, completion_tokens=500, total_tokens=1500)
    provider = _CountingProvider(usage)
    recorder = UsageRecorder(price_table=PriceTable.from_json(pricing))
    guard = BudgetGuard(
        run_limits=BudgetLimits(max_calls=1),
        price_table=recorder.price_table,
    )
    router = ModelRouter(provider, usage_recorder=recorder, budget_guard=guard)
    executor = AgentExecutor(ToolRegistry(_FakeKnowledgeBase()), router)
    with pytest.raises(BudgetExceededError) as caught:
        asyncio.run(executor.run("解释一 -> 解释二 -> 计算 1 + 1"))
    # One shared per-run budget: the second model step is rejected
    # before reaching the provider, and the tool step is skipped.
    assert provider.calls == 1
    statuses = [s.status.value for s in caught.value.plan.steps]
    assert statuses == ["succeeded", "failed", "skipped"]


def test_unknown_usage_still_not_counted_as_zero_in_multistep():
    # No pricing configured: cost is unknown, and a run cost limit
    # must fail closed on the first model step rather than treating
    # the unknown cost as zero coverage for later steps.
    usage = TokenUsage(prompt_tokens=1000, completion_tokens=500, total_tokens=1500)
    provider = _CountingProvider(usage)
    recorder = UsageRecorder(price_table=PriceTable.from_json(""))
    guard = BudgetGuard(
        run_limits=BudgetLimits(max_cost=10.0),
        price_table=recorder.price_table,
    )
    router = ModelRouter(provider, usage_recorder=recorder, budget_guard=guard)
    executor = AgentExecutor(ToolRegistry(_FakeKnowledgeBase()), router)
    with pytest.raises(BudgetExceededError) as caught:
        asyncio.run(executor.run("解释一 -> 解释二"))
    assert caught.value.resource == "unknown_cost"
    statuses = [s.status.value for s in caught.value.plan.steps]
    assert statuses == ["failed", "skipped"]
