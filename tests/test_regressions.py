import uuid

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from agents.planner import make_plan
from agents.tools import ToolRegistry
from app import main
from app.config import Settings
from app.schemas import ChatRequest, DocumentRequest
from core.llm_engine import OpenAICompatibleProvider
from core.memory import ConversationMemory
from evaluation.metrics import token_precision_recall_f1
from rag.retriever import KnowledgeBase


client = TestClient(main.app)


def test_schemas_reject_blank_values_and_strip_input():
    with pytest.raises(ValidationError):
        ChatRequest(message="   ")
    with pytest.raises(ValidationError):
        DocumentRequest(title="标题", text=" \n\t ")

    request = ChatRequest(message="  你好  ", session_id=" demo ")
    assert request.message == "你好"
    assert request.session_id == "demo"


def test_settings_normalize_provider_and_reject_bad_timeout():
    settings = Settings(_env_file=None, llm_provider=" MOCK ")
    assert settings.llm_provider == "mock"

    with pytest.raises(ValidationError):
        Settings(_env_file=None, llm_timeout_seconds=0)


def test_settings_reject_bool_for_numeric_fields():
    # bool is an int subclass and pydantic coerces it silently:
    # True would mean a 1-second LLM timeout, 1 agent step, a
    # 1-record usage bound or pure-embedding retrieval
    # (embedding_weight=1.0), and False would mean "unlimited"
    # budget / pure TF-IDF. Every other numeric entry point in the
    # codebase rejects bool explicitly; Settings must too.
    numeric_fields = [
        "llm_timeout_seconds",
        "rate_limit_requests",
        "rate_limit_window_seconds",
        "agent_tool_timeout_seconds",
        "agent_model_timeout_seconds",
        "agent_max_steps",
        "usage_max_records",
        "budget_run_max_calls",
        "budget_run_max_tokens",
        "budget_run_max_cost",
        "budget_window_seconds",
        "budget_window_max_calls",
        "budget_window_max_tokens",
        "budget_window_max_cost",
        "embedding_weight",
        "embedding_dimension",
        "embedding_timeout_seconds",
    ]
    for field in numeric_fields:
        for bad_value in (True, False):
            with pytest.raises(ValidationError):
                Settings(_env_file=None, **{field: bad_value})

    # Environment variables arrive as strings and must keep parsing,
    # and the one genuine bool field still accepts bools.
    settings = Settings(
        _env_file=None,
        usage_max_records="3",
        llm_timeout_seconds="2.5",
        rate_limit_enabled=True,
    )
    assert settings.usage_max_records == 3
    assert settings.llm_timeout_seconds == 2.5
    assert settings.rate_limit_enabled is True


def test_openai_provider_rejects_placeholder_key_and_bad_url():
    with pytest.raises(ValueError, match="LLM_API_KEY"):
        OpenAICompatibleProvider(
            "https://api.example.com/v1",
            "replace_with_your_api_key",
            "model",
        )
    with pytest.raises(ValueError, match="LLM_BASE_URL"):
        OpenAICompatibleProvider("not-a-url", "secret", "model")


def test_openai_provider_rejects_non_numeric_timeout():
    # True would silently become a 1-second timeout and "30"/None
    # crashed the range check with TypeError instead of ValueError.
    for bad_timeout in (True, "30", None):
        with pytest.raises(ValueError, match="LLM_TIMEOUT_SECONDS"):
            OpenAICompatibleProvider(
                "https://api.example.com/v1",
                "secret",
                "model",
                timeout=bad_timeout,
            )


def test_planner_handles_chinese_without_space_and_english_search():
    assert make_plan("计算12*8").argument == "12*8"
    assert make_plan("计算：12*8").argument == "12*8"
    assert make_plan("calculate 12*8").argument == "12*8"
    assert make_plan("搜索知识库Transformer").argument == "Transformer"
    assert make_plan("search knowledge Transformer").argument == "Transformer"


def test_calculator_limits_nested_powers_and_invalid_values():
    tools = ToolRegistry(KnowledgeBase())
    assert tools.run("calculator", "12*8") == "96"
    assert tools.run("calculator", "17//5") == "3"
    assert tools.run("calculator", "17%5") == "2"

    with pytest.raises(ValueError):
        tools.run("calculator", "((9**8)**8)**8")
    with pytest.raises(ValueError):
        tools.run("calculator", "True")
    with pytest.raises(ValueError):
        tools.run("calculator", "1+" * 101 + "1")


def test_memory_add_many_is_atomic_and_limit_is_validated(tmp_path):
    memory = ConversationMemory(str(tmp_path / "memory.db"))
    with pytest.raises(ValueError):
        memory.add_many("demo", [("user", "你好"), ("invalid", "回复")])
    assert memory.get_recent("demo") == []

    memory.add_many("demo", [("user", "你好"), ("assistant", "你好！")])
    assert [item["role"] for item in memory.get_recent("demo")] == [
        "user",
        "assistant",
    ]
    with pytest.raises(ValueError):
        memory.get_recent("demo", limit=0)
    # Non-integer limits must raise ValueError, not slip past the range
    # check (True/1.0) or crash inside SQLite (1.5 -> IntegrityError).
    for bad_limit in (True, 1.0, 1.5, "12", None):
        with pytest.raises(ValueError):
            memory.get_recent("demo", limit=bad_limit)
    assert len(memory.get_recent("demo", limit=1)) == 1


def test_knowledge_base_rejects_blank_document_and_searches_title():
    knowledge_base = KnowledgeBase()
    with pytest.raises(ValueError):
        knowledge_base.add_document("标题", "   ")

    knowledge_base.add_document("量子计算入门", "这是一段与标题不同的正文。")
    results = knowledge_base.search("量子计算")
    assert results
    assert "量子计算入门" in results[0]["title"]

    with pytest.raises(ValueError):
        knowledge_base.search("量子计算", top_k=0)


def test_empty_evaluation_inputs_are_a_perfect_match():
    assert token_precision_recall_f1("", "") == {
        "precision": 1.0,
        "recall": 1.0,
        "f1": 1.0,
    }
    assert token_precision_recall_f1("", "参考答案")["f1"] == 0.0


def test_chat_does_not_duplicate_current_message(monkeypatch):
    prompts = []

    async def fake_generate(prompt, system=None, user_id=None):
        prompts.append(prompt)
        return f"回复{len(prompts)}"

    monkeypatch.setattr(main.model_router, "generate", fake_generate)
    session_id = f"test-{uuid.uuid4()}"

    first = client.post(
        "/chat", json={"message": "第一个问题", "session_id": session_id}
    )
    second = client.post(
        "/chat", json={"message": "第二个问题", "session_id": session_id}
    )

    assert first.status_code == 200
    assert second.status_code == 200
    assert prompts[0] == "第一个问题"
    assert prompts[1].count("第一个问题") == 1
    assert prompts[1].count("回复1") == 1
    assert prompts[1].count("第二个问题") == 1


def test_failed_chat_does_not_persist_orphan_user_message(monkeypatch):
    async def failing_generate(prompt, system=None, user_id=None):
        raise RuntimeError("provider unavailable")

    monkeypatch.setattr(main.model_router, "generate", failing_generate)
    session_id = f"test-{uuid.uuid4()}"

    response = client.post(
        "/chat", json={"message": "会失败的问题", "session_id": session_id}
    )

    assert response.status_code == 502
    assert main.memory.get_recent(session_id) == []


def test_agent_provider_failure_returns_502(monkeypatch):
    async def failing_generate(prompt, system=None, user_id=None):
        raise RuntimeError("provider unavailable")

    monkeypatch.setattr(main.model_router, "generate", failing_generate)
    response = client.post("/agent", json={"task": "解释 Transformer"})
    assert response.status_code == 502


def test_document_api_rejects_whitespace_only_text():
    response = client.post(
        "/documents", json={"title": "标题", "text": "   "}
    )
    assert response.status_code == 422
