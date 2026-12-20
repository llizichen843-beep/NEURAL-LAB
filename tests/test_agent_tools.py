import json

import pytest

from agents.planner import make_plan
from agents.tools import ToolRegistry
from rag.retriever import KnowledgeBase


@pytest.fixture()
def tools():
    return ToolRegistry(KnowledgeBase())


def test_registry_allowlist_includes_new_safe_tools(tools):
    assert tools.names() == [
        "calculator",
        "date_diff",
        "knowledge_search",
        "text_stats",
        "unit_convert",
    ]
    with pytest.raises(ValueError):
        tools.run("shell", "ls")


def test_text_stats_counts_without_echoing_text(tools):
    result = json.loads(tools.run("text_stats", "你好 world\n第二行 test"))
    assert result == {
        "characters": 17,
        "characters_no_whitespace": 14,
        "words": 4,
        "lines": 2,
        "cjk_characters": 5,
    }
    with pytest.raises(ValueError):
        tools.run("text_stats", "   ")
    with pytest.raises(ValueError):
        tools.run("text_stats", "x" * 10001)


@pytest.mark.parametrize(
    ("argument", "expected"),
    [
        ("12 km to m", "12000 m"),
        ("1.5 kg -> lb", "3.306933933 lb"),
        ("100 C to F", "212 F"),
        ("32 F 转 C", "0 C"),
        ("0 C to K", "273.15 K"),
    ],
)
def test_unit_convert(tools, argument, expected):
    assert tools.run("unit_convert", argument) == expected


@pytest.mark.parametrize(
    "argument",
    [
        "12 km to kg",
        "12 parsec to m",
        "nan km to m",
        "inf km to m",
        "1e999 km to m",
        "12 km m",
        "__import__('os') km to m",
    ],
)
def test_unit_convert_rejects_invalid(tools, argument):
    with pytest.raises(ValueError):
        tools.run("unit_convert", argument)


def test_date_diff_and_offset(tools):
    assert tools.run("date_diff", "2026-12-20 to 2027-01-01") == "12 days"
    assert tools.run("date_diff", "2027-01-01 to 2026-12-20") == "-12 days"
    assert tools.run("date_diff", "2026-12-20 + 30 days") == "2027-01-19"
    assert tools.run("date_diff", "2026-12-20 - 1 day") == "2026-12-19"


@pytest.mark.parametrize(
    "argument",
    [
        "2026-02-30 to 2026-03-01",
        "2026/12/20 to 2027/01/01",
        "2026-12-20 + 999999 days",
        "2026-12-20 + 1.5 days",
        "today to tomorrow",
    ],
)
def test_date_diff_rejects_invalid(tools, argument):
    with pytest.raises(ValueError):
        tools.run("date_diff", argument)


@pytest.mark.parametrize(
    ("task", "tool", "argument"),
    [
        ("统计文本：你好 world", "text_stats", "你好 world"),
        ("text stats: hello world", "text_stats", "hello world"),
        ("换算 12 km to m", "unit_convert", "12 km to m"),
        ("convert 100 C to F", "unit_convert", "100 C to F"),
        ("日期差 2026-12-20 to 2027-01-01", "date_diff", "2026-12-20 to 2027-01-01"),
        ("date diff: 2026-12-20 + 30 days", "date_diff", "2026-12-20 + 30 days"),
    ],
)
def test_planner_routes_new_tools(task, tool, argument):
    plan = make_plan(task)
    assert len(plan.steps) == 1
    assert plan.steps[0].tool_name == tool
    assert plan.steps[0].argument == argument
