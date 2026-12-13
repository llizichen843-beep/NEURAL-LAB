import re
from dataclasses import dataclass


@dataclass
class Plan:
    tool_name: str | None
    argument: str
    explanation: str


_CALCULATOR_PATTERNS = (
    # Chinese commands may omit the space: 计算12*8 / 计算：12*8
    re.compile(r"^计算\s*[:：]?\s*(?=[0-9(+\-.])\s*(.+)$"),
    re.compile(r"^calculate(?:\s+|\s*[:：]\s*)(.+)$", re.IGNORECASE),
)
_KNOWLEDGE_PATTERNS = (
    re.compile(r"^搜索知识库\s*[:：]?\s*(.+)$"),
    re.compile(r"^search\s+knowledge(?:\s+|\s*[:：]\s*)(.+)$", re.IGNORECASE),
)


def make_plan(task: str) -> Plan:
    """A transparent rule-based planner for the MVP, not an autonomous LLM planner."""
    cleaned_task = task.strip()
    for pattern in _CALCULATOR_PATTERNS:
        match = pattern.match(cleaned_task)
        if match and match.group(1).strip():
            return Plan(
                "calculator",
                match.group(1).strip(),
                "检测到计算任务，选择受限计算器。",
            )
    for pattern in _KNOWLEDGE_PATTERNS:
        match = pattern.match(cleaned_task)
        if match and match.group(1).strip():
            return Plan(
                "knowledge_search",
                match.group(1).strip(),
                "检测到知识检索任务，选择知识库检索工具。",
            )
    return Plan(None, cleaned_task, "未匹配到工具任务，交由语言模型直接回答。")
