from dataclasses import dataclass


@dataclass
class Plan:
    tool_name: str | None
    argument: str
    explanation: str


def make_plan(task: str) -> Plan:
    """A transparent rule-based planner for the MVP, not an autonomous LLM planner."""
    lowered = task.lower()
    if lowered.startswith("计算 ") or lowered.startswith("calculate "):
        expression = task.split(" ", 1)[1]
        return Plan("calculator", expression, "检测到计算任务，选择受限计算器。")
    if lowered.startswith("搜索知识库 ") or lowered.startswith("search knowledge "):
        query = task.split(" ", 1)[1]
        return Plan("knowledge_search", query, "检测到知识检索任务，选择知识库检索工具。")
    return Plan(None, task, "未匹配到工具任务，交由语言模型直接回答。")
