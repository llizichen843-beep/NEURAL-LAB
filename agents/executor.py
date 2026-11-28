from agents.planner import make_plan
from agents.tools import ToolRegistry


class AgentExecutor:
    def __init__(self, tools: ToolRegistry, model_router):
        self.tools = tools
        self.model_router = model_router

    async def run(self, task: str) -> dict:
        plan = make_plan(task)
        if plan.tool_name:
            result = self.tools.run(plan.tool_name, plan.argument)
            return {
                "task": task,
                "plan": plan.explanation,
                "tool": plan.tool_name,
                "result": result,
            }
        answer = await self.model_router.generate(
            task,
            system="你是 NEURAL-LAB 的研究助理。回答要清晰，区分事实与不确定内容。",
        )
        return {"task": task, "plan": plan.explanation, "tool": None, "result": answer}
