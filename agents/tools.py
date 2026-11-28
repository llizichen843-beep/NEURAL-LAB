from collections.abc import Callable
from rag.retriever import KnowledgeBase


class ToolRegistry:
    """Explicit allowlist of safe, application-level tools."""

    def __init__(self, knowledge_base: KnowledgeBase):
        self.knowledge_base = knowledge_base
        self._tools: dict[str, Callable[[str], str]] = {
            "calculator": self._calculator,
            "knowledge_search": self._knowledge_search,
        }

    def names(self) -> list[str]:
        return sorted(self._tools)

    def run(self, name: str, argument: str) -> str:
        if name not in self._tools:
            raise ValueError(f"工具未获准使用: {name}")
        return self._tools[name](argument)

    @staticmethod
    def _calculator(expression: str) -> str:
        # Deliberately narrow arithmetic parser; never use eval().
        import ast
        import operator

        ops = {
            ast.Add: operator.add, ast.Sub: operator.sub,
            ast.Mult: operator.mul, ast.Div: operator.truediv,
            ast.Pow: operator.pow, ast.USub: operator.neg,
            ast.UAdd: operator.pos,
        }

        def visit(node):
            if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
                return node.value
            if isinstance(node, ast.BinOp) and type(node.op) in ops:
                left, right = visit(node.left), visit(node.right)
                if isinstance(node.op, ast.Pow) and abs(right) > 8:
                    raise ValueError("指数过大")
                return ops[type(node.op)](left, right)
            if isinstance(node, ast.UnaryOp) and type(node.op) in ops:
                return ops[type(node.op)](visit(node.operand))
            raise ValueError("只允许数字及 +、-、*、/、** 运算")
        tree = ast.parse(expression, mode="eval")
        return str(visit(tree.body))

    def _knowledge_search(self, query: str) -> str:
        results = self.knowledge_base.search(query, top_k=3)
        if not results:
            return "知识库中没有找到匹配内容。"
        return "\n".join(f"[{r['title']}] {r['text']}" for r in results)
