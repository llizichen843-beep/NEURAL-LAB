import ast
import math
import operator
from collections.abc import Callable

from rag.retriever import KnowledgeBase


class ToolRegistry:
    """Explicit allowlist of safe, application-level tools."""

    _MAX_EXPRESSION_LENGTH = 200
    _MAX_AST_NODES = 100
    _MAX_AST_DEPTH = 20
    _MAX_ABS_VALUE = 10**100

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

    @classmethod
    def _validate_number(cls, value):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError("计算结果不是实数")
        if isinstance(value, float) and not math.isfinite(value):
            raise ValueError("计算结果不是有限数值")
        if abs(value) > cls._MAX_ABS_VALUE:
            raise ValueError("计算结果过大")
        return value

    @classmethod
    def _calculator(cls, expression: str) -> str:
        # Deliberately narrow arithmetic parser; never use eval().
        expression = expression.strip()
        if not expression:
            raise ValueError("计算表达式不能为空")
        if len(expression) > cls._MAX_EXPRESSION_LENGTH:
            raise ValueError("计算表达式过长")

        ops = {
            ast.Add: operator.add,
            ast.Sub: operator.sub,
            ast.Mult: operator.mul,
            ast.Div: operator.truediv,
            ast.FloorDiv: operator.floordiv,
            ast.Mod: operator.mod,
            ast.Pow: operator.pow,
            ast.USub: operator.neg,
            ast.UAdd: operator.pos,
        }

        def visit(node, depth=0):
            if depth > cls._MAX_AST_DEPTH:
                raise ValueError("计算表达式嵌套过深")
            if isinstance(node, ast.Constant):
                return cls._validate_number(node.value)
            if isinstance(node, ast.BinOp) and type(node.op) in ops:
                left = visit(node.left, depth + 1)
                right = visit(node.right, depth + 1)
                if isinstance(node.op, ast.Pow):
                    if abs(right) > 8:
                        raise ValueError("指数过大")
                    if left < 0 and isinstance(right, float) and not right.is_integer():
                        raise ValueError("负数的非整数次幂不是实数")
                    if abs(left) > 1 and right > 0:
                        digits = right * math.log10(abs(left))
                        if digits > 100:
                            raise ValueError("计算结果过大")
                return cls._validate_number(ops[type(node.op)](left, right))
            if isinstance(node, ast.UnaryOp) and type(node.op) in ops:
                return cls._validate_number(
                    ops[type(node.op)](visit(node.operand, depth + 1))
                )
            raise ValueError("只允许数字及 +、-、*、/、//、%、** 运算")

        tree = ast.parse(expression, mode="eval")
        if sum(1 for _ in ast.walk(tree)) > cls._MAX_AST_NODES:
            raise ValueError("计算表达式过于复杂")
        return str(visit(tree.body))

    def _knowledge_search(self, query: str) -> str:
        query = query.strip()
        if not query:
            raise ValueError("知识检索查询不能为空")
        results = self.knowledge_base.search(query, top_k=3)
        if not results:
            return "知识库中没有找到匹配内容。"
        return "\n".join(f"[{r['title']}] {r['text']}" for r in results)
