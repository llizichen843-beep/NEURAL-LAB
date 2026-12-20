import ast
import json
import math
import operator
import re
from datetime import date, timedelta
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
            "date_diff": self._date_diff,
            "knowledge_search": self._knowledge_search,
            "text_stats": self._text_stats,
            "unit_convert": self._unit_convert,
        }

    def names(self) -> list[str]:
        return sorted(self._tools)

    _MAX_ARGUMENT_LENGTH = 10000

    def run(self, name: str, argument: str) -> str:
        if name not in self._tools:
            raise ValueError(f"工具未获准使用: {name}")
        if not isinstance(argument, str):
            raise ValueError("工具参数必须是字符串")
        if len(argument) > self._MAX_ARGUMENT_LENGTH:
            raise ValueError("工具参数过长")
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


    @staticmethod
    def _text_stats(text: str) -> str:
        """Count text features; the input itself is never echoed back."""
        if not text.strip():
            raise ValueError("文本统计内容不能为空")
        return json.dumps(
            {
                "characters": len(text),
                "characters_no_whitespace": sum(
                    1 for char in text if not char.isspace()
                ),
                "words": len(text.split()),
                "lines": len(text.splitlines()) or 1,
                "cjk_characters": sum(
                    1 for char in text if "\u4e00" <= char <= "\u9fff"
                ),
            },
            ensure_ascii=False,
        )

    # Exact conversion factors to each dimension's base unit
    # (metre / kilogram). Temperature is affine, handled separately.
    _UNIT_FACTORS = {
        "mm": ("length", 0.001),
        "cm": ("length", 0.01),
        "m": ("length", 1.0),
        "km": ("length", 1000.0),
        "in": ("length", 0.0254),
        "ft": ("length", 0.3048),
        "yd": ("length", 0.9144),
        "mi": ("length", 1609.344),
        "g": ("mass", 0.001),
        "kg": ("mass", 1.0),
        "oz": ("mass", 0.028349523125),
        "lb": ("mass", 0.45359237),
    }
    _TEMPERATURE_UNITS = {"C", "F", "K"}
    _UNIT_PATTERN = re.compile(
        r"^([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)"
        r"\s*([A-Za-z]+)\s*(?:to|->|转)\s*([A-Za-z]+)$"
    )

    @classmethod
    def _unit_convert(cls, argument: str) -> str:
        match = cls._UNIT_PATTERN.match(argument.strip())
        if not match:
            raise ValueError("单位换算格式应为: 数值 单位 to 单位")
        value = float(match.group(1))
        source, target = match.group(2), match.group(3)
        # Temperature symbols are case-sensitive (C/F/K); other units
        # are matched case-insensitively and echoed as supplied.
        if source in cls._TEMPERATURE_UNITS or target in cls._TEMPERATURE_UNITS:
            if source not in cls._TEMPERATURE_UNITS or target not in cls._TEMPERATURE_UNITS:
                raise ValueError("温度只能与温度单位换算")
            celsius = {
                "C": value,
                "F": (value - 32) * 5 / 9,
                "K": value - 273.15,
            }[source]
            if celsius < -273.15:
                raise ValueError("温度低于绝对零度")
            result = {
                "C": celsius,
                "F": celsius * 9 / 5 + 32,
                "K": celsius + 273.15,
            }[target]
        else:
            source_info = cls._UNIT_FACTORS.get(source.lower())
            target_info = cls._UNIT_FACTORS.get(target.lower())
            if source_info is None or target_info is None:
                raise ValueError("不支持的单位")
            if source_info[0] != target_info[0]:
                raise ValueError("不同量纲的单位不能换算")
            result = value * source_info[1] / target_info[1]
        if not math.isfinite(result) or abs(result) > 10**15:
            raise ValueError("换算结果过大")
        return f"{result:.10g} {target}"

    _DATE_DIFF_PATTERN = re.compile(
        r"^(\d{4}-\d{2}-\d{2})\s*(?:to|->|转|至)\s*(\d{4}-\d{2}-\d{2})$"
    )
    _DATE_OFFSET_PATTERN = re.compile(
        r"^(\d{4}-\d{2}-\d{2})\s*([+-])\s*(\d+)\s*(?:days?|天)$"
    )
    _MAX_DATE_OFFSET_DAYS = 36600

    @classmethod
    def _parse_date(cls, value: str) -> date:
        try:
            return date.fromisoformat(value)
        except ValueError:
            raise ValueError(f"日期不合法: {value}") from None

    @classmethod
    def _date_diff(cls, argument: str) -> str:
        argument = argument.strip()
        match = cls._DATE_DIFF_PATTERN.match(argument)
        if match:
            start = cls._parse_date(match.group(1))
            end = cls._parse_date(match.group(2))
            return f"{(end - start).days} days"
        match = cls._DATE_OFFSET_PATTERN.match(argument)
        if match:
            days = int(match.group(3))
            if days > cls._MAX_DATE_OFFSET_DAYS:
                raise ValueError("日期偏移天数过大")
            if match.group(2) == "-":
                days = -days
            try:
                return (cls._parse_date(match.group(1)) + timedelta(days=days)).isoformat()
            except OverflowError:
                raise ValueError("日期超出可表示范围") from None
        raise ValueError(
            "日期工具格式应为: YYYY-MM-DD to YYYY-MM-DD，"
            "或 YYYY-MM-DD + N days"
        )
