"""Explicitly registered tools and a side-effect-free arithmetic example."""

from __future__ import annotations

import ast
import operator
import re
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

ToolFunction = Callable[..., Any]
_TOOL_NAME = re.compile(r"^[a-zA-Z][a-zA-Z0-9_]{0,63}$")


@dataclass(frozen=True)
class Tool:
    """A named function the agent may request."""

    name: str
    description: str
    function: ToolFunction
    requires_approval: bool = True

    def __post_init__(self) -> None:
        if not _TOOL_NAME.fullmatch(self.name):
            raise ValueError("tool name must start with a letter and contain only letters, digits, or underscores")
        if not self.description.strip():
            raise ValueError("tool description must not be empty")
        if not callable(self.function):
            raise TypeError("tool function must be callable")


class ToolRegistry:
    """An allowlist of tools available to one agent."""

    def __init__(self, tools: list[Tool] | None = None) -> None:
        self._tools: dict[str, Tool] = {}
        for tool in tools or []:
            self.register(tool)

    def register(self, tool: Tool) -> None:
        """Add a tool, rejecting duplicate names."""
        if tool.name in self._tools:
            raise ValueError(f"tool {tool.name!r} is already registered")
        self._tools[tool.name] = tool

    def get(self, name: str) -> Tool | None:
        """Look up one explicitly registered tool."""
        return self._tools.get(name)

    def describe(self) -> list[dict[str, str]]:
        """Return tool names and descriptions for an LLM prompt."""
        return [{"name": tool.name, "description": tool.description} for tool in self._tools.values()]


_BINARY_OPERATORS: dict[type[ast.operator], Callable[[float, float], float]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_UNARY_OPERATORS: dict[type[ast.unaryop], Callable[[float], float]] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}


def safe_calculate(expression: str) -> float:
    """Evaluate basic arithmetic without executing Python code."""
    if not expression.strip() or len(expression) > 200:
        raise ValueError("expression must contain between 1 and 200 characters")
    try:
        tree = ast.parse(expression, mode="eval")
    except SyntaxError as exc:
        raise ValueError("expression is not valid arithmetic") from exc
    result = _evaluate(tree.body)
    if abs(result) > 1e100:
        raise ValueError("result is too large")
    return result


def _evaluate(node: ast.expr) -> float:
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return float(node.value)
    if isinstance(node, ast.BinOp) and type(node.op) in _BINARY_OPERATORS:
        left, right = _evaluate(node.left), _evaluate(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > 100:
            raise ValueError("exponent magnitude must not exceed 100")
        try:
            result = _BINARY_OPERATORS[type(node.op)](left, right)
        except (ArithmeticError, OverflowError) as exc:
            raise ValueError("arithmetic operation is not defined") from exc
        if not isinstance(result, (int, float)):
            raise ValueError("expression must evaluate to a number")
        return float(result)
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPERATORS:
        return float(_UNARY_OPERATORS[type(node.op)](_evaluate(node.operand)))
    raise ValueError("only numeric constants and basic arithmetic are allowed")
