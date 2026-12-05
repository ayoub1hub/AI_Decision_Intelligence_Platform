"""Tests for tool registration and safe arithmetic."""

import pytest

from agent_engine import Tool, ToolRegistry, safe_calculate


def test_registry_lists_and_gets_registered_tools() -> None:
    tool = Tool("add", "Add two numbers", lambda a, b: a + b, requires_approval=False)
    registry = ToolRegistry([tool])

    assert registry.get("add") is tool
    assert registry.describe() == [{"name": "add", "description": "Add two numbers"}]


def test_registry_rejects_duplicate_tool_names() -> None:
    tool = Tool("add", "Add two numbers", lambda a, b: a + b)
    registry = ToolRegistry([tool])

    with pytest.raises(ValueError, match="already registered"):
        registry.register(tool)


def test_safe_calculator_supports_basic_arithmetic() -> None:
    assert safe_calculate("-(2 + 3) * 4 / 2") == -10
    assert safe_calculate("2 ** 5") == 32


@pytest.mark.parametrize("expression", ["__import__('os').getcwd()", "2 + unknown", ""])
def test_safe_calculator_rejects_code_and_names(expression: str) -> None:
    with pytest.raises(ValueError):
        safe_calculate(expression)
