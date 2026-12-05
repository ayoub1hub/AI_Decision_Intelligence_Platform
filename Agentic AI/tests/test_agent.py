"""Tests for bounded agent decisions and approval behavior."""

import json

import pytest

from agent_engine import Agent, AgentProtocolError, Tool, ToolRegistry


class FakeGenerator:
    def __init__(self, responses: list[str]) -> None:
        self.responses = iter(responses)
        self.histories = []

    def generate(self, messages):
        self.histories.append(list(messages))
        return next(self.responses)


def tool_call(name: str, arguments: dict) -> str:
    return json.dumps({"tool_call": {"name": name, "arguments": arguments}})


def test_agent_calls_registered_tool_then_returns_answer() -> None:
    generator = FakeGenerator([tool_call("add", {"a": 2, "b": 3}), '{"final":"The sum is 5."}'])
    tools = ToolRegistry([Tool("add", "Add two numbers", lambda a, b: a + b, requires_approval=False)])
    agent = Agent(generator, tools, max_steps=3)

    result = agent.run("Add 2 and 3")

    assert result.status == "completed"
    assert result.answer == "The sum is 5."
    assert result.steps[0].output == "5"
    assert len(generator.histories) == 2
    assert "Tool result from add" in generator.histories[1][-1]["content"]


def test_agent_pauses_for_approval_before_running_tool() -> None:
    called = False

    def change_setting(value: str) -> str:
        nonlocal called
        called = True
        return value

    generator = FakeGenerator([tool_call("change_setting", {"value": "enabled"})])
    tools = ToolRegistry([Tool("change_setting", "Change a setting", change_setting)])
    result = Agent(generator, tools).run("Change the setting")

    assert result.status == "approval_required"
    assert result.pending_tool is not None
    assert not called


def test_approval_callback_can_allow_tool_execution() -> None:
    generator = FakeGenerator([tool_call("multiply", {"a": 3, "b": 4}), '{"final":"12"}'])
    tool = Tool("multiply", "Multiply values", lambda a, b: a * b)
    agent = Agent(generator, ToolRegistry([tool]))

    result = agent.run("Multiply 3 and 4", approve_tool=lambda requested, _args: requested is tool)

    assert result.status == "completed"
    assert result.steps[0].output == "12"


def test_denied_tool_is_not_executed() -> None:
    generator = FakeGenerator([tool_call("delete", {"item": "draft"})])
    tool = Tool("delete", "Delete one item", lambda item: item)
    result = Agent(generator, ToolRegistry([tool])).run("Delete the draft", approve_tool=lambda *_: False)

    assert result.status == "approval_denied"
    assert result.steps == ()


def test_agent_stops_at_tool_step_limit() -> None:
    generator = FakeGenerator([tool_call("count", {}), tool_call("count", {}), '{"final":"done"}'])
    tools = ToolRegistry([Tool("count", "Return a count", lambda: 1, requires_approval=False)])
    result = Agent(generator, tools, max_steps=2).run("Do work")

    assert result.status == "step_limit_reached"
    assert len(result.steps) == 2
    assert len(generator.histories) == 2


@pytest.mark.parametrize(
    "response",
    ["not json", '{"tool_call":{"name":"unlisted","arguments":{}}}', '["not", "an object"]'],
)
def test_agent_rejects_invalid_or_unregistered_actions(response: str) -> None:
    generator = FakeGenerator([response])
    with pytest.raises(AgentProtocolError):
        Agent(generator, ToolRegistry()).run("Try a tool")
