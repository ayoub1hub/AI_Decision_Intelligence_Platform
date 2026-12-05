"""A short, bounded loop for LLM-selected tool use."""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Literal, Protocol

from agent_engine.tools import Tool, ToolRegistry


class ChatGenerator(Protocol):
    """The small interface needed from a text generation client."""

    def generate(self, messages: list[dict[str, str]]) -> Any: ...


class AgentProtocolError(RuntimeError):
    """The model returned an invalid tool-use instruction."""


@dataclass(frozen=True)
class AgentStep:
    """One completed tool call."""

    tool_name: str
    arguments: dict[str, Any]
    output: str


@dataclass(frozen=True)
class PendingToolCall:
    """A tool call paused until a caller approves it."""

    tool_name: str
    arguments: dict[str, Any]
    description: str


@dataclass(frozen=True)
class AgentResult:
    """The final state of one agent run."""

    status: Literal["completed", "approval_required", "approval_denied", "step_limit_reached"]
    answer: str
    steps: tuple[AgentStep, ...]
    pending_tool: PendingToolCall | None = None


class Agent:
    """Choose from registered tools and stop after a fixed number of steps.

    Tool calls must be JSON objects of the form
    ``{"tool_call":{"name":"tool_name","arguments":{}}}``; final answers
    use ``{"final":"answer text"}``. Tools require approval by default.
    """

    def __init__(
        self,
        generator: ChatGenerator,
        tools: ToolRegistry,
        *,
        max_steps: int = 4,
        max_tool_output_chars: int = 4000,
    ) -> None:
        if max_steps <= 0:
            raise ValueError("max_steps must be positive")
        if max_tool_output_chars <= 0:
            raise ValueError("max_tool_output_chars must be positive")
        self.generator = generator
        self.tools = tools
        self.max_steps = max_steps
        self.max_tool_output_chars = max_tool_output_chars

    def run(
        self,
        task: str,
        *,
        approve_tool: Callable[[Tool, dict[str, Any]], bool] | None = None,
    ) -> AgentResult:
        """Run until the model returns a final answer or a safety limit stops it."""
        if not task.strip():
            raise ValueError("task must not be empty")
        messages = [
            {"role": "system", "content": self._system_prompt()},
            {"role": "user", "content": task.strip()},
        ]
        steps: list[AgentStep] = []

        for _ in range(self.max_steps):
            raw = self.generator.generate(messages)
            content = raw if isinstance(raw, str) else getattr(raw, "content", None)
            if not isinstance(content, str):
                raise AgentProtocolError("text generator did not return a text response")
            action = self._parse_action(content)
            if "final" in action:
                return AgentResult("completed", action["final"], tuple(steps))

            call = action["tool_call"]
            name = call.get("name")
            arguments = call.get("arguments")
            if not isinstance(name, str) or not isinstance(arguments, dict):
                raise AgentProtocolError("tool_call requires a tool name and an arguments object")
            tool = self.tools.get(name)
            if tool is None:
                raise AgentProtocolError(f"model requested an unregistered tool: {name}")

            if tool.requires_approval:
                if approve_tool is None:
                    pending = PendingToolCall(tool.name, arguments, tool.description)
                    return AgentResult("approval_required", "Tool call is waiting for approval.", tuple(steps), pending)
                if not approve_tool(tool, arguments):
                    pending = PendingToolCall(tool.name, arguments, tool.description)
                    return AgentResult("approval_denied", "Tool call was declined.", tuple(steps), pending)

            try:
                result = tool.function(**arguments)
            except Exception as exc:
                raise RuntimeError(f"tool {tool.name!r} failed: {type(exc).__name__}") from exc
            output = str(result)
            if len(output) > self.max_tool_output_chars:
                output = output[: self.max_tool_output_chars] + " …[truncated]"
            steps.append(AgentStep(tool.name, arguments, output))
            messages.extend(
                [
                    {"role": "assistant", "content": content},
                    {
                        "role": "user",
                        "content": f"Tool result from {tool.name}:\n{output}\nChoose another tool or return a final answer as JSON.",
                    },
                ]
            )

        return AgentResult(
            "step_limit_reached",
            "Stopped because the maximum number of tool steps was reached.",
            tuple(steps),
        )

    def _system_prompt(self) -> str:
        tools = json.dumps(self.tools.describe(), ensure_ascii=False)
        return (
            "You are a tool-using assistant. Use only the tools listed here. "
            "Return exactly one JSON object, with either {\"tool_call\": "
            "{\"name\": \"tool_name\", \"arguments\": {}}} or "
            "{\"final\": \"answer text\"}. Never invent a tool.\n"
            f"Available tools: {tools}"
        )

    @staticmethod
    def _parse_action(content: str) -> dict[str, Any]:
        try:
            value = json.loads(content)
        except json.JSONDecodeError as exc:
            raise AgentProtocolError("model response must be a JSON object") from exc
        if not isinstance(value, dict):
            raise AgentProtocolError("model response must be a JSON object")
        if set(value) == {"final"} and isinstance(value["final"], str):
            return value
        if set(value) == {"tool_call"} and isinstance(value["tool_call"], dict):
            return value
        raise AgentProtocolError("model response must contain only 'final' or 'tool_call'")
