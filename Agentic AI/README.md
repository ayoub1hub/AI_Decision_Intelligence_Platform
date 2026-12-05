# Agentic AI

A small framework for language models that choose from explicitly registered Python tools. Each run has a fixed step limit. Tools require approval by default, and the framework pauses before executing them unless the caller provides an approval function.

## Install

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
```

## Connect a model client

The agent accepts any object with a `generate(messages)` method. Install this module together with the sibling LLM package, then pass its client into an `Agent`:

```powershell
pip install -e "..\LLM[dev]"
```

```python
from agent_engine import Agent, Tool, ToolRegistry, safe_calculate
from llm_engine import LLMClient, LLMConfig

tools = ToolRegistry(
    [Tool("calculate", "Evaluate basic arithmetic", safe_calculate, requires_approval=False)]
)
agent = Agent(LLMClient(LLMConfig(provider="ollama", model="llama3.2")), tools, max_steps=3)
result = agent.run("What is (18 * 7) - 5?")
print(result.status, result.answer, result.steps)
```

For a tool that changes files, sends messages, or otherwise changes outside state, leave `requires_approval=True` and provide an `approve_tool` callback that asks the application user before execution. With no approval callback, the agent returns a pending call and does not run the tool.

## Tool response format

Models return one JSON object per step:

```json
{"tool_call": {"name": "calculate", "arguments": {"expression": "18 * 7 - 5"}}}
```

or finish with:

```json
{"final": "The result is 121."}
```

Only registered tools can run. Tool output is limited in size before being sent back into the model context. This first version does not include long-term memory, background jobs, or automatic discovery of system tools.

## Tests

```powershell
python -m pytest
```

Tests use a fake model and safe local functions; no provider credentials or external actions are needed.
