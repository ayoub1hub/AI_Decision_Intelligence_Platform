# LLM

A small provider-neutral text chat client for OpenAI, Groq, and local Ollama. The module uses Python's standard library for HTTP requests and returns a common response type. It is a reusable foundation for applications and agents in this repository; it does not download models or make requests until you call it.

## Install

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
```

## Configure a provider

Hosted providers read API keys from environment variables. Do not place a key in source code or commit it to the repository.

```powershell
$env:GROQ_API_KEY = "your-key"
python -m llm_engine "Explain gradient descent in two sentences." --provider groq --model openai/gpt-oss-20b
```

For OpenAI, set `OPENAI_API_KEY` and use `--provider openai`. For a local Ollama server, start Ollama and choose a model already available locally:

```powershell
ollama pull llama3.2
python -m llm_engine "Summarize this idea: retrieval can ground an answer." --provider ollama --model llama3.2
```

The client accepts `--base-url` for OpenAI-compatible endpoints or a custom Ollama address. `--api-key-env` selects the environment variable for hosted keys.

## Python usage

```python
from llm_engine import LLMClient, LLMConfig

client = LLMClient(LLMConfig(provider="groq", model="openai/gpt-oss-20b"))
answer = client.generate(
    [
        {"role": "system", "content": "Be concise and accurate."},
        {"role": "user", "content": "What is a vector database?"},
    ]
)
print(answer.content, answer.total_tokens)
```

The client supports plain text chat messages, basic retry handling, configurable request timeouts, and provider token counts. Tool calls, image inputs, streaming, and conversation storage are not part of this initial version.

## Tests

```powershell
python -m pytest
```

Tests use a local fake HTTP server, so they do not need real API keys, Internet access, or a running Ollama service.
