"""Text-only chat clients for OpenAI-compatible APIs and Ollama."""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any, ClassVar


class LLMError(RuntimeError):
    """Provider, network, or response-format failure."""


@dataclass(frozen=True)
class LLMConfig:
    """Settings for one local or hosted language model."""

    provider: str = "groq"
    model: str = "openai/gpt-oss-20b"
    base_url: str | None = None
    api_key_env: str | None = None
    temperature: float = 0.0
    max_tokens: int = 512
    timeout_seconds: float = 30.0
    retries: int = 2

    def __post_init__(self) -> None:
        providers = {"openai", "groq", "ollama"}
        if self.provider not in providers:
            raise ValueError(f"provider must be one of: {', '.join(sorted(providers))}")
        if not self.model.strip():
            raise ValueError("model must not be empty")
        if not 0 <= self.temperature <= 2:
            raise ValueError("temperature must be between 0 and 2")
        if self.max_tokens <= 0:
            raise ValueError("max_tokens must be positive")
        if self.timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be positive")
        if self.retries < 0:
            raise ValueError("retries must be non-negative")

    @property
    def endpoint(self) -> str:
        """Provider chat endpoint, with an optional local override."""
        if self.base_url:
            base = self.base_url.rstrip("/")
        elif self.provider == "openai":
            base = "https://api.openai.com/v1"
        elif self.provider == "groq":
            base = "https://api.groq.com/openai/v1"
        else:
            base = "http://localhost:11434"
        suffix = "/api/chat" if self.provider == "ollama" else "/chat/completions"
        if base.endswith(suffix):
            return base
        return f"{base}{suffix}"

    @property
    def default_api_key_env(self) -> str:
        if self.api_key_env:
            return self.api_key_env
        return {"openai": "OPENAI_API_KEY", "groq": "GROQ_API_KEY", "ollama": ""}[self.provider]


@dataclass(frozen=True)
class LLMResponse:
    """Generated text and provider-reported token counts when available."""

    content: str
    model: str
    tokens_in: int = 0
    tokens_out: int = 0

    @property
    def total_tokens(self) -> int:
        return self.tokens_in + self.tokens_out


class LLMClient:
    """Send text chat messages to OpenAI, Groq, or a local Ollama server.

    Network requests use only Python's standard library. Hosted providers read
    credentials from the configured environment variable at call time.
    """

    _TRANSIENT_STATUSES: ClassVar[set[int]] = {408, 429, 500, 502, 503, 504}

    def __init__(self, config: LLMConfig | None = None) -> None:
        self.config = config or LLMConfig()

    def generate(self, messages: list[dict[str, str]]) -> LLMResponse:
        """Generate one response for a sequence of plain-text chat messages."""
        self._validate_messages(messages)
        payload = self._payload(messages)
        headers = {"Content-Type": "application/json", "Accept": "application/json"}
        key_name = self.config.default_api_key_env
        if key_name:
            api_key = os.environ.get(key_name)
            if not api_key:
                raise LLMError(f"set the {key_name} environment variable to use {self.config.provider}")
            headers["Authorization"] = f"Bearer {api_key}"

        body = json.dumps(payload).encode("utf-8")
        response_data = self._post(body, headers)
        return self._parse_response(response_data)

    def _payload(self, messages: list[dict[str, str]]) -> dict[str, Any]:
        if self.config.provider == "ollama":
            return {
                "model": self.config.model,
                "messages": messages,
                "stream": False,
                "options": {
                    "temperature": self.config.temperature,
                    "num_predict": self.config.max_tokens,
                },
            }
        return {
            "model": self.config.model,
            "messages": messages,
            "temperature": self.config.temperature,
            "max_tokens": self.config.max_tokens,
        }

    @staticmethod
    def _validate_messages(messages: list[dict[str, str]]) -> None:
        if not messages:
            raise ValueError("at least one chat message is required")
        for index, message in enumerate(messages):
            if message.get("role") not in {"system", "user", "assistant"}:
                raise ValueError(f"message {index} has an unsupported role")
            if not isinstance(message.get("content"), str):
                raise TypeError(f"message {index} content must be text")
        if not any(message["role"] == "user" for message in messages):
            raise ValueError("messages must include a user message")

    def _post(self, body: bytes, headers: dict[str, str]) -> dict[str, Any]:
        request = urllib.request.Request(self.config.endpoint, data=body, headers=headers, method="POST")
        for attempt in range(self.config.retries + 1):
            try:
                with urllib.request.urlopen(request, timeout=self.config.timeout_seconds) as response:
                    decoded = json.loads(response.read().decode("utf-8"))
                if not isinstance(decoded, dict):
                    raise LLMError("provider returned an unexpected response format")
                return decoded
            except urllib.error.HTTPError as exc:
                if exc.code not in self._TRANSIENT_STATUSES or attempt >= self.config.retries:
                    raise LLMError(f"{self.config.provider} request failed with HTTP {exc.code}") from exc
            except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
                if attempt >= self.config.retries:
                    raise LLMError(f"could not get a valid response from {self.config.provider}") from exc
            time.sleep(min(0.25 * (2**attempt), 2.0))
        raise LLMError(f"could not get a response from {self.config.provider}")

    def _parse_response(self, response: dict[str, Any]) -> LLMResponse:
        try:
            if self.config.provider == "ollama":
                content = response["message"]["content"]
                model = response.get("model", self.config.model)
                tokens_in = int(response.get("prompt_eval_count", 0))
                tokens_out = int(response.get("eval_count", 0))
            else:
                choice = response["choices"][0]
                content = choice["message"]["content"]
                model = response.get("model", self.config.model)
                usage = response.get("usage") or {}
                tokens_in = int(usage.get("prompt_tokens", 0))
                tokens_out = int(usage.get("completion_tokens", 0))
        except (KeyError, IndexError, TypeError, ValueError) as exc:
            raise LLMError("provider returned a response without a text completion") from exc
        if not isinstance(content, str):
            raise LLMError("provider returned a non-text completion")
        return LLMResponse(content=content.strip(), model=str(model), tokens_in=tokens_in, tokens_out=tokens_out)
