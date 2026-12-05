"""Provider client tests use a local fake HTTP endpoint only."""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import ClassVar

import pytest

from llm_engine import LLMClient, LLMConfig, LLMError


class StubHandler(BaseHTTPRequestHandler):
    calls = 0
    paths: ClassVar[list[str]] = []
    request_body: ClassVar[dict] = {}
    response_body: ClassVar[dict] = {}
    statuses: ClassVar[list[int]] = []

    def do_POST(self) -> None:
        type(self).calls += 1
        type(self).paths.append(self.path)
        size = int(self.headers.get("Content-Length", "0"))
        type(self).request_body = json.loads(self.rfile.read(size))
        status = type(self).statuses.pop(0) if type(self).statuses else 200
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        body = type(self).response_body if status == 200 else {"error": "temporary unavailable"}
        self.wfile.write(json.dumps(body).encode())

    def log_message(self, *_args) -> None:
        return


@pytest.fixture
def local_server():
    StubHandler.calls = 0
    StubHandler.paths = []
    StubHandler.statuses = []
    server = ThreadingHTTPServer(("127.0.0.1", 0), StubHandler)
    worker = threading.Thread(target=server.serve_forever, daemon=True)
    worker.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}"
    finally:
        server.shutdown()
        worker.join()
        server.server_close()


def test_openai_compatible_response_and_token_usage(local_server, monkeypatch) -> None:
    monkeypatch.setenv("TEST_LLM_KEY", "local-test-key")
    StubHandler.response_body = {
        "model": "fake-chat-model",
        "choices": [{"message": {"content": "  Hello there.  "}}],
        "usage": {"prompt_tokens": 4, "completion_tokens": 3},
    }
    client = LLMClient(
        LLMConfig(provider="groq", model="fake-chat-model", base_url=local_server, api_key_env="TEST_LLM_KEY")
    )

    result = client.generate([{"role": "user", "content": "Say hello"}])

    assert result.content == "Hello there."
    assert result.total_tokens == 7
    assert StubHandler.paths == ["/chat/completions"]
    assert StubHandler.request_body["messages"][0]["content"] == "Say hello"


def test_ollama_response_and_endpoint(local_server) -> None:
    StubHandler.response_body = {
        "model": "local-model",
        "message": {"content": "Local answer"},
        "prompt_eval_count": 8,
        "eval_count": 5,
    }
    client = LLMClient(LLMConfig(provider="ollama", model="local-model", base_url=local_server))

    result = client.generate([{"role": "user", "content": "A local prompt"}])

    assert result.content == "Local answer"
    assert result.total_tokens == 13
    assert StubHandler.paths == ["/api/chat"]
    assert StubHandler.request_body["stream"] is False


def test_temporary_http_failure_is_retried(local_server, monkeypatch) -> None:
    monkeypatch.setenv("TEST_LLM_KEY", "local-test-key")
    StubHandler.statuses = [503, 200]
    StubHandler.response_body = {"choices": [{"message": {"content": "Recovered"}}]}
    client = LLMClient(
        LLMConfig(
            provider="openai",
            model="fake-chat-model",
            base_url=local_server,
            api_key_env="TEST_LLM_KEY",
            retries=1,
        )
    )

    result = client.generate([{"role": "user", "content": "Retry please"}])

    assert result.content == "Recovered"
    assert StubHandler.calls == 2


def test_hosted_provider_requires_its_key(monkeypatch) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    client = LLMClient(LLMConfig(provider="openai", model="fake-model"))

    with pytest.raises(LLMError, match="OPENAI_API_KEY"):
        client.generate([{"role": "user", "content": "hello"}])


@pytest.mark.parametrize("messages", [[], [{"role": "assistant", "content": "No user"}]])
def test_invalid_message_history_is_rejected_before_request(messages) -> None:
    client = LLMClient(LLMConfig(provider="ollama"))

    with pytest.raises(ValueError, match="message"):
        client.generate(messages)


def test_malformed_provider_response_is_reported(local_server) -> None:
    StubHandler.response_body = {"choices": []}
    client = LLMClient(LLMConfig(provider="ollama", model="local", base_url=local_server))

    with pytest.raises(LLMError, match="without a text completion"):
        client.generate([{"role": "user", "content": "hello"}])
