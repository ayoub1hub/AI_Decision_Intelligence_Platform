"""Command line interface for single-turn text generation."""

from __future__ import annotations

import argparse
import os

from llm_engine.client import LLMClient, LLMConfig, LLMError


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="llm_engine", description="Generate text with a chat model")
    parser.add_argument("prompt", help="text to send as the user message")
    parser.add_argument("--system", default=None, help="optional system instruction")
    parser.add_argument("--provider", choices=("openai", "groq", "ollama"), default=os.getenv("LLM_PROVIDER", "groq"))
    parser.add_argument("--model", default=os.getenv("LLM_MODEL"), help="provider model name")
    parser.add_argument("--base-url", default=os.getenv("LLM_BASE_URL"), help="override provider base URL")
    parser.add_argument("--api-key-env", default=os.getenv("LLM_API_KEY_ENV"), help="API key environment variable")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max-tokens", type=int, default=512)
    parser.add_argument("--timeout", type=float, default=30.0)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    defaults = {"openai": "gpt-4o-mini", "groq": "openai/gpt-oss-20b", "ollama": "llama3.2"}
    config = LLMConfig(
        provider=args.provider,
        model=args.model or defaults[args.provider],
        base_url=args.base_url,
        api_key_env=args.api_key_env,
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        timeout_seconds=args.timeout,
    )
    messages = []
    if args.system:
        messages.append({"role": "system", "content": args.system})
    messages.append({"role": "user", "content": args.prompt})
    try:
        response = LLMClient(config).generate(messages)
    except (LLMError, ValueError) as exc:
        parser.error(str(exc))
    print(response.content)
    return 0
