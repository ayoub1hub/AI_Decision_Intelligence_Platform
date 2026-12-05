"""RAG configuration (YAML + Pydantic)."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field, model_validator

__all__ = ["Config", "LLMConfig", "RetrieverConfig", "load_config"]


class LLMConfig(BaseModel):
    """LLM settings."""

    provider: str = "groq"  # "groq" | "openai" | "ollama"
    model: str = "openai/gpt-oss-20b"  # model name or path
    temperature: float = 0.0
    max_tokens: int = 512
    api_key_env: str = "GROQ_API_KEY"  # env var name


class RetrieverConfig(BaseModel):
    """Retriever settings."""

    index_path: str = "data/index/arxiv.faiss"
    embeddings_cache: str = "data/processed/arxiv_embeddings.npz"
    top_k: int = 5
    model_name: str = "all-MiniLM-L6-v2"
    source: Literal["arxiv", "knowledge_base"] = "arxiv"
    knowledge_database: str = "../Knowledge base/data/knowledge.sqlite3"
    chunk_size: int = Field(default=1000, gt=0)
    chunk_overlap: int = Field(default=150, ge=0)

    @model_validator(mode="after")
    def validate_chunking(self) -> RetrieverConfig:
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("chunk_overlap must be smaller than chunk_size")
        return self


class DataConfig(BaseModel):
    """Data paths."""

    arxiv_csv: str = "data/raw/arxiv_labeled.csv"


class LoggingConfig(BaseModel):
    """Logging settings."""

    level: str = "INFO"
    format: str = "%(asctime)s [%(levelname)s] %(name)s: %(message)s"
    datefmt: str = "%Y-%m-%d %H:%M:%S"
    log_file: str | None = None


class Config(BaseModel):
    """Root config."""

    environment: str = Field(default="dev")
    llm: LLMConfig
    retriever: RetrieverConfig
    data: DataConfig
    logging: LoggingConfig


def load_config(path: str | Path = "configs/dev.yaml") -> Config:
    """Load a YAML config file into a typed Config object."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")

    with path.open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)

    return Config(**raw)
