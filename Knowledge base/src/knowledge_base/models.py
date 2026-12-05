"""Core document model used by the local knowledge store."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class Document:
    """A text document and its source metadata."""

    title: str
    content: str
    source: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    id: int | None = None

    def __post_init__(self) -> None:
        self.title = self.title.strip()
        if not self.title:
            raise ValueError("Document title must not be empty")
        if not self.content.strip():
            raise ValueError("Document content must not be empty")
