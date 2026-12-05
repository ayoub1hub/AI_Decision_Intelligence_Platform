"""Utilities for splitting long documents into overlapping text chunks."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class TextChunk:
    """A piece of a document and its character offsets in the original text."""

    text: str
    start: int
    end: int


def chunk_text(text: str, *, chunk_size: int = 1000, overlap: int = 150) -> list[TextChunk]:
    """Split text into bounded chunks, preferring word boundaries when possible."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be non-negative and smaller than chunk_size")
    if not text.strip():
        return []

    chunks: list[TextChunk] = []
    start = 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        if end < len(text):
            floor = start + max(1, chunk_size // 2)
            boundary = max(text.rfind("\n", floor, end), text.rfind(" ", floor, end))
            if boundary > start:
                end = boundary
        piece = text[start:end]
        if piece.strip():
            chunks.append(TextChunk(piece.strip(), start, end))
        if end == len(text):
            break
        next_start = max(start + 1, end - overlap)
        while next_start < end and text[next_start].isspace():
            next_start += 1
        start = next_start
    return chunks
