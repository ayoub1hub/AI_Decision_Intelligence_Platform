"""Tests for text chunking and offset tracking."""

import itertools

import pytest

from knowledge_base.chunking import chunk_text


def test_chunk_text_respects_size_and_tracks_offsets() -> None:
    text = "First note. " * 20

    chunks = chunk_text(text, chunk_size=50, overlap=10)

    assert len(chunks) > 1
    assert all(len(chunk.text) <= 50 for chunk in chunks)
    assert all(text[chunk.start : chunk.end].strip() == chunk.text for chunk in chunks)
    assert all(right.start < left.end for left, right in itertools.pairwise(chunks))


def test_chunk_text_handles_empty_content() -> None:
    assert chunk_text("   ") == []


@pytest.mark.parametrize(("chunk_size", "overlap"), [(0, 0), (10, -1), (10, 10)])
def test_chunk_text_rejects_invalid_sizes(chunk_size: int, overlap: int) -> None:
    with pytest.raises(ValueError):
        chunk_text("some content", chunk_size=chunk_size, overlap=overlap)
