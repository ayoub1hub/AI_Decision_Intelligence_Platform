"""Tests for document validation and normalization."""

import pytest

from knowledge_base import Document


def test_document_strips_title_and_keeps_metadata() -> None:
    document = Document(
        title="  Research notes  ",
        content=" Notes about transformers. ",
        source="local-file",
        metadata={"topic": "NLP"},
    )

    assert document.title == "Research notes"
    assert document.content == " Notes about transformers. "
    assert document.metadata == {"topic": "NLP"}


@pytest.mark.parametrize("title", ["", "   "])
def test_document_rejects_empty_title(title: str) -> None:
    with pytest.raises(ValueError, match="title"):
        Document(title=title, content="Some content")


@pytest.mark.parametrize("content", ["", "   "])
def test_document_rejects_empty_content(content: str) -> None:
    with pytest.raises(ValueError, match="content"):
        Document(title="A title", content=content)
