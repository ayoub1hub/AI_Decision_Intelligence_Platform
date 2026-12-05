"""Tests for the SQLite document store."""

import pytest

from knowledge_base import Document, DocumentStore


def test_add_and_get_round_trip_in_memory() -> None:
    with DocumentStore(":memory:") as store:
        document = store.add(
            Document(
                title="Transformer notes",
                content="Self-attention relates tokens.",
                source="research-notes",
                metadata={"topic": "NLP", "tags": ["attention", "模型"]},
            )
        )

        assert document.id is not None
        assert store.get(document.id) == document
        assert store.get(999) is None


def test_file_store_persists_documents(tmp_path) -> None:
    database = tmp_path / "nested" / "knowledge.sqlite3"
    with DocumentStore(database) as store:
        saved = store.add(Document(title="Saved", content="Survives reopen"))

    with DocumentStore(database) as reopened:
        assert reopened.get(saved.id) == saved


def test_list_documents_supports_pagination() -> None:
    with DocumentStore(":memory:") as store:
        saved = [store.add(Document(title=f"Doc {i}", content="text")) for i in range(4)]

        assert store.list_documents() == saved
        assert store.list_documents(limit=2, offset=1) == saved[1:3]
        assert store.list_documents(limit=0) == []


@pytest.mark.parametrize(("limit", "offset"), [(-1, 0), (1, -1)])
def test_list_documents_rejects_negative_pagination(limit: int, offset: int) -> None:
    with DocumentStore(":memory:") as store, pytest.raises(ValueError, match="non-negative"):
        store.list_documents(limit=limit, offset=offset)


def test_search_matches_title_and_content_case_insensitively() -> None:
    with DocumentStore(":memory:") as store:
        title_match = store.add(Document(title="Attention Guide", content="Basics"))
        content_match = store.add(Document(title="Other", content="SELF-ATTENTION notes"))
        store.add(Document(title="Unrelated", content="No match"))

        assert store.search("attention") == [title_match, content_match]
        assert store.search("  ") == []
        assert store.search("attention", limit=1) == [title_match]


@pytest.mark.parametrize("query", ["50% off", "file_name", "what!_now"])
def test_search_treats_like_wildcards_as_literal_text(query: str) -> None:
    with DocumentStore(":memory:") as store:
        literal = store.add(Document(title="Literal", content=f"Contains {query} exactly"))
        store.add(Document(title="Wildcard decoy", content=query.replace("%", "X").replace("_", "X")))

        assert store.search(query) == [literal]


def test_delete_reports_whether_document_existed() -> None:
    with DocumentStore(":memory:") as store:
        saved = store.add(Document(title="Temporary", content="To delete"))

        assert store.delete(saved.id)
        assert store.get(saved.id) is None
        assert not store.delete(saved.id)


def test_search_rejects_negative_limit() -> None:
    with DocumentStore(":memory:") as store, pytest.raises(ValueError, match="non-negative"):
        store.search("anything", limit=-1)
