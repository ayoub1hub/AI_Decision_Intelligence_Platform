"""Semantic search tests use a deterministic local fake embedder."""

import numpy as np
import pytest

from knowledge_base import Document, DocumentStore
from knowledge_base.retrieval import KnowledgeRetriever


class TinyEmbedder:
    terms = ("budget", "savings", "garden", "plants", "neural", "attention")

    def encode(self, sentences, **_kwargs):
        vectors = []
        for sentence in sentences:
            lowered = sentence.lower()
            vector = [float(lowered.count(term)) for term in self.terms]
            if not any(vector):
                vector[0] = 1.0
            vectors.append(vector)
        array = np.asarray(vectors, dtype=np.float32)
        if _kwargs.get("normalize_embeddings"):
            array /= np.maximum(np.linalg.norm(array, axis=1, keepdims=True), 1e-12)
        return array


def test_semantic_search_ranks_personal_documents_and_filters_source() -> None:
    with DocumentStore(":memory:") as store:
        budget = store.add(
            Document(title="Monthly budget", content="Track spending and build savings.", source="notes")
        )
        store.add(Document(title="Garden", content="Water plants and prune roses.", source="journal"))
        retriever = KnowledgeRetriever(store, embedder=TinyEmbedder())

        results = retriever.retrieve("budget savings", top_k=2, source="notes")

        assert len(results) == 1
        assert results[0].document_id == budget.id
        assert results[0].source == "notes"
        assert results[0].score > 0.5


def test_retriever_refreshes_when_documents_are_added() -> None:
    with DocumentStore(":memory:") as store:
        retriever = KnowledgeRetriever(store, embedder=TinyEmbedder())
        assert retriever.retrieve("neural attention") == []

        added = store.add(Document(title="Neural notes", content="Neural attention is useful."))

        assert retriever.retrieve("neural attention")[0].document_id == added.id


@pytest.mark.parametrize(("query", "top_k"), [("", 3), ("garden", 0)])
def test_retriever_handles_empty_queries_and_rejects_invalid_top_k(query: str, top_k: int) -> None:
    with DocumentStore(":memory:") as store:
        retriever = KnowledgeRetriever(store, embedder=TinyEmbedder())
        if top_k == 0:
            with pytest.raises(ValueError, match="top_k"):
                retriever.retrieve(query, top_k=top_k)
        else:
            assert retriever.retrieve(query, top_k=top_k) == []
