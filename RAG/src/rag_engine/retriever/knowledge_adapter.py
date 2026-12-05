"""Adapt the personal Knowledge Base retriever to the RAG document interface."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from rag_engine.retriever.retriever import RetrievedDoc


class KnowledgeBaseRetriever:
    """Expose local Knowledge Base chunks as RAG ``RetrievedDoc`` records."""

    source = "knowledge_base"

    def __init__(
        self,
        database_path: str | Path,
        *,
        model_name: str = "all-MiniLM-L6-v2",
        chunk_size: int = 1000,
        chunk_overlap: int = 150,
        semantic_retriever: Any | None = None,
    ) -> None:
        if semantic_retriever is None:
            try:
                from knowledge_base.retrieval import KnowledgeRetriever
            except ImportError as exc:
                raise ImportError(
                    "Personal document retrieval needs the Knowledge Base package. "
                    "From the RAG folder, install it with: "
                    'python -m pip install -e "..\\Knowledge base[semantic]"'
                ) from exc
            semantic_retriever = KnowledgeRetriever(
                database_path,
                model_name=model_name,
                chunk_size=chunk_size,
                overlap=chunk_overlap,
            )
        self._semantic_retriever = semantic_retriever

    @property
    def document_count(self) -> int:
        return self._semantic_retriever.document_count

    def retrieve(
        self,
        query: str,
        *,
        top_k: int = 5,
        label_filter: str | None = None,
    ) -> list[RetrievedDoc]:
        """Retrieve personal document chunks and map them to the RAG prompt type."""
        hits = self._semantic_retriever.retrieve(query, top_k=top_k, source=label_filter)
        return [
            RetrievedDoc(
                index=hit.document_id,
                score=hit.score,
                title=hit.title,
                abstract=hit.content,
                label=hit.source or "personal",
                arxiv_id=None,
            )
            for hit in hits
        ]

    def close(self) -> None:
        """Close the underlying SQLite connection when supported."""
        close = getattr(self._semantic_retriever, "close", None)
        if close is not None:
            close()
