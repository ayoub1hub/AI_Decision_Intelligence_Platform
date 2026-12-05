"""Optional semantic retrieval over documents stored in SQLite."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol, Self

import numpy as np

from knowledge_base.chunking import chunk_text
from knowledge_base.models import Document
from knowledge_base.store import DocumentStore


class TextEmbedder(Protocol):
    """The small Sentence Transformer-compatible interface used for embeddings."""

    def encode(self, sentences: list[str], **kwargs: Any) -> Any: ...


@dataclass(frozen=True)
class KnowledgeHit:
    """A document chunk ranked by semantic similarity."""

    document_id: int
    title: str
    content: str
    source: str | None
    metadata: dict[str, Any]
    chunk_index: int
    score: float


class KnowledgeRetriever:
    """Cache normalized embeddings and search local documents by cosine similarity.

    Sentence Transformers is optional. Supply any compatible ``embedder`` for
    testing or custom vector models, or install the ``semantic`` extra to load
    the default all-MiniLM-L6-v2 model.
    """

    def __init__(
        self,
        database: str | Path | DocumentStore,
        *,
        model_name: str = "all-MiniLM-L6-v2",
        chunk_size: int = 1000,
        overlap: int = 150,
        embedder: TextEmbedder | None = None,
    ) -> None:
        if embedder is None:
            try:
                from sentence_transformers import SentenceTransformer
            except ImportError as exc:
                raise ImportError(
                    "semantic retrieval needs the 'semantic' extra: "
                    "pip install -e \".[semantic]\""
                ) from exc
            embedder = SentenceTransformer(model_name)
        if chunk_size <= 0:
            raise ValueError("chunk_size must be positive")
        if overlap < 0 or overlap >= chunk_size:
            raise ValueError("overlap must be non-negative and smaller than chunk_size")
        self._store = database if isinstance(database, DocumentStore) else DocumentStore(database)
        self._owns_store = not isinstance(database, DocumentStore)
        self.embedder = embedder
        self.chunk_size = chunk_size
        self.overlap = overlap
        self._fingerprint: str | None = None
        self._hits: list[KnowledgeHit] = []
        self._vectors = np.empty((0, 0), dtype=np.float32)

    def retrieve(self, query: str, *, top_k: int = 5, source: str | None = None) -> list[KnowledgeHit]:
        """Return matching chunks in descending cosine-similarity order."""
        if top_k <= 0:
            raise ValueError("top_k must be positive")
        if not query.strip():
            return []
        self.refresh()
        if not self._hits:
            return []

        query_vector = self._encode([query])[0]
        scores = self._vectors @ query_vector
        order = np.argsort(-scores, kind="stable")
        results: list[KnowledgeHit] = []
        for index in order:
            hit = self._hits[int(index)]
            if source is not None and hit.source != source:
                continue
            results.append(
                KnowledgeHit(
                    document_id=hit.document_id,
                    title=hit.title,
                    content=hit.content,
                    source=hit.source,
                    metadata=hit.metadata,
                    chunk_index=hit.chunk_index,
                    score=float(scores[index]),
                )
            )
            if len(results) >= top_k:
                break
        return results

    def refresh(self) -> None:
        """Rebuild cached vectors if the SQLite document collection has changed."""
        documents = self._read_all_documents()
        fingerprint = self._collection_fingerprint(documents)
        if fingerprint == self._fingerprint:
            return

        hits: list[KnowledgeHit] = []
        texts: list[str] = []
        for document in documents:
            for index, chunk in enumerate(
                chunk_text(document.content, chunk_size=self.chunk_size, overlap=self.overlap)
            ):
                hits.append(
                    KnowledgeHit(
                        document_id=document.id or 0,
                        title=document.title,
                        content=chunk.text,
                        source=document.source,
                        metadata=document.metadata,
                        chunk_index=index,
                        score=0.0,
                    )
                )
                texts.append(f"{document.title}\n{chunk.text}")

        self._hits = hits
        self._vectors = self._encode(texts) if texts else np.empty((0, 0), dtype=np.float32)
        self._fingerprint = fingerprint

    def close(self) -> None:
        """Close the SQLite store when this retriever created it."""
        if self._owns_store:
            self._store.close()

    @property
    def document_count(self) -> int:
        """Number of source documents currently stored."""
        return len(self._read_all_documents())

    def _encode(self, texts: list[str]) -> np.ndarray:
        vectors = np.asarray(
            self.embedder.encode(texts, normalize_embeddings=True, convert_to_numpy=True),
            dtype=np.float32,
        )
        if vectors.ndim != 2 or vectors.shape[0] != len(texts):
            raise ValueError("embedder must return one vector per input text")
        if not np.isfinite(vectors).all():
            raise ValueError("embedder returned a non-finite vector")
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        if np.any(norms == 0):
            raise ValueError("embedder returned an empty vector")
        return vectors / norms

    def _read_all_documents(self) -> list[Document]:
        batch_size = 500
        documents: list[Document] = []
        offset = 0
        while True:
            batch = self._store.list_documents(limit=batch_size, offset=offset)
            documents.extend(batch)
            if len(batch) < batch_size:
                return documents
            offset += batch_size

    @staticmethod
    def _collection_fingerprint(documents: list[Document]) -> str:
        digest = hashlib.blake2b(digest_size=20)
        for document in documents:
            value = (
                document.id,
                document.title,
                document.content,
                document.source,
                json.dumps(document.metadata, sort_keys=True, ensure_ascii=False),
            )
            digest.update(repr(value).encode("utf-8"))
        return digest.hexdigest()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()
