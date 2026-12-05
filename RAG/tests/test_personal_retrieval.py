"""Tests for the RAG adapter over the personal Knowledge Base."""

from dataclasses import dataclass

import numpy as np
from knowledge_base import Document, DocumentStore
from knowledge_base.retrieval import KnowledgeRetriever

from rag_engine.config import RetrieverConfig, load_config
from rag_engine.generator import LLMResponse
from rag_engine.pipeline import RAGPipeline
from rag_engine.retriever import KnowledgeBaseRetriever, RetrievedDoc


@dataclass
class FakeHit:
    document_id: int = 7
    title: str = "Personal notes"
    content: str = "Important local information."
    source: str | None = "my-notes"
    score: float = 0.91


class FakeKnowledgeRetriever:
    document_count = 4

    def __init__(self):
        self.called_with = None

    def retrieve(self, query: str, *, top_k: int, source: str | None):
        self.called_with = (query, top_k, source)
        return [FakeHit()]


class TinyEmbedder:
    def encode(self, sentences, **_kwargs):
        return np.asarray(
            [[float("budget" in sentence.lower()), float("garden" in sentence.lower())] for sentence in sentences],
            dtype=np.float32,
        )


class FakeLLM:
    model = "local-test-model"

    def __init__(self):
        self.messages = None

    def generate(self, messages):
        self.messages = messages
        return LLMResponse(content="I found a note about your household budget.", model=self.model)


def test_personal_config_selects_the_local_database() -> None:
    config = RetrieverConfig(
        source="knowledge_base",
        knowledge_database="../Knowledge base/data/processed/personal.sqlite3",
        chunk_size=800,
        chunk_overlap=100,
    )

    assert config.source == "knowledge_base"
    assert config.chunk_size == 800
    assert config.chunk_overlap == 100


def test_personal_yaml_selects_local_ollama_and_knowledge_base() -> None:
    config = load_config("configs/personal.yaml")

    assert config.llm.provider == "ollama"
    assert config.retriever.source == "knowledge_base"
    assert config.retriever.knowledge_database.endswith("personal.sqlite3")


def test_rag_answers_from_a_private_sqlite_document(tmp_path) -> None:
    database = tmp_path / "personal.sqlite3"
    with DocumentStore(database) as store:
        store.add(
            Document(
                title="Household budget",
                content="Monthly budget notes describe savings and home expenses.",
                source="personal-notes",
            )
        )
    semantic = KnowledgeRetriever(database, embedder=TinyEmbedder())
    retriever = KnowledgeBaseRetriever(database, semantic_retriever=semantic)
    llm = FakeLLM()
    pipeline = RAGPipeline(retriever=retriever, llm=llm, top_k=2)

    answer = pipeline.ask("What do my budget notes say?")

    assert answer.text == "I found a note about your household budget."
    assert len(answer.sources) == 1
    assert answer.sources[0].label == "personal-notes"
    assert "Monthly budget notes" in llm.messages[1]["content"]


def test_adapter_maps_personal_document_chunks_for_rag_prompts() -> None:
    backend = FakeKnowledgeRetriever()
    retriever = KnowledgeBaseRetriever(":memory:", semantic_retriever=backend)

    documents = retriever.retrieve("local information", top_k=3, label_filter="my-notes")

    assert backend.called_with == ("local information", 3, "my-notes")
    assert documents == [
        RetrievedDoc(
            index=7,
            score=0.91,
            title="Personal notes",
            abstract="Important local information.",
            label="my-notes",
            arxiv_id=None,
        )
    ]


def test_pipeline_reports_source_and_document_count() -> None:
    backend = FakeKnowledgeRetriever()
    retriever = KnowledgeBaseRetriever(":memory:", semantic_retriever=backend)
    llm = type("FakeLLM", (), {"model": "fake-model"})()
    pipeline = RAGPipeline(retriever=retriever, llm=llm, top_k=3)

    assert pipeline.source == "knowledge_base"
    assert pipeline.document_count == 4
    assert "source='knowledge_base'" in repr(pipeline)
