# Knowledge Base

A local document library for the AI Decision Intelligence Platform. It stores documents in SQLite, can import text and Markdown files, and provides optional semantic retrieval for downstream RAG applications.

## Current capabilities

- Store a document title, body, optional source, and JSON-compatible metadata.
- Retrieve by numeric ID, list with pagination, and delete by ID.
- Search titles and bodies using case-insensitive substring matching.
- Split long documents into overlapping chunks while retaining their character offsets.
- Optional semantic search with Sentence Transformers, cached in memory and refreshed when the SQLite collection changes.
- The document model and SQLite store use Python's standard library; semantic retrieval is an optional install extra.

Search phrases are treated as literal text, including SQLite's `%` and `_` wildcard characters.

## Install

From this directory:

```bash
pip install -e ".[dev]"
```

To enable semantic retrieval:

```bash
pip install -e ".[semantic]"
```

## Import personal notes

```powershell
python -m knowledge_base add --database data/processed/personal.sqlite3 --file "C:\path\to\notes.md" --source notes
python -m knowledge_base list --database data/processed/personal.sqlite3
python -m knowledge_base search --database data/processed/personal.sqlite3 --query "project goals"
```

The `data/processed/` directory is ignored by Git so imported personal documents stay out of source control.

## Example

```python
from knowledge_base import Document, DocumentStore

with DocumentStore("data/knowledge.sqlite3") as store:
    saved = store.add(
        Document(
            title="Transformer notes",
            content="Self-attention lets a model relate tokens across a sequence.",
            source="research-notes",
            metadata={"topic": "NLP"},
        )
    )

    print(saved.id)
    for result in store.search("self-attention"):
        print(result.title, result.source)
```

The default database path is `knowledge_base.sqlite3` in the current working directory. Pass `:memory:` for an in-memory store.

## Tests

Run the test suite from this directory after installing the development tools:

```bash
pip install -e ".[dev]"
pytest
```

The tests cover validation, persistence, pagination, deletion, text search, chunking, semantic retrieval, and the import CLI.
