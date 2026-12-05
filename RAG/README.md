# RAG Engine

Retrieval-Augmented Generation module for the **AI Decision Intelligence Platform**. It retrieves relevant arXiv abstracts from a local FAISS index and generates grounded answers with inline citations.

## Pipeline

```text
Question → Sentence Transformers query embedding → FAISS top-k retrieval
         → grounded prompt → configured LLM → answer with source citations
```

## Features

- Semantic retrieval over a local arXiv corpus using `all-MiniLM-L6-v2` and FAISS.
- LLM providers: Groq, OpenAI, or Ollama, selected through YAML configuration.
- Answers cite retrieved sources as `[1]`, `[2]`, and so on.
- Prompt instructions ask the model to use the supplied context and acknowledge when it is insufficient.
- CLI for asking questions, searching without generation, and building the index.
- Evaluation metrics for faithfulness, answer relevance, and mean retrieval similarity (a precision proxy).
- Streamlit question interface, available as an optional install extra.
- Unit and pipeline tests use mocked LLM calls so normal test runs do not require API access.

## Install

Use Python 3.14 for the RAG runtime. From this directory in PowerShell, create the environment and install the package plus its development and UI dependencies:

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[dev,ui]"
```

If you only need the package and not the web interface, omit `ui`:

```bash
pip install -e ".[dev]"
```

## Prepare data and index

The default configuration expects these local files:

- `data/raw/arxiv_labeled.csv` — arXiv metadata with title, abstract, and label columns.
- `data/processed/arxiv_embeddings.npz` — an `embeddings` array aligned row-for-row with the CSV.

Generated index files are written as `data/index/arxiv.faiss` and `data/index/arxiv.parquet`. The corpus and generated files are local artifacts and are not included in Git.

Build the index from the `RAG` directory:

```bash
python -m rag_engine build-index
```

## Configure the LLM

Edit `configs/dev.yaml` to choose the provider and model. The default config uses Groq and reads the API key from `GROQ_API_KEY`. Set that environment variable before asking questions. For OpenAI, configure an OpenAI model and its API-key environment variable. Ollama can be installed with `pip install -e ".[ollama]"` and requires a running local Ollama service.

## Use the CLI

Run commands from the `RAG` directory so the default relative config and data paths resolve correctly:

```bash
python -m rag_engine search "vision transformers" --top-k 5
python -m rag_engine ask "What are the main approaches to vision transformers?"
python -m rag_engine ask "Recent work on language models" --label cs.CL --top-k 5
```

Use `--config path/to/config.yaml` before the subcommand to select a different configuration.

## Run the Streamlit app

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

## Use your personal documents

The app can retrieve from either the arXiv index or a local Knowledge Base. The personal configuration uses Ollama so retrieved document text stays on your machine.

From the `RAG` directory, install the sibling Knowledge Base package and RAG's Ollama client:

```powershell
python -m pip install -e "..\Knowledge base[semantic]"
python -m pip install -e ".[ollama]"
```

Start Ollama and make sure the configured model is available locally. Then import text or Markdown notes into the local database:

```powershell
python -m knowledge_base add --database "..\Knowledge base\data\processed\personal.sqlite3" --file "C:\path\to\your\notes.md" --source notes
```

Start the app with `python -m streamlit run app.py`, then change the sidebar's **Config file** to `configs/personal.yaml`. It will search the local database and show the source label for each retrieved note. The first semantic search may need to download the configured embedding model; the note text itself is sent to the local Ollama service, not to the embedding model host.

To use a hosted model instead, change the provider in `configs/personal.yaml` and configure its API key. Retrieved document text will then be sent to that provider as part of the prompt.

The app lets you ask a question, choose the number of retrieved documents, filter by arXiv category, and inspect the answer, token counts, and source abstracts.

## Evaluate

Prepare a YAML question set at `data/processed/test_questions.yaml` (or pass another path), then run:

```bash
python scripts/evaluate.py --questions data/processed/test_questions.yaml
```

Evaluation uses the configured LLM as a judge for answer faithfulness and relevance, so it requires API access. The retrieval similarity metric is deterministic.
