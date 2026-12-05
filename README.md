# AI Decision Intelligence Platform

A collection of standalone Python modules for building end-to-end AI systems, from numerical methods and data pipelines to NLP and retrieval-augmented generation.

## Project modules

| # | Module | What it contains | Status |
|---|---|---|---|
| 1 | [Numerical Computing Lab](./Numerical%20Computing%20Lab/) | Root finding, linear system solvers, ODE solvers, notebooks, and an interactive app | Implemented |
| 2 | [Data Engineering](./Data%20Engineering/) | Ingestion, validation, cleaning, feature engineering, Parquet/DuckDB storage, and CLI | Implemented |
| 3 | [NLP](./NLP/) | Text preprocessing, TF-IDF and BERT embeddings, classification, clustering, and semantic search | Implemented |
| 4 | [RAG](./RAG/) | FAISS retrieval, configurable LLM generation, cited answers, evaluation, CLI, and a Streamlit interface | Implemented; data and API credentials required to run end to end |
| 5 | [Knowledge Base](./Knowledge%20base/) | Local SQLite document storage, chunking, semantic retrieval, and RAG integration | Implemented |
| 6 | [Machine Learning](./Machine%20Learning/) | Tabular classification, regression, evaluation, saved models, and batch prediction | Implemented |
| 7 | [Computer Vision](./Computer%20Vision/) | Local image features, classification, evaluation, and prediction | Implemented |
| 8 | [LLM](./LLM/) | Provider-neutral text generation across OpenAI, Groq, and local Ollama | Implemented |
| 9 | [Agentic AI](./Agentic%20AI/) | Bounded tool use with explicit allowlists and approval points | Implemented |
| 10 | [PoC / Vertex AI](./PoC-Vertex%20AI/) | A local-testable custom prediction container and Vertex AI deployment guide | Implemented; cloud deployment requires project setup |

## How the modules fit together

The Data Engineering module prepares and stores research data. NLP supplies text representations and semantic search. RAG can retrieve either arXiv papers or private documents from the Knowledge Base, then ask a configured LLM to generate an answer grounded in those sources. The numerical lab provides independent numerical methods and visual demonstrations.

Each implemented module is designed to work as its own installable Python package, with module-specific dependencies, configuration, documentation, and tests.

## Quick start: integrated application

On Windows, create one Python 3.14 environment in the repository root. Install the module packages and app dependencies, then start the four-view platform:

```powershell
py -3.14 -m venv .venv
Set-ExecutionPolicy -Scope Process RemoteSigned
.\.venv\Scripts\Activate.ps1
.\scripts\setup_platform.ps1
python -m streamlit run app.py
```

The app has four views: Home, Data & Models, Text & Knowledge, and Images & Agents. The arXiv collection needs its local index; personal-document RAG needs documents in the Knowledge Base and a running local Ollama model or hosted LLM credentials. See the [RAG README](./RAG/README.md) for data and provider setup. Each module remains usable separately through its own CLI and package API.

## Implemented work

### Numerical Computing Lab

- Root finding: dichotomy, Newton, and secant methods.
- Linear systems: Gaussian elimination, LU, Jacobi, and Gauss-Seidel methods.
- ODEs: Euler, RK4, and RK45 solvers.
- Includes notebooks, plots, and a Streamlit interface. The module README reports 83 tests and convergence checks against SciPy.

### Data Engineering

- CSV and API ingestion, schema validation, data cleaning, and feature engineering.
- Parquet and DuckDB storage, command-line workflows, and HTML quality reports.
- The module README reports 31 tests and GitHub Actions CI.

### NLP

- Text cleaning and preprocessing, TF-IDF features, and Sentence Transformers embeddings (`all-MiniLM-L6-v2`).
- arXiv category classification, KMeans topic clustering, and FAISS semantic search.
- The module README reports a best classification accuracy of 78% with BERT embeddings and 65 tests.

### RAG

- Semantic retrieval over a local arXiv corpus using Sentence Transformers and FAISS.
- LLM backends for Groq, OpenAI, and Ollama, with configurable prompts and retry handling.
- Answers include inline source citations; evaluation includes faithfulness, answer relevance, and a retrieval-score precision proxy.
- CLI commands support asking questions, searching without generation, and building the index. A Streamlit app provides an interactive question interface.

### Knowledge Base

- Initial standalone package with a validated document model and SQLite persistence.
- Add, get, list, delete, and case-insensitive substring search operations, with a text and Markdown import CLI.
- Overlapping text chunking and optional semantic retrieval integrate the private SQLite store with RAG.
- 26 tests cover validation, persistence, chunking, retrieval, and CLI workflows.

### Machine Learning

- Classification and regression workflows for CSV data with numeric and categorical preprocessing.
- Logistic regression, random forest, and linear regression baselines with held-out evaluation metrics.
- Save model pipelines and use them to score new CSV data; includes example training and prediction datasets and 10 tests.

### Computer Vision

- EXIF-aware image loading and normalization with fixed-size gradient and color histogram features.
- Train local SVM classifiers from class-folder image datasets and score new images.
- Eight generated-image tests cover preprocessing, model persistence, and prediction.

### LLM

- Shared text generation client for OpenAI, Groq, and local Ollama with a common response format.
- API keys are read from environment variables; requests are retried for temporary service failures.
- Includes a single-turn CLI and seven local-server tests that do not require API credentials.

### Agentic AI

- LLM-selected calls to explicitly registered Python tools, with a configurable step limit.
- Tools require approval by default; unregistered tools are rejected and tool output is capped.
- Includes a safe arithmetic tool and fake-model tests that do not call external services.

### PoC / Vertex AI

- Serves the tabular ML model artifact through local health and prediction routes compatible with Vertex AI custom containers.
- The service can load a local artifact or one provided through Vertex AI's model-artifact storage path.
- Local HTTP tests run without cloud credentials; deployment instructions are documented but no cloud resources are created.

## RAG quick start

From the `RAG` directory, install the package, configure `configs/dev.yaml` and the provider API key (for example, `GROQ_API_KEY`), then prepare the corpus and index before asking a question:

```bash
pip install -e ".[dev,ui]"
python -m rag_engine build-index
python -m rag_engine ask "What are the main approaches to vision transformers?"
```

To run the interface:

```bash
python -m streamlit run app.py
```

The corpus and generated index are local data artifacts and are not committed to the repository. See [RAG/README.md](./RAG/README.md) and [RAG/configs/dev.yaml](./RAG/configs/dev.yaml) for details.

## Tech stack

| Area | Tools |
|---|---|
| Numerical computing | NumPy, SciPy (validation) |
| Data engineering | Pandas, PyArrow, DuckDB, Pydantic |
| NLP and retrieval | NLTK, scikit-learn, Sentence Transformers, FAISS |
| LLM integration | Groq, OpenAI-compatible API, Ollama |
| Development | pytest, Ruff, mypy, GitHub Actions |

## Running and developing modules

Each module has its own README with installation and usage instructions. Install a module's `.[dev]` extra to run its tests and lint checks. The RAG personal-data mode uses the Knowledge Base SQLite store; its setup and privacy notes are in the [RAG README](./RAG/README.md). The integrated interface is [app.py](./app.py) and its Windows installer is [scripts/setup_platform.ps1](./scripts/setup_platform.ps1). Uploaded data and trained models are kept in ignored local folders. The Vertex AI module can be exercised locally without cloud credentials; deploying it requires a configured Google Cloud project and may create billable resources.

## License

MIT (or your choice)
