# Project RAG

A minimal **Retrieval-Augmented Generation (RAG)** application built with LangChain, ChromaDB, and OpenAI.

The workflow has two steps:

1. Ingest PDF files from `base/` and build a local vector store in `db/`.
2. Ask a question, retrieve relevant chunks, and generate an answer with an LLM.

## Project Structure

- `create_db.py`: PDF ingestion, chunking, and vector store creation.
- `main.py`: question-answer flow with retrieval + LLM generation.
- `requirements.txt`: pinned Python dependencies.
- `dockerfile`: container image definition.
- `.env`: local environment variables (not committed).
- `base/`: source documents (`.pdf`, not committed).
- `db/`: persisted Chroma vector database (not committed).

## Prerequisites

- Python 3.10+ (3.12 recommended).
- An OpenAI API key with access to embedding and chat models.
- Optional: Docker.

## Quick Start (Local)

### 1. Create and activate a virtual environment

PowerShell:

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

### 2. Install dependencies

```powershell
pip install -r requirements.txt
```

### 3. Configure environment variables

Create `.env` in the project root:

```env
OPENAI_API_KEY=your_openai_api_key
```

### 4. Add source documents

Place your `.pdf` files in `base/`.

### 5. Build the vector database

```powershell
python create_db.py
```

### 6. Ask questions

```powershell
python main.py
```

## Docker Usage

### Build image

```powershell
docker build -t project-rag -f dockerfile .
```

### Run container

```powershell
docker run --rm -it `
  -e OPENAI_API_KEY=your_openai_api_key `
  -v "${PWD}\base:/app/base" `
  -v "${PWD}\db:/app/db" `
  project-rag
```

## Docker Compose (Recommended)

This project includes a startup routine in `docker-entrypoint.sh`:

- If `db/` is empty or missing, it runs `create_db.py`.
- Then it starts `main.py`.

### First run (recommended for interactive Q&A)

Use `run` to attach an interactive terminal to the CLI app:

```powershell
docker compose run --rm rag
```

You should see:

```text
Write your question:
```

Type your question and press Enter.

### Run with Compose (`up`)

Use `up` mainly for service lifecycle/logs:

```powershell
docker compose up --build
```

If you need interactive input while using `up`, open another terminal:

```powershell
docker compose exec -it rag python main.py
```

### Behavior controls

- `AUTO_INDEX=true` (default): auto-build vector DB only when empty.
- `AUTO_INDEX=false`: skip auto-indexing and run only `main.py`.

### Runtime environment variables

- `LOG_LEVEL` (default: `INFO`)
- `TOP_K` (default: `4`)
- `RELEVANCE_THRESHOLD` (default: `0.7`)
- `DB_PATH` (default: `db` local, `/app/db` in Compose)
- `BASE_FOLDER` (default: `base` local, `/app/base` in Compose)
- `INDEX_MANIFEST_PATH` (default: `db/index_manifest.json`)

## C4 Diagram (Container Level)

```mermaid
flowchart LR
    user["Person: User"]
    app["Container: Python CLI App\n(main.py / create_db.py)\nLangChain orchestration"]
    base["Container: Document Store\nLocal folder: base/ (PDFs)"]
    vectordb["Container: Vector Database\nChroma persisted in db/"]
    openai["External System: OpenAI API\nEmbeddings + Chat Model"]

    user -->|"asks question / runs scripts"| app
    app -->|"reads PDFs for ingestion"| base
    app -->|"writes embeddings"| vectordb
    app -->|"retrieves relevant chunks"| vectordb
    app -->|"requests embeddings + generation"| openai
    app -->|"returns answer"| user
```

## Operational Notes and Best Practices

- Keep `OPENAI_API_KEY` in `.env` only. Never commit secrets.
- Rebuild the vector database after adding or removing PDFs.
- Use `requirements.txt` for reproducible local environments.
- Keep `base/`, `db/`, `.env`, and `venv/` out of version control.
- Validate retrieval quality periodically (chunk size, overlap, relevance threshold).
- Indexing is incremental and idempotent per source file:
  - Chunks receive deterministic IDs based on `source_id + page + start_index + content`.
  - Before inserting new chunks for a given `source_id`, old chunks from that source are removed.
  - A manifest (`index_manifest.json`) stores a file hash per `source_id`, so unchanged PDFs are skipped.

## Troubleshooting

- `Could not find relevant information in the knowledge base.`
  - Ensure PDFs exist in `base/`.
  - Re-run `python create_db.py`.
- Docker Compose is running but you cannot type a question
  - Prefer `docker compose run --rm rag` for interactive CLI usage.
  - If using `docker compose up`, run `docker compose exec -it rag python main.py` in another terminal.
- OpenAI authentication or quota errors
  - Confirm `OPENAI_API_KEY` is set correctly.
  - Check API usage limits in your OpenAI account.
- Dependency/import issues
  - Update pip and reinstall: `pip install -r requirements.txt`.

## Unit Tests

Run unit tests with:

```powershell
python -m pytest -q
```

Test files:

- `tests/test_main.py`
- `tests/test_create_db.py`
