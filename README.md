# Local Wikipedia RAG Assistant

A university homework project that implements a fully local Retrieval-Augmented Generation (RAG) assistant over Wikipedia content about famous people and places.

The system ingests Wikipedia pages, chunks and stores them locally (SQLite + Chroma), retrieves relevant context for a query, and generates grounded answers with a local Ollama model.

## Features

- Fully local pipeline (no external LLM API)
- Wikipedia ingestion for people and places
- Custom paragraph-first chunking strategy
- Local embeddings with `nomic-embed-text` via Ollama
- Persistent Chroma vector store (cosine distance) with metadata filtering
- SQLite storage for documents and chunks
- Rule-based query routing (`person`, `place`, `both`, `unknown`)
- SQLite keyword fallback retriever when vector results are missing
- Streamlit chat UI and backup CLI interface
- Quick demo ingestion (`quick_ingest.py`) for fast classroom runs
- Evaluation script with example homework queries (`eval_examples.py`)

## Architecture Overview

1. **Ingestion**
   - Fetch Wikipedia text with MediaWiki API
   - Clean and chunk text
   - Save documents/chunks to SQLite
   - Embed chunks locally and store in Chroma

2. **Query-time**
   - Route query type with rule-based logic
   - Retrieve top-k chunks from one Chroma collection using metadata filters
   - Build grounded prompt from retrieved context
   - Generate answer locally with Ollama

## Folder Structure

```text
local-wikipedia-rag/
  README.md
  product_prd.md
  recommendation.md
  requirements.txt
  .gitignore
  app.py
  cli.py
  ingest.py
  quick_ingest.py
  eval_examples.py
  src/
    __init__.py
    config.py
    entities.py
    wikipedia_fetcher.py
    chunker.py
    database.py
    embeddings.py
    vector_store.py
    router.py
    retriever.py
    llm.py
    rag_pipeline.py
    utils.py
  data/
    .gitkeep
  chroma_db/
    .gitkeep
```

## Requirements

- Python 3.11+ (tested in local environment)
- [Ollama](https://ollama.com/download) installed and running locally
- Internet access during ingestion (to fetch Wikipedia pages)

## Installing Dependencies

From the project root:

```bash
pip install -r requirements.txt
```

## Installing and Running Ollama

1. Install Ollama from [https://ollama.com/download](https://ollama.com/download)
2. Start Ollama on your machine
3. Confirm it is running (default local endpoint):
   - `http://localhost:11434`

## Pulling Local Models

```bash
ollama pull llama3.2:3b
ollama pull nomic-embed-text
```

## Running Ingestion

Build the local SQLite + Chroma index:

```bash
python ingest.py
```

Optional clean rebuild:

```bash
python ingest.py --clear
```

### Quick Demo Mode (fast)

For a fast demo or classroom run, use `quick_ingest.py`. It indexes only 6 representative entities (Albert Einstein, Marie Curie, Nikola Tesla, Eiffel Tower, Hagia Sophia, Statue of Liberty) and embeds only the first few chunks per entity, completing in roughly one minute:

```bash
python quick_ingest.py
```

This is useful when full ingestion would take too long during a presentation.

## Starting Streamlit App

```bash
streamlit run app.py
```

## Starting CLI

```bash
python cli.py
```

CLI commands:
- `/exit` quit
- `/clear` clear terminal/chat state
- `/context on` show retrieved chunks
- `/context off` hide retrieved chunks

## Example Questions

- Who was Albert Einstein and what is he known for?
- What did Marie Curie discover?
- Why is Nikola Tesla famous?
- Compare Lionel Messi and Cristiano Ronaldo.
- Where is the Eiffel Tower located?
- What is Machu Picchu?
- Compare the Eiffel Tower and the Statue of Liberty.
- Which person is associated with electricity?
- Who is the president of Mars? (expected fallback case)

You can run a prepared query set with:

```bash
python eval_examples.py
```

## Chunking Strategy

The project uses a custom, explainable chunking strategy:

- Split text into paragraphs first
- Build chunks around ~800 words (roughly 700-900 range)
- Add ~100-word overlap between neighboring chunks

Rationale:
- Large enough to preserve context
- Small enough for retrieval quality and local LLM prompt limits
- Overlap helps avoid losing facts at chunk boundaries

## Vector Store Design

This project uses **one persistent Chroma collection** with metadata filtering (instead of separate person/place collections).

Why:
- Simpler architecture and maintenance
- Supports `person`, `place`, and `both` queries with metadata filters
- Keeps ingestion and retrieval logic straightforward for homework scope

Stored metadata includes:
- `entity_name`
- `entity_type`
- `wikipedia_url`
- `chunk_index`
- `sqlite_chunk_id`

## Query Routing

Routing is rule-based and explainable:

1. Detect known entity names and aliases
2. Classify query as `person`, `place`, `both`, or `unknown`
3. Use keyword hints if no explicit entity is found
4. Build a metadata filter for Chroma retrieval when applicable

This keeps behavior transparent for demonstration and grading.

## Failure Behavior

If retrieved context is insufficient, the system returns:

`I don't know.`

This behavior is explicitly enforced in the prompt and pipeline logic to reduce hallucinations.

## Limitations

- Depends on local Ollama availability and model quality
- Retrieval quality may vary for ambiguous or very broad questions
- Wikipedia parsing is heuristic and may miss some nuanced structure
- No advanced reranker in current version

## Possible Improvements

- Add hybrid retrieval (dense + keyword/BM25)
- Add reranking before generation
- Add automated evaluation metrics and scoring
- Improve entity linking for misspellings and aliases
- Add richer source citation formatting in UI

## Demo Video Link

Add your demo video link here:

`[Demo Video Placeholder](https://example.com/your-demo-link)`
