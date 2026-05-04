# Product Requirements Document (PRD)

## Product Overview

Local Wikipedia RAG Assistant is a university homework project that demonstrates a full Retrieval-Augmented Generation pipeline running entirely on localhost.  
The system ingests Wikipedia content about famous people and places, stores chunked data in local databases, retrieves relevant context for user queries, and generates grounded answers using a local Ollama model.

## Goals

- Build an end-to-end local RAG system without external LLM APIs.
- Ingest and index Wikipedia content for required people and places.
- Provide grounded question answering with transparent retrieval context.
- Support both Streamlit and CLI interfaces for demonstration reliability.
- Return safe fallback output (`I don't know.`) when context is insufficient.

## Non-goals

- Cloud deployment or distributed serving
- External paid AI services (OpenAI, Gemini, Claude, etc.)
- Advanced agent workflows and tool orchestration
- Production-level security, auth, and multi-user support
- Heavy framework abstractions (LangChain/LlamaIndex)

## Target Users

- Primary: Course instructor / teaching assistant evaluating homework
- Secondary: Student presenting and demonstrating RAG implementation details

## Core User Stories

- As an instructor, I want to run ingestion and the app with simple commands so I can evaluate quickly.
- As a user, I want to ask about famous people and places and receive grounded answers.
- As a user, I want to inspect retrieved context to verify that answers come from data.
- As a student, I want the system to fail safely with `I don't know.` when evidence is missing.
- As a presenter, I want both Streamlit and CLI interfaces in case one UI has runtime issues.

## Functional Requirements

1. System must run fully on localhost.
2. System must ingest at least 20 people and 20 places, including required entities.
3. System must chunk documents with custom, explainable logic.
4. System must generate embeddings locally.
5. System must store vectors in a local vector database.
6. System must store documents/chunks metadata in local SQLite.
7. System must classify queries as person/place/both/unknown.
8. System must retrieve top-k relevant chunks with optional metadata filters.
9. System must generate grounded answers with local LLM.
10. System must expose Streamlit and CLI interfaces.

## Technical Requirements

- Language: Python
- Local model runtime: Ollama
- Embedding model: `nomic-embed-text`
- Generation model (default): `llama3.2:3b` (configurable)
- Vector DB: Chroma (persistent mode)
- Metadata store: SQLite (`sqlite3` standard library)
- HTTP + parsing: `requests`, `BeautifulSoup`
- No external LLM APIs

## Data Ingestion Requirements

- Fetch Wikipedia pages via MediaWiki API.
- Extract clean plain text.
- Remove or skip low-value sections when possible (e.g., references/external links).
- Continue ingestion even if one entity fails.
- Log clear per-entity progress and failures.
- Support optional clear/rebuild flow for idempotent homework usage.

## Chunking Requirements

- Use paragraph-first chunking strategy.
- Build chunks around 700-900 words (target ~800).
- Apply ~100-word overlap across adjacent chunks.
- Preserve chunk metadata (`entity_name`, `entity_type`, `wikipedia_url`, `chunk_index`, `text`).
- Handle large documents robustly.

## Embedding and Vector Storage Requirements

- Generate embeddings only through local Ollama endpoint.
- Use one persistent Chroma collection.
- Store chunk vectors with metadata:
  - `entity_name`
  - `entity_type`
  - `wikipedia_url`
  - `chunk_index`
  - `sqlite_chunk_id`
- Enable resetting vector store for clean re-indexing.

## Retrieval Requirements

- Route query using rule-based classifier.
- Apply metadata filters when query intent is person/place or specific entities.
- Retrieve top-k chunks from Chroma.
- Return chunks with text + source metadata for explainability.

## Answer Generation Requirements

- Use local Ollama generation endpoint (`/api/generate`).
- Prompt must instruct model to:
  - use only retrieved context
  - say `I don't know.` if answer is missing
  - avoid invented facts
  - compare entities only using retrieved context
- Provide concise but informative output.
- Fail gracefully when Ollama is unavailable.

## UI Requirements

### Streamlit (`app.py`)
- Chat-style interaction
- Sidebar settings (model info, top-k control, local-only reminder)
- Optional retrieved context display
- Clear chat history button

### CLI (`cli.py`)
- Interactive question loop
- Commands: `/exit`, `/clear`, `/context on`, `/context off`
- Optional context/source output

## Evaluation Criteria

- Instructor can run setup with README instructions only.
- Ingestion runs and builds local SQLite + Chroma index.
- A fast demo path is available via `quick_ingest.py` for classroom-time runs.
- Queries about required entities return relevant, grounded answers.
- Failure queries return `I don't know.` instead of fabricated content.
- Router correctly identifies person/place/both in typical cases.
- Demo script (`eval_examples.py`) produces readable outputs.

## Risks and Mitigations

- **Risk:** Ollama not running or model missing  
  **Mitigation:** clear error messages and setup commands in README.
- **Risk:** Wikipedia formatting variability  
  **Mitigation:** robust text cleaning and section filtering.
- **Risk:** Retrieval misses relevant chunk  
  **Mitigation:** overlap in chunking + adjustable top-k.
- **Risk:** Hallucinated answers  
  **Mitigation:** strict grounded prompt + fallback `I don't know.`.
- **Risk:** Demo-time UI issues  
  **Mitigation:** provide both Streamlit and CLI interfaces.

## Future Improvements

- Hybrid retrieval (dense + keyword/BM25)
- Reranking layer before generation
- Better entity linking and typo tolerance
- Automated benchmark scoring and report generation
- Richer source citations and confidence visualization
