# Recommendations for Production Evolution

## 1. Current Local Architecture Summary

The homework version is intentionally local and simple:

- Wikipedia ingestion through MediaWiki API
- Paragraph-first chunking with overlap
- Local SQLite for documents/chunks metadata
- Local Chroma collection for vector retrieval
- Local Ollama for embeddings (`nomic-embed-text`) and generation (`llama3.2:3b`)
- Rule-based router (`person`, `place`, `both`, `unknown`)
- Streamlit and CLI interfaces

This design is appropriate for homework demonstration because it is transparent, reproducible, and easy to explain.

## 2. Production Deployment Options

For production, deployment should move from local scripts to managed runtime options:

- Containerized services with Docker (API service, retriever service, background ingestion worker)
- Single VM deployment for small teams
- Kubernetes-based deployment for high availability and scaling
- Internal private cloud deployment for data governance requirements

Recommendation: start with Docker Compose for a practical intermediate step.

## 3. Model Serving Recommendations

Current local Ollama setup is useful for development but limited for concurrent users.

Production suggestions:

- Dedicated model serving infrastructure with autoscaling
- Versioned model endpoints (embedding model and generation model separated)
- GPU-aware scheduling if latency requirements are strict
- Fallback model strategy for outages
- Request queueing and timeout controls

## 4. Embedding and Vector Database Recommendations

Current single local Chroma store is good for homework scale.  
For production:

- Use a larger vector database deployment (managed or self-hosted cluster)
- Add index tuning and partitioning by domain/entity type
- Keep metadata filters (entity type, source, time) for retrieval precision
- Add backup and disaster recovery strategy
- Add periodic vector reindexing workflows

## 5. Data Pipeline Improvements

Current ingestion is manual (`python ingest.py`).  
Production should include:

- Scheduled ingestion jobs (daily/weekly)
- Incremental updates instead of full rebuilds
- Retry queues for failed pages
- Data validation checks (empty pages, malformed chunks, duplicates)
- Versioned snapshots for rollback

## 6. Monitoring and Logging

Homework logs are console-based.  
Production should add observability:

- Structured logging (request IDs, latency, model used, retrieval count)
- Centralized log collection and retention
- Metrics dashboards (QPS, response time, error rates, fallback rate)
- Alerts for ingestion failures, model outages, and elevated latency

## 7. Evaluation and Quality Control

Current evaluation is a small example query set.  
Production evaluation should include:

- Gold question-answer benchmark sets
- Retrieval metrics (recall@k, hit rate)
- Answer quality review workflow
- Hallucination/factuality checks
- Regression tests for model or pipeline changes

## 8. Security and Privacy Considerations

Even when using public Wikipedia data, production service still needs controls:

- Authentication and authorization for app/API access
- Rate limiting and abuse prevention
- Secret management for infrastructure credentials
- Audit logging for operational actions
- Network isolation and TLS in deployed environments

## 9. Scalability Considerations

Key scaling dimensions:

- Concurrent query volume
- Vector index size growth
- Model inference latency under load
- Background ingestion throughput

Practical scaling path:
1. split app and ingestion workers  
2. add queue-based ingestion  
3. scale retriever and model serving independently

## 10. Cost and Tradeoff Analysis

- **Local/simple approach (homework):** very low cost, high readability, limited throughput
- **Managed production stack:** better reliability and scaling, higher infrastructure/operations cost
- **Larger models:** better answer quality, higher latency and hardware cost
- **Frequent ingestion:** fresher data, higher compute/storage cost

The right balance depends on traffic, SLA targets, and quality requirements.

## 11. Recommended Next Steps

1. Containerize current services with Docker.
2. Add an API layer (FastAPI) between UI and pipeline.
3. Move ingestion to scheduled jobs.
4. Introduce authentication for app access.
5. Add observability (metrics + structured logging + alerts).
6. Build a stronger evaluation framework with benchmark datasets.
7. Plan migration path from local Chroma to larger vector database deployment.

## Final Note

The current homework implementation is intentionally local and lightweight for clarity and grading.  
A production version should prioritize reliability, observability, security, and scaling while preserving the same grounded RAG principles.
