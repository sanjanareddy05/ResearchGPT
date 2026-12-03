# ResearchGPT

ResearchGPT is a local-first research-paper assistant. It indexes PDF page text into a persistent FAISS vector index and a BM25 keyword retriever, combines results with Reciprocal Rank Fusion (RRF), and answers with citations to retrieved filename/page excerpts.

The current implementation is a single-user development platform. It does **not** yet include PostgreSQL, Redis, distributed jobs, authentication, or a large representative benchmark; these are documented limitations, not implied production features.

## Implementation scope

| Available in this checkout | Not implemented yet |
|---|---|
| Streamlit + FastAPI, local JSON/FAISS persistence, PDF ingestion and deletion | PostgreSQL, Redis, Alembic migrations, durable/distributed job queues |
| Dense, BM25, RRF, optional cross-encoder retrieval | Query/retrieval caching and calibrated relevance thresholds |
| Ollama, Groq, and Anthropic provider adapters | Authentication, tenant isolation, persistent chat history |
| Four-question retrieval evaluation with CSV/JSON reports | Answer-quality/faithfulness judge, citation-entailment validation, large representative benchmark |

## Features

- Streamlit UI backed by a FastAPI service.
- Multiple PDF uploads, file-size/type checks, SHA-256 duplicate detection, background indexing jobs, document listing/deletion.
- Page-aware recursive chunking with configurable size and overlap.
- Incremental normalized FAISS inner-product vectors; new uploads append vectors rather than rebuilding the whole index.
- BM25 keyword retrieval, dense-only and hybrid modes, RRF, and optional Sentence Transformers cross-encoder reranking.
- Configurable Ollama, Groq, or Anthropic model selection, streaming, request timeouts, retry/backoff, fallback providers, and latency/token usage fields.
- Prompt instructions treat retrieved excerpts as untrusted data and require evidence-grounded answers and page citations.
- API request validation, request IDs, CORS configuration, in-process rate limiting, and safe client-facing errors.

## Architecture

```mermaid
flowchart LR
    U[Streamlit UI] -->|HTTP / SSE| API[FastAPI]
    API --> ING[PDF validation and chunking]
    ING --> CAT[(JSON document catalog)]
    ING --> VEC[(FAISS normalized vectors)]
    API --> RET[Dense + BM25 retrieval]
    RET --> RRF[Reciprocal Rank Fusion]
    RRF --> CE[Optional cross-encoder]
    CE --> PROMPT[Grounded prompt]
    PROMPT --> ROUTER[LLM provider router]
    ROUTER --> O[Ollama]
    ROUTER --> G[Groq]
    ROUTER --> A[Anthropic]
```

### Ingestion flow

1. `POST /api/v1/documents/upload` validates the extension and byte limit and schedules one background job per file.
2. `src/knowledge_base.py` hashes the bytes, rejects duplicates, extracts pages with pypdf, and recursively chunks each page.
3. Sentence Transformer vectors are normalized and appended to a FAISS `IndexFlatIP` index. Document/chunk metadata is persisted in `data/documents.json`; PDFs are stored under a SHA-256-derived filename.
4. Deletion removes the document's chunks and rebuilds the remaining FAISS vectors to keep metadata and vectors aligned.

### Retrieval and generation flow

- `dense` uses normalized Sentence Transformer vectors and FAISS inner product (cosine similarity).
- `bm25` uses BM25Plus token ranking; `hybrid` fuses the two rankings with `1 / (60 + rank)`.
- `hybrid_rerank` reranks fused candidates with the configured pretrained cross-encoder.
- Retrieved chunks include `document_id`, `filename`, `page`, `chunk_id`, text, and retrieval score. The prompt directs the model to treat text as untrusted and cite only the supplied filename/page labels.
- Follow-up turns may supply conversation history; the service asks the selected LLM to rewrite the latest question into a standalone retrieval query.

## Requirements and local setup

Python 3.12 is the tested runtime for this checkout. CPU-only Sentence Transformers inference is supported; first use may download the embedding/reranker model weights.

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
if (!(Test-Path .env)) { Copy-Item .env.example .env }
```

For a free local model, install and start [Ollama](https://ollama.com). Pull the configured model (the example uses `llama3.2`):

```powershell
ollama pull llama3.2
python build_index.py
uvicorn api.main:app --reload
```

In another terminal:

```powershell
# Run from the repository root
.\venv\Scripts\Activate.ps1
streamlit run app.py
```

Open `http://localhost:8501`. The Streamlit app expects the API at `http://localhost:8000`; set `RESEARCHGPT_API_URL` to override it. Run `python build_index.py` once to index the PDFs already in `data/papers`; PDFs uploaded later are indexed incrementally.

If you already have the `llama3.2:1b` model installed, set `OLLAMA_MODEL=llama3.2:1b` in `.env` instead of pulling another model.

### Provider configuration

Create `.env` from `.env.example` only if you do not already have a `.env`; keep any existing provider keys. `LLM_PROVIDER=ollama` is the default and does not require paid API credentials. Set `GROQ_API_KEY` or `ANTHROPIC_API_KEY` only when using those services. The model identifiers, timeout, retry count, and ordered fallback list are environment-configurable:

```dotenv
LLM_PROVIDER=ollama
LLM_FALLBACK_PROVIDERS=groq,anthropic
OLLAMA_MODEL=llama3.2
GROQ_API_KEY=
ANTHROPIC_API_KEY=
```

`LLM_FALLBACK_PROVIDERS` is optional and is tried in order after the selected provider. Do not commit `.env`.

### Index configuration

`EMBEDDING_MODEL`, `CROSS_ENCODER_MODEL`, `CHUNK_SIZE`, `CHUNK_OVERLAP`, `MAX_UPLOAD_BYTES`, `RETRIEVAL_TOP_K`, `RETRIEVAL_CANDIDATES`, `RESEARCHGPT_DATA_DIR`, and `RESEARCHGPT_INDEX_DIR` configure the local pipeline. API CORS origins are set with comma-separated `CORS_ORIGINS`.

## Docker

```powershell
if (!(Test-Path .env)) { Copy-Item .env.example .env }
docker compose up --build
```

Open the UI at `http://localhost:8501` and API docs at `http://localhost:8000/docs`. To run Ollama as an optional container, use `docker compose --profile ollama up --build`, then run `docker compose exec ollama ollama pull llama3.2`. The compose stack persists document and FAISS files in named volumes.

The Docker configuration is a local demonstration setup, not a production deployment. It does not configure PostgreSQL or Redis because the application does not currently use either service.

## API

Interactive OpenAPI documentation is available at `/docs`.

| Method | Path | Purpose |
|---|---|---|
| POST | `/api/v1/documents/upload` | Upload one or multiple PDFs; returns background job IDs |
| GET | `/api/v1/documents` | List indexed documents |
| GET | `/api/v1/documents/{document_id}` | Get document metadata |
| DELETE | `/api/v1/documents/{document_id}` | Delete document and synchronize the index |
| GET | `/api/v1/jobs/{job_id}` | Check background processing status |
| POST | `/api/v1/chat` | Grounded answer with source excerpts |
| POST | `/api/v1/chat/stream` | SSE stream of response tokens and final sources |
| GET | `/api/v1/models` | Configured provider and availability |
| GET | `/api/v1/health` | Local service/index health |
| GET | `/api/v1/metrics` | Process-local request/latency/job counters |

Example:

```powershell
$body = '{"question":"What is the paper''s main contribution?","retrieval_strategy":"hybrid"}'
Invoke-RestMethod -Uri http://localhost:8000/api/v1/chat `
  -Method Post -ContentType 'application/json' -Body $body
```

For uploads, use the UI or send multipart `files` fields to `/api/v1/documents/upload`. Chat responses contain `answer`, `sources` (including page and excerpt), provider/model, and measured retrieval/generation latency.

## Evaluation and measured results

The labeled set contains four manually checked questions over the two checked-in PDFs (51 indexed chunks). `python -m scripts.evaluate --top-k 5` evaluates BM25, FAISS dense, hybrid RRF, and hybrid plus cross-encoder, and writes per-question CSV and summary JSON reports. The Streamlit sidebar shows the summary when the report exists.

Measured on this Windows/Python 3.12.4 CPU environment with Sentence Transformers 5.5.1, the configured MiniLM embedding and cross-encoder models, 20 initial candidates, and top-5 metrics:

| Strategy | Precision@5 | Recall@5 | Hit rate@5 | MRR | nDCG@5 | Mean retrieval latency |
|---|---:|---:|---:|---:|---:|---:|
| BM25 | 0.20 | 0.75 | 0.75 | 0.50 | 0.564 | 0.013 s |
| FAISS dense | 0.25 | 1.00 | 1.00 | 1.00 | 1.000 | 0.019 s |
| BM25 + FAISS (RRF) | 0.20 | 0.75 | 0.75 | 0.75 | 0.750 | 0.021 s |
| Hybrid + cross-encoder | 0.20 | 0.875 | 1.00 | 0.833 | 0.778 | 1.374 s |

These are actual retrieval results, not generated-answer or LLM-judge scores. The measured report separates model-load warm-up from per-question latency: embedding warm-up was 11.90 s and cross-encoder warm-up was 1.63 s in the recorded run. Labels are exact relevant chunk IDs, not graded judgments. With only four questions from two papers, the values are a smoke-test benchmark and must not be generalized to other corpora. Answer correctness, faithfulness, citation accuracy, and end-to-end LLM latency were not measured.

The reproducibility details, source-document hashes, per-question values, and limitations are in [reports/retrieval-summary.json](./reports/retrieval-summary.json) and [reports/retrieval-results.csv](./reports/retrieval-results.csv). The labeled examples are in [evaluation/datasets/questions.json](./evaluation/datasets/questions.json).

## Tests

```powershell
python -m pytest -q
```

Tests cover PDF validation and duplicate IDs, sparse/dense retrieval and metadata, index deletion synchronization, provider fallback behavior, and API health/chat/missing-document behavior. They make no external model/API calls.

## Security and operational limitations

- The service is single-user and has no authentication or tenant isolation. Do not expose it directly to the public internet.
- The rate limiter and job status store are in-memory and reset on process restart; rate limits are per-process, not distributed.
- Document metadata is stored as local JSON rather than PostgreSQL. There is no Redis cache/queue or Alembic migration.
- CPU-heavy embedding/reranking is moved off the API event loop for uploads and search, but model loading/large CPU workloads can still be slow.
- Prompt-injection instructions reduce risk but are not a formal isolation boundary. Do not allow document content to trigger tools or privileged actions.
- Relevance threshold calibration, context-window/token budgeting, document-level authorization, durable chat history, and citation entailment checking are not implemented.
- Answer quality has not been benchmarked; retrieval results are limited to the four-question smoke test above. Reranking may download model weights on first use.
- Streaming provider fallback is available only before any response token has been emitted; switching models after partial output would corrupt the answer.
