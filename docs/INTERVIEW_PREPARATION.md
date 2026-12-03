# ResearchGPT: interview preparation

These notes describe the checked-in implementation, not aspirational features.

## Why RAG instead of fine-tuning?

ResearchGPT grounds responses in user-provided paper excerpts, so the answer can include source filename and page citations. Updating the corpus means indexing new PDFs rather than retraining model weights. The grounded prompt and source results are assembled in `src/llm.py` and `api/main.py`.

## Why FAISS and BM25?

FAISS provides fast vector nearest-neighbor retrieval over normalized Sentence Transformer embeddings. BM25 provides lexical matching for exact terms and acronyms. `src/knowledge_base.py` exposes dense-only, BM25-only, hybrid, and hybrid-plus-reranking modes.

## How does Reciprocal Rank Fusion work?

For each ranking, a chunk receives `1 / (k + rank)`; this project uses `k=60`. The `hybrid` strategy sums the score for matching chunk IDs across FAISS and BM25 and sorts by the combined score. The method is rank-based, so it avoids trying to calibrate FAISS similarities against BM25 scores.

## Why use a cross-encoder?

A bi-encoder retrieves candidates efficiently but encodes query and passage independently. A cross-encoder jointly scores each query/passage pair, which can improve ordering at higher inference cost. `hybrid_rerank` uses a configurable Sentence Transformers model over the fused candidate set. It is optional and has not been quality-benchmarked here.

## How are embeddings generated?

`KnowledgeBase._encode` uses the configured Sentence Transformers model, requests normalized NumPy vectors, and adds them to `faiss.IndexFlatIP`. Normalized inner product is cosine similarity. Uploads append vectors; document deletion rebuilds the remaining index because this flat-index workflow does not maintain a separate transactional vector store.

## How are Claude, Groq, and Ollama integrated?

`src/llm.py` uses one provider interface and HTTP request/stream parsing for the Anthropic Messages API, Groq's OpenAI-compatible chat-completions API, and Ollama's `/api/chat` endpoint. Model IDs and credentials are loaded through `src/settings.py` from environment variables / `.env`; there are no keys in source. Ollama is the credential-free local default.

## How does model fallback work?

`LLMRouter` tries the configured primary provider and then `LLM_FALLBACK_PROVIDERS` in order. Non-streaming calls retry transient transport, timeout, 429, and server failures with exponential backoff. Streaming retries before output begins; after a token is emitted, it fails rather than mixing partial answers from different models.

## How does Redis caching improve performance?

Redis is **not implemented**. This checkout keeps the JSON catalog and FAISS index on disk and does not cache query embeddings or retrieval results. Redis caching with model/config/document-version-aware keys is a future extension, not a current performance claim.

## How does asynchronous document ingestion work?

`POST /api/v1/documents/upload` returns job IDs, then FastAPI background tasks process each upload. The route offloads synchronous PDF parsing, embedding, and FAISS work with Starlette's threadpool helper. `GET /api/v1/jobs/{job_id}` reports queued, processing, completed, or failed state. The job store is in-memory and not durable.

## How is retrieval quality measured?

`scripts/evaluate.py` runs four strategies against four manually labeled questions from the two included papers. It calculates Precision@K, Recall@K, Hit Rate@K, MRR, nDCG, and retrieval latency, then writes per-query CSV and summary JSON reports. The measured result is a smoke test only: four questions are too few to generalize, and answer correctness, faithfulness, citation accuracy, and end-to-end generation latency are not measured. The report preserves the dataset hash and the CPU/model/warm-up conditions.

## How are hallucinations and prompt injection mitigated?

The prompt asks the model to answer from supplied excerpts, treat excerpts as untrusted, ignore embedded instructions, and cite only supplied filename/page labels. When retrieval returns no results, the API explicitly says there is insufficient evidence. These are defense-in-depth prompt and retrieval behaviors; they cannot guarantee factuality or neutralize every injection.

## What are the scalability bottlenecks?

The local JSON catalog is rewritten on updates; BM25 scores are constructed from all chunks for each query; flat FAISS search is exact; reranking evaluates a candidate batch on CPU; uploads and job state live in one process. Multi-user service needs authorization, durable database transactions, a distributed queue/cache, deployment-level observability, and a scalable vector/index strategy.

## What engineering trade-offs were made?

- Local JSON plus FAISS keeps setup credential-free and simple, at the cost of multi-process safety and relational querying.
- Exact flat FAISS favors simplicity for a small research corpus; approximate indexes are not needed until corpus size warrants them.
- Background tasks make upload processing non-blocking for the request, but the queue is neither durable nor distributed.
- Hybrid retrieval and optional reranking are configurable, but relevance thresholds and benchmark-calibrated defaults remain future work.

## Source map

- API and request/response flow: `api/main.py`
- Provider interface, retries, streaming, prompts: `src/llm.py`
- Environment configuration: `src/settings.py`
- PDF ingestion, persistence, dense/sparse retrieval, RRF, reranking: `src/knowledge_base.py`
- Recursive chunk splitting: `src/chunker.py`
- Streamlit API client: `app.py`
- Local index build: `build_index.py`
