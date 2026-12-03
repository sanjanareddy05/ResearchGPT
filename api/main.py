import asyncio
import json
import logging
import time
import uuid
from collections import defaultdict, deque
from typing import Any, Literal

from fastapi import BackgroundTasks, Depends, FastAPI, File, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

from src import settings
from src.knowledge_base import InputDocumentError, KnowledgeBase
from src.llm import ProviderError, build_grounded_prompt, get_router

logger = logging.getLogger("researchgpt.api")

app = FastAPI(title="ResearchGPT API", version="2.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.CORS_ORIGINS,
    allow_credentials=False,
    allow_methods=["GET", "POST", "DELETE"],
    allow_headers=["*"],
)

_knowledge_base: KnowledgeBase | None = None
_jobs: dict[str, dict[str, Any]] = {}
_rate_history: dict[str, deque[float]] = defaultdict(deque)
_request_count = 0
_latencies: deque[float] = deque(maxlen=500)


class ChatMessage(BaseModel):
    role: str = Field(pattern="^(user|assistant)$")
    content: str = Field(min_length=1, max_length=12000)


class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=12000)
    history: list[ChatMessage] = Field(default_factory=list, max_length=20)
    provider: Literal["ollama", "groq", "anthropic"] | None = None
    retrieval_strategy: str = Field(
        default="hybrid",
        pattern="^(dense|bm25|hybrid|hybrid_rerank)$",
    )
    top_k: int = Field(default=settings.RETRIEVAL_TOP_K, ge=1, le=20)


def get_knowledge_base() -> KnowledgeBase:
    global _knowledge_base
    if _knowledge_base is None:
        _knowledge_base = KnowledgeBase()
    return _knowledge_base


@app.middleware("http")
async def request_context(request: Request, call_next: Any) -> Any:
    global _request_count
    request_id = request.headers.get("x-request-id") or str(uuid.uuid4())
    request.state.request_id = request_id
    client_ip = request.client.host if request.client else "unknown"
    now = time.monotonic()
    history = _rate_history[client_ip]
    while history and now - history[0] > 60:
        history.popleft()
    if len(history) >= 60:
        return _json_error(429, "Rate limit exceeded", request_id)
    history.append(now)
    started = time.perf_counter()
    try:
        response = await call_next(request)
    except Exception:
        logger.exception("Unhandled API error request_id=%s", request_id)
        return _json_error(500, "Internal server error", request_id)
    elapsed = time.perf_counter() - started
    _request_count += 1
    _latencies.append(elapsed)
    response.headers["X-Request-ID"] = request_id
    return response


def _json_error(status_code: int, detail: str, request_id: str) -> Any:
    from fastapi.responses import JSONResponse

    return JSONResponse(
        status_code=status_code,
        content={"detail": detail, "request_id": request_id},
        headers={"X-Request-ID": request_id},
    )


@app.exception_handler(InputDocumentError)
async def invalid_document_handler(request: Request, error: InputDocumentError) -> Any:
    return _json_error(400, str(error), request.state.request_id)


@app.exception_handler(ProviderError)
async def provider_error_handler(request: Request, error: ProviderError) -> Any:
    logger.error(
        "LLM request failed provider=%s request_id=%s",
        error.provider,
        request.state.request_id,
    )
    return _json_error(503, "No configured language model provider is available", request.state.request_id)


async def _index_upload(
    job_id: str,
    filename: str,
    content: bytes,
    knowledge_base: KnowledgeBase,
) -> None:
    _jobs[job_id]["status"] = "processing"
    try:
        result = await run_in_threadpool(
            knowledge_base.add_pdf, filename, content
        )
        _jobs[job_id].update(status="completed", document=result)
    except InputDocumentError as error:
        _jobs[job_id].update(status="failed", error=str(error))
    except Exception:
        logger.exception("Document indexing failed job_id=%s", job_id)
        _jobs[job_id].update(status="failed", error="Document processing failed")


@app.post("/api/v1/documents/upload", status_code=202)
async def upload_documents(
    background_tasks: BackgroundTasks,
    files: list[UploadFile] = File(...),
    knowledge_base: KnowledgeBase = Depends(get_knowledge_base),
) -> dict[str, Any]:
    if not files:
        raise HTTPException(status_code=400, detail="At least one PDF is required")
    submitted = []
    for uploaded in files:
        if not uploaded.filename or not uploaded.filename.lower().endswith(".pdf"):
            raise HTTPException(status_code=400, detail="Only PDF files are accepted")
        content = await uploaded.read(settings.MAX_UPLOAD_BYTES + 1)
        if len(content) > settings.MAX_UPLOAD_BYTES:
            raise HTTPException(status_code=413, detail="PDF exceeds upload size limit")
        job_id = str(uuid.uuid4())
        _jobs[job_id] = {"job_id": job_id, "status": "queued"}
        background_tasks.add_task(
            _index_upload, job_id, uploaded.filename, content, knowledge_base
        )
        submitted.append({"job_id": job_id, "filename": uploaded.filename})
    return {"jobs": submitted}


@app.get("/api/v1/documents")
async def list_documents(
    knowledge_base: KnowledgeBase = Depends(get_knowledge_base),
) -> dict[str, Any]:
    return {"documents": knowledge_base.list_documents()}


@app.get("/api/v1/documents/{document_id}")
async def get_document(
    document_id: str,
    knowledge_base: KnowledgeBase = Depends(get_knowledge_base),
) -> dict[str, Any]:
    document = knowledge_base.get_document(document_id)
    if document is None:
        raise HTTPException(status_code=404, detail="Document not found")
    return document


@app.delete("/api/v1/documents/{document_id}", status_code=204)
async def delete_document(
    document_id: str,
    knowledge_base: KnowledgeBase = Depends(get_knowledge_base),
) -> None:
    if not await run_in_threadpool(knowledge_base.delete_document, document_id):
        raise HTTPException(status_code=404, detail="Document not found")


@app.get("/api/v1/jobs/{job_id}")
async def get_job(job_id: str) -> dict[str, Any]:
    job = _jobs.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found")
    return job


async def _prepare_answer(
    payload: ChatRequest, knowledge_base: KnowledgeBase
) -> tuple[list[Any], str, float, str]:
    started = time.perf_counter()
    query = payload.question
    history = "\n".join(
        f"{message.role}: {message.content}" for message in payload.history[-8:]
    )
    if history:
        rewritten = await get_router().generate(
            "Rewrite the latest user question as a concise standalone search query. "
            "Preserve its meaning and return only the rewritten query.",
            f"Conversation:\n{history}\n\nLatest question: {payload.question}",
            payload.provider,
        )
        query = rewritten.text.strip() or payload.question
    results = await run_in_threadpool(
        knowledge_base.search,
        query,
        payload.retrieval_strategy,
        payload.top_k,
    )
    return results, history, time.perf_counter() - started, query


async def _answer(payload: ChatRequest, knowledge_base: KnowledgeBase) -> dict[str, Any]:
    results, history, retrieval_latency, _ = await _prepare_answer(
        payload, knowledge_base
    )
    if not results:
        answer = "The uploaded documents do not contain sufficient evidence to answer this question."
        return {
            "answer": answer,
            "sources": [],
            "provider": None,
            "model": None,
            "retrieval_latency_seconds": retrieval_latency,
            "generation_latency_seconds": 0.0,
        }
    context = "\n\n".join(
        f"[{result.filename}, page {result.page}]\n{result.text}"
        for result in results
    )
    system, prompt = build_grounded_prompt(context, payload.question, history)
    response = await get_router().generate(system, prompt, payload.provider)
    return {
        "answer": response.text,
        "sources": [
            {
                "document_id": result.document_id,
                "filename": result.filename,
                "page": result.page,
                "chunk_id": result.chunk_id,
                "excerpt": result.text,
                "score": result.score,
            }
            for result in results
        ],
        "provider": response.provider,
        "model": response.model,
        "retrieval_latency_seconds": retrieval_latency,
        "generation_latency_seconds": response.latency_seconds,
        "input_tokens": response.input_tokens,
        "output_tokens": response.output_tokens,
    }


@app.post("/api/v1/chat")
async def chat(
    payload: ChatRequest,
    knowledge_base: KnowledgeBase = Depends(get_knowledge_base),
) -> dict[str, Any]:
    return await _answer(payload, knowledge_base)


@app.post("/api/v1/chat/stream")
async def chat_stream(
    payload: ChatRequest,
    knowledge_base: KnowledgeBase = Depends(get_knowledge_base),
) -> StreamingResponse:
    async def events() -> Any:
        try:
            results, history, retrieval_latency, _ = await _prepare_answer(
                payload, knowledge_base
            )
            if not results:
                result = {
                    "answer": "The uploaded documents do not contain sufficient evidence to answer this question.",
                    "sources": [],
                    "provider": None,
                    "model": None,
                    "retrieval_latency_seconds": retrieval_latency,
                    "generation_latency_seconds": 0.0,
                }
                yield f"event: result\ndata: {json.dumps(result)}\n\n"
                return
            context = "\n\n".join(
                f"[{result.filename}, page {result.page}]\n{result.text}"
                for result in results
            )
            system, prompt = build_grounded_prompt(
                context, payload.question, history
            )
            output = []
            started = time.perf_counter()
            actual_provider = payload.provider or settings.LLM_PROVIDER
            actual_model = None
            async for token, actual_provider, actual_model in get_router().stream_with_metadata(
                system, prompt, payload.provider
            ):
                output.append(token)
                yield f"event: token\ndata: {json.dumps({'token': token})}\n\n"
            result = {
                "answer": "".join(output),
                "sources": [
                    {
                        "document_id": source.document_id,
                        "filename": source.filename,
                        "page": source.page,
                        "chunk_id": source.chunk_id,
                        "excerpt": source.text,
                        "score": source.score,
                    }
                    for source in results
                ],
                "retrieval_latency_seconds": retrieval_latency,
                "generation_latency_seconds": time.perf_counter() - started,
                "provider": actual_provider,
                "model": actual_model,
            }
            yield f"event: result\ndata: {json.dumps(result)}\n\n"
        except ProviderError:
            yield 'event: error\ndata: {"detail":"Language model unavailable"}\n\n'
        except Exception:
            logger.exception(
                "Streaming chat failed request_id=%s",
                getattr(payload, "request_id", "unknown"),
            )
            yield 'event: error\ndata: {"detail":"Chat request failed"}\n\n'

    return StreamingResponse(
        events(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.get("/api/v1/models")
async def list_models() -> dict[str, Any]:
    return {"models": await get_router().models()}


@app.get("/api/v1/health")
async def health(
    knowledge_base: KnowledgeBase = Depends(get_knowledge_base),
) -> dict[str, Any]:
    return {
        "status": "ok",
        "documents": len(knowledge_base.documents),
        "chunks": len(knowledge_base.chunks),
    }


@app.get("/api/v1/metrics")
async def metrics() -> dict[str, Any]:
    latencies = list(_latencies)
    return {
        "request_count": _request_count,
        "latency_seconds_mean": (
            sum(latencies) / len(latencies) if latencies else 0.0
        ),
        "active_jobs": sum(job["status"] in {"queued", "processing"} for job in _jobs.values()),
    }
