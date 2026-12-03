import hashlib
import json
import logging
import re
import threading
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from typing import Any, Protocol

import faiss
import numpy as np
from pypdf import PdfReader
from rank_bm25 import BM25Plus

from src import settings

logger = logging.getLogger(__name__)


class EmbeddingModel(Protocol):
    def encode(self, texts: list[str], **kwargs: Any) -> Any: ...


class InputDocumentError(ValueError):
    """Raised when an uploaded document cannot be safely indexed."""


@dataclass
class SearchResult:
    chunk_id: str
    document_id: str
    filename: str
    page: int
    text: str
    score: float


class KnowledgeBase:
    """Incremental local PDF catalog backed by normalized FAISS and BM25."""

    def __init__(
        self,
        data_dir: Path = settings.DATA_DIR,
        index_dir: Path = settings.INDEX_DIR,
        embedding_model: EmbeddingModel | None = None,
        cross_encoder: Any | None = None,
    ) -> None:
        self.data_dir = Path(data_dir)
        self.index_dir = Path(index_dir)
        self.papers_dir = self.data_dir / "papers"
        self.catalog_path = self.data_dir / "documents.json"
        self.faiss_path = self.index_dir / "index.faiss"
        self.embedding_model = embedding_model
        self.cross_encoder = cross_encoder
        self._lock = threading.RLock()
        self.documents: dict[str, dict[str, Any]] = {}
        self.chunks: list[dict[str, Any]] = []
        self.index: Any | None = None
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.papers_dir.mkdir(parents=True, exist_ok=True)
        self.index_dir.mkdir(parents=True, exist_ok=True)
        self._load_catalog()
        if self.faiss_path.exists():
            loaded_index = faiss.read_index(str(self.faiss_path))
            if loaded_index.ntotal == len(self.chunks):
                self.index = loaded_index
            else:
                logger.warning("Ignoring mismatched vector index; rebuilding on demand")

    def _load_catalog(self) -> None:
        if not self.catalog_path.exists():
            return
        try:
            catalog = json.loads(self.catalog_path.read_text(encoding="utf-8"))
            self.documents = catalog.get("documents", {})
            self.chunks = catalog.get("chunks", [])
        except (OSError, json.JSONDecodeError) as error:
            raise RuntimeError(f"Unable to load document catalog: {error}") from error

    def _embedder(self) -> EmbeddingModel:
        if self.embedding_model is None:
            from sentence_transformers import SentenceTransformer

            self.embedding_model = SentenceTransformer(settings.EMBEDDING_MODEL)
        return self.embedding_model

    def _encode(self, texts: list[str]) -> np.ndarray:
        vectors = self._embedder().encode(
            texts,
            batch_size=32,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        result = np.asarray(vectors, dtype=np.float32)
        if result.ndim != 2 or not np.isfinite(result).all():
            raise RuntimeError("Embedding model returned invalid vectors")
        return result

    @staticmethod
    def _tokens(text: str) -> list[str]:
        return re.findall(r"\b[\w'-]+\b", text.lower())

    def _persist(self, documents: dict[str, dict[str, Any]], chunks: list[dict[str, Any]], index: Any) -> None:
        catalog_tmp = self.catalog_path.with_suffix(".json.tmp")
        index_tmp = self.faiss_path.with_suffix(".faiss.tmp")
        catalog_tmp.write_text(
            json.dumps({"documents": documents, "chunks": chunks}, ensure_ascii=False),
            encoding="utf-8",
        )
        faiss.write_index(index, str(index_tmp))
        index_tmp.replace(self.faiss_path)
        catalog_tmp.replace(self.catalog_path)
        self.documents = documents
        self.chunks = chunks
        self.index = index

    def add_pdf(
        self,
        filename: str,
        content: bytes,
        chunk_size: int = settings.CHUNK_SIZE,
        chunk_overlap: int = settings.CHUNK_OVERLAP,
    ) -> dict[str, Any]:
        if not filename.lower().endswith(".pdf"):
            raise InputDocumentError("Only PDF files are accepted")
        if len(content) > settings.MAX_UPLOAD_BYTES:
            raise InputDocumentError("PDF exceeds the configured upload size limit")
        if not content.startswith(b"%PDF-"):
            raise InputDocumentError("The uploaded file is not a valid PDF")
        if chunk_size <= 0 or chunk_overlap < 0 or chunk_overlap >= chunk_size:
            raise InputDocumentError("Invalid chunk size or overlap")

        document_id = hashlib.sha256(content).hexdigest()
        with self._lock:
            if document_id in self.documents:
                return {**self.documents[document_id], "duplicate": True}

            try:
                reader = PdfReader(BytesIO(content), strict=False)
                pages = [
                    (page_number, (page.extract_text() or "").strip())
                    for page_number, page in enumerate(reader.pages, start=1)
                ]
            except Exception as error:
                raise InputDocumentError("PDF could not be parsed") from error
            pages = [(page, text) for page, text in pages if text]
            if not pages:
                raise InputDocumentError("PDF contains no extractable text")

            from src.chunker import split_text

            new_chunks: list[dict[str, Any]] = []
            for page_number, text in pages:
                for page_chunk_index, chunk_text in enumerate(
                    split_text(text, chunk_size, chunk_overlap)
                ):
                    chunk_id = f"{document_id}:{page_number}:{page_chunk_index}"
                    new_chunks.append(
                        {
                            "chunk_id": chunk_id,
                            "document_id": document_id,
                            "filename": Path(filename).name,
                            "page": page_number,
                            "text": chunk_text,
                        }
                    )

            vectors = self._encode([chunk["text"] for chunk in new_chunks])
            if vectors.shape[0] != len(new_chunks):
                raise RuntimeError("Embedding count did not match chunk count")
            staged_index = (
                faiss.IndexFlatIP(vectors.shape[1])
                if self.index is None
                else faiss.deserialize_index(faiss.serialize_index(self.index))
            )
            if staged_index.d != vectors.shape[1]:
                raise RuntimeError("Embedding dimension does not match stored index")
            staged_index.add(vectors)

            record = {
                "document_id": document_id,
                "filename": Path(filename).name,
                "sha256": document_id,
                "page_count": len(reader.pages),
                "chunk_count": len(new_chunks),
                "status": "ready",
            }
            staged_documents = {**self.documents, document_id: record}
            staged_chunks = [*self.chunks, *new_chunks]
            pdf_path = self.papers_dir / f"{document_id}.pdf"
            pdf_path.write_bytes(content)
            try:
                self._persist(staged_documents, staged_chunks, staged_index)
            except Exception:
                pdf_path.unlink(missing_ok=True)
                raise
            return {**record, "duplicate": False}

    def list_documents(self) -> list[dict[str, Any]]:
        return list(self.documents.values())

    def get_document(self, document_id: str) -> dict[str, Any] | None:
        return self.documents.get(document_id)

    def delete_document(self, document_id: str) -> bool:
        with self._lock:
            if document_id not in self.documents:
                return False
            remaining_chunks = [
                chunk for chunk in self.chunks
                if chunk["document_id"] != document_id
            ]
            if remaining_chunks:
                vectors = self._encode([chunk["text"] for chunk in remaining_chunks])
                rebuilt_index = faiss.IndexFlatIP(vectors.shape[1])
                rebuilt_index.add(vectors)
            else:
                rebuilt_index = None
            remaining_documents = dict(self.documents)
            del remaining_documents[document_id]

            catalog_tmp = self.catalog_path.with_suffix(".json.tmp")
            catalog_tmp.write_text(
                json.dumps(
                    {"documents": remaining_documents, "chunks": remaining_chunks},
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            if rebuilt_index is None:
                if self.faiss_path.exists():
                    self.faiss_path.unlink()
            else:
                index_tmp = self.faiss_path.with_suffix(".faiss.tmp")
                faiss.write_index(rebuilt_index, str(index_tmp))
                index_tmp.replace(self.faiss_path)
            catalog_tmp.replace(self.catalog_path)
            self.documents = remaining_documents
            self.chunks = remaining_chunks
            self.index = rebuilt_index
            pdf_path = self.papers_dir / f"{document_id}.pdf"
            if pdf_path.exists():
                pdf_path.unlink()
            return True

    def _dense(self, query: str, candidates: int) -> list[SearchResult]:
        if not self.chunks:
            return []
        vectors = self._encode([query])
        if self.index is None:
            document_vectors = self._encode([chunk["text"] for chunk in self.chunks])
            self.index = faiss.IndexFlatIP(document_vectors.shape[1])
            self.index.add(document_vectors)
        scores, indexes = self.index.search(vectors, min(candidates, len(self.chunks)))
        return [
            SearchResult(
                chunk_id=self.chunks[index]["chunk_id"],
                document_id=self.chunks[index]["document_id"],
                filename=self.chunks[index]["filename"],
                page=self.chunks[index]["page"],
                text=self.chunks[index]["text"],
                score=float(score),
            )
            for score, index in zip(scores[0], indexes[0])
            if index >= 0
        ]

    def _sparse(self, query: str, candidates: int) -> list[SearchResult]:
        if not self.chunks:
            return []
        tokenized = [self._tokens(chunk["text"]) for chunk in self.chunks]
        if not any(tokenized):
            return []
        bm25 = BM25Plus(tokenized)
        scores = bm25.get_scores(self._tokens(query))
        ranked_indexes = np.argsort(scores)[::-1][:candidates]
        return [
            SearchResult(
                chunk_id=self.chunks[index]["chunk_id"],
                document_id=self.chunks[index]["document_id"],
                filename=self.chunks[index]["filename"],
                page=self.chunks[index]["page"],
                text=self.chunks[index]["text"],
                score=float(scores[index]),
            )
            for index in ranked_indexes
            if scores[index] > 0
        ]

    def search(
        self,
        query: str,
        strategy: str = "hybrid",
        top_k: int = settings.RETRIEVAL_TOP_K,
        candidates: int = settings.RETRIEVAL_CANDIDATES,
    ) -> list[SearchResult]:
        if not query.strip():
            return []
        if strategy not in {"dense", "bm25", "hybrid", "hybrid_rerank"}:
            raise ValueError(f"Unknown retrieval strategy: {strategy}")
        with self._lock:
            dense = self._dense(query, candidates) if strategy != "bm25" else []
            sparse = self._sparse(query, candidates) if strategy != "dense" else []

            if strategy == "dense":
                ranked = dense
            elif strategy == "bm25":
                ranked = sparse
            else:
                fused: dict[str, tuple[SearchResult, float]] = {}
                for result_set in (dense, sparse):
                    for rank, result in enumerate(result_set, start=1):
                        previous = fused.get(result.chunk_id)
                        fused[result.chunk_id] = (
                            result,
                            (previous[1] if previous else 0.0) + 1 / (60 + rank),
                        )
                ranked = [
                    result
                    for result, _ in sorted(
                        fused.values(), key=lambda item: item[1], reverse=True
                    )
                ]
                for result, score in fused.values():
                    result.score = score

            if strategy == "hybrid_rerank" and ranked:
                reranker = self.cross_encoder
                if reranker is None:
                    from sentence_transformers import CrossEncoder

                    reranker = CrossEncoder(settings.CROSS_ENCODER_MODEL)
                    self.cross_encoder = reranker
                scores = reranker.predict([(query, result.text) for result in ranked])
                for result, score in zip(ranked, scores):
                    result.score = float(score)
                ranked.sort(key=lambda result: result.score, reverse=True)
            return ranked[: max(1, top_k)]
