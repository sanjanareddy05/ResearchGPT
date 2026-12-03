import hashlib
import io
from pathlib import Path

import numpy as np
import pytest

import src.knowledge_base as knowledge_base_module
from src.knowledge_base import InputDocumentError, KnowledgeBase


class FakePage:
    def __init__(self, text: str) -> None:
        self.text = text

    def extract_text(self) -> str:
        return self.text


class FakeReader:
    texts: dict[bytes, str] = {}

    def __init__(self, stream: io.BytesIO, strict: bool = False) -> None:
        self.pages = [FakePage(self.texts[stream.getvalue()])]


class FakeEmbeddings:
    vocabulary = {"alpha": 0, "beta": 1, "gamma": 2, "delta": 3, "epsilon": 4}

    def encode(self, texts: list[str], **kwargs: object) -> np.ndarray:
        rows = []
        for text in texts:
            row = np.zeros(len(self.vocabulary), dtype=np.float32)
            for token in text.lower().split():
                if token in self.vocabulary:
                    row[self.vocabulary[token]] += 1
            norm = np.linalg.norm(row)
            rows.append(row / norm if norm else row)
        return np.asarray(rows, dtype=np.float32)


@pytest.fixture
def kb(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> KnowledgeBase:
    FakeReader.texts = {
        b"%PDF-1.4 first": "alpha beta gamma",
        b"%PDF-1.4 second": "delta epsilon beta",
    }
    monkeypatch.setattr(knowledge_base_module, "PdfReader", FakeReader)
    return KnowledgeBase(
        data_dir=tmp_path / "data",
        index_dir=tmp_path / "index",
        embedding_model=FakeEmbeddings(),
    )


def test_add_pdf_persists_metadata_and_detects_duplicate(kb: KnowledgeBase) -> None:
    content = b"%PDF-1.4 first"
    first = kb.add_pdf("research.pdf", content, chunk_size=40, chunk_overlap=5)
    duplicate = kb.add_pdf("renamed.pdf", content, chunk_size=40, chunk_overlap=5)

    assert first["document_id"] == hashlib.sha256(content).hexdigest()
    assert first["duplicate"] is False
    assert duplicate["duplicate"] is True
    assert len(kb.list_documents()) == 1
    assert kb.list_documents()[0]["filename"] == "research.pdf"
    assert kb.index.ntotal == 1


def test_pdf_validation_rejects_non_pdf_and_empty_text(kb: KnowledgeBase) -> None:
    with pytest.raises(InputDocumentError, match="Only PDF"):
        kb.add_pdf("notes.txt", b"not a pdf")

    FakeReader.texts[b"%PDF-1.4 empty"] = ""
    with pytest.raises(InputDocumentError, match="no extractable text"):
        kb.add_pdf("empty.pdf", b"%PDF-1.4 empty")


def test_faiss_and_catalog_load_after_restart(kb: KnowledgeBase) -> None:
    kb.add_pdf("first.pdf", b"%PDF-1.4 first", chunk_size=40, chunk_overlap=5)

    restarted = KnowledgeBase(
        data_dir=kb.data_dir,
        index_dir=kb.index_dir,
        embedding_model=FakeEmbeddings(),
    )

    assert restarted.index.ntotal == 1
    assert restarted.list_documents()[0]["filename"] == "first.pdf"
    assert restarted.search("alpha", strategy="dense", top_k=1)[0].page == 1


def test_bm25_and_dense_retrieval_return_page_metadata(kb: KnowledgeBase) -> None:
    kb.add_pdf("first.pdf", b"%PDF-1.4 first", chunk_size=40, chunk_overlap=5)
    kb.add_pdf("second.pdf", b"%PDF-1.4 second", chunk_size=40, chunk_overlap=5)

    sparse = kb.search("delta epsilon", strategy="bm25", top_k=1)
    dense = kb.search("alpha gamma", strategy="dense", top_k=1)

    assert sparse[0].filename == "second.pdf"
    assert sparse[0].page == 1
    assert dense[0].filename == "first.pdf"
    assert dense[0].chunk_id.startswith(dense[0].document_id)


def test_hybrid_fuses_duplicate_candidates_and_delete_syncs_index(kb: KnowledgeBase) -> None:
    kb.add_pdf("first.pdf", b"%PDF-1.4 first", chunk_size=40, chunk_overlap=5)
    chunk_id = kb.chunks[0]["chunk_id"]
    result = kb.search("alpha beta", strategy="hybrid", top_k=5)

    assert len({item.chunk_id for item in result}) == len(result)
    assert result[0].chunk_id == chunk_id
    document_id = kb.list_documents()[0]["document_id"]
    assert kb.delete_document(document_id)
    assert kb.list_documents() == []
    assert kb.chunks == []
    assert kb.index is None


def test_hybrid_uses_reciprocal_rank_fusion(kb: KnowledgeBase, monkeypatch) -> None:
    from src.knowledge_base import SearchResult

    dense = [
        SearchResult("a", "doc", "paper.pdf", 1, "alpha", 1.0),
        SearchResult("b", "doc", "paper.pdf", 1, "beta", 0.9),
    ]
    sparse = [
        SearchResult("b", "doc", "paper.pdf", 1, "beta", 2.0),
        SearchResult("a", "doc", "paper.pdf", 1, "alpha", 1.0),
    ]
    monkeypatch.setattr(kb, "_dense", lambda query, candidates: dense)
    monkeypatch.setattr(kb, "_sparse", lambda query, candidates: sparse)

    results = kb.search("question", strategy="hybrid", top_k=2)

    assert [result.chunk_id for result in results] == ["a", "b"]
    assert results[0].score == pytest.approx(1 / 61 + 1 / 62)
    assert results[1].score == pytest.approx(1 / 61 + 1 / 62)


def test_cross_encoder_reranks_fused_candidates(kb: KnowledgeBase) -> None:
    class FakeReranker:
        def predict(self, pairs):
            return np.arange(len(pairs), dtype=np.float32)

    kb.add_pdf("first.pdf", b"%PDF-1.4 first", chunk_size=40, chunk_overlap=5)
    kb.add_pdf("second.pdf", b"%PDF-1.4 second", chunk_size=40, chunk_overlap=5)
    kb.cross_encoder = FakeReranker()

    result = kb.search("beta", strategy="hybrid_rerank", top_k=2)

    assert len(result) == 2
    assert result[0].score > result[1].score
