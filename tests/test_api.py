from fastapi.testclient import TestClient

from api.main import app, get_knowledge_base


class EmptyKnowledgeBase:
    documents = {}
    chunks = []

    def list_documents(self):
        return []

    def get_document(self, document_id: str):
        return None

    def search(self, query: str, strategy: str, top_k: int):
        return []

    def add_pdf(self, filename: str, content: bytes):
        return {
            "filename": filename,
            "document_id": "test-document",
            "duplicate": False,
        }


app.dependency_overrides[get_knowledge_base] = EmptyKnowledgeBase
client = TestClient(app)


def test_health_and_missing_document_endpoints() -> None:
    health = client.get("/api/v1/health")
    missing = client.get("/api/v1/documents/not-found")

    assert health.status_code == 200
    assert health.json()["status"] == "ok"
    assert missing.status_code == 404


def test_chat_reports_insufficient_evidence_without_calling_provider() -> None:
    response = client.post(
        "/api/v1/chat",
        json={"question": "What does this research say?"},
    )

    assert response.status_code == 200
    assert "sufficient evidence" in response.json()["answer"]
    assert response.json()["sources"] == []


def test_upload_creates_background_job() -> None:
    response = client.post(
        "/api/v1/documents/upload",
        files=[("files", ("paper.pdf", b"%PDF-1.4 test", "application/pdf"))],
    )

    assert response.status_code == 202
    job_id = response.json()["jobs"][0]["job_id"]
    job = client.get(f"/api/v1/jobs/{job_id}")
    assert job.status_code == 200
    assert job.json()["status"] == "completed"
    assert job.json()["document"]["filename"] == "paper.pdf"
