import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()


DATA_DIR = Path(os.getenv("RESEARCHGPT_DATA_DIR", "data"))
PAPERS_DIR = DATA_DIR / "papers"
INDEX_DIR = Path(os.getenv("RESEARCHGPT_INDEX_DIR", "vector_db_v2"))
CATALOG_PATH = DATA_DIR / "documents.json"
EMBEDDING_MODEL = os.getenv(
    "EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
)
CROSS_ENCODER_MODEL_ID = os.getenv(
    "CROSS_ENCODER_MODEL_ID", "cross-encoder/ms-marco-MiniLM-L-6-v2"
)
CROSS_ENCODER_MODEL = os.getenv("CROSS_ENCODER_MODEL", CROSS_ENCODER_MODEL_ID)
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "1000"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "200"))
MAX_UPLOAD_BYTES = int(os.getenv("MAX_UPLOAD_BYTES", str(25 * 1024 * 1024)))
RETRIEVAL_TOP_K = int(os.getenv("RETRIEVAL_TOP_K", "5"))
RETRIEVAL_CANDIDATES = int(os.getenv("RETRIEVAL_CANDIDATES", "20"))

LLM_PROVIDER = os.getenv("LLM_PROVIDER", "ollama").lower()
LLM_FALLBACK_PROVIDERS = [
    provider.strip().lower()
    for provider in os.getenv("LLM_FALLBACK_PROVIDERS", "").split(",")
    if provider.strip()
]
LLM_TIMEOUT_SECONDS = float(os.getenv("LLM_TIMEOUT_SECONDS", "45"))
LLM_MAX_RETRIES = int(os.getenv("LLM_MAX_RETRIES", "2"))
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.2")
GROQ_MODEL = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
ANTHROPIC_MODEL = os.getenv("ANTHROPIC_MODEL", "claude-3-5-haiku-latest")
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY")
CORS_ORIGINS = [
    origin.strip()
    for origin in os.getenv("CORS_ORIGINS", "http://localhost:8501").split(",")
    if origin.strip()
]
