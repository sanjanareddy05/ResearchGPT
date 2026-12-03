from src.knowledge_base import KnowledgeBase


def load_vector_store() -> KnowledgeBase:
    """Load the JSON/FAISS knowledge base without deserializing legacy pickle indexes."""
    return KnowledgeBase()
