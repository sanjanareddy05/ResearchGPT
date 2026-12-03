from dataclasses import dataclass
from typing import Any

from src.knowledge_base import KnowledgeBase
from src import settings


@dataclass
class RetrievedDocument:
    page_content: str
    metadata: dict[str, Any]


class KnowledgeBaseRetriever:
    def __init__(
        self, knowledge_base: KnowledgeBase, top_k: int = settings.RETRIEVAL_TOP_K
    ) -> None:
        self.knowledge_base = knowledge_base
        self.top_k = top_k

    def invoke(self, query: str) -> list[RetrievedDocument]:
        return [
            RetrievedDocument(
                page_content=result.text,
                metadata={
                    "document_id": result.document_id,
                    "source": result.filename,
                    "page": result.page - 1,
                    "chunk_id": result.chunk_id,
                    "score": result.score,
                },
            )
            for result in self.knowledge_base.search(
                query, strategy="hybrid", top_k=self.top_k
            )
        ]


def get_retriever() -> KnowledgeBaseRetriever:
    return KnowledgeBaseRetriever(KnowledgeBase())
