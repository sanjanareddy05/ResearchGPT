import re

from src.knowledge_base import KnowledgeBase
from src.settings import PAPERS_DIR


def main() -> None:
    knowledge_base = KnowledgeBase()
    pdfs = sorted(
        path
        for path in PAPERS_DIR.glob("*.pdf")
        if not re.fullmatch(r"[0-9a-f]{64}", path.stem)
    )
    if not pdfs:
        raise SystemExit(f"No PDF documents found in {PAPERS_DIR}")
    for path in pdfs:
        result = knowledge_base.add_pdf(path.name, path.read_bytes())
        status = "already indexed" if result["duplicate"] else "indexed"
        print(f"{status}: {path.name} ({result['chunk_count']} chunks)")
    print(
        f"Index ready: {len(knowledge_base.documents)} documents, "
        f"{len(knowledge_base.chunks)} chunks"
    )


if __name__ == "__main__":
    main()
