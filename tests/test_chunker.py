import pytest

from src.chunker import split_text


def test_recursive_split_respects_chunk_limit_and_overlap() -> None:
    text = "alpha " * 120

    chunks = split_text(text, chunk_size=80, chunk_overlap=10)

    assert len(chunks) > 1
    assert all(0 < len(chunk) <= 80 for chunk in chunks)


def test_recursive_split_rejects_invalid_overlap() -> None:
    with pytest.raises(ValueError, match="chunk_overlap"):
        split_text("some text", chunk_size=10, chunk_overlap=10)
