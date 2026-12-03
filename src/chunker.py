def split_text(
    text: str, chunk_size: int = 1000, chunk_overlap: int = 200
) -> list[str]:
    if chunk_size <= 0 or chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be non-negative and smaller than chunk_size")
    if not text:
        return []

    def split_recursive(value: str, separator_index: int) -> list[str]:
        if len(value) <= chunk_size:
            return [value]
        if separator_index == 3:
            step = chunk_size - chunk_overlap
            return [
                value[start : start + chunk_size]
                for start in range(0, len(value), step)
            ]
        separator = ("\n\n", "\n", " ", "")[separator_index]
        if separator not in value:
            return split_recursive(value, separator_index + 1)

        parts = value.split(separator)
        chunks: list[str] = []
        current: list[str] = []
        for part in parts:
            if len(part) > chunk_size:
                if current:
                    chunks.append(separator.join(current))
                    current = []
                chunks.extend(split_recursive(part, separator_index + 1))
                continue
            candidate = separator.join([*current, part])
            if current and len(candidate) > chunk_size:
                chunks.append(separator.join(current))
                while current and (
                    len(separator.join(current)) > chunk_overlap
                    or len(separator.join([*current, part])) > chunk_size
                ):
                    current.pop(0)
            current.append(part)
        if current:
            chunks.append(separator.join(current))
        return chunks

    return [
        chunk.strip()
        for chunk in split_recursive(text, 0)
        if chunk.strip()
    ]


def split_documents(documents):

    from langchain_text_splitters import RecursiveCharacterTextSplitter

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )

    chunks = splitter.split_documents(documents)

    print(f"Created {len(chunks)} chunks")

    return chunks