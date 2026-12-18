"""A short recursive character text splitter (same idea as langchain's RecursiveCharacterTextSplitter)."""


def recursive_split(text, chunk_size=300, separators=("\n\n", "\n", ". ", " ", "")):
    if len(text) <= chunk_size:
        return [text]
    sep = next((s for s in separators if s and s in text), "")
    parts = text.split(sep) if sep else list(text)
    chunks, cur = [], ""
    for p in parts:
        piece = (cur + sep + p) if cur else p
        if len(piece) <= chunk_size:
            cur = piece
        else:
            if cur:
                chunks.append(cur)
            cur = p if len(p) <= chunk_size else ""
            if len(p) > chunk_size:
                chunks.extend(recursive_split(p, chunk_size, separators[separators.index(sep) + 1:] if sep else ("",)))
    if cur:
        chunks.append(cur)
    return chunks
