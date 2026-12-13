def build_context(chunks) -> str:
    """Number each chunk so the LLM can cite it as [1], [2], ..."""
    parts = []
    for i, chunk in enumerate(chunks, start=1):
        source = chunk.metadata.get("source", "unknown")
        parts.append(f"[{i}] (source: {source})\n{chunk.text.strip()}")
    return "\n\n".join(parts)