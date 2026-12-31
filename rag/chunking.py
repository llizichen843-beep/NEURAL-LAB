def split_text(text: str, chunk_size: int = 500, overlap: int = 80) -> list[str]:
    # bool is an int subclass (True == chunk_size 1) and float/NaN
    # slip past the range comparisons below, then crash or silently
    # mis-slice; require real ints up front.
    if isinstance(chunk_size, bool) or not isinstance(chunk_size, int):
        raise ValueError("chunk_size 必须是整数")
    if isinstance(overlap, bool) or not isinstance(overlap, int):
        raise ValueError("overlap 必须是整数")
    if chunk_size <= 0:
        raise ValueError("chunk_size 必须大于 0")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap 必须满足 0 <= overlap < chunk_size")
    clean = " ".join(text.split())
    if not clean:
        return []
    chunks = []
    start = 0
    while start < len(clean):
        end = min(start + chunk_size, len(clean))
        chunks.append(clean[start:end])
        if end == len(clean):
            break
        start = end - overlap
    return chunks
