"""Page-aware recursive text chunking with overlap.

Algorithm
---------
1. **Split** the page text into small spans, trying separators from coarsest to finest:
   paragraph -> line -> sentence -> clause -> word. A span that is still longer than
   ``chunk_size`` is split again with the next separator; with no separator left, it is cut
   at ``chunk_size`` characters.
2. **Merge** consecutive spans greedily into chunks of at most ``chunk_size`` characters.
3. **Overlap**: the next chunk starts with the trailing spans of the previous chunk, as long as
   they fit in ``chunk_overlap`` characters. A sentence cut by a chunk boundary therefore
   appears whole in at least one chunk.

Chunks never cross a page boundary, so each chunk has exactly one page number to cite.
Spans are character offsets into the page text, so every chunk is an exact slice of it.
"""

from app.schemas.document import Chunk, ExtractedDocument

SEPARATORS = ("\n\n", "\n", ". ", "; ", ", ", " ")

Span = tuple[int, int]


def _split(text: str, start: int, end: int, chunk_size: int, separators: tuple[str, ...]) -> list[Span]:
    if end - start <= chunk_size:
        return [(start, end)]
    if not separators:
        return [(s, min(s + chunk_size, end)) for s in range(start, end, chunk_size)]

    sep, finer = separators[0], separators[1:]
    pieces: list[Span] = []
    piece_start = start
    pos = text.find(sep, start, end)
    while pos != -1:
        cut = pos + len(sep)  # separator stays attached to the preceding piece
        pieces.append((piece_start, cut))
        piece_start = cut
        pos = text.find(sep, cut, end)
    if piece_start < end:
        pieces.append((piece_start, end))

    if len(pieces) == 1:  # separator absent: try a finer one
        return _split(text, start, end, chunk_size, finer)

    spans: list[Span] = []
    for s, e in pieces:
        spans.extend(_split(text, s, e, chunk_size, finer) if e - s > chunk_size else [(s, e)])
    return spans


def chunk_text(text: str, chunk_size: int, chunk_overlap: int) -> list[Span]:
    """Return (start, end) character offsets of chunks; whitespace at the edges is trimmed."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if not 0 <= chunk_overlap < chunk_size:
        raise ValueError("chunk_overlap must be in [0, chunk_size)")
    if not text.strip():
        return []

    spans = _split(text, 0, len(text), chunk_size, SEPARATORS)
    chunks: list[Span] = []
    i, n = 0, len(spans)
    while i < n:
        j = i + 1  # chunk covers spans[i:j]; always at least one span
        while j < n and spans[j][1] - spans[i][0] <= chunk_size:
            j += 1
        chunks.append((spans[i][0], spans[j - 1][1]))
        if j == n:
            break
        # Earliest span k (after i) whose tail fits in the overlap budget AND still leaves
        # room for the next new span, so the next chunk always makes progress.
        k = next(
            (
                k
                for k in range(i + 1, j)
                if spans[j - 1][1] - spans[k][0] <= chunk_overlap
                and spans[j][1] - spans[k][0] <= chunk_size
            ),
            j,
        )
        i = k

    trimmed: list[Span] = []
    for s, e in chunks:
        while s < e and text[s].isspace():
            s += 1
        while e > s and text[e - 1].isspace():
            e -= 1
        if s < e:
            trimmed.append((s, e))
    return trimmed


def chunk_document(doc: ExtractedDocument, chunk_size: int, chunk_overlap: int) -> list[Chunk]:
    """Chunk every page separately and attach document + page metadata to each chunk."""
    chunks: list[Chunk] = []
    for page in doc.pages:
        for index, (start, end) in enumerate(chunk_text(page.text, chunk_size, chunk_overlap)):
            chunks.append(
                Chunk(
                    chunk_id=f"{doc.doc_id}:p{page.page_number}:c{index}",
                    doc_id=doc.doc_id,
                    file_name=doc.file_name,
                    page_number=page.page_number,
                    chunk_index=index,
                    char_start=start,
                    char_end=end,
                    text=page.text[start:end],
                )
            )
    return chunks
