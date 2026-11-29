"""Phase 3 tests: page-aware recursive chunking."""

import re

import pytest

from app.schemas.document import ExtractedDocument, PageText
from app.services.chunking_service import chunk_document, chunk_text

SENTENCE = "Ultrasonic testing detects internal flaws such as cracks and voids. "
LONG_TEXT = SENTENCE * 40  # ~2,700 characters


def non_ws(s: str) -> str:
    return re.sub(r"\s", "", s)


def test_short_text_is_a_single_chunk():
    assert chunk_text("A short page.", chunk_size=800, chunk_overlap=150) == [(0, 13)]


def test_empty_text_yields_no_chunks():
    assert chunk_text("   \n ", chunk_size=800, chunk_overlap=150) == []


@pytest.mark.parametrize("size,overlap", [(800, 150), (300, 50), (200, 0), (120, 100)])
def test_chunks_respect_size_limit(size, overlap):
    spans = chunk_text(LONG_TEXT, size, overlap)
    assert len(spans) > 1
    assert all(e - s <= size for s, e in spans)


def test_chunks_cover_all_text_in_order():
    """Nothing is lost: every character position lies inside some chunk."""
    spans = chunk_text(LONG_TEXT, 300, 50)
    covered = set()
    for s, e in spans:
        covered.update(range(s, e))
    missing = [i for i, ch in enumerate(LONG_TEXT) if not ch.isspace() and i not in covered]
    assert missing == []
    assert [s for s, _ in spans] == sorted(s for s, _ in spans)


def test_consecutive_chunks_overlap_within_budget():
    spans = chunk_text(LONG_TEXT, 300, 100)
    for (_, prev_end), (next_start, _) in zip(spans, spans[1:]):
        overlap = prev_end - next_start
        assert 0 < overlap <= 100


def test_zero_overlap_means_no_shared_text():
    spans = chunk_text(LONG_TEXT, 300, 0)
    for (_, prev_end), (next_start, _) in zip(spans, spans[1:]):
        assert next_start >= prev_end


def test_prefers_sentence_boundaries():
    spans = chunk_text(LONG_TEXT, 300, 50)
    for s, e in spans:
        assert LONG_TEXT[s:e].endswith(".")
        assert LONG_TEXT[s:e].startswith("Ultrasonic")


def test_prefers_paragraph_boundaries_over_sentences():
    para_a = "Radiography uses X-rays. " * 8
    para_b = "Magnetic particle testing needs ferromagnetic parts. " * 4
    text = para_a.strip() + "\n\n" + para_b.strip()
    spans = chunk_text(text, len(para_a) + 5, 0)
    assert text[spans[0][0] : spans[0][1]] == para_a.strip()


def test_text_without_separators_is_hard_cut():
    text = "x" * 1000
    spans = chunk_text(text, 300, 0)
    assert [e - s for s, e in spans] == [300, 300, 300, 100]


def test_invalid_parameters_are_rejected():
    with pytest.raises(ValueError):
        chunk_text("abc", chunk_size=0, chunk_overlap=0)
    with pytest.raises(ValueError):
        chunk_text("abc", chunk_size=100, chunk_overlap=100)


def test_chunk_document_preserves_metadata_and_never_crosses_pages():
    doc = ExtractedDocument(
        doc_id="abc123",
        file_name="ut_manual.pdf",
        page_count=3,
        pages=[
            PageText(page_number=1, text=LONG_TEXT),
            PageText(page_number=3, text="Page three only. Short."),
        ],
    )
    chunks = chunk_document(doc, chunk_size=300, chunk_overlap=50)

    assert {c.page_number for c in chunks} == {1, 3}
    assert all(c.doc_id == "abc123" and c.file_name == "ut_manual.pdf" for c in chunks)
    assert len({c.chunk_id for c in chunks}) == len(chunks)
    for c in chunks:
        page_text = next(p.text for p in doc.pages if p.page_number == c.page_number)
        assert page_text[c.char_start : c.char_end] == c.text  # exact slice of its own page
    page3 = [c for c in chunks if c.page_number == 3]
    assert len(page3) == 1 and page3[0].chunk_id == "abc123:p3:c0"


def test_chunk_document_text_matches_page_content():
    doc = ExtractedDocument(
        doc_id="d", file_name="f.pdf", page_count=1, pages=[PageText(page_number=1, text=LONG_TEXT)]
    )
    joined = "".join(c.text for c in chunk_document(doc, 300, 0))
    assert non_ws(joined) == non_ws(LONG_TEXT)
