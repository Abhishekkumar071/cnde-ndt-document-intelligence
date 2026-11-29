"""Phase 3 tests: PDF extraction and text normalization."""

from pathlib import Path

import pymupdf
import pytest

from app.core.exceptions import DocumentProcessingError
from app.services.pdf_service import compute_doc_id, extract_pages, normalize_text

SAMPLE_DIR = Path(__file__).resolve().parents[2] / "data" / "sample_documents"


def make_pdf(page_texts: list[str]) -> bytes:
    """Build a PDF in memory; an empty string produces a blank page."""
    doc = pymupdf.open()
    for text in page_texts:
        page = doc.new_page()
        if text:
            page.insert_textbox(pymupdf.Rect(50, 50, 550, 800), text, fontsize=11)
    data = doc.tobytes()
    doc.close()
    return data


# --- normalize_text ---------------------------------------------------------------


def test_normalize_joins_visual_line_wraps():
    assert normalize_text("Ultrasonic testing uses\nhigh frequency sound.") == (
        "Ultrasonic testing uses high frequency sound."
    )


def test_normalize_keeps_paragraph_breaks():
    assert normalize_text("First paragraph.\n \nSecond paragraph.") == (
        "First paragraph.\n\nSecond paragraph."
    )


def test_normalize_joins_hyphenated_line_break_and_keeps_hyphen():
    assert normalize_text("improves cost-\neffectiveness") == "improves cost-effectiveness"


def test_normalize_converts_symbol_font_bullets_to_list_items():
    raw = "Advantages \n Inexpensive  \n Equipment are portable \n"
    assert normalize_text(raw) == "Advantages\n- Inexpensive\n- Equipment are portable"


def test_normalize_collapses_table_of_contents_leaders():
    assert normalize_text("2.5. Ultrasonic testing ..................... 18") == (
        "2.5. Ultrasonic testing ... 18"
    )
    assert normalize_text("Signature ________ Date") == "Signature ... Date"


def test_normalize_keeps_ordinary_punctuation():
    assert normalize_text("Section 1.2.3. applies... see Fig. 7.") == (
        "Section 1.2.3. applies... see Fig. 7."
    )


def test_normalize_collapses_whitespace():
    assert normalize_text("  a   b\t\tc  ") == "a b c"


# --- extract_pages ----------------------------------------------------------------


def test_extract_preserves_1_based_page_numbers_and_skips_blank_pages():
    data = make_pdf(["Radiographic testing page one.", "", "Magnetic particle page three."])
    doc = extract_pages(data, "sample.pdf")

    assert doc.file_name == "sample.pdf"
    assert doc.page_count == 3
    assert [p.page_number for p in doc.pages] == [1, 3]
    assert "Radiographic testing" in doc.pages[0].text
    assert "Magnetic particle" in doc.pages[1].text


def test_doc_id_is_deterministic_and_content_based():
    a = make_pdf(["Document A content here."])
    b = make_pdf(["Document B content here."])
    assert compute_doc_id(a) == compute_doc_id(a)
    assert compute_doc_id(a) != compute_doc_id(b)
    assert extract_pages(a, "x.pdf").doc_id == compute_doc_id(a)


def test_invalid_bytes_raise_document_processing_error():
    with pytest.raises(DocumentProcessingError, match="not a readable PDF"):
        extract_pages(b"this is not a pdf", "fake.pdf")


def test_pdf_without_text_is_rejected_as_possibly_scanned():
    with pytest.raises(DocumentProcessingError, match="scanned"):
        extract_pages(make_pdf(["", ""]), "scan.pdf")


# --- real corpus (skipped if the sample PDFs are not present) ----------------------

sample_pdfs = sorted(SAMPLE_DIR.glob("*.pdf"))


@pytest.mark.skipif(not sample_pdfs, reason="no PDFs in data/sample_documents")
@pytest.mark.parametrize("path", sample_pdfs, ids=lambda p: p.name)
def test_sample_documents_extract_with_text(path):
    doc = extract_pages(path.read_bytes(), path.name)
    assert doc.pages, "expected extractable text"
    assert all(1 <= p.page_number <= doc.page_count for p in doc.pages)
    assert all("" not in p.text for p in doc.pages)
