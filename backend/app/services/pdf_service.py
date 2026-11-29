"""PDF text extraction with page-level metadata (PyMuPDF).

Each page is extracted and normalized separately, so every piece of text keeps the page number
it came from. Scanned (image-only) PDFs are rejected because OCR is out of scope for PS-01.
"""

import hashlib
import logging
import re

import pymupdf

from app.core.exceptions import DocumentProcessingError
from app.schemas.document import ExtractedDocument, PageText

logger = logging.getLogger(__name__)

# Pages with fewer non-whitespace characters than this are treated as blank
# (cover art, figure-only pages, page numbers alone).
MIN_PAGE_CHARS = 20

# Bullet glyphs seen in real NDT PDFs, including the private-use Symbol-font bullet U+F0B7.
_BULLETS = "•●▪‣⁃"
_BULLET_LINE = re.compile(rf"^[ \t]*[{_BULLETS}][ \t]*", re.MULTILINE)


def compute_doc_id(data: bytes) -> str:
    """Deterministic ID from file content: re-uploading the same PDF yields the same ID."""
    return hashlib.sha256(data).hexdigest()[:16]


def normalize_text(raw: str) -> str:
    """Undo PDF layout artifacts while keeping paragraph and list structure.

    - Lines containing only whitespace mark paragraph breaks  -> kept as "\\n\\n"
    - Bullet lines                                           -> "- item" on their own line
    - Hyphen at a line end ("cost-\\neffective")             -> joined, hyphen kept
    - Every other single line break is visual wrapping       -> replaced by a space
    - Dot/underscore leaders ("Ultrasonic testing ...... 18") -> " ... "  (table-of-contents
      leaders tokenize as one token per dot and would push chunks past the embedding limit)
    """
    text = raw.replace("\r\n", "\n").replace("\r", "\n").replace(" ", " ")
    text = re.sub(r"(?:\. ?){4,}|_{4,}|…{2,}", " ... ", text)
    text = _BULLET_LINE.sub("\x00", text)  # temporary marker for bullet starts
    text = re.sub(r"\n[ \t]*\n\s*", "\x01", text)  # temporary marker for paragraph breaks
    text = re.sub(r"(\w)-\n(\w)", r"\1-\2", text)
    text = text.replace("\n", " ")
    text = text.replace("\x01", "\n\n").replace("\x00", "\n- ")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r" *\n *", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def extract_pages(data: bytes, file_name: str) -> ExtractedDocument:
    """Extract normalized text per page. Raises DocumentProcessingError for unusable PDFs."""
    try:
        doc = pymupdf.open(stream=data, filetype="pdf")
    except Exception as exc:  # PyMuPDF raises several error types for corrupt input
        raise DocumentProcessingError(f"'{file_name}' is not a readable PDF") from exc

    with doc:
        if doc.needs_pass:
            raise DocumentProcessingError(f"'{file_name}' is password-protected")

        pages: list[PageText] = []
        for index, page in enumerate(doc):
            text = normalize_text(page.get_text("text"))
            if len(re.sub(r"\s", "", text)) < MIN_PAGE_CHARS:
                continue
            pages.append(PageText(page_number=index + 1, text=text))
        page_count = doc.page_count

    if not pages:
        raise DocumentProcessingError(
            f"No extractable text in '{file_name}'. It may be a scanned PDF (OCR is not supported)."
        )

    logger.info("Extracted %s: %d/%d pages with text", file_name, len(pages), page_count)
    return ExtractedDocument(
        doc_id=compute_doc_id(data), file_name=file_name, page_count=page_count, pages=pages
    )
