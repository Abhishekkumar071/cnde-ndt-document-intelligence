"""Document and chunk models used through the ingestion pipeline.

Page metadata (doc_id, file_name, page_number) is attached at extraction time and copied onto
every chunk, so any retrieved chunk can be cited back to its exact source page.
"""

from pydantic import BaseModel, Field


class PageText(BaseModel):
    page_number: int = Field(ge=1, description="1-based page number as shown in a PDF viewer")
    text: str


class ExtractedDocument(BaseModel):
    doc_id: str = Field(description="Content hash of the PDF bytes; identical files share an ID")
    file_name: str
    page_count: int = Field(description="Total pages in the PDF, including pages without text")
    pages: list[PageText] = Field(description="Only pages that contain extractable text")


class IngestResult(BaseModel):
    """Returned after a PDF is uploaded and indexed."""

    doc_id: str
    file_name: str
    page_count: int
    pages_with_text: int
    chunk_count: int
    replaced_existing: bool = Field(description="True if this exact file was already indexed")


class DocumentInfo(BaseModel):
    """An indexed document, as listed from the vector store."""

    doc_id: str
    file_name: str
    chunk_count: int
    pages_indexed: list[int]


class DocumentListResponse(BaseModel):
    documents: list[DocumentInfo]
    total_chunks: int


class Chunk(BaseModel):
    chunk_id: str
    doc_id: str
    file_name: str
    page_number: int = Field(ge=1)
    chunk_index: int = Field(ge=0, description="Position of this chunk within its page")
    char_start: int = Field(ge=0, description="Offset of the chunk in the page's normalized text")
    char_end: int
    text: str
