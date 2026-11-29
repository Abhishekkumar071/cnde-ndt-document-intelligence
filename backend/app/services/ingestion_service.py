"""Ingestion pipeline: PDF bytes -> pages -> chunks -> embeddings -> vector store.

Re-ingesting a file with the same content replaces its old chunks, so changing CHUNK_SIZE
or CHUNK_OVERLAP and re-uploading never leaves stale chunks behind.

Index every PDF in a folder from the command line (run from backend/):
    python -m app.services.ingestion_service ../data/sample_documents
"""

import logging
import sys
from pathlib import Path

from app.schemas.document import IngestResult
from app.services.chunking_service import chunk_document
from app.services.embedding_service import EmbeddingService
from app.services.pdf_service import extract_pages
from app.services.vector_store import VectorStore

logger = logging.getLogger(__name__)


class IngestionService:
    def __init__(
        self,
        embedder: EmbeddingService,
        store: VectorStore,
        chunk_size: int,
        chunk_overlap: int,
        upload_dir: Path | None = None,
    ):
        self.embedder = embedder
        self.store = store
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.upload_dir = upload_dir

    def ingest_pdf(self, data: bytes, file_name: str) -> IngestResult:
        doc = extract_pages(data, file_name)
        chunks = chunk_document(doc, self.chunk_size, self.chunk_overlap)
        embeddings = self.embedder.embed_documents([c.text for c in chunks])

        replaced = self.store.delete_document(doc.doc_id) > 0
        self.store.add_chunks(chunks, embeddings)

        if self.upload_dir is not None:  # keep the original so the UI can open the cited page
            self.upload_dir.mkdir(parents=True, exist_ok=True)
            (self.upload_dir / f"{doc.doc_id}.pdf").write_bytes(data)

        logger.info("Indexed %s: %d chunks (replaced=%s)", file_name, len(chunks), replaced)
        return IngestResult(
            doc_id=doc.doc_id,
            file_name=file_name,
            page_count=doc.page_count,
            pages_with_text=len(doc.pages),
            chunk_count=len(chunks),
            replaced_existing=replaced,
        )

    def delete_document(self, doc_id: str) -> int:
        deleted = self.store.delete_document(doc_id)
        if self.upload_dir is not None:
            (self.upload_dir / f"{doc_id}.pdf").unlink(missing_ok=True)
        return deleted


def _main(folder: str) -> None:
    from app.api.dependencies import get_ingestion_service
    from app.core.config import get_settings
    from app.core.logging import configure_logging

    configure_logging(get_settings().log_level)
    service = get_ingestion_service()
    pdfs = sorted(Path(folder).glob("*.pdf"))
    if not pdfs:
        sys.exit(f"No PDFs found in {folder}")
    for pdf in pdfs:
        result = service.ingest_pdf(pdf.read_bytes(), pdf.name)
        print(f"{result.file_name}: {result.pages_with_text}/{result.page_count} pages, {result.chunk_count} chunks")
    print(f"Total chunks in store: {service.store.count()}")


if __name__ == "__main__":
    _main(sys.argv[1] if len(sys.argv) > 1 else "../data/sample_documents")
