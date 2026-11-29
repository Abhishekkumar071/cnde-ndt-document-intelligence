"""Document management: upload (extract + chunk + embed + index), list, delete.

Endpoints are plain ``def`` (not ``async``): extraction and embedding are CPU-bound, and
FastAPI runs sync endpoints in a worker thread so the event loop stays responsive.
"""

from pathlib import PurePath

import re

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile
from fastapi.responses import FileResponse

from app.api.dependencies import get_ingestion_service, get_vector_store
from app.core.config import Settings, get_settings
from app.core.exceptions import DocumentNotFoundError
from app.schemas.document import DocumentListResponse, IngestResult
from app.services.ingestion_service import IngestionService
from app.services.vector_store import VectorStore

router = APIRouter(prefix="/documents", tags=["documents"])


@router.post("", response_model=IngestResult, status_code=201)
def upload_document(
    file: UploadFile = File(..., description="A PDF file"),
    settings: Settings = Depends(get_settings),
    ingestion: IngestionService = Depends(get_ingestion_service),
) -> IngestResult:
    file_name = PurePath(file.filename or "document.pdf").name  # drop any client-supplied path
    if not file_name.lower().endswith(".pdf"):
        raise HTTPException(status_code=415, detail="Only PDF files are supported")

    max_bytes = settings.max_upload_mb * 1024 * 1024
    data = file.file.read(max_bytes + 1)
    if len(data) > max_bytes:
        raise HTTPException(status_code=413, detail=f"File exceeds {settings.max_upload_mb} MB")
    if not data:
        raise HTTPException(status_code=400, detail="Uploaded file is empty")

    return ingestion.ingest_pdf(data, file_name)


@router.get("", response_model=DocumentListResponse)
def list_documents(store: VectorStore = Depends(get_vector_store)) -> DocumentListResponse:
    return DocumentListResponse(documents=store.list_documents(), total_chunks=store.count())


@router.get("/{doc_id}/file", response_class=FileResponse)
def get_document_file(
    doc_id: str,
    settings: Settings = Depends(get_settings),
    store: VectorStore = Depends(get_vector_store),
) -> FileResponse:
    """Serve the original PDF so the UI can open a cited page (append ``#page=N``)."""
    if not re.fullmatch(r"[0-9a-f]{16}", doc_id):  # doc IDs are content hashes; blocks path tricks
        raise DocumentNotFoundError(f"No indexed document with id '{doc_id}'")
    path = settings.upload_dir / f"{doc_id}.pdf"
    if not path.is_file():
        raise DocumentNotFoundError(f"Original file for document '{doc_id}' is not stored")
    file_name = next((d.file_name for d in store.list_documents() if d.doc_id == doc_id), path.name)
    return FileResponse(
        path, media_type="application/pdf", filename=file_name, content_disposition_type="inline"
    )


@router.delete("/{doc_id}", status_code=204)
def delete_document(doc_id: str, ingestion: IngestionService = Depends(get_ingestion_service)) -> None:
    if ingestion.delete_document(doc_id) == 0:
        raise DocumentNotFoundError(f"No indexed document with id '{doc_id}'")
