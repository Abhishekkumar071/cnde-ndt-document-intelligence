"""Phase 4 tests: document upload / list / delete API (fake embedder, in-memory store)."""

import pytest
from fastapi.testclient import TestClient

from app.api.dependencies import get_ingestion_service, get_vector_store
from app.core.config import Settings, get_settings
from app.main import create_app
from app.services.ingestion_service import IngestionService
from tests.helpers import FakeEmbedder, make_memory_store, make_pdf

PDF = make_pdf(["Ultrasonic testing detects cracks. " * 30, "", "Radiography shows porosity."])


@pytest.fixture
def ctx(tmp_path):
    store = make_memory_store()
    ingestion = IngestionService(FakeEmbedder(), store, chunk_size=300, chunk_overlap=50, upload_dir=tmp_path)
    app = create_app()
    app.dependency_overrides[get_settings] = lambda: Settings(_env_file=None, max_upload_mb=1, upload_dir=tmp_path)
    app.dependency_overrides[get_vector_store] = lambda: store
    app.dependency_overrides[get_ingestion_service] = lambda: ingestion
    return TestClient(app), store, tmp_path


def upload(client, data=PDF, name="ut_guide.pdf"):
    return client.post("/api/documents", files={"file": (name, data, "application/pdf")})


def test_upload_indexes_pdf_and_reports_counts(ctx):
    client, store, upload_dir = ctx
    resp = upload(client)
    assert resp.status_code == 201
    body = resp.json()
    assert body["file_name"] == "ut_guide.pdf"
    assert body["page_count"] == 3 and body["pages_with_text"] == 2
    assert body["chunk_count"] == store.count() > 1
    assert body["replaced_existing"] is False
    assert (upload_dir / f"{body['doc_id']}.pdf").read_bytes() == PDF


def test_list_shows_uploaded_document(ctx):
    client, _, _ = ctx
    doc_id = upload(client).json()["doc_id"]
    body = client.get("/api/documents").json()
    assert [d["doc_id"] for d in body["documents"]] == [doc_id]
    assert body["documents"][0]["pages_indexed"] == [1, 3]


def test_reupload_replaces_instead_of_duplicating(ctx):
    client, store, _ = ctx
    first = upload(client).json()
    second = upload(client).json()
    assert second["doc_id"] == first["doc_id"]
    assert second["replaced_existing"] is True
    assert store.count() == first["chunk_count"]


def test_client_supplied_path_is_stripped_from_file_name(ctx):
    client, _, _ = ctx
    assert upload(client, name="../../etc/evil.pdf").json()["file_name"] == "evil.pdf"


def test_non_pdf_is_rejected(ctx):
    client, _, _ = ctx
    assert upload(client, data=b"hello", name="notes.txt").status_code == 415


def test_corrupt_pdf_returns_structured_422(ctx):
    client, _, _ = ctx
    resp = upload(client, data=b"not really a pdf", name="broken.pdf")
    assert resp.status_code == 422
    assert resp.json()["error"]["code"] == "document_processing_error"


def test_empty_and_oversized_uploads_are_rejected(ctx):
    client, _, _ = ctx
    assert upload(client, data=b"").status_code == 400
    assert upload(client, data=b"0" * (1024 * 1024 + 1)).status_code == 413


def test_original_pdf_is_served_inline_for_citation_links(ctx):
    client, _, _ = ctx
    doc_id = upload(client).json()["doc_id"]
    resp = client.get(f"/api/documents/{doc_id}/file")
    assert resp.status_code == 200
    assert resp.headers["content-type"] == "application/pdf"
    assert resp.headers["content-disposition"].startswith("inline")
    assert "ut_guide.pdf" in resp.headers["content-disposition"]
    assert resp.content == PDF


@pytest.mark.parametrize("doc_id", ["0123456789abcdef", "..%2F..%2Fsecrets", "not-a-hash"])
def test_unknown_or_malformed_file_ids_return_404(ctx, doc_id):
    client, _, _ = ctx
    assert client.get(f"/api/documents/{doc_id}/file").status_code == 404


def test_delete_removes_document_and_stored_file(ctx):
    client, store, upload_dir = ctx
    doc_id = upload(client).json()["doc_id"]
    assert client.delete(f"/api/documents/{doc_id}").status_code == 204
    assert store.count() == 0
    assert not (upload_dir / f"{doc_id}.pdf").exists()
    resp = client.delete(f"/api/documents/{doc_id}")
    assert resp.status_code == 404 and resp.json()["error"]["code"] == "document_not_found"
