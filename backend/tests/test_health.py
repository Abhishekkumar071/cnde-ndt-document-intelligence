"""Phase 2 tests: configuration validation, health endpoint, and error handling."""

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from app.core.config import BACKEND_DIR, Settings, get_settings
from app.core.exceptions import DocumentNotFoundError
from app.main import create_app


def make_settings(**overrides) -> Settings:
    # _env_file=None: ignore any real backend/.env so tests are deterministic.
    return Settings(_env_file=None, **overrides)


@pytest.fixture
def client():
    app = create_app()
    app.dependency_overrides[get_settings] = lambda: make_settings(gemini_api_key="secret-test-key")
    return TestClient(app)


def test_health_returns_ok_and_config(client):
    resp = client.get("/api/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["llm_configured"] is True
    assert body["chunk_size"] == 800
    assert body["top_k"] == 10


def test_health_never_exposes_api_key(client):
    resp = client.get("/api/health")
    assert "secret-test-key" not in resp.text


def test_settings_repr_hides_api_key():
    assert "secret-test-key" not in repr(make_settings(gemini_api_key="secret-test-key"))


def test_llm_not_configured_without_key():
    assert make_settings(gemini_api_key="  ").llm_configured is False


def test_overlap_must_be_smaller_than_chunk_size():
    with pytest.raises(ValidationError):
        make_settings(chunk_size=100, chunk_overlap=100)


def test_relative_storage_paths_resolve_against_backend_dir():
    s = make_settings(chroma_dir="../storage/chroma")
    assert s.chroma_dir.is_absolute()
    assert s.chroma_dir == (BACKEND_DIR / "../storage/chroma").resolve()


def test_cors_origins_parsed_from_comma_separated_string():
    s = make_settings(cors_origins="http://localhost:5173, http://127.0.0.1:5173")
    assert s.cors_origin_list == ["http://localhost:5173", "http://127.0.0.1:5173"]


def test_app_error_is_converted_to_json_error_body():
    app = create_app()

    @app.get("/boom")
    def boom():
        raise DocumentNotFoundError("Document 'x' does not exist")

    resp = TestClient(app).get("/boom")
    assert resp.status_code == 404
    assert resp.json() == {
        "error": {"code": "document_not_found", "message": "Document 'x' does not exist"}
    }
