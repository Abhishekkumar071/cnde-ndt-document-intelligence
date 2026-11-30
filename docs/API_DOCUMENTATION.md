# API Documentation

Base URL (local): `http://localhost:8000/api`. Interactive docs with request forms:
`http://localhost:8000/docs` (generated from the Pydantic schemas in `backend/app/schemas/`).

Example responses are abbreviated (`...`) and their values illustrative; field names and types
are exact.

All errors raised by the application use one shape:

```json
{"error": {"code": "document_not_found", "message": "No indexed document with id 'abc'"}}
```

Request validation errors (FastAPI) return HTTP 422 with `{"detail": [...]}`.

| Code | HTTP | When |
|---|---|---|
| `document_processing_error` | 422 | PDF unreadable, password-protected, or without extractable text |
| `document_not_found` | 404 | Unknown document ID |
| `llm_service_error` | 502 | LLM key missing, request rejected, or all models failed |

---

## `GET /api/health`

Active, non-secret configuration.

```json
{
  "status": "ok", "app_name": "CNDE NDT Document Intelligence Assistant", "version": "0.1.0",
  "llm_provider": "gemini", "llm_model": "gemini-3.5-flash", "llm_configured": true,
  "embedding_model": "sentence-transformers/all-MiniLM-L6-v2",
  "chunk_size": 800, "chunk_overlap": 150, "top_k": 10
}
```

`llm_configured` says whether a key is set; the key itself is never returned.

## `POST /api/documents`

Upload one PDF (`multipart/form-data`, field `file`). It is extracted, chunked, embedded and
indexed. Re-uploading identical content replaces the old chunks.

```bash
curl -F "file=@NASA_PT-TE-1423_Radiographic_Testing.pdf" http://localhost:8000/api/documents
```

```json
{"doc_id": "41d989a0d9fc215c", "file_name": "NASA_PT-TE-1423_Radiographic_Testing.pdf",
 "page_count": 4, "pages_with_text": 4, "chunk_count": 14, "replaced_existing": false}
```

Errors: 415 not a `.pdf`, 413 larger than `MAX_UPLOAD_MB` (25), 400 empty file, 422 unreadable PDF.

## `GET /api/documents`

```json
{"documents": [{"doc_id": "41d989a0d9fc215c", "file_name": "NASA_PT-TE-1423_Radiographic_Testing.pdf",
                "chunk_count": 14, "pages_indexed": [1, 2, 3, 4]}],
 "total_chunks": 391}
```

## `GET /api/documents/{doc_id}/file`

The original PDF, served inline. Append `#page=N` in a browser to open the cited page.
`doc_id` must be a 16-character hex content hash; anything else returns 404.

## `DELETE /api/documents/{doc_id}`

Removes the document's chunks and stored file. 204 on success, 404 if unknown.

## `POST /api/retrieve`

Retrieval only (no LLM) — shows exactly which passages a question retrieves.

Request: `{"question": "What defects can radiography detect?", "top_k": 5}` (`top_k` optional, 1–20).

```json
{
  "query": "What defects can radiography detect?", "top_k": 5, "min_similarity": 0.3,
  "best_similarity": 0.661, "sufficient_evidence": true, "elapsed_ms": 48.2,
  "chunks": [
    {"rank": 1, "similarity": 0.661, "chunk_id": "41d989a0d9fc215c:p1:c0", "doc_id": "41d989a0d9fc215c",
     "file_name": "NASA_PT-TE-1423_Radiographic_Testing.pdf", "page_number": 1, "chunk_index": 0,
     "char_start": 0, "char_end": 795, "text": "PREFERRED RELIABILITY PRACTICES ..."}
  ]
}
```

`sufficient_evidence` is `best_similarity >= min_similarity`; `false` means the documents very
likely do not cover the question. `true` does **not** mean the answer is present.

## `POST /api/chat`

Full pipeline: retrieval → evidence gate → grounded generation → citation mapping → verification.

Request: `{"question": "What are the disadvantages of magnetic particle testing according to NASA?"}`
(`top_k` optional).

Answered:

```json
{
  "question": "...",
  "status": "answered",
  "answer": "The disadvantages ... are: 1. Only ferromagnetic materials can be tested, ... [S2].",
  "decline_reason": null,
  "verification": {
    "label": "Supported",
    "reason": "All 7 claims are supported by quoted evidence from the retrieved passages.",
    "supported_claims": 7, "total_claims": 7,
    "claims": [{"claim": "Only ferromagnetic materials can be tested.", "supported": true,
                "source_label": "S2", "evidence": "1. Only ferromagnetic materials can be tested.",
                "evidence_verified": true, "note": null}],
    "method": "llm_judge", "model": "gemini-3.5-flash-lite", "latency_ms": 1836.0, "error": null
  },
  "sources": [{"label": "S2", "doc_id": "...", "chunk_id": "...", "page_number": 3,
               "file_name": "NASA_PT-TE-1425_Magnetic_Particle_Testing.pdf",
               "excerpt": "...", "similarity": 0.649}],
  "retrieved": ["... all top-k chunks, same shape as /api/retrieve ..."],
  "best_similarity": 0.677,
  "model": "gemini-3.5-flash-lite",
  "warnings": [],
  "timings": {"retrieval_ms": 57.0, "generation_ms": 1636.0, "verification_ms": 1836.0, "total_ms": 3530.0}
}
```

Declined:

```json
{"status": "not_found", "answer": "Not found in the documents.",
 "decline_reason": "low_retrieval_similarity", "verification": null, "sources": [],
 "best_similarity": 0.129, "model": null, "...": "..."}
```

| Field | Meaning |
|---|---|
| `status` | `answered` or `not_found` |
| `decline_reason` | `low_retrieval_similarity` (gate; no LLM call) or `llm_not_found` (model found no answer in the passages) |
| `sources` | Only passages the answer cites; `[S#]` labels in `answer` refer to `label` |
| `retrieved` | Every passage given to the model (transparency) |
| `verification.label` | `Supported` or `Not fully supported`; `null` when declined |
| `verification.error` | Set if the verifier failed — the label is then always `Not fully supported` |
| `warnings` | e.g. an invented citation label that was removed, or an answer with no valid citation |
