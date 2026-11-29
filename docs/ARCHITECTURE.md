# Architecture

## 1. Goal (from PS-01)

> Getting a fluent answer from an LLM is easy. The real task is keeping answers grounded in the
> documents, showing where they came from, and declining to answer when the documents do not cover
> the question.

Every design decision below serves one of three properties: **grounded**, **cited**, **declines when unsure**.

## 2. Data flow

### Ingestion (once per PDF)

```
PDF ──► pdf_service ──► list[Page{doc_id, file_name, page_number, text}]
    ──► chunking_service ──► list[Chunk{chunk_id, doc_id, file_name, page_number, text}]
    ──► embedding_service ──► 384-dim unit vectors
    ──► vector_store (ChromaDB, cosine) ── persisted in storage/chroma
```

### Query (per question)

```
question ──► embedding_service ──► retrieval_service: top-k chunks + cosine similarity
         ──► [gate] best similarity < RETRIEVAL_MIN_SIMILARITY ?  → "Not found in the documents" (no LLM call)
         ──► llm_service + answer_prompt: answer ONLY from passages [S1..Sk], cite [S#], or reply NOT_FOUND
         ──► verification_service + verification_prompt: independent second LLM call → Supported / Not fully supported
         ──► response: answer, cited sources (file, page, excerpt), verification label + reason
```

## 3. Module map (`backend/app/`)

| Module | Responsibility |
|---|---|
| `core/config.py` | Typed settings from env (`pydantic-settings`). All tunables live here. |
| `core/logging.py`, `core/exceptions.py` | Logging setup; domain errors mapped to HTTP errors. |
| `services/pdf_service.py` | PyMuPDF extraction, one record per page, 1-based page numbers. |
| `services/chunking_service.py` | Page-aware recursive splitting with overlap. |
| `services/embedding_service.py` | Loads the sentence-transformer once; encodes normalized vectors. |
| `services/vector_store.py` | ChromaDB add / query / delete / list documents. |
| `services/ingestion_service.py` | Orchestrates extract → chunk → embed → store; re-ingesting the same file replaces its chunks. CLI: `python -m app.services.ingestion_service ../data/sample_documents`. |
| `api/dependencies.py` | Builds each service once; routes get them via `Depends`, tests override them. |
| `services/retrieval_service.py` | Query → top-k chunks with similarity = 1 − cosine distance, plus the evidence gate. Exposed for inspection at `POST /api/retrieve`. |
| `services/llm_service.py` | Gemini client (`google-genai`); provider and model from config. |
| `services/verification_service.py` | Second-pass support check; returns label + reason. |
| `prompts/` | Answer and verification prompt templates. |
| `schemas/` | Pydantic API contract (documents, chat request/response). |
| `api/routes/` | `health`, `documents` (upload/list/delete), `chat` (ask). Thin layer only. |

## 4. Key decisions (initial — revisit with evaluation data)

| Decision | Choice | Reason |
|---|---|---|
| Chunk boundaries | **Chunks never cross a page boundary** | Every chunk has exactly one page number, so citations are exact. |
| Chunk size / overlap | 800 / 150 characters | Must fit all-MiniLM-L6-v2's 256-token input limit (longer text is truncated, silently losing content). Measured on the sample corpus with the model's own tokenizer: 391 chunks, median 126 tokens, p95 172, 1 chunk over 256 (277, a table-of-contents page). Overlap keeps sentences split at a boundary retrievable. |
| Text normalization | Join visual line wraps, keep paragraphs and bullets, collapse dot leaders | Table-of-contents leaders (`......`) tokenize as one token per dot; before collapsing them, 10 TOC chunks reached up to 628 tokens. |
| Embedding model | all-MiniLM-L6-v2 (384-d) | Fast on CPU, already cached locally, strong on semantic similarity benchmarks for its size. |
| Similarity | Cosine on L2-normalized vectors | Measures direction (meaning), not length; for unit vectors cosine = dot product. |
| Top-k | 5 | Enough recall for multi-part questions; few enough that the prompt stays focused. To be checked with retrieval hit-rate at k = 1, 3, 5. |
| Refusal | Two layers: retrieval gate + `NOT_FOUND` option in the prompt | The gate refuses cheaply on clearly off-topic questions; the prompt catches on-topic questions whose specific answer is absent. |
| Verification | Independent second LLM call (judge) with structured JSON output | Checks each claim in the answer against the passages. Similarity alone cannot detect a wrong number or an unsupported detail. |
| Failure mode | Fail closed | If verification errors or returns invalid output, label **Not fully supported**. |
| Citations | Passages labelled `[S1]..[Sk]`; backend maps labels → file + page | The LLM never writes file names or page numbers itself, so it cannot invent them. Unknown labels are dropped. |
| LLM settings | temperature 0, JSON output for verification | Reproducible evaluation runs. |

## 5. Retrieval behaviour observed (Phase 5, real model)

Measured with all-MiniLM-L6-v2, chunk 800/150, top-k 5. Locked in by `tests/test_retrieval.py`.

| Question type | Example | Best similarity | Gate (≥ 0.30) |
|---|---|---|---|
| Answerable | "What are the certification levels for NDI personnel?" | 0.66 – 0.75 | pass; correct document ranked 1st in all 4 test questions |
| Off-topic | "What is the capital of France?" | 0.05 – 0.16 | **decline** without calling the LLM |
| In-domain, unanswerable | "Recommended eddy current frequency for titanium?" | 0.42 | pass — **the gate cannot catch this**; the LLM refusal and verification steps must |

**Known limitations**

- *Defining page not always ranked first.* The three UT methods are listed on page 1 of
  PT-TE-1422, which ranks 3rd (behind pages 2–3, which discuss the same methods). Top-k = 5
  keeps it in the context.
- *A list can lose its heading.* For "advantages of magnetic particle testing", the top chunk
  (IAEA TCS-26 p18) is the **liquid penetrant** advantages list; it ranks high because the chunk
  ends with the heading "2.3 MAGNETIC PARTICLE TESTING". Possible fixes: prefix each chunk with
  its section heading, a cross-encoder reranker, or hybrid BM25 retrieval.

## 6. Evaluation plan (Phase 9)

`data/evaluation/questions.json`: 15–20 questions, each with expected answer, expected source
(file + page) and an `answerable` flag; 3–5 unanswerable.

| Metric (required by PS-01) | Definition |
|---|---|
| Answer accuracy | Share of answerable questions answered correctly. |
| Retrieval hit rate @k | Share of answerable questions where the expected file + page is among the top-k chunks. |
| Refusal accuracy | Share of unanswerable questions correctly declined; also report false refusals on answerable ones. |

Results are written by `evaluation/` scripts to `evaluation/results/` and summarized in
`docs/EVALUATION.md` — only real, reproducible numbers.
