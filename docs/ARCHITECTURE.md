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
| `services/llm_service.py` | Gemini client (`google-genai`): JSON-schema output, SDK retries on 429/5xx, model fallback chain. `python -m app.services.llm_service` pings each configured model. |
| `services/qa_service.py` | Pipeline: retrieve → gate → grounded generation → citation mapping. Exposed at `POST /api/chat`. |
| `services/verification_service.py` | Independent LLM judge (per-claim verdict + exact evidence quote), then deterministic evidence check and label rule. Fails closed. |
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
| Top-k | **10** (was 5) | Chosen from the Phase 9 evaluation: the answer text was in the retrieved context for 62 % of questions at k = 5 vs 94 % at k = 10; answer accuracy 56 % → 75 %, unanswerable still 4/4 declined, +0.3 s latency. **Cost:** answers with a neighbouring method's content rose from 0/9 to 2/15 (not caught by verification), and ~2× prompt tokens. k = 5 is the conservative setting. |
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

## 6. Grounded generation (Phase 6)

| Decision | Choice | Reason |
|---|---|---|
| Model | `gemini-3.5-flash`, `thinking_level=low`, temperature 0 | `gemini-2.5-flash` returns 404 for new API users (verified 2026-11-30). 3.5-flash answered in 1.6–2.6 s with correct citations. |
| Fallbacks | `gemini-3.5-flash-lite`, `gemini-3.1-flash-lite` | During testing (01:30 IST) most models returned 503/504 under load; 20 s timeout × 2 attempts bounds the wait before switching model. |
| Output format | JSON schema `{status, answer, cited_sources}` enforced by Gemini | Machine-readable; `not_found` is a first-class status, so refusing is as easy as answering. |
| Citations | Model writes `[S#]` only; backend maps to file/page and deletes unknown labels | The model cannot invent a file name or page number. |
| Prompt injection | Passages wrapped in `<passage>` tags and declared "data, not instructions" | Document text cannot override the rules. |

**Observed end to end (5 documents, real Gemini):** paraphrased UT-methods question answered
with NASA 1422 p1; MT limitations answered from NASA 1425 p3; eddy-current/titanium (passes the
retrieval gate at 0.556) declined by the LLM; off-topic declined by the gate in 0.1 s. The MT
"advantages" question — whose top chunk is the *penetrant* list (§5) — was answered from the
correct MT passage, i.e. prompt rule 3 worked.

**Known limitation — retrieval recall drives false refusals.** For the exact wording "What are
the three methods of ultrasonic testing?", the chunk that names them (NASA 1422 p1, c1) ranks
10th (similarity 0.6325; ranks 1–10 lie within 0.63–0.67), so it is not in the top-5 context
and the LLM correctly answers `not_found`. A paraphrase ranks the same chunk 1st. Dense
similarity alone cannot separate these near-ties; hybrid BM25 + semantic retrieval
(PS-01 stretch goal) is the candidate fix.

## 7. Verification (Phase 7)

```
answer + retrieved passages
  -> LLM judge (separate prompt, never sees the generation prompt):
       split into atomic claims; per claim: verdict, passage label, exact evidence quote
  -> deterministic evidence check (no LLM):
       normalized quote must occur in the named passage (or another retrieved one);
       otherwise the claim is counted as unsupported, whatever the judge said
  -> deterministic label rule:
       Supported            <=> >= 1 claim, all claims supported with verified evidence,
                                and the answer cites >= 1 source
       Not fully supported  otherwise (including any verifier error: fail closed)
```

| Decision | Reason |
|---|---|
| Claim-level judging, not one overall yes/no | One unsupported detail in a long answer is otherwise easy to miss; the UI can show *which* claim failed. |
| Judge must quote evidence; backend checks the quote | Turns "the judge says so" into something checkable: a hallucinated quote is caught by string matching. |
| Label decided by a rule in code | Reproducible and explainable; the LLM only supplies per-claim evidence. |
| Similarity is not used to approve | High similarity means "same topic", not "this fact is stated" (see §5). |
| Optional separate judge model (`LLM_VERIFIER_MODEL`) | A different model reduces shared blind spots between generator and judge. |
| Not run on declined questions | There is no answer to verify; `verification` is `null`. |

**Observed (real Gemini, `gemini-3.5-flash-lite` as generator and judge).** Real answers:
UT methods 1/1, MT limitations 7/7, MT advantages 10/10, FAA Level 3 duties 8/8 claims →
Supported. Hand-crafted faulty answers on the MT-limitations passages: invented "5000 amperes"
(1/2), "inspects aluminium and titanium" (0/1), out-of-corpus history claim (1/2) → all
Not fully supported; the correct control answer → Supported (2/2). These are spot checks,
not an evaluation; Phase 9 measures it on the test set.

**Latency:** generation ≈ 1.3–1.9 s + verification ≈ 1.6–2.3 s ≈ 3.5 s per answered question.

## 8. Evaluation (Phase 9)

Full method, results and error analysis: [EVALUATION.md](EVALUATION.md). Headline (k = 5 → 10):
answer accuracy 56 % → 75 %, unanswerable correctly declined 4/4 in both, answer-in-context
62 % → 94 %, answers with misattributed content 0/9 → 2/15 (both passed verification).

`data/evaluation/questions.json`: 20 questions, each with expected answer, expected source
(file + page), key-fact patterns and an `answerable` flag; 4 unanswerable.

| Metric (required by PS-01) | Definition |
|---|---|
| Answer accuracy | Share of answerable questions answered correctly. |
| Retrieval hit rate @k | Share of answerable questions where the expected file + page is among the top-k chunks. |
| Refusal accuracy | Share of unanswerable questions correctly declined; also report false refusals on answerable ones. |

Results are written by `evaluation/` scripts to `evaluation/results/` and summarized in
`docs/EVALUATION.md` — only real, reproducible numbers.
