# Demo Script

About 8 minutes: opening, live demo, results, limitations. Expected results below were observed
in real runs with top-k = 10 and `gemini-3.5-flash-lite` on 2026-11-30.

## 0. Before the call (start by 9:30)

```bash
# Terminal 1 — backend
cd backend
python -m app.services.llm_service          # which Gemini models respond right now?
```

- If `gemini-3.5-flash` is **FAILED** (it returned 504/429 all night) and a lite model is OK, set
  `LLM_MODEL=gemini-3.5-flash-lite` in `backend/.env` — the evaluation numbers were measured with
  that model.
- If every model fails, the demo still works up to retrieval (step 2e) and the evaluation report.

```bash
python -m uvicorn app.main:app --port 8000

# Terminal 2 — frontend
cd frontend
npm run dev                                  # open http://localhost:5173
```

Check in the browser:

- [ ] Header shows the model name in green (not "LLM key missing").
- [ ] Sidebar shows **5 documents, 391 chunks**. If not:
      `python -m app.services.ingestion_service ../data/sample_documents` (≈ 45 s), then reload.
- [ ] Ask one warm-up question (first query loads the embedding model), then reload to clear chat.
- [ ] Tabs ready: `http://localhost:8000/docs`, `docs/EVALUATION.md`, `docs/ARCHITECTURE.md`.
- [ ] Join the Meet before 10:00.

## 1. Opening (≈ 45 s)

> "I chose Problem Statement 01: a question-answering assistant over NDT documents. The goal is
> not just fluent answers — it is answers grounded in the documents, with the file and page they
> came from, that say 'not found' when the documents don't cover the question, and that are
> checked after generation.
>
> **AI tools:** I used Claude Code and Google Antigravity as coding assistants
> *[add any other assistant you used, e.g. for planning]*, and the app uses Google Gemini at
> runtime for answering and verification. I reviewed the design and ran every test and evaluation
> myself.
>
> Stack: React frontend, FastAPI backend, PyMuPDF for extraction, MiniLM sentence embeddings,
> ChromaDB as the vector store, and Gemini."

## 2. Live demo (≈ 5 min)

**a. The corpus** — point at the sidebar.

> "Five public NDT documents — three NASA practices on ultrasonic, radiographic and magnetic
> particle testing, the FAA advisory circular on NDI personnel qualification, and an IAEA training
> course — 96 pages split into 391 chunks. Each chunk keeps its file and page."

**b. A list answer with citations** — ask:

`What are the disadvantages of magnetic particle testing according to NASA?`

Expected: **Supported**, 7 items, one source chip → NASA PT-TE-1425 p3.

- Click the **S#** chip → the source card highlights; show the exact excerpt.
- Click **Open page 3 ↗** → the PDF opens on the cited page.
- Expand **Verification: 7/7 claims supported** → each claim with its quoted evidence.

> "The model only writes labels like S2; the backend maps them to file and page, so it cannot
> invent a citation. A second Gemini call splits the answer into claims and must quote evidence
> for each; my code checks that every quote really exists in that passage, and a rule — not the
> model — decides Supported."

**c. An exact number** — ask:

`What is the allowable radiation dose for personnel working with x-ray radiography?`

Expected: **Supported**, "1 1/4 rem per quarter year", NASA PT-TE-1423 p2.

**d. In-domain but not in the documents** — ask:

`What is the recommended frequency for eddy current testing of titanium?`

Expected: **Not found in documents** — "Related passages were retrieved, but the model found
that they do not contain the answer."

> "This question looks on-topic to the embedding model — similarity 0.56, higher than some
> answerable questions — so similarity alone can't reject it. The LLM refuses because the passages
> don't contain it."

**e. Off-topic** — ask:

`Who won the cricket world cup?`

Expected: **Not found** in ≈ 0.1 s — "best similarity 0.129 is below the threshold, so the LLM was
not called."

> "Two refusal layers: a cheap similarity gate for off-topic questions, and the model's own
> not-found for on-topic questions the documents don't answer."

**f. (Optional) Upload** — upload a PDF from the sidebar → shows chunks indexed; or show
`POST /api/retrieve` in Swagger to display raw retrieved chunks and similarity scores.

## 3. Results (≈ 1 min) — open `docs/EVALUATION.md`

> "I wrote 20 test questions from the PDF text — 16 answerable with expected answer and page,
> 4 unanswerable that I verified appear in no document."

| | top-k 5 | top-k 10 (used) |
|---|---|---|
| Answer accuracy | 9/16 | 12/16 |
| Unanswerable declined | 4/4 | 4/4 |
| Cited the right file + page | 9/9 | 15/15 |
| Answers mixing in another method's content | 0/9 | 2/15 |

> "At top-k 5 the answer wasn't even in the retrieved passages for 6 questions — the model
> correctly refused. Raising top-k to 10 put the answer in context for 94 % of questions, but two
> answers then mixed in a neighbouring method's list, and verification didn't catch it."

## 4. Limitations and next steps (≈ 30 s)

> "The main weakness is chunking: a fixed-size chunk can separate a list from its heading, so
> penetrant limitations can look like magnetic particle content. Next steps: prefix each chunk with
> its section heading, hybrid keyword + semantic retrieval, a stronger verifier model, and a larger
> held-out test set."

## 5. If something goes wrong

| Problem | Do this |
|---|---|
| Answer takes > 20 s or "Request failed (LLM)" | The model is overloaded; the backend falls back automatically. Re-ask, or switch `LLM_MODEL` and restart uvicorn. |
| All LLMs down | Demo retrieval in Swagger (`POST /api/retrieve`) and walk through EVALUATION.md. |
| "Backend unavailable" banner | Backend not running on port 8000. |
| 0 documents | Run the ingestion command in §0. |
| A different answer than expected | Explain it with the verification panel — that is the point of the system. |

**Avoid live:** `What are the limitations of magnetic particle testing?` (without "according to
NASA") — at top-k 10 it mixes in liquid penetrant limitations (EVALUATION.md, Q08). If asked
about it, show it deliberately as the known failure and explain the cause.

## 6. Likely questions

See [TECHNICAL_CONCEPTS.md §11](TECHNICAL_CONCEPTS.md#11-quick-answers). Have ready: cosine
similarity formula, why chunk size 800 / overlap 150, why top-k 10 and what it costs, how the gate
threshold was chosen (sweep), how Supported is decided, and the biggest weakness.
