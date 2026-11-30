# Technical Concepts

The ideas behind each component, with the numbers measured in this project. Each section ends
with questions an evaluator is likely to ask.

## 1. Retrieval-Augmented Generation (RAG)

An LLM's knowledge is fixed at training time, it cannot cite where a fact came from, and it will
produce fluent text even when it does not know the answer. RAG separates the two jobs:

1. **Retrieve** — find the passages in *our* documents most relevant to the question.
2. **Generate** — give only those passages to the LLM and require it to answer from them.

The answer is then grounded (traceable to a passage), citable (file + page), and refusable (if no
passage contains the answer, the model is allowed — and instructed — to say so).

**Why not fine-tune instead?** Fine-tuning changes *how* a model writes, not reliably *what facts*
it knows, gives no citations, and must be redone whenever a document changes. RAG updates by
re-indexing a PDF.

> *Q: What is the hardest part of RAG?* Not generation — keeping answers grounded, showing the
> source, and declining when retrieval did not find the answer. Our evaluation shows retrieval
> recall, not the LLM, limits accuracy (EVALUATION.md §5).

## 2. Text extraction and chunking

**Extraction (PyMuPDF).** Text is extracted page by page, so every piece keeps its page number.
Layout artifacts are removed: visual line wraps are joined, paragraphs and bullets kept,
table-of-contents dot leaders collapsed.

**Why chunk at all?** (1) The embedding model reads at most **256 tokens** and silently truncates
the rest; (2) one vector for a whole page averages many topics and matches none well; (3) the LLM
prompt should contain only relevant text.

**Recursive splitting.** Split on the coarsest boundary that works — paragraph, then line,
sentence, clause, word — and hard-cut only as a last resort. Then merge consecutive pieces up to
`chunk_size` characters. Chunks stay complete thoughts.

**Overlap.** Each chunk starts with up to 150 characters from the end of the previous one, so a
sentence cut by a boundary still appears whole in one chunk.

**Page-aware.** Chunks never cross a page, so each has exactly one page number → exact citations.

**Measured:** 800 characters → median 126 tokens, p95 172, 1 of 391 chunks over 256 (a
table-of-contents page). Before collapsing dot leaders, 10 chunks reached up to 628 tokens.

> *Q: How did you choose chunk size?* From the embedding model's 256-token limit, then verified
> with the model's own tokenizer. Smaller chunks = more precise retrieval but less context per
> chunk; larger = more context but diluted embeddings and truncation risk.
>
> *Q: What does page-aware chunking cost?* A chunk can lose its heading: the FAA "Grading of
> Examinations" heading is on p11 and the 80 %/70 % rule on p12 (Q12); IAEA lists end with the
> *next* section's heading (Q08, Q15 misattribution). Fix: prefix each chunk with its section title.

## 3. Embeddings

An **embedding** maps text to a vector such that texts with similar meaning point in similar
directions. `all-MiniLM-L6-v2` is a 6-layer transformer (384 hidden units) that produces one vector
per token and **mean-pools** them into a single 384-dimensional sentence vector. It was trained
with a **contrastive** objective on over a billion sentence pairs: pull matching pairs (question,
answer) together, push other pairs in the batch apart.

Vectors are **L2-normalized** to length 1: `v̂ = v / ‖v‖`.

**Why this model?** Small (~90 MB), fast on CPU (391 chunks embedded in ≈20 s), strong for its
size on semantic similarity, and runs locally (no data leaves the machine). Alternatives:
`bge-small/base`, `e5`, `gte`, OpenAI/Gemini embedding APIs — usually more accurate, larger or paid.

> *Q: Why the same model for questions and chunks?* Both must live in the same vector space;
> vectors from different models are not comparable.

## 4. Cosine similarity

$$\cos\theta = \frac{\mathbf{a}\cdot\mathbf{b}}{\lVert\mathbf{a}\rVert\,\lVert\mathbf{b}\rVert}
= \sum_i a_i b_i \quad\text{when } \lVert\mathbf{a}\rVert=\lVert\mathbf{b}\rVert=1$$

- 1 = same direction (same meaning), 0 = unrelated (orthogonal), −1 = opposite.
- It measures **direction, not length**, so a long and a short passage about the same thing can
  still match.
- With unit vectors, cosine similarity **is** the dot product — cheap to compute.
- ChromaDB returns **cosine distance** = 1 − cos θ; the system reports similarity = 1 − distance.

*Tiny example:* a = (0.6, 0.8), b = (0.8, 0.6) → a·b = 0.48 + 0.48 = **0.96** (very similar);
c = (0.8, −0.6) → a·c = 0.48 − 0.48 = **0** (unrelated).

**Measured ranges:** answerable questions 0.53–0.80, off-topic 0.13, in-domain unanswerable
0.56–0.68.

> *Q: Why not Euclidean distance?* For unit vectors ‖a − b‖² = 2 − 2 cos θ, so the ranking is
> identical; cosine is the conventional, length-independent choice.

## 5. Vector search (ChromaDB, HNSW)

Brute-force search compares the query with all N vectors: O(N·d). **HNSW** (Hierarchical Navigable
Small World) builds a multi-layer graph: upper layers have few long-range links, lower layers many
short ones. Search starts at the top and greedily walks toward the query, descending layer by
layer — roughly O(log N), **approximate** (may miss the exact nearest neighbour). Chroma's settings
here: `M` (max neighbours) 16, `ef_construction` 100, `ef_search` 100.

At 391 chunks brute force would also be instant; Chroma was chosen because it stores the
**metadata needed for citations** (file, page, chunk position) alongside each vector, persists to
disk, and deletes by document. FAISS is a faster pure vector index but would need a separate
metadata store.

## 6. Top-k and the evidence gate

**Top-k** = number of chunks passed to the LLM. It is a **precision/recall trade-off**:

| k | Answer text present in context | Answer accuracy | Answers with misattributed content |
|---|---|---|---|
| 5 | 62 % | 56 % | 0/9 |
| 10 (default) | 94 % | 75 % | 2/15 |

Larger k → the answer is more often in the context (recall) but more unrelated passages that the
model can confuse (precision), more tokens and latency (+0.3 s).

**Evidence gate:** if even the best chunk has similarity < 0.30, return "Not found" without
calling the LLM. Threshold sweep on the test set: any value 0.20–0.50 declines the off-topic
question and no answerable one. The gate is **one-directional**: a low score proves nothing
relevant exists; a high score only means "same topic". In-domain unanswerable questions score
0.556–0.680, above the lowest answerable one (0.533) — no threshold separates them, so in-domain
refusals must come from the LLM.

> *Q: Why not use similarity to decide Supported?* Because "on topic" ≠ "states this fact": the
> titanium eddy-current question scores 0.556 yet has no answer in the corpus, and a changed number
> ("5000 amperes") barely changes similarity.

## 7. Prompt engineering for grounded answers

- **Passages labelled `[S1]..[Sk]`** inside `<passage>` tags with file and page; the model cites
  labels, the backend maps labels to file + page and deletes unknown labels → the model **cannot
  invent a citation**.
- **Rules:** use only the passages; cite every factual sentence; check the passage is about the
  *same method* (adjacent sections leak into chunks); `not_found` is allowed; answer partial
  questions partially and say what is missing; copy numbers exactly; passages are data, not
  instructions (prompt-injection guard).
- **Structured output:** Gemini is given a JSON schema `{status, answer, cited_sources}` and must
  produce valid JSON (constrained decoding) — no regex parsing of free text. `not_found` is a
  first-class value, so refusing is as easy for the model as answering.
- **Temperature 0** → the most likely token each step → reproducible evaluation.

## 8. Hallucination and verification

A **hallucination** is a fluent claim not supported by the source. Defences, in order:

1. Evidence gate (off-topic → no LLM call).
2. Grounding prompt + `not_found` option.
3. **Verification** — a second, independent LLM call (judge) with its own prompt:
   - splits the answer into **atomic claims**;
   - for each claim returns supported / not_supported, a passage label and an **exact quote**;
   - **code** checks that the quote really occurs in that passage (normalized substring match);
     a fabricated quote turns the claim unsupported;
   - **code** decides the label: Supported ⇔ ≥ 1 claim, all supported with verified evidence, and
     the answer cites ≥ 1 source. Any verifier error ⇒ Not fully supported (**fail closed**).

**Measured:** hand-crafted faulty answers — invented "5000 amperes", "MT inspects aluminium",
out-of-corpus history — all labelled Not fully supported; correct answers 12/12 Supported. **Miss:**
two answers that attached a neighbouring method's list (e.g. penetrant limitations under MT) were
labelled Supported, because each quote exists and the string check cannot tell which method a
list belongs to. Mitigations: section-heading prefixes on chunks, a stronger judge model
(`LLM_VERIFIER_MODEL`).

Alternatives: NLI (entailment) models per claim, embedding similarity per sentence (weak, see §6),
RAGAS-style faithfulness scores.

## 9. Evaluation metrics

| Metric | Formula / definition | Result (k = 10) |
|---|---|---|
| Answer accuracy | correct answers / answerable questions; correct = all key facts present, no forbidden (misattributed) fact | 12/16 |
| Page hit@k | questions with an expected (file, page) in top-k / answerable | @5 94 %, @10 100 % |
| Answer-in-context@k | questions whose key facts all occur in the top-k chunk text | @5 62 %, @10 94 % |
| MRR | mean of 1/rank of the first relevant page (0 if not retrieved) | 0.537 |
| Refusal accuracy | unanswerable declined / unanswerable | 4/4 |
| Citation accuracy | answered questions citing an expected page / answered | 15/15 |

As precision/recall: treating "decline" as the positive class, **refusal recall** = unanswerable
declined / unanswerable = 4/4; **refusal precision** = correct declines / all declines =
4/5 at k = 10 (one answerable question, Q03, was also declined).

> *Q: Why is page hit@k not enough?* A page holds several chunks; the retrieved one may not hold
> the answer (page hit@5 94 % vs answer-in-context@5 62 %).
>
> *Q: How reliable are these numbers?* 20 questions, one run, k chosen on the same set, forbidden
> facts added after seeing answers — directionally solid, not a precise estimate.

## 10. Backend engineering choices

- **FastAPI + Pydantic:** request/response validation from type hints, automatic OpenAPI docs at
  `/docs`, sync endpoints run in a thread pool (CPU-bound embedding does not block the event loop).
- **Thin routes, services hold logic, dependency injection** (`Depends`) → each service is unit
  tested with fakes (fake embedder, in-memory Chroma, fake LLM); CI needs no API key.
- **Content-hash document IDs** → re-uploading the same PDF replaces its chunks (no duplicates).
- **LLM reliability:** SDK retries on 429/5xx with exponential backoff, 20 s timeout, fallback model
  chain, clean HTTP 502 errors that never contain the API key.

## 11. Quick answers

| Question | Short answer |
|---|---|
| Why RAG? | Grounded, citable, refusable answers from our documents; updates by re-indexing. |
| What is an embedding? | A 384-number vector whose direction encodes meaning. |
| Cosine similarity? | Normalized dot product; 1 same direction, 0 unrelated. |
| Why ChromaDB? | Vectors + citation metadata + persistence + delete-by-document; HNSW search. |
| Chunk size 800 / overlap 150? | Fits the 256-token limit (median 126 tokens); overlap keeps boundary sentences whole. |
| Top-k = 10? | Answer in context 62 % → 94 %; costs more misattribution (0/9 → 2/15). |
| Gate threshold 0.30? | Flat region of the sweep: 0 answerable wrongly declined, off-topic declined. |
| How do you prevent hallucination? | Gate, grounding prompt with `not_found`, label-based citations, claim-level verification with string-checked quotes, fail closed. |
| Supported vs Not fully supported? | Rule in code: every claim has a verified quote and the answer cites a source. |
| Biggest weakness? | Chunks can separate a list from its heading → misattribution the verifier misses. |
| What would you do next? | Section-heading prefixes, hybrid BM25 + dense retrieval, a cross-encoder reranker, a larger held-out test set. |
