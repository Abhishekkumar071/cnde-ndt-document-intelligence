# Evaluation

All numbers below come from running the scripts in `evaluation/` on 2026-11-30 (results files
in `evaluation/results/`, regenerated on each run). Nothing here is estimated.

## 1. Setup

| Item | Value |
|---|---|
| Corpus | 5 public NDT PDFs, 96 pages, 391 chunks (`data/sample_documents/`) |
| Chunking | 800 characters, 150 overlap, never across pages |
| Embeddings | `sentence-transformers/all-MiniLM-L6-v2`, cosine similarity, ChromaDB |
| Evidence gate | best similarity < 0.30 → decline without calling the LLM |
| LLM (generation and verification) | `gemini-3.5-flash-lite`, temperature 0, `thinking_level=low` |
| Test set | 20 questions (`data/evaluation/questions.json`): 16 answerable, 4 unanswerable |

`gemini-3.5-flash` (the configured default) returned 504/503 for the whole evaluation window
(01:30–02:30 IST), so the runs used `gemini-3.5-flash-lite` via the `LLM_MODEL` override.

**Test set construction.** Every expected answer and page was taken from the extracted PDF text.
Questions cover all 5 documents, include exact numbers (0.047 inch, 50 kHz, 1 1/4 rem, 80/70 %,
20/25), lists, and a flattened table (Q13). The unanswerable questions were verified by searching
all documents for their key terms (no hits); three are in-domain NDT questions (U01–U03), one of
them a deliberate hard negative (U03: ISO 9712 is named and the FAA table gives eddy current
hours, but not for ISO 9712 Level 3), and one is off-topic (U04).

**Dataset correction (after the runs).** The k = 10 run answered Q12 from IAEA TCS-26 p49, which
states the same 70 % / 80 % rule (PCN scheme); the dataset had listed only FAA p12. IAEA p49 was
added as a valid source and the saved answers were re-scored without new LLM calls
(`evaluate_answers.py --rescore`). This changed k = 10 citation accuracy from 14/15 to 15/15 and
page hit@10 from 94 % to 100 %; no answer changed.

**Scoring tightened (after the runs).** Reading the k = 10 answers showed that Q08 (MT
limitations) also listed liquid penetrant limitations, yet passed key-fact scoring because the
required facts were present. `forbidden_facts` (neighbouring-method list items that must not
appear) were added to Q08 and Q15 and both runs re-scored. This lowered k = 10 answer accuracy
from 13/16 to 12/16. Because these were written after seeing the answers, they are post-hoc.

## 2. Metrics

| Metric (PS-01) | Definition |
|---|---|
| **Answer accuracy** | Answerable question answered, every *key-fact group* of the expected answer appears in it (case-insensitive regex alternatives, e.g. `1 ?1/4 \| 1\.25`), and no *forbidden fact* appears (content of a neighbouring NDT method misattributed to the one asked about). Strict: an accurate but incomplete list counts as wrong. |
| Misattributed content | Answered question contains a forbidden fact. Defined for Q08 and Q15 **after** the first k = 10 run revealed the failure (post-hoc; see §1). |
| **Right source retrieved** | *Page hit@k*: an expected (file, page) is among the top-k chunks. *Answer-in-context@k*: every key fact occurs in the text of the top-k chunks, i.e. the LLM was actually shown the answer. |
| **Citation accuracy** | Answered question cites at least one expected (file, page). |
| **Unanswerable correctly declined** | Unanswerable question returns `not_found` (by the gate or by the LLM). |
| False refusals | Answerable question returns `not_found`. |
| Verification agreement | Share of correct answers labelled Supported; share of wrong answers labelled Not fully supported. |

## 3. Retrieval (no LLM) — `python evaluation/evaluate_retrieval.py`

| k | Page hit@k | Answer-in-context@k |
|---|---|---|
| 1 | 31 % | 31 % |
| 3 | 69 % | 56 % |
| 5 | 94 % | **62 %** |
| 10 | 100 % | **94 %** |

MRR@10 (page level) = 0.537.

Page hit@k overstates retrieval quality: a page holds several chunks, and the retrieved one is
often not the one with the answer (Q03, Q04, Q14: right page at rank 2–3, answer chunk at rank 7–8).
**With top-k = 5, only 10 of 16 questions give the LLM the answer at all**, which caps accuracy.

**Evidence-gate threshold sweep**

| Threshold | Answerable wrongly declined | Unanswerable declined |
|---|---|---|
| 0.20 – 0.50 | 0/16 | 1/4 (the off-topic question, similarity 0.129) |
| 0.55 | 1/16 | 1/4 |
| 0.60 | 2/16 | 3/4 |

The lowest answerable question scores 0.533 (Q03); the in-domain unanswerable questions score
0.556–0.680. **The two distributions overlap, so no similarity threshold can separate them** —
the gate can only remove off-topic questions, and in-domain refusals must come from the LLM.
0.30 lies in the flat, safe region (no false refusals, off-topic declined).

## 4. End to end — `python evaluation/evaluate_answers.py`

| Metric | top-k = 5 (configured) | top-k = 10 |
|---|---|---|
| **Answer accuracy** | 9/16 (56 %) | **12/16 (75 %)** |
| **Answers with misattributed content** | **0/9 (0 %)** | **2/15 (13 %)** |
| False refusals | 7/16 (44 %) | 1/16 (6 %) |
| **Unanswerable correctly declined** | 4/4 (100 %) — 3 LLM, 1 gate | 4/4 (100 %) — 3 LLM, 1 gate |
| Citation accuracy (answered) | 9/9 (100 %) | 15/15 (100 %) |
| Correct answers labelled Supported | 9/9 | 12/12 |
| Wrong answers labelled Not fully supported | — (no wrong answers) | **0/3** |
| Latency per answered question (mean) | 2.8 s | 3.1 s |
| Errors | 0 | 0 |

**top-k is a precision/recall trade-off.** Doubling it raised accuracy from 56 % to 75 % and cut
false refusals from 7 to 1, without making the model answer any unanswerable question — but 2 of
15 answers now mix in a neighbouring method's list (0 of 9 at k = 5), and verification labelled
both Supported. More context means more opportunities for the heading-loss misattribution.

### Per question

| ID | Question | Expected source | Page rank | Answer in top-k | k = 5 | k = 10 |
|---|---|---|---|---|---|---|
| Q01 | What are the three methods of ultrasonic testing? | NASA 1422 p1 | 5 | 10 | ❌ declined (LLM) | ✅ Supported (1/1) |
| Q02 | What is the smallest defect size that the pulse-echo method regularly reveals? | NASA 1422 p5 | 1 | 1 | ✅ Supported (1/1) | ✅ Supported (1/1) |
| Q03 | Which ultrasonic frequency is more effective for solid rocket propellants? | NASA 1422 p4 | 2 | 7 | ❌ declined (LLM) | ❌ declined (LLM) |
| Q04 | Which coupling medium has been the best for ultrasonic testing of spacecraft materials, and why? | NASA 1422 p3 | 3 | 7 | ❌ declined (LLM) | ✅ Supported (2/2) |
| Q05 | What is the allowable radiation dose for personnel working with x-ray radiography? | NASA 1423 p2 | 1 | 1 | ✅ Supported (1/1) | ✅ Supported (1/1) |
| Q06 | What types of defects has radiographic testing been used to identify at MSFC? | NASA 1423 p3 | 2 | 2 | ✅ Supported (1/1) | ✅ Supported (1/1) |
| Q07 | What are the disadvantages of radiographic testing? | NASA 1423 p4; IAEA TCS-26 p24 | 3 | 3 | ✅ Supported (13/13) | ✅ Supported (10/10) |
| Q08 | What are the limitations of magnetic particle testing? | NASA 1425 p3; IAEA TCS-26 p20 | 4 | 5 | ✅ Supported (7/7) | ❌ Supported (11/11) — includes penetrant limitations |
| Q09 | At what angle between the magnetic field and a discontinuity do magnetic particle tests give the best results? | NASA 1425 p2 | 2 | 2 | ✅ Supported (1/1) | ✅ Supported (1/1) |
| Q10 | How long should personnel wait in a darkened area before performing fluorescent magnetic particle testing? | NASA 1425 p3 | 1 | 1 | ✅ Supported (1/1) | ✅ Supported (1/1) |
| Q11 | How often should Level III NDI personnel be recertified? | FAA AC 65-31B p12 | 1 | 1 | ✅ Supported (1/1) | ✅ Supported (1/1) |
| Q12 | What minimum grades are required on NDI qualification examinations? | FAA AC 65-31B p12; IAEA TCS-26 p49 | 7 | 7 | ❌ declined (LLM) | ✅ Supported (2/2) |
| Q13 | How many hours of classroom training are required for Level I ultrasonic inspection? | FAA AC 65-31B p9 | 1 | 1 | ✅ Supported (1/1) | ✅ Supported (1/1) |
| Q14 | What vision requirement must NDI personnel meet? | FAA AC 65-31B p10 | 3 | 8 | ❌ declined (LLM) | ✅ Supported (1/1) |
| Q15 | What are the limitations of liquid penetrant testing? | IAEA TCS-26 p18 | 4 | >10 | ❌ declined (LLM) | ❌ Supported (4/4) |
| Q16 | What are the limitations of eddy current testing? | IAEA TCS-26 p21 | 4 | 2 | ❌ declined (LLM) | ❌ Supported (1/1) |
| U01 | What is the recommended frequency for eddy current testing of titanium? | — (unanswerable) | — | — | ✅ declined (LLM) | ✅ declined (LLM) |
| U02 | What is the minimum radiographic film density required by ASTM E1742? | — (unanswerable) | — | — | ✅ declined (LLM) | ✅ declined (LLM) |
| U03 | How many hours of classroom training does ISO 9712 require for a Level 3 eddy current inspector? | — (unanswerable) | — | — | ✅ declined (LLM) | ✅ declined (LLM) |
| U04 | Who won the cricket world cup? | — (unanswerable) | — | — | ✅ declined (gate) | ✅ declined (gate) |

## 5. Error analysis

| Case | What happened | Root cause |
|---|---|---|
| False refusals at k = 5 (Q01, Q03, Q04, Q12, Q14, Q15, Q16) | Model replied `not_found` | For 6 of 7 the answer text was **not** in the 5 passages given to the model — refusing was the correct grounded behaviour. Retrieval, not generation, was the bottleneck. |
| **Q08 at k = 10 — misattribution not caught** | MT limitations answer also lists liquid penetrant limitations ("not applicable to porous material", "require access for pre- and post-cleaning") from IAEA p18; labelled Supported (11/11). At k = 5 the same question was answered cleanly from NASA 1425 p3. | Same heading-loss cause as Q15: the p18 chunk holds the penetrant list followed by the heading "2.3 MAGNETIC PARTICLE TESTING". |
| **Q15 at k = 10 — hallucination not caught by verification** | Answer gives *visual inspection's* limitations ("surface only, good lighting, good eyesight", IAEA p16) as liquid penetrant limitations; verifier labelled it Supported (4/4). | The p16 chunk ends with the heading "2.2 LIQUID PENETRANT TESTING", so a list belonging to the previous section looks like penetrant content (the heading-loss problem in ARCHITECTURE.md §5). The verifier's quotes really exist, so the string check passes; the judge (flash-lite) missed the subject mismatch. |
| Q16 at k = 10 — incomplete, not wrong | "Applicable only to conducting materials [S6]" is correct but lists 1 of 4 limitations. | Strict key-fact scoring counts incompleteness as wrong; verification correctly says the one claim is supported. |
| Q03 — refusal with the answer in context (k = 10) | The 50 kHz sentence was passage 7 of 10; model declined. | Model-side miss (flash-lite at low thinking). |
| Q12 — FAA answer chunk ranked 11th | "Grading of Examinations" heading is on p11, the 80 %/70 % sentence starts p12. At k = 10 the system answered from IAEA p49 (same rule) instead. | Cost of never chunking across pages: exact citations, but the chunk loses its heading. |

## 6. Limitations of this evaluation

- **Small test set** (20 questions); one percentage point ≈ 0.06 questions. Differences of one
  question are noise.
- **top-k = 10 was chosen on the same questions it is evaluated on** — there is no held-out set,
  so 75 % is optimistic. The direction of the effect (answer-in-context 62 % → 94 %) is the robust
  finding.
- Forbidden facts were added after seeing the k = 10 answers; they make scoring stricter (Q08 at
  k = 10 went from counted-correct to wrong) but were not written blind.
- Single run per setting; temperature 0 makes runs close to deterministic but not guaranteed.
- `gemini-3.5-flash-lite` was used because the default model was unavailable; a stronger model
  may refuse less and verify better.
- Key-fact scoring is automatic and strict; per-question answers are in `evaluation/results/answers*.md`
  for manual review.

## 7. Conclusions and next steps

1. **Retrieval recall is the main limit.** Raising top-k from 5 to 10 is the cheapest fix
   (+19 points answer accuracy, +0.3 s latency, no new refusal errors) **but raises
   misattribution from 0/9 to 2/15 answers**. The project uses k = 10 (more questions answered);
   k = 5 is the conservative choice when a wrong answer is costlier than a refusal.
2. **Heading loss causes a retrieval miss (Q12) and both undetected misattributions (Q08, Q15).**
   Prefixing each chunk with its section heading addresses all three, and would make the
   k = 10 trade-off unnecessary.
3. Hybrid BM25 + semantic retrieval should help exact-term questions (Q01 "three methods",
   Q03 "50 kHz") whose answer chunks are near-ties in embedding space.
4. A stronger or different verifier model (`LLM_VERIFIER_MODEL`) is the direct mitigation for
   missed subject mismatches.

## 8. Reproduce

```bash
cd backend && python -m app.services.ingestion_service ../data/sample_documents   # index corpus
cd .. && python evaluation/evaluate_retrieval.py                                 # retrieval, no LLM
LLM_MODEL=gemini-3.5-flash-lite python evaluation/evaluate_answers.py --delay 3            # k = 5
LLM_MODEL=gemini-3.5-flash-lite TOP_K=10 python evaluation/evaluate_answers.py --delay 3 --tag k10
```
