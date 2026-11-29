"""Retrieval evaluation (no LLM calls): hit@k, MRR, answer-in-context@k and the gate threshold.

Two retrieval metrics, because they can disagree:
- page hit@k: an expected (file, page) is among the top-k chunks. Coarse: a page can hold
  several chunks, and the retrieved one may not contain the answer.
- answer-in-context@k: every key fact of the expected answer occurs in the text of the top-k
  chunks, i.e. the LLM was actually given the answer. This bounds achievable accuracy.

Run from the repository root after indexing the sample documents:
    python evaluation/evaluate_retrieval.py

Outputs evaluation/results/retrieval.json and prints a summary.
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from metrics import (  # noqa: E402
    RESULTS_DIR,
    first_hit_rank,
    hit_at_k,
    key_facts_matched,
    load_questions,
    mean_reciprocal_rank,
)

from app.api.dependencies import get_retrieval_service  # noqa: E402
from app.core.config import get_settings  # noqa: E402

MAX_K = 10
THRESHOLDS = [0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60]


def main() -> None:
    settings = get_settings()
    retrieval = get_retrieval_service()
    questions = load_questions()
    rows = []
    for q in questions:
        result = retrieval.retrieve(q["question"], top_k=MAX_K)
        retrieved = [(c.file_name, c.page_number) for c in result.chunks]
        context_k = None  # smallest k whose top-k text contains every key fact
        if q["answerable"]:
            for k in range(1, len(result.chunks) + 1):
                text = " ".join(c.text for c in result.chunks[:k])
                matched, total = key_facts_matched(text, q["key_facts"])
                if matched == total:
                    context_k = k
                    break
        rows.append({
            "id": q["id"],
            "answerable": q["answerable"],
            "best_similarity": result.best_similarity,
            "first_hit_rank": first_hit_rank(retrieved, q["expected_sources"]) if q["answerable"] else None,
            "answer_in_context_k": context_k,
            "top5": [f"{f} p{p}" for f, p in retrieved[:5]],
        })

    answerable = [r for r in rows if r["answerable"]]
    unanswerable = [r for r in rows if not r["answerable"]]
    ranks = [r["first_hit_rank"] for r in answerable]
    summary = {
        "settings": {"embedding_model": settings.embedding_model, "chunk_size": settings.chunk_size,
                     "chunk_overlap": settings.chunk_overlap, "configured_top_k": settings.top_k,
                     "min_similarity": settings.retrieval_min_similarity},
        "n_answerable": len(answerable),
        "n_unanswerable": len(unanswerable),
        "hit_at_k": {f"@{k}": round(hit_at_k(ranks, k), 3) for k in (1, 3, 5, 10)},
        "mrr_at_10": round(mean_reciprocal_rank(ranks), 3),
        "answer_in_context_at_k": {
            f"@{k}": round(hit_at_k([r["answer_in_context_k"] for r in answerable], k), 3) for k in (1, 3, 5, 10)
        },
        # Gate sweep: what each threshold would do to answerable vs unanswerable questions.
        "gate_sweep": [
            {
                "threshold": t,
                "answerable_wrongly_gated": sum(r["best_similarity"] < t for r in answerable),
                "unanswerable_gated": sum(r["best_similarity"] < t for r in unanswerable),
            }
            for t in THRESHOLDS
        ],
    }

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out = RESULTS_DIR / "retrieval.json"
    out.write_text(json.dumps({"summary": summary, "questions": rows}, indent=2), encoding="utf-8")

    print(f"Answerable questions: {len(answerable)}   Unanswerable: {len(unanswerable)}")
    print("Retrieval hit rate (expected file+page in top-k): " +
          "  ".join(f"{k}={v:.0%}" for k, v in summary["hit_at_k"].items()) + f"   MRR@10={summary['mrr_at_10']}")
    print("Answer-in-context (all key facts in top-k chunk text):    " +
          "  ".join(f"{k}={v:.0%}" for k, v in summary["answer_in_context_at_k"].items()))
    print("\nPer question (rank of first expected page, smallest k containing the answer, best similarity):")
    for r in rows:
        rank = r["first_hit_rank"] if r["answerable"] else "-"
        ctx = r["answer_in_context_k"] if r["answerable"] else "-"
        print(f"  {r['id']}  answerable={str(r['answerable']):5s}  page_rank={str(rank):>4s}  "
              f"answer_k={str(ctx):>4s}  best_sim={r['best_similarity']:.3f}")
    print("\nEvidence gate sweep (questions with best similarity below threshold are declined without the LLM):")
    for g in summary["gate_sweep"]:
        print(f"  t={g['threshold']:.2f}: answerable wrongly declined {g['answerable_wrongly_gated']}/{len(answerable)}, "
              f"unanswerable declined {g['unanswerable_gated']}/{len(unanswerable)}")
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main()
