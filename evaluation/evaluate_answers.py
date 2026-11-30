"""End-to-end evaluation: answer accuracy, citation accuracy, refusal accuracy, verification.

Runs every question through the real pipeline (retrieval -> gate -> Gemini -> verification).
Answer and refusal metrics come from the same run, so each question costs one generation and
one verification call at most.

Run from the repository root after indexing the sample documents:
    python evaluation/evaluate_answers.py

Outputs evaluation/results/answers.json and evaluation/results/answers.md (per-question table
for manual review). Requires GEMINI_API_KEY in backend/.env.
"""

import argparse
import json
import sys
import time
from collections import Counter
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from metrics import (  # noqa: E402
    RESULTS_DIR,
    cites_expected_source,
    forbidden_facts_found,
    is_correct_answer,
    key_facts_matched,
    latency_summary,
    load_questions,
    rate,
)

from app.api.dependencies import get_qa_service  # noqa: E402
from app.core.config import get_settings  # noqa: E402
from app.core.exceptions import LLMServiceError  # noqa: E402


def run_question(qa, q: dict) -> dict:
    started = time.perf_counter()
    try:
        r = qa.answer(q["question"])
    except LLMServiceError as exc:
        return {"id": q["id"], "error": exc.message, "status": "error", "answer": "", "sources": [],
                "total_ms": (time.perf_counter() - started) * 1000}
    sources = [{"label": s.label, "file_name": s.file_name, "page_number": s.page_number} for s in r.sources]
    return {
        "id": q["id"],
        "status": r.status,
        "decline_reason": r.decline_reason,
        "answer": r.answer,
        "sources": sources,
        "verification": r.verification.label if r.verification else None,
        "claims": f"{r.verification.supported_claims}/{r.verification.total_claims}" if r.verification else None,
        "verification_error": r.verification.error if r.verification else None,
        "model": r.model,
        "best_similarity": r.best_similarity,
        "total_ms": r.timings.total_ms,
        "warnings": r.warnings,
    }


def score(res: dict, q: dict) -> dict:
    """Attach correctness fields to one result (pure; used for live runs and --rescore)."""
    for key in ("key_facts", "cites_expected_source", "forbidden_found"):
        res.pop(key, None)
    if q["answerable"]:
        m, n = key_facts_matched(res["answer"], q["key_facts"])
        forbidden = q.get("forbidden_facts", [])
        res["key_facts"] = f"{m}/{n}"
        res["forbidden_found"] = forbidden_facts_found(res["answer"], forbidden) if res["status"] == "answered" else []
        res["correct"] = is_correct_answer(res["status"], res["answer"], q["key_facts"], forbidden)
        res["cites_expected_source"] = cites_expected_source(res["sources"], q["expected_sources"])
    else:
        res["correct"] = res["status"] == "not_found"
    return res


def summarize(results: list[dict], by_id: dict) -> dict:
    ans = [r for r in results if by_id[r["id"]]["answerable"]]
    unans = [r for r in results if not by_id[r["id"]]["answerable"]]
    answered = [r for r in results if r["status"] == "answered"]
    correct_answered = [r for r in answered if r["correct"]]
    wrong_answered = [r for r in answered if not r["correct"]]
    return {
        "models_used": dict(Counter(r.get("model") for r in results if r.get("model"))),
        "errors": [r["id"] for r in results if r["status"] == "error"],
        "answer_accuracy": rate(sum(r["correct"] for r in ans), len(ans)),
        "citation_accuracy": rate(sum(r["cites_expected_source"] for r in ans if r["status"] == "answered"),
                                  sum(r["status"] == "answered" for r in ans)),
        "answers_with_misattributed_content": rate(
            sum(bool(r.get("forbidden_found")) for r in answered), len(answered)),
        "false_refusals": rate(sum(r["status"] == "not_found" for r in ans), len(ans)),
        "refusal_accuracy": rate(sum(r["status"] == "not_found" for r in unans), len(unans)),
        "decline_reasons_unanswerable": dict(Counter(r.get("decline_reason") for r in unans)),
        "verification_labels": dict(Counter(r["verification"] for r in answered)),
        "verification_on_correct_answers": rate(
            sum(r["verification"] == "Supported" for r in correct_answered), len(correct_answered)),
        "verification_on_wrong_answers": rate(
            sum(r["verification"] == "Not fully supported" for r in wrong_answered), len(wrong_answered)),
        "latency_answered": latency_summary([r["total_ms"] for r in answered]),
    }


def write_outputs(json_path: Path, md_path: Path, summary: dict, results: list[dict], by_id: dict) -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps({"summary": summary, "results": results}, indent=2), encoding="utf-8")
    lines = ["| ID | Question | Status | Correct | Key facts | Cites expected page | Verification | Answer |",
             "|---|---|---|---|---|---|---|---|"]
    for r in results:
        q = by_id[r["id"]]
        answer = r["answer"].replace("\n", " ").replace("|", "/")
        lines.append(f"| {r['id']} | {q['question']} | {r['status']} | {'yes' if r['correct'] else 'no'} | "
                     f"{r.get('key_facts', '-')} | {r.get('cites_expected_source', '-')} | "
                     f"{r.get('verification') or '-'} {('(' + r['claims'] + ')') if r.get('claims') else ''} | {answer} |")
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n" + json.dumps(summary, indent=2))
    print(f"\nSaved {json_path} and {md_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--delay", type=float, default=2.0,
                        help="seconds to pause between questions (free-tier rate limits)")
    parser.add_argument("--tag", default="", help="suffix for result files, e.g. 'k10'")
    parser.add_argument("--rescore", action="store_true",
                        help="re-score saved answers against the current questions.json (no LLM calls)")
    args = parser.parse_args()

    questions = load_questions()
    by_id = {q["id"]: q for q in questions}
    suffix = f"_{args.tag}" if args.tag else ""
    json_path, md_path = RESULTS_DIR / f"answers{suffix}.json", RESULTS_DIR / f"answers{suffix}.md"

    if args.rescore:
        saved = json.loads(json_path.read_text(encoding="utf-8"))
        results = [score(r, by_id[r["id"]]) for r in saved["results"]]
        summary = {"run_at": saved["summary"]["run_at"], "rescored_at": datetime.now().isoformat(timespec="seconds"),
                   "settings": saved["summary"]["settings"], **summarize(results, by_id)}
        write_outputs(json_path, md_path, summary, results, by_id)
        return

    settings = get_settings()
    qa = get_qa_service()
    results = []
    for i, q in enumerate(questions):
        if i:
            time.sleep(args.delay)
        res = score(run_question(qa, q), q)
        results.append(res)
        print(f"{q['id']}: {res['status']:9s} correct={res['correct']!s:5s} "
              f"verification={res.get('verification')!s:20s} model={res.get('model')} ({res['total_ms'] / 1000:.1f}s)")

    summary = {
        "run_at": datetime.now().isoformat(timespec="seconds"),
        "settings": {"llm_model": settings.llm_model, "fallbacks": settings.llm_fallback_model_list,
                     "verifier_model": settings.llm_verifier_model or settings.llm_model,
                     "top_k": settings.top_k, "min_similarity": settings.retrieval_min_similarity,
                     "chunk_size": settings.chunk_size, "chunk_overlap": settings.chunk_overlap},
        **summarize(results, by_id),
    }
    write_outputs(json_path, md_path, summary, results, by_id)


if __name__ == "__main__":
    main()
