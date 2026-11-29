"""Pure metric functions for the PS-01 evaluation (no I/O, no model calls; unit-tested in CI)."""

import json
import re
import statistics
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
QUESTIONS_PATH = REPO_ROOT / "data" / "evaluation" / "questions.json"
RESULTS_DIR = REPO_ROOT / "evaluation" / "results"


def load_questions(path: Path = QUESTIONS_PATH) -> list[dict]:
    return json.loads(path.read_text(encoding="utf-8"))["questions"]


def key_facts_matched(answer: str, key_facts: list[list[str]]) -> tuple[int, int]:
    """(groups satisfied, total groups). A group is satisfied if any regex alternative matches."""
    text = answer.lower()
    matched = sum(any(re.search(alt, text, re.IGNORECASE) for alt in group) for group in key_facts)
    return matched, len(key_facts)


def forbidden_facts_found(answer: str, forbidden: list[str]) -> list[str]:
    """Patterns that must NOT appear (e.g. a neighbouring method's limitations)."""
    return [f for f in forbidden if re.search(f, answer, re.IGNORECASE)]


def is_correct_answer(status: str, answer: str, key_facts: list[list[str]], forbidden: list[str] = ()) -> bool:
    """Correct = answered, every key-fact group present, and no forbidden (misattributed) fact."""
    if status != "answered":
        return False
    matched, total = key_facts_matched(answer, key_facts)
    return matched == total and not forbidden_facts_found(answer, list(forbidden))


def first_hit_rank(retrieved: list[tuple[str, int]], expected: list[dict]) -> int | None:
    """1-based rank of the first retrieved (file, page) that is an expected source, else None."""
    targets = {(e["file_name"], e["page"]) for e in expected}
    for rank, item in enumerate(retrieved, start=1):
        if tuple(item) in targets:
            return rank
    return None


def hit_at_k(ranks: list[int | None], k: int) -> float:
    return sum(r is not None and r <= k for r in ranks) / len(ranks) if ranks else 0.0


def mean_reciprocal_rank(ranks: list[int | None]) -> float:
    return sum(1 / r for r in ranks if r) / len(ranks) if ranks else 0.0


def cites_expected_source(sources: list[dict], expected: list[dict]) -> bool:
    targets = {(e["file_name"], e["page"]) for e in expected}
    return any((s["file_name"], s["page_number"]) in targets for s in sources)


def rate(numerator: int, denominator: int) -> str:
    return f"{numerator}/{denominator} ({numerator / denominator:.0%})" if denominator else "n/a"


def latency_summary(values_ms: list[float]) -> dict:
    if not values_ms:
        return {}
    ordered = sorted(values_ms)
    return {
        "mean_s": round(statistics.mean(ordered) / 1000, 2),
        "median_s": round(statistics.median(ordered) / 1000, 2),
        "max_s": round(ordered[-1] / 1000, 2),
    }
