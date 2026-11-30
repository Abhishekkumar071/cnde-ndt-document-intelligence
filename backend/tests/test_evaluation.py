"""Phase 9 tests: evaluation metric functions and evaluation dataset integrity (no LLM)."""

import re
import sys
from pathlib import Path

import pymupdf
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "evaluation"))

from metrics import (  # noqa: E402
    cites_expected_source,
    first_hit_rank,
    hit_at_k,
    is_correct_answer,
    key_facts_matched,
    load_questions,
    mean_reciprocal_rank,
    rate,
)

QUESTIONS = load_questions()
SAMPLE_DIR = REPO_ROOT / "data" / "sample_documents"


# --- metric functions -------------------------------------------------------------------


def test_key_facts_require_every_group_with_any_alternative():
    facts = [["pulse[- ]echo"], ["through[- ]transmission"], ["pitch[- ]catch"]]
    assert key_facts_matched("Pulse-echo, through transmission and pitch-catch [S1].", facts) == (3, 3)
    assert key_facts_matched("Pulse-echo and pitch-catch.", facts) == (2, 3)


def test_correct_answer_requires_answered_status():
    facts = [["80"], ["70"]]
    assert is_correct_answer("answered", "At least 80 percent, none below 70 percent.", facts)
    assert not is_correct_answer("not_found", "80 70", facts)
    assert not is_correct_answer("answered", "At least 80 percent.", facts)


def test_forbidden_fact_makes_answer_incorrect():
    facts, forbidden = [["ferromagnetic"]], ["porous"]
    assert is_correct_answer("answered", "Only ferromagnetic materials.", facts, forbidden)
    assert not is_correct_answer("answered", "Only ferromagnetic; not for porous material.", facts, forbidden)


def test_first_hit_rank_and_hit_at_k():
    expected = [{"file_name": "a.pdf", "page": 3}, {"file_name": "b.pdf", "page": 1}]
    assert first_hit_rank([("x.pdf", 1), ("b.pdf", 1), ("a.pdf", 3)], expected) == 2
    assert first_hit_rank([("a.pdf", 4)], expected) is None
    ranks = [1, 3, None, 6]
    assert hit_at_k(ranks, 1) == 0.25 and hit_at_k(ranks, 5) == 0.5 and hit_at_k(ranks, 10) == 0.75


def test_mean_reciprocal_rank():
    assert mean_reciprocal_rank([1, 2, None, 4]) == pytest.approx((1 + 0.5 + 0 + 0.25) / 4)
    assert mean_reciprocal_rank([]) == 0.0


def test_cites_expected_source_matches_file_and_page():
    expected = [{"file_name": "a.pdf", "page": 3}]
    assert cites_expected_source([{"file_name": "a.pdf", "page_number": 3}], expected)
    assert not cites_expected_source([{"file_name": "a.pdf", "page_number": 4}], expected)


def test_rate_formatting():
    assert rate(3, 4) == "3/4 (75%)" and rate(0, 0) == "n/a"


# --- dataset integrity (PS-01: 15-20 questions, 3-5 unanswerable) ----------------------


def test_dataset_size_matches_ps01_requirements():
    unanswerable = [q for q in QUESTIONS if not q["answerable"]]
    assert 15 <= len(QUESTIONS) <= 20
    assert 3 <= len(unanswerable) <= 5
    assert len({q["id"] for q in QUESTIONS}) == len(QUESTIONS)


@pytest.mark.parametrize("q", [q for q in QUESTIONS if q["answerable"]], ids=lambda q: q["id"])
def test_answerable_questions_have_valid_sources_and_facts(q):
    assert q["expected_sources"] and q["key_facts"]
    for group in q["key_facts"]:
        for alt in group:
            re.compile(alt)
    for alt in q.get("forbidden_facts", []):
        re.compile(alt)
    assert is_correct_answer("answered", q["expected_answer"], q["key_facts"], q.get("forbidden_facts", [])), (
        "the reference answer must satisfy its own key facts and contain no forbidden fact"
    )


@pytest.mark.parametrize("q", [q for q in QUESTIONS if q["answerable"]], ids=lambda q: q["id"])
def test_expected_pages_exist_in_sample_documents(q):
    for src in q["expected_sources"]:
        path = SAMPLE_DIR / src["file_name"]
        if not path.exists():
            pytest.skip(f"{src['file_name']} not present (not committed to the repository)")
        with pymupdf.open(path) as doc:
            assert 1 <= src["page"] <= doc.page_count


def test_unanswerable_questions_have_no_expected_sources():
    for q in QUESTIONS:
        if not q["answerable"]:
            assert q["expected_sources"] == [] and q["key_facts"] == []
