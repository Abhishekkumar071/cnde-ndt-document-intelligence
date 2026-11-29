"""Answer verification: is every claim in the answer supported by the retrieved passages?

Two stages
----------
1. **LLM judge** (separate call, separate prompt): split the answer into atomic claims and,
   for each one, return a verdict plus an exact evidence quote and the passage label.
2. **Deterministic checks** (no LLM):
   - the evidence quote must actually occur in a retrieved passage (normalized substring
     match), otherwise the claim counts as unsupported — the judge cannot invent evidence;
   - the overall label is a rule, not a model opinion:

        Supported            <=> at least one claim, every claim supported with verified
                                 evidence, and the answer cites at least one source
        Not fully supported  otherwise

Fail closed: if the judge errors, times out or returns no claims, the answer is labelled
Not fully supported with the error recorded — never silently Supported.
"""

import logging
import re

from app.core.exceptions import LLMServiceError
from app.prompts.answer_prompt import source_label
from app.prompts.verification_prompt import VERIFIER_SYSTEM_INSTRUCTION, build_verification_prompt
from app.schemas.chat import ClaimCheck, ClaimJudgement, VerificationResult, VerifierDraft
from app.schemas.retrieval import RetrievedChunk
from app.services.llm_service import LLMService

logger = logging.getLogger(__name__)

SUPPORTED = "Supported"
NOT_FULLY_SUPPORTED = "Not fully supported"
MIN_EVIDENCE_WORDS = 2


def normalize(text: str) -> str:
    """Lowercase, drop [S#] markers and punctuation, collapse whitespace — so quotes match
    passages despite PDF spacing, curly quotes or hyphen variants."""
    text = re.sub(r"\[\s*s\d+\s*\]", " ", text.lower())
    return " ".join(re.sub(r"[^a-z0-9]+", " ", text).split())


def evidence_occurs_in(evidence: str, passage: str) -> bool:
    """True if every fragment of the quote (fragments separated by '...') occurs in the passage."""
    fragments = [normalize(f) for f in re.split(r"\.\.\.|…", evidence)]
    fragments = [f for f in fragments if f]
    if not fragments or sum(len(f.split()) for f in fragments) < MIN_EVIDENCE_WORDS:
        return False
    norm_passage = normalize(passage)
    return all(f in norm_passage for f in fragments)


def check_claim(judgement: ClaimJudgement, chunks: list[RetrievedChunk]) -> ClaimCheck:
    by_label = {source_label(c.rank): c for c in chunks}
    label = judgement.source_label.strip().upper().strip("[]") or None

    if judgement.verdict != "supported":
        return ClaimCheck(claim=judgement.claim, supported=False, source_label=None,
                          evidence="", evidence_verified=False)

    if label in by_label and evidence_occurs_in(judgement.evidence, by_label[label].text):
        return ClaimCheck(claim=judgement.claim, supported=True, source_label=label,
                          evidence=judgement.evidence, evidence_verified=True)

    # The judge may name the wrong passage; accept the quote if it occurs in another one.
    for other, chunk in by_label.items():
        if evidence_occurs_in(judgement.evidence, chunk.text):
            return ClaimCheck(claim=judgement.claim, supported=True, source_label=other,
                              evidence=judgement.evidence, evidence_verified=True,
                              note=f"Evidence found in {other}, not in {label or 'the named passage'}")

    return ClaimCheck(claim=judgement.claim, supported=False, source_label=label,
                      evidence=judgement.evidence, evidence_verified=False,
                      note="Judge marked this supported, but its quoted evidence does not occur in any passage")


def decide_label(claims: list[ClaimCheck], has_citations: bool) -> tuple[str, str]:
    supported = sum(c.supported for c in claims)
    if not claims:
        return NOT_FULLY_SUPPORTED, "The verifier found no checkable claims in the answer."
    if supported < len(claims):
        return NOT_FULLY_SUPPORTED, f"{len(claims) - supported} of {len(claims)} claims are not supported by the retrieved passages."
    if not has_citations:
        return NOT_FULLY_SUPPORTED, "All claims match the passages, but the answer cites no source."
    return SUPPORTED, f"All {len(claims)} claims are supported by quoted evidence from the retrieved passages."


class VerificationService:
    def __init__(self, llm: LLMService):
        self.llm = llm

    def verify(self, question: str, answer: str, chunks: list[RetrievedChunk], has_citations: bool) -> VerificationResult:
        try:
            result = self.llm.generate_json(
                system=VERIFIER_SYSTEM_INSTRUCTION,
                prompt=build_verification_prompt(question, answer, chunks),
                schema=VerifierDraft,
            )
        except LLMServiceError as exc:
            logger.warning("Verification failed, labelling answer '%s': %s", NOT_FULLY_SUPPORTED, exc.message)
            return VerificationResult(
                label=NOT_FULLY_SUPPORTED,
                reason="Verification could not be completed, so the answer is not marked as supported.",
                supported_claims=0, total_claims=0, claims=[], error=exc.message,
            )

        claims = [check_claim(j, chunks) for j in result.parsed.claims]
        label, reason = decide_label(claims, has_citations)
        return VerificationResult(
            label=label,
            reason=reason,
            supported_claims=sum(c.supported for c in claims),
            total_claims=len(claims),
            claims=claims,
            model=result.model,
            latency_ms=result.latency_ms,
        )
