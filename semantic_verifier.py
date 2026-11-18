"""Claim-support check for citation-grounded answers. Zero LLM calls.

The earlier version asked the generation LLM (Cohere, then Qwen) to judge every
claim, retried on bad JSON, and re-judged after removing claims: up to five
extra calls per answer, and one weak verdict or one uncited closing sentence
withheld a correct answer. Checking is now deterministic and per item:

1. guardrails.check_answer drops items with invented numbers and removes
   non-existent citation markers.
2. This module drops an item only when its content words are (almost) all
   absent from ALL the evidence the model was given. An item that is merely
   attributed to the wrong citation is kept.

Not covered, by design: a fluent claim built from words the evidence does use
(for example the opposite direction). That is the generation prompt's job;
add a single, opt-in LLM check only if evaluation shows such errors.
"""
from __future__ import annotations

import logging
import os
import re
from dataclasses import dataclass
from time import perf_counter
from typing import Any, Mapping

from evidence_router import covered_terms, question_terms
from guardrails import (
    _CITATION_RE,
    GuardrailReport,
    answer_blocks,
    check_answer,
    drop_blocks,
    evidence_texts,
)

logger = logging.getLogger(__name__)

# Function words and answer-talk ("the evidence states ...") say nothing about
# whether a fact is in the evidence.
_STOP = frozenset(
    "the and for with from that this these those are was were been being have has had "
    "not but can may might must should will would could into over under per via about "
    "between within without such other more most some any each both either only same "
    "also than then there their they them its which who whom what when where while "
    "evidence record records document documents source sources listed list lists "
    "state states stated show shows shown include includes included including "
    "mention mentions mentioned associated related following".split()
)


# Flags and warnings are record metadata: a caveat line about them can never be
# found in the chunk text, so it is judged only if it cites an unflagged record.
_CAVEAT_WORDS = frozenset("flag flags flagged confidence warning warnings unverified caveat caveats".split())


@dataclass
class SemanticVerificationOutcome:
    answer: str
    report: GuardrailReport
    final_guardrail: GuardrailReport | None = None
    omitted_claims: list[dict[str, Any]] | None = None
    semantic_seconds: float = 0.0
    final_guardrail_seconds: float = 0.0
    verifier_attempts: int = 0


def _terms(claim: str) -> list[str]:
    words = (w for w in re.findall(r"[a-z0-9]+", claim.lower()) if w not in _STOP and not w.isdigit())
    return question_terms(words)


def _coverage(terms: list[str], text: str) -> float:
    return len(covered_terms(terms, text)) / len(terms) if terms else 1.0


def _unsupported(answer: str, texts: Mapping[int, str], references: Mapping[int, Mapping[str, Any]]) -> tuple[set[int], list[dict[str, Any]], list[dict[str, Any]]]:
    """(block indices to drop, per-item checks, items kept despite a wrong citation)."""
    min_terms = int(os.getenv("CLAIM_MIN_TERMS", "4"))
    min_support = float(os.getenv("CLAIM_MIN_SUPPORT", "0.2"))
    pool = " ".join(texts.values())
    flagged = {n for n, ref in references.items() if ref.get("flags")}
    bad: set[int] = set()
    checks: list[dict[str, Any]] = []
    misattributed: list[dict[str, Any]] = []
    for index, block in enumerate(answer_blocks(answer)):
        if block["kind"] == "heading":
            checks.append({
                "name": f"claim_{index}",
                "passed": True,
                "detail": {"verdict": "heading_not_checked"},
            })
            continue
        claim = re.sub(r"\s+", " ", _CITATION_RE.sub("", block["text"])).strip()
        terms = _terms(claim)
        flagged_citations = sorted(block["citations"] & flagged)
        if set(re.findall(r"[a-z]+", claim.lower())) & _CAVEAT_WORDS and (not block["citations"] or flagged_citations):
            checks.append({
                "name": f"claim_{index}",
                "passed": True,
                "detail": {
                    "claim": claim[:240],
                    "citations": sorted(block["citations"]),
                    "flagged_citations": flagged_citations,
                    "verdict": "caveat_for_flagged_source",
                },
            })
            continue
        if len(terms) < min_terms:
            checks.append({
                "name": f"claim_{index}",
                "passed": True,
                "detail": {
                    "claim": claim[:240],
                    "citations": sorted(block["citations"]),
                    "term_count": len(terms),
                    "verdict": "too_short_to_assess",
                },
            })
            continue  # too short to judge; never remove what cannot be judged
        cited = " ".join(texts.get(n, "") for n in block["citations"])
        cited_support = _coverage(terms, cited)
        pool_support = _coverage(terms, pool)
        if cited.strip() and cited_support >= min_support:
            verdict = "supported"
        elif pool_support >= min_support:
            verdict = "supported_by_other_reference"
            misattributed.append({"claim": claim[:240], "citations": sorted(block["citations"])})
        else:
            verdict = "unsupported"
            bad.add(index)
        checks.append({
            "name": f"claim_{index}", "block_index": index, "passed": verdict != "unsupported",
            "detail": {
                "claim": claim[:240],
                "citations": sorted(block["citations"]),
                "flagged_citations": flagged_citations,
                "term_count": len(terms),
                "cited_token_overlap": round(cited_support, 3),
                "all_evidence_token_overlap": round(pool_support, 3),
                "minimum_token_overlap": min_support,
                "verdict": verdict,
                "reason": (
                    "token_overlap_below_threshold"
                    if verdict == "unsupported"
                    else None
                ),
            },
        })
    return bad, checks, misattributed


def verify_semantic_claims_with_salvage(
    answer: str,
    references: Mapping[int, Mapping[str, Any]],
    graph: Any,
    llm: Any = None,  # unused; kept so the orchestrators call it unchanged
) -> SemanticVerificationOutcome:
    """Clean the answer and report. Blocks only when no supported content remains."""
    started = perf_counter()
    cleaned, numeric = check_answer(answer, references, graph)
    numeric_seconds = perf_counter() - started
    omitted = list(numeric.metrics.get("numeric_failures", []))

    def outcome(text: str, report: GuardrailReport) -> SemanticVerificationOutcome:
        return SemanticVerificationOutcome(
            answer=text, report=report, final_guardrail=numeric, omitted_claims=omitted or None,
            semantic_seconds=perf_counter() - started, final_guardrail_seconds=numeric_seconds,
        )

    if not numeric.passed:
        return outcome(answer, GuardrailReport(False, "semantic_verification", numeric.reason))

    texts = evidence_texts(references, graph)
    if not any(t.strip() for t in texts.values()):
        return outcome(cleaned, GuardrailReport(True, "semantic_verification", "passed_unverified"))

    bad, checks, misattributed = _unsupported(cleaned, texts, references)
    if bad:
        omitted += [c["detail"] for c in checks if not c["passed"]]
        cleaned_after = drop_blocks(cleaned, bad)
    else:
        cleaned_after = cleaned
    survives = any(b["kind"] != "heading" for b in answer_blocks(cleaned_after))
    reason = "passed" if survives and not omitted else ("passed_with_omissions" if survives else "unsupported_semantic_claims")
    verdicts = [
        check.get("detail", {}).get("verdict")
        for check in checks
        if isinstance(check.get("detail"), dict)
    ]
    supported_count = sum(
        verdict in {"supported", "supported_by_other_reference"}
        for verdict in verdicts
    )
    unsupported_count = sum(verdict == "unsupported" for verdict in verdicts)
    unchecked_count = sum(
        verdict in {
            "heading_not_checked",
            "caveat_for_flagged_source",
            "too_short_to_assess",
        }
        for verdict in verdicts
    )
    metrics = {
        "claim_count": len(checks) - sum(
            verdict == "heading_not_checked" for verdict in verdicts
        ),
        "assessed_claim_count": supported_count + unsupported_count,
        "supported_count": supported_count,
        "unsupported_count": unsupported_count,
        "unchecked_count": unchecked_count,
        "verifier_attempts": 0, "omitted_claim_count": len(omitted), "omitted_claims": omitted,
        "misattributed_claims": misattributed,
        "verifier_type": "deterministic_token_overlap",
        "minimum_claim_terms": int(os.getenv("CLAIM_MIN_TERMS", "4")),
        "minimum_token_overlap": float(os.getenv("CLAIM_MIN_SUPPORT", "0.2")),
    }
    if not survives:
        logger.warning(
            "Claim check withheld answer | checked=%d | supported=%d | omitted=%d",
            len(checks),
            metrics["supported_count"],
            metrics["omitted_claim_count"],
        )
        return outcome(answer, GuardrailReport(False, "semantic_verification", reason, checks, metrics))
    if misattributed or omitted:
        logger.info("Claim check | omitted=%d | cited-elsewhere=%d", len(omitted), len(misattributed))
    return outcome(cleaned_after, GuardrailReport(True, "semantic_verification", reason, checks, metrics))


def verify_semantic_claims(answer, references, graph, llm=None) -> GuardrailReport:
    return verify_semantic_claims_with_salvage(answer, references, graph, llm).report
