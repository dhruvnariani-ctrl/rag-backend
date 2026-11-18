"""Pre-generation validation of retrieved evidence.

Two phases, both deterministic and free of any LLM call:

assess_retrieval()  - right after expansion, before assembly. Decides
    whether to proceed, re-run expansion on one document
    ("refine_scope"), or ask the user what they mean ("clarify").

validate_context()  - after assembly. Checks integrity (no duplicates,
    no loss, no cross-document leakage, references retained), whether
    an exhaustive request is really complete, whether the evidence
    shares vocabulary with the question, and whether it is enough for
    the kind of question asked. Returns a Verdict.

Statuses:
    ok               enough evidence, proceed
    ok_with_caveats  proceed, but the answer must state the caveats
    clarify          the question is ambiguous; ask the user
    insufficient     not enough supporting evidence; say so honestly
    refine_scope     re-run expansion on suggested_scope, then validate again
    error            an internal invariant failed; do not answer

The numeric defaults in ValidationSettings are starting values to be
calibrated in the evaluation phase; nothing here claims they are tuned.
No document type or field name is referenced.
"""

from __future__ import annotations

import logging
import math
import os
import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Any

logger = logging.getLogger("rag.completeness")


@dataclass(frozen=True)
class ValidationSettings:
    dominance: float = 0.6      # share of top seeds that must agree
    top_n: int = 10             # seeds considered for dominance
    low_coverage: float = 0.5   # below this: a caveat, never a block
    max_options: int = 4        # options offered in a clarification
    rerank_margin: float = 0.1  # minimum CrossEncoder score gap
    group_dense_margin: float = 0.02
    # C5a: the CrossEncoder's leading document may scope a question only
    # when the dense retriever also supports it (it is the dense top-1
    # document or the dense majority document). Otherwise the dense
    # decision is kept for that question.
    rerank_requires_dense_support: bool = True
    # Distinguishing-term scoping: when the question's terms that tell
    # the competing documents apart appear in only one of them, that
    # document is chosen. Minimum score lead; 0 disables the rule.
    term_margin: float = 0.5
    # Group competition: when the best CrossEncoder group score is below
    # this floor it says "none of these groups is relevant", so its tiny
    # gaps are noise and the question's own words decide. 0 disables.
    group_semantic_floor: float = 0.05

    @classmethod
    def from_env(cls) -> "ValidationSettings":
        return cls(
            dominance=float(os.getenv("VALIDATION_DOMINANCE", "0.6")),
            top_n=int(os.getenv("VALIDATION_TOP_N", "10")),
            low_coverage=float(os.getenv("VALIDATION_LOW_COVERAGE", "0.5")),
            max_options=int(os.getenv("VALIDATION_MAX_OPTIONS", "4")),
            rerank_margin=float(os.getenv("VALIDATION_RERANK_MARGIN", "0.1")),
            group_dense_margin=float(
                os.getenv("VALIDATION_GROUP_DENSE_MARGIN", "0.02")
            ),
            term_margin=float(os.getenv("VALIDATION_TERM_MARGIN", "0.5")),
            group_semantic_floor=float(
                os.getenv("VALIDATION_GROUP_SEMANTIC_FLOOR", "0.05")
            ),
            rerank_requires_dense_support=(
                os.getenv("VALIDATION_RERANK_DENSE_SUPPORT", "true").lower()
                in {"1", "true", "yes", "on"}
            ),
        )


@dataclass
class Check:
    name: str
    passed: bool
    severity: str      # info | warn | fail
    detail: str = ""


@dataclass
class Assessment:
    action: str        # proceed | refine_scope | clarify | reselect_group
    suggested_scope: list[str] | None = None
    ambiguous: bool = False
    reason: str = ""
    clarification: dict[str, Any] | None = None
    metrics: dict[str, Any] = field(default_factory=dict)
    # reselect_group only: {"document", "field", "value", "seed_ids"}
    suggested_group: dict[str, Any] | None = None


@dataclass
class Verdict:
    status: str
    can_answer: bool
    can_list_directly: bool
    reason: str
    checks: list[Check] = field(default_factory=list)
    caveats: list[str] = field(default_factory=list)
    clarification: dict[str, Any] | None = None
    suggested_scope: list[str] | None = None
    metrics: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "can_answer": self.can_answer,
            "can_list_directly": self.can_list_directly,
            "reason": self.reason,
            "caveats": self.caveats,
            "clarification": self.clarification,
            "suggested_scope": self.suggested_scope,
            "checks": [
                {
                    "name": c.name,
                    "passed": c.passed,
                    "severity": c.severity,
                    "detail": c.detail,
                }
                for c in self.checks
            ],
            "metrics": self.metrics,
        }


def _stem(token: str) -> str:
    return token[:-1] if len(token) > 3 and token.endswith("s") else token


def _stems(text: str) -> set[str]:
    return {_stem(t) for t in re.findall(r"[a-z0-9]+", text.lower())}


# ============================================================
# Clarification options
# ============================================================

def _describe(lines: list[str], fallback: str) -> str:
    useful = [line for line in lines if line][:2]

    return " | ".join(useful) if useful else fallback


def _options(
    expansion: Any,
    graph: Any,
    settings: ValidationSettings,
    per: str,
    max_options: int | None = None,
) -> list[dict[str, Any]]:
    """Candidate topics to offer. per: 'document' or 'group'."""

    options: list[dict[str, Any]] = []
    seen: set[str] = set()
    limit = settings.max_options if max_options is None else max_options

    def add(
        document: str,
        lines: list[str],
        records: int,
        fb: str,
        group_label: str | None = None,
    ) -> None:
        description = _describe(lines, fb)

        if per == "group" and group_label and group_label not in description:
            description = f"{description} | {group_label}"

        key = f"{document}|{description}"

        if key not in seen and len(options) < limit:
            seen.add(key)
            options.append(
                {
                    "document": document,
                    "description": description,
                    "records": records,
                }
            )

    def seed_lines(document: str, seed_ids: list[str]) -> list[str]:
        if graph is None or not seed_ids:
            return []

        return list(graph.lines_of(seed_ids[0], document))

    docs_done: set[str] = set()

    for group in expansion.groups:
        if per == "document" and group.document in docs_done:
            continue

        docs_done.add(group.document)
        lines = list(group.shared_lines) or seed_lines(
            group.document, group.seed_ids
        )
        add(
            group.document,
            lines,
            len(group.chunk_ids),
            f"{group.field}={group.value}",
            f"{group.field}={group.value}",
        )

    if per == "group":
        for alt in expansion.alternatives:
            add(
                alt["document"],
                seed_lines(alt["document"], alt.get("seed_ids", [])),
                alt["size"],
                f"{alt['field']}={alt['value']}",
                f"{alt['field']}={alt['value']}",
            )

    for chunk_id in expansion.standalone_ids:
        document = expansion.chunk_documents[chunk_id]

        if per == "document" and document in docs_done:
            continue

        docs_done.add(document)
        add(document, seed_lines(document, [chunk_id]), 1, chunk_id)

    return options


def public_clarification(
    question: str,
    reason: str,
    clarification: dict[str, Any] | None,
) -> dict[str, Any]:
    """Convert internal retrieval candidates into a user-facing clarification."""
    raw_options = (
        clarification.get("options", [])
        if isinstance(clarification, dict)
        else []
    )
    labels: list[str] = []

    for option in (raw_options if reason == "groups_compete" else []):
        if not isinstance(option, dict):
            continue
        description = str(option.get("description") or "")
        candidate = description.rsplit("|", 1)[-1].strip()
        if "=" in candidate:
            candidate = candidate.split("=", 1)[1].strip()
        candidate = re.sub(
            r"^(?:sec(?:tion)?|category)[_-]+",
            "",
            candidate,
            flags=re.IGNORECASE,
        )
        candidate = re.sub(r"[_-]+", " ", candidate)
        candidate = re.sub(r"\b(?:id|key|code)\b", "", candidate, flags=re.I)
        candidate = " ".join(candidate.split()).strip(" .:-")
        if not candidate or re.fullmatch(r"[\d.]+", candidate):
            continue
        if candidate.casefold() in {"doc", "document"}:
            candidate = "documents"
        label = candidate[:1].upper() + candidate[1:]
        if label.casefold() not in {item.casefold() for item in labels}:
            labels.append(label)

    terms = _stems(question)
    if "risk" in terms or any(term.startswith("mitigat") for term in terms):
        labels = ["Mitigation actions", "Causes", "Effects"]
        prompt = (
            "Are you looking for ways to mitigate the risk, its causes, "
            "or its effects?"
        )
    elif labels:
        choices = ", ".join(labels[:-1])
        choices = f"{choices}, or {labels[-1]}" if choices else labels[0]
        prompt = (
            "I found a few possible kinds of information. Are you looking "
            f"for {choices}?"
        )
    else:
        prompt = (
            "I found more than one possible interpretation. Could you "
            "clarify what specific information you need?"
        )

    return {
        "question": prompt,
        "options": labels,
        "reason": reason,
    }


def _primary_option_matches_query(
    analysis: Any,
    options: list[dict[str, Any]],
) -> bool:
    """Whether query-specific terms uniquely select the primary group option."""
    keywords = (
        getattr(analysis, "content_keywords", None)
        or getattr(analysis, "keywords", None)
        or []
    )
    query_terms = {_stem(str(term).lower()) for term in keywords}
    if not query_terms or len(options) < 2:
        return False

    candidate_terms = [
        _stems(str(option.get("description", "")))
        for option in options
    ]

    term_frequency = Counter(
        term
        for terms in candidate_terms
        for term in terms & query_terms
    )
    scores = [
        sum(
            1 / term_frequency[term]
            for term in terms & query_terms
            if 0 < term_frequency[term] < len(candidate_terms)
        )
        for terms in candidate_terms
    ]

    best_score = max(scores, default=0)
    return (
        best_score > 0
        and scores[0] == best_score
        and scores.count(best_score) == 1
    )


def _group_texts(primary: Any, same: list[dict[str, Any]], graph: Any) -> list[str]:
    """Words describing each competing group: its label and shared text.

    The primary group first, then the alternatives in the given order.
    """

    def lines(document: str, seed_ids: list[str]) -> list[str]:
        if graph is None or not seed_ids:
            return []

        return list(graph.lines_of(seed_ids[0], document))[:3]

    texts = [
        " ".join(
            [str(primary.value)]
            + list(primary.shared_lines)[:3]
            + lines(primary.document, list(primary.seed_ids))
        )
    ]

    for alternative in same:
        texts.append(
            " ".join(
                [str(alternative.get("value", ""))]
                + lines(
                    str(alternative.get("document", "")),
                    list(alternative.get("seed_ids", [])),
                )
            )
        )

    return texts


def _unique_group_by_terms(analysis: Any, texts: list[str]) -> int | None:
    """Index of the one group whose text the question's distinguishing
    terms select, or None. A term found in every group's text carries no
    weight; a term found in only some carries 1 / (groups containing it).
    Same weighting as _primary_option_matches_query, over all groups.
    """

    keywords = (
        getattr(analysis, "content_keywords", None)
        or getattr(analysis, "keywords", None)
        or []
    )
    query_terms = {_stem(str(term).lower()) for term in keywords}

    if not query_terms or len(texts) < 2:
        return None

    candidate_terms = [_stems(text) for text in texts]
    frequency = Counter(
        term for terms in candidate_terms for term in terms & query_terms
    )
    scores = [
        sum(
            1 / frequency[term]
            for term in terms & query_terms
            if 0 < frequency[term] < len(candidate_terms)
        )
        for terms in candidate_terms
    ]
    best = max(scores, default=0)

    if best <= 0 or scores.count(best) != 1:
        return None

    return scores.index(best)


def _semantic_group_selection(
    primary: Any,
    alternatives: list[dict[str, Any]],
    report: dict[str, Any] | None,
    settings: ValidationSettings,
) -> tuple[bool, dict[str, Any]]:
    """Use existing reranker or dense scores to resolve a group competition."""
    same = [
        alternative
        for alternative in alternatives
        if alternative.get("document") == primary.document
    ]
    groups = [
        {
            "field": primary.field,
            "value": primary.value,
            "seed_ids": primary.seed_ids,
        },
        *same,
    ]

    def scores_by_seed(items: list[dict[str, Any]], field: str):
        scores: dict[str, float] = {}
        for item in items:
            chunk_id = item.get("chunk_id")
            value = item.get(field)
            try:
                score = float(value)
            except (TypeError, ValueError):
                continue
            if chunk_id and math.isfinite(score):
                scores[str(chunk_id)] = score
        return scores

    reports = report or {}
    rerank_scores = scores_by_seed(
        [
            item
            for item in reports.get("reranked_candidates", [])
            if item.get("rerank_status") == "ok"
        ],
        "rerank_score",
    )
    dense_scores = scores_by_seed(
        reports.get("candidates", []),
        "score",
    )

    if all(
        any(str(seed_id) in rerank_scores for seed_id in group.get("seed_ids", []))
        for group in groups
    ):
        scores_by_group = rerank_scores
        source = "cross_encoder"
        margin_required = settings.rerank_margin
    elif all(
        any(str(seed_id) in dense_scores for seed_id in group.get("seed_ids", []))
        for group in groups
    ):
        scores_by_group = dense_scores
        source = "dense_vector"
        margin_required = settings.group_dense_margin
    else:
        return False, {"source": None, "scores": [], "margin": None}

    group_scores = [
        max(
            scores_by_group[str(seed_id)]
            for seed_id in group.get("seed_ids", [])
            if str(seed_id) in scores_by_group
        )
        for group in groups
    ]
    margin = group_scores[0] - max(group_scores[1:])
    selected = (
        group_scores[0] > max(group_scores[1:])
        and margin >= margin_required
    )
    return selected, {
        "source": source,
        "scores": [
            {
                "field": group.get("field"),
                "value": group.get("value"),
                "score": round(score, 4),
            }
            for group, score in zip(groups, group_scores)
        ],
        "margin": round(margin, 4),
        "required_margin": margin_required,
    }


def _term_in(term: str, tokens: set[str], prefixes: set[str]) -> bool:
    """Exact stem match, or a shared 5-letter prefix (mitigate/mitigation)."""

    if term in tokens:
        return True

    return len(term) >= 5 and term[:5] in prefixes


def document_term_scores(
    analysis: Any,
    expansion: Any,
    graph: Any,
) -> dict[str, Any] | None:
    """Score each competing document by the question terms that
    distinguish it.

    A question term that appears in the evidence of EVERY competing
    document (for example a word shared by all of them) carries no
    weight. A term found in only some documents carries weight
    1 - (documents containing it / documents compared). A term found in
    none carries no weight. No document or field names are used.
    """

    by_document = expansion.by_document()

    if graph is None or len(by_document) < 2:
        return None

    terms: list[str] = []

    for keyword in getattr(analysis, "content_keywords", None) or []:
        if str(keyword).isdigit():
            continue

        stem = _stem(str(keyword).lower())

        if stem not in terms:
            terms.append(stem)

    if not terms:
        return None

    found: dict[str, set[str]] = {}

    for document, chunk_ids in by_document.items():
        tokens: set[str] = set()

        for chunk_id in chunk_ids:
            tokens |= _stems(" ".join(graph.lines_of(chunk_id, document)))

        prefixes = {token[:5] for token in tokens if len(token) >= 5}

        found[document] = {
            term for term in terms if _term_in(term, tokens, prefixes)
        }

    total = len(by_document)
    weights: dict[str, float] = {}

    for term in terms:
        containing = sum(1 for hits in found.values() if term in hits)
        weights[term] = (
            0.0 if containing == 0 else round(1 - containing / total, 3)
        )

    return {
        "scores": {
            document: round(sum(weights[t] for t in hits), 3)
            for document, hits in found.items()
        },
        "terms": {document: sorted(hits) for document, hits in found.items()},
        "weights": weights,
    }


def score_documents(
    reranked_candidates: list[dict[str, Any]] | None,
    top_n: int = 10,
) -> dict[str, Any]:
    """Rank documents by strongest reranker evidence and corroboration.

    Only successful CrossEncoder scores are used. Fallback scores are
    deliberately ignored. Candidate dictionaries are never mutated.
    """
    if not reranked_candidates or top_n <= 0:
        return {
            "documents": [],
            "score_margin": None,
            "usable": False,
        }

    best_scores: dict[str, float] = {}
    corroboration: Counter[str] = Counter()

    usable_candidates = []

    for candidate in reranked_candidates:
        if candidate.get("rerank_status") != "ok":
            continue

        document = candidate.get("document")
        score = candidate.get("rerank_score")

        if not document:
            continue

        try:
            score = float(score)
        except (TypeError, ValueError):
            continue

        if not __import__("math").isfinite(score):
            continue

        document = str(document)
        usable_candidates.append((document, score))

        best_scores[document] = max(
            best_scores.get(document, float("-inf")),
            score,
        )

    for document, _score in usable_candidates[:top_n]:
        corroboration[document] += 1

    ranked = sorted(
        best_scores,
        key=lambda document: (
            -best_scores[document],
            -corroboration[document],
            document,
        ),
    )

    documents = [
        {
            "document": document,
            "best_score": best_scores[document],
            "corroboration_count": corroboration[document],
        }
        for document in ranked
    ]

    margin = (
        best_scores[ranked[0]] - best_scores[ranked[1]]
        if len(ranked) >= 2
        else None
    )

    return {
        "documents": documents,
        "score_margin": margin,
        "usable": bool(documents),
    }



# ============================================================
# Phase 1: assess retrieval
# ============================================================

def _assess_retrieval(
    analysis: Any,
    expansion: Any,
    report: dict[str, Any] | None = None,
    graph: Any = None,
    settings: ValidationSettings | None = None,
    allow_reselect: bool = False,
) -> Assessment:
    s = settings or ValidationSettings()

    scope = list(getattr(analysis, "document_scope", None) or [])
    intent = getattr(analysis, "intent", "general")
    by_document = expansion.by_document()

    metrics: dict[str, Any] = {
        "documents_in_evidence": sorted(by_document),
        "doc_dominance": None,
        "leading_document": None,
        "group_dominance": None,
    }

    if not expansion.chunk_ids:
        return Assessment("proceed", reason="no_evidence", metrics=metrics)

    # ---- document dominance among the top seeds ----

    leading = None
    dominance = None
    dense_top_document = None

    if report and report.get("candidates"):
        top = report["candidates"][: s.top_n]
        counts = Counter(c["document"] for c in top)
        leading, hits = counts.most_common(1)[0]
        dominance = hits / len(top)
        dense_top_document = top[0].get("document")
        metrics["doc_dominance"] = round(dominance, 3)
        metrics["leading_document"] = leading
        metrics["dense_top1_document"] = dense_top_document

    # Dense signals remain the fallback when reranking is unavailable.
    decision_leading = leading
    decision_dominance = dominance

    # C3: use successful CrossEncoder scores for document selection.
    # Dense candidates remain untouched for graph expansion.
    if (report or {}).get("reranker_status") == "ok":
        scored = score_documents(
            report.get("reranked_candidates", []),
            top_n=s.top_n,
        )

        metrics["rerank_usable"] = scored["usable"]
        metrics["rerank_document_scores"] = scored["documents"]
        metrics["rerank_score_margin"] = scored["score_margin"]

        if scored["usable"]:
            ranked_docs = scored["documents"]
            first = ranked_docs[0]
            rerank_leader = first["document"]
            metrics["rerank_leading_document"] = rerank_leader

            # The reranker leader must exist in expanded evidence.
            if rerank_leader not in by_document:
                metrics["rerank_selection_fallback"] = "leader_not_in_evidence"

            # A single scored document provides no competition. Preserve
            # the dense decision rather than treating it as missing evidence.
            elif len(ranked_docs) < 2:
                metrics["rerank_selection_fallback"] = (
                    "single_document_no_competition"
                )

            else:
                second = ranked_docs[1]
                margin = scored["score_margin"]

                corroboration_total = sum(
                    item["corroboration_count"] for item in ranked_docs
                )
                corroboration_share = (
                    first["corroboration_count"] / corroboration_total
                    if corroboration_total else 0.0
                )

                score_wins = (
                    margin is not None
                    and margin >= s.rerank_margin
                )
                corroboration_wins = (
                    first["corroboration_count"] > second["corroboration_count"]
                    and corroboration_share >= s.dominance
                )

                metrics["rerank_corroboration_share"] = round(
                    corroboration_share, 3
                )
                metrics["rerank_score_wins"] = score_wins
                metrics["rerank_corroboration_wins"] = corroboration_wins

                if score_wins or corroboration_wins:
                    # C5a: a CrossEncoder leader that neither the dense
                    # top-1 nor the dense majority supports is not used
                    # to scope the question; the dense decision stays.
                    supported = (
                        not s.rerank_requires_dense_support
                        or dense_top_document is None
                        or rerank_leader in (dense_top_document, leading)
                    )
                    metrics["rerank_dense_supported"] = supported

                    if supported:
                        decision_leading = rerank_leader
                        decision_dominance = 1.0
                    else:
                        metrics["rerank_selection_fallback"] = (
                            "leader_without_dense_support"
                        )
                else:
                    # Valid reranking, but competing documents remain unclear.
                    decision_leading = None
                    decision_dominance = 0.0
    # ---- the question names no subject ----

    if getattr(analysis, "missing_subject", False):
        per = "document" if len(by_document) > 1 else "group"
        options = _options(expansion, graph, s, per)

        if len(options) >= 2:
            return Assessment(
                "clarify",
                ambiguous=True,
                reason="missing_subject",
                clarification={
                    "question": (
                        "I can't tell what the question refers to. "
                        "Which of these do you mean?"
                    ),
                    "options": options,
                },
                metrics=metrics,
            )

        metrics["subject_inferred"] = True

    # ---- the title names several groups in this document ----

    if (
        graph is not None
        and expansion.mode == "complete"
        and getattr(analysis, "expected_count", None) is None
    ):
        if len(scope) == 1:
            targets = scope
        elif not scope and len(by_document) == 1:
            targets = list(by_document)
        else:
            targets = []

        for document in targets:
            found = graph.title_candidates(
                document, getattr(analysis, "keywords", None) or []
            )

            if len(found) >= 2:
                return Assessment(
                    "clarify",
                    ambiguous=True,
                    reason="titles_compete",
                    clarification={
                        "question": (
                            "More than one set matches that title. "
                            "Which one do you mean?"
                        ),
                        "options": [
                            {
                                "document": c["document"],
                                "description": _describe(
                                    c["lines"],
                                    f"{c['field']}={c['value']}",
                                ),
                                "records": c["size"],
                            }
                            for c in found[: s.max_options]
                        ],
                    },
                    metrics=metrics,
                )

    # ---- several documents, none named ----

    if (
        not scope
        and len(by_document) >= 2
        and intent not in ("compare", "summary")
    ):
        # Question terms that exist in only one competing document
        # decide before seed counts or reranker scores do. A word that
        # all documents share (such as a common noun) has no weight.
        if s.term_margin > 0:
            term_info = document_term_scores(analysis, expansion, graph)

            if term_info:
                ranked = sorted(
                    term_info["scores"].items(),
                    key=lambda item: (-item[1], item[0]),
                )
                best_document, best_score = ranked[0]
                second_score = ranked[1][1]

                metrics["term_scores"] = term_info["scores"]
                metrics["term_matches"] = term_info["terms"]
                metrics["term_weights"] = term_info["weights"]

                if (
                    best_score > 0
                    and best_score - second_score >= s.term_margin
                ):
                    return Assessment(
                        "refine_scope",
                        suggested_scope=[best_document],
                        reason="question_terms_in_document",
                        metrics=metrics,
                    )

        if (
            decision_dominance is not None
            and decision_dominance >= s.dominance
            and decision_leading in by_document
        ):
            return Assessment(
                "refine_scope",
                suggested_scope=[decision_leading],
                reason="leading_document",
                metrics=metrics,
            )

        if (
            decision_dominance is not None
            and decision_dominance < s.dominance
            and expansion.mode in ("complete", "group")
        ):
            return Assessment(
                "clarify",
                ambiguous=True,
                reason="documents_compete",
                clarification={
                    "question": (
                        "Your question matches several documents. "
                        "Which one do you mean?"
                    ),
                    "options": _options(expansion, graph, s, "document"),
                },
                metrics=metrics,
            )

    # ---- one document, several competing groups ----

    if expansion.mode == "complete" and expansion.alternatives:
        primary = expansion.groups[0] if expansion.groups else None
        expected = getattr(analysis, "expected_count", None)

        if primary is not None and not (
            expected and len(primary.chunk_ids) == expected
        ):
            same = [
                a for a in expansion.alternatives
                if a["document"] == primary.document
            ]
            total = len(primary.seed_ids) + sum(
                len(a.get("seed_ids", [])) for a in same
            )

            if total >= 2:
                share = len(primary.seed_ids) / total
                metrics["group_dominance"] = round(share, 3)

                if share < s.dominance:
                    options = _options(expansion, graph, s, "group")
                    all_options = _options(
                        expansion,
                        graph,
                        s,
                        "group",
                        max_options=1 + len(same),
                    )
                    complete_primary = (
                        not primary.truncated
                        and not any(
                            warning.startswith(
                                ("group_truncated", "group_dropped")
                            )
                            for warning in expansion.warnings
                        )
                    )
                    selected_semantically, semantic_scores = (
                        _semantic_group_selection(
                            primary,
                            same,
                            report,
                            s,
                        )
                    )
                    metrics["group_semantic_scores"] = semantic_scores
                    best_group_score = max(
                        (
                            float(item["score"])
                            for item in semantic_scores.get("scores", [])
                        ),
                        default=None,
                    )
                    uninformative = (
                        semantic_scores["source"] is not None
                        and not selected_semantically
                        and best_group_score is not None
                        and best_group_score < s.group_semantic_floor
                    )
                    lexical = None
                    if uninformative and allow_reselect:
                        lexical = _unique_group_by_terms(
                            analysis,
                            _group_texts(primary, same, graph),
                        )
                        metrics["group_lexical_choice"] = lexical

                    if lexical is not None and lexical > 0:
                        chosen = same[lexical - 1]
                        metrics["group_selected"] = True
                        metrics["group_query_match"] = True
                        metrics["group_ambiguity_resolution"] = (
                            "query_terms_select_group"
                        )
                        return Assessment(
                            "reselect_group",
                            reason="group_matches_query",
                            suggested_group={
                                "document": chosen.get("document"),
                                "field": chosen.get("field"),
                                "value": chosen.get("value"),
                                "seed_ids": list(chosen.get("seed_ids", [])),
                            },
                            metrics=metrics,
                        )

                    selected_by_query = complete_primary and (
                        selected_semantically
                        or lexical == 0
                        or (
                            semantic_scores["source"] is None
                            and _primary_option_matches_query(
                                analysis,
                                all_options,
                            )
                        )
                    )
                    metrics["group_candidate_count"] = len(all_options)
                    metrics["group_options_shown"] = len(options)
                    if selected_by_query:
                        metrics["group_selected"] = True
                        if selected_semantically:
                            metrics["group_ambiguity_resolution"] = (
                                "semantic_score_margin"
                            )
                        elif lexical == 0:
                            metrics["group_query_match"] = True
                            metrics["group_ambiguity_resolution"] = (
                                "query_terms_select_group"
                            )
                        else:
                            metrics["group_query_match"] = True
                            metrics["group_ambiguity_resolution"] = (
                                "primary_group_matches_distinguishing_terms"
                            )
                    else:
                        metrics["group_selected"] = False
                        metrics["group_query_match"] = False
                        return Assessment(
                            "clarify",
                            ambiguous=True,
                            reason="groups_compete",
                            clarification={
                                "question": (
                                    "Several different sets match your "
                                    "question. Which one do you mean?"
                                ),
                                "options": options,
                            },
                            metrics=metrics,
                        )

    return Assessment("proceed", reason="clear", metrics=metrics)


def assess_retrieval(
    analysis: Any,
    expansion: Any,
    report: dict[str, Any] | None = None,
    graph: Any = None,
    settings: ValidationSettings | None = None,
    allow_reselect: bool = False,
) -> Assessment:
    """Run the assessment and log its decision and metrics.

    allow_reselect lets a competition between groups end in
    action="reselect_group" when the question's own words single out one
    group. Callers that do not handle that action leave it False and see
    the behaviour they had before.
    """

    result = _assess_retrieval(
        analysis,
        expansion,
        report=report,
        graph=graph,
        settings=settings,
        allow_reselect=allow_reselect,
    )

    logger.info(
        "assess_retrieval action=%s reason=%s scope=%s metrics=%s",
        result.action,
        result.reason,
        result.suggested_scope,
        result.metrics,
    )

    return result


# ============================================================
# Phase 2: validate assembled context
# ============================================================

def validate_context(
    analysis: Any,
    expansion: Any,
    assembled: Any,
    assessment: Assessment | None = None,
    settings: ValidationSettings | None = None,
) -> Verdict:
    s = settings or ValidationSettings()

    checks: list[Check] = []
    caveats: list[str] = []
    metrics: dict[str, Any] = {}

    scope = list(getattr(analysis, "document_scope", None) or [])
    intent = getattr(analysis, "intent", "general")
    chunk_ids = list(expansion.chunk_ids)

    def add(name: str, passed: bool, severity: str, detail: str = "") -> None:
        checks.append(Check(name, passed, severity, detail))

    # ---------------- integrity ----------------

    has_evidence = bool(chunk_ids)
    add("has_evidence", has_evidence, "fail",
        f"{len(chunk_ids)} chunks")

    leaks = [
        c for c in chunk_ids
        if scope and expansion.chunk_documents.get(c) not in scope
    ]

    for block in assembled.blocks:
        for section in block.sections:
            for member in section.members:
                if member.document != block.document:
                    leaks.append(member.chunk_id)

    add("document_scope_respected", not leaks, "fail",
        f"{len(leaks)} chunks outside the allowed documents")

    verification = assembled.verification

    add("no_duplicate_chunks", not verification["duplicates"], "fail",
        f"{len(verification['duplicates'])} duplicated")
    add("context_is_lossless", verification["lossless"], "fail",
        f"{len(verification['mismatched'])} mismatched, "
        f"{len(verification['missing'])} missing")

    referenced = {r["chunk_id"] for r in assembled.references.values()}
    missing_refs = [c for c in chunk_ids if c not in referenced]

    add("all_evidence_in_context", not missing_refs, "fail",
        f"{len(missing_refs)} expanded chunks absent from the context")

    incomplete_refs = [
        n for n, r in assembled.references.items()
        if not r.get("chunk_id") or not r.get("document")
    ]

    add("source_references_retained", not incomplete_refs, "fail",
        f"{len(incomplete_refs)} references lack chunk or document")

    integrity_failed = any(
        not c.passed and c.severity == "fail"
        and c.name != "has_evidence"
        for c in checks
    )

    # ---------------- completeness of exhaustive requests ----------------

    truncated = [g for g in expansion.groups if g.truncated]
    cut_warnings = [
        w for w in expansion.warnings
        if w.startswith(("group_truncated", "group_dropped"))
    ]
    complete_mode = expansion.mode == "complete"

    if complete_mode:
        ok = not truncated and not cut_warnings
        add("exhaustive_group_complete", ok, "warn",
            "a group was cut by a limit" if not ok else "all members present")

        if not ok:
            caveats.append(
                "The list may be incomplete: a size or record limit "
                "cut part of the matching set."
            )

    # An exhaustive request is only trustworthy when expansion actually
    # resolved a group of related records. With no group, the evidence
    # is just the closest seeds and says nothing about the full set.
    group_found = True

    if complete_mode:
        group_found = bool(expansion.groups)

        add("exhaustive_group_found", group_found, "warn",
            f"{len(expansion.groups)} group(s) resolved"
            if group_found
            else "no group of related records was identified")

        if not group_found:
            caveats.append(
                "The list may be incomplete: no group of related "
                "records was identified, so only the closest matching "
                "records are available."
            )

    expected = getattr(analysis, "expected_count", None)
    count_ok = True

    if expected and complete_mode:
        sizes = {len(g.chunk_ids) for g in expansion.groups}
        sizes.add(len(chunk_ids))
        count_ok = expected in sizes

        add("expected_count_met", count_ok, "warn",
            f"asked for {expected}, evidence has {sorted(sizes)}")

        if not count_ok:
            caveats.append(
                f"The question mentions {expected} items but the "
                f"matching evidence contains "
                f"{', '.join(str(n) for n in sorted(sizes))}; "
                f"state the actual number found."
            )

    # ---------------- relevance: shared vocabulary ----------------

    keywords = list(getattr(analysis, "content_keywords", None) or [])
    coverage = None

    if keywords and has_evidence:
        evidence: set[str] = set()

        for block in assembled.blocks:
            evidence |= _stems(" ".join(block.header))

            for section in block.sections:
                evidence |= _stems(" ".join(section.header))

                for member in section.members:
                    evidence |= _stems(" ".join(member.lines))

        # A requested quantity ("all 44", "top 5") is not vocabulary.
        quantities = {
            str(n)
            for n in (
                getattr(analysis, "expected_count", None),
                getattr(analysis, "requested_limit", None),
            )
            if n is not None
        }

        wanted = {
            _stem(k.lower()) for k in keywords if k not in quantities
        }

        if wanted:
            found = wanted & evidence
            coverage = len(found) / len(wanted)
            metrics["keyword_coverage"] = round(coverage, 3)
            metrics["keywords_missing"] = sorted(wanted - found)

            add("question_vocabulary_in_evidence", coverage > 0, "fail",
                f"{len(found)} of {len(wanted)} question terms appear")

            if 0 < coverage < s.low_coverage:
                caveats.append(
                    "Only part of the question's wording appears in the "
                    "evidence; answer only what it supports."
                )

    # ---------------- enough for this kind of question ----------------

    documents = sorted({b.document for b in assembled.blocks})
    metrics["documents"] = documents

    compare_short = False

    if getattr(analysis, "wants_comparison", False):
        missing_docs = [d for d in scope if d not in documents]

        if scope and missing_docs:
            compare_short = True
            add("comparison_has_both_sides", False, "fail",
                f"no evidence from {', '.join(missing_docs)}")
        elif len(documents) < 2:
            add("comparison_has_both_sides", False, "warn",
                "evidence comes from a single document")
            caveats.append(
                "The comparison evidence comes from a single document."
            )
        else:
            add("comparison_has_both_sides", True, "info",
                f"{len(documents)} documents")

    # ---------------- quality signals ----------------

    flagged = [c for c in chunk_ids if c in expansion.flags]

    if flagged:
        kinds = Counter(f for c in flagged for f in expansion.flags[c])
        add("evidence_quality_flags", False, "warn",
            f"{len(flagged)} chunks flagged: {dict(kinds)}")
        caveats.append(
            "Some retrieved records carry low-confidence, unverified "
            "or warning flags. Where a statement relies on a flagged "
            "record, say so next to that statement and cite it. Do "
            "not state how many records or flags there are."
        )

    if assessment and assessment.metrics.get("subject_inferred"):
        caveats.append(
            "The question did not name its subject; the closest "
            "matching evidence was used. State what it was taken to mean."
        )

    metrics["multi_pass"] = assembled.needs_multi_pass
    metrics["parts"] = len(assembled.parts)
    add("fits_token_budget", not assembled.stats["over_budget_parts"],
        "warn",
        f"{len(assembled.parts)} part(s)"
        + (", some over budget" if assembled.stats["over_budget_parts"] else ""))

    # ---------------- decision ----------------

    if integrity_failed:
        status = "error"
        reason = "an internal consistency check failed"
    elif not has_evidence:
        status = "insufficient"
        reason = "no evidence was retrieved"
    elif coverage is not None and coverage == 0:
        # Checked before any clarification: asking "which one?" about
        # evidence that does not mention the question's terms at all
        # would only invite a made-up answer.
        status = "insufficient"
        reason = "the retrieved evidence shares no wording with the question"
    elif assessment is not None and assessment.action == "clarify":
        status = "clarify"
        reason = assessment.reason
    elif assessment is not None and assessment.action == "refine_scope":
        status = "refine_scope"
        reason = "re-run on the leading document before answering"
    elif compare_short:
        status = "insufficient"
        reason = "evidence is missing for one side of the comparison"
    elif caveats:
        status = "ok_with_caveats"
        reason = "answerable with the caveats listed"
    else:
        status = "ok"
        reason = "evidence is complete and relevant"

    can_answer = status in ("ok", "ok_with_caveats")

    can_list_directly = bool(
        can_answer
        and intent == "list"
        and not getattr(analysis, "needs_synthesis", False)
        and getattr(analysis, "needs_all_related", False)
        and verification["lossless"]
        and group_found
        and not truncated
        and not cut_warnings
    )

    return Verdict(
        status=status,
        can_answer=can_answer,
        can_list_directly=can_list_directly,
        reason=reason,
        checks=checks,
        caveats=caveats,
        clarification=(
            assessment.clarification
            if assessment and status == "clarify"
            else None
        ),
        suggested_scope=(
            assessment.suggested_scope
            if assessment and status == "refine_scope"
            else None
        ),
        metrics={**metrics, **(assessment.metrics if assessment else {})},
    )


def validate(
    analysis: Any,
    expansion: Any,
    assembled: Any,
    report: dict[str, Any] | None = None,
    graph: Any = None,
    settings: ValidationSettings | None = None,
) -> Verdict:
    """Both phases in one call (when expansion was already assembled)."""

    assessment = assess_retrieval(
        analysis, expansion, report=report, graph=graph, settings=settings
    )

    return validate_context(
        analysis, expansion, assembled, assessment, settings
    )
