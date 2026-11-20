"""Answer recovery: never give up on clarify / insufficient without a recheck.

Document-agnostic: nothing here names a document, a topic or a field value.
It only reasons about the analysis flags, the expansion and the relationship
graph that already exist.

Used by orchestrator_v2.py (see apply_answer_recovery.py).

Environment switches (all optional)
-----------------------------------
ANSWER_RECOVERY=true          master switch for the recheck stages
RECOVERY_LIST_MAX_GROUPS=3    most groups a rescued list may span
"""

from __future__ import annotations

import os
from dataclasses import replace
from typing import Any

# ------------------------------------------------------------
# Switches
# ------------------------------------------------------------

_OFF = ("0", "false", "no", "off")


def _flag(name: str, default: str = "true") -> bool:
    return os.getenv(name, default).strip().lower() not in _OFF


def enabled() -> bool:
    return _flag("ANSWER_RECOVERY")


def max_list_groups() -> int:
    try:
        return max(1, int(os.getenv("RECOVERY_LIST_MAX_GROUPS", "3")))
    except ValueError:
        return 3


# ------------------------------------------------------------
# LLM rules for a rescued list
# ------------------------------------------------------------

LIST_RULES = """

LIST ANSWER RULES:
- The question asks for a set of records. Every numbered evidence record is
  one entry: write one list item per record, in evidence order, and cite
  its number.
- Never skip, merge or summarise away a record. If two records say the same
  thing, keep both and cite both.
- For each item give the substantive content (for example names, roles,
  causes, values, steps). Leave out bookkeeping: identifiers, row, page,
  cell or sheet locators, document or record numbers, relationship fields,
  and headings already stated in a group title.
- When the evidence comes from more than one group or document, use a short
  heading for each one so the reader can tell them apart.
- Do not add items or details that are not in the evidence.
"""


# ------------------------------------------------------------
# Which recheck stages to try
# ------------------------------------------------------------

BLOCKED = ("clarify", "insufficient", "refine_scope")


def list_like(analysis: Any) -> bool:
    return bool(
        getattr(analysis, "intent", "") == "list"
        or getattr(analysis, "wants_list", False)
        or getattr(analysis, "needs_all_related", False)
        or getattr(analysis, "exhaustive", False)
    )


def stages_for(analysis: Any, status: str) -> list[str]:
    """Ordered recheck stages: first a listing, then an LLM check."""

    if not enabled() or status not in BLOCKED:
        return []

    # Nothing to anchor on ("what is it?") or two-sided questions: a
    # rescue would only guess.
    if getattr(analysis, "missing_subject", False):
        return []
    if getattr(analysis, "wants_comparison", False):
        return []

    stages = ["list"] if list_like(analysis) else []
    stages.append("pool")
    return stages


def analysis_for(stage: str, analysis: Any) -> Any:
    """Copy of the analysis shaped for a recheck stage."""

    if stage == "list":
        # Same question, expanded as a complete list.
        return replace(
            analysis,
            intent="list",
            wants_list=True,
            needs_all_related=True,
            needs_synthesis=False,
        )

    # "pool": the best reranked pages as they are, no group widening.
    return replace(
        analysis,
        intent="general",
        wants_list=False,
        wants_count=False,
        wants_summary=False,
        wants_explanation=False,
        exhaustive=False,
        needs_all_related=False,
        needs_synthesis=False,
        expected_count=None,
    )


def force_answerable(verdict: Any, stage: str, expansion: Any) -> Any | None:
    """Turn a blocking verdict into an answerable one for a recheck stage.

    Returns None when the stage has nothing worth sending to the LLM.
    The answer path still runs its own citation and claim checks, so a
    reply that is not supported by the evidence is still rejected.
    """

    if expansion is None or not getattr(expansion, "chunk_ids", None):
        return None

    if stage == "list":
        groups = list(getattr(expansion, "groups", None) or [])
        if not groups or len(groups) > max_list_groups():
            return None
        if len(expansion.chunk_ids) < 2:
            return None

    metrics = dict(getattr(verdict, "metrics", None) or {})
    metrics["rescue"] = {
        "stage": stage,
        "from_status": verdict.status,
        "from_reason": verdict.reason,
    }

    return replace(
        verdict,
        status="ok_with_caveats",
        can_answer=True,
        can_list_directly=False,
        reason=f"recheck:{stage} (was {verdict.status})",
        clarification=None,
        suggested_scope=None,
        metrics=metrics,
    )


def acceptable(result: Any) -> bool:
    """A rechecked answer counts only if it is real and cited."""

    return bool(
        result is not None
        and getattr(result, "status", "") == "answered"
        and (getattr(result, "answer", None) or "").strip()
        and getattr(result, "citations", None)
    )