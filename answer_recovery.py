"""Answer recovery: never give up on clarify / insufficient without a recheck,
and tell the user when a partial answer has more entries behind it.

Document-agnostic: nothing here names a document, a topic or a field value.
It only reasons about the analysis flags, the expansion and the relationship
graph that already exist.

Used by orchestrator_v2.py (see apply_answer_recovery.py).

Environment switches (all optional)
-----------------------------------
ANSWER_RECOVERY=true          master switch for the recheck stages
RECOVERY_LIST_MAX_GROUPS=3    most groups a rescued list may span
MORE_NOTE=true                append "...and N more" when entries were left out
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


def more_note_enabled() -> bool:
    return _flag("MORE_NOTE")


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


# ------------------------------------------------------------
# "...and N more"
# ------------------------------------------------------------

def _cited_chunks(assembled: Any, cited_numbers: list[int]) -> list[str]:
    references = getattr(assembled, "references", None) or {}
    result = []
    for number in cited_numbers:
        chunk_id = (references.get(number) or {}).get("chunk_id")
        if chunk_id:
            result.append(str(chunk_id))
    return result


def more_available(
    expansion: Any,
    graph: Any,
    analysis: Any,
    assembled: Any,
    cited_numbers: list[int],
) -> dict[str, Any] | None:
    """How many entries of the cited group did the evidence leave out?

    Two situations leave entries out:
      * a group too large to include whole (flagged truncated);
      * evidence made of loose seed pages (fact / general questions),
        where the cited page sits in a group that has more members.
    A complete group, or a "list all" that was not cut, has nothing missing.
    """

    if expansion is None or graph is None:
        return None

    docs = getattr(graph, "_docs", None) or {}
    in_evidence = set(getattr(expansion, "chunk_ids", None) or [])
    best: dict[str, Any] | None = None

    def consider(document, field, value, total, shown):
        nonlocal best
        missing = total - shown
        if total < 2 or missing < 1:
            return
        if best is None or missing > best["missing"]:
            best = {
                "missing": missing,
                "total": total,
                "shown": shown,
                "document": document,
                "field": field,
                "value": value,
            }

    for group in getattr(expansion, "groups", None) or []:
        if not getattr(group, "truncated", False):
            continue
        doc = docs.get(group.document)
        members = (
            doc.groups.get(group.field, {}).get(group.value, [])
            if doc is not None
            else []
        )
        consider(
            group.document, group.field, group.value,
            len(members), len(group.chunk_ids),
        )

    if not getattr(expansion, "groups", None):
        settings = getattr(graph, "settings", None)
        for chunk_id in _cited_chunks(assembled, cited_numbers):
            document = expansion.chunk_documents.get(chunk_id)
            doc = docs.get(document)
            if doc is None or chunk_id not in doc.fields:
                continue
            try:
                allowed, _ = graph._chain(doc, chunk_id, False, settings)
            except Exception:
                continue
            if not allowed:
                continue
            ref = allowed[0]  # narrowest group around the cited page
            shown = len([m for m in ref.members if m in in_evidence])
            consider(document, ref.field, ref.value, len(ref.members), shown)

    return best


def follow_up_question(question: str) -> str:
    return f"List all: {question.strip()}"


def append_more_note(text: str, more: dict[str, Any], question: str) -> str:
    n = int(more["missing"])
    note = (
        f"\n\n...and {n} more. "
        f"Ask \u201c{follow_up_question(question)}\u201d to see the full list."
    )
    return text.rstrip() + note