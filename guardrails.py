"""Deterministic guardrails shared by /answer and /answer_v2.

Policy: a guardrail removes the specific item it can prove is unsupported.
It never withholds a whole answer because of style (a missing citation, a
count, a number format). An answer is blocked only when nothing in it
survives. Everything here is plain Python: no model, no network, no LLM call.

Unit of citation: a list item, bullet or paragraph line (see answer_blocks).
A number is grounded when it appears anywhere in the evidence the model was
given (cited or not), so a number attached to the wrong citation is not
treated as invented; a page or row number is grounded by the locator of the
reference cited in the same item ("page 6").
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import logging
import math
import re
from typing import Any, Mapping

logger = logging.getLogger(__name__)


@dataclass
class GuardrailReport:
    passed: bool
    stage: str
    reason: str
    checks: list[dict[str, Any]] = field(default_factory=list)
    metrics: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def summary(self, limit: int = 240) -> str:
        """One line for logs or a debug message: the reason and what failed."""
        parts = [self.reason]
        for check in self.checks:
            if not check.get("passed", True):
                detail = check.get("detail")
                if isinstance(detail, dict):
                    detail = detail.get("claim") or detail
                parts.append(f"{check.get('name')}: {str(detail)[:limit]}")
        for failure in self.metrics.get("numeric_failures", [])[:3]:
            parts.append(f"numeric: {failure}")
        return " | ".join(parts)[:1000]


def validate_embedding(vector: Any, expected_dim: int, *, norm_tolerance: float = 0.02) -> GuardrailReport:
    """Reject malformed, non-finite, zero, or unexpectedly unnormalized vectors."""
    try:
        import numpy as np
        arr = np.asarray(vector, dtype=np.float32)
    except Exception as exc:
        return GuardrailReport(False, "embedding", f"embedding_not_numeric: {exc}")

    checks = []
    shape_ok = arr.ndim == 1 and arr.shape[0] == int(expected_dim)
    checks.append({"name": "dimension", "passed": shape_ok, "detail": f"shape={arr.shape}, expected=({expected_dim},)"})
    finite_ok = bool(np.isfinite(arr).all())
    checks.append({"name": "finite_values", "passed": finite_ok, "detail": "all values must be finite"})
    norm = float(np.linalg.norm(arr)) if arr.ndim == 1 and finite_ok else 0.0
    nonzero_ok = math.isfinite(norm) and norm > 1e-8
    checks.append({"name": "nonzero_norm", "passed": nonzero_ok, "detail": f"norm={norm:.6f}"})
    normalized_ok = nonzero_ok and abs(norm - 1.0) <= norm_tolerance
    checks.append({"name": "normalized", "passed": normalized_ok, "detail": f"norm={norm:.6f}, tolerance={norm_tolerance}"})
    passed = all(item["passed"] for item in checks)
    return GuardrailReport(passed, "embedding", "passed" if passed else "invalid_embedding", checks, {"dimension": int(arr.shape[0]) if arr.ndim == 1 else None, "norm": norm})


def validate_ocr_references(references: Mapping[int, Mapping[str, Any]], *, min_score: float = 0.0) -> GuardrailReport:
    """Validate every OCR reference before it can be included in an LLM prompt."""
    checks: list[dict[str, Any]] = []
    failures: list[str] = []
    for number, ref in references.items():
        if not isinstance(ref, Mapping):
            failures.append(f"reference_{number}_not_mapping")
            continue
        asset = str(ref.get("asset_id") or "").strip()
        document = str(ref.get("document") or "").strip()
        ocr_text = str(ref.get("ocr_text") or "").strip()
        try:
            score = float(ref.get("ocr_score", 0.0))
            semantic = float(ref.get("ocr_semantic_score", 0.0))
        except (TypeError, ValueError):
            score, semantic = float("nan"), float("nan")
        valid = bool(asset and document and ocr_text) and math.isfinite(score) and math.isfinite(semantic) and score >= min_score and -1.0 <= semantic <= 1.0
        checks.append({"name": f"ocr_reference_{number}", "passed": valid, "detail": f"asset={bool(asset)}, document={bool(document)}, text_chars={len(ocr_text)}, score={score}, semantic={semantic}"})
        if not valid:
            failures.append(f"invalid_ocr_reference_{number}")
    passed = not failures and bool(references)
    return GuardrailReport(passed, "ocr_evidence", "passed" if passed else ("no_ocr_references" if not references else ";".join(failures)), checks, {"ocr_reference_count": len(references)})


def filter_valid_ocr_references(
    references: Mapping[int, Mapping[str, Any]],
    *,
    min_score: float = 0.0,
) -> tuple[dict[int, Mapping[str, Any]], GuardrailReport]:
    """Keep well-formed OCR records and report invalid records individually."""
    valid: dict[int, Mapping[str, Any]] = {}
    checks: list[dict[str, Any]] = []
    invalid: list[int] = []

    for number, reference in references.items():
        report = validate_ocr_references({number: reference}, min_score=min_score)
        checks.extend(report.checks)
        if report.passed:
            valid[number] = reference
        else:
            invalid.append(number)

    passed = bool(valid)
    if passed and invalid:
        reason = "passed_with_omissions"
    elif passed:
        reason = "passed"
    elif references:
        reason = "no_valid_ocr_references"
    else:
        reason = "no_ocr_references"

    return valid, GuardrailReport(
        passed,
        "ocr_evidence",
        reason,
        checks,
        {
            "ocr_reference_count": len(references),
            "valid_reference_count": len(valid),
            "invalid_reference_count": len(invalid),
            "invalid_references": invalid,
        },
    )


_CITATION_RE = re.compile(r"\[(\d+(?:\s*[,\-–]\s*\d+)*)\]")
# A sign belongs to the number only at the start of the text or after a
# delimiter. A hyphen between digits remains a range separator. "1,000" is
# one number, not "1" and "000".
_NUMBER_RE = re.compile(
    r"(?<![A-Za-z])(?:(?<![^\s(\[=:])[-+\u2212](?=\d))?"
    r"(?:\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:[.,]\d+)?)\s*%?"
)
_LIST_MARKER_RE = re.compile(r"^\s*(?:(?:\*\*|__)\s*)?(?:[-*\u2022]|\d+[.)])\s+")
_STEP_LABEL_RE = re.compile(
    r"^\s*(?:\*\*|__)?\s*steps?\s+\d+\s*[:.)\-\u2013]?\s*(?:\*\*|__)?\s*",
    re.IGNORECASE,
)
_RULE_RE = re.compile(r"^[-*_`#|:\s]+$")


def _citation_numbers(text: str) -> set[int]:
    numbers: set[int] = set()
    for match in _CITATION_RE.finditer(text or ""):
        body = match.group(1).replace("–", "-")
        for part in re.split(r"\s*,\s*", body):
            if "-" in part:
                try:
                    left, right = (int(x.strip()) for x in part.split("-", 1))
                    if 0 <= right - left <= 100:
                        numbers.update(range(left, right + 1))
                except ValueError:
                    continue
            else:
                try:
                    numbers.add(int(part.strip()))
                except ValueError:
                    continue
    return numbers


def answer_blocks(text: str) -> list[dict[str, Any]]:
    """Split an answer into citation units.

    A unit is a heading, a list item (with its indented continuation lines)
    or a paragraph line. Each has ``kind``, ``text`` and ``citations``.
    """
    blocks: list[dict[str, Any]] = []
    in_item = False
    for line_index, raw in enumerate((text or "").splitlines()):
        line = raw.rstrip()
        stripped = line.strip()
        if not stripped:
            in_item = False
            continue
        if _RULE_RE.fullmatch(stripped):
            continue
        if stripped.startswith("#"):
            blocks.append({
                "kind": "heading",
                "text": stripped.lstrip("#").strip(),
                "line_indices": [line_index],
            })
            in_item = False
            continue
        marker = _LIST_MARKER_RE.match(line)
        if marker:
            blocks.append({
                "kind": "item",
                "text": line[marker.end():].strip(),
                "indent": len(line.expandtabs(4)) - len(line.expandtabs(4).lstrip(" ")),
                "line_indices": [line_index],
            })
            in_item = True
        elif in_item and raw[:1].isspace() and blocks:
            blocks[-1]["text"] += " " + stripped
            blocks[-1]["line_indices"].append(line_index)
        else:
            blocks.append({
                "kind": "paragraph",
                "text": stripped,
                "line_indices": [line_index],
            })
            in_item = False
    for position, block in enumerate(blocks):
        block["citations"] = _citation_numbers(block["text"])
        following = blocks[position + 1] if position + 1 < len(blocks) else None
        block["has_children"] = bool(
            block["kind"] == "item"
            and following
            and following["kind"] == "item"
            and following["indent"] > block["indent"]
        )
    return blocks


def _source_text(ref: Mapping[str, Any], graph: Any) -> str:
    if ref.get("evidence_type") in {"image_ocr", "linked_image_ocr"}:
        return str(ref.get("ocr_text") or "")
    chunk_id, document = ref.get("chunk_id"), ref.get("document")
    if not chunk_id or not document or graph is None:
        return ""
    try:
        record = graph.get(chunk_id, document) or {}
    except Exception:
        return ""
    if isinstance(record, Mapping):
        for key in ("text", "chunk_text", "content", "page_content", "embedding_text"):
            value = record.get(key)
            if isinstance(value, str) and value.strip():
                return value
    return ""


def evidence_texts(references: Mapping[int, Mapping[str, Any]], graph: Any) -> dict[int, str]:
    """The source text of every reference (chunk text or OCR text)."""
    return {number: _source_text(ref, graph) for number, ref in references.items()}


def _locator_numbers(ref: Mapping[str, Any], body: str) -> set[str]:
    """Page/row numbers of a reference, valid only when the item names that field ("page 6")."""
    locator = ref.get("locator")
    if not isinstance(locator, Mapping):
        return set()
    words = set(re.findall(r"[a-z]+", body.lower()))
    return {
        _num_key(v)
        for key, value in locator.items()
        if words & set(re.findall(r"[a-z]+", str(key).lower()))
        for v in _numbers(str(value))
    }


def _numbers(text: str) -> list[str]:
    return [
        token.strip()
        for token in _NUMBER_RE.findall(text or "")
    ]


def _num_key(token: str) -> str:
    """Normalize numeric spelling without discarding sign or percent."""
    t = re.sub(r"\s+", "", token)
    t = t.replace("\u2212", "-")

    percent = t.endswith("%")
    t = t.rstrip("%")

    negative = t.startswith("-")
    t = t.lstrip("+-")

    t = (
        t.replace(",", "")
        if re.fullmatch(r"\d{1,3}(?:,\d{3})+(?:\.\d+)?", t)
        else t.replace(",", ".")
    )

    try:
        t = format(float(t), "g")
    except ValueError:
        pass

    sign = "-" if negative else ""
    return sign + t + ("%" if percent else "")

def drop_blocks(answer: str, remove: set[int]) -> str:
    """Remove the lines of the given answer_blocks, plus a list label left with no children."""
    blocks = answer_blocks(answer)
    remove = set(remove)
    for i in reversed(range(len(blocks))):
        if not blocks[i]["has_children"]:
            continue
        kids = []
        for j in range(i + 1, len(blocks)):
            child = blocks[j]
            if child["kind"] != "item" or child["indent"] <= blocks[i]["indent"]:
                break
            kids.append(j)
        if kids and all(k in remove for k in kids):
            remove.add(i)
    gone = {n for i in remove for n in blocks[i]["line_indices"]}
    kept: list[str] = []
    for n, line in enumerate(answer.splitlines(keepends=True)):
        if n in gone or (not line.strip() and kept and not kept[-1].strip()):
            continue
        kept.append(line)
    return "".join(kept).strip()


def _strip_invalid_citations(text: str, references: Mapping[int, Any]) -> str:
    def fix(match: re.Match) -> str:
        numbers = _citation_numbers(match.group(0))
        keep = sorted(n for n in numbers if n in references)
        if len(keep) == len(numbers):
            return match.group(0)
        return "[" + ", ".join(map(str, keep)) + "]" if keep else ""
    return _CITATION_RE.sub(fix, text)


def check_answer(text: str, references: Mapping[int, Mapping[str, Any]], graph: Any) -> tuple[str, GuardrailReport]:
    """Return (answer, report). Removes only what can be proven wrong:

    * an item whose number appears nowhere in the evidence (invented value);
    * a citation number that does not exist (the marker is removed).

    passed is False only when nothing is left after that.
    """
    answer = (text or "").strip()
    if not answer:
        return "", GuardrailReport(False, "final_answer", "empty_answer")

    texts = evidence_texts(references, graph)
    if not any(t.strip() for t in texts.values()):
        # Evidence unreadable = a wiring problem, not a claim about the answer.
        logger.warning("Guardrail skipped: no readable evidence for %d references", len(references))
        return answer, GuardrailReport(True, "final_answer", "passed_unverified", [], {"unverified": True})

    known = {_num_key(v) for v in _numbers(" ".join(texts.values()))}
    blocks = answer_blocks(answer)
    cited = _citation_numbers(answer)
    # Counts the answer derives itself: "the 3 causes" of a 3-item list, or of 3 cited records.
    known |= {str(sum(b["kind"] == "item" for b in blocks)), str(len(cited & set(references)))}
    invalid = sorted(n for n in cited if n not in references)

    failures: list[dict[str, Any]] = []
    bad: set[int] = set()
    for index, block in enumerate(blocks):
        body = _CITATION_RE.sub("", block["text"])
        if block["kind"] == "heading" or body.rstrip().rstrip("*_ ").endswith(":"):
            continue  # headings and lead-in lines assert no value
        body = _STEP_LABEL_RE.sub("", body, count=1)
        own = known.union(*(_locator_numbers(references[n], body) for n in block["citations"] if n in references))
        missing = [v for v in _numbers(body) if _num_key(v) not in own]
        if missing:
            bad.add(index)
            failures.append({
                "sentence": block["text"][:240],
                "unsupported_numbers": missing,
                "citations": sorted(block["citations"]),
            })

    cleaned = drop_blocks(answer, bad) if bad else answer
    if invalid:
        cleaned = _strip_invalid_citations(cleaned, references)
    survives = any(b["kind"] != "heading" for b in answer_blocks(cleaned))

    checks = [
        {"name": "numeric_claim_grounding", "passed": not failures, "detail": f"removed={len(failures)}"},
        {"name": "citation_mapping", "passed": not invalid, "detail": f"invalid={invalid} (markers removed)"},
    ]
    reason = "passed" if survives and not failures else ("passed_with_omissions" if survives else "unsupported_numeric_claims")
    return (cleaned if survives else answer), GuardrailReport(
        survives, "final_answer", reason, checks,
        {"numeric_failures": failures, "invalid_citations": invalid,
         "uncited_items": sum(1 for b in blocks if b["kind"] != "heading" and not b["citations"])},
    )


def verify_final_answer(text: str, references: Mapping[int, Mapping[str, Any]], graph: Any) -> GuardrailReport:
    """Report only. Blocks (passed=False) when no grounded content would remain."""
    return check_answer(text, references, graph)[1]
