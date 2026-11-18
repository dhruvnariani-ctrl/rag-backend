"""Retrieval-side redaction of restricted details (contacts, document numbers).

Additive by design:
* Nothing here changes retrieval, ranking, chunking, Qdrant or the model.
* Text without restricted details passes through byte-for-byte unchanged.
* Every public entry point fails OPEN: an internal error is logged and the
  original value is returned, so an answer is never blocked by this module
  (set REDACTION_FAIL_CLOSED=true to reverse that for the final result).
* No LLM, no network. Plain regular expressions plus a small registry of
  document numbers learned from the text it has already seen.

What is detected (deliberately conservative; names are NOT detected):
  email            any e-mail address
  phone            +country-code numbers, Indian 10-digit mobiles, and any
                   number written after a label such as "Phone:", "Mobile:"
  document number  the value after a label such as "Doc No:", "Document
                   Number:", "SOP No:", "Form No:"; the same value is then
                   redacted wherever it appears bare
  contact          the value after "Contact:", "HR Contact:", "CEO Contact:",
                   "Contact Person:", "Point of Contact:" ...

Environment switches (all optional):
  REDACTION_ENABLED=true        master switch
  REDACTION_IMAGES=flag         flag | hide | off  (images whose OCR text
                                holds restricted details; "flag" only marks
                                them in the response, "hide" removes them)
  REDACTION_CAVEAT=true         add one caveat when something was redacted
  REDACTION_URLS=false          also redact http(s):// and www. links
  REDACTION_FAIL_CLOSED=false   on an internal error, withhold the answer
"""
from __future__ import annotations

import logging
import os
import re
import threading
from dataclasses import dataclass
from typing import Any, Iterable

logger = logging.getLogger("rag.redaction")

PLACEHOLDER_PREFIX = "[REDACTED: "
RESTRICTED_NOTE = (
    "Details shown as [REDACTED: ...] are restricted and must not be "
    "disclosed. If the question asks for them, say that this information "
    "is restricted. Do not guess or reconstruct them."
)
CAVEAT_TEXT = "Some contact details or identifiers are restricted and were redacted."


# --------------------------------------------------------------------------
# Switches
# --------------------------------------------------------------------------

def _flag(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")


def enabled() -> bool:
    return _flag("REDACTION_ENABLED", True)


def image_mode() -> str:
    mode = os.getenv("REDACTION_IMAGES", "flag").strip().lower()
    return mode if mode in ("flag", "hide", "off") else "flag"


# --------------------------------------------------------------------------
# Detectors
# --------------------------------------------------------------------------

_EMAIL = re.compile(
    r"(?<![A-Za-z0-9._%+\-])[A-Za-z0-9._%+\-]+@[A-Za-z0-9\-]+(?:\.[A-Za-z0-9\-]+)+"
)

_URL = re.compile(r"(?i)\b(?:https?://|www\.)[^\s<>\"')\]]+")

# +91 98200 12345, +1 (555) 123-4567 ... needs a "+" and >= 9 digits.
_PHONE_INTL = re.compile(
    r"(?<![\w.+/\-])\+\d{1,3}[\s.\-]?\(?\d{1,5}\)?(?:[\s.\-]?\d{2,5}){1,4}(?![\w])"
)

# Indian mobile: optional 91/0 prefix, then 6-9 followed by 9 digits.
_PHONE_IN_MOBILE = re.compile(
    r"(?<![\d.\-/+])(?:(?:91|0)[\s\-]?)?[6-9]\d{4}[\s\-]?\d{5}(?![\d.\-/%])"
)

# "Phone: 022-2345678", "Mobile no. 98200 12345" ... the number only.
_PHONE_LABELLED = re.compile(
    r"(?i)\b(?:phone|tel|telephone|mobile|mob|whatsapp|helpline|"
    r"contact\s*(?:no|number|num))\b\.?\s*(?:no\.?|number|num)?\s*[:=#\-\u2013]\s*"
    r"(?P<v>\+?\(?\d[\d\s().\-/]{4,}\d)"
)

_DOCNO_LABEL = (
    r"(?:document|doc|form|format|sop|procedure|qms|work\s+instruction|wi(?=[\s.]))"
    r"\s*\.?\s*(?:no|num(?:ber)?|id|code)\b\.?"
)
_DOCNO_VALUE = r"[A-Za-z0-9]+(?:[/\-_.&][A-Za-z0-9]+)*"
_DOCNO = re.compile(
    r"(?i)\b" + _DOCNO_LABEL + r"[ \t]*[:=#|\-\u2013]?[ \t]*(?P<v>" + _DOCNO_VALUE + r")"
)

# "HR Contact: Rahul S, ext 22" -> the value after the colon, up to | ; or EOL.
_CONTACT = re.compile(
    r"(?i)\b(?:(?:document|doc|hr|ceo|cfo|cto|md|emergency|escalation|support|"
    r"helpdesk|help\s+desk|process\s+owner)\s+)?"
    r"(?:contact(?:\s+(?:person|details?|info(?:rmation)?|no\.?|number|name|"
    r"email|e-mail))?|point\s+of\s+contact|poc)\s*[:\uff1a]\s*"
    r"(?P<v>[^\n|;]{2,120})"
)


def _valid_docno(value: str) -> bool:
    """A document number has letters and (digits or separators), 4+ chars."""
    if len(value) < 4 or not re.search(r"[A-Za-z]", value):
        return False
    return bool(re.search(r"\d", value) or re.search(r"[/\-_.&]", value))


@dataclass(frozen=True)
class Span:
    start: int
    end: int
    kind: str


# --------------------------------------------------------------------------
# Registry of document numbers seen so far (so a bare repeat is redacted too)
# --------------------------------------------------------------------------

_KNOWN_MAX = 2000
_known_lock = threading.Lock()
_known: dict[str, None] = {}
_known_re: re.Pattern[str] | None = None


def learn_document_numbers(text: str) -> int:
    """Remember labelled document numbers found in text. Returns how many were new."""
    global _known_re
    if not text:
        return 0
    added = 0
    for match in _DOCNO.finditer(text):
        value = match.group("v")
        if not _valid_docno(value):
            continue
        with _known_lock:
            if value.casefold() in {k.casefold() for k in _known}:
                continue
            if len(_known) >= _KNOWN_MAX:
                _known.pop(next(iter(_known)))
            _known[value] = None
            _known_re = None
            added += 1
    return added


def _known_pattern() -> re.Pattern[str] | None:
    global _known_re
    with _known_lock:
        if _known_re is None and _known:
            values = sorted(_known, key=len, reverse=True)
            _known_re = re.compile(
                r"(?<![A-Za-z0-9])(?:" + "|".join(re.escape(v) for v in values) + r")(?![A-Za-z0-9])",
                re.IGNORECASE,
            )
        return _known_re


def reset_registry() -> None:
    """For tests and reloads."""
    global _known_re
    with _known_lock:
        _known.clear()
        _known_re = None


# --------------------------------------------------------------------------
# Span finding and replacement
# --------------------------------------------------------------------------

def find_spans(text: str, *, learn: bool = True) -> list[Span]:
    if not text or not isinstance(text, str):
        return []
    if learn:
        learn_document_numbers(text)

    spans: list[Span] = []

    for m in _EMAIL.finditer(text):
        spans.append(Span(m.start(), m.end(), "email"))

    if _flag("REDACTION_URLS", False):
        for m in _URL.finditer(text):
            spans.append(Span(m.start(), m.end(), "link"))

    for m in _PHONE_INTL.finditer(text):
        if sum(ch.isdigit() for ch in m.group(0)) >= 9:
            spans.append(Span(m.start(), m.end(), "phone"))
    for m in _PHONE_IN_MOBILE.finditer(text):
        spans.append(Span(m.start(), m.end(), "phone"))
    for m in _PHONE_LABELLED.finditer(text):
        if sum(ch.isdigit() for ch in m.group("v")) >= 6:
            spans.append(Span(m.start("v"), m.end("v"), "phone"))

    for m in _DOCNO.finditer(text):
        if _valid_docno(m.group("v")):
            spans.append(Span(m.start("v"), m.end("v"), "document number"))

    known = _known_pattern()
    if known is not None:
        for m in known.finditer(text):
            spans.append(Span(m.start(), m.end(), "document number"))

    for m in _CONTACT.finditer(text):
        value = m.group("v").rstrip()
        if value.startswith(PLACEHOLDER_PREFIX):
            continue
        spans.append(Span(m.start("v"), m.start("v") + len(value), "contact"))

    return _merge(spans)


def _merge(spans: list[Span]) -> list[Span]:
    if not spans:
        return []
    spans.sort(key=lambda s: (s.start, -(s.end - s.start)))
    merged = [spans[0]]
    for span in spans[1:]:
        last = merged[-1]
        if span.start < last.end:
            if span.end > last.end:
                merged[-1] = Span(last.start, span.end, last.kind)
            continue
        merged.append(span)
    return merged


def has_restricted(text: str) -> bool:
    return bool(find_spans(text))


def redact_text_counted(text: str) -> tuple[str, int]:
    """(redacted text, number of spans replaced). Unchanged text is returned as-is."""
    if not enabled() or not isinstance(text, str) or not text:
        return text, 0
    try:
        spans = find_spans(text)
        if not spans:
            return text, 0
        out: list[str] = []
        cursor = 0
        for span in spans:
            out.append(text[cursor:span.start])
            out.append(f"{PLACEHOLDER_PREFIX}{span.kind}]")
            cursor = span.end
        out.append(text[cursor:])
        return "".join(out), len(spans)
    except Exception:
        logger.exception("redact_text failed; returning the text unchanged")
        return text, 0


def redact_text(text: str) -> str:
    return redact_text_counted(text)[0]


# --------------------------------------------------------------------------
# Structures
# --------------------------------------------------------------------------

# Identifier-like keys are never rewritten.
_SKIP_KEYS = frozenset({
    "asset_id", "image_id", "chunk_id", "chunk_ids", "source_chunk_id",
    "point_id", "document", "documents", "doc_key", "url", "mime",
})


def redact_deep(value: Any, _counter: list[int] | None = None) -> tuple[Any, int]:
    """Redact every string in nested dict/list/tuple data. Returns (new value, count)."""
    counter = _counter if _counter is not None else [0]
    if isinstance(value, str):
        new, n = redact_text_counted(value)
        counter[0] += n
        return new, counter[0]
    if isinstance(value, dict):
        out = {}
        for key, item in value.items():
            out[key] = item if key in _SKIP_KEYS else redact_deep(item, counter)[0]
        return out, counter[0]
    if isinstance(value, list):
        return [redact_deep(item, counter)[0] for item in value], counter[0]
    if isinstance(value, tuple):
        return tuple(redact_deep(item, counter)[0] for item in value), counter[0]
    return value, counter[0]


def redact_for_prompt(evidence: str, conversation_context: str = "") -> tuple[str, str, str]:
    """(evidence, conversation_context, note). note is non-empty when placeholders are present."""
    if not enabled():
        return evidence, conversation_context, ""
    evidence, n1 = redact_text_counted(evidence)
    conversation_context, n2 = redact_text_counted(conversation_context)
    present = PLACEHOLDER_PREFIX in (evidence or "") or PLACEHOLDER_PREFIX in (conversation_context or "")
    return evidence, conversation_context, (RESTRICTED_NOTE if (n1 or n2 or present) else "")


# --------------------------------------------------------------------------
# Images
# --------------------------------------------------------------------------

def _image_key(item: Any) -> tuple[str, str] | None:
    if not isinstance(item, dict):
        return None
    asset = str(item.get("asset_id") or item.get("image_id") or "").strip()
    if not asset:
        return None
    return (str(item.get("document") or "").strip().casefold(), asset)


def _is_restricted_image(item: Any, restricted: frozenset) -> bool:
    key = _image_key(item)
    if key is None:
        return False
    if key in restricted:
        return True
    # Some entries carry no document: fall back to the asset id alone.
    return any(asset == key[1] and not key[0] for _doc, asset in restricted)


# --------------------------------------------------------------------------
# The final result object
# --------------------------------------------------------------------------

def protect_result(result: Any, restricted_assets: Iterable[tuple[str, str]] = ()) -> Any:
    """Redact an Answer-like object in place and return it. Fails open."""
    if result is None or not enabled():
        return result
    try:
        return _protect(result, frozenset(restricted_assets))
    except Exception:
        logger.exception("Result redaction failed")
        if _flag("REDACTION_FAIL_CLOSED", False):
            try:
                result.status = "insufficient"
                result.answer = None
                result.citations = []
                result.references = []
                result.images = []
                result.reason = "redaction_error"
            except Exception:
                pass
        return result


def _protect(result: Any, restricted: frozenset) -> Any:
    restricted = set(restricted)

    # 1. Images whose OCR evidence holds restricted details (inspect BEFORE redacting).
    for ref in getattr(result, "references", None) or []:
        if isinstance(ref, dict) and isinstance(ref.get("ocr_text"), str) and find_spans(ref["ocr_text"]):
            key = _image_key(ref)
            if key:
                restricted.add(key)
    restricted_f = frozenset(restricted)

    total = 0

    for name in ("answer", "user_message", "reason"):
        value = getattr(result, name, None)
        if isinstance(value, str) and value:
            new, n = redact_text_counted(value)
            if n:
                setattr(result, name, new)
                total += n

    for name in ("caveats", "references", "clarification", "verdict"):
        value = getattr(result, name, None)
        if value:
            new, n = redact_deep(value)
            if n:
                setattr(result, name, new)
                total += n

    # 2. Images.
    flagged: list[str] = []
    images = getattr(result, "images", None) or []
    mode = image_mode()
    if images:
        kept = []
        for item in images:
            if mode != "off" and _is_restricted_image(item, restricted_f):
                flagged.append(str((item or {}).get("asset_id") or (item or {}).get("image_id") or ""))
                if mode == "hide":
                    continue
                item = dict(item)
                item["restricted"] = True
            if isinstance(item, dict):
                item, n = redact_deep(item)
                total += n
            kept.append(item)
        result.images = kept

    if not total and not flagged:
        return result

    caveats = getattr(result, "caveats", None)
    if _flag("REDACTION_CAVEAT", True) and total and isinstance(caveats, list) and CAVEAT_TEXT not in caveats:
        caveats.append(CAVEAT_TEXT)

    verdict = getattr(result, "verdict", None)
    if isinstance(verdict, dict):
        verdict["redaction"] = {
            "redacted_spans": total,
            "image_mode": mode,
            "restricted_images": flagged,
        }
    logger.info("Redaction applied | spans=%d | restricted_images=%s | mode=%s", total, flagged, mode)
    return result


# --------------------------------------------------------------------------
# Priming from the loaded graph and the image OCR (once per graph)
# --------------------------------------------------------------------------

_prime_lock = threading.Lock()


def _record_texts(graph: Any) -> Iterable[str]:
    for document in list(getattr(graph, "documents", []) or []):
        records = graph._docs[document].records
        for record in records.values():
            if not isinstance(record, dict):
                continue
            for key in ("text", "chunk_text", "content", "page_content"):
                value = record.get(key)
                if isinstance(value, str) and value.strip():
                    yield value
                    break


def _ocr_candidates(engine: Any) -> list[Any]:
    adapter = getattr(engine, "ocr_retriever", None)
    if adapter is not None and hasattr(adapter, "_load_candidates"):
        return list(adapter._load_candidates() or [])
    client = getattr(engine, "image_client", None)
    if client is None:
        return []
    from config import IMAGES_COLLECTION
    from image_ocr_candidate import load_ocr_candidates
    return list(load_ocr_candidates(client, IMAGES_COLLECTION))


def prime_from_engine(engine: Any) -> frozenset[tuple[str, str]]:
    """Learn document numbers from every chunk and OCR text; return the restricted images.

    Cached on the engine per loaded graph, so it runs once and again after a reload.
    Never raises.
    """
    try:
        graph = getattr(engine, "graph", None)
        key = id(graph)
        state = getattr(engine, "_redaction_state", None)
        if state is not None and state[0] == key:
            return state[1]
        with _prime_lock:
            state = getattr(engine, "_redaction_state", None)
            if state is not None and state[0] == key:
                return state[1]

            texts: list[str] = []
            if graph is not None:
                try:
                    texts.extend(_record_texts(graph))
                except Exception:
                    logger.exception("Could not read chunk text for redaction priming")

            candidates: list[Any] = []
            try:
                candidates = _ocr_candidates(engine)
            except Exception:
                logger.exception("Could not read image OCR for redaction priming")
            texts.extend(str(getattr(c, "text", "") or "") for c in candidates)

            for text in texts:              # pass 1: learn every labelled document number
                learn_document_numbers(text)

            restricted = {                  # pass 2: images whose OCR holds restricted details
                (str(c.document).strip().casefold(), str(c.asset_id).strip())
                for c in candidates
                if find_spans(str(getattr(c, "text", "") or ""), learn=False)
            }
            frozen = frozenset(restricted)
            setattr(engine, "_redaction_state", (key, frozen))
            logger.info(
                "Redaction primed | chunks/ocr scanned=%d | known document numbers=%d | restricted images=%d",
                len(texts), len(_known), len(frozen),
            )
            return frozen
    except Exception:
        logger.exception("Redaction priming failed; continuing without it")
        return frozenset()


class RedactingEngine:
    """Wraps an orchestrator. answer() is the same call with restricted details removed.

    Conversation context is redacted before the model or the follow-up resolver sees
    it, and the returned Answer is redacted before it is returned or stored in memory.
    Every other attribute is passed through to the wrapped engine unchanged.
    """

    def __init__(self, engine: Any) -> None:
        self._engine = engine

    def __getattr__(self, name: str) -> Any:
        return getattr(self.__dict__["_engine"], name)

    def answer(self, question: str, *args: Any, **kwargs: Any) -> Any:
        engine = self._engine
        if not enabled():
            return engine.answer(question, *args, **kwargs)

        restricted: frozenset = frozenset()
        try:
            restricted = prime_from_engine(engine)
            context = kwargs.get("conversation_context")
            if isinstance(context, str) and context:
                kwargs["conversation_context"] = redact_text(context)
        except Exception:
            logger.exception("Redaction pre-processing failed; continuing")

        result = engine.answer(question, *args, **kwargs)
        return protect_result(result, restricted)
