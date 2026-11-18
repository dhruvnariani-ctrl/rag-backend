"""Deterministic query analysis (no LLM call).

Turns a question into a small structured plan the retrieval layer can
act on: intent, exhaustiveness, keywords and entities, requested
counts, and which documents the user restricted the question to.

Nothing here names a document type or a domain term. Document names
are learned from the data through DocumentRegistry, and intent comes
from the sentence structure ("list", "why", "compare", ...). The words
that name a kind of document ("peel document", "lease agreement") are a
general list that can be extended with DOCUMENT_NOUNS in the
environment.

The analyzer never judges whether the corpus can answer the question;
that is decided after retrieval by the completeness validator.
"""

from __future__ import annotations

import os
import re
from collections import Counter
from dataclasses import asdict, dataclass, field
from difflib import SequenceMatcher
from typing import Any, Iterable

from schema_discovery import document_of

# ============================================================
# Language patterns (sentence structure only)
# ============================================================

_COMPARE = re.compile(
    r"\b(?:compare|compared|comparing|comparison|contrast|versus|vs|"
    r"differences?\s+between|differ|differs|similarit(?:y|ies))\b"
)
_SUMMARY = re.compile(
    r"\b(?:summari[sz]e|summary|overview|outline|gist|in\s+brief|"
    r"what\s+is\s+(?:this|the)\s+(?:document|file|report|sheet)\s+about)\b"
)
_EXPLAIN = re.compile(
    r"\b(?:explain|explanation|why|"
    r"how\s+(?:does|do|did|is|are|can|could)|describe|elaborate|"
    r"reasons?\s+(?:for|why|behind)|walk\s+me\s+through|what\s+happens)\b"
)
_COUNT = re.compile(
    r"\b(?:how\s+many|number\s+of|count\s+of|total\s+number|count\s+the)\b"
)
_IDENTIFIER_NUMBER_OF = re.compile(
    r"\b(?:document|serial|reference|phone|telephone|"
    r"model|part|invoice|order|registration|identification|"
    r"tracking)\s+number\s+of\b"
)
_EXHAUSTIVE = re.compile(
    r"\b(?:all|every|each|entire|complete|everything|full\s+list|"
    r"enumerate)\b"
)
_LIST = re.compile(r"\b(?:list|enumerate|itemi[sz]e)\b")

# "what are the ...", and its modal forms: "what can be the ...",
# "which could be the ...". All of them ask for a set of items.
_WHAT_ARE = re.compile(
    r"\b(?:what|which)\s+"
    r"(?:are|were|can\s+be|could\s+be|may\s+be|might\s+be|would\s+be|"
    r"should\s+be)\s+"
    r"(?:the|all|those|these|some|any|possible|different|various)\b"
)
_FACT = re.compile(
    r"^\s*(?:what|who|whom|whose|when|where|which|"
    r"how\s+(?:much|long|often|tall|old|big|many)|"
    r"is|are|was|were|does|do|did|can|could|has|have)\b"
)
_DEICTIC = re.compile(
    r"\b(?:this|that|these|those|it|its|the\s+above|the\s+same|such)\b"
)
_TOKEN = re.compile(r"[a-z0-9]+(?:[._/&-][a-z0-9]+)*")
_NUMBER = re.compile(r"\b(\d{1,4})\b(?=\s+(?:[a-z-]+\s+){0,2}[a-z]{3,})")
_QUOTED = re.compile(r"[\"\u201c]([^\"\u201d]{2,80})[\"\u201d]")
_CODE = re.compile(
    r"\b[A-Za-z]*\d[\w./-]*\b|\b[A-Z]{2,}(?:[/-][A-Za-z0-9]+)*\b"
)
_CAPITALIZED_PHRASE = re.compile(r"\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)+\b")

LIMIT_WORDS = {
    "top", "first", "last", "best", "worst", "latest", "recent", "next",
}
LOCATOR_WORDS = {
    "page", "pages", "row", "rows", "table", "step", "steps", "section",
    "figure", "chapter", "sheet", "cell", "no", "number", "id", "item",
}

# Words that name a kind of document. A document name followed (or
# preceded) by one of these restricts the question to that document.
# Words that are common in ordinary sentences (minutes, plan, form,
# list, notes) are deliberately left out. Extend with the
# DOCUMENT_NOUNS environment variable (comma separated).
DOC_NOUNS = (
    "document|doc|file|sheet|report|register|workbook|spreadsheet|pdf|"
    "docx|excel|csv|diagram|procedure|instruction|manual|record|"
    "agreement|contract|policy|handbook|statement|guide|specification|"
    "spec|checklist|template|presentation|deck|slides|letter|memo|"
    "proposal|ledger|worksheet"
)

STOPWORDS = frozenset("""
a an the and or but if then else of on in at by for with without from to
into onto over under about above below between among through during
before after as is are was were be been being am do does did done has
have had having can could should would will shall may might must not no
nor so than too very just also only own same such this that these those
it its itself he she they them their there here what which who whom
whose when where why how any some each every all both either neither
more most much many few less least other another i me my we us our you
your yours
""".split())

FUNCTION_WORDS = frozenset("""
occur occurs occurred happen happens happened exist exists existed mean
means meant work works used use uses using get gets got make makes made
""".split())

INTENT_WORDS = frozenset("""
list enumerate itemize itemise explain explanation describe elaborate
compare comparison comparing contrast summarize summarise summary
overview give show tell find provide please identify state mention
""".split())

GENERIC_PLACEHOLDERS = frozenset("""
issue issues effect effects problem problems thing things topic item
items one stuff matter case situation point document documents
information detail details
""".split())

GENERIC_TITLE_TERMS = frozenset("""
document documents table diagram page row column sheet cell section
report record file text chapter
""".split())


def document_nouns() -> str:
    """Regex alternation of the words that name a kind of document.

    The built-in list plus any words in DOCUMENT_NOUNS, read at call
    time so the value set in .env is always the one used.
    """

    extra = [
        re.escape(word.strip().lower())
        for word in os.getenv("DOCUMENT_NOUNS", "").split(",")
        if word.strip()
    ]

    return "|".join([DOC_NOUNS, *extra]) if extra else DOC_NOUNS


# ============================================================
# Document registry (learned from the data)
# ============================================================

def _text_of(record: dict[str, Any]) -> str:
    for key in (
        "text", "chunk_text", "content", "page_content", "embedding_text",
    ):
        value = record.get(key)

        if isinstance(value, str) and value.strip():
            return value

    return ""


def _title_terms(record: dict[str, Any]) -> set[str]:
    """Letters-only terms from the first two lines of a chunk's text."""

    lines = [
        line.strip()
        for line in _text_of(record).splitlines()
        if line.strip()
    ][:2]

    terms: set[str] = set()

    for line in lines:
        value = line.split(":", 1)[1] if ":" in line else line
        terms.update(re.findall(r"[a-z]{4,}", value.lower()))

    return terms - STOPWORDS - GENERIC_TITLE_TERMS


def load_env_aliases(
    value: str | None = None,
) -> dict[str, list[str]]:
    """Parse DOCUMENT_ALIASES: 'doc=alias one|alias two;doc2=alias'."""

    raw = os.getenv("DOCUMENT_ALIASES", "") if value is None else value
    aliases: dict[str, list[str]] = {}

    for part in raw.split(";"):
        if "=" not in part:
            continue

        document, names = part.split("=", 1)
        document = document.strip()

        if not document:
            continue

        aliases[document] = [
            name.strip().lower()
            for name in names.split("|")
            if name.strip()
        ]

    return aliases


class DocumentRegistry:
    """Maps names used in questions to document IDs.

    aliases: document -> names that may restrict a question to that
             document when used with a document noun ("peel document").
    auto_terms: document -> distinctive title words learned from the
             data. These only produce soft hints, never a restriction.
    """

    def __init__(
        self,
        aliases: dict[str, Iterable[str]],
        auto_terms: dict[str, Iterable[str]] | None = None,
    ):
        self.documents = sorted(aliases)

        self._aliases = {
            document: tuple(
                sorted(
                    {name.lower() for name in names if name},
                    key=len,
                    reverse=True,
                )
            )
            for document, names in aliases.items()
        }

        self._auto = {
            document: tuple(sorted({term.lower() for term in terms}))
            for document, terms in (auto_terms or {}).items()
        }

    @classmethod
    def from_records(
        cls,
        records: Iterable[dict[str, Any]],
        doc_field: str = "doc_key",
        extra_aliases: dict[str, Iterable[str]] | None = None,
        min_coverage: float = 0.5,
        max_other_coverage: float = 0.2,
        max_terms: int = 6,
    ) -> "DocumentRegistry":

        extra_aliases = extra_aliases or {}

        counts: dict[str, int] = Counter()
        presence: dict[str, Counter[str]] = {}

        for record in records:
            document = document_of(record, doc_field)

            counts[document] += 1
            presence.setdefault(document, Counter()).update(
                _title_terms(record)
            )

        aliases: dict[str, list[str]] = {}

        for document in counts:
            names = {
                document.lower(),
                re.sub(r"[_:\-]+", " ", document.lower()).strip(),
            }
            names.update(
                name.lower() for name in extra_aliases.get(document, [])
            )
            aliases[document] = sorted(names)

        auto: dict[str, list[str]] = {}

        if len(counts) >= 2:
            for document, total in counts.items():
                others = [other for other in counts if other != document]
                chosen = []

                for term, seen in presence[document].most_common():
                    if seen / total < min_coverage:
                        break

                    if all(
                        presence[other][term] / counts[other]
                        <= max_other_coverage
                        for other in others
                    ):
                        chosen.append(term)

                    if len(chosen) >= max_terms:
                        break

                auto[document] = chosen

        return cls(aliases, auto)

    def resolve(self, name: str) -> str | None:
        """Case-insensitive document ID lookup."""

        wanted = str(name).strip().lower()

        for document in self.documents:
            if document.lower() == wanted:
                return document

        return None

    @staticmethod
    def _present(question_lower: str, alias: str) -> bool:
        pattern = rf"(?<![a-z0-9]){re.escape(alias)}(?![a-z0-9])"

        return re.search(pattern, question_lower) is not None

    @staticmethod
    def _has_cue(
        question_lower: str,
        alias: str,
        nouns: str | None = None,
    ) -> bool:
        a = re.escape(alias)
        nouns = nouns or document_nouns()

        patterns = (
            rf"(?<![a-z0-9]){a}(?:\s+[a-z0-9&-]+){{0,2}}?\s+"
            rf"(?:{nouns})\b",
            rf"\b(?:{nouns})[\s:=]+"
            rf"(?:named\s+|called\s+|titled\s+)?{a}(?![a-z0-9])",
        )

        return any(
            re.search(pattern, question_lower) for pattern in patterns
        )

    def find(
        self,
        question_lower: str,
    ) -> tuple[list[str], list[str]]:
        """Return (restricting documents, soft hints)."""

        strict: list[str] = []
        hints: list[str] = []
        nouns = document_nouns()

        for document in self.documents:
            named = [
                alias
                for alias in self._aliases.get(document, ())
                if self._present(question_lower, alias)
            ]

            if any(
                self._has_cue(question_lower, alias, nouns)
                for alias in named
            ):
                strict.append(document)
                continue

            if named or any(
                self._present(question_lower, term)
                for term in self._auto.get(document, ())
            ):
                hints.append(document)

        return strict, hints

    def describe(self) -> dict[str, dict[str, list[str]]]:
        """Printable summary so the learned names can be reviewed."""

        return {
            document: {
                "aliases": list(self._aliases.get(document, ())),
                "auto_terms": list(self._auto.get(document, ())),
            }
            for document in self.documents
        }


# ============================================================
# Analysis result
# ============================================================

@dataclass
class QueryAnalysis:
    question: str
    intent: str = "general"
    wants_list: bool = False
    wants_count: bool = False
    wants_explanation: bool = False
    wants_comparison: bool = False
    wants_summary: bool = False
    wants_fact: bool = False
    exhaustive: bool = False
    needs_all_related: bool = False
    needs_synthesis: bool = False
    expected_count: int | None = None
    requested_limit: int | None = None
    keywords: list[str] = field(default_factory=list)
    content_keywords: list[str] = field(default_factory=list)
    entities: list[str] = field(default_factory=list)
    document_scope: list[str] = field(default_factory=list)
    scope_source: str = "none"
    document_hints: list[str] = field(default_factory=list)
    unknown_documents: list[str] = field(default_factory=list)
    missing_subject: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# ============================================================
# Helpers
# ============================================================

def _dedupe(items: Iterable[str]) -> list[str]:
    return list(dict.fromkeys(item for item in items if item))


def _extract_entities(question: str) -> list[str]:
    found = [match.strip() for match in _QUOTED.findall(question)]
    found += _CODE.findall(question)
    found += _CAPITALIZED_PHRASE.findall(question)

    return _dedupe(found)


def _extract_counts(question_lower: str) -> tuple[int | None, int | None]:
    """Return (expected_count, requested_limit) from a number."""

    for match in _NUMBER.finditer(question_lower):
        words = re.findall(r"[a-z]+", question_lower[: match.start()])
        previous = words[-1] if words else ""
        number = int(match.group(1))

        if previous in LIMIT_WORDS:
            return None, number

        if previous in LOCATOR_WORDS:
            continue

        return number, None

    return None, None


# ============================================================
# Public API
# ============================================================

def analyze_query(
    question: str,
    registry: DocumentRegistry | None = None,
    explicit_documents: Iterable[str] | None = None,
) -> QueryAnalysis:
    """Analyze a question deterministically."""

    if not question or not question.strip():
        raise ValueError("Question cannot be empty.")

    text = " ".join(question.split())
    lowered = text.lower()

    wants_comparison = bool(_COMPARE.search(lowered))
    wants_summary = bool(_SUMMARY.search(lowered))
    wants_explanation = bool(_EXPLAIN.search(lowered))
    wants_count = bool(_COUNT.search(lowered)) and not bool(
    _IDENTIFIER_NUMBER_OF.search(lowered)
    )
    exhaustive = bool(_EXHAUSTIVE.search(lowered)) or wants_count

    wants_list = bool(
        _LIST.search(lowered)
        or _WHAT_ARE.search(lowered)
        or exhaustive
    )

    wants_fact = bool(_FACT.search(lowered))

    if wants_comparison:
        intent = "compare"
    elif wants_summary:
        intent = "summary"
    elif wants_explanation:
        intent = "explain"
    elif wants_list:
        intent = "list"
    elif wants_fact:
        intent = "fact"
    else:
        intent = "general"

    expected_count = requested_limit = None

    if wants_list:
        expected_count, requested_limit = _extract_counts(lowered)

    needs_all_related = bool(
        (exhaustive or _LIST.search(lowered)) and requested_limit is None
    )

    tokens = _TOKEN.findall(lowered)

    keywords = _dedupe(
        token
        for token in tokens
        if token not in STOPWORDS
        and token not in INTENT_WORDS
        and token not in FUNCTION_WORDS
        and (len(token) > 1 or token.isdigit())
    )

    content_keywords = [
        token for token in keywords if token not in GENERIC_PLACEHOLDERS
    ]

    missing_subject = bool(
        _DEICTIC.search(lowered) and not content_keywords
    )

    # ---------------- document scope ----------------

    scope: list[str] = []
    scope_source = "none"
    hints: list[str] = []
    unknown: list[str] = []

    explicit = [
        str(name).strip()
        for name in (explicit_documents or [])
        if str(name).strip()
    ]

    if explicit:
        for name in explicit:
            resolved = registry.resolve(name) if registry else name

            if resolved is None:
                unknown.append(name)
            elif resolved not in scope:
                scope.append(resolved)

        scope_source = "explicit" if scope else "explicit_unknown"

    elif registry is not None:
        strict, soft = registry.find(lowered)

        if strict:
            scope = strict
            scope_source = "mentioned"
        elif wants_comparison and len(soft) >= 2:
            scope = soft
            scope_source = "comparison_mentions"
        else:
            hints = soft

    return QueryAnalysis(
        question=text,
        intent=intent,
        wants_list=wants_list,
        wants_count=wants_count,
        wants_explanation=wants_explanation,
        wants_comparison=wants_comparison,
        wants_summary=wants_summary,
        wants_fact=wants_fact and not (
            wants_comparison or wants_summary or wants_explanation
            or wants_list
        ),
        exhaustive=exhaustive,
        needs_all_related=needs_all_related,
        needs_synthesis=bool(
            wants_comparison or wants_summary or wants_explanation
        ),
        expected_count=expected_count,
        requested_limit=requested_limit,
        keywords=keywords,
        content_keywords=content_keywords,
        entities=_extract_entities(text),
        document_scope=scope,
        scope_source=scope_source,
        document_hints=hints,
        unknown_documents=unknown,
        missing_subject=missing_subject,
    )


def correct_query_spelling(
    question: str,
    candidates: Iterable[dict[str, Any]],
) -> tuple[str, list[dict[str, str]]]:
    """Correct only clear query typos against the retrieved corpus vocabulary."""
    candidate_counts: Counter[str] = Counter()
    evidence_terms: set[str] = set()

    def add_text(value: Any, terms: set[str]) -> None:
        if isinstance(value, str):
            terms.update(re.findall(r"[a-z]{4,}", value.lower()))
        elif isinstance(value, dict):
            for key, nested in value.items():
                if str(key).lower() in {
                    "id", "chunk_id", "source_chunk_id", "qdrant_point_id"
                }:
                    continue
                add_text(nested, terms)
        elif isinstance(value, (list, tuple)):
            for nested in value:
                add_text(nested, terms)

    for candidate in candidates:
        if not isinstance(candidate, dict):
            continue
        terms: set[str] = set()
        add_text(candidate.get("text"), terms)
        add_text(candidate.get("metadata"), terms)
        candidate_counts.update(terms)
        evidence_terms.update(terms)

    excluded = (
        STOPWORDS
        | FUNCTION_WORDS
        | INTENT_WORDS
        | GENERIC_PLACEHOLDERS
    )
    corrections: list[dict[str, str]] = []
    corrected = question

    for original in re.findall(
        r"[A-Za-z0-9]+(?:[._/&-][A-Za-z0-9]+)*",
        question,
    ):
        word = original.lower()
        if (
            len(word) < 4
            or not word.isalpha()
            or word in evidence_terms
            or word in excluded
        ):
            continue

        matches = sorted(
            (
                (SequenceMatcher(None, word, candidate).ratio(), candidate)
                for candidate in evidence_terms
                if candidate_counts[candidate] >= 2
                and abs(len(candidate) - len(word)) <= 2
            ),
            reverse=True,
        )
        if not matches:
            continue

        best_score, replacement = matches[0]
        second_score = matches[1][0] if len(matches) > 1 else 0.0
        if best_score < 0.75 or best_score - second_score < 0.2:
            continue

        display_replacement = (
            replacement.upper()
            if original.isupper()
            else replacement.capitalize()
            if original.istitle()
            else replacement
        )
        corrected = re.sub(
            rf"\b{re.escape(original)}\b",
            display_replacement,
            corrected,
            count=1,
            flags=re.IGNORECASE,
        )
        corrections.append({
            "original": original,
            "corrected": display_replacement,
        })
        if len(corrections) >= 2:
            break

    return corrected, corrections
