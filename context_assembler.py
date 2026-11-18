"""Generic context assembly and deterministic, lossless compression.

Turns an Expansion (document-scoped evidence from RelationshipGraph)
into text for the LLM without losing any record:

* Records are grouped under their group once (Document > group >
  sub-group), never repeated per record.
* Lines shared by every member of a group are printed once as the
  group's shared context; lines shared by a sub-set of members are
  printed once as a sub-group header. Each member keeps only the
  lines that are unique to it. Nothing is paraphrased or dropped, and
  the module verifies that header + unique lines reproduces every
  original chunk exactly (as a multiset of lines).
* Distinct records are never merged by text similarity. De-duplication
  is by chunk ID only; two chunks with identical text stay two records.
* Every record gets a short reference number [n]. references maps each
  number to the chunk ID, document and locator, so source attribution
  is preserved without long IDs in the prompt.
* Metadata is not repeated per record: relationship numbers, null
  fields and per-chunk JSON are left out. Quality signals that matter
  (low-confidence/unverified links, warnings) are kept as short tags;
  identical warning texts are shown once in a legend.
* If the text does not fit the token budget it is split into several
  parts along group boundaries (multi-pass), never truncated.

No document type or domain field name is referenced here. Locators
and image links come from what schema discovery found (LOCATOR_FIELDS
is only a fallback when nothing was discovered).
"""

from __future__ import annotations

import json
import logging
import math
import os
import re
import urllib.request
from collections import Counter
from dataclasses import dataclass, field
from time import perf_counter
from typing import Any, Callable, Iterable

from schema_discovery import (
    DEFAULT_IMAGE_FIELDS,
    get_relationships,
    scalar_fields,
)
from text_pruner import prune_lines

logger = logging.getLogger("rag.assembler")

# Fallback only: used when schema discovery found no ordering or
# group fields for a document (or the graph is a stub without a
# discovery report).
LOCATOR_FIELDS = (
    "sheet", "page", "page_number", "row", "cell", "slot_number",
    "locator", "table_id", "row_id",
)

FLAG_LABELS = {
    "low_confidence_edge": "low-confidence link",
    "unverified_edge": "unverified link",
    "has_warnings": "warning",
}

_SEGMENT_SPLIT = re.compile(r"\s*\|\s*")


# ============================================================
# Token counting
# ============================================================

class TokenCounter:
    """Counts tokens with the llama.cpp server, else estimates.

    mode: "auto" (try the server once, fall back to the estimate),
          "server" (never fall back), "estimate" (never call it).
    The estimate is deliberately conservative (3.2 characters/token).
    """

    def __init__(
        self,
        mode: str = "auto",
        base_url: str | None = None,
        chars_per_token: float = 3.2,
        timeout: float = 5.0,
        post: Callable[[str, dict], dict] | None = None,
    ):
        if mode not in ("auto", "server", "estimate"):
            raise ValueError("mode must be auto, server or estimate")

        self.mode = mode
        self.chars_per_token = chars_per_token
        self.timeout = timeout
        self.method = "estimate"
        self._post = post or self._http_post
        self._server_ok: bool | None = False if mode == "estimate" else None

        base = (base_url or "").rstrip("/")
        if base.endswith("/v1"):
            base = base[: -len("/v1")]
        self.base = base

    @classmethod
    def from_config(cls) -> "TokenCounter":
        try:
            import config
            base = config.LLM_BASE_URL
        except Exception:
            base = os.getenv("LLM_BASE_URL", "http://127.0.0.1:8080/v1")

        return cls(
            mode=os.getenv("TOKEN_COUNT_MODE", "auto").lower(),
            base_url=base,
            chars_per_token=float(os.getenv("CHARS_PER_TOKEN", "3.2")),
        )

    def _http_post(self, url: str, payload: dict) -> dict:
        request = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=self.timeout) as reply:
            return json.loads(reply.read().decode("utf-8"))

    def estimate(self, text: str) -> int:
        return math.ceil(len(text) / self.chars_per_token) if text else 0

    def count(self, text: str) -> int:
        if not text:
            return 0

        if self.mode != "estimate" and self.base and self._server_ok is not False:
            try:
                data = self._post(self.base + "/tokenize", {"content": text})
                tokens = data.get("tokens")
                if not isinstance(tokens, list):
                    raise ValueError("tokenize reply has no token list")

                self._server_ok = True
                self.method = "server"
                return len(tokens)

            except Exception as exc:
                if self.mode == "server":
                    raise

                self._server_ok = False
                self.method = "estimate"
                logger.warning(
                    "Token counting via %s/tokenize unavailable (%s); "
                    "using a conservative estimate.",
                    self.base,
                    exc,
                )

        return self.estimate(text)


# ============================================================
# Structures
# ============================================================

@dataclass
class Member:
    chunk_id: str
    document: str
    lines: list[str]
    ref: int = 0
    flags: list[str] = field(default_factory=list)
    warning_ids: list[int] = field(default_factory=list)


@dataclass
class Section:
    header: list[str]
    members: list[Member]


@dataclass
class Block:
    document: str
    label: str
    header: list[str]
    sections: list[Section]
    reordered: bool = False
    title: str = "related records"

    @property
    def size(self) -> int:
        return sum(len(section.members) for section in self.sections)


@dataclass
class Part:
    index: int
    text: str
    tokens: int
    refs: list[int]


def _segments(lines: Iterable[str]) -> list[str]:
    """Split lines into their '|'-separated pieces, in order."""

    pieces: list[str] = []

    for line in lines:
        pieces.extend(
            piece
            for piece in _SEGMENT_SPLIT.split(line.strip())
            if piece
        )

    return pieces


@dataclass
class AssembledContext:
    parts: list[Part]
    blocks: list[Block]
    references: dict[int, dict[str, Any]]
    warning_legend: dict[int, str]
    stats: dict[str, Any]
    verification: dict[str, Any]
    warnings: list[str] = field(default_factory=list)

    @property
    def needs_multi_pass(self) -> bool:
        return len(self.parts) > 1

    @property
    def text(self) -> str:
        return "\n\n".join(part.text for part in self.parts)

    def listing(self) -> str:
        """Exact, numbered record list built only from structure.

        For each block: segments (pieces separated by '|') present in
        every record are printed once as context; segments shared by
        some records become a group heading; each record then shows
        only the segments that are its own. Every segment of every
        record is printed exactly once per place it applies, so no
        record is lost. No field names or labels are interpreted.
        """

        out: list[str] = []
        number = 0
        last_document: str | None = None

        for block in self.blocks:
            rows: list[tuple[Member, list[str]]] = []

            for section in block.sections:
                for member in section.members:
                    rows.append(
                        (
                            member,
                            _segments(
                                list(block.header)
                                + list(section.header)
                                + list(member.lines)
                            ),
                        )
                    )

            if not rows:
                continue

            if block.document != last_document:
                out.append(f"## {block.document}")
                last_document = block.document

            common: set[str] = set()

            if len(rows) >= 2:
                common = set.intersection(*[set(pieces) for _, pieces in rows])

            for piece in dict.fromkeys(rows[0][1]):
                if piece in common:
                    out.append(f"> {piece}")

            # Group rows by the segments several (not all) of them share,
            # using the same greedy grouping as the model context.
            unique = {
                index: [p for p in dict.fromkeys(pieces) if p not in common]
                for index, (_, pieces) in enumerate(rows)
            }
            keys = [str(index) for index in range(len(rows))]
            groups, group_of = _group_by_shared(
                keys, {str(i): unique[i] for i in unique}
            )

            previous: tuple[str, ...] | None = None

            for index, (member, pieces) in enumerate(rows):
                number += 1

                group = group_of.get(str(index))
                heading = tuple(groups[group][0]) if group is not None else ()

                if heading and heading != previous:
                    out.append("\n### " + " | ".join(heading))

                previous = heading

                body = [
                    p for p in dict.fromkeys(pieces)
                    if p not in common and p not in heading
                ]
                text = (
                    " | ".join(body) if body else "(same as shared context)"
                )
                out.append(f"{number}. {text} [{member.ref}]")

        return "\n".join(out).strip()

    def to_dict(self) -> dict[str, Any]:
        return {
            "parts": [
                {
                    "index": p.index,
                    "tokens": p.tokens,
                    "refs": len(p.refs),
                }
                for p in self.parts
            ],
            "stats": self.stats,
            "verification": self.verification,
            "warnings": self.warnings,
        }


# ============================================================
# Line arithmetic (lossless by construction)
# ============================================================

def _remove_once(lines: list[str], remove: Iterable[str]) -> list[str]:
    """Remove one occurrence per listed line, keeping order."""
    pending = Counter(remove)
    kept: list[str] = []

    for line in lines:
        if pending.get(line, 0) > 0:
            pending[line] -= 1
        else:
            kept.append(line)

    return kept


def _shared(line_lists: list[list[str]]) -> list[str]:
    """Unique lines present in every list, in the first list's order."""
    if len(line_lists) < 2:
        return []

    common = set(line_lists[0])
    for lines in line_lists[1:]:
        common &= set(lines)
        if not common:
            return []

    seen: set[str] = set()
    shared: list[str] = []
    for line in line_lists[0]:
        if line in common and line not in seen:
            seen.add(line)
            shared.append(line)

    return shared


def _group_by_shared(
    keys: list[str],
    items: dict[str, list[str]],
) -> tuple[list[tuple[list[str], list[str]]], dict[str, int]]:
    """Group keys by the lines that several of them share.

    Greedy, largest group first. A line shared by only two members of
    different real groups (for example "Slot number: 1" appearing in two
    unrelated sets) must not split a larger group, so candidate lines
    are tried in this order: most members first, then the line that
    belongs to the largest family of lines with identical membership
    (a set's category lines always travel together), then first
    appearance. Each key joins at most one group. The header is exactly
    the lines present in every member of the group, so
    header + remaining lines reproduces every member (lossless).

    Returns ([(header_lines, member_keys)], {key: group_index}).
    """

    sets = {key: set(items[key]) for key in keys}
    members_of: dict[str, frozenset[str]] = {}
    first: dict[str, int] = {}

    for key in keys:
        for line in items[key]:
            first.setdefault(line, len(first))

    for line in first:
        members_of[line] = frozenset(k for k in keys if line in sets[k])

    family = Counter(members_of.values())

    candidates = sorted(
        (line for line, members in members_of.items() if len(members) >= 2),
        key=lambda line: (
            -len(members_of[line]),
            -family[members_of[line]],
            first[line],
        ),
    )

    unassigned = set(keys)
    groups: list[tuple[list[str], list[str]]] = []
    group_of: dict[str, int] = {}

    for line in candidates:
        members = [
            key for key in keys
            if key in unassigned and line in sets[key]
        ]

        if len(members) < 2:
            continue

        header = _shared([items[key] for key in members])

        if not header:
            continue

        index = len(groups)
        groups.append((header, members))

        for key in members:
            group_of[key] = index
            unassigned.discard(key)

    return groups, group_of


def _build_sections(
    ids: list[str],
    rest: dict[str, list[str]],
    document: str,
) -> tuple[list[Section], bool]:
    """Group members by lines that several (not all) of them share."""

    groups, group_of = _group_by_shared(ids, rest)

    sections: list[Section] = []
    by_group: dict[int, Section] = {}
    flat: Section | None = None

    for chunk_id in ids:
        index = group_of.get(chunk_id)

        if index is not None:
            header = groups[index][0]
            section = by_group.get(index)

            if section is None:
                section = Section(header=list(header), members=[])
                by_group[index] = section
                sections.append(section)

            section.members.append(
                Member(chunk_id, document, _remove_once(rest[chunk_id], header))
            )
            flat = None
        else:
            if flat is None:
                flat = Section(header=[], members=[])
                sections.append(flat)

            flat.members.append(Member(chunk_id, document, list(rest[chunk_id])))

    order = [member.chunk_id for section in sections for member in section.members]
    return sections, order != ids


def verify_blocks(
    blocks: list[Block],
    originals: dict[str, list[str]],
) -> dict[str, Any]:
    """Prove that nothing was lost or duplicated."""
    seen: Counter[str] = Counter()
    mismatched: list[str] = []

    for block in blocks:
        for section in block.sections:
            for member in section.members:
                seen[member.chunk_id] += 1
                rebuilt = block.header + section.header + member.lines
                if Counter(rebuilt) != Counter(originals.get(member.chunk_id, [])):
                    mismatched.append(member.chunk_id)

    missing = [chunk_id for chunk_id in originals if chunk_id not in seen]
    duplicates = [chunk_id for chunk_id, count in seen.items() if count > 1]

    return {
        "lossless": not (mismatched or missing or duplicates),
        "chunks_expected": len(originals),
        "chunks_present": len(seen),
        "missing": missing,
        "duplicates": duplicates,
        "mismatched": mismatched,
    }


# ============================================================
# Rendering
# ============================================================

def _member_text(member: Member) -> str:
    body = " | ".join(member.lines) if member.lines else "(no additional text)"
    tags = [f"[{FLAG_LABELS.get(flag, flag)}]" for flag in member.flags]
    tags += [f"[W{number}]" for number in member.warning_ids]
    return f"[{member.ref}] {body}" + "".join(f" {tag}" for tag in tags)


def _section_text(section: Section) -> str:
    rows = []
    if section.header:
        rows.append("-- " + " | ".join(section.header) + f" ({len(section.members)})")
    rows.extend(_member_text(member) for member in section.members)
    return "\n".join(rows)


def _block_head(block: Block, continued: bool = False) -> str:
    title = f"== [{block.document}] {block.title} ({block.size} records)"
    if continued:
        title += " (continued)"
    if block.header:
        title += "\nShared context:\n" + "\n".join(block.header)
    return title


def _legend_text(legend: dict[int, str], used: set[int]) -> str:
    if not used:
        return ""
    rows = ["Notes:"] + [f"W{number}: {legend[number]}" for number in sorted(used)]
    return "\n".join(rows)


# ============================================================
# Assembler
# ============================================================

class ContextAssembler:
    def __init__(
        self,
        graph: Any,
        counter: TokenCounter | None = None,
        budget_tokens: int | None = None,
        safety: float = 0.95,
        reserve_tokens: int = 40,
        prune: bool = True,
        image_fields: Iterable[str] = DEFAULT_IMAGE_FIELDS,
    ):
        self.graph = graph
        self.counter = counter or TokenCounter("estimate")
        self.budget = budget_tokens or 5000
        self.safety = safety
        self.reserve = reserve_tokens
        self.pruned: dict[str, list[str]] = {}
        self.prune = prune
        self.image_fields = tuple(image_fields)
        self._locators: dict[str, tuple[str, ...]] = {}

    @classmethod
    def from_config(cls, graph: Any) -> "ContextAssembler":
        import config
        return cls(
            graph,
            TokenCounter.from_config(),
            config.CONTEXT_TOKEN_BUDGET,
            image_fields=getattr(
                config, "IMAGE_LINK_FIELDS", DEFAULT_IMAGE_FIELDS
            ),
        )

    def _locator_fields(self, document: str) -> tuple[str, ...]:
        """Fields that say where a chunk sits in its source document.

        Taken from schema discovery for this document: its ordering
        fields plus its group and record-level fields. Falls back to
        LOCATOR_FIELDS only when discovery has nothing to offer.
        """

        cached = self._locators.get(document)

        if cached is not None:
            return cached

        report = getattr(self.graph, "report", None)
        info = None

        if isinstance(report, dict):
            info = (report.get("documents") or {}).get(document)

        names: tuple[str, ...] = ()

        if isinstance(info, dict):
            names = tuple(
                dict.fromkeys(
                    list(info.get("ordering_fields", []))
                    + list(info.get("candidate_fields", []))
                )
            )

        names = names or LOCATOR_FIELDS
        self._locators[document] = names

        return names

    def _originals(self, chunk_id: str, document: str) -> list[str]:
        record = self.graph.get(chunk_id, document) or {}
        lines = list(self.graph.lines_of(chunk_id, document))

        if not lines:
            text = record.get("text") or ""
            lines = [line.strip() for line in str(text).splitlines() if line.strip()]

        edge_keys = {
            str(key).lower()
            for relationship in get_relationships(record)
            for key in relationship
        }
        id_values = {
            str(value)
            for key, value in scalar_fields(record).items()
            if key.endswith("_id") and value not in (None, "")
        }

        if not self.prune:
            return lines

        kept, removed = prune_lines(lines, edge_keys, id_values)
        if removed:
            self.pruned[chunk_id] = removed
        return kept

    def _specs(self, expansion: Any) -> list[tuple[str, str, list[str]]]:
        """(document, label, chunk ids) per block; each chunk once."""
        specs: list[tuple[str, str, list[str]]] = []
        emitted: set[str] = set()

        for group in expansion.groups:
            ids = [chunk_id for chunk_id in group.chunk_ids if chunk_id not in emitted]
            if not ids:
                continue
            emitted.update(ids)
            label = f"{group.field}={group.value}"
            specs.append((group.document, label, ids))

        rest: dict[str, list[str]] = {}
        for chunk_id in list(expansion.standalone_ids) + list(expansion.linked_ids):
            if chunk_id in emitted:
                continue
            emitted.add(chunk_id)
            rest.setdefault(expansion.chunk_documents[chunk_id], []).append(chunk_id)

        for document, ids in rest.items():
            specs.append((document, "selected records", ids))

        return specs

    def _sections(
        self,
        ids: list[str],
        rest: dict[str, list[str]],
        document: str,
        label: str,
    ) -> tuple[list[Section], bool]:
        """Sections of one block. Subclasses may override."""

        return _build_sections(ids, rest, document)

    def _legend(self, text: str, legend: dict[int, str]) -> int:
        for number, known in legend.items():
            if known == text:
                return number
        number = len(legend) + 1
        legend[number] = text
        return number

    @staticmethod
    def _warning_texts(record: dict[str, Any]) -> list[str]:
        warnings = record.get("warnings")
        if not warnings:
            metadata = record.get("metadata")
            if isinstance(metadata, dict):
                warnings = metadata.get("warnings")
        if not warnings:
            return []
        if not isinstance(warnings, list):
            warnings = [warnings]
        return [
            item if isinstance(item, str)
            else json.dumps(item, ensure_ascii=False, default=str)
            for item in warnings
        ]

    @staticmethod
    def _images(
        record: dict[str, Any],
        fields: Iterable[str] = DEFAULT_IMAGE_FIELDS,
    ) -> list[dict[str, Any]]:
        """Image links from the first configured field that has any."""

        metadata = record.get("metadata")
        assets: Any = None

        for name in fields:
            assets = record.get(name)

            if not assets and isinstance(metadata, dict):
                assets = metadata.get(name)

            if assets:
                break

        if not assets:
            return []

        if not isinstance(assets, list):
            assets = [assets]

        images: list[dict[str, Any]] = []

        for item in assets:
            if isinstance(item, dict):
                images.append(
                    {
                        "image_id": item.get("image_id") or item.get("asset_id"),
                        "path": item.get("relative_path"),
                        "association_verified": bool(
                            item.get("semantic_role_verified")
                        ),
                    }
                )
            elif isinstance(item, str) and item.strip():
                images.append(
                    {
                        "image_id": item.strip(),
                        "path": None,
                        "association_verified": False,
                    }
                )

        return images

    def assemble(self, expansion: Any, analysis: Any = None) -> AssembledContext:
        started = perf_counter()
        specs = self._specs(expansion)
        originals: dict[str, list[str]] = {}
        documents: dict[str, str] = {}

        for document, _label, ids in specs:
            for chunk_id in ids:
                originals[chunk_id] = self._originals(chunk_id, document)
                documents[chunk_id] = document

        assembly_seconds = perf_counter() - started

        # ---------------- compression ----------------
        started = perf_counter()
        blocks: list[Block] = []

        for document, label, ids in specs:
            line_lists = [originals[chunk_id] for chunk_id in ids]
            header = _shared(line_lists)
            rest = {chunk_id: _remove_once(originals[chunk_id], header) for chunk_id in ids}
            sections, reordered = self._sections(ids, rest, document, label)

            blocks.append(
                Block(
                    document,
                    label,
                    header,
                    sections,
                    reordered,
                    title="selected records" if label == "selected records" else "related records",
                )
            )

        references: dict[int, dict[str, Any]] = {}
        legend: dict[int, str] = {}
        number = 0

        for block in blocks:
            for section in block.sections:
                for member in section.members:
                    number += 1
                    member.ref = number
                    member.flags = list(expansion.flags.get(member.chunk_id, []))
                    record = self.graph.get(member.chunk_id, member.document) or {}
                    member.warning_ids = [
                        self._legend(text, legend) for text in self._warning_texts(record)
                    ]
                    fields = scalar_fields(record)
                    references[number] = {
                        "chunk_id": member.chunk_id,
                        "document": member.document,
                        "locator": {
                            key: fields[key]
                            for key in self._locator_fields(member.document)
                            if key in fields
                        },
                        "flags": list(member.flags),
                        "images": self._images(record, self.image_fields),
                    }

        verification = verify_blocks(blocks, originals)
        parts = self._pack(blocks, legend)
        compression_seconds = perf_counter() - started

        # ---------------- baselines and stats ----------------
        raw_text = "\n\n".join("\n".join(originals[chunk_id]) for chunk_id in originals)
        raw_payload = "\n".join(
            json.dumps(
                {
                    key: value
                    for key, value in (self.graph.get(chunk_id, documents[chunk_id]) or {}).items()
                    if key != "embedding_text"
                },
                ensure_ascii=False,
                default=str,
            )
            for chunk_id in originals
        )

        tokens_text = self.counter.count(raw_text)
        tokens_payload = self.counter.count(raw_payload)
        tokens_final = sum(part.tokens for part in parts)
        original_lines = sum(len(lines) for lines in originals.values())
        emitted_lines = sum(
            len(block.header)
            + sum(
                len(section.header) + sum(len(member.lines) for member in section.members)
                for section in block.sections
            )
            for block in blocks
        )

        def saving(before: int) -> float:
            return round(1 - tokens_final / before, 4) if before else 0.0

        limit = int(self.budget * self.safety)
        stats = {
            "chunks": len(originals),
            "documents": sorted(set(documents.values())),
            "blocks": len(blocks),
            "parts": len(parts),
            "tokens_final": tokens_final,
            "tokens_baseline_text": tokens_text,
            "tokens_baseline_payload_json": tokens_payload,
            "saving_vs_text": saving(tokens_text),
            "saving_vs_payload_json": saving(tokens_payload),
            "lines_original": original_lines,
            "lines_emitted": emitted_lines,
            "lines_hoisted": original_lines - emitted_lines,
            "budget_tokens": self.budget,
            "over_budget_parts": [part.index for part in parts if part.tokens > limit + self.reserve],
            "reordered_blocks": [block.label for block in blocks if block.reordered],
            "counter_method": self.counter.method,
            "assembly_seconds": round(assembly_seconds, 5),
            "compression_seconds": round(compression_seconds, 5),
        }

        return AssembledContext(
            parts=parts,
            blocks=blocks,
            references=references,
            warning_legend=legend,
            stats=stats,
            verification=verification,
            warnings=list(getattr(expansion, "warnings", [])),
        )

    # --------------------------------------------------------
    # Packing (multi-pass only when the budget forces it)
    # --------------------------------------------------------

    def _render(
        self,
        pieces: list[tuple[Block, list[Section], bool]],
        legend: dict[int, str],
    ) -> tuple[str, list[int]]:
        chunks: list[str] = []
        refs: list[int] = []
        used: set[int] = set()

        for block, sections, continued in pieces:
            body = [_block_head(block, continued)]
            for section in sections:
                body.append(_section_text(section))
                for member in section.members:
                    refs.append(member.ref)
                    used.update(member.warning_ids)
            chunks.append("\n".join(body))

        text = "\n\n".join(chunks)
        notes = _legend_text(legend, used)
        return (text + "\n\n" + notes if notes else text), refs

    def _pack(
        self,
        blocks: list[Block],
        legend: dict[int, str],
    ) -> list[Part]:
        everything = [(block, list(block.sections), False) for block in blocks]
        text, refs = self._render(everything, legend)
        tokens = self.counter.count(text)
        limit = int(self.budget * self.safety) - self.reserve

        if tokens <= limit or not blocks:
            return [Part(1, text, tokens, refs)]

        # Split into pieces that each fit, never dropping a member.
        units: list[tuple[Block, Section, int, bool]] = []
        head_cost: dict[int, int] = {}

        for index, block in enumerate(blocks):
            head_cost[index] = self.counter.count(_block_head(block))
            room = max(limit - head_cost[index], 50)

            for section in block.sections:
                section_tokens = self.counter.count(_section_text(section))
                if section_tokens <= room:
                    units.append((block, section, section_tokens, False))
                    continue

                header_cost = (
                    self.counter.count("-- " + " | ".join(section.header) + " (0)")
                    if section.header else 0
                )
                current: list[Member] = []
                used = header_cost

                for member in section.members:
                    cost = self.counter.count(_member_text(member)) + 1
                    if current and used + cost > room:
                        units.append((block, Section(section.header, current), used, True))
                        current, used = [], header_cost
                    current.append(member)
                    used += cost

                if current:
                    units.append((block, Section(section.header, current), used, True))

        order = {id(block): index for index, block in enumerate(blocks)}
        parts_pieces: list[list[tuple[Block, list[Section], bool]]] = []
        current_pieces: list[tuple[Block, list[Section], bool]] = []
        current_tokens = 0
        started_blocks: set[int] = set()

        def flush() -> None:
            nonlocal current_pieces, current_tokens
            if current_pieces:
                parts_pieces.append(current_pieces)
            current_pieces, current_tokens = [], 0

        for block, section, cost, _split in units:
            key = order[id(block)]
            extra = 0 if (current_pieces and current_pieces[-1][0] is block) else head_cost[key]

            if current_pieces and current_tokens + cost + extra > limit:
                flush()
                extra = head_cost[key]

            if current_pieces and current_pieces[-1][0] is block:
                current_pieces[-1][1].append(section)
            else:
                current_pieces.append((block, [section], key in started_blocks))

            started_blocks.add(key)
            current_tokens += cost + extra

        flush()
        parts: list[Part] = []

        for index, pieces in enumerate(parts_pieces, 1):
            part_text, part_refs = self._render(pieces, legend)
            parts.append(Part(index, part_text, self.counter.count(part_text), part_refs))

        return parts
