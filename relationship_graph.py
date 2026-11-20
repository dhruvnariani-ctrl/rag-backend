"""Generic, document-scoped relationship graph and expansion.

Built once from the Qdrant payload records (the same records the app
already loads at startup) using the structure that schema_discovery
learns from the data:

* group fields (a payload field whose value is shared by several
  chunks of one document), including nested metadata fields;
* the parent/child hierarchy between those fields;
* chunk-to-chunk relationship edges whose endpoints really resolve to
  chunks of the same document;
* a natural order inside each document, taken from the ordering
  fields that discovery found for that document.

Nothing in this module names a document type or a domain field.

Hard rules:

* Every group, link and fallback is scoped to ONE document. Expansion
  can never cross a document boundary.
* A group is never silently truncated. If a limit forces a cut, the
  result carries a warning and a truncated flag.
* A group that is the entire document is not expanded into, except
  for summaries, or exhaustive questions on documents that have no
  other structure.
* Edges whose endpoints do not resolve to chunks are not used for
  expansion.
"""

from __future__ import annotations

import os
import re
from collections import defaultdict, deque
from dataclasses import dataclass, field
from time import perf_counter
from typing import Any, Iterable

from schema_discovery import (
    DEFAULT_DOC_FIELD,
    DEFAULT_EXCLUDE,
    DEFAULT_IMAGE_FIELDS,
    DEFAULT_MIN_GROUP_SIZE,
    DEFAULT_ORDERING_PATTERNS,
    DEFAULT_PATTERNS,
    discover_schema,
    document_of,
    get_relationships,
    record_id,
    relationship_endpoints,
    scalar_fields,
)

# Used only when a document has no usable group field at all.
# chunk_type belongs to the normalized chunk schema, not to a
# document type.
FALLBACK_FIELDS = ("chunk_type",)

_TEXT_KEYS = (
    "text", "chunk_text", "content", "page_content", "embedding_text",
)


# ============================================================
# Settings
# ============================================================

@dataclass(frozen=True)
class ExpansionSettings:
    max_depth: int = 2          # hops over chunk-to-chunk edges
    max_records: int = 250      # total evidence chunks per request
    max_group_size: int = 200   # largest group that may be expanded
    max_groups: int = 3         # groups per document (non-exhaustive)
    anchor_seeds: int = 5       # top seeds that anchor groups
    seed_only_count: int = 6    # seeds kept when nothing is expanded
    link_limit: int = 20        # linked chunks added per document
    alt_seeds: int = 20         # extra seeds scanned for competing groups

    @classmethod
    def from_config(cls) -> "ExpansionSettings":
        import config

        return cls(
            max_depth=config.EXPANSION_MAX_DEPTH,
            max_records=config.EXPANSION_MAX_RECORDS,
            max_group_size=config.EXPANSION_MAX_GROUP_SIZE,
            max_groups=int(os.getenv("EXPANSION_MAX_GROUPS", "3")),
            anchor_seeds=int(os.getenv("EXPANSION_ANCHOR_SEEDS", "5")),
            seed_only_count=int(
                os.getenv("EXPANSION_SEED_ONLY_COUNT", "6")
            ),
            link_limit=int(os.getenv("EXPANSION_LINK_LIMIT", "20")),
            alt_seeds=int(os.getenv("EXPANSION_ALT_SEEDS", "20")),
        )


# ============================================================
# Small helpers
# ============================================================

def _natural(value: Any) -> tuple:
    parts = re.split(r"(\d+)", str(value).lower())

    return tuple(
        (0, int(part)) if part.isdigit() else (1, part)
        for part in parts
        if part != ""
    )


def _order_key(
    chunk_id: str,
    fields: dict[str, Any],
    order_fields: tuple[str, ...] = (),
) -> tuple:
    """Sort key: discovered ordering fields, then the chunk ID."""

    explicit = tuple(
        _natural(fields[name]) if name in fields else ()
        for name in order_fields
    )

    return explicit + (_natural(chunk_id),)


def _lines(record: dict[str, Any]) -> tuple[str, ...]:
    for key in _TEXT_KEYS:
        value = record.get(key)

        if isinstance(value, str) and value.strip():
            return tuple(
                line.strip()
                for line in value.splitlines()
                if line.strip()
            )

    return ()


def _stem(token: str) -> str:
    return token[:-1] if len(token) > 3 and token.endswith("s") else token


def _tokens(text: str) -> set[str]:
    return {_stem(t) for t in re.findall(r"[a-z0-9]+", text.lower())}


# ============================================================
# Internal structures
# ============================================================

@dataclass
class _Ref:
    field: str
    value: str
    members: list[str]
    whole: bool


@dataclass
class _Pick:
    ref: _Ref
    reason: str
    truncated: bool
    path: list[tuple[str, str]]
    seed_ids: list[str] = field(default_factory=list)


@dataclass
class _Seed:
    chunk_id: str
    document: str
    score: float
    index: int


@dataclass
class _DocGraph:
    document: str
    ids: list[str]
    records: dict[str, dict[str, Any]]
    fields: dict[str, dict[str, Any]]
    lines: dict[str, tuple[str, ...]]
    order: dict[str, int]
    parent_of: dict[str, str]
    depth: dict[str, int]
    groups: dict[str, dict[str, list[str]]]
    fallback: dict[tuple, list[str]]
    fallback_of: dict[str, tuple]
    links: dict[str, set[str]]
    flags: dict[str, set[str]]
    alias: dict[str, str]
    structured: bool
    order_fields: tuple[str, ...] = ()

    @property
    def fallback_only(self) -> bool:
        return not self.structured and bool(self.fallback)


# ============================================================
# Result objects
# ============================================================

@dataclass
class ResolvedGroup:
    document: str
    field: str
    value: str
    chunk_ids: list[str]
    seed_ids: list[str]
    reason: str
    whole_document: bool = False
    truncated: bool = False
    path: list[tuple[str, str]] = field(default_factory=list)
    shared_lines: list[str] = field(default_factory=list)


@dataclass
class Expansion:
    mode: str
    groups: list[ResolvedGroup] = field(default_factory=list)
    standalone_ids: list[str] = field(default_factory=list)
    linked_ids: list[str] = field(default_factory=list)
    chunk_ids: list[str] = field(default_factory=list)
    chunk_documents: dict[str, str] = field(default_factory=dict)
    flags: dict[str, list[str]] = field(default_factory=dict)
    alternatives: list[dict[str, Any]] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    unknown_seed_ids: list[str] = field(default_factory=list)
    stats: dict[str, Any] = field(default_factory=dict)

    def by_document(self) -> dict[str, list[str]]:
        result: dict[str, list[str]] = {}

        for chunk_id in self.chunk_ids:
            result.setdefault(
                self.chunk_documents[chunk_id], []
            ).append(chunk_id)

        return result

    def to_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "groups": [
                {
                    "document": g.document,
                    "field": g.field,
                    "value": g.value,
                    "size": len(g.chunk_ids),
                    "seed_ids": g.seed_ids,
                    "reason": g.reason,
                    "whole_document": g.whole_document,
                    "truncated": g.truncated,
                    "path": g.path,
                }
                for g in self.groups
            ],
            "standalone_ids": self.standalone_ids,
            "linked_ids": self.linked_ids,
            "chunks": len(self.chunk_ids),
            "alternatives": self.alternatives,
            "warnings": self.warnings,
            "unknown_seed_ids": self.unknown_seed_ids,
            "stats": self.stats,
        }


# ============================================================
# Graph
# ============================================================

class RelationshipGraph:
    """Document-scoped structure learned from payload records."""

    def __init__(
        self,
        records: Iterable[dict[str, Any]],
        settings: ExpansionSettings | None = None,
        doc_field: str = DEFAULT_DOC_FIELD,
        patterns: Iterable[str] = DEFAULT_PATTERNS,
        exclude: Iterable[str] = DEFAULT_EXCLUDE,
        min_group_size: int = DEFAULT_MIN_GROUP_SIZE,
        image_fields: Iterable[str] = DEFAULT_IMAGE_FIELDS,
        ordering_patterns: Iterable[str] = DEFAULT_ORDERING_PATTERNS,
        fallback_fields: Iterable[str] = FALLBACK_FIELDS,
        structural_groups: bool = True,
    ):
        self.settings = settings or ExpansionSettings()
        self.min_group_size = min_group_size
        self.fallback_fields = tuple(fallback_fields)
        self.stats = {
            "records": 0,
            "skipped_without_id": 0,
            "duplicate_ids": 0,
        }

        by_document: dict[str, list[dict[str, Any]]] = defaultdict(list)
        unique: list[dict[str, Any]] = []
        seen: set[tuple[str, str]] = set()

        for record in records:
            chunk_id = record_id(record)

            if not chunk_id:
                self.stats["skipped_without_id"] += 1
                continue

            document = document_of(record, doc_field)

            if (document, chunk_id) in seen:
                self.stats["duplicate_ids"] += 1
                continue

            seen.add((document, chunk_id))
            by_document[document].append(record)
            unique.append(record)

        self.stats["records"] = len(unique)

        self.report = discover_schema(
            unique,
            doc_field=doc_field,
            patterns=patterns,
            exclude=exclude,
            min_group_size=min_group_size,
            image_fields=image_fields,
            ordering_patterns=ordering_patterns,
            structural_groups=structural_groups,
        )

        self._doc_of: dict[str, str] = {}
        self._docs: dict[str, _DocGraph] = {}

        for document, doc_records in by_document.items():
            graph = self._build_document(
                document,
                doc_records,
                self.report["documents"][document],
            )
            self._docs[document] = graph

            for chunk_id in graph.ids:
                self._doc_of.setdefault(chunk_id, document)

    # --------------------------------------------------------
    # Construction
    # --------------------------------------------------------

    @staticmethod
    def _depth(field_name: str, parent_of: dict[str, str]) -> int:
        depth = 0
        seen = {field_name}
        current = parent_of.get(field_name)

        while current and current not in seen:
            depth += 1
            seen.add(current)
            current = parent_of.get(current)

        return depth

    @staticmethod
    def _ordering_fields(info: dict[str, Any]) -> tuple[str, ...]:
        """Ordering fields to sort a document by, coarse to fine.

        Taken from schema discovery, not from a fixed list. A field
        is used when its values are numeric, or when it has few
        distinct values (a coarse position such as a section). A
        mostly unique text field is not a usable order. Coarser
        fields come first so chunks of one section stay together.
        """

        total = info["records"]

        usable = [
            (profile["distinct_values"], name)
            for name, profile in info.get("ordering_details", {}).items()
            if profile["numeric"] or profile["distinct_values"] * 2 <= total
        ]

        return tuple(name for _, name in sorted(usable))

    def _build_document(
        self,
        document: str,
        records: list[dict[str, Any]],
        info: dict[str, Any],
    ) -> _DocGraph:
        fields: dict[str, dict[str, Any]] = {}
        lines: dict[str, tuple[str, ...]] = {}
        recmap: dict[str, dict[str, Any]] = {}

        for record in records:
            chunk_id = record_id(record)
            fields[chunk_id] = scalar_fields(record)
            lines[chunk_id] = _lines(record)
            recmap[chunk_id] = record

        order_fields = self._ordering_fields(info)
        ids = sorted(
            fields,
            key=lambda c: _order_key(c, fields[c], order_fields),
        )
        order = {chunk_id: index for index, chunk_id in enumerate(ids)}

        parent_of = {
            edge["child"]: edge["parent"] for edge in info["hierarchy"]
        }

        names = (
            set(parent_of)
            | set(parent_of.values())
            | set(info["group_fields"])
        )
        depth = {name: self._depth(name, parent_of) for name in names}

        groups: dict[str, dict[str, list[str]]] = {}

        for name in info["group_fields"]:
            buckets: dict[str, list[str]] = defaultdict(list)

            for chunk_id in ids:
                if name in fields[chunk_id]:
                    buckets[str(fields[chunk_id][name])].append(chunk_id)

            groups[name] = {
                value: members
                for value, members in buckets.items()
                if len(members) >= self.min_group_size
            }

        structured = any(
            len(members) < len(ids)
            for by_value in groups.values()
            for members in by_value.values()
        )

        fallback: dict[tuple, list[str]] = {}
        fallback_of: dict[str, tuple] = {}

        if not structured:
            buckets_fb: dict[tuple, list[str]] = defaultdict(list)

            for chunk_id in ids:
                key = tuple(
                    str(fields[chunk_id][name])
                    for name in self.fallback_fields
                    if name in fields[chunk_id]
                )

                if key:
                    buckets_fb[key].append(chunk_id)

            for key, members in buckets_fb.items():
                if len(members) >= self.min_group_size:
                    fallback[key] = members

                    for chunk_id in members:
                        fallback_of[chunk_id] = key

        alias: dict[str, str] = {}

        for chunk_id in ids:
            alias[chunk_id] = chunk_id

        for chunk_id in ids:
            for key in ("source_chunk_id", "chunk_id"):
                value = fields[chunk_id].get(key)

                if value is not None:
                    alias.setdefault(str(value), chunk_id)

        links: dict[str, set[str]] = defaultdict(set)
        flags: dict[str, set[str]] = defaultdict(set)

        for chunk_id in ids:
            record = recmap[chunk_id]

            if record.get("warnings"):
                flags[chunk_id].add("has_warnings")

            for relationship in get_relationships(record):
                level = str(relationship.get("confidence", "")).lower()

                if level in ("low", "medium"):
                    flags[chunk_id].add("low_confidence_edge")

                if relationship.get("verified") is False:
                    flags[chunk_id].add("unverified_edge")

                source, target = relationship_endpoints(relationship)
                source_id = alias.get(source) if source else None
                target_id = alias.get(target) if target else None

                # Only edges that really connect two chunks of this
                # document are used for expansion.
                if source_id and target_id and source_id != target_id:
                    links[source_id].add(target_id)
                    links[target_id].add(source_id)

        return _DocGraph(
            document=document,
            ids=ids,
            records=recmap,
            fields=fields,
            lines=lines,
            order=order,
            parent_of=parent_of,
            depth=depth,
            groups=groups,
            fallback=fallback,
            fallback_of=fallback_of,
            links=dict(links),
            flags=dict(flags),
            alias=alias,
            structured=structured,
            order_fields=order_fields,
        )

    # --------------------------------------------------------
    # Introspection
    # --------------------------------------------------------

    @property
    def documents(self) -> list[str]:
        return sorted(self._docs)

    def get(
        self,
        chunk_id: str,
        document: str | None = None,
    ) -> dict[str, Any] | None:
        document = document or self._doc_of.get(chunk_id)
        graph = self._docs.get(document) if document else None

        return graph.records.get(chunk_id) if graph else None

    def lines_of(self, chunk_id: str, document: str) -> tuple[str, ...]:
        graph = self._docs.get(document)

        return graph.lines.get(chunk_id, ()) if graph else ()

    def describe(self) -> dict[str, Any]:
        """Printable summary of what was learned (for startup logs)."""

        summary: dict[str, Any] = {"stats": dict(self.stats)}

        for document, graph in sorted(self._docs.items()):
            summary[document] = {
                "chunks": len(graph.ids),
                "hierarchy": [
                    f"{parent} -> {child}"
                    for child, parent in sorted(graph.parent_of.items())
                ],
                "groups": {
                    name: {
                        "groups": len(by_value),
                        "largest": max(
                            (len(m) for m in by_value.values()), default=0
                        ),
                    }
                    for name, by_value in graph.groups.items()
                },
                "order_fields": list(graph.order_fields),
                "structured": graph.structured,
                "fallback_groups": len(graph.fallback),
                "linked_chunks": len(graph.links),
                "flagged_chunks": len(graph.flags),
            }

        return summary

    # --------------------------------------------------------
    # Group selection
    # --------------------------------------------------------

    @staticmethod
    def _shared_lines(
        graph: _DocGraph,
        members: list[str],
    ) -> list[str]:
        """Lines present in every member, in the first member's order."""

        if not members:
            return []

        first = graph.lines.get(members[0], ())
        common = set(first)

        for chunk_id in members[1:]:
            common &= set(graph.lines.get(chunk_id, ()))

            if not common:
                break

        return [line for line in first if line in common]

    def _chain(
        self,
        graph: _DocGraph,
        chunk_id: str,
        allow_whole: bool,
        settings: ExpansionSettings,
    ) -> tuple[list[_Ref], _Ref | None]:
        """Groups containing a chunk, narrowest first.

        Returns (allowed groups, narrowest group when it alone exceeds
        the size limit).
        """

        fields = graph.fields[chunk_id]
        refs: list[_Ref] = []

        best: tuple[tuple[int, int], str] | None = None

        for name, by_value in graph.groups.items():
            if name not in fields:
                continue

            value = str(fields[name])

            if value not in by_value:
                continue

            candidate = (graph.depth.get(name, 0), -len(by_value[value]))

            if best is None or candidate > best[0]:
                best = (candidate, name)

        if best is not None:
            name: str | None = best[1]

            while name:
                if name not in fields:
                    break

                value = str(fields[name])
                members = graph.groups.get(name, {}).get(value)

                if not members:
                    break

                refs.append(
                    _Ref(name, value, members, len(members) == len(graph.ids))
                )
                name = graph.parent_of.get(name)

        elif chunk_id in graph.fallback_of:
            key = graph.fallback_of[chunk_id]
            members = graph.fallback[key]
            label = "+".join(
                n for n in self.fallback_fields if n in fields
            )

            refs.append(
                _Ref(
                    label,
                    "|".join(key),
                    members,
                    len(members) == len(graph.ids),
                )
            )

        allowed: list[_Ref] = []

        for ref in refs:
            if len(ref.members) > settings.max_group_size:
                break

            if ref.whole and not allow_whole:
                continue

            allowed.append(ref)

        too_large = (
            refs[0]
            if refs and len(refs[0].members) > settings.max_group_size
            else None
        )

        return allowed, too_large

    def _named(
        self,
        graph: _DocGraph,
        child: _Ref,
        parent: _Ref,
        stems: set[str],
    ) -> tuple[bool, bool]:
        """Does the question name the parent group, the child group?"""

        parent_lines = self._shared_lines(graph, parent.members)
        parent_set = set(parent_lines)
        child_only = [
            line
            for line in self._shared_lines(graph, child.members)
            if line not in parent_set
        ]

        return (
            bool(stems & _tokens(" ".join(parent_lines))),
            bool(stems & _tokens(" ".join(child_only))),
        )

    def _choose(
        self,
        graph: _DocGraph,
        chain: list[_Ref],
        keywords: list[str],
        expected: int | None,
        complete: bool,
    ) -> tuple[_Ref, str]:

        if expected:
            for ref in chain:
                if len(ref.members) == expected:
                    return ref, "expected_count"

        stems = {_stem(word.lower()) for word in keywords}

        index = 0
        reason = "lowest_group"

        while index + 1 < len(chain):
            parent_named, child_named = self._named(
                graph, chain[index], chain[index + 1], stems
            )

            if parent_named and not child_named:
                index += 1
                reason = "question_names_parent"
            elif complete and not parent_named and not child_named:
                index += 1
                reason = "exhaustive_widest"
            else:
                break

        return chain[index], reason

    @staticmethod
    def _path(
        graph: _DocGraph,
        chunk_id: str,
        field_name: str,
    ) -> list[tuple[str, str]]:
        fields = graph.fields[chunk_id]
        path: list[tuple[str, str]] = []
        name: str | None = field_name
        guard = 0

        while name and guard < 20:
            if name in fields:
                path.append((name, str(fields[name])))

            name = graph.parent_of.get(name)
            guard += 1

        return list(reversed(path))

    @staticmethod
    def _window(
        members: list[str],
        anchor_ids: list[str],
        limit: int,
    ) -> list[str]:
        """Bounded slice of a group, centred on the anchors."""

        if len(members) <= limit:
            return list(members)

        position = {chunk_id: i for i, chunk_id in enumerate(members)}
        centres = [position[a] for a in anchor_ids if a in position] or [0]

        ranked = sorted(
            members,
            key=lambda m: (
                min(abs(position[m] - c) for c in centres),
                position[m],
            ),
        )[:limit]

        return sorted(ranked, key=lambda m: position[m])

    def _target(
        self,
        graph: _DocGraph,
        chunk_id: str,
        keywords: list[str],
        expected: int | None,
        complete: bool,
        summary: bool,
        settings: ExpansionSettings,
    ) -> _Pick | None:

        allow_whole = summary or (complete and graph.fallback_only)

        chain, too_large = self._chain(
            graph, chunk_id, allow_whole, settings
        )

        # The question states how many records it wants, and no group
        # around the seeds has that size: look for the one group in
        # this document that does, instead of trusting the seeds alone.
        if (
            expected
            and complete
            and not any(len(ref.members) == expected for ref in chain)
        ):
            guided = self._count_guided(
                graph, expected, keywords, allow_whole, settings
            )

            if guided is not None:
                ref, reason = guided

                return _Pick(
                    ref,
                    reason,
                    False,
                    self._path(graph, ref.members[0], ref.field),
                )

        if not chain:
            if too_large is None:
                return None

            members = self._window(
                too_large.members, [chunk_id], settings.max_group_size
            )

            return _Pick(
                _Ref(too_large.field, too_large.value, members, False),
                "window_group_too_large",
                True,
                self._path(graph, chunk_id, too_large.field),
            )

        ref, reason = self._choose(graph, chain, keywords, expected, complete)

        return _Pick(
            ref,
            reason,
            False,
            self._path(graph, chunk_id, ref.field),
        )

    def _count_guided(
        self,
        graph: _DocGraph,
        expected: int,
        keywords: list[str],
        allow_whole: bool,
        settings: ExpansionSettings,
    ) -> tuple[_Ref, str] | None:
        """The group of exactly `expected` records that fits the question.

        Candidates are groups of that size in this document only. The
        question's wording picks between several; a tie, or nothing to
        decide with, leaves the normal selection in place.
        """

        if expected > settings.max_group_size:
            return None

        total = len(graph.ids)
        candidates: list[_Ref] = []

        for name, by_value in graph.groups.items():
            for value, members in by_value.items():
                if len(members) == expected and (
                    allow_whole or len(members) != total
                ):
                    candidates.append(
                        _Ref(name, value, members, len(members) == total)
                    )

        for key, members in graph.fallback.items():
            if len(members) == expected and (
                allow_whole or len(members) != total
            ):
                candidates.append(
                    _Ref(
                        "+".join(self.fallback_fields),
                        "|".join(key),
                        members,
                        len(members) == total,
                    )
                )

        if not candidates:
            return None

        if len(candidates) == 1:
            return candidates[0], "expected_count_global"

        stems = {
            _stem(word.lower()) for word in keywords if not word.isdigit()
        }

        if not stems:
            return None

        scored = sorted(
            (
                (
                    len(
                        stems
                        & _tokens(
                            " ".join(
                                self._shared_lines(graph, ref.members)
                            )
                        )
                    ),
                    index,
                    ref,
                )
                for index, ref in enumerate(candidates)
            ),
            key=lambda item: (-item[0], item[1]),
        )

        best = scored[0][0]
        tied = [item for item in scored if item[0] == best]

        if best == 0 or len(tied) > 1:
            return None

        return scored[0][2], "expected_count_and_keywords"

    def title_candidates(
        self,
        document: str,
        keywords: list[str],
    ) -> list[dict[str, Any]]:
        """Top-level groups whose own title covers the question's terms.

        Only top-level group fields are compared, never a group that is
        the whole document. Words present in every candidate's title are
        boilerplate for the document and are ignored, so only the
        distinguishing words decide. Returns [] unless at least one such
        word exists and two or more groups contain all of them.
        """

        graph = self._docs.get(document)

        if graph is None:
            return []

        groups: list[dict[str, Any]] = []

        for name, by_value in graph.groups.items():
            if graph.depth.get(name, 0) != 0:
                continue

            for value, members in by_value.items():
                if len(members) >= len(graph.ids):
                    continue

                lines = self._shared_lines(graph, members)

                groups.append(
                    {
                        "document": document,
                        "field": name,
                        "value": value,
                        "size": len(members),
                        "lines": lines,
                        "terms": _tokens(" ".join(lines)),
                    }
                )

        if len(groups) < 2:
            return []

        stems = {_stem(k.lower()) for k in keywords if not k.isdigit()}
        boilerplate = set.intersection(*(g["terms"] for g in groups))
        wanted = stems - boilerplate

        if not wanted:
            return []

        return [
            {k: v for k, v in g.items() if k != "terms"}
            for g in groups
            if wanted <= g["terms"]
        ]

    def _linked(
        self,
        graph: _DocGraph,
        roots: list[str],
        depth: int,
        limit: int,
        exclude: set[str],
    ) -> list[str]:
        found: list[str] = []
        seen = set(roots) | set(exclude)
        frontier = deque((root, 0) for root in roots)

        while frontier and len(found) < limit:
            current, level = frontier.popleft()

            if level >= depth:
                continue

            for nxt in sorted(
                graph.links.get(current, ()),
                key=lambda c: graph.order[c],
            ):
                if nxt in seen:
                    continue

                seen.add(nxt)
                found.append(nxt)
                frontier.append((nxt, level + 1))

                if len(found) >= limit:
                    break

        return sorted(found, key=lambda c: graph.order[c])

    # --------------------------------------------------------
    # Expansion
    # --------------------------------------------------------

    def _peer_group_found(
        self,
        usable: list[Any],
        cfg: ExpansionSettings,
    ) -> bool:
        """Do several kept seeds belong to one small set of sibling records?"""

        if os.getenv("PEER_COMPLETION", "false").strip().lower() not in (
            "1", "true", "yes", "on",
        ):
            return False

        try:
            min_seeds = max(2, int(os.getenv("PEER_MIN_SEEDS", "2")))
            max_group = int(os.getenv("PEER_MAX_GROUP", "30"))
        except ValueError:
            return False

        found: dict[tuple[str, str, str], tuple[set[str], int]] = {}

        for seed in usable[: cfg.seed_only_count]:
            graph = self._docs.get(seed.document)

            if graph is None:
                continue

            chain, _too_large = self._chain(graph, seed.chunk_id, False, cfg)

            if not chain:
                continue

            ref = chain[0]

            if len(ref.members) > max_group:
                continue

            key = (seed.document, ref.field, str(ref.value))
            ids, _ = found.setdefault(key, (set(), len(ref.members)))
            ids.add(seed.chunk_id)

        # Complete a group only when it has members the seeds do not
        # already cover; a group made only of its seeds has nothing to add.
        return any(
            len(ids) >= min_seeds and size > len(ids)
            for ids, size in found.values()
        )

    def expand(
        self,
        seeds: Iterable[dict[str, Any]],
        analysis: Any = None,
        settings: ExpansionSettings | None = None,
    ) -> Expansion:
        """Expand semantic seeds into document-scoped evidence.

        seeds: dicts with chunk_id and optionally document and score,
               best first (as returned by semantic_search).
        analysis: a QueryAnalysis (or any object with the same fields).
        """

        started = perf_counter()
        cfg = settings or self.settings

        scope = list(getattr(analysis, "document_scope", None) or [])
        intent = getattr(analysis, "intent", "general")
        complete = bool(getattr(analysis, "needs_all_related", False))
        summary = bool(getattr(analysis, "wants_summary", False))
        expected = getattr(analysis, "expected_count", None)
        keywords = list(getattr(analysis, "keywords", None) or [])

        if complete:
            mode = "complete"
        elif intent in ("fact", "general"):
            mode = "seeds"
        else:
            mode = "group"

        result = Expansion(mode=mode)

        # ---------- seed normalisation and document scoping ----------

        usable: list[_Seed] = []
        seen: set[str] = set()
        dropped = 0
        seeds_in = 0

        for index, seed in enumerate(seeds):
            seeds_in += 1
            chunk_id = str(
                seed.get("chunk_id") or seed.get("id") or ""
            ).strip()

            if not chunk_id or chunk_id in seen:
                continue

            seen.add(chunk_id)

            document = seed.get("document") or self._doc_of.get(chunk_id)

            if scope and document not in scope:
                dropped += 1
                continue

            graph = self._docs.get(document) if document else None

            if graph is None or chunk_id not in graph.fields:
                result.unknown_seed_ids.append(chunk_id)
                continue

            usable.append(
                _Seed(chunk_id, document, float(seed.get("score") or 0.0), index)
            )

        for name in scope:
            if name in self._docs and not any(
                s.document == name for s in usable
            ):
                result.warnings.append(f"no_seeds_for_document:{name}")

        if result.unknown_seed_ids:
            result.warnings.append(
                f"seeds_not_in_graph:{len(result.unknown_seed_ids)}"
            )

        # ---------- peer completion (opt-in) ----------

        if mode == "seeds" and self._peer_group_found(usable, cfg):
            mode = "group"
            result.mode = "group"

        # ---------- seeds only: no expansion ----------

        if mode == "seeds":
            for seed in usable[: cfg.seed_only_count]:
                result.standalone_ids.append(seed.chunk_id)
                result.chunk_documents[seed.chunk_id] = seed.document

            return self._finish(
                result, seeds_in, len(usable), dropped, started
            )

        # ---------- group expansion per document ----------

        documents: list[str] = []

        for seed in usable:
            if seed.document not in documents:
                documents.append(seed.document)

        primary_ids: set[int] = set()
        anchors_all: dict[str, list[str]] = {}

        for document in documents:
            graph = self._docs[document]
            anchors = [s for s in usable if s.document == document][
                : cfg.anchor_seeds
            ]
            anchors_all[document] = [s.chunk_id for s in anchors]

            picks: dict[tuple[str, str], _Pick] = {}

            for seed in anchors:
                pick = self._target(
                    graph,
                    seed.chunk_id,
                    keywords,
                    expected,
                    complete,
                    summary,
                    cfg,
                )

                if pick is None:
                    result.standalone_ids.append(seed.chunk_id)
                    result.chunk_documents[seed.chunk_id] = document
                    continue

                key = (pick.ref.field, pick.ref.value)
                entry = picks.setdefault(key, pick)
                entry.seed_ids.append(seed.chunk_id)

            # Seeds beyond the anchors: they never add evidence, but
            # they show which other groups also match the question.
            doc_seeds = [s for s in usable if s.document == document]
            extras = doc_seeds[
                cfg.anchor_seeds: cfg.anchor_seeds + cfg.alt_seeds
            ]
            extra_alts: dict[tuple[str, str], dict[str, Any]] = {}

            for seed in extras:
                pick = self._target(
                    graph,
                    seed.chunk_id,
                    keywords,
                    expected,
                    complete,
                    summary,
                    cfg,
                )

                if pick is None:
                    continue

                key = (pick.ref.field, pick.ref.value)

                if key in picks:
                    picks[key].seed_ids.append(seed.chunk_id)
                    continue

                host = next(
                    (
                        p for p in picks.values()
                        if seed.chunk_id in p.ref.members
                    ),
                    None,
                )

                if host is not None:
                    host.seed_ids.append(seed.chunk_id)
                    continue

                entry = extra_alts.setdefault(
                    key,
                    {
                        "document": document,
                        "field": pick.ref.field,
                        "value": pick.ref.value,
                        "size": len(pick.ref.members),
                        "seed_ids": [],
                    },
                )
                entry["seed_ids"].append(seed.chunk_id)

            ordered = list(picks.values())

            # drop groups wholly contained in another selected group
            kept: list[_Pick] = []

            for pick in ordered:
                members = set(pick.ref.members)
                container = next(
                    (
                        other
                        for other in ordered
                        if other is not pick
                        and members < set(other.ref.members)
                    ),
                    None,
                )

                if container is not None:
                    container.seed_ids.extend(
                        s for s in pick.seed_ids
                        if s not in container.seed_ids
                    )
                else:
                    kept.append(pick)

            limit = 1 if mode == "complete" else cfg.max_groups

            for position, pick in enumerate(kept):
                if position < limit:
                    group = ResolvedGroup(
                        document=document,
                        field=pick.ref.field,
                        value=pick.ref.value,
                        chunk_ids=list(pick.ref.members),
                        seed_ids=list(pick.seed_ids),
                        reason=pick.reason,
                        whole_document=pick.ref.whole,
                        truncated=pick.truncated,
                        path=pick.path,
                        shared_lines=self._shared_lines(
                            graph, pick.ref.members
                        ),
                    )

                    if pick.truncated:
                        result.warnings.append(
                            f"group_truncated_size_limit:{document}:"
                            f"{pick.ref.field}={pick.ref.value}"
                        )

                    if position == 0:
                        primary_ids.add(id(group))

                    result.groups.append(group)
                else:
                    result.alternatives.append(
                        {
                            "document": document,
                            "field": pick.ref.field,
                            "value": pick.ref.value,
                            "size": len(pick.ref.members),
                            "seed_ids": pick.seed_ids,
                        }
                    )

            known = {
                (g.document, g.field, g.value) for g in result.groups
            } | {
                (a["document"], a["field"], a["value"])
                for a in result.alternatives
            }

            for (field_name, value), entry in extra_alts.items():
                if (document, field_name, value) not in known:
                    result.alternatives.append(entry)

        self._apply_budget(result, primary_ids, cfg)

        # ---------- chunk-to-chunk links ----------

        covered = {c for g in result.groups for c in g.chunk_ids}
        covered |= set(result.standalone_ids)

        for document in documents:
            graph = self._docs[document]

            if not graph.links or cfg.max_depth < 1:
                continue

            linked = self._linked(
                graph,
                anchors_all[document],
                cfg.max_depth,
                cfg.link_limit,
                covered,
            )

            for chunk_id in linked:
                result.linked_ids.append(chunk_id)
                result.chunk_documents[chunk_id] = document

            covered |= set(linked)

        return self._finish(result, seeds_in, len(usable), dropped, started)

    # --------------------------------------------------------
    # Budget and result assembly
    # --------------------------------------------------------

    def _apply_budget(
        self,
        result: Expansion,
        primary_ids: set[int],
        cfg: ExpansionSettings,
    ) -> None:
        """Keep total evidence within max_records without hiding it."""

        def total() -> int:
            ids = {c for g in result.groups for c in g.chunk_ids}
            ids |= set(result.standalone_ids)

            return len(ids)

        while total() > cfg.max_records:
            extra = [g for g in result.groups if id(g) not in primary_ids]

            if not extra:
                break

            dropped = extra[-1]
            result.groups.remove(dropped)
            result.alternatives.append(
                {
                    "document": dropped.document,
                    "field": dropped.field,
                    "value": dropped.value,
                    "size": len(dropped.chunk_ids),
                    "seed_ids": dropped.seed_ids,
                }
            )
            result.warnings.append(
                f"group_dropped_record_budget:{dropped.document}:"
                f"{dropped.field}={dropped.value}"
            )

        if total() > cfg.max_records and result.groups:
            share = max(1, cfg.max_records // len(result.groups))

            for group in result.groups:
                if len(group.chunk_ids) > share:
                    group.chunk_ids = self._window(
                        group.chunk_ids, group.seed_ids, share
                    )
                    group.truncated = True
                    result.warnings.append(
                        f"group_truncated_record_budget:{group.document}:"
                        f"{group.field}={group.value}"
                    )

    def _finish(
        self,
        result: Expansion,
        seeds_in: int,
        seeds_used: int,
        dropped: int,
        started: float,
    ) -> Expansion:
        ordered: list[str] = []
        seen: set[str] = set()

        def add(chunk_id: str, document: str) -> None:
            if chunk_id not in seen:
                seen.add(chunk_id)
                ordered.append(chunk_id)
                result.chunk_documents[chunk_id] = document

        for group in result.groups:
            for chunk_id in group.chunk_ids:
                add(chunk_id, group.document)

        for chunk_id in result.standalone_ids:
            add(chunk_id, result.chunk_documents[chunk_id])

        for chunk_id in result.linked_ids:
            add(chunk_id, result.chunk_documents[chunk_id])

        result.chunk_ids = ordered

        for chunk_id in ordered:
            graph = self._docs[result.chunk_documents[chunk_id]]
            found = graph.flags.get(chunk_id)

            if found:
                result.flags[chunk_id] = sorted(found)

        seed_chunks = {
            c
            for g in result.groups
            for c in g.seed_ids
        } | set(result.standalone_ids)

        result.stats = {
            "mode": result.mode,
            "seeds_in": seeds_in,
            "seeds_used": seeds_used,
            "dropped_out_of_scope": dropped,
            "unknown_seeds": len(result.unknown_seed_ids),
            "groups": len(result.groups),
            "chunks": len(ordered),
            "seed_chunks": len(seed_chunks & seen),
            "expansion_added": len(ordered) - len(seed_chunks & seen),
            "expansion_seconds": round(perf_counter() - started, 5),
        }

        return result