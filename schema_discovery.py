"""Read-only, document-agnostic schema discovery for Qdrant payloads.

The retrieval layer must work for any document that follows the
normalized chunk schema, so it cannot hardcode field names per
document type. This module learns the structure from the data:

* Which payload fields can group chunks (shared values inside one
  document), including fields nested inside metadata dicts. Groups
  are found from the data itself (structural discovery); name
  patterns are only extra hints.
* Which of those fields are record-level (unique per chunk).
* Which of those fields are parents of which (every value of the
  child maps to exactly one value of the parent). Edges to
  record-level fields are kept: they mark the leaf level.
* Which relationship edge types exist, and whether their endpoints
  resolve to a chunk ID or to a value of a discovered field in the
  same document (and which field). Edges that do not resolve are
  chunk-local annotations, not links.
* Which ordering fields exist, how well they cover the document,
  and whether they are numeric; and whether chunk IDs carry a
  unique numeric sequence.
* Which chunks link to images.
* Which group values collide across documents.

Pure functions: no Qdrant, no model, no config import at module
level, so they are trivially testable. Run this file directly to
print a report for your real collection:

    python schema_discovery.py
"""

from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from fnmatch import fnmatchcase
from typing import Any, Iterable

DEFAULT_DOC_FIELD = "doc_key"
DEFAULT_PATTERNS = ("*_id", "group_uid", "section")
DEFAULT_EXCLUDE = (
    "chunk_id",
    "source_chunk_id",
    "doc_id",
    "point_id",
    "qdrant_point_id",
)
DEFAULT_MIN_GROUP_SIZE = 2
DEFAULT_IMAGE_FIELDS = ("image_assets", "image_refs")
DEFAULT_ORDERING_PATTERNS = (
    "sheet",
    "row",
    "*_row",
    "page",
    "page_number",
    "cell",
    "slot_number",
    "*_index",
    "*_order",
    "*_seq",
    "locator",
)

CHUNK_ID_LABEL = "(chunk id)"

# Pipeline fields of the normalized chunk schema. They describe how
# a chunk was produced, not how document content is grouped, so the
# structural tier never proposes them as groups (chunk_type would
# also mix different semantic record types in one scope).
_PIPELINE_FIELDS = frozenset(
    {
        "chunk_type",
        "embedding_model",
        "schema_version",
        "package_path",
        "strategy",
        "text_sha256",
        "retrieval_eligible",
    }
)

# Structural tier thresholds.
_MAX_GROUP_VALUE_LEN = 80
_MIN_GROUPED_SHARE = 0.5

_SCALARS = (str, int, float, bool)
_SKIP_KEYS = {
    "text",
    "chunk_text",
    "content",
    "page_content",
    "embedding_text",
    "relationships",
    "warnings",
}
_MAX_DEPTH = 3
_NUMBER = re.compile(r"^-?\d+(\.\d+)?$")


# ============================================================
# Record access (payload top level + nested metadata dicts)
# ============================================================

def _flatten(
    source: dict[str, Any],
    out: dict[str, Any],
    depth: int = 0,
) -> None:
    """Collect scalar leaves. Scalars at this level win over nested."""

    nested: list[dict[str, Any]] = []

    for key, value in source.items():
        if key in _SKIP_KEYS:
            continue

        if isinstance(value, dict):
            nested.append(value)
            continue

        if value is None or value == "":
            continue

        if isinstance(value, _SCALARS):
            out.setdefault(key, value)

    if depth < _MAX_DEPTH:
        for value in nested:
            _flatten(value, out, depth + 1)


def scalar_fields(record: dict[str, Any]) -> dict[str, Any]:
    """Flatten scalar payload fields to their leaf names.

    Metadata (including nested dicts such as metadata.source) wins
    over top-level values, matching the existing
    get_payload_metadata behaviour. Lists are skipped.
    """

    fields: dict[str, Any] = {}

    metadata = record.get("metadata")

    if isinstance(metadata, dict):
        _flatten(metadata, fields)

    _flatten(
        {key: value for key, value in record.items() if key != "metadata"},
        fields,
    )

    return fields


def record_id(record: dict[str, Any]) -> str:
    value = (
        record.get("id")
        or record.get("chunk_id")
        or record.get("source_chunk_id")
        or record.get("qdrant_point_id")
        or ""
    )

    return str(value).strip()


def document_of(
    record: dict[str, Any],
    doc_field: str = DEFAULT_DOC_FIELD,
) -> str:
    """Document identity: the configured field, else the ID prefix."""

    value = scalar_fields(record).get(doc_field)

    if value is not None:
        return str(value)

    rid = record_id(record)

    if ":" in rid:
        return rid.split(":", 1)[0]

    return "unknown"


def get_relationships(record: dict[str, Any]) -> list[dict[str, Any]]:
    metadata = record.get("metadata")

    value = record.get("relationships")

    if not value and isinstance(metadata, dict):
        value = metadata.get("relationships")

    if isinstance(value, dict):
        value = [value]

    if not isinstance(value, list):
        return []

    return [item for item in value if isinstance(item, dict)]


def relationship_type(relationship: dict[str, Any]) -> str:
    """Edge type under any key used by the existing schemas."""

    return str(
        relationship.get("type")
        or relationship.get("kind")
        or relationship.get("predicate")
        or "unknown"
    )


def relationship_endpoints(
    relationship: dict[str, Any],
) -> tuple[str | None, str | None]:
    """(source, target) under either key naming used in the data."""

    source = relationship.get("source", relationship.get("source_id"))
    target = relationship.get("target", relationship.get("target_id"))

    return (
        None if source is None else str(source),
        None if target is None else str(target),
    )


def _raw(record: dict[str, Any], key: str) -> Any:
    value = record.get(key)

    if value:
        return value

    metadata = record.get("metadata")

    if isinstance(metadata, dict):
        return metadata.get(key)

    return None


# ============================================================
# Structural group discovery (no field names involved)
# ============================================================

def _is_number(value: Any) -> bool:
    if isinstance(value, bool):
        return False

    if isinstance(value, (int, float)):
        return True

    return isinstance(value, str) and bool(_NUMBER.match(value.strip()))


def _structural_group_fields(
    rows: list[dict[str, Any]],
    doc_field: str,
    exclude: set[str],
    skip: set[str],
    min_group_size: int,
) -> list[str]:
    """Fields that behave like groups, judged by their values only.

    A field qualifies when, inside one document:
    * every value is a short, non-numeric string (numbers are
      positions or measures, not groups);
    * it takes at least two different values (a constant is a
      document attribute);
    * most chunks share their value with at least min_group_size
      chunks (a field that is mostly unique is an identifier or a
      free-text label).
    """

    columns: dict[str, list[Any]] = defaultdict(list)

    for row in rows:
        for field, value in row.items():
            columns[field].append(value)

    found: list[str] = []

    for field, column in columns.items():
        if (
            field in skip
            or field in exclude
            or field == doc_field
            or field in _PIPELINE_FIELDS
        ):
            continue

        if len(column) < min_group_size:
            continue

        if not all(
            isinstance(value, str)
            and len(value) <= _MAX_GROUP_VALUE_LEN
            and not _is_number(value)
            for value in column
        ):
            continue

        counts = Counter(column)

        if len(counts) < 2:
            continue

        grouped = sum(
            count for count in counts.values() if count >= min_group_size
        )

        if grouped / len(column) < _MIN_GROUPED_SHARE:
            continue

        found.append(field)

    return sorted(found)


# ============================================================
# Ordering profile (validates name-matched ordering fields)
# ============================================================

def _ordering_profile(
    rows: list[dict[str, Any]],
    field: str,
) -> dict[str, Any]:
    """Describe how usable a name-matched ordering field really is."""

    present = [row[field] for row in rows if field in row]
    distinct = {str(value) for value in present}

    return {
        "chunks": len(present),
        "covers_all_chunks": len(present) == len(rows),
        "distinct_values": len(distinct),
        "numeric": bool(present) and all(_is_number(v) for v in present),
        "unique_per_chunk": len(distinct) == len(present),
    }


# ============================================================
# Hierarchy inference
# ============================================================

def _infer_hierarchy(
    values: dict[str, dict[int, str]],
    min_size: int,
) -> list[dict[str, str]]:
    """Return direct parent -> child field edges.

    A is a parent of B when, over chunks that have both fields,
    every value of B maps to exactly one value of A and A has
    fewer distinct values than B. The closest parent is the one
    with the most distinct values.

    Fields that are unique per chunk (see record_id_fields) take
    part as children on purpose: the edge marks the record level.
    """

    distinct = {
        field: len(set(mapping.values()))
        for field, mapping in values.items()
    }

    parents: dict[str, list[str]] = defaultdict(list)

    for child in values:
        for parent in values:
            if parent == child:
                continue

            if distinct[parent] >= distinct[child]:
                continue

            shared = values[child].keys() & values[parent].keys()

            if len(shared) < min_size:
                continue

            mapping: dict[str, str] = {}
            functional = True

            for index in shared:
                child_value = values[child][index]
                parent_value = values[parent][index]

                if mapping.setdefault(child_value, parent_value) != parent_value:
                    functional = False
                    break

            if functional:
                parents[child].append(parent)

    edges = [
        {
            "parent": max(
                candidates,
                key=lambda name: (distinct[name], name),
            ),
            "child": child,
        }
        for child, candidates in parents.items()
    ]

    return sorted(edges, key=lambda edge: (edge["child"], edge["parent"]))


# ============================================================
# Per-document analysis
# ============================================================

def _analyze_document(
    records: list[dict[str, Any]],
    doc_field: str,
    patterns: Iterable[str],
    exclude: Iterable[str],
    min_group_size: int,
    image_fields: Iterable[str],
    ordering_patterns: Iterable[str],
    structural_groups: bool,
) -> tuple[dict[str, Any], dict[str, set[str]]]:

    patterns = tuple(patterns)
    exclude = set(exclude)
    ordering_patterns = tuple(ordering_patterns)

    rows = [scalar_fields(record) for record in records]

    field_counts: Counter[str] = Counter()
    for row in rows:
        field_counts.update(row.keys())

    chunk_types = Counter(
        str(row.get("chunk_type", "unknown")) for row in rows
    )

    pattern_candidates = sorted(
        field
        for field, count in field_counts.items()
        if count >= min_group_size
        and field != doc_field
        and field not in exclude
        and any(fnmatchcase(field, pattern) for pattern in patterns)
    )

    structural_candidates = (
        _structural_group_fields(
            rows,
            doc_field,
            exclude,
            set(pattern_candidates),
            min_group_size,
        )
        if structural_groups
        else []
    )

    candidates = sorted(set(pattern_candidates) | set(structural_candidates))

    values: dict[str, dict[int, str]] = {
        field: {
            index: str(row[field])
            for index, row in enumerate(rows)
            if field in row
        }
        for field in candidates
    }

    group_fields: dict[str, dict[str, Any]] = {}
    group_values: dict[str, set[str]] = {}
    record_fields: list[str] = []
    total = len(records)

    for field, mapping in values.items():
        counts = Counter(mapping.values())

        # Every chunk that has the field has its own value.
        if len(counts) == len(mapping):
            record_fields.append(field)

        shared = {
            value: count
            for value, count in counts.items()
            if count >= min_group_size
        }

        if shared:
            largest = max(shared.values())

            group_fields[field] = {
                "distinct_values": len(counts),
                "shared_groups": len(shared),
                "largest_group": largest,
                "chunks_in_groups": sum(shared.values()),
                "spans_whole_document": largest == total,
            }
            group_values[field] = set(shared)

    # Values an edge endpoint may legitimately point at, with the
    # field(s) each value belongs to. Endpoints can name a chunk ID
    # or a value of any discovered field of the same document.
    value_fields: dict[str, set[str]] = defaultdict(set)

    for field, mapping in values.items():
        for value in mapping.values():
            value_fields[value].add(field)

    for record, row in zip(records, rows):
        identifiers = [record_id(record)]

        for key in ("id", "chunk_id", "source_chunk_id"):
            if key in row:
                identifiers.append(str(row[key]))

        for identifier in identifiers:
            if identifier:
                value_fields[identifier].add(CHUNK_ID_LABEL)

    value_fields = dict(value_fields)

    edge_types: Counter[str] = Counter()
    confidence: Counter[str] = Counter()
    resolved_via: Counter[str] = Counter()
    edge_keys: set[str] = set()
    with_edges = 0
    edge_total = 0
    resolved = 0
    unresolved = 0
    unverified = 0
    low_confidence = 0

    for record in records:
        relationships = get_relationships(record)

        if relationships:
            with_edges += 1

        for relationship in relationships:
            edge_total += 1
            edge_types[relationship_type(relationship)] += 1
            edge_keys.update(relationship.keys())

            if "confidence" in relationship:
                level = str(relationship["confidence"]).lower()
                confidence[level] += 1

                if level in ("low", "medium"):
                    low_confidence += 1

            if relationship.get("verified") is False:
                unverified += 1

            endpoints = [
                endpoint
                for endpoint in relationship_endpoints(relationship)
                if endpoint is not None
            ]

            if endpoints and all(
                endpoint in value_fields for endpoint in endpoints
            ):
                resolved += 1

                for endpoint in endpoints:
                    resolved_via["+".join(sorted(value_fields[endpoint]))] += 1
            else:
                unresolved += 1

    suffixes = []

    for record in records:
        match = re.search(r"(\d+)$", record_id(record))

        if match:
            suffixes.append(int(match.group(1)))

    id_sequence = (
        bool(records)
        and len(suffixes) == len(records)
        and len(set(suffixes)) == len(suffixes)
    )

    image_fields = tuple(image_fields)

    ordering_fields = sorted(
        field
        for field in field_counts
        if any(
            fnmatchcase(field, pattern)
            for pattern in ordering_patterns
        )
    )

    analysis = {
        "records": total,
        "chunk_types": dict(chunk_types),
        "fields": dict(sorted(field_counts.items())),
        "candidate_fields": candidates,
        "structural_fields": structural_candidates,
        "group_fields": group_fields,
        "record_id_fields": sorted(record_fields),
        "hierarchy": _infer_hierarchy(values, min_group_size),
        "ordering_fields": ordering_fields,
        "ordering_details": {
            field: _ordering_profile(rows, field)
            for field in ordering_fields
        },
        "id_numeric_suffix_unique": id_sequence,
        "relationships": {
            "records_with_edges": with_edges,
            "edges": edge_total,
            "types": dict(edge_types),
            "confidence": dict(confidence),
            "keys": sorted(edge_keys),
            "edges_resolved": resolved,
            "edges_unresolved": unresolved,
            "unverified": unverified,
            "low_confidence": low_confidence,
        },
        "edge_resolution": {
            "resolved_via": dict(sorted(resolved_via.items())),
        },
        "records_with_image_links": sum(
            1
            for record in records
            if any(_raw(record, field) for field in image_fields)
        ),
        "records_with_warnings": sum(
            1 for record in records if _raw(record, "warnings")
        ),
        "retrieval_ineligible": sum(
            1 for row in rows if row.get("retrieval_eligible") is False
        ),
    }

    return analysis, group_values


# ============================================================
# Public API
# ============================================================

def discover_schema(
    records: Iterable[dict[str, Any]],
    doc_field: str = DEFAULT_DOC_FIELD,
    patterns: Iterable[str] = DEFAULT_PATTERNS,
    exclude: Iterable[str] = DEFAULT_EXCLUDE,
    min_group_size: int = DEFAULT_MIN_GROUP_SIZE,
    image_fields: Iterable[str] = DEFAULT_IMAGE_FIELDS,
    ordering_patterns: Iterable[str] = DEFAULT_ORDERING_PATTERNS,
    structural_groups: bool = True,
) -> dict[str, Any]:
    """Profile payload records per document. Read-only."""

    by_document: dict[str, list[dict[str, Any]]] = defaultdict(list)
    total = 0

    for record in records:
        total += 1
        by_document[document_of(record, doc_field)].append(record)

    documents: dict[str, Any] = {}
    seen: dict[str, dict[str, set[str]]] = defaultdict(
        lambda: defaultdict(set)
    )

    for document, doc_records in sorted(by_document.items()):
        analysis, group_values = _analyze_document(
            doc_records,
            doc_field,
            patterns,
            exclude,
            min_group_size,
            image_fields,
            ordering_patterns,
            structural_groups,
        )

        documents[document] = analysis

        for field, group_set in group_values.items():
            for value in group_set:
                seen[field][value].add(document)

    cross_document = {
        field: {
            value: sorted(docs)
            for value, docs in sorted(value_map.items())
            if len(docs) > 1
        }
        for field, value_map in sorted(seen.items())
    }

    cross_document = {
        field: collisions
        for field, collisions in cross_document.items()
        if collisions
    }

    return {
        "record_count": total,
        "documents": documents,
        "cross_document_values": cross_document,
    }


def format_report(report: dict[str, Any]) -> str:
    lines = [f"Records: {report['record_count']}"]

    for document, info in report["documents"].items():
        lines.append("")
        lines.append(f"=== document: {document} ({info['records']} chunks)")
        lines.append(f"chunk types: {info['chunk_types']}")
        lines.append(f"ordering fields: {info['ordering_fields']}")

        for field, profile in info["ordering_details"].items():
            lines.append(f"  ordering {field}: {profile}")

        lines.append(
            f"chunk IDs end in a unique number: "
            f"{info['id_numeric_suffix_unique']}"
        )
        lines.append(f"candidate group fields: {info['candidate_fields']}")
        lines.append(
            f"  found by structure (not by name): "
            f"{info['structural_fields']}"
        )
        lines.append(
            f"record-level fields (unique per chunk): "
            f"{info['record_id_fields']}"
        )

        for field, stats in info["group_fields"].items():
            lines.append(f"  group field {field}: {stats}")

        if info["hierarchy"]:
            lines.append("hierarchy (parent -> child):")
            for edge in info["hierarchy"]:
                lines.append(f"  {edge['parent']} -> {edge['child']}")
        else:
            lines.append("hierarchy: none inferred")

        lines.append(f"relationship edges: {info['relationships']}")
        lines.append(
            f"edge endpoints resolved via: "
            f"{info['edge_resolution']['resolved_via']}"
        )
        lines.append(
            f"chunks with image links: {info['records_with_image_links']}"
        )
        lines.append(
            f"chunks with warnings: {info['records_with_warnings']}"
        )
        lines.append(
            f"retrieval_eligible=False: {info['retrieval_ineligible']}"
        )
        lines.append(f"all fields: {info['fields']}")

    lines.append("")

    if report["cross_document_values"]:
        lines.append(
            "Group values shared by several documents "
            "(scopes must include the document):"
        )
        for field, collisions in report["cross_document_values"].items():
            for value, docs in collisions.items():
                lines.append(f"  {field}={value!r} in {docs}")
    else:
        lines.append("No group values are shared across documents.")

    return "\n".join(lines)


# ============================================================
# CLI: profile the real collection (read-only, no model loaded)
# ============================================================

def _short(value: Any, limit: int = 600) -> str:
    text = json.dumps(value, ensure_ascii=False, default=str)

    return text if len(text) <= limit else text[:limit] + "..."


def main() -> None:
    from qdrant_client import QdrantClient

    from config import (
        DOCUMENT_ID_FIELD,
        GROUP_FIELD_EXCLUDE,
        GROUP_FIELD_PATTERNS,
        GROUP_MIN_SIZE,
        IMAGE_LINK_FIELDS,
        IMAGES_COLLECTION,
        ORDERING_FIELD_PATTERNS,
        QDRANT_API_KEY,
        QDRANT_COLLECTION,
        QDRANT_URL,
        SCROLL_PAGE_SIZE,
    )

    client = QdrantClient(
        url=QDRANT_URL,
        api_key=QDRANT_API_KEY,
        timeout=30,
    )

    try:
        records: list[dict[str, Any]] = []
        offset = None

        while True:
            points, offset = client.scroll(
                collection_name=QDRANT_COLLECTION,
                limit=SCROLL_PAGE_SIZE,
                offset=offset,
                with_payload=True,
                with_vectors=False,
            )

            for point in points:
                record = dict(point.payload or {})
                record["qdrant_point_id"] = str(point.id)
                records.append(record)

            if offset is None:
                break

        report = discover_schema(
            records,
            doc_field=DOCUMENT_ID_FIELD,
            patterns=GROUP_FIELD_PATTERNS,
            exclude=GROUP_FIELD_EXCLUDE,
            min_group_size=GROUP_MIN_SIZE,
            image_fields=IMAGE_LINK_FIELDS,
            ordering_patterns=ORDERING_FIELD_PATTERNS,
        )

        print(f"Collection: {QDRANT_COLLECTION}")
        print(format_report(report))

        # Image collection shape
        print(f"\nImage collection: {IMAGES_COLLECTION}")

        try:
            info = client.get_collection(IMAGES_COLLECTION)
            print("points:", info.points_count)

            points, _ = client.scroll(
                collection_name=IMAGES_COLLECTION,
                limit=1,
                with_payload=True,
                with_vectors=False,
            )

            if points:
                print("sample point id:", points[0].id)
                print("sample payload:", _short(points[0].payload))
        except Exception as exc:
            print("Could not read image collection:", repr(exc))

    finally:
        client.close()


if __name__ == "__main__":
    main()
