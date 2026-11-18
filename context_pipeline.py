
"""Relationship-aware context preparation for RAG.

This module:
- Preserves distinct records even when their text is identical.
- Expands cause/effect records only within the selected effect scope.
- Preserves low-confidence records and warnings.
- Keeps risk-register rows as individual records.
- Keeps process records separate from cause/effect records.
- Preserves source, image and relationship metadata.

This module does not modify Qdrant or existing embeddings.
"""

from __future__ import annotations

import re
from collections import defaultdict
from typing import Any


# ============================================================
# Basic field access
# ============================================================

def get_metadata(record: dict[str, Any]) -> dict[str, Any]:
    """Return normalized metadata from a record."""

    raw_metadata = record.get("metadata") or {}

    if not isinstance(raw_metadata, dict):
        raw_metadata = {}

    metadata = dict(raw_metadata)

    nested = metadata.get("metadata")

    if isinstance(nested, dict):
        for key, value in nested.items():
            metadata.setdefault(key, value)

    keys = (
        "doc_key",
        "chunk_type",
        "locator",
        "page",
        "sheet",
        "row",
        "cell",
        "relationships",
        "image_assets",
        "image_refs",
        "warnings",
        "retrieval_eligible",
        "source",
        "source_chunk_id",
        "cause_id",
        "category_id",
        "effect_id",
        "process_id",
        "record_id",
        "confidence",
        "category",
        "category_name",
        "main_effect",
        "effect",
        "effect_name",
        "process",
        "process_name",
        "source_record_ids",
        "source_cell_refs",
    )

    for key in keys:
        if key in record:
            metadata.setdefault(key, record[key])

    return metadata


def get_record_id(record: dict[str, Any]) -> str:
    """Return the normalized chunk identity, not the source record identity."""

    metadata = get_metadata(record)

    value = (
        record.get("chunk_id")
        or record.get("id")
        or metadata.get("chunk_id")
        or metadata.get("id")
        or record.get("source_chunk_id")
        or metadata.get("source_chunk_id")
    )

    if value is None:
        return ""

    return str(value).strip()


def get_text(record: dict[str, Any]) -> str:
    """Return the first available non-empty text field."""

    for key in (
        "text",
        "chunk_text",
        "content",
        "page_content",
        "embedding_text",
    ):
        value = record.get(key)

        if isinstance(value, str) and value.strip():
            return value.strip()

    return ""


def get_relationships(record: dict[str, Any]) -> list[dict[str, Any]]:
    """Return relationship objects in a consistent list format."""

    metadata = get_metadata(record)

    value = (
        record.get("relationships")
        or metadata.get("relationships")
        or []
    )

    if isinstance(value, dict):
        value = [value]

    if not isinstance(value, list):
        return []

    return [
        item
        for item in value
        if isinstance(item, dict)
    ]


def get_value(
    record: dict[str, Any],
    field: str,
) -> str | None:
    """Read a field from the record or its metadata."""

    metadata = get_metadata(record)

    value = record.get(field)

    if value is None:
        value = metadata.get(field)

    if value is None:
        return None

    value = str(value).strip()

    return value or None


def get_chunk_type(record: dict[str, Any]) -> str:
    return str(
        get_value(record, "chunk_type") or ""
    ).strip().lower()


# ============================================================
# Question intent
# ============================================================

def infer_intent(question: str) -> str:
    q = question.lower()

    if any(
        term in q
        for term in (
            "risk",
            "risks",
            "mitigation",
            "potential impact",
            "risk register",
        )
    ):
        return "risk"

    if any(
        term in q
        for term in (
            "cause",
            "causes",
            "root cause",
            "why does",
            "why do",
            "reason for",
            "fishbone",
        )
    ):
        return "cause_effect"

    if any(
        term in q
        for term in (
            "process owner",
            "who owns",
            "owner of",
            "owner",
            "team",
            "team members",
            "input",
            "output",
            "support process",
            "process activity",
            "process activities",
            "final quality control",
            "fqc",
        )
    ):
        return "process"

    if any(
        term in q
        for term in (
            "image",
            "diagram",
            "picture",
            "figure",
        )
    ):
        return "image"

    if any(
        term in q
        for term in (
            "revision",
            "document number",
            "approval",
            "effective date",
            "document control",
        )
    ):
        return "document_control"

    if any(
        term in q
        for term in (
            "procedure",
            "work instruction",
            "how to",
            "test method",
        )
    ):
        return "instruction"

    return "general"


def is_exhaustive_question(question: str) -> bool:
    q = question.lower()

    return bool(
        re.search(
            r"\b(all|every|each|complete|entire|list all|"
            r"all identified|all available|enumerate)\b",
            q,
        )
    )


# ============================================================
# Safe deduplication
# ============================================================

def deduplicate_records(
    records: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], int]:
    """Deduplicate by record identity only, never by text."""

    output: list[dict[str, Any]] = []
    seen_ids: set[str] = set()

    for index, record in enumerate(records):
        record_id = get_record_id(record)

        # Records without IDs remain separate.
        key = (
            record_id
            if record_id
            else f"anonymous_record_{index}"
        )

        if key in seen_ids:
            continue

        seen_ids.add(key)
        output.append(record)

    return output, len(records) - len(output)


# ============================================================
# Relationship index
# ============================================================

class RelationshipIndex:
    def __init__(
        self,
        records: list[dict[str, Any]],
    ):
        self.records = records

        self.by_effect: dict[str, list[dict[str, Any]]] = defaultdict(list)
        self.by_process: dict[str, list[dict[str, Any]]] = defaultdict(list)
        self.by_entity: dict[str, list[dict[str, Any]]] = defaultdict(list)
        self.by_chunk_id: dict[str, dict[str, Any]] = {}

        for record in records:
            record_id = get_record_id(record)

            if record_id:
                self.by_chunk_id[record_id] = record

            effect_id = get_value(record, "effect_id")
            process_id = get_value(record, "process_id")

            if effect_id:
                self.by_effect[effect_id].append(record)

            if process_id:
                self.by_process[process_id].append(record)

            for field in (
                "cause_id",
                "category_id",
                "effect_id",
                "process_id",
                "record_id",
            ):
                value = get_value(record, field)

                if value:
                    self.by_entity[value].append(record)

            for relationship in get_relationships(record):
                for endpoint in ("source", "target"):
                    value = relationship.get(endpoint)

                    if value is not None:
                        self.by_entity[str(value)].append(record)


# ============================================================
# Relationship expansion
# ============================================================

class RelationshipExpander:
    def __init__(
        self,
        all_records: list[dict[str, Any]],
    ):
        self.index = RelationshipIndex(all_records)

    def expand(
        self,
        seeds: list[dict[str, Any]],
        question: str,
        max_records: int = 250,
    ) -> tuple[list[dict[str, Any]], dict[str, Any]]:

        if max_records < 1:
            raise ValueError("max_records must be at least 1.")

        selected: dict[str, dict[str, Any]] = {}
        anonymous_index = 0

        for record in seeds:
            record_id = get_record_id(record)

            if record_id:
                selected.setdefault(record_id, record)
            else:
                key = f"anonymous_seed_{anonymous_index}"
                anonymous_index += 1
                selected[key] = record

        intent = infer_intent(question)
        exhaustive = is_exhaustive_question(question)

        # ----------------------------------------------------
        # Determine seed scopes
        # ----------------------------------------------------

        effect_ids: set[str] = set()
        process_ids: set[str] = set()

        for record in seeds:
            effect_id = get_value(record, "effect_id")
            process_id = get_value(record, "process_id")

            if effect_id:
                effect_ids.add(effect_id)

            if process_id:
                process_ids.add(process_id)

        added_by_scope = 0
        scope_cap_reached = False

        # ----------------------------------------------------
        # Cause/effect expansion
        # ----------------------------------------------------

        if intent == "cause_effect":
            # An effect ID is the authoritative boundary.
            # Never expand a cause question through category_id,
            # cause_id or generic relationship endpoints.
            #
            # This prevents records from another effect from
            # entering the answer merely because they share
            # a category or relationship entity.

            for effect_id in sorted(effect_ids):
                matching_records = self.index.by_effect.get(
                    effect_id,
                    [],
                )

                for record in matching_records:
                    record_id = get_record_id(record)

                    if not record_id or record_id in selected:
                        continue

                    if len(selected) >= max_records:
                        scope_cap_reached = True
                        break

                    selected[record_id] = record
                    added_by_scope += 1

                if scope_cap_reached:
                    break

        # ----------------------------------------------------
        # Process expansion
        # ----------------------------------------------------

        elif intent == "process":
            for process_id in sorted(process_ids):
                matching_records = self.index.by_process.get(
                    process_id,
                    [],
                )

                for record in matching_records:
                    record_id = get_record_id(record)

                    if not record_id or record_id in selected:
                        continue

                    if len(selected) >= max_records:
                        scope_cap_reached = True
                        break

                    selected[record_id] = record
                    added_by_scope += 1

                if scope_cap_reached:
                    break

        # ----------------------------------------------------
        # Other intents: one-hop explicit relationship expansion
        # ----------------------------------------------------

        added_by_relationship = 0

        if intent not in ("cause_effect", "process"):
            initial_records = list(selected.values())
            visited_entities: set[str] = set()

            for record in initial_records:
                entities: set[str] = set()

                for field in (
                    "cause_id",
                    "category_id",
                    "effect_id",
                    "process_id",
                    "record_id",
                ):
                    value = get_value(record, field)

                    if value:
                        entities.add(value)

                for relationship in get_relationships(record):
                    for endpoint in ("source", "target"):
                        value = relationship.get(endpoint)

                        if value is not None:
                            entities.add(str(value))

                for entity in entities:
                    if entity in visited_entities:
                        continue

                    visited_entities.add(entity)

                    for linked in self.index.by_entity.get(entity, []):
                        record_id = get_record_id(linked)

                        if not record_id or record_id in selected:
                            continue

                        if len(selected) >= max_records:
                            scope_cap_reached = True
                            break

                        selected[record_id] = linked
                        added_by_relationship += 1

                    if scope_cap_reached:
                        break

                if scope_cap_reached:
                    break

        result = list(selected.values())

        return result, {
            "intent": intent,
            "exhaustive_requested": exhaustive,
            "seed_count": len(seeds),
            "expanded_count": len(result),
            "added_by_scope": added_by_scope,
            "added_by_relationship": added_by_relationship,
            "effect_ids": sorted(effect_ids),
            "process_ids": sorted(process_ids),
            "expansion_cap_reached": scope_cap_reached,
        }


# ============================================================
# Question-aware evidence filtering
# ============================================================

class EvidenceFilter:
    @staticmethod
    def apply(
        records: list[dict[str, Any]],
        question: str,
    ) -> list[dict[str, Any]]:

        intent = infer_intent(question)
        q = question.lower()

        filtered: list[dict[str, Any]] = []

        for record in records:
            metadata = get_metadata(record)

            if metadata.get("retrieval_eligible") is False:
                continue

            text = get_text(record)

            if not text:
                continue

            chunk_type = get_chunk_type(record)

            category = str(
                metadata.get("category")
                or metadata.get("category_name")
                or ""
            ).lower()

            # Risk questions: preserve complete risk records.
            if intent == "risk":
                if chunk_type == "worksheet_row":
                    if metadata.get("row") == 1:
                        continue

            # Cause/effect questions: exclude unrelated worksheet
            # and document-control records.
            elif intent == "cause_effect":
                if chunk_type in (
                    "worksheet_row",
                    "document_control",
                ):
                    continue

            # Process questions: exclude document-control header/footer
            # content unless the question explicitly asks for it.
            elif intent == "process":
                asks_document_control = any(
                    term in q
                    for term in (
                        "document control",
                        "revision",
                        "document number",
                        "approval",
                        "effective date",
                    )
                )

                if (
                    "document control" in category
                    and not asks_document_control
                ):
                    continue

            filtered.append(record)

        return filtered


# ============================================================
# Compact evidence representation
# ============================================================

def compact_record(
    record: dict[str, Any],
) -> dict[str, Any]:

    metadata = get_metadata(record)

    return {
        "chunk_id": get_record_id(record) or None,

        "source_chunk_id": (
            record.get("source_chunk_id")
            or metadata.get("source_chunk_id")
        ),

        "chunk_type": metadata.get("chunk_type"),

        "text": get_text(record),

        "cause_id": get_value(record, "cause_id"),
        "category_id": get_value(record, "category_id"),
        "effect_id": get_value(record, "effect_id"),
        "process_id": get_value(record, "process_id"),
        "record_id": get_value(record, "record_id"),

        "category": (
            metadata.get("category")
            or metadata.get("category_name")
        ),

        "effect": (
            metadata.get("effect")
            or metadata.get("effect_name")
            or metadata.get("main_effect")
        ),

        "process": (
            metadata.get("process")
            or metadata.get("process_name")
        ),

        "confidence": metadata.get("confidence"),

        "warnings": metadata.get("warnings") or [],

        "relationships": get_relationships(record),

        "source": {
            "locator": (
                metadata.get("locator")
                or metadata.get("page")
                or metadata.get("sheet")
                or metadata.get("cell")
            ),
            "page": metadata.get("page"),
            "sheet": metadata.get("sheet"),
            "cell": metadata.get("cell"),
        },

        "image_refs": (
            metadata.get("image_refs")
            or metadata.get("image_assets")
            or metadata.get("images")
            or []
        ),
    }


# ============================================================
# Hierarchical context assembly
# ============================================================

class ContextAssembler:

    @staticmethod
    def assemble(
        records: list[dict[str, Any]],
        question: str,
        expansion_info: dict[str, Any],
        duplicate_count: int,
    ) -> dict[str, Any]:

        documents: dict[str, dict[str, Any]] = {}

        for record in records:
            metadata = get_metadata(record)

            doc_key = str(
                metadata.get("doc_key") or "unknown"
            )

            document = documents.setdefault(
                doc_key,
                {
                    "doc_key": doc_key,
                    "effects": {},
                    "processes": {},
                    "risk_records": [],
                    "other_records": [],
                },
            )

            item = compact_record(record)
            chunk_type = str(
                item.get("chunk_type") or ""
            ).lower()

            # ------------------------------------------------
            # IMPORTANT: classify risk rows first.
            # ------------------------------------------------

            if chunk_type in (
                "risk_register_record",
                "worksheet_row",
            ):
                document["risk_records"].append(item)
                continue

            # ------------------------------------------------
            # Process records must be classified before
            # cause/effect records.
            #
            # Turtle process records may have cause_id values
            # and effect_id="process". Those fields do not
            # make them fishbone causes.
            # ------------------------------------------------

            is_process_record = (
                chunk_type in (
                    "process_section",
                    "work_instruction_row",
                )
                or bool(item["process_id"])
                or bool(item["process"])
            )

            if is_process_record:
                process_id = (
                    item["process_id"]
                    or item["process"]
                    or "unspecified_process"
                )

                process_id = str(process_id)

                process = document["processes"].setdefault(
                    process_id,
                    {
                        "process_id": process_id,
                        "process_name": item["process"],
                        "records": [],
                    },
                )

                process["records"].append(item)
                continue

            # ------------------------------------------------
            # Cause/effect hierarchy
            # ------------------------------------------------

            if item["cause_id"] or item["effect_id"]:
                effect_id = (
                    item["effect_id"]
                    or "unspecified_effect"
                )

                effect = document["effects"].setdefault(
                    effect_id,
                    {
                        "effect_id": effect_id,
                        "effect_name": item["effect"],
                        "categories": {},
                    },
                )

                category_id = (
                    item["category_id"]
                    or "uncategorized"
                )

                category = effect["categories"].setdefault(
                    category_id,
                    {
                        "category_id": category_id,
                        "category_name": (
                            item["category"] or "Uncategorized"
                        ),
                        "causes": [],
                    },
                )

                category["causes"].append(item)
                continue

            document["other_records"].append(item)

        # ----------------------------------------------------
        # Convert grouping dictionaries to JSON arrays
        # ----------------------------------------------------

        output_documents = []

        for document in documents.values():
            effects = []

            for effect in document["effects"].values():
                effect["categories"] = list(
                    effect["categories"].values()
                )

                effects.append(effect)

            processes = list(
                document["processes"].values()
            )

            output_documents.append(
                {
                    "doc_key": document["doc_key"],
                    "effects": effects,
                    "processes": processes,
                    "risk_records": document["risk_records"],
                    "other_records": document["other_records"],
                }
            )

        # ----------------------------------------------------
        # Build flat record list for validation
        # ----------------------------------------------------

        flat_records = []

        for document in output_documents:
            flat_records.extend(document["risk_records"])
            flat_records.extend(document["other_records"])

            for process in document["processes"]:
                flat_records.extend(process["records"])

            for effect in document["effects"]:
                for category in effect["categories"]:
                    flat_records.extend(category["causes"])

        ids = [
            item["chunk_id"]
            for item in flat_records
            if item.get("chunk_id")
        ]

        low_confidence = sum(
            1
            for item in flat_records
            if str(item.get("confidence") or "").lower()
            in ("low", "uncertain")
        )

        warnings_count = sum(
            len(item.get("warnings") or [])
            for item in flat_records
        )

        cap_reached = bool(
            expansion_info.get("expansion_cap_reached", False)
        )

        return {
            "query": {
                "text": question,
                "intent": infer_intent(question),
            },

            "documents": output_documents,

            "validation": {
                "record_count_after_deduplication": len(records),
                "duplicate_record_count": duplicate_count,
                "unique_chunk_ids": len(set(ids)),
                "low_confidence_count": low_confidence,
                "warnings_count": warnings_count,
                "exhaustive_requested": is_exhaustive_question(question),

                "expansion_cap_reached": cap_reached,

                # This indicates only that the configured expansion
                # cap was not reached. It does not prove that Qdrant
                # returned every record in the underlying collection.
                "complete": not cap_reached,
            },

            "expansion": expansion_info,
        }


# ============================================================
# Main context pipeline
# ============================================================

class ContextPipeline:

    def __init__(
        self,
        all_records: list[dict[str, Any]],
    ):
        self.expander = RelationshipExpander(all_records)

    def build(
        self,
        question: str,
        retrieved_chunks: list[dict[str, Any]],
    ) -> dict[str, Any]:

        expanded, expansion_info = self.expander.expand(
            seeds=retrieved_chunks,
            question=question,
        )

        filtered = EvidenceFilter.apply(
            expanded,
            question,
        )

        deduplicated, duplicate_count = deduplicate_records(
            filtered
        )

        return ContextAssembler.assemble(
            records=deduplicated,
            question=question,
            expansion_info=expansion_info,
            duplicate_count=duplicate_count,
        )
