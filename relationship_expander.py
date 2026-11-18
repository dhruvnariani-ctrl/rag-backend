"""Read-only expansion of parent/child evidence from existing Qdrant payloads."""

from __future__ import annotations

from typing import Any


def _meta(payload: dict[str, Any]) -> dict[str, Any]:
    metadata = dict(payload.get("metadata") or {})

    keys = (
        "doc_key",
        "chunk_type",
        "cause_id",
        "category_id",
        "effect_id",
        "process_id",
        "category",
        "relationships",
        "source_chunk_id",
        "source_record_ids",
        "source_cell_refs",
        "warnings",
        "image_assets",
        "retrieval_eligible",
    )

    for key in keys:
        if key in payload:
            metadata.setdefault(key, payload[key])

    return metadata


def _text(payload: dict[str, Any]) -> str:
    for key in (
        "text",
        "chunk_text",
        "content",
        "page_content",
        "embedding_text",
    ):
        value = payload.get(key)

        if isinstance(value, str) and value.strip():
            return value.strip()

    return ""


class RelationshipExpander:
    def __init__(self, client, collection: str):
        self.client = client
        self.collection = collection

    def _scroll_all(self) -> list[Any]:
        """Read all collection payloads using paginated, read-only scrolling."""
        output = []
        offset = None

        while True:
            points, offset = self.client.scroll(
                collection_name=self.collection,
                limit=256,
                offset=offset,
                with_payload=True,
                with_vectors=False,
            )

            output.extend(points)

            if offset is None:
                break

        return output

    @staticmethod
    def _as_candidate(
        point: Any,
        score: float = 0.0,
        expanded: bool = True,
    ) -> dict[str, Any]:
        payload = point.payload or {}
        metadata = _meta(payload)

        return {
            "rank": 0,
            "score": score,
            "chunk_id": str(
                payload.get("id")
                or payload.get("chunk_id")
                or payload.get("source_chunk_id")
                or point.id
            ),
            "text": _text(payload),
            "metadata": {
                **metadata,
                "expansion_added": expanded,
            },
            "relationships": (
                payload.get("relationships")
                or metadata.get("relationships")
                or []
            ),
            "image_assets": (
                payload.get("image_assets")
                or metadata.get("image_assets")
                or []
            ),
            "warnings": (
                payload.get("warnings")
                or metadata.get("warnings")
                or []
            ),
        }

    def expand(
        self,
        question: str,
        candidates: list[dict[str, Any]],
        intent: str,
        enumerate_all: bool,
    ):
        # Avoid a collection scroll when the semantic results contain
        # no relationship or document-specific seed.
        seeds = [
            candidate
            for candidate in candidates
            if (
                candidate.get("metadata", {}).get("effect_id")
                or candidate.get("metadata", {}).get("process_id")
                or candidate.get("metadata", {}).get("doc_key") == "wager"
            )
        ]

        if not seeds:
            return candidates, {
                "expanded": False,
                "reason": (
                    "No relationship parent/record seed "
                    "in semantic candidates."
                ),
            }

        all_points = self._scroll_all()
        pool = []

        for point in all_points:
            payload = point.payload or {}
            metadata = _meta(payload)

            if metadata.get("retrieval_eligible", True) is False:
                continue

            pool.append((point, metadata))

        by_id = {
            candidate["chunk_id"]: candidate
            for candidate in candidates
        }

        added = 0
        modes = []

        # --------------------------------------------------
        # Lamination: expand all causes under the matched effect.
        # --------------------------------------------------
        if (
            intent == "cause"
            or any(
                candidate.get("metadata", {}).get("chunk_type")
                == "cause_effect_link"
                for candidate in seeds
            )
        ):
            effect_ids = {
                candidate["metadata"].get("effect_id")
                for candidate in seeds
                if candidate["metadata"].get("effect_id")
            }

            for point, metadata in pool:
                if (
                    metadata.get("doc_key") == "lamination"
                    and metadata.get("chunk_type") == "cause_effect_link"
                    and metadata.get("effect_id") in effect_ids
                ):
                    item = self._as_candidate(
                        point,
                        score=0.0,
                        expanded=True,
                    )

                    if item["chunk_id"] not in by_id:
                        by_id[item["chunk_id"]] = item
                        added += 1

            if effect_ids:
                modes.append("lamination_effect_children")

        # --------------------------------------------------
        # Turtle: expand records for the matching process.
        # --------------------------------------------------
        if (
            intent in ("process", "process_owner", "team")
            or any(
                candidate.get("metadata", {}).get("doc_key") == "turtle"
                for candidate in seeds
            )
        ):
            process_ids = {
                candidate["metadata"].get("process_id")
                or candidate["metadata"].get("effect_id")
                for candidate in seeds
                if candidate["metadata"].get("doc_key") == "turtle"
            }
            process_ids.discard(None)

            target_category = None

            if intent == "process_owner":
                target_category = "Process Owner"
            elif intent == "team":
                target_category = "TEAM"

            for point, metadata in pool:
                if metadata.get("doc_key") != "turtle":
                    continue

                process_id = (
                    metadata.get("process_id")
                    or metadata.get("effect_id")
                )

                if process_ids and process_id not in process_ids:
                    continue

                category = str(
                    metadata.get("category")
                    or metadata.get("category_name")
                    or ""
                )

                text_lower = _text(point.payload or {}).lower()

                if (
                    intent == "process"
                    and category.lower()
                    in ("document control", "document_control")
                ):
                    continue

                if target_category:
                    if (
                        target_category.lower() not in category.lower()
                        and target_category.lower() not in text_lower
                    ):
                        continue

                item = self._as_candidate(
                    point,
                    score=0.0,
                    expanded=True,
                )

                if item["chunk_id"] not in by_id:
                    by_id[item["chunk_id"]] = item
                    added += 1

            modes.append(
                "turtle_process_category"
                if target_category
                else "turtle_process_records"
            )

        # --------------------------------------------------
        # Wager: risk-register entries are atomic rows.
        # Never combine fields from separate rows.
        # --------------------------------------------------
        if (
            intent == "risk"
            and any(
                candidate.get("metadata", {}).get("doc_key") == "wager"
                for candidate in seeds
            )
        ):
            if enumerate_all:
                for point, metadata in pool:
                    if (
                        metadata.get("doc_key") == "wager"
                        and metadata.get("chunk_type")
                        == "risk_register_record"
                    ):
                        item = self._as_candidate(
                            point,
                            score=0.0,
                            expanded=True,
                        )

                        if item["chunk_id"] not in by_id:
                            by_id[item["chunk_id"]] = item
                            added += 1

            modes.append("wager_atomic_risk_rows")

        return list(by_id.values()), {
            "expanded": added > 0,
            "added_records": added,
            "modes": modes,
            "scroll_read_only": True,
        }
