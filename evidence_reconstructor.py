"""Deduplicate exact chunk IDs while preserving distinct source records and IDs."""

from __future__ import annotations

from typing import Any


def reconstruct_evidence(
    chunks: list[dict[str, Any]],
    intent: str,
) -> list[dict[str, Any]]:
    by_id: dict[str, dict[str, Any]] = {}

    for chunk in chunks:
        chunk_id = str(
            chunk.get("chunk_id")
            or chunk.get("id")
            or ""
        )

        if not chunk_id:
            continue

        existing = by_id.get(chunk_id)

        if (
            existing is None
            or float(chunk.get("score", 0) or 0)
            > float(existing.get("score", 0) or 0)
        ):
            by_id[chunk_id] = chunk

    result = list(by_id.values())

    # Keep risk rows intact and order by their original row where available.
    if intent == "risk":
        result.sort(
            key=lambda chunk: (
                str(chunk.get("metadata", {}).get("row", "")),
                chunk.get("chunk_id", ""),
            )
        )

    # Group lamination causes by effect, category and cause ID.
    elif intent == "cause":
        result.sort(
            key=lambda chunk: (
                str(chunk.get("metadata", {}).get("effect_id", "")),
                str(
                    chunk.get("metadata", {}).get("category")
                    or chunk.get("metadata", {}).get("category_name")
                    or ""
                ),
                str(chunk.get("metadata", {}).get("cause_id", "")),
            )
        )

    return result
