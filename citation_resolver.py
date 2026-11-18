
"""Temporary citation-key assignment and server-side resolution."""

from __future__ import annotations

import copy
import re
from typing import Any

CITATION_PATTERN = re.compile(r"\[(\d+)\]")


def prepare_citation_context(
    context: dict[str, Any],
) -> tuple[dict[str, Any], dict[int, dict[str, Any]]]:
    """Copy context and attach temporary citation keys to evidence records."""
    prepared = copy.deepcopy(context)
    key_map: dict[int, dict[str, Any]] = {}
    next_key = 1

    def visit(value: Any, doc_key: str | None = None) -> None:
        nonlocal next_key

        if isinstance(value, dict):
            current_doc = value.get("doc_key") or doc_key
            chunk_id = value.get("chunk_id")

            if chunk_id:
                key = next_key
                next_key += 1
                value["citation_key"] = key

                key_map[key] = {
                    "number": key,
                    "chunk_id": str(chunk_id),
                    "doc_key": current_doc,
                    "chunk_type": value.get("chunk_type"),
                    "source": copy.deepcopy(value.get("source") or {}),
                    "image_refs": copy.deepcopy(
                        value.get("image_refs") or []
                    ),
                    "text": value.get("text", ""),
                }

            for child in value.values():
                visit(child, current_doc)

        elif isinstance(value, list):
            for child in value:
                visit(child, doc_key)

    visit(prepared)
    return prepared, key_map


def resolve_citations(
    answer: str,
    key_map: dict[int, dict[str, Any]],
) -> dict[str, Any]:
    """Resolve only citation keys that exist in the supplied context."""
    found = sorted(
        {int(value) for value in CITATION_PATTERN.findall(answer)}
    )

    valid_keys = [key for key in found if key in key_map]
    invalid_keys = [key for key in found if key not in key_map]

    references = [
        copy.deepcopy(key_map[key])
        for key in valid_keys
    ]

    chunk_ids = list(
        dict.fromkeys(ref["chunk_id"] for ref in references)
    )

    return {
        "citation_keys": valid_keys,
        "citations": chunk_ids,
        "references": references,
        "invalid_citation_keys": invalid_keys,
    }
