
"""Load OCR candidates from existing Qdrant image assets.

This module performs payload-only collection reads:
- no image vector search
- no collection writes
- no embedding generation
- no inference of missing chunk associations
"""

from __future__ import annotations

from typing import Any, Optional

from ocr_relevance import OCRCandidate


def _first_nonempty(*values: Any) -> Any:
    for value in values:
        if value is not None and value != "" and value != []:
            return value
    return None


def _as_ids(value: Any) -> tuple[str, ...]:
    """Convert stored chunk associations to exact string IDs."""
    if isinstance(value, str):
        value = [value]

    if not isinstance(value, (list, tuple, set)):
        return ()

    result: list[str] = []
    seen: set[str] = set()

    for item in value:
        if not isinstance(item, str):
            continue

        item = item.strip()
        if item and item not in seen:
            seen.add(item)
            result.append(item)

    return tuple(result)


def _extract_candidate(
    payload: dict[str, Any],
    requested_document: Optional[str] = None,
) -> Optional[OCRCandidate]:
    """Extract one candidate from an image point payload."""

    document = _first_nonempty(
        payload.get("doc_key"),
        payload.get("document"),
    )

    if not isinstance(document, str):
        return None

    document = document.strip()

    if not document:
        return None

    if requested_document and document.lower() != requested_document.lower():
        return None

    # Prefer canonical linked IDs. Original IDs are only a fallback.
    chunk_ids = _as_ids(
        _first_nonempty(
            payload.get("linked_chunk_ids"),
            payload.get("original_linked_chunk_ids"),
        )
    )

    # Standalone OCR is valid evidence; empty chunk_ids means no graph link.

    image_ocr = payload.get("image_ocr")
    if not isinstance(image_ocr, dict):
        image_ocr = {}

    # OCR may be duplicated across payload fields with different completeness.
    # Choose the longest non-empty representation so truncated full_text does
    # not hide additional recognized content in ocr_text.
    ocr_variants = [
        value.strip()
        for value in (
            image_ocr.get("full_text"),
            payload.get("ocr_text"),
            payload.get("full_text"),
        )
        if isinstance(value, str) and value.strip()
    ]
    ocr_text = max(ocr_variants, key=len) if ocr_variants else None

    if not isinstance(ocr_text, str) or not ocr_text.strip():
        return None

    asset_id = _first_nonempty(
        payload.get("asset_id"),
        payload.get("image_id"),
    )

    if not isinstance(asset_id, str) or not asset_id.strip():
        return None

    return OCRCandidate(
        asset_id=asset_id.strip(),
        document=document,
        chunk_ids=chunk_ids,
        text=ocr_text.strip(),
    )


def load_ocr_candidates(
    client: Any,
    collection_name: str,
    document: Optional[str] = None,
    page_size: int = 256,
) -> list[OCRCandidate]:
    """Read OCR-bearing image payloads from an existing Qdrant collection."""

    if page_size < 1:
        raise ValueError("page_size must be positive")

    candidates: list[OCRCandidate] = []
    seen_assets: set[tuple[str, str]] = set()
    offset = None

    while True:
        points, next_offset = client.scroll(
            collection_name=collection_name,
            limit=page_size,
            offset=offset,
            with_payload=True,
            with_vectors=False,
        )

        for point in points:
            payload = getattr(point, "payload", None)

            if not isinstance(payload, dict):
                continue

            candidate = _extract_candidate(
                payload,
                requested_document=document,
            )

            if candidate is None:
                continue

            key = (candidate.document, candidate.asset_id)

            if key in seen_assets:
                continue

            seen_assets.add(key)
            candidates.append(candidate)

        if next_offset is None:
            break

        offset = next_offset

    return candidates
