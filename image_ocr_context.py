from __future__ import annotations

import logging
from typing import Any

from qdrant_client import QdrantClient

from config import IMAGES_COLLECTION, SCROLL_PAGE_SIZE
from image_links import resolve_images_for_chunks

logger = logging.getLogger(__name__)


def _ocr_text(payload: dict[str, Any]) -> str:
    """Extract OCR text using the existing image payload schema."""

    image_ocr = payload.get("image_ocr")

    if isinstance(image_ocr, dict):
        text = image_ocr.get("full_text")

        if isinstance(text, str) and text.strip():
            return text.strip()

    text = payload.get("ocr_text")

    if isinstance(text, str):
        return text.strip()

    return ""


def _scroll_image_payloads(
    client: QdrantClient,
) -> list[dict[str, Any]]:
    """Read image payloads without loading image vectors."""

    payloads: list[dict[str, Any]] = []
    offset = None

    while True:
        points, offset = client.scroll(
            collection_name=IMAGES_COLLECTION,
            limit=SCROLL_PAGE_SIZE,
            offset=offset,
            with_payload=True,
            with_vectors=False,
        )

        payloads.extend(
            dict(point.payload or {})
            for point in points
        )

        if offset is None:
            break

    return payloads


def append_image_ocr_context(
    client: QdrantClient | None,
    evidence_chunks: list[dict[str, Any]],
    context_text: str,
    *,
    max_images: int = 12,
) -> str:
    """Append OCR from images linked to selected evidence.

    Does not modify original chunks or their citation references.
    This compatibility helper renders unnumbered context; use
    linked_image_ocr_evidence when OCR claims need independent citations.
    """

    images = linked_image_ocr_evidence(
        client,
        evidence_chunks,
        max_images=max_images,
    )
    sections: list[str] = []

    for image in images:
        refs = ", ".join(
            f"[{number}]" for number in image["ref_numbers"]
        ) or "unreferenced evidence"
        linked_chunks = ", ".join(image["chunk_ids"]) or "unknown"

        association = (
            "structural association verified; "
            "semantic role not necessarily verified"
            if image["association"] == "verified"
            else "source-row association only"
        )

        sections.append(
            "\n".join([
                f"[IMAGE OCR — ASSOCIATED WITH {refs}]",
                f"Image: {image['asset_id']}",
                f"Linked chunks: {linked_chunks}",
                f"Association: {association}",
                "OCR text:",
                image["ocr_text"],
            ])
        )

    if not sections:
        return context_text

    return context_text.rstrip() + "\n\n" + "\n\n".join(sections)


def linked_image_ocr_evidence(
    client: QdrantClient | None,
    evidence_chunks: list[dict[str, Any]],
    *,
    max_images: int = 12,
) -> list[dict[str, Any]]:
    """Return OCR text and exact chunk links for images attached to evidence."""
    if client is None or not evidence_chunks:
        return []

    try:
        resolved_images = resolve_images_for_chunks(
            client,
            evidence_chunks,
            max_images=max_images,
        )
        if not resolved_images:
            return []

        payload_by_asset_id = {
            str(payload.get("asset_id") or "").strip(): payload
            for payload in _scroll_image_payloads(client)
            if str(payload.get("asset_id") or "").strip()
        }

        result = []
        for image in resolved_images:
            asset_id = str(image.get("asset_id") or "").strip()
            payload = payload_by_asset_id.get(asset_id)
            ocr = _ocr_text(payload) if payload else ""
            if not asset_id or not ocr:
                continue

            result.append({
                "asset_id": asset_id,
                "document": image.get("document"),
                "ocr_text": ocr,
                "chunk_ids": [
                    str(chunk_id)
                    for chunk_id in image.get("chunk_ids") or []
                    if str(chunk_id).strip()
                ],
                "ref_numbers": [
                    str(number)
                    for number in image.get("ref_numbers") or []
                    if str(number).strip()
                ],
                "association": image.get("association") or "source_row_only",
            })
        return result
    except Exception:
        logger.exception("Could not load OCR for linked images")
        return []
