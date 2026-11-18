
"""Resolve images attached to cited chunks using existing Qdrant links.

No CLIP search. No image embeddings. No filesystem access.
Image bytes are served separately by FastAPI.
"""

from __future__ import annotations

import os
from collections import defaultdict
from typing import Any

IMAGE_URL_BASE = os.getenv(
    "IMAGE_URL_BASE",
    "http://127.0.0.1:8000",
).rstrip("/")

from qdrant_client import QdrantClient

from config import (
    DOCUMENT_ID_FIELD,
    IMAGE_LINK_FIELDS,
    IMAGES_COLLECTION,
    SCROLL_PAGE_SIZE,
)
from schema_discovery import document_of, record_id


EXCLUDED_STATUSES = {
    "excluded_from_retrieval_header_logo",
    "excluded_from_retrieval_transparent_placeholder",
}

EXCLUDED_ROLES = {
    "header logo",
    "transparent placeholder",
}


# ------------------------------------------------------------
# NORMALIZATION
# ------------------------------------------------------------

def normalize_asset_id(value: Any) -> str | None:
    """Normalize chunk-side asset IDs to image collection asset IDs."""

    if value is None:
        return None

    value = str(value).strip()

    if not value:
        return None

    if ":asset:" in value:
        return value.rsplit(":asset:", 1)[-1]

    return value


def _chunk_document(chunk: dict[str, Any]) -> str | None:
    """Resolve a chunk's document identity with schema fallbacks."""

    value = document_of(chunk, DOCUMENT_ID_FIELD)

    if value is None:
        value = chunk.get("doc_key")

    if value is None:
        value = (chunk.get("metadata") or {}).get(
            DOCUMENT_ID_FIELD
        )

    if value is None:
        return None

    return str(value).strip() or None


def _chunk_id(chunk: dict[str, Any]) -> str | None:
    """Resolve a chunk ID with schema fallbacks."""

    value = record_id(chunk)

    if value is None:
        value = chunk.get("chunk_id")

    if value is None:
        value = chunk.get("id")

    if value is None:
        return None

    return str(value).strip() or None


# ------------------------------------------------------------
# CHUNK IMAGE LINKS
# ------------------------------------------------------------

def _image_links(payload: dict[str, Any]) -> list[dict[str, Any]]:
    """Read configured image-link fields from payload or metadata."""

    metadata = payload.get("metadata") or {}

    for field in IMAGE_LINK_FIELDS:
        value = payload.get(field)

        if not value and isinstance(metadata, dict):
            value = metadata.get(field)

        if not value:
            continue

        if isinstance(value, dict):
            value = [value]

        if not isinstance(value, list):
            continue

        return [
            item if isinstance(item, dict) else {"asset_id": item}
            for item in value
        ]

    # Explicit fallback for the standard image_assets field.
    value = payload.get("image_assets")

    if not value and isinstance(metadata, dict):
        value = metadata.get("image_assets")

    if isinstance(value, dict):
        value = [value]

    if isinstance(value, list):
        return [
            item if isinstance(item, dict) else {"asset_id": item}
            for item in value
        ]

    return []


# ------------------------------------------------------------
# QDRANT IMAGE COLLECTION
# ------------------------------------------------------------

def _scroll_images(
    client: QdrantClient,
) -> list[dict[str, Any]]:
    """Read image payloads without loading vectors."""

    result: list[dict[str, Any]] = []
    offset = None

    while True:
        points, offset = client.scroll(
            collection_name=IMAGES_COLLECTION,
            limit=SCROLL_PAGE_SIZE,
            offset=offset,
            with_payload=True,
            with_vectors=False,
        )

        result.extend(
            dict(point.payload or {})
            for point in points
        )

        if offset is None:
            break

    return result


def _index_images(
    image_payloads: list[dict[str, Any]],
) -> dict[str, list[dict[str, Any]]]:
    """Index images by asset_id and image_id without duplicate entries."""

    index: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for payload in image_payloads:
        keys = {
            normalize_asset_id(payload.get("asset_id")),
            normalize_asset_id(payload.get("image_id")),
        }

        for key in keys:
            if key:
                index[key].append(payload)

    return index


# ------------------------------------------------------------
# IMAGE VALIDATION
# ------------------------------------------------------------

def _usable_image(payload: dict[str, Any]) -> bool:
    """Exclude explicitly unusable image assets.

    Do not require base64 bytes here. This function resolves metadata
    and relationships; the FastAPI image endpoint validates image bytes.
    """

    status = str(payload.get("link_status") or "").lower()
    role = str(payload.get("asset_role") or "").lower()

    if status in EXCLUDED_STATUSES:
        return False

    if status.startswith("excluded_from_retrieval"):
        return False

    if any(excluded in role for excluded in EXCLUDED_ROLES):
        return False

    if payload.get("is_tiny_or_placeholder_candidate") is True:
        return False

    return True


def _image_document(payload: dict[str, Any]) -> str | None:
    """Resolve image document identity."""

    value = (
        payload.get("collection")
        or payload.get("document")
        or payload.get("doc_key")
    )

    if value is None:
        return None

    return str(value).strip() or None


# ------------------------------------------------------------
# IMAGE RESOLUTION
# ------------------------------------------------------------

def resolve_images_for_chunks(
    client: QdrantClient | None,
    cited_chunks: list[dict[str, Any]],
    *,
    max_images: int = 12,
) -> list[dict[str, Any]]:
    """Resolve images linked to chunks actually cited in an answer.

    Returns image metadata and image URLs, never image bytes.

    Deduplicates by asset_id, enforces document matching, preserves
    first-citation order, and retains association verification details.
    """

    if max_images < 1 or not cited_chunks:
        return []

    image_payloads = _scroll_images(client)
    image_index = _index_images(image_payloads)

    resolved: dict[str, dict[str, Any]] = {}

    for chunk in cited_chunks:
        document = _chunk_document(chunk)
        chunk_id = _chunk_id(chunk)

        if not document:
            continue

        ref_number = (
            chunk.get("ref_number")
            or chunk.get("reference_number")
        )

        for link in _image_links(chunk):
            raw_asset_id = (
                link.get("asset_id")
                or link.get("image_id")
            )

            asset_id = normalize_asset_id(raw_asset_id)

            if not asset_id:
                continue

            candidates = image_index.get(asset_id, [])

            # Reject ambiguous asset identifiers.
            if len(candidates) != 1:
                continue

            image = candidates[0]

            # Exact document isolation.
            if _image_document(image) != document:
                continue

            if not _usable_image(image):
                continue

            canonical_id = str(
                image.get("asset_id") or asset_id
            )

            if canonical_id not in resolved:
                association_verified = (
                    link.get("structural_anchor_verified")
                    is True
                )

                semantic_verified = (
                    link.get("semantic_role_verified") is True
                    and image.get(
                        "semantic_relationship_verified"
                    ) is True
                )

                resolved[canonical_id] = {
                    "asset_id": canonical_id,
                    "image_id": image.get("asset_id"),
                    "url": f"{IMAGE_URL_BASE}/images/{canonical_id}",
                    "document": document,
                    "ref_numbers": [],
                    "caption": image.get("asset_role"),
                    "association": (
                        "verified"
                        if association_verified
                        else "source_row_only"
                    ),
                    "semantic_relevance_verified": semantic_verified,
                    "width": image.get("width_px"),
                    "height": image.get("height_px"),
                    "mime": image.get("mime") or "image/png",
                }

            entry = resolved[canonical_id]

            # Preserve citation order and deduplicate reference numbers.
            if ref_number is not None:
                number = str(ref_number)

                if number not in entry["ref_numbers"]:
                    entry["ref_numbers"].append(number)

            # Preserve the original linked asset IDs.
            entry.setdefault("source_asset_ids", [])

            if raw_asset_id not in entry["source_asset_ids"]:
                entry["source_asset_ids"].append(raw_asset_id)

            # Preserve linked chunk IDs.
            entry.setdefault("chunk_ids", [])

            if chunk_id and chunk_id not in entry["chunk_ids"]:
                entry["chunk_ids"].append(chunk_id)

    return list(resolved.values())[:max_images]
