from copy import deepcopy

from retriever import Retriever
import image_ocr_context
from image_ocr_context import append_image_ocr_context, linked_image_ocr_evidence


def test_linked_image_ocr_evidence_retains_citation_and_source_links(monkeypatch):
    monkeypatch.setattr(
        image_ocr_context,
        "resolve_images_for_chunks",
        lambda client, chunks, max_images: [{
            "asset_id": "image-1",
            "document": "doc",
            "chunk_ids": ["chunk-1"],
            "ref_numbers": ["7"],
            "association": "verified",
        }],
    )
    monkeypatch.setattr(
        image_ocr_context,
        "_scroll_image_payloads",
        lambda client: [{
            "asset_id": "image-1",
            "image_ocr": {"full_text": "The scale is 100 mm."},
        }],
    )

    evidence = linked_image_ocr_evidence(
        object(),
        [{"ref_number": 7}],
    )

    assert evidence == [{
        "asset_id": "image-1",
        "document": "doc",
        "ocr_text": "The scale is 100 mm.",
        "chunk_ids": ["chunk-1"],
        "ref_numbers": ["7"],
        "association": "verified",
    }]


def main():
    retriever = Retriever()

    try:
        client = retriever.client

        # Synthetic evidence using the exact known image8 relationship.
        chunk = {
            "id": "peel:page_01_rel_015",
            "chunk_id": "peel:page_01_rel_015",
            "doc_key": "peel",
            "document": "peel",
            "image_assets": [
                {
                    "asset_id": "image8",
                    "structural_anchor_verified": True,
                }
            ],
        }

        original_chunk = deepcopy(chunk)
        original_context = "Original evidence text [15]."

        enriched = append_image_ocr_context(
            client,
            [chunk],
            original_context,
        )

        assert enriched.startswith(original_context), (
            "Original context was not preserved."
        )

        assert enriched != original_context, (
            "No OCR was appended. Check image8 payload/link."
        )

        assert "IMAGE OCR" in enriched
        assert "image8" in enriched
        assert "X-AXIS" in enriched.upper(), (
            "Expected image8 OCR text was not found."
        )

        assert chunk == original_chunk, (
            "Original evidence chunk was mutated."
        )

        # No image-linked evidence must preserve context exactly.
        unchanged = append_image_ocr_context(
            client,
            [{"id": "peel:test_no_image", "doc_key": "peel"}],
            original_context,
        )

        assert unchanged == original_context, (
            "Context changed despite having no linked image."
        )

        # Missing client must be safe.
        unchanged_no_client = append_image_ocr_context(
            None,
            [chunk],
            original_context,
        )

        assert unchanged_no_client == original_context

        print("PASS: image8 OCR appended")
        print("PASS: original context preserved")
        print("PASS: original chunk unchanged")
        print("PASS: no-image evidence unchanged")
        print("PASS: missing client handled")

        print("\n--- OCR CONTEXT PREVIEW ---")
        print(enriched[-1200:])

    finally:
        retriever.client.close()


if __name__ == "__main__":
    main()
