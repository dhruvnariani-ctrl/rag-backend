
from types import SimpleNamespace

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from image_ocr_candidate import (
    _extract_candidate,
    load_ocr_candidates,
)


def test_extract_candidate_preserves_exact_source_chunk():
    candidate = _extract_candidate(
        {
            "asset_id": "image8",
            "doc_key": "peel",
            "linked_chunk_ids": ["peel:page_01_rel_015"],
            "image_ocr": {
                "full_text": "X-AXIS FWD XAXIS REV Z-AXIS UP Z-AXIS DN"
            },
        }
    )

    assert candidate is not None
    assert candidate.asset_id == "image8"
    assert candidate.document == "peel"
    assert candidate.chunk_ids == ("peel:page_01_rel_015",)
    assert "X-AXIS FWD" in candidate.text


def test_original_chunk_ids_are_fallback_only():
    candidate = _extract_candidate(
        {
            "image_id": "image8",
            "doc_key": "peel",
            "original_linked_chunk_ids": ["peel:page_01_rel_015"],
            "ocr_text": "X-AXIS FWD",
        }
    )

    assert candidate is not None
    assert candidate.chunk_ids == ("peel:page_01_rel_015",)


def test_missing_chunk_association_is_accepted_as_ocr_evidence():
    candidate = _extract_candidate(
        {
            "asset_id": "image8",
            "doc_key": "peel",
            "image_ocr": {"full_text": "X-AXIS FWD"},
        }
    )

    assert candidate is not None
    assert candidate.asset_id == "image8"
    assert candidate.document == "peel"
    assert candidate.chunk_ids == ()
    assert candidate.text == "X-AXIS FWD"

def test_missing_ocr_text_is_rejected():
    assert _extract_candidate(
        {
            "asset_id": "image8",
            "doc_key": "peel",
            "linked_chunk_ids": ["peel:page_01_rel_015"],
        }
    ) is None


def test_document_filter():
    payload = {
        "asset_id": "image8",
        "doc_key": "peel",
        "linked_chunk_ids": ["peel:page_01_rel_015"],
        "image_ocr": {"full_text": "X-AXIS FWD"},
    }

    assert _extract_candidate(payload, "turtle") is None
    assert _extract_candidate(payload, "peel") is not None


def test_load_candidates_scrolls_and_deduplicates():
    point = SimpleNamespace(
        payload={
            "asset_id": "image8",
            "doc_key": "peel",
            "linked_chunk_ids": ["peel:page_01_rel_015"],
            "image_ocr": {"full_text": "X-AXIS FWD"},
        }
    )

    class FakeClient:
        calls = 0

        def scroll(self, **kwargs):
            self.calls += 1
            if self.calls == 1:
                return [point, point], "next"
            return [point], None

    client = FakeClient()

    candidates = load_ocr_candidates(
        client,
        collection_name="rag_images_clip_v1",
        document="peel",
        page_size=2,
    )

    assert len(candidates) == 1
    assert candidates[0].asset_id == "image8"
    assert candidates[0].chunk_ids == ("peel:page_01_rel_015",)
    assert client.calls == 2
