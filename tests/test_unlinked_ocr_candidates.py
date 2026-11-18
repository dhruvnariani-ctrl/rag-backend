
from types import SimpleNamespace

import numpy as np
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from image_ocr_candidate import _extract_candidate
from ocr_relevance import OCRCandidate, SemanticOCRMatcher


def test_unlinked_ocr_asset_is_loaded_as_candidate():
    candidate = _extract_candidate({
        "doc_key": "peel",
        "asset_id": "image1",
        "linked_chunk_ids": [],
        "image_ocr": {"full_text": "Warning Symbols Danger of Electric Shock"},
        "retrieval_eligible": False,
        "structural_anchor_verified": False,
    })

    assert candidate is not None
    assert candidate.asset_id == "image1"
    assert candidate.document == "peel"
    assert candidate.chunk_ids == ()
    assert "Warning Symbols" in candidate.text


def test_original_exact_chunk_links_are_preserved():
    candidate = _extract_candidate({
        "doc_key": "peel",
        "asset_id": "image8",
        "linked_chunk_ids": ["peel:page_01_rel_015"],
        "image_ocr": {"full_text": "X axis forward"},
    })

    assert candidate.chunk_ids == ("peel:page_01_rel_015",)


def test_missing_ocr_text_still_excluded():
    assert _extract_candidate({
        "doc_key": "peel",
        "asset_id": "image2",
        "linked_chunk_ids": [],
    }) is None


def test_semantic_match_accepts_unlinked_image_evidence():
    matcher = SemanticOCRMatcher(
        embed_query=lambda _: np.array([1.0, 0.0]),
        embed_document=lambda _: np.array([1.0, 0.0]),
        min_semantic_score=0.65,
    )
    candidate = OCRCandidate(
        asset_id="image1",
        document="peel",
        chunk_ids=(),
        text="Warning Symbols Danger of Electric Shock",
    )

    matches = matcher.match("What do warning symbols mean?", [candidate])

    assert len(matches) == 1
    assert matches[0].asset_id == "image1"
    assert matches[0].chunk_ids == ()
    assert matches[0].semantic_score == 1.0
    assert matcher.retrieval_seeds(matches) == []
