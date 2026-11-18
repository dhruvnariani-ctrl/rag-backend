
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from ocr_relevance import OCRCandidate, SemanticOCRMatcher


# Deterministic stand-in for the real E5 model.
# Tests matching logic, not actual embedding quality.
def fake_embed(text):
    text = text.lower()

    # Query intent and OCR movement labels represent the same concept.
    if (
        "directions" in text
        or "move" in text
        or "fwd" in text
        or "forward" in text
        or "rev" in text
        or "reverse" in text
        or "axis" in text
    ):
        return [1.0, 0.0, 0.0]

    if "temperature" in text:
        return [0.0, 1.0, 0.0]

    return [0.0, 0.0, 1.0]


def test_semantic_match_without_keyword_overlap():
    matcher = SemanticOCRMatcher(
        embed_query=fake_embed,
        embed_document=fake_embed,
        min_semantic_score=0.65,
    )

    candidates = [
        OCRCandidate(
            asset_id="image8",
            document="peel",
            chunk_ids=("peel:page_01_rel_015",),
            text="X-AXIS FWD XAXIS REV Z-AXIS UP Z-AXIS DN",
        )
    ]

    matches = matcher.match("directions", candidates)

    assert len(matches) == 1
    assert matches[0].asset_id == "image8"
    assert matches[0].semantic_score > 0.65


def test_unrelated_semantic_candidate_is_rejected():
    matcher = SemanticOCRMatcher(
        embed_query=fake_embed,
        embed_document=fake_embed,
        min_semantic_score=0.65,
    )

    candidates = [
        OCRCandidate(
            asset_id="image_temp",
            document="peel",
            chunk_ids=("peel:page_02_rel_010",),
            text="Temperature settings",
        )
    ]

    assert matcher.match("directions", candidates) == []


def test_exact_source_chunk_is_returned_as_seed():
    matcher = SemanticOCRMatcher(
        embed_query=fake_embed,
        embed_document=fake_embed,
        min_semantic_score=0.65,
    )

    matches = matcher.match(
        "directions",
        [
            OCRCandidate(
                asset_id="image8",
                document="peel",
                chunk_ids=("peel:page_01_rel_015",),
                text="X-AXIS FWD XAXIS REV Z-AXIS UP Z-AXIS DN",
            )
        ],
    )

    assert matcher.retrieval_seeds(matches) == [
        ("peel", "peel:page_01_rel_015")
    ]


def test_ocr_embeddings_are_cached():
    calls = {"count": 0}

    def embed_document(text):
        calls["count"] += 1
        return fake_embed(text)

    matcher = SemanticOCRMatcher(
        embed_query=fake_embed,
        embed_document=embed_document,
    )

    candidate = OCRCandidate(
        asset_id="image8",
        document="peel",
        chunk_ids=("peel:page_01_rel_015",),
        text="X-AXIS FWD XAXIS REV",
    )

    matcher.match("directions", [candidate])
    matcher.match("directions", [candidate])

    assert calls["count"] == 1
