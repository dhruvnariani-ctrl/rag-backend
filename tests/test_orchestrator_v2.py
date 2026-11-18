from types import SimpleNamespace
import sys
from pathlib import Path


sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

from ocr_relevance import OCRCandidate
from orchestrator_v2 import OCRSeedAugmentingRetriever, _filter_assembled_ocr


class FakeModel:
    def encode(self, text, **kwargs):
        return np.asarray([1.0, 0.0], dtype=np.float32)


class FakeRetriever:
    model = FakeModel()
    client = object()

    def embed_query(self, question):
        return np.asarray([1.0, 0.0], dtype=np.float32)

    def semantic_search(self, question, *args, **kwargs):
        return {
            "candidates": [
                {"chunk_id": "dense-1", "document": "doc", "score": 0.8}
            ],
            "reranked_candidates": [
                {"chunk_id": "dense-1", "document": "doc", "score": 0.9}
            ],
            "timings": {},
        }


class FakeGraph:
    def get(self, chunk_id, document):
        if (chunk_id, document) == ("source-7", "doc"):
            return {
                "id": chunk_id,
                "text": "Original source chunk",
                "metadata": {"page": 3},
                "relationships": [],
                "image_assets": [],
            }
        return None


def make_adapter():
    adapter = OCRSeedAugmentingRetriever(
        FakeRetriever(),
        FakeGraph(),
        image_client=object(),
        min_semantic_score=0.5,
    )
    adapter._ocr_candidates = [
        OCRCandidate(
            asset_id="image8",
            document="doc",
            chunk_ids=("source-7",),
            text="X axis forward movement",
        )
    ]
    return adapter


def test_ocr_seed_added_without_removing_dense_candidates():
    report = make_adapter().semantic_search("X axis forward")
    assert report["ocr_seed_count"] == 1
    assert report["candidates"][0]["chunk_id"] == "dense-1"
    assert [x["chunk_id"] for x in report["reranked_candidates"]] == [
        "dense-1", "source-7"
    ]


def test_ocr_seed_keeps_exact_document_and_chunk_identity():
    report = make_adapter().semantic_search("X axis forward")
    seed = report["reranked_candidates"][-1]
    assert seed["document"] == "doc"
    assert seed["chunk_id"] == "source-7"
    assert seed["source_chunk_id"] == "source-7"
    assert seed["ocr_asset_id"] == "image8"


def test_document_scope_filters_ocr_candidates():
    adapter = make_adapter()
    report = adapter.semantic_search("X axis forward", documents=["another-doc"])
    assert report["ocr_seed_count"] == 0


def test_missing_graph_source_is_not_added_as_seed():
    adapter = make_adapter()
    adapter._ocr_candidates = [
        OCRCandidate("image9", "doc", ("missing-id",), "X axis forward")
    ]
    report = adapter.semantic_search("X axis forward")
    assert report["ocr_seed_count"] == 0


def test_ocr_assembly_keeps_valid_references_and_drops_invalid_ones():
    valid_ocr = {
        "evidence_type": "image_ocr",
        "asset_id": "image8",
        "document": "doc",
        "ocr_text": "X axis forward movement",
        "ocr_score": 0.9,
        "ocr_semantic_score": 0.8,
    }
    assembled = SimpleNamespace(references={
        1: {"chunk_id": "source-7", "document": "doc"},
        2: {"evidence_type": "image_ocr", "document": "doc"},
        3: valid_ocr,
    })

    valid, report = _filter_assembled_ocr(assembled)

    assert list(valid) == [3]
    assert set(assembled.references) == {1, 3}
    assert report.reason == "passed_with_omissions"
