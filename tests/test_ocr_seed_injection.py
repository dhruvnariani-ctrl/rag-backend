"""OCR-matched source chunks must reach graph expansion.

Before this change the adapter appended OCR seeds to reranked_candidates
only. Document scoring ignores them and graph.expand reads
report["candidates"], so an answer that exists only in an image never
reached the evidence. Stubs and synthetic records only.
"""

import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from orchestrator_v2 import (  # noqa: E402
    OCRSeedAugmentingRetriever,
    grounded_terms,
    inject_ocr_seeds,
)
from relationship_graph import RelationshipGraph  # noqa: E402

OCR_TEXT = "X-AXIS FWD XAXIS REV Z-AXIS UP Z-AXIS DN"
QUESTION = "What are the axis labels on the testing machine?"


def _dense(n=10, document="peel"):
    return [
        {"rank": i + 1, "score": 0.9 - i * 0.01, "chunk_id": f"{document}:p{i}",
         "document": document, "text": f"dense chunk {i}"}
        for i in range(n)
    ]


def _seed(chunk_id="peel:c_img", text=OCR_TEXT):
    return {"rank": 0, "score": 0.8, "chunk_id": chunk_id, "document": "peel",
            "ocr_seed": True, "ocr_asset_id": "img8", "ocr_text": text}


# ---------------- pure injection ----------------

def test_grounding_uses_content_words_and_plurals():
    assert grounded_terms(QUESTION, OCR_TEXT) == ["axis"]
    assert grounded_terms("What is the colour of the sky?", OCR_TEXT) == []
    assert grounded_terms("", OCR_TEXT) == []
    assert grounded_terms("Which axes are shown?", "Z-AXIS UP, Y-AXIS") == []
    assert grounded_terms("List the labels", "label label") == ["labels"]


def test_grounded_seed_is_placed_after_the_dense_top_results():
    merged, info = inject_ocr_seeds(_dense(), [_seed()], QUESTION)

    assert [c["chunk_id"] for c in merged[:4]] == [
        "peel:p0", "peel:p1", "peel:c_img", "peel:p2",
    ]
    assert info["injected"] == ["peel:c_img"]
    assert merged[2]["ocr_grounded_terms"] == ["axis"]


def test_dense_candidates_are_not_modified():
    dense = _dense()
    before = [dict(c) for c in dense]

    merged, _ = inject_ocr_seeds(dense, [_seed()], QUESTION)

    assert dense == before
    assert all(c in merged for c in before)


def test_ungrounded_seed_is_not_injected():
    merged, info = inject_ocr_seeds(
        _dense(), [_seed(text="Cemented joint Release sheet")], QUESTION
    )

    assert info["injected"] == []
    assert info["skipped"][0]["why"] == "not_grounded"
    assert [c["chunk_id"] for c in merged] == [c["chunk_id"] for c in _dense()]


def test_seed_already_inside_the_window_is_skipped():
    merged, info = inject_ocr_seeds(
        _dense(), [_seed(chunk_id="peel:p3")], QUESTION
    )

    assert info["injected"] == []
    assert info["skipped"][0]["why"] == "already_seeded"
    assert len(merged) == 10


def test_seed_deeper_in_the_dense_list_is_promoted_not_duplicated():
    merged, info = inject_ocr_seeds(
        _dense(), [_seed(chunk_id="peel:p8")], QUESTION
    )

    ids = [c["chunk_id"] for c in merged]

    assert info["injected"] == ["peel:p8"]
    assert ids.count("peel:p8") == 1
    assert ids.index("peel:p8") == 2


def test_cap_is_respected():
    seeds = [_seed("peel:a"), _seed("peel:b"), _seed("peel:c")]

    merged, info = inject_ocr_seeds(_dense(), seeds, QUESTION, max_inject=2)

    assert info["injected"] == ["peel:a", "peel:b"]
    assert info["skipped"][0]["why"] == "cap"


def test_empty_inputs_are_safe():
    assert inject_ocr_seeds([], [_seed()], QUESTION)[0][0]["chunk_id"] == "peel:c_img"
    assert inject_ocr_seeds(_dense(), [], QUESTION)[1]["injected"] == []


# ---------------- adapter ----------------

class _Model:
    @staticmethod
    def encode(text, **kwargs):
        return [1.0, 0.0] if "axis" in text.lower() else [0.0, 1.0]


class _Base:
    model = _Model()
    client = None

    def __init__(self):
        self.calls = 0

    def embed_query(self, question):
        return [1.0, 0.0]

    def semantic_search(self, question, *args, **kwargs):
        self.calls += 1
        return {"candidates": _dense(), "reranked_candidates": [],
                "timings": {}}


class _ImageClient:
    def scroll(self, **kwargs):
        point = SimpleNamespace(payload={
            "doc_key": "peel", "asset_id": "img8",
            "linked_chunk_ids": ["peel:c_img"],
            "image_ocr": {"full_text": OCR_TEXT},
        })
        return [point], None


class _Graph:
    def get(self, chunk_id, document):
        return {"text": "Machine chunk", "metadata": {}}


def _adapter(**options):
    return OCRSeedAugmentingRetriever(
        _Base(), _Graph(), image_client=_ImageClient(), **options
    )


def test_adapter_injects_the_ocr_source_chunk_into_candidates():
    report = _adapter().semantic_search(QUESTION)

    ids = [c["chunk_id"] for c in report["candidates"]]

    assert ids[2] == "peel:c_img"
    assert report["ocr_injected_chunk_ids"] == ["peel:c_img"]


def test_adapter_switch_off_leaves_candidates_unchanged():
    report = _adapter(inject=False).semantic_search(QUESTION)

    assert [c["chunk_id"] for c in report["candidates"]] == [
        c["chunk_id"] for c in _dense()
    ]
    assert report["ocr_injected_chunk_ids"] == []


def test_adapter_ocr_failure_leaves_text_retrieval_intact():
    adapter = _adapter()
    adapter.matcher.score_all = lambda *a, **k: 1 / 0

    report = adapter.semantic_search(QUESTION)

    assert [c["chunk_id"] for c in report["candidates"]] == [
        c["chunk_id"] for c in _dense()
    ]


# ---------------- end to end into graph expansion ----------------

def _records():
    records = [
        {"id": f"peel:p{i}", "doc_key": "peel", "chunk_type": "section",
         "text": f"Peel work instruction step {i}", "metadata": {"table": f"t{i}"}}
        for i in range(10)
    ]
    records.append(
        {"id": "peel:c_img", "doc_key": "peel", "chunk_type": "section",
         "text": "Machine setup and clamp positions", "metadata": {"table": "t_img"}}
    )

    return records


def _analysis():
    return SimpleNamespace(
        document_scope=[], intent="fact", needs_all_related=False,
        wants_summary=False, expected_count=None, keywords=[],
    )


def test_ocr_only_source_chunk_reaches_the_evidence():
    graph = RelationshipGraph(_records())

    plain = graph.expand(_dense(), _analysis())
    adapter = OCRSeedAugmentingRetriever(
        _Base(), graph, image_client=_ImageClient()
    )
    report = adapter.semantic_search(QUESTION)
    boosted = graph.expand(report["candidates"], _analysis())

    assert "peel:c_img" not in plain.chunk_ids
    assert "peel:c_img" in boosted.chunk_ids
    assert boosted.chunk_ids[:2] == plain.chunk_ids[:2]
