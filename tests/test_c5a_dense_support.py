"""C5a: a CrossEncoder document leader must have dense support.

Uses stubs only: no Qdrant, no model, no project data.
Cases mirror the benchmark behaviour seen in eval_report_c5prep.json.
"""

import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from completeness import ValidationSettings, assess_retrieval  # noqa: E402


def _analysis(intent="fact"):
    return SimpleNamespace(
        document_scope=[],
        intent=intent,
        missing_subject=False,
        expected_count=None,
        keywords=[],
    )


def _expansion(documents, mode="seeds"):
    chunk_documents = {
        f"{doc}:{i}": doc for doc in documents for i in range(2)
    }

    return SimpleNamespace(
        mode=mode,
        chunk_ids=list(chunk_documents),
        chunk_documents=chunk_documents,
        groups=[],
        alternatives=[],
        standalone_ids=list(chunk_documents),
        by_document=lambda: {
            doc: [c for c, d in chunk_documents.items() if d == doc]
            for doc in documents
        },
    )


def _report(dense_documents, rerank_scores):
    """dense_documents: document of dense rank 1..n.
    rerank_scores: {document: best CrossEncoder score}."""

    candidates = [
        {"chunk_id": f"{doc}:d{i}", "document": doc, "rank": i + 1}
        for i, doc in enumerate(dense_documents)
    ]

    ranked = sorted(rerank_scores.items(), key=lambda kv: -kv[1])
    reranked = []

    # One strong chunk per document; the leader also holds the top
    # corroboration slots so both score and corroboration signals agree.
    leader = ranked[0][0]

    for doc, score in ranked:
        count = 9 if doc == leader else 1

        for i in range(count):
            reranked.append({
                "chunk_id": f"{doc}:r{i}",
                "document": doc,
                "rerank_status": "ok",
                "rerank_score": score - i * 1e-6,
            })

    reranked.sort(key=lambda c: -c["rerank_score"])

    return {
        "candidates": candidates,
        "reranker_status": "ok",
        "reranked_candidates": reranked,
    }


def _assess(report, documents, **settings):
    return assess_retrieval(
        _analysis(),
        _expansion(documents),
        report=report,
        graph=None,
        settings=ValidationSettings(**settings),
    )


def test_unsupported_leader_keeps_dense_decision():
    # Q029 shape: dense says peel (top-1 and 6/10), reranker says wager.
    dense = ["peel"] + ["peel"] * 5 + ["wager"] * 4
    report = _report(dense, {"wager": 0.194, "peel": 0.069})

    result = _assess(report, ["peel", "wager"])

    assert result.action == "refine_scope"
    assert result.suggested_scope == ["peel"]
    assert result.metrics["rerank_dense_supported"] is False
    assert (
        result.metrics["rerank_selection_fallback"]
        == "leader_without_dense_support"
    )


def test_leader_supported_by_dense_majority_is_kept():
    # Q039 shape: dense top-1 is wager, but turtle is the dense
    # majority (6/10) and the reranker is confident in turtle.
    dense = ["wager"] + ["turtle"] * 6 + ["wager"] * 3
    report = _report(dense, {"turtle": 0.724, "wager": 0.082})

    result = _assess(report, ["turtle", "wager"])

    assert result.action == "refine_scope"
    assert result.suggested_scope == ["turtle"]
    assert result.metrics["rerank_dense_supported"] is True


def test_leader_supported_by_dense_top1_overrides_dense_majority():
    # Q043 shape: lamination is the dense majority (8/10), but the
    # right chunk is dense rank 1 in wager and the reranker agrees.
    dense = ["wager"] + ["lamination"] * 8 + ["wager"]
    report = _report(dense, {"wager": 0.264, "lamination": 0.0005})

    result = _assess(report, ["wager", "lamination"])

    assert result.action == "refine_scope"
    assert result.suggested_scope == ["wager"]
    assert result.metrics["rerank_dense_supported"] is True


def test_switch_off_restores_previous_behaviour():
    dense = ["peel"] + ["peel"] * 5 + ["wager"] * 4
    report = _report(dense, {"wager": 0.194, "peel": 0.069})

    result = _assess(
        report, ["peel", "wager"], rerank_requires_dense_support=False
    )

    assert result.action == "refine_scope"
    assert result.suggested_scope == ["wager"]


def test_missing_dense_candidates_does_not_crash():
    report = _report(["peel"], {"wager": 0.5, "peel": 0.1})
    report["candidates"] = []

    result = _assess(report, ["peel", "wager"])

    assert result.action in {"proceed", "refine_scope", "clarify"}


def test_dense_top1_metric_is_reported():
    dense = ["peel"] * 10
    report = _report(dense, {"peel": 0.9, "wager": 0.01})

    result = _assess(report, ["peel", "wager"])

    assert result.metrics["dense_top1_document"] == "peel"

def test_single_reranked_document_in_evidence_is_not_missing_evidence():
    report = _report(["peel"], {"peel": 0.8})

    result = _assess(report, ["peel"])

    assert result.metrics["rerank_leading_document"] == "peel"
    assert result.metrics["documents_in_evidence"] == ["peel"]
    assert (
        result.metrics["rerank_selection_fallback"]
        == "single_document_no_competition"
    )
    assert result.metrics["leading_document"] == "peel"


def test_reranked_leader_absent_from_expanded_evidence_is_reported():
    report = _report(["peel"], {"wager": 0.8})

    result = _assess(report, ["peel"])

    assert result.metrics["rerank_leading_document"] == "wager"
    assert result.metrics["documents_in_evidence"] == ["peel"]
    assert (
        result.metrics["rerank_selection_fallback"]
        == "leader_not_in_evidence"
    )
    assert result.metrics["leading_document"] == "peel"
