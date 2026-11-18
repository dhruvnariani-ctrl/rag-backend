from pathlib import Path
import sys
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from completeness import (  # noqa: E402
    ValidationSettings,
    assess_retrieval,
    public_clarification,
)
from relationship_graph import ResolvedGroup  # noqa: E402


class FakeGraph:
    def __init__(self, lines):
        self._lines = lines

    def lines_of(self, chunk_id, document):
        return self._lines.get(chunk_id, [])

    def title_candidates(self, document, keywords):
        return []


def _analysis(keywords):
    return SimpleNamespace(
        document_scope=["turtle"],
        intent="list",
        missing_subject=False,
        expected_count=None,
        keywords=keywords,
        content_keywords=keywords,
    )


def _expansion(primary_lines, alternative_lines, *, truncated=False, warnings=None):
    primary = ResolvedGroup(
        document="turtle",
        field="Team",
        value="Final Quality Control",
        chunk_ids=[f"member-{index}" for index in range(6)],
        seed_ids=["team-seed"],
        reason="test",
        truncated=truncated,
        shared_lines=["PROCESS: FINAL QUALITY CONTROL"],
    )
    chunk_ids = list(primary.chunk_ids) + ["alternative-seed"]
    return (
        SimpleNamespace(
            mode="complete",
            groups=[primary],
            alternatives=[
                {
                    "document": "turtle",
                    "field": "Department",
                    "value": "Quality",
                    "size": 3,
                    "seed_ids": ["alternative-seed"],
                },
                {
                    "document": "turtle",
                    "field": "Team",
                    "value": "Assembly",
                    "size": 2,
                    "seed_ids": ["alternative-seed-2", "alternative-seed-3"],
                },
            ],
            warnings=warnings or [],
            chunk_ids=chunk_ids,
            chunk_documents={chunk_id: "turtle" for chunk_id in chunk_ids},
            standalone_ids=[],
            by_document=lambda: {"turtle": chunk_ids},
        ),
        FakeGraph({
            "team-seed": primary_lines,
            "alternative-seed": alternative_lines,
            "alternative-seed-2": alternative_lines,
            "alternative-seed-3": alternative_lines,
        }),
    )


def _assess(expansion, graph, keywords=None, max_options=4, report=None):
    keywords = keywords or [
        "who", "team", "process", "final", "quality", "control"
    ]
    return assess_retrieval(
        _analysis(keywords),
        expansion,
        report=report,
        graph=graph,
        settings=ValidationSettings(
            dominance=0.6,
            max_options=max_options,
        ),
    )


def test_complete_primary_group_wins_on_distinguishing_query_terms():
    expansion, graph = _expansion(
        ["Team members: team lead and inspectors"],
        ["Department: quality checks"],
    )

    result = _assess(expansion, graph)

    assert result.action == "proceed"
    assert result.metrics["group_dominance"] == 0.25
    assert result.metrics["group_ambiguity_resolution"] == (
        "primary_group_matches_distinguishing_terms"
    )


def test_query_match_uses_all_groups_even_when_clarification_options_are_capped():
    expansion, graph = _expansion(
        ["Team members: team lead and inspectors"],
        ["Department: quality checks"],
    )

    result = _assess(expansion, graph, max_options=1)

    assert result.action == "proceed"
    assert result.metrics["group_candidate_count"] == 3
    assert result.metrics["group_options_shown"] == 1


def test_ambiguous_groups_are_clarified_with_distinct_options():
    expansion, graph = _expansion(
        ["Quality control process members"],
        ["Quality control process members"],
    )

    result = _assess(expansion, graph, ["process", "quality", "control"])

    assert result.action == "clarify"
    assert result.reason == "groups_compete"
    descriptions = [
        option["description"]
        for option in result.clarification["options"]
    ]
    assert len(descriptions) >= 2
    assert any("Team=Final Quality Control" in text for text in descriptions)
    assert any("Department=Quality" in text for text in descriptions)


def test_truncated_primary_group_is_not_selected_by_query_terms():
    expansion, graph = _expansion(
        ["Team members: team lead and inspectors"],
        ["Department: quality checks"],
        truncated=True,
    )

    result = _assess(expansion, graph)

    assert result.action == "clarify"
    assert result.reason == "groups_compete"


def test_cross_encoder_margin_selects_complete_primary_group():
    expansion, graph = _expansion(
        ["Team members: team lead and inspectors"],
        ["Department: quality checks"],
    )
    report = {
        "reranked_candidates": [
            {"chunk_id": "team-seed", "rerank_status": "ok", "rerank_score": 0.9},
            {"chunk_id": "alternative-seed", "rerank_status": "ok", "rerank_score": 0.4},
            {"chunk_id": "alternative-seed-2", "rerank_status": "ok", "rerank_score": 0.3},
        ],
    }

    result = _assess(
        expansion,
        graph,
        keywords=["who", "team", "process"],
        report=report,
    )

    assert result.action == "proceed"
    assert result.metrics["group_semantic_scores"]["source"] == "cross_encoder"
    assert result.metrics["group_ambiguity_resolution"] == (
        "semantic_score_margin"
    )


def test_close_semantic_group_scores_still_require_clarification():
    expansion, graph = _expansion(
        ["Quality control process members"],
        ["Quality control process members"],
    )
    report = {
        "reranked_candidates": [
            {"chunk_id": "team-seed", "rerank_status": "ok", "rerank_score": 0.81},
            {"chunk_id": "alternative-seed", "rerank_status": "ok", "rerank_score": 0.79},
            {"chunk_id": "alternative-seed-2", "rerank_status": "ok", "rerank_score": 0.78},
        ],
    }

    result = _assess(
        expansion,
        graph,
        keywords=["process", "quality", "control"],
        report=report,
    )

    assert result.action == "clarify"
    assert result.reason == "groups_compete"
    assert result.metrics["group_semantic_scores"]["source"] == "cross_encoder"


def test_dense_scores_can_select_a_complete_primary_group():
    expansion, graph = _expansion(
        ["Team members: team lead and inspectors"],
        ["Department: quality checks"],
    )
    report = {
        "candidates": [
            {"chunk_id": "team-seed", "document": "turtle", "score": 0.9},
            {"chunk_id": "alternative-seed", "document": "turtle", "score": 0.4},
            {"chunk_id": "alternative-seed-2", "document": "turtle", "score": 0.3},
        ],
    }

    result = _assess(
        expansion,
        graph,
        keywords=["who", "team", "process"],
        report=report,
    )

    assert result.action == "proceed"
    assert result.metrics["group_semantic_scores"]["source"] == "dense_vector"


def test_public_clarification_uses_question_topics_not_source_labels():
    clarification = public_clarification(
        "How should we mitigate the risk for lamination quality control?",
        "groups_compete",
        {
            "options": [
                {"document": "internal-sheet", "description": "Cause=doc_17"},
                {"document": "internal-sheet", "description": "Effect=section_4"},
            ],
        },
    )

    assert clarification["question"] == (
        "Are you looking for ways to mitigate the risk, its causes, "
        "or its effects?"
    )
    assert clarification["options"] == [
        "Mitigation actions",
        "Causes",
        "Effects",
    ]
    assert "internal-sheet" not in str(clarification)
    assert "section_4" not in str(clarification)
