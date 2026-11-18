from dataclasses import asdict
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from orchestrator import Answer, Orchestrator  # noqa: E402
from orchestrator_v2 import OrchestratorV2  # noqa: E402
from query_analyzer import correct_query_spelling  # noqa: E402


def _candidates():
    return [
        {"text": "Control quality inspection"},
        {"text": "Control procedure information"},
    ]


def test_corrects_clear_typo_from_retrieved_corpus_vocabulary():
    corrected, corrections = correct_query_spelling(
        "How is CONTOR performed?",
        _candidates(),
    )

    assert corrected == "How is CONTROL performed?"
    assert corrections == [{"original": "CONTOR", "corrected": "CONTROL"}]


def test_does_not_change_query_when_evidence_has_competing_spellings():
    corrected, corrections = correct_query_spelling(
        "How is CONTOR performed?",
        [
            {"text": "Control quality inspection"},
            {"text": "Control procedure information"},
            {"text": "Contour quality inspection"},
            {"text": "Contour procedure information"},
        ],
    )

    assert corrected == "How is CONTOR performed?"
    assert corrections == []


class _FakeRetriever:
    def __init__(self, corrected_score):
        self.corrected_score = corrected_score
        self.queries = []

    def semantic_search(self, question, documents=None):
        self.queries.append(question)
        score = 0.4 if "CONTOR" in question else self.corrected_score
        return {
            "candidates": [
                {**candidate, "score": score}
                for candidate in _candidates()
            ],
        }


def test_orchestrator_retries_and_uses_typo_fix_only_if_retrieval_holds():
    orchestrator = object.__new__(Orchestrator)
    orchestrator.retriever = _FakeRetriever(corrected_score=0.8)

    question, analysis, report, corrections, _ = (
        orchestrator._analyze_and_retrieve(
            "How is CONTOR performed?",
            registry=None,
            documents=None,
        )
    )

    assert question == "How is CONTROL performed?"
    assert analysis.question == question
    assert orchestrator.retriever.queries == [
        "How is CONTOR performed?",
        "How is CONTROL performed?",
    ]
    assert report["candidates"][0]["score"] == 0.8
    assert corrections == [{"original": "CONTOR", "corrected": "CONTROL"}]


def test_orchestrator_keeps_original_when_retry_retrieval_is_weaker():
    orchestrator = object.__new__(Orchestrator)
    orchestrator.retriever = _FakeRetriever(corrected_score=0.1)

    question, _, report, corrections, _ = orchestrator._analyze_and_retrieve(
        "How is CONTOR performed?",
        registry=None,
        documents=None,
    )

    assert question == "How is CONTOR performed?"
    assert report["candidates"][0]["score"] == 0.4
    assert corrections == []


def test_v2_inherits_the_same_retrieval_quality_gated_spelling_retry():
    orchestrator = object.__new__(OrchestratorV2)
    orchestrator.retriever = _FakeRetriever(corrected_score=0.8)

    question, _, report, corrections, _ = orchestrator._analyze_and_retrieve(
        "How is CONTOR performed?",
        registry=None,
        documents=None,
    )

    assert question == "How is CONTROL performed?"
    assert report["candidates"][0]["score"] == 0.8
    assert corrections == [{"original": "CONTOR", "corrected": "CONTROL"}]


def test_answer_serializes_a_user_facing_insufficient_message():
    result = Answer(status="insufficient")
    serialized = asdict(result)

    assert serialized["user_message"] == (
        "I couldn't find enough relevant evidence to answer safely. "
        "Please rephrase the question or specify the process and "
        "information you need."
    )
