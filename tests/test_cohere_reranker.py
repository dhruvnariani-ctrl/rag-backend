from types import SimpleNamespace

import pytest

from cohere_reranker import CohereReranker


class FakeCohereClient:
    def __init__(self, response=None, error=None):
        self.response = response
        self.error = error
        self.calls = []

    def rerank(self, **kwargs):
        self.calls.append(kwargs)
        if self.error:
            raise self.error
        return self.response


@pytest.fixture
def candidates():
    return [
        {"id": "chunk-a", "text": "First candidate", "dense_rank": 2},
        {"id": "chunk-b", "text": "Second candidate", "dense_rank": 1},
    ]


def install_text_helpers(monkeypatch):
    monkeypatch.setattr(
        CohereReranker,
        "_scoring_text",
        staticmethod(lambda candidate: candidate["text"]),
    )
    monkeypatch.setattr(
        CohereReranker,
        "_dense_order",
        staticmethod(
            lambda items: sorted(items, key=lambda item: item["dense_rank"])
        ),
    )


def test_reranks_by_cohere_indices_and_scores(monkeypatch, candidates):
    install_text_helpers(monkeypatch)

    client = FakeCohereClient(
        response=SimpleNamespace(
            results=[
                {"index": 1, "relevance_score": 0.91},
                {"index": 0, "relevance_score": 0.32},
            ]
        )
    )
    original = [dict(item) for item in candidates]

    reranker = CohereReranker(client, enabled=True)
    result = reranker.rerank("Which candidate is relevant?", candidates)

    assert [item["id"] for item in result] == ["chunk-b", "chunk-a"]
    assert [item["rerank_score"] for item in result] == [0.91, 0.32]
    assert [item["rerank_rank"] for item in result] == [1, 2]
    assert all(item["rerank_status"] == "ok" for item in result)
    assert reranker.last_status == "ok"

    # Input candidates must not be mutated.
    assert candidates == original

    assert client.calls[0]["model"] == "rerank-v5.0-pro"
    assert client.calls[0]["query"] == "Which candidate is relevant?"
    assert client.calls[0]["documents"] == [
        "First candidate",
        "Second candidate",
    ]
    assert client.calls[0]["top_n"] == 2


def test_uses_existing_candidate_text_pruning(monkeypatch, candidates):
    captured = []

    def fake_scoring_text(candidate):
        captured.append(candidate["id"])
        return "pruned: " + candidate["text"]

    monkeypatch.setattr(
        CohereReranker,
        "_scoring_text",
        staticmethod(fake_scoring_text),
    )

    client = FakeCohereClient(
        response=SimpleNamespace(
            results=[
                {"index": 0, "relevance_score": 0.8},
                {"index": 1, "relevance_score": 0.7},
            ]
        )
    )

    reranker = CohereReranker(client, enabled=True)
    reranker.rerank("question", candidates)

    assert captured == ["chunk-a", "chunk-b"]
    assert client.calls[0]["documents"] == [
        "pruned: First candidate",
        "pruned: Second candidate",
    ]


def test_api_error_falls_back_to_dense_order(monkeypatch, candidates):
    install_text_helpers(monkeypatch)

    client = FakeCohereClient(error=RuntimeError("API unavailable"))
    reranker = CohereReranker(client, enabled=True)

    result = reranker.rerank("question", candidates)

    assert [item["id"] for item in result] == ["chunk-b", "chunk-a"]
    assert all(item["rerank_score"] is None for item in result)
    assert all(item["rerank_status"] == "fallback" for item in result)
    assert reranker.last_status == "fallback"
    assert "API unavailable" in reranker.last_error


def test_malformed_response_falls_back(monkeypatch, candidates):
    install_text_helpers(monkeypatch)

    client = FakeCohereClient(
        response=SimpleNamespace(
            results=[
                {"index": 0, "relevance_score": 0.8},
                {"index": 0, "relevance_score": 0.7},
            ]
        )
    )
    reranker = CohereReranker(client, enabled=True)

    result = reranker.rerank("question", candidates)

    assert [item["id"] for item in result] == ["chunk-b", "chunk-a"]
    assert all(item["rerank_score"] is None for item in result)
    assert all(item["rerank_status"] == "fallback" for item in result)
    assert reranker.last_status == "fallback"
    assert "Duplicate Cohere result index" in reranker.last_error


def test_disabled_reranker_uses_dense_fallback(monkeypatch, candidates):
    install_text_helpers(monkeypatch)

    client = FakeCohereClient()
    reranker = CohereReranker(client, enabled=False)

    result = reranker.rerank("question", candidates)

    assert [item["id"] for item in result] == ["chunk-b", "chunk-a"]
    assert client.calls == []
    assert reranker.last_status == "fallback"
    assert all(item["rerank_score"] is None for item in result)


def test_empty_input_does_not_call_cohere():
    client = FakeCohereClient()
    reranker = CohereReranker(client, enabled=True)

    assert reranker.rerank("question", []) == []
    assert client.calls == []
    assert reranker.last_status == "empty"
