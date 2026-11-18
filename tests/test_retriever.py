from retriever import select_rerank_pool


def make_candidate(rank, document=None, chunk_id=None):
    return {
        "rank": rank,
        "score": 1.0 - rank / 1000,
        "document": document,
        "chunk_id": chunk_id or f"chunk-{rank}",
        "text": f"candidate {rank}",
    }


def test_pool_balances_multiple_documents():
    candidates = [
        make_candidate(rank, "A")
        for rank in range(1, 21)
    ] + [
        make_candidate(rank, "B")
        for rank in range(21, 41)
    ]

    pool = select_rerank_pool(
        candidates,
        pool_size=20,
        per_document_cap=12,
    )

    assert len(pool) == 20
    assert sum(c["document"] == "A" for c in pool) == 10
    assert sum(c["document"] == "B" for c in pool) == 10


def test_single_document_soft_cap_does_not_underfill():
    candidates = [
        make_candidate(rank, "A")
        for rank in range(1, 21)
    ]

    pool = select_rerank_pool(
        candidates,
        pool_size=20,
        per_document_cap=12,
    )

    assert len(pool) == 20
    assert [c["rank"] for c in pool] == list(range(1, 21))


def test_pool_size_is_respected():
    candidates = [
        make_candidate(rank, f"doc-{rank % 3}")
        for rank in range(1, 31)
    ]

    pool = select_rerank_pool(candidates, pool_size=7)

    assert len(pool) == 7


def test_missing_document_identity_is_supported():
    candidates = [
        make_candidate(1, "A"),
        make_candidate(2, None),
        make_candidate(3, ""),
        make_candidate(4, "B"),
    ]

    pool = select_rerank_pool(candidates, pool_size=4)

    assert len(pool) == 4
    assert {c["rank"] for c in pool} == {1, 2, 3, 4}


def test_dense_rank_is_preserved():
    candidates = [
        make_candidate(3, "A"),
        make_candidate(1, "B"),
        make_candidate(2, "A"),
    ]

    pool = select_rerank_pool(candidates, pool_size=3)

    assert [c["rank"] for c in pool] == [1, 2, 3]


def test_original_candidates_are_not_mutated():
    candidates = [
        make_candidate(1, "A"),
        make_candidate(2, "B"),
    ]
    original = [dict(candidate) for candidate in candidates]

    select_rerank_pool(candidates, pool_size=2)

    assert candidates == original


def test_empty_pool_and_invalid_cap():
    assert select_rerank_pool([], pool_size=10) == []
    assert select_rerank_pool(
        [make_candidate(1, "A")],
        pool_size=0,
    ) == []

    try:
        select_rerank_pool(
            [make_candidate(1, "A")],
            per_document_cap=0,
        )
    except ValueError:
        pass
    else:
        raise AssertionError("Expected ValueError for zero cap")

def test_semantic_search_integrates_reranker_without_mutating_dense_candidates(
    monkeypatch,
):
    import retriever as retriever_module
    from retriever import Retriever

    monkeypatch.setattr(retriever_module, "RETRIEVAL_LIMIT", 40)
    monkeypatch.setattr(retriever_module, "RETRIEVAL_SCORE_THRESHOLD", 0)
    monkeypatch.setattr(retriever_module, "LOG_TIMINGS", False)

    # Avoid constructor: no Qdrant or embedding model initialization.
    instance = Retriever.__new__(Retriever)

    instance.embed_query = lambda question: [0.1, 0.2]

    dense_candidates = [
        make_candidate(1, "A"),
        make_candidate(2, "A"),
        make_candidate(3, "B"),
        make_candidate(4, "B"),
    ]

    instance._search_points = lambda *args: (
        dense_candidates,
        "mock",
    )
    instance._eligible_candidates = lambda points: points

    class FakeReranker:
        last_status = "ok"
        last_error = None

        def rerank(self, question, candidates):
            assert question == "test question"
            assert len(candidates) == 4

            # Simulate a reranked order without touching dense objects.
            return [
                {**candidate, "rerank_rank": rank, "rerank_score": 1.0}
                for rank, candidate in enumerate(
                    reversed(candidates), 1
                )
            ]

    instance.reranker = FakeReranker()

    report = instance.semantic_search("test question")

    # Original dense evidence contract remains intact.
    assert report["candidates"] == dense_candidates
    assert [c["rank"] for c in report["candidates"]] == [1, 2, 3, 4]
    assert all("rerank_rank" not in c for c in report["candidates"])

    # Reranking is separate and correctly reported.
    assert report["reranker_status"] == "ok"
    assert report["reranker_error"] is None
    assert report["dense_count"] == 4
    assert report["rerank_pool_count"] == 4
    assert len(report["rerank_candidates"]) == 4
    assert len(report["reranked_candidates"]) == 4
    assert report["reranked_candidates"][0]["chunk_id"] == "chunk-4"
    assert report["reranked_candidates"][0]["rerank_rank"] == 1
    assert "rerank_seconds" in report["timings"]
