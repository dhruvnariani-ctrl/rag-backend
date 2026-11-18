from types import SimpleNamespace

import numpy as np

from cohere_retriever import CohereRetriever


class FakeCohere:
    def __init__(self):
        self.calls = []

    def embed(self, **kwargs):
        self.calls.append(kwargs)
        return SimpleNamespace(
            embeddings=SimpleNamespace(float_=[np.ones(1024, dtype=np.float32).tolist()])
        )


def test_query_embedding_uses_cohere_search_query_without_e5_prefix(monkeypatch):
    fake = FakeCohere()
    retriever = CohereRetriever.__new__(CohereRetriever)
    retriever.cohere_client = fake
    retriever.embedding_model = "embed-v5.0-pro"
    retriever.vector_size = 1024

    monkeypatch.setattr(
        "guardrails.validate_embedding",
        lambda vector, size: SimpleNamespace(passed=True, reason="", metrics={}),
    )

    vector = retriever.embed_query("What is the lap-shear pass criterion?")

    assert vector.shape == (1024,)
    assert fake.calls[0]["input_type"] == "search_query"
    assert fake.calls[0]["texts"] == ["What is the lap-shear pass criterion?"]
    assert not fake.calls[0]["texts"][0].startswith("query: ")


def test_ocr_document_embedding_uses_search_document_without_e5_prefix(monkeypatch):
    fake = FakeCohere()
    retriever = CohereRetriever.__new__(CohereRetriever)
    retriever.cohere_client = fake
    retriever.embedding_model = "embed-v5.0-pro"
    retriever.vector_size = 1024

    monkeypatch.setattr(
        "guardrails.validate_embedding",
        lambda vector, size: SimpleNamespace(passed=True, reason="", metrics={}),
    )

    vector = retriever.embed_document("OCR extracted technical procedure")

    assert vector.shape == (1024,)
    assert fake.calls[0]["input_type"] == "search_document"
    assert fake.calls[0]["texts"] == ["OCR extracted technical procedure"]
    assert not fake.calls[0]["texts"][0].startswith("passage: ")


def test_qdrant_query_targets_v2_text_collection():
    class FakeQdrant:
        def __init__(self):
            self.kwargs = None

        def query_points(self, **kwargs):
            self.kwargs = kwargs
            return SimpleNamespace(points=[])

    retriever = CohereRetriever.__new__(CohereRetriever)
    retriever.client = FakeQdrant()
    retriever.collection_name = "rag_cohere_embed_v5_1024"

    assert retriever._query(np.ones(1024, dtype=np.float32), 7) == []
    assert retriever.client.kwargs["collection_name"] == "rag_cohere_embed_v5_1024"
