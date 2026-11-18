"""Read-only Cohere-backed retriever for the isolated /answer_v2 pipeline.

The original Retriever remains the E5 implementation used by /answer.
This adapter reuses its candidate construction, retrieval reporting and
reranking behavior while targeting a separate Cohere collection.
"""
from __future__ import annotations

import logging
import os
from time import perf_counter
from typing import Any

import numpy as np
from qdrant_client import QdrantClient

from config import (
    DOCUMENT_ID_FIELD,
    QDRANT_API_KEY,
    QDRANT_URL,
    VECTOR_SIZE,
    LOG_TIMINGS,
)
from relationship_expander import RelationshipExpander
from reranker import Reranker
from retriever import Retriever

logger = logging.getLogger("rag.cohere_retriever")


class CohereRetriever(Retriever):
    """Retriever using Cohere search_query/search_document embeddings."""

    _server_filter_ok: bool | None = None

    def __init__(self, *, client=None, cohere_client=None):
        self.collection_name = os.getenv(
            "V2_TEXT_COLLECTION", "rag_cohere_embed_v5_1024"
        ).strip()
        self.embedding_model = os.getenv(
            "V2_COHERE_EMBED_MODEL", "embed-v5.0-pro"
        ).strip()
        self.vector_size = VECTOR_SIZE
        if not self.collection_name:
            raise ValueError("V2_TEXT_COLLECTION cannot be empty.")
        if not self.embedding_model:
            raise ValueError("V2_COHERE_EMBED_MODEL cannot be empty.")

        api_key = (
            os.getenv("V2_COHERE_EMBED_API_KEY", "").strip()
            or os.getenv("COHERE_API_KEY", "").strip()
        )
        if not api_key:
            raise ValueError(
                "Set V2_COHERE_EMBED_API_KEY or COHERE_API_KEY for /answer_v2 embeddings."
            )
        if not QDRANT_URL or not QDRANT_API_KEY:
            raise ValueError("QDRANT_URL and QDRANT_API_KEY must be configured.")

        self.client = client or QdrantClient(
            url=QDRANT_URL, api_key=QDRANT_API_KEY, timeout=30
        )
        self._owns_qdrant_client = client is None

        if cohere_client is None:
            try:
                import cohere
            except ImportError as exc:
                raise RuntimeError(
                    "The cohere package is required for /answer_v2. "
                    "Install it with: pip install cohere"
                ) from exc
            cohere_client = cohere.ClientV2(api_key=api_key)
        self.cohere_client = cohere_client

        # Cohere handles V2 query and OCR embeddings.
        self.model = None

        info = self.client.get_collection(collection_name=self.collection_name)
        self.point_count = int(info.points_count or 0)
        self.expander = RelationshipExpander(self.client, self.collection_name)

        self.reranker = Reranker()
        if self.reranker.enabled:
            self.reranker._load_model()

        print(
            "Cohere V2 read-only retrieval ready: "
            f"{self.collection_name} ({self.point_count} points, "
            f"{self.vector_size}-D; model={self.embedding_model})"
        )

    def _embed(self, text: str, input_type: str) -> np.ndarray:
        if not isinstance(text, str) or not text.strip():
            raise ValueError("Embedding input cannot be empty.")
        response = self.cohere_client.embed(
            texts=[text.strip()],
            model=self.embedding_model,
            input_type=input_type,
            embedding_types=["float"],
            output_dimension=self.vector_size,
        )
        embeddings = getattr(response, "embeddings", None)
        vectors = getattr(embeddings, "float_", None) if embeddings is not None else None
        if vectors is None and isinstance(response, dict):
            embeddings = response.get("embeddings") or {}
            vectors = embeddings.get("float") or embeddings.get("float_")
        if not isinstance(vectors, (list, tuple)) or not vectors:
            raise ValueError("Cohere returned no float embedding.")

        vector = np.asarray(vectors[0], dtype=np.float32)
        if vector.shape != (self.vector_size,):
            raise ValueError(
                f"Cohere vector has shape {vector.shape}; "
                f"expected ({self.vector_size},)."
            )
        from guardrails import validate_embedding
        report = validate_embedding(vector, self.vector_size)
        if not report.passed:
            raise ValueError(
                f"Cohere embedding rejected by guardrails: "
                f"{report.reason}; {report.metrics}"
            )
        return vector

    def embed_query(self, question: str) -> np.ndarray:
        # Cohere input_type carries the task instruction; do not add E5's
        # "query: " prefix.
        return self._embed(question, "search_query")

    def embed_document(self, text: str) -> np.ndarray:
        # Used by OCR semantic matching; do not add E5's "passage: " prefix.
        return self._embed(text, "search_document")

    def _query(
        self,
        vector: np.ndarray,
        limit: int,
        query_filter: Any = None,
        score_threshold: float | None = None,
    ) -> list[Any]:
        response = self.client.query_points(
            collection_name=self.collection_name,
            query=np.asarray(vector, dtype=np.float32).tolist(),
            limit=int(limit),
            with_payload=True,
            query_filter=query_filter,
            score_threshold=score_threshold,
        )
        return list(response.points)

    def load_context_records(self) -> list[dict[str, Any]]:
        """Read every V2 text payload for its relationship graph."""
        records: list[dict[str, Any]] = []
        offset = None

        text_fields = (
            "text",
            "chunk_text",
            "content",
            "page_content",
            "embedding_text",
        )

        while True:
            points, next_offset = self.client.scroll(
                collection_name=self.collection_name,
                limit=256,
                offset=offset,
                with_payload=True,
                with_vectors=False,
            )

            for point in points:
                payload = dict(point.payload or {})

                text = None
                for field in text_fields:
                    value = payload.get(field)
                    if isinstance(value, str) and value.strip():
                        text = value.strip()
                        break

                if not text:
                    continue

                metadata = payload.get("metadata") or {}
                if not isinstance(metadata, dict):
                    metadata = {}

                record = dict(payload)
                record["text"] = text
                record["metadata"] = dict(metadata)
                record["qdrant_point_id"] = str(point.id)

                record.setdefault(
                    "id",
                    payload.get("chunk_id")
                    or payload.get("source_chunk_id")
                    or str(point.id),
                )

                records.append(record)

            if next_offset is None:
                break

            offset = next_offset

        print(
            f"V2 context records loaded: {len(records)} from {self.collection_name}"
        )
        self.point_count = len(records)
        return records


    def close(self):
        try:
            if self._owns_qdrant_client:
                self.client.close()
        finally:
            close = getattr(self.cohere_client, "close", None)
            if callable(close):
                close()
