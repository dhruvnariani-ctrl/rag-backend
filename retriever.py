"""Read-only, relationship-aware Qdrant retriever.

Existing vectors and Qdrant points are never modified by this module.

Two entry points:

* semantic_search(): generic, document-agnostic semantic retrieval with
  a configurable limit, optional document scope and a diagnostic report.
  This is what the new orchestration layer uses.
* search(): the original retrieval + relationship expansion, kept
  unchanged in behaviour until the orchestrator replaces it.
"""

from __future__ import annotations

import logging
import re
from time import perf_counter
from typing import Any

import numpy as np
from qdrant_client import QdrantClient, models

from config import (
    DOCUMENT_FILTER_MODE,
    DOCUMENT_ID_FIELD,
    LOG_TIMINGS,
    MODEL_NAME,
    QDRANT_API_KEY,
    QDRANT_COLLECTION,
    QDRANT_URL,
    RETRIEVAL_LIMIT,
    RETRIEVAL_SCORE_THRESHOLD,
    TOP_K,
    VECTOR_SIZE,
    RELATIONSHIP_EXPANSION_ENABLED,
)
from relationship_expander import RelationshipExpander
from evidence_reconstructor import reconstruct_evidence
from schema_discovery import document_of
from reranker import Reranker

logger = logging.getLogger("rag.retriever")

# e5 query-side prefix. The document-side prefix used when the stored
# vectors were generated has not been verified; do not change this
# without evaluating retrieval quality first.
QUERY_PREFIX = "query: "


def get_chunk_text(payload: dict[str, Any]) -> str:
    """Return the first available non-empty text field."""
    for key in (
        "text",
        "chunk_text",
        "content",
        "page_content",
        "embedding_text",
    ):
        value = payload.get(key)

        if isinstance(value, str) and value.strip():
            return value.strip()

    return ""


def get_payload_metadata(
    payload: dict[str, Any],
) -> dict[str, Any]:
    """Normalize metadata stored at either payload or nested metadata level."""

    metadata = payload.get("metadata") or {}

    if not isinstance(metadata, dict):
        metadata = {}

    metadata = dict(metadata)

    # Some payloads store another metadata object inside metadata.
    nested_metadata = metadata.pop("metadata", None)

    if isinstance(nested_metadata, dict):
        metadata.update(
            {
                key: value
                for key, value in nested_metadata.items()
                if key not in metadata
            }
        )

    # Preserve important fields stored directly on the Qdrant payload.
    keys = (
        "id",
        "chunk_id",
        "doc_key",
        "chunk_type",
        "locator",
        "page",
        "sheet",
        "row",
        "relationships",
        "image_assets",
        "warnings",
        "retrieval_eligible",
        "source",
        "source_chunk_id",
        "cause_id",
        "category_id",
        "effect_id",
        "process_id",
        "category",
        "record_id",
        "source_record_ids",
        "source_cell_refs",
        "image_refs",
    )

    for key in keys:
        if key in payload:
            metadata.setdefault(key, payload[key])

    return metadata


def infer_question_intent(question: str) -> str:
    q = question.lower()

    if any(
        term in q
        for term in (
            "risk",
            "mitigation",
            "risk register",
            "potential impact",
        )
    ):
        return "risk"

    if any(
        term in q
        for term in (
            "cause",
            "causes",
            "root cause",
            "why does",
            "why do",
            "reason for",
            "fishbone",
        )
    ):
        return "cause"

    if any(
        term in q
        for term in (
            "process owner",
            "who owns",
            "owner of",
        )
    ):
        return "process_owner"

    if any(
        term in q
        for term in (
            "team",
            "team members",
            "who is in the team",
        )
    ):
        return "team"

    if any(
        term in q
        for term in (
            "inspection requirement",
            "inspection criteria",
            "fqc",
            "final quality control",
            "acceptance criteria",
            "process activity",
            "process activities",
        )
    ):
        return "process"

    if any(
        term in q
        for term in (
            "work instruction",
            "procedure",
            "how to",
            "testing procedure",
            "test method",
        )
    ):
        return "instruction"

    if any(
        term in q
        for term in (
            "document control",
            "revision",
            "document number",
            "approval",
            "effective date",
        )
    ):
        return "document_control"

    return "general"



def asks_for_all(question: str) -> bool:
    """Detect explicit requests to enumerate a complete set."""
    q = question.lower().strip()

    patterns = (
        r"\ball\b",
        r"\bevery\b",
        r"\beach\b",
        r"\bcomplete\b",
        r"\bentire\b",
        r"\benumerate\b",
        r"\blist all\b",
        r"\ball available\b",
        r"\ball identified\b",
        r"\bfull list\b",
    )

    return any(re.search(pattern, q) for pattern in patterns)



def select_rerank_pool(
    candidates: list[dict[str, Any]],
    pool_size: int = 40,
    per_document_cap: int = 12,
) -> list[dict[str, Any]]:
    """Select a diverse CrossEncoder pool without modifying dense candidates.

    Document identity is generic. Missing document identities are kept
    in a separate dense-ordered queue and are not assumed to share a document.

    The per-document cap is soft: if the pool cannot be filled, remaining
    candidates are added in their original dense-ranking order.
    """
    if pool_size < 1:
        return []

    if per_document_cap < 1:
        raise ValueError("per_document_cap must be positive")

    indexed = list(enumerate(candidates))

    def dense_order(item):
        index, candidate = item
        rank = candidate.get("rank")

        try:
            rank = float(rank)
        except (TypeError, ValueError):
            rank = float(index + 1)

        return rank, index

    indexed.sort(key=dense_order)

    groups = {}
    unknown = []

    for index, candidate in indexed:
        document = candidate.get("document")

        if document is None or (
            isinstance(document, str) and not document.strip()
        ):
            unknown.append((index, candidate))
            continue

        try:
            hash(document)
            identity = (type(document).__name__, document)
        except TypeError:
            identity = (type(document).__name__, repr(document))

        groups.setdefault(identity, []).append((index, candidate))

    selected = []
    selected_indices = set()
    group_positions = {identity: 0 for identity in groups}
    group_counts = {identity: 0 for identity in groups}
    unknown_position = 0

    # Round-robin across known documents. Unknown-document candidates
    # contribute one per round without pretending they share a document.
    while len(selected) < pool_size:
        progressed = False

        for identity, group in groups.items():
            if len(selected) >= pool_size:
                break

            if group_counts[identity] >= per_document_cap:
                continue

            position = group_positions[identity]

            if position >= len(group):
                continue

            index, candidate = group[position]

            selected.append(candidate)
            selected_indices.add(index)
            group_positions[identity] += 1
            group_counts[identity] += 1
            progressed = True

        if len(selected) >= pool_size:
            break

        if unknown_position < len(unknown):
            index, candidate = unknown[unknown_position]

            selected.append(candidate)
            selected_indices.add(index)
            unknown_position += 1
            progressed = True

        if not progressed:
            break

    # Soft-cap fallback: fill any remaining slots by dense rank.
    if len(selected) < pool_size:
        for index, candidate in indexed:
            if index in selected_indices:
                continue

            selected.append(candidate)
            selected_indices.add(index)

            if len(selected) >= pool_size:
                break

    return selected[:pool_size]

class Retriever:
    # Remembered after the first scoped query so a missing payload
    # index is probed once, not on every request.
    _server_filter_ok: bool | None = None

    def __init__(self):
        if not QDRANT_URL or not QDRANT_API_KEY:
            raise ValueError(
                "QDRANT_URL and QDRANT_API_KEY must be configured."
            )

        self.client = QdrantClient(
            url=QDRANT_URL,
            api_key=QDRANT_API_KEY,
            timeout=30,
        )

        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer(MODEL_NAME)
        dimension = self.model.get_sentence_embedding_dimension()

        if dimension != VECTOR_SIZE:
            raise ValueError(
                f"Embedding dimension mismatch: "
                f"expected {VECTOR_SIZE}, got {dimension}"
            )

        info = self.client.get_collection(
            collection_name=QDRANT_COLLECTION
        )

        self.point_count = info.points_count

        self.expander = RelationshipExpander(
            self.client,
            QDRANT_COLLECTION,
        )

        # CrossEncoder is initialized lazily on the first reranking call.
        # Load the CrossEncoder once, here at startup, not on the first question.
        self.reranker = Reranker()
        if self.reranker.enabled:
            self.reranker._load_model()

        print(
            f"Qdrant read-only retrieval ready: "
            f"{QDRANT_COLLECTION} "
            f"({self.point_count} points, {dimension}-D)"
        )

    # ------------------------------------------------------------
    # Candidate construction
    # ------------------------------------------------------------

    @staticmethod
    def _candidate(point: Any) -> dict[str, Any]:
        payload = point.payload or {}
        metadata = get_payload_metadata(payload)

        # Keep the different ID types separate.
        normalized_chunk_id = (
            payload.get("id")
            or payload.get("chunk_id")
            or metadata.get("id")
            or metadata.get("chunk_id")
        )

        source_chunk_id = (
            payload.get("source_chunk_id")
            or metadata.get("source_chunk_id")
        )

        relationships = (
            payload.get("relationships")
            or metadata.get("relationships")
            or []
        )

        image_assets = (
            payload.get("image_assets")
            or metadata.get("image_assets")
            or []
        )

        warnings = (
            payload.get("warnings")
            or metadata.get("warnings")
            or []
        )

        return {
            "rank": 0,
            "score": float(point.score or 0.0),

            # The normalized chunk ID is the primary evidence identity.
            "chunk_id": str(
                normalized_chunk_id
                or source_chunk_id
                or point.id
            ),

            # Document identity, from the configured payload field.
            "document": document_of(payload, DOCUMENT_ID_FIELD),

            # Preserve the Qdrant ID for diagnostics.
            "point_id": str(point.id),

            # Preserve source identity independently.
            "source_chunk_id": (
                str(source_chunk_id)
                if source_chunk_id is not None
                else None
            ),

            "text": get_chunk_text(payload),
            "metadata": metadata,
            "relationships": relationships,
            "image_assets": image_assets,
            "warnings": warnings,
        }

    @classmethod
    def _eligible_candidates(
        cls,
        points: list[Any],
    ) -> list[dict[str, Any]]:
        candidates = [cls._candidate(point) for point in points]

        return [
            candidate
            for candidate in candidates
            if (
                candidate["text"]
                and candidate["metadata"].get(
                    "retrieval_eligible",
                    True,
                ) is not False
            )
        ]

    # ------------------------------------------------------------
    # Query embedding (single shared path, single model instance)
    # ------------------------------------------------------------

    def embed_query(self, question: str) -> np.ndarray:
        if not question or not question.strip():
            raise ValueError("Question cannot be empty.")

        model_input = QUERY_PREFIX + question.strip()
        vector = self.model.encode(
            model_input,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )
        vector = np.asarray(vector, dtype=np.float32)

        if vector.shape != (VECTOR_SIZE,):
            raise ValueError(
                f"Query vector has shape {vector.shape}; "
                f"expected ({VECTOR_SIZE},)"
            )

        # Mandatory boundary check: malformed vectors must never reach Qdrant.
        from guardrails import validate_embedding
        report = validate_embedding(vector, VECTOR_SIZE)
        if not report.passed:
            raise ValueError(f"Query embedding rejected by guardrails: {report.reason}; {report.metrics}")

        return vector

    def embed_document(self, text: str) -> np.ndarray:
        """Embed an already-prefixed document string; caller owns the prefix."""
        if not isinstance(text, str) or not text.strip():
            raise ValueError("Document embedding text cannot be empty.")
        vector = self.model.encode(
            text,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )
        vector = np.asarray(vector, dtype=np.float32)
        if vector.shape != (VECTOR_SIZE,):
            raise ValueError(
                f"Document vector has shape {vector.shape}; "
                f"expected ({VECTOR_SIZE},)"
            )
        from guardrails import validate_embedding
        report = validate_embedding(vector, VECTOR_SIZE)
        if not report.passed:
            raise ValueError(
                f"Document embedding rejected by guardrails: "
                f"{report.reason}; {report.metrics}"
            )
        return vector

    # ------------------------------------------------------------
    # Qdrant access
    # ------------------------------------------------------------

    def _query(
        self,
        vector: np.ndarray,
        limit: int,
        query_filter: Any = None,
        score_threshold: float | None = None,
    ) -> list[Any]:
        response = self.client.query_points(
            collection_name=QDRANT_COLLECTION,
            query=vector.tolist(),
            limit=limit,
            with_payload=True,
            query_filter=query_filter,
            score_threshold=score_threshold,
        )

        return list(response.points)

    @staticmethod
    def _document_filter(documents: list[str]) -> Any:
        return models.Filter(
            must=[
                models.FieldCondition(
                    key=DOCUMENT_ID_FIELD,
                    match=models.MatchAny(any=list(documents)),
                )
            ]
        )

    @staticmethod
    def _in_scope(point: Any, scope: set[str]) -> bool:
        return document_of(point.payload or {}, DOCUMENT_ID_FIELD) in scope

    def _client_filtered(
        self,
        vector: np.ndarray,
        limit: int,
        scope: list[str],
        score_threshold: float | None,
    ) -> list[Any]:
        """Over-fetch, then keep only points inside the document scope."""

        wanted = set(scope)
        total = int(self.point_count or 0)

        fetch = max(limit * 5, 100)

        if total:
            fetch = min(fetch, total)

        fetch = max(fetch, limit)

        points = self._query(vector, fetch, None, score_threshold)
        kept = [p for p in points if self._in_scope(p, wanted)]

        # A rare document may need the whole collection to be scanned.
        if len(kept) < limit and total and fetch < total:
            points = self._query(vector, total, None, score_threshold)
            kept = [p for p in points if self._in_scope(p, wanted)]

        return kept[:limit]

    def _search_points(
        self,
        vector: np.ndarray,
        limit: int,
        scope: list[str],
        score_threshold: float | None,
    ) -> tuple[list[Any], str]:
        if not scope:
            return self._query(vector, limit, None, score_threshold), "none"

        mode = DOCUMENT_FILTER_MODE

        use_server = mode == "server" or (
            mode == "auto" and self._server_filter_ok is not False
        )

        if use_server:
            try:
                points = self._query(
                    vector,
                    limit,
                    self._document_filter(scope),
                    score_threshold,
                )

                if mode == "auto":
                    self._server_filter_ok = True

                return points, "server"

            except Exception as exc:
                missing_index = "index required" in str(exc).lower()

                if mode == "server" or not missing_index:
                    raise

                self._server_filter_ok = False

                logger.warning(
                    "No payload index on %r; falling back to "
                    "client-side document filtering. Create a keyword "
                    "index to filter inside Qdrant.",
                    DOCUMENT_ID_FIELD,
                )

        points = self._client_filtered(
            vector,
            limit,
            scope,
            score_threshold,
        )

        label = "client" if mode == "client" else "client_fallback"

        return points, label

    # ------------------------------------------------------------
    # New generic semantic retrieval
    # ------------------------------------------------------------

    def semantic_search(
        self,
        question: str,
        limit: int | None = None,
        documents: list[str] | None = None,
        score_threshold: float | None = None,
    ) -> dict[str, Any]:
        """Semantic seeds for a question, optionally scoped to documents.

        Returns a report; it never raises for empty or weak results.
        """

        if not question or not question.strip():
            raise ValueError("Question cannot be empty.")

        limit = RETRIEVAL_LIMIT if limit is None else int(limit)

        if limit < 1:
            raise ValueError("limit must be at least 1.")

        threshold = (
            RETRIEVAL_SCORE_THRESHOLD
            if score_threshold is None
            else float(score_threshold)
        )
        threshold = threshold if threshold > 0 else None

        scope = [name for name in (documents or []) if name]

        timings: dict[str, float] = {}

        started = perf_counter()
        vector = self.embed_query(question)
        timings["embed_seconds"] = perf_counter() - started

        started = perf_counter()
        points, filter_mode = self._search_points(
            vector,
            limit,
            scope,
            threshold,
        )
        timings["search_seconds"] = perf_counter() - started

        candidates = self._eligible_candidates(points)[:limit]

        for rank, candidate in enumerate(candidates, 1):
            candidate["rank"] = rank

        # Keep dense candidates untouched for existing downstream consumers.
        rerank_candidates = select_rerank_pool(
            candidates,
            pool_size=min(40, len(candidates)),
            per_document_cap=12,
        )

        started = perf_counter()
        reranked_candidates = self.reranker.rerank(
            question,
            rerank_candidates,
        )
        timings["rerank_seconds"] = perf_counter() - started

        top_score = candidates[0]["score"] if candidates else 0.0
        second = candidates[1]["score"] if len(candidates) > 1 else 0.0

        report = {
            # Existing dense evidence contract: do not replace this.
            "candidates": candidates,

            # Separate CrossEncoder diagnostics and ranked candidates.
            "rerank_candidates": rerank_candidates,
            "reranked_candidates": reranked_candidates,
            "reranker_status": self.reranker.last_status,
            "reranker_error": self.reranker.last_error,
            "dense_count": len(candidates),
            "rerank_pool_count": len(rerank_candidates),

            "scope": scope,
            "filter_mode": filter_mode,
            "limit": limit,
            "score_threshold": threshold,
            "returned": len(candidates),
            "empty": not candidates,
            "top_score": top_score,
            "score_gap": top_score - second,
            "timings": {
                key: round(value, 4) for key, value in timings.items()
            },
        }

        if LOG_TIMINGS:
            logger.info(
                "semantic_search returned=%d filter=%s "
                "embed=%.3fs search=%.3fs",
                len(candidates),
                filter_mode,
                timings["embed_seconds"],
                timings["search_seconds"],
            )

        return report

    # ------------------------------------------------------------
    # Original retrieval + expansion (unchanged behaviour)
    # ------------------------------------------------------------

    def search(
        self,
        question: str,
        top_k: int = TOP_K,
    ) -> list[dict[str, Any]]:
        if not question or not question.strip():
            raise ValueError("Question cannot be empty.")

        if top_k < 1:
            raise ValueError("top_k must be at least 1.")

        vector = self.embed_query(question)

        # Retrieve a wider semantic candidate pool.
        # Relationship expansion may add sibling records.
        limit = min(max(top_k * 4, 20), 50)

        candidates = self._eligible_candidates(
            self._query(vector, limit)
        )

        intent = infer_question_intent(question)
        expansion_info = {"expanded": False}

        if RELATIONSHIP_EXPANSION_ENABLED:
            expanded, expansion_info = self.expander.expand(
                question=question,
                candidates=candidates,
                intent=intent,
                enumerate_all=asks_for_all(question),
            )
        else:
            expanded = candidates

        result = reconstruct_evidence(
            expanded,
            intent,
        )

        # Keep semantic matches ahead of expansion-only records
        # when scores are equal. Do not truncate expanded evidence.
        result.sort(
            key=lambda item: (
                float(item.get("score", 0.0)),
                not bool(
                    item.get("metadata", {}).get(
                        "expansion_added",
                        False,
                    )
                ),
            ),
            reverse=True,
        )

        for rank, item in enumerate(result, 1):
            item["rank"] = rank

            metadata = item.get("metadata")

            if not isinstance(metadata, dict):
                metadata = {}
                item["metadata"] = metadata

            metadata.setdefault(
                "retrieval_intent",
                intent,
            )

            metadata.setdefault(
                "expansion",
                expansion_info,
            )

        return result

    def load_context_records(self) -> list[dict[str, Any]]:
        """
        Read all Qdrant payloads for relationship-aware context expansion.

        Read-only operation:
        - Does not create or update vectors.
        - Does not modify the collection.
        - Uses pagination to retrieve all available points.
        """

        print("Loading Qdrant records for context expansion...")

        records: list[dict[str, Any]] = []
        offset = None
        page_size = 256

        while True:
            points, next_offset = self.client.scroll(
                collection_name=QDRANT_COLLECTION,
                limit=page_size,
                offset=offset,
                with_payload=True,
                with_vectors=False,
            )

            for point in points:
                payload = dict(point.payload or {})

                text = None

                for field in (
                    "text",
                    "chunk_text",
                    "content",
                    "page_content",
                    "embedding_text",
                ):
                    value = payload.get(field)

                    if isinstance(value, str) and value.strip():
                        text = value.strip()
                        break

                if not text:
                    continue

                metadata = dict(payload.get("metadata") or {})

                if not isinstance(metadata, dict):
                    metadata = {}

                record = dict(payload)
                record["text"] = text
                record["metadata"] = metadata
                record["qdrant_point_id"] = str(point.id)

                # Preserve the original chunk identity.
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
            f"Context records loaded: {len(records)} "
            f"from {QDRANT_COLLECTION}"
        )

        return records

    def close(self):
        self.client.close()
