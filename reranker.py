
"""Lazy CrossEncoder reranking for document-agnostic RAG candidates.

Dense candidate fields are preserved. CrossEncoder scores and ranks are added.
Any loading/scoring failure explicitly falls back to dense order.
"""

from __future__ import annotations

import logging
import os
from copy import deepcopy
from typing import Any

from schema_discovery import get_relationships, scalar_fields
from text_pruner import prune_lines

logger = logging.getLogger("rag.reranker")


class Reranker:
    def __init__(
        self,
        model_name: str | None = None,
        batch_size: int | None = None,
        enabled: bool | None = None,
    ) -> None:
        self.model_name = (
            model_name or os.getenv(
                "RERANKER_MODEL", "BAAI/bge-reranker-base"
            )
        )
        self.batch_size = max(
            1,
            int(batch_size or os.getenv("RERANK_BATCH", "16")),
        )
        self.enabled = (
            enabled if enabled is not None
            else os.getenv("RERANKER_ENABLED", "true").lower()
            in {"1", "true", "yes", "on"}
        )

        self._model = None
        self._load_attempted = False
        self.last_status = "not_run"
        self.last_error: str | None = None

    def _load_model(self):
        """Load the CrossEncoder once, only when reranking is requested."""
        if self._load_attempted:
            return self._model

        self._load_attempted = True

        try:
            from sentence_transformers import CrossEncoder

            self._model = CrossEncoder(self.model_name)
        except Exception as exc:
            self.last_error = f"{type(exc).__name__}: {exc}"
            logger.warning(
                "Reranker model load failed (%s): %s. "
                "Falling back to dense order.",
                self.model_name,
                self.last_error,
            )
            self._model = None

        return self._model

    @staticmethod
    def _scoring_text(candidate: dict[str, Any]) -> str:
        """Prepare text using the same relationship pruning as ContextAssembler."""
        raw_text = candidate.get("text") or ""
        lines = [
            line.strip()
            for line in str(raw_text).splitlines()
            if line.strip()
        ]

        edge_keys = {
            str(key).lower()
            for relationship in get_relationships(candidate)
            for key in relationship
        }

        id_values = {
            str(value)
            for key, value in scalar_fields(candidate).items()
            if key.endswith("_id") and value not in (None, "")
        }

        kept, _removed = prune_lines(lines, edge_keys, id_values)
        return "\n".join(kept).strip()

    @staticmethod
    def _dense_order(candidates: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Restore original dense order using dense rank, then input order."""
        indexed = list(enumerate(candidates))

        def key(item):
            index, candidate = item
            rank = candidate.get("rank")
            try:
                rank = float(rank)
            except (TypeError, ValueError):
                rank = float("inf")
            return rank, index

        return [candidate for _, candidate in sorted(indexed, key=key)]

    def _fallback(
        self,
        candidates: list[dict[str, Any]],
        reason: str,
    ) -> list[dict[str, Any]]:
        self.last_status = "fallback"
        self.last_error = reason

        result = self._dense_order(candidates)
        for rank, candidate in enumerate(result, 1):
            candidate["rerank_score"] = None
            candidate["rerank_rank"] = rank
            candidate["rerank_status"] = "fallback"

        logger.warning("Reranker fallback: %s", reason)
        return result

    def rerank(
        self,
        question: str,
        candidates: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        """Return copied candidates in CrossEncoder order.

        Original dense score/rank and all other fields are preserved.
        """
        self.last_error = None

        if not candidates:
            self.last_status = "empty"
            return []

        if not question or not question.strip():
            return self._fallback(candidates, "empty question")

        # Do not mutate caller-owned candidate dictionaries.
        originals = deepcopy(candidates)

        if not self.enabled:
            return self._fallback(originals, "reranking disabled")

        model = self._load_model()
        if model is None:
            return self._fallback(
                originals,
                self.last_error or "model unavailable",
            )

        try:
            pairs = [
                [question.strip(), self._scoring_text(candidate)]
                for candidate in originals
            ]

            scores = model.predict(
                pairs,
                batch_size=self.batch_size,
                show_progress_bar=False,
            )

            scores = list(scores)
            if len(scores) != len(originals):
                raise ValueError(
                    f"Expected {len(originals)} scores, got {len(scores)}"
                )

            indexed = list(enumerate(zip(originals, scores)))

            def key(item):
                index, (_, score) = item
                return -float(score), index

            indexed.sort(key=key)

            result = []
            for rank, (_, (candidate, score)) in enumerate(indexed, 1):
                candidate["rerank_score"] = float(score)
                candidate["rerank_rank"] = rank
                candidate["rerank_status"] = "ok"
                result.append(candidate)

            self.last_status = "ok"
            return result

        except Exception as exc:
            reason = f"{type(exc).__name__}: {exc}"
            return self._fallback(originals, reason)
