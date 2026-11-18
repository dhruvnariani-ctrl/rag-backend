"""Cohere API reranking for the isolated /answer_v2 pipeline.

Uses the existing candidate text-pruning and dense-order helpers, but never
loads a local CrossEncoder. Failures explicitly fall back to dense order.
"""
from __future__ import annotations

import logging
import math
import os
from copy import deepcopy
from typing import Any

from reranker import Reranker

logger = logging.getLogger("rag.cohere_reranker")


class CohereReranker:
    def __init__(
        self,
        cohere_client,
        model_name: str | None = None,
        enabled: bool | None = None,
    ) -> None:
        if cohere_client is None:
            raise ValueError("A Cohere client is required for CohereReranker.")

        self.client = cohere_client
        self.model_name = (
            model_name
            or os.getenv("V2_COHERE_RERANK_MODEL", "rerank-v5.0-pro")
        ).strip()
        self.enabled = (
            enabled if enabled is not None
            else os.getenv("V2_COHERE_RERANK_ENABLED", "true").strip().lower()
            in {"1", "true", "yes", "on"}
        )
        self.last_status = "not_run"
        self.last_error: str | None = None

    @staticmethod
    def _scoring_text(candidate: dict[str, Any]) -> str:
        return Reranker._scoring_text(candidate)

    @staticmethod
    def _dense_order(candidates: list[dict[str, Any]]) -> list[dict[str, Any]]:
        return Reranker._dense_order(candidates)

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

        logger.warning("Cohere reranker fallback: %s", reason)
        return result

    @staticmethod
    def _result_value(item: Any, key: str):
        if isinstance(item, dict):
            return item.get(key)
        return getattr(item, key, None)

    def rerank(
        self,
        question: str,
        candidates: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        """Return copied candidates in Cohere relevance order."""
        self.last_error = None

        if not candidates:
            self.last_status = "empty"
            return []

        originals = deepcopy(candidates)

        if not question or not question.strip():
            return self._fallback(originals, "empty question")

        if not self.enabled:
            return self._fallback(originals, "Cohere reranking disabled")

        try:
            documents = [
                self._scoring_text(candidate)
                for candidate in originals
            ]

            if any(not document.strip() for document in documents):
                raise ValueError(
                    "At least one candidate has no usable text after pruning."
                )

            response = self.client.rerank(
                model=self.model_name,
                query=question.strip(),
                documents=documents,
                top_n=len(documents),
            )

            raw_results = getattr(response, "results", None)
            if raw_results is None and isinstance(response, dict):
                raw_results = response.get("results")

            if raw_results is None:
                raise ValueError("Cohere response contains no results.")

            raw_results = list(raw_results)
            if len(raw_results) != len(originals):
                raise ValueError(
                    f"Expected {len(originals)} rerank results, "
                    f"received {len(raw_results)}."
                )

            indexed_results = []
            seen_indices = set()

            for item in raw_results:
                index = self._result_value(item, "index")
                score = self._result_value(item, "relevance_score")

                if isinstance(index, bool) or not isinstance(index, int):
                    raise ValueError(f"Invalid Cohere result index: {index!r}")

                if index < 0 or index >= len(originals):
                    raise ValueError(f"Cohere result index out of range: {index}")

                if index in seen_indices:
                    raise ValueError(f"Duplicate Cohere result index: {index}")

                try:
                    score = float(score)
                except (TypeError, ValueError):
                    raise ValueError(
                        f"Invalid Cohere relevance score: {score!r}"
                    )

                if not math.isfinite(score) or not 0.0 <= score <= 1.0:
                    raise ValueError(
                        f"Cohere relevance score outside [0, 1]: {score!r}"
                    )

                seen_indices.add(index)
                indexed_results.append((index, score))

            if len(seen_indices) != len(originals):
                raise ValueError("Cohere did not return a score for every candidate.")

            # Sort locally as a defensive measure; preserve stable input order
            # for tied scores.
            indexed_results.sort(key=lambda item: (-item[1], item[0]))

            result = []
            for rank, (index, score) in enumerate(indexed_results, 1):
                candidate = originals[index]
                candidate["rerank_score"] = score
                candidate["rerank_rank"] = rank
                candidate["rerank_status"] = "ok"
                result.append(candidate)

            self.last_status = "ok"
            return result

        except Exception as exc:
            reason = f"{type(exc).__name__}: {exc}"
            return self._fallback(originals, reason)
