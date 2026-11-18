"""Semantic relevance matching for stored image OCR.

Scores every eligible OCR candidate; threshold/top-k selection is a separate step.
No image embedding search or Qdrant modification.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Callable, Sequence

EmbedQuery = Callable[[str], Sequence[float]]
EmbedDocument = Callable[[str], Sequence[float]]


@dataclass(frozen=True)
class OCRCandidate:
    asset_id: str
    document: str
    chunk_ids: tuple[str, ...]
    text: str


@dataclass(frozen=True)
class OCRMatch:
    asset_id: str
    document: str
    chunk_ids: tuple[str, ...]
    semantic_score: float
    lexical_score: float
    combined_score: float
    ocr_text: str


@dataclass
class SemanticOCRMatcher:
    embed_query: EmbedQuery
    embed_document: EmbedDocument
    min_semantic_score: float = 0.65
    lexical_weight: float = 0.10
    # 0 means unlimited accepted OCR matches; scoring still evaluates all candidates.
    max_matches: int = 0
    min_lexical_score: float = 0.50
    _embedding_cache: dict[str, tuple[float, ...]] = field(
        default_factory=dict, init=False, repr=False
    )

    @staticmethod
    def _normalize(vector: Sequence[float]) -> tuple[float, ...]:
        values = tuple(float(x) for x in vector)
        if not values:
            raise ValueError("Embedding cannot be empty")
        if not all(math.isfinite(x) for x in values):
            raise ValueError("Embedding contains NaN or infinite values")
        norm = math.sqrt(sum(x * x for x in values))
        if not math.isfinite(norm) or norm <= 1e-8:
            raise ValueError("Embedding has an invalid or zero norm")
        return tuple(x / norm for x in values)

    @staticmethod
    def _cosine_normalized(left: Sequence[float], right: Sequence[float]) -> float:
        if len(left) != len(right):
            raise ValueError("Embedding dimensions do not match")
        return sum(a * b for a, b in zip(left, right))

    _STOPWORDS = {
        "a", "an", "and", "are", "as", "at", "be", "by", "do", "does",
        "for", "from", "how", "in", "is", "it", "of", "on", "or", "the",
        "this", "to", "what", "when", "where", "which", "who", "why",
        "with", "mean", "means", "show", "shown", "tell", "me",
    }

    @classmethod
    def _tokens(cls, text: str) -> set[str]:
        tokens = set(re.findall(r"[a-z0-9]+", text.lower()))
        normalized = set()
        for token in tokens:
            if token in cls._STOPWORDS:
                continue
            # Lightweight plural normalization (symbols -> symbol, warnings -> warning).
            if len(token) > 4 and token.endswith("ies"):
                token = token[:-3] + "y"
            elif len(token) > 3 and token.endswith("s") and not token.endswith(("ss", "us", "is")):
                token = token[:-1]
            normalized.add(token)
        return normalized

    @classmethod
    def _lexical_score(cls, query: str, ocr: str) -> float:
        q, d = cls._tokens(query), cls._tokens(ocr)
        return len(q & d) / len(q) if q else 0.0

    def _ocr_embedding(self, text: str) -> tuple[float, ...]:
        cached = self._embedding_cache.get(text)
        if cached is not None:
            return cached
        vector = self._normalize(self.embed_document(text))
        self._embedding_cache[text] = vector
        return vector

    def score_all(
        self, question: str, candidates: Sequence[OCRCandidate]
    ) -> list[OCRMatch]:
        """Score every candidate with OCR text and source chunk links.

        This intentionally does not apply the relevance threshold or top-k.
        The returned list therefore makes below-threshold scores inspectable.
        """
        if not question.strip():
            return []
        query_vector = self._normalize(self.embed_query(question))
        scored: list[OCRMatch] = []
        for candidate in candidates:
            text = candidate.text.strip()
            if not text:
                continue
            semantic = self._cosine_normalized(
                query_vector, self._ocr_embedding(text)
            )
            lexical = self._lexical_score(question, text)
            combined = semantic + self.lexical_weight * lexical
            scored.append(OCRMatch(
                asset_id=candidate.asset_id,
                document=candidate.document,
                chunk_ids=candidate.chunk_ids,
                semantic_score=semantic,
                lexical_score=lexical,
                combined_score=combined,
                ocr_text=text,
            ))
        scored.sort(key=lambda item: item.combined_score, reverse=True)
        return scored

    def select_matches(self, scored: Sequence[OCRMatch]) -> list[OCRMatch]:
        """Apply threshold and max_matches only after all candidates are scored."""
        eligible = [
            item for item in scored
            if (
                item.semantic_score >= self.min_semantic_score
                or item.lexical_score >= self.min_lexical_score
            )
        ]
        eligible.sort(key=lambda item: item.combined_score, reverse=True)
        return eligible if self.max_matches <= 0 else eligible[: self.max_matches]

    def match(
        self, question: str, candidates: Sequence[OCRCandidate]
    ) -> list[OCRMatch]:
        """Backward-compatible thresholded/top-k matching API."""
        return self.select_matches(self.score_all(question, candidates))

    def retrieval_seeds(
        self, matches: Sequence[OCRMatch]
    ) -> list[tuple[str, str]]:
        """Return exact (document, chunk_id) source seeds."""
        seeds: list[tuple[str, str]] = []
        seen: set[tuple[str, str]] = set()
        for match in matches:
            for chunk_id in match.chunk_ids:
                key = (match.document, chunk_id)
                if key not in seen:
                    seen.add(key)
                    seeds.append(key)
        return seeds
