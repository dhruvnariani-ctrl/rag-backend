"""Evidence router for /answer_v2: text_only | image_only | text_and_image.

Decides which kinds of evidence answer a question. It uses only scores and
question terms passed in; it names no document, field, image or domain word.

SHADOW MODE: this module only reports a decision. Nothing in the answer path
changes because of it until the thresholds are calibrated on real questions.

Signals (all supplied by the caller):
* text_best    cross-encoder score of the best independent text chunk
* images       top OCR candidates with their cross-encoder score
* terms        the question's content terms
* visual       question wording that refers to something visual (a hint:
               it lowers the image threshold, it never decides alone)

The cross-encoder is used because it judges whether a passage answers the
question; embedding cosines are compressed into a narrow band and a shared
word alone can look relevant.
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass
from typing import Any, Iterable, Sequence

_WORD = re.compile(r"[a-z0-9]+")

DEFAULT_VISUAL_TERMS = (
    "image,images,figure,figures,diagram,picture,photo,screenshot,"
    "illustration,drawing,shown,screen,panel,button,icon,symbol,label"
)


def _stem(token: str) -> str:
    return token[:-1] if len(token) > 3 and token.endswith("s") else token


def tokens(text: str) -> set[str]:
    return {_stem(t) for t in _WORD.findall((text or "").lower())}


def question_terms(keywords: Iterable[str] | None) -> list[str]:
    """Content terms of the question, stemmed, in order, without repeats."""
    seen: list[str] = []

    for keyword in keywords or []:
        term = _stem(str(keyword).lower().strip())

        if len(term) >= 3 and term not in seen:
            seen.append(term)

    return seen


def covered_terms(terms: Sequence[str], text: str) -> list[str]:
    """Terms found in text: exact stem, or a shared 5-letter prefix."""
    found = tokens(text)
    prefixes = {t[:5] for t in found if len(t) >= 5}

    return [
        term
        for term in terms
        if term in found or (len(term) >= 5 and term[:5] in prefixes)
    ]


def visual_hint(question: str, vocabulary: Iterable[str]) -> bool:
    words = tokens(question)

    return any(_stem(v.strip().lower()) in words for v in vocabulary if v.strip())


@dataclass(frozen=True)
class RouterSettings:
    # Calibrated on 9 labelled runs of ONE document; re-check these when
    # more documents and questions are available.
    #
    # Image side: cross-encoder scores for OCR are bimodal. Unrelated images
    # scored <= 0.0015 and related ones >= 0.035, so a small absolute floor
    # separates them. Among related images only those within image_ratio of
    # the best one are kept (drops a neighbouring, less relevant image).
    image_min: float = 0.02
    image_ratio: float = 0.40
    # A visual word in the question ("diagram", "button", ...) lowers the
    # image floor by this factor. It never makes an image relevant alone.
    visual_factor: float = 0.50
    # Text side: scores are NOT reliable at the low end (answer chunks
    # scored 0.017 and 0.098 while an unrelated one scored 0.229), so text
    # is only ruled out when an image clearly explains the question.
    text_strong: float = 0.50
    text_weak: float = 0.30
    image_top_k: int = 5
    visual_terms: tuple[str, ...] = tuple(DEFAULT_VISUAL_TERMS.split(","))

    @classmethod
    def from_env(cls) -> "RouterSettings":
        raw = os.getenv("ROUTER_VISUAL_TERMS", DEFAULT_VISUAL_TERMS)

        return cls(
            image_min=float(os.getenv("ROUTER_IMAGE_MIN", "0.02")),
            image_ratio=float(os.getenv("ROUTER_IMAGE_RATIO", "0.40")),
            visual_factor=float(os.getenv("ROUTER_VISUAL_FACTOR", "0.50")),
            text_strong=float(os.getenv("ROUTER_TEXT_STRONG", "0.50")),
            text_weak=float(os.getenv("ROUTER_TEXT_WEAK", "0.30")),
            image_top_k=int(os.getenv("ROUTER_IMAGE_TOP_K", "5")),
            visual_terms=tuple(x.strip() for x in raw.split(",") if x.strip()),
        )


def route_evidence(
    *,
    text_best: float | None,
    text_texts: Sequence[str],
    images: Sequence[dict[str, Any]],
    terms: Sequence[str],
    visual: bool,
    settings: RouterSettings | None = None,
) -> dict[str, Any]:
    """Return the routing decision and every signal behind it.

    images: dicts with asset_id, document, rerank_score (float or None),
            semantic_score, lexical_score, ocr_text.

    Rules:
    1. No image clears the floor            -> text_only. (Missing evidence
       is left to the existing validator and the model's NOT_ENOUGH reply;
       the router never answers "nothing found" from a text score alone.)
    2. An image clears it and text is strong -> text_and_image.
    3. An image clears it, text is weak, and the image covers question terms
       the text does not                     -> image_only.
    4. Otherwise                             -> text_and_image.
    """
    s = settings or RouterSettings()

    scored = [i for i in images if i.get("rerank_score") is not None]
    scored.sort(key=lambda i: -float(i["rerank_score"]))

    image_best = float(scored[0]["rerank_score"]) if scored else None
    floor = s.image_min * (s.visual_factor if visual else 1.0)
    image_relevant = image_best is not None and image_best >= floor

    cutoff = max(floor, (image_best or 0.0) * s.image_ratio)
    relevant_images = (
        [i for i in scored if float(i["rerank_score"]) >= cutoff]
        if image_relevant
        else []
    )

    text_terms = covered_terms(terms, " ".join(text_texts))
    image_terms = covered_terms(
        terms, " ".join(str(i.get("ocr_text") or "") for i in relevant_images)
    )
    image_only_terms = [t for t in image_terms if t not in text_terms]
    text_only_terms = [t for t in text_terms if t not in image_terms]

    text_strong = text_best is not None and text_best >= s.text_strong
    text_weak = text_best is None or text_best < s.text_weak

    if text_best is None and not scored:
        mode, reason = "unknown", "no_cross_encoder_scores"
    elif not image_relevant:
        mode, reason = "text_only", "no_relevant_image"
    elif text_strong:
        mode, reason = "text_and_image", "image_relevant_text_strong"
    elif image_only_terms and text_weak:
        mode, reason = "image_only", "image_covers_terms_text_lacks"
    else:
        mode, reason = "text_and_image", "image_relevant_text_not_ruled_out"

    return {
        "shadow": True,
        "mode": mode,
        "reason": reason,
        "image_relevant": image_relevant,
        "text_best": text_best,
        "image_best": image_best,
        "visual_hint": visual,
        "thresholds": {
            "image_floor_effective": round(floor, 4),
            "image_cutoff": round(cutoff, 4),
            "image_ratio": s.image_ratio,
            "text_strong": s.text_strong,
            "text_weak": s.text_weak,
        },
        "relevant_images": [
            {"document": i.get("document"), "asset_id": i.get("asset_id")}
            for i in relevant_images
        ],
        "images_scored": [
            {
                "document": i.get("document"),
                "asset_id": i.get("asset_id"),
                "rerank_score": i.get("rerank_score"),
                "semantic_score": i.get("semantic_score"),
                "lexical_score": i.get("lexical_score"),
                "ocr_preview": str(i.get("ocr_text") or "")[:120],
            }
            for i in scored
        ],
        "terms": list(terms),
        "text_terms_covered": text_terms,
        "image_terms_covered": image_terms,
        # What each side explains that the other does not.
        "image_only_terms": image_only_terms,
        "text_only_terms": text_only_terms,
    }
