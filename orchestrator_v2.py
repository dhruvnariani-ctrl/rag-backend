"""Experimental /answer_v2 OCR-aware retrieval wrapper.

Keeps the original Orchestrator and Retriever pipeline intact. OCR matches
add exact linked source-chunk seeds before the existing relationship graph
expansion; assembly, validation, citations, and image resolution are unchanged.
"""
from __future__ import annotations

import logging
import os
import re
from time import perf_counter
from typing import Any

from image_ocr_candidate import load_ocr_candidates
from ocr_relevance import SemanticOCRMatcher
from query_analyzer import analyze_query
import answer_recovery as recovery
from completeness import (
    assess_retrieval,
    public_clarification,
    validate_context,
)
from evidence_router import (
    RouterSettings,
    question_terms,
    route_evidence,
    visual_hint,
)
from orchestrator import (
    Answer,
    Orchestrator,
    build_from_config,
    ANSWER_SYSTEM,
    MERGE_SYSTEM,
    NOT_ENOUGH,
    _evidence_prompt,
    _merge_prompt,
    _cited_numbers,
    _evidence_assembly_metrics,
    _invalid_citations,
    _resolve_reference_images,
    _resolve_followup,
)

logger = logging.getLogger("rag.orchestrator_v2")

# Base URL the browser uses to load /images/{asset_id}.
IMAGE_URL_BASE = os.getenv("IMAGE_URL_BASE", "http://127.0.0.1:8000").rstrip("/")


def _lap(started: float) -> float:
    """Return elapsed seconds since a perf_counter() timestamp."""
    return perf_counter() - started

DEFAULT_IMAGE_COLLECTION = "rag_images_clip_v1"


_WORD_RE = re.compile(r"[a-z0-9]+", re.I)
_STOP_WORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from",
    "how", "in", "is", "it", "of", "on", "or", "the", "to", "what",
    "which", "why", "with", "where", "when", "does", "do", "show", "tell",
}


def _normal_term(term: str) -> str:
    term = term.lower().strip()
    # Keep irregular plurals such as "axes" distinct; only regular suffixes below.
    if term.endswith("ies") and len(term) > 4:
        return term[:-3] + "y"
    if term.endswith("s") and not term.endswith(("ss", "us", "is")) and len(term) > 3:
        return term[:-1]
    return term


def grounded_terms(question: str, ocr_text: str) -> list[str]:
    """Question content terms that occur in OCR (including simple plurals)."""
    q_terms = [_normal_term(x) for x in _WORD_RE.findall(question or "")]
    o_terms = {_normal_term(x) for x in _WORD_RE.findall(ocr_text or "")}
    found = []
    for raw, norm in zip(_WORD_RE.findall(question or ""), q_terms):
        # Match on a simple singularized form, but preserve the user's exact
        # question term in the returned grounding evidence (e.g. "labels").
        output_term = raw.lower()
        if norm not in _STOP_WORDS and len(norm) >= 3 and norm in o_terms and output_term not in found:
            found.append(output_term)
    return found


def _candidate_uid(candidate: Any) -> tuple[str, str] | None:
    if not isinstance(candidate, dict):
        return None
    payload = candidate.get("payload") if isinstance(candidate.get("payload"), dict) else {}
    metadata = candidate.get("metadata") if isinstance(candidate.get("metadata"), dict) else {}
    doc = (candidate.get("document") or candidate.get("doc_key") or payload.get("document")
           or payload.get("doc_key") or metadata.get("document") or metadata.get("doc_key") or "")
    chunk = (candidate.get("source_chunk_id") or candidate.get("chunk_id") or candidate.get("chunk_uid")
             or payload.get("source_chunk_id") or payload.get("chunk_id") or metadata.get("chunk_id") or "")
    doc, chunk = str(doc).strip(), str(chunk).strip()
    if not chunk:
        return None
    if not doc and ":" in chunk:
        doc, chunk = chunk.split(":", 1)
    return doc.casefold(), chunk.casefold()


def inject_ocr_seeds(dense_candidates, ocr_seeds, question, *, max_inject=None,
                      max_injected=None, insertion_index=2):
    """Inject grounded OCR-linked candidates while preserving dense ordering."""
    dense = [dict(x) for x in (dense_candidates or [])]
    seeds = [dict(x) for x in (ocr_seeds or [])]
    cap = max_injected if max_injected is not None else max_inject
    cap = None if cap is None else max(0, int(cap))
    boundary = min(max(0, int(insertion_index)), len(dense))
    info = {"injected": [], "injected_chunk_ids": [], "skipped": [], "promoted": [],
            "grounded": {}, "insertion_index": boundary, "max_inject": cap}
    def skip(seed, why, **extra):
        item = {"chunk_id": seed.get("chunk_id") or seed.get("source_chunk_id"),
                "asset_id": seed.get("ocr_asset_id") or seed.get("asset_id"),
                "why": why, "reason": why}
        item.update(extra); info["skipped"].append(item)
    dense_positions = {}
    for i, item in enumerate(dense):
        key = _candidate_uid(item)
        if key: dense_positions.setdefault(key, i)
    accepted, accepted_keys = [], set()
    for seed in seeds:
        label = str(seed.get("chunk_id") or seed.get("source_chunk_id") or "")
        ocr = str(seed.get("ocr_text") or seed.get("ocr_text_full") or seed.get("text") or "")
        terms = grounded_terms(question, ocr)
        key = _candidate_uid(seed)
        info["grounded"][label or str(seed.get("asset_id") or "unknown")] = terms
        if not key:
            skip(seed, "missing_identity"); continue
        if not terms:
            skip(seed, "not_grounded"); continue
        if key in dense_positions:
            idx = dense_positions[key]
            skip(seed, "already_seeded")
            if idx >= max(boundary, 5):
                promoted = dense.pop(idx); dense.insert(boundary, promoted); boundary += 1
                info["promoted"].append(label)
                info["injected"].append(label); info["injected_chunk_ids"].append(label)
                dense_positions = {_candidate_uid(x): j for j,x in enumerate(dense) if _candidate_uid(x)}
            continue
        if key in accepted_keys:
            skip(seed, "already_seeded"); continue
        if cap is not None and len(accepted) >= cap:
            skip(seed, "cap"); continue
        seed["ocr_seed"] = True; seed["grounded_terms"] = terms; seed["ocr_grounded_terms"] = terms
        accepted.append(seed); accepted_keys.add(key)
        info["injected"].append(label); info["injected_chunk_ids"].append(label)
    merged = dense[:boundary] + accepted + dense[boundary:]
    info["insertion_index"] = boundary
    info["candidate_count_before"] = len(dense_candidates or [])
    info["candidate_count_after"] = len(merged)
    return merged, info


class OCRSeedAugmentingRetriever:
    """Transparent Retriever proxy that supplements semantic seeds with OCR."""

    def __init__(
        self,
        retriever: Any,
        graph: Any,
        image_client: Any = None,
        *,
        image_collection: str | None = None,
        min_semantic_score: float | None = None,
        lexical_weight: float | None = None,
        max_matches: int | None = None,
        document_prefix: str | None = None,
        inject: bool = True,
        max_inject: int | None = None,
        insertion_index: int = 2,
    ):
        self.base = retriever
        self.inject = bool(inject)
        self.max_inject = max_inject
        self.insertion_index = int(insertion_index)
        self.graph = graph
        self.image_client = image_client or getattr(retriever, "client", None)
        self.image_collection = (
            image_collection
            or os.getenv("OCR_IMAGE_COLLECTION", DEFAULT_IMAGE_COLLECTION)
        )
        self.document_prefix = (
            document_prefix
            if document_prefix is not None
            else os.getenv("OCR_DOCUMENT_PREFIX", "passage: ")
        )
        self.min_semantic_score = float(
            min_semantic_score
            if min_semantic_score is not None
            else os.getenv("OCR_MIN_SEMANTIC_SCORE", "0.65")
        )
        self.lexical_weight = float(
            lexical_weight
            if lexical_weight is not None
            else os.getenv("OCR_LEXICAL_WEIGHT", "0.10")
        )
        self.max_matches = int(
            max_matches
            if max_matches is not None
            else os.getenv("OCR_MAX_MATCHES", "5")
        )
        self._ocr_candidates = None
        self._candidate_load_error: str | None = None

        # Reuse the existing E5 model instance; never load a second model.
        self.matcher = SemanticOCRMatcher(
            embed_query=self.base.embed_query,
            embed_document=self._embed_document,
            min_semantic_score=self.min_semantic_score,
            lexical_weight=self.lexical_weight,
            max_matches=self.max_matches,
        )

    def __getattr__(self, name: str) -> Any:
        return getattr(self.base, name)

    def _embed_document(self, text: str):
        model_input = self.document_prefix + text.strip()
        embed_document = getattr(self.base, "embed_document", None)
        if callable(embed_document):
            return embed_document(model_input)

        # Compatibility for lightweight test doubles/older Retriever adapters.
        vector = self.base.model.encode(
            model_input,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )
        return vector

    def refresh_ocr_candidates(self) -> int:
        """Refresh OCR asset metadata (read-only Qdrant scroll)."""
        self._ocr_candidates = None
        self._candidate_load_error = None
        return len(self._load_candidates())

    def _load_candidates(self):
        if self._ocr_candidates is not None:
            return self._ocr_candidates
        if self.image_client is None:
            self._ocr_candidates = []
            self._candidate_load_error = "image Qdrant client unavailable"
            return self._ocr_candidates
        try:
            self._ocr_candidates = load_ocr_candidates(
                self.image_client,
                self.image_collection,
            )
        except Exception as exc:
            # OCR is optional: failure must not fail text retrieval/answering.
            logger.warning("OCR candidate loading failed: %s", exc)
            self._candidate_load_error = str(exc)
            self._ocr_candidates = []
        return self._ocr_candidates

    def _ocr_seed_candidates(self, question: str, scope: list[str] | None):
        started = perf_counter()
        candidates = self._load_candidates()
        if scope:
            wanted = {str(x).casefold() for x in scope}
            candidates = [
                item for item in candidates
                if item.document.casefold() in wanted
            ]

        matches = self.matcher.match(question, candidates)
        seeds: list[dict[str, Any]] = []
        seen: set[tuple[str, str]] = set()

        for match in matches:
            for document, chunk_id in self.matcher.retrieval_seeds([match]):
                key = (document, chunk_id)
                if key in seen:
                    continue
                seen.add(key)

                try:
                    record = self.graph.get(chunk_id, document)
                except Exception:
                    logger.exception(
                        "OCR source chunk lookup failed: %s / %s",
                        document, chunk_id,
                    )
                    continue
                if not record:
                    logger.debug(
                        "OCR source chunk is not in current graph: %s / %s",
                        document, chunk_id,
                    )
                    continue

                metadata = record.get("metadata")
                if not isinstance(metadata, dict):
                    metadata = {}
                seeds.append({
                    "rank": 0,
                    "score": float(match.combined_score),
                    "chunk_id": str(chunk_id),
                    "document": str(document),
                    "point_id": None,
                    "source_chunk_id": str(chunk_id),
                    "text": str(record.get("text") or record.get("content") or ""),
                    "ocr_text": str(match.ocr_text),
                    "metadata": dict(metadata),
                    "relationships": record.get("relationships") or [],
                    "image_assets": record.get("image_assets") or [],
                    "warnings": record.get("warnings") or [],
                    "ocr_seed": True,
                    "ocr_asset_id": match.asset_id,
                    "ocr_semantic_score": float(match.semantic_score),
                    "ocr_lexical_score": float(match.lexical_score),
                })

        return seeds, matches, round(perf_counter() - started, 4)

    def semantic_search(self, question: str, *args, **kwargs) -> dict[str, Any]:
        report = dict(self.base.semantic_search(question, *args, **kwargs))
        scope = kwargs.get("documents")
        if scope is None and len(args) >= 2: scope = args[1]
        scope = [x for x in (scope or []) if x]
        try:
            ocr_seeds, matches, elapsed = self._ocr_seed_candidates(question, scope)
        except Exception:
            logger.exception("OCR matching failed; continuing with dense retrieval")
            ocr_seeds, matches, elapsed = [], [], 0.0

        dense = list(report.get("candidates") or [])
        if self.inject:
            merged, injection = inject_ocr_seeds(
                dense, ocr_seeds, question, max_inject=self.max_inject,
                insertion_index=self.insertion_index,
            )
            report["candidates"] = merged
            # reranked list retains the dense reranker order and also carries OCR
            # source seeds for downstream priority handling.
            reranked = list(report.get("reranked_candidates") or [])
            existing = {_candidate_uid(x) for x in reranked if _candidate_uid(x)}
            for seed in ocr_seeds:
                uid = _candidate_uid(seed)
                if uid and uid not in existing:
                    reranked.append(seed); existing.add(uid)
            report["reranked_candidates"] = reranked
        else:
            injection = {"injected": [], "injected_chunk_ids": [], "skipped": [],
                        "promoted": [], "grounded": {}, "insertion_index": None,
                        "max_inject": self.max_inject}
            report["candidates"] = dense
        report["ocr_injection"] = injection
        report["ocr_injected_chunk_ids"] = list(injection.get("injected_chunk_ids", []))
        report["ocr_match_count"] = len(matches)
        report["ocr_seed_count"] = len(ocr_seeds)
        report["ocr_matches"] = [{"asset_id":m.asset_id,"document":m.document,
            "chunk_ids":list(m.chunk_ids),"semantic_score":m.semantic_score,
            "lexical_score":m.lexical_score,"combined_score":m.combined_score,
            "ocr_text":m.ocr_text} for m in matches]
        report["ocr_candidate_load_error"] = self._candidate_load_error
        report.setdefault("timings", {})["ocr_match_seconds"] = elapsed
        return report


def _v2_references(assembled, numbers):
    """Return cited refs with one authoritative number, without mutation."""
    result = []
    for number in numbers:
        reference = assembled.references.get(number)
        if reference is None:
            continue
        item = dict(reference)
        item["number"] = number
        result.append(item)
    return result


# ------------------------------------------------------------
# V2 PROMPT RULES FOR IMAGE (OCR) EVIDENCE
# Appended to ANSWER_SYSTEM only when OCR from an image is evidence.
# Generic: no document, subject or image names.
# ------------------------------------------------------------

IMAGE_EVIDENCE_RULES = """

IMAGE EVIDENCE:
Some evidence blocks are labelled IMAGE. They contain text that OCR read
from an image the user can see next to your answer. You never see the image
itself.
1. Treat this text as the words and numbers printed in the image, not as a
   description of the picture. Write "the image shows ..." or "as shown in
   the image [n]". Do not describe colours, shapes, positions, arrows or
   layout unless the OCR text itself states them.
2. Report numbers, labels and symbols exactly as they appear in the OCR
   text. Do not add units, symbols, tolerances or words that are not in it.
   If a value has no unit in the image text, say the unit is not shown in
   the extracted text. If a character looks like a recognition error (for
   example "+" where "+/-" is expected), quote it as written and note that
   it may be a recognition error.
3. OCR lines are in no guaranteed reading order. When the image text is a
   list of labels, give the labels as the answer ("the image labels these
   items: ...") without claiming which label belongs to which part of the
   picture.
4. If the image text does not contain the answer, say what the image text
   does show and that it does not answer the question. Do not fill the gap
   from general knowledge.
5. Cite image evidence by its number like any other evidence.
"""

IMAGE_ONLY_RULE = """
All evidence for this question comes from images. Start by making clear that
the information comes from the text shown in the image.
"""

IMAGE_AND_TEXT_RULE = """
Use the document text for explanations and procedures, and the image text for
the labels and values the image shows. If the two differ, state what each
source says; do not merge them.
"""


def _answer_system(ocr_only, has_ocr):
    """System prompt for generation; unchanged unless OCR is evidence."""
    if not has_ocr:
        return ANSWER_SYSTEM

    return (
        ANSWER_SYSTEM
        + IMAGE_EVIDENCE_RULES
        + (IMAGE_ONLY_RULE if ocr_only else IMAGE_AND_TEXT_RULE)
    )



def _v2_ocr_image_refs(references):
    """API-side image entries for OCR-cited images (no image search).

    Each entry carries a url, caption and the citation numbers it supports,
    so the UI can draw it. sent_to_llm is True: the OCR text of this image
    was part of the evidence the model saw.
    """
    out = []
    for ref in references:
        if ref.get("evidence_type") != "image_ocr":
            continue

        asset_id = str(ref.get("asset_id") or "").strip()

        if not asset_id:
            continue

        out.append({
            "asset_id": asset_id,
            "image_id": asset_id,
            "url": f"{IMAGE_URL_BASE}/images/{asset_id}",
            "document": ref.get("document"),
            "caption": ref.get("caption") or f"Image {asset_id}",
            "ref_numbers": [int(ref["number"])],
            "association": "independent_ocr_evidence",
            "association_verified": False,
            "association_type": "independent_ocr_evidence",
            "evidence_type": "image_ocr",
            "sent_to_llm": True,
        })
    return out


def _mark_display_only(images):
    """Images linked to cited text chunks are shown to the user but their
    content was never given to the model: sent_to_llm is False.

    Images whose OCR was used as evidence are marked True by
    _v2_ocr_image_refs / _merge_images.
    """
    marked = []

    for item in images or []:
        item = dict(item)
        item.setdefault("sent_to_llm", False)
        item.setdefault("evidence_type", "linked_display")
        marked.append(item)

    return marked


def _merge_images(existing, extra):
    """Add images by asset_id without duplicates; merge citation numbers.

    An image that is both linked to a cited chunk and used as OCR evidence
    appears once, marked as sent to the model.
    """
    merged = [dict(item) for item in existing]
    by_asset = {
        str(item.get("asset_id")): item
        for item in merged
        if item.get("asset_id")
    }

    for item in extra:
        key = str(item.get("asset_id"))
        current = by_asset.get(key)

        if current is None:
            copy = dict(item)
            merged.append(copy)
            by_asset[key] = copy
            continue

        numbers = {
            int(n)
            for n in (current.get("ref_numbers") or [])
            if str(n).isdigit()
        } | {
            int(n)
            for n in (item.get("ref_numbers") or [])
            if str(n).isdigit()
        }
        current["ref_numbers"] = sorted(numbers)
        current["sent_to_llm"] = True
        current["evidence_type"] = "image_ocr"

    return merged


def _shadow_route(engine, question, analysis, report):
    """Compute the evidence route. Never raises.

    Returns (route, images). The route is always logged and returned in
    verdict.metrics. It only controls the evidence when ROUTER_LIVE is on.
    """
    try:
        settings = RouterSettings.from_env()
        adapter = getattr(engine, "ocr_retriever", None)

        # Text side: independent chunks only (not chunks added from OCR links).
        reranked = [
            item for item in (report.get("reranked_candidates") or [])
            if isinstance(item, dict)
            and not item.get("ocr_seed")
            and item.get("rerank_status") == "ok"
            and item.get("rerank_score") is not None
        ]
        reranked.sort(key=lambda item: -float(item["rerank_score"]))

        text_best = float(reranked[0]["rerank_score"]) if reranked else None
        text_texts = [str(item.get("text") or "") for item in reranked[:3]]

        # Image side: top OCR candidates, judged by the same cross-encoder.
        images = []

        if adapter is not None:
            candidates = list(adapter._load_candidates())
            scope = {
                str(name).casefold()
                for name in (getattr(analysis, "document_scope", None) or [])
            }

            if scope:
                candidates = [
                    c for c in candidates if c.document.casefold() in scope
                ]

            top = adapter.matcher.score_all(question, candidates)[
                : settings.image_top_k
            ]

            scores: dict[tuple[str, str], Any] = {}
            reranker = getattr(adapter, "reranker", None)

            if reranker is not None and top:
                pool = [
                    {
                        "rank": index,
                        "text": match.ocr_text,
                        "asset_id": match.asset_id,
                        "document": match.document,
                    }
                    for index, match in enumerate(top, 1)
                ]

                for item in reranker.rerank(question, pool):
                    if item.get("rerank_status") == "ok":
                        scores[(item["document"], item["asset_id"])] = (
                            item.get("rerank_score")
                        )

            for match in top:
                images.append({
                    "document": match.document,
                    "asset_id": match.asset_id,
                    "rerank_score": scores.get((match.document, match.asset_id)),
                    "semantic_score": round(float(match.semantic_score), 4),
                    "lexical_score": round(float(match.lexical_score), 4),
                    "combined_score": round(float(match.combined_score), 4),
                    "linked_chunk_ids": list(match.chunk_ids),
                    "ocr_text": match.ocr_text,
                })

        route = route_evidence(
            text_best=text_best,
            text_texts=text_texts,
            images=images,
            terms=question_terms(getattr(analysis, "content_keywords", None)),
            visual=visual_hint(question, settings.visual_terms),
            settings=settings,
        )

        return route, images

    except Exception as exc:
        logger.exception("v2 route failed")
        return {"shadow": True, "mode": "error", "reason": str(exc)}, []


def _router_live() -> bool:
    return os.getenv("ROUTER_LIVE", "false").strip().lower() in (
        "1", "true", "yes", "on",
    )


def _router_ocr_matches(route, images):
    """OCR evidence items for the images the router judged relevant."""
    by_key = {
        (str(i.get("document")), str(i.get("asset_id"))): i for i in images
    }
    matches = []

    for chosen in route.get("relevant_images") or []:
        image = by_key.get((str(chosen.get("document")), str(chosen.get("asset_id"))))

        if not image or not str(image.get("ocr_text") or "").strip():
            continue

        matches.append({
            "asset_id": image["asset_id"],
            "document": image["document"],
            "ocr_text": image["ocr_text"],
            "semantic_score": image.get("semantic_score", 0.0),
            "lexical_score": image.get("lexical_score", 0.0),
            "combined_score": image.get("combined_score", 0.0),
            "chunk_ids": [],
        })

    return matches


def _asset_link_index(graph, client):
    """Which text chunks link to each image: {(document, asset_id): {chunk_id}}.

    Built from the links stored on the TEXT chunks (chunk -> image_assets),
    the same links that produce display images. The link stored on the image
    side is not used: it can name chunk ids that are not the ones retrieved.
    Returns None if it cannot be built, so the caller skips filtering.
    """
    if graph is None or client is None:
        return None

    try:
        from image_links import resolve_images_for_chunks

        chunks = []

        for document in graph.documents:
            records = graph._docs[document].records

            for record in records.values():
                chunks.append(dict(record))

        images = resolve_images_for_chunks(client, chunks, max_images=100000)

        return {
            (str(item.get("document")), str(item.get("asset_id"))): {
                str(chunk_id) for chunk_id in (item.get("chunk_ids") or [])
            }
            for item in images
        }

    except Exception:
        logger.exception("Could not build the image link index")
        return None


def _top_text_chunk_ids(report, ratio=0.5, limit=5):
    """The text chunks that best answer the question (cross-encoder order).

    Chunks within `ratio` of the best score, at most `limit`. The whole
    expanded evidence is not used: it also holds neighbouring chunks that
    do not answer the question. None when there are no reranker scores.
    """
    ranked = [
        item for item in (report.get("reranked_candidates") or [])
        if isinstance(item, dict)
        and not item.get("ocr_seed")
        and item.get("rerank_status") == "ok"
        and item.get("rerank_score") is not None
        and item.get("chunk_id")
    ]

    if not ranked:
        return None

    ranked.sort(key=lambda item: -float(item["rerank_score"]))
    best = float(ranked[0]["rerank_score"])

    return {
        str(item["chunk_id"])
        for item in ranked[:limit]
        if float(item["rerank_score"]) >= best * ratio
    }


# ------------------------------------------------------------
# RERANK SEED PROMOTION
# Seeds for graph expansion come in dense order. When the cross-encoder
# is confident about chunks that the dense order left outside the first
# seeds, those chunks are moved to the front, so they are expanded.
# Nothing changes when every confident chunk is already among the first
# seeds. RERANK_SEED_PROMOTION=false turns it off.
# ------------------------------------------------------------

def _promotion_enabled() -> bool:
    return os.getenv("RERANK_SEED_PROMOTION", "true").strip().lower() not in (
        "0", "false", "no", "off",
    )


def _rerank_winners(report):
    """Confident cross-encoder winners, best first (reranker items)."""
    ranked = [
        item for item in (report.get("reranked_candidates") or [])
        if isinstance(item, dict)
        and not item.get("ocr_seed")
        and item.get("rerank_status") == "ok"
        and item.get("rerank_score") is not None
        and item.get("chunk_id")
    ]

    if not ranked:
        return []

    ranked.sort(key=lambda item: -float(item["rerank_score"]))
    best = float(ranked[0]["rerank_score"])

    if best < float(os.getenv("RERANK_PROMOTE_MIN", "0.5")):
        return []

    ratio = float(os.getenv("RERANK_PROMOTE_RATIO", "0.5"))
    limit = int(os.getenv("RERANK_PROMOTE_N", "5"))

    return [
        item for item in ranked[:limit]
        if float(item["rerank_score"]) >= best * ratio
    ]


def _promote_candidates(report):
    """(candidates for expansion, promoted chunk ids)."""
    candidates = list(report.get("candidates") or [])

    if not _promotion_enabled():
        return candidates, ()

    top = int(os.getenv("RERANK_PROMOTE_TOP", "5"))
    head = {
        str(c.get("chunk_id")) for c in candidates[:top]
        if isinstance(c, dict)
    }
    missing = [
        w for w in _rerank_winners(report) if str(w["chunk_id"]) not in head
    ]

    if not missing:
        return candidates, ()

    by_id = {
        str(c.get("chunk_id")): c for c in candidates if isinstance(c, dict)
    }
    front = [by_id.get(str(w["chunk_id"])) or dict(w) for w in missing]
    moved = {str(c.get("chunk_id")) for c in front}
    rest = [
        c for c in candidates
        if not (isinstance(c, dict) and str(c.get("chunk_id")) in moved)
    ]

    return front + rest, tuple(str(c.get("chunk_id")) for c in front)


# ------------------------------------------------------------
# DIRECT LISTING FORMAT (/answer_v2 only)
# A complete list used to be printed as stored: metadata header lines,
# a "Cause:" style label on every item, cell references. Here each item
# is its answer text only, numbered, with its citation. Any problem
# falls back to the inherited listing, so the old output is the floor.
# LISTING_FORMAT_V2=false turns this off.
# ------------------------------------------------------------

_LISTING_LABEL = re.compile(r"^([A-Za-z][A-Za-z0-9 /&_-]{0,39}?):\s*(.*)$")


def _listing_drop_keys():
    raw = os.getenv(
        "LISTING_DROP_KEYS",
        "cell,row,page,sheet,column,col,line,table,id,locator,coordinate,position,"
        "slot,evidence",
    )
    return {k.strip().lower() for k in raw.split(",") if k.strip()}


def _listing_prefixes():
    raw = os.getenv("LISTING_STRIP_PREFIXES", "sec,cat,grp,category")
    return {k.strip().lower() for k in raw.split(",") if k.strip()}


def _pretty_group_title(value):
    words = [w for w in re.split(r"[_\-\s]+", str(value or "")) if w]

    if len(words) > 1 and words[0].lower() in _listing_prefixes():
        words = words[1:]

    return " ".join(w if w.isupper() and len(w) > 1 else w.capitalize() for w in words)


def _listing_item_parts(lines, drop_keys):
    parts = []

    for line in lines:
        for segment in re.split(r"\s+\|\s+", str(line)):
            segment = segment.strip()

            if not segment:
                continue

            key, sep, _value = segment.partition(":")

            if sep:
                words = re.split(r"[\s_]+", key.strip().lower())
                if (
                    key.strip().lower() in drop_keys
                    or words[0] in drop_keys
                    or words[-1] in drop_keys
                ):
                    continue

            parts.append(segment)

    return parts


def _format_listing(groups, lines_of, number_of, drop_keys, title_groups):
    """(text, reference numbers) for complete groups, or None."""
    sections = []

    for group in groups:
        members = [
            [
                str(line).strip()
                for line in lines_of(chunk_id, group["document"])
                if str(line).strip() and not str(line).startswith("Document:")
            ]
            for chunk_id in group["chunk_ids"]
        ]
        ids = list(group["chunk_ids"])
        shared = {str(line).strip() for line in group.get("shared") or []}

        if shared:
            members = [[l for l in lines if l not in shared] for lines in members]

        if len(members) > 1:
            common = set(members[0])

            for lines in members[1:]:
                common &= set(lines)

            # A member never loses its last line: identical items (a
            # cause listed twice) are common lines too.
            members = [
                [l for l in lines if l not in common] or lines[-1:]
                for lines in members
            ]

        items = []

        for chunk_id, lines in zip(ids, members):
            parts = _listing_item_parts(lines, drop_keys)

            if parts:
                items.append((chunk_id, parts))

        if not items:
            continue

        labels = []

        for _chunk_id, parts in items:
            match = _LISTING_LABEL.match(parts[0])
            labels.append(match.group(1).strip().lower() if match else None)

        if labels[0] and len(set(labels)) == 1:
            stripped = []

            for chunk_id, parts in items:
                head = _LISTING_LABEL.match(parts[0]).group(2).strip()
                rest = parts[1:]
                stripped.append((chunk_id, ([head] if head else []) + rest))

            items = [(c, p) for c, p in stripped if p]

        sections.append((group.get("value"), items))

    if not sections:
        return None

    lines_out = []
    numbers = []
    count = 0

    for value, items in sections:
        if title_groups and len(sections) > 1:
            if lines_out:
                lines_out.append("")

            title = _pretty_group_title(value)

            if title:
                lines_out.append(f"**{title}**")

        for chunk_id, parts in items:
            count += 1
            number = number_of.get(str(chunk_id))
            marker = f" [{number}]" if number is not None else ""

            if number is not None:
                numbers.append(number)

            lines_out.append(f"{count}. {parts[0]}{marker}")

            for extra in parts[1:]:
                lines_out.append(f"   - {extra}")

    return "\n".join(lines_out).strip(), sorted(set(numbers))


def _filter_matches_by_links(matches, link_index, top_chunks):
    """For text+image answers, keep an OCR image as evidence only if it
    belongs with the text that answers the question.

    * linked to one of the best-answering text chunks -> keep
    * not linked to any text chunk                    -> keep (score only)
    * linked only to other text chunks                -> drop: it belongs
      elsewhere in the document and probably matched on shared words
    """
    if link_index is None or top_chunks is None:
        return list(matches)

    kept = []

    for match in matches:
        linked = link_index.get(
            (str(match["document"]), str(match["asset_id"]))
        ) or set()

        if not linked or linked & top_chunks:
            kept.append(match)

    return kept


def _without_ocr(report):
    """Copy of a retrieval report with OCR-derived seeds and matches removed.

    Used for text-only routing so OCR never reaches the text evidence.
    """
    clean = dict(report)

    for key in ("candidates", "reranked_candidates"):
        if key in clean:
            clean[key] = [
                item for item in (clean[key] or [])
                if not (isinstance(item, dict) and item.get("ocr_seed"))
            ]

    clean["ocr_matches"] = []
    return clean


def _ocr_only_verdict(ocr_reference_map, **extra):
    """Fail-closed OCR-only verdict with structural and score validation."""
    from completeness import Verdict, Check
    from guardrails import validate_ocr_references

    ocr_refs = list(ocr_reference_map)
    report = validate_ocr_references(ocr_reference_map)
    checks = [
        Check(
            item.get("name", "ocr_reference"),
            bool(item.get("passed")),
            "info" if item.get("passed") else "fail",
            item.get("detail", ""),
        )
        for item in report.checks
    ]
    checks.append(Check(
        "image_ocr_evidence_present", bool(ocr_refs),
        "info" if ocr_refs else "fail",
        f"{len(ocr_refs)} OCR image assets",
    ))

    return Verdict(
        status="ok" if report.passed else "error",
        can_answer=report.passed,
        can_list_directly=False,
        reason=("independent_image_ocr_evidence" if report.passed
                else f"ocr_guardrail_blocked: {report.reason}"),
        checks=checks,
        caveats=[
            "Evidence is OCR transcribed from image asset(s); "
            "visual semantics may not be verified."
        ],
        metrics={
            "image_ocr_refs": ocr_refs,
            "text_chunks": 0,
            "ocr_only_mode": True,
            "graph_expansion_skipped": True,
            "ocr_guardrail": report.to_dict(),
            **extra,
        },
    )


def _filter_assembled_ocr(assembled):
    from guardrails import filter_valid_ocr_references

    raw_references = {
        number: reference
        for number, reference in assembled.references.items()
        if reference.get("evidence_type") == "image_ocr"
    }
    valid_references, report = filter_valid_ocr_references(raw_references)
    assembled.references = {
        number: reference
        for number, reference in assembled.references.items()
        if reference.get("evidence_type") != "image_ocr"
    }
    assembled.references.update(valid_references)
    return valid_references, report


def _record_ocr_validation(verdict, report):
    invalid_count = report.metrics.get("invalid_reference_count", 0)
    verdict.metrics["ocr_guardrail"] = report.to_dict()
    if invalid_count:
        verdict.caveats.append(
            f"{invalid_count} malformed image OCR reference(s) were omitted; "
            "other valid evidence was retained."
        )


class OrchestratorV2(Orchestrator):
        def _expand(self, graph, candidates, analysis, promoted=()):
            """graph.expand, then the v2-only continued-table steps."""

            from series_expander import apply_series, select_runs

            expansion = apply_series(
                graph.expand(candidates, analysis), graph, analysis, promoted
            )

            return select_runs(expansion, graph, analysis, promoted)

        def _generate_listing(self, expansion, assembled):
            """Complete lists as plain numbered answers (v2 only)."""

            fallback = super()._generate_listing

            if os.getenv("LISTING_FORMAT_V2", "true").strip().lower() in (
                "0", "false", "no", "off",
            ):
                return fallback(expansion, assembled)

            try:
                # Anything beyond whole groups (loose chunks, linked
                # records) is not formatted here.
                if (
                    not expansion.groups
                    or expansion.standalone_ids
                    or expansion.linked_ids
                ):
                    return fallback(expansion, assembled)

                number_of = {
                    str(ref.get("chunk_id")): number
                    for number, ref in assembled.references.items()
                    if ref.get("chunk_id")
                }
                groups = [
                    {
                        "document": g.document,
                        "value": g.value,
                        "chunk_ids": list(g.chunk_ids),
                        "shared": list(g.shared_lines),
                    }
                    for g in expansion.groups
                ]
                graph = self.graph
                result = _format_listing(
                    groups,
                    graph.lines_of,
                    number_of,
                    _listing_drop_keys(),
                    True,
                )

                if result and result[0]:
                    return result
            except Exception:
                logger.exception("v2 listing format failed; using default")

            return fallback(expansion, assembled)

        def _rescue_answer(self, question, documents, analysis, verdict,
                           timings):
            """Recheck a clarify / insufficient result. None keeps it."""

            for stage in recovery.stages_for(analysis, verdict.status):
                started = perf_counter()
                try:
                    result = self.answer(
                        question, documents, "", _rescue=stage
                    )
                except Exception:
                    logger.exception("answer recheck %r failed", stage)
                    continue
                timings[f"recheck_{stage}"] = _lap(started)
                logger.info(
                    "Answer recheck | stage=%s | from=%s | result=%s",
                    stage, verdict.status, getattr(result, "status", None),
                )
                if recovery.acceptable(result):
                    if isinstance(result.verdict, dict):
                        result.verdict["rescued_from"] = {
                            "status": verdict.status,
                            "reason": verdict.reason,
                            "stage": stage,
                        }
                    return result

            return None

        def _link_index(self, graph):
            cache = getattr(self, "_link_index_cache", None)

            if cache is None or cache[0] is not graph:
                cache = (graph, _asset_link_index(graph, self.image_client))
                self._link_index_cache = cache

            return cache[1]

        def answer(
            self,
            question: str,
            documents: list[str] | None = None,
            conversation_context: str = "",
            _rescue: str | None = None,
        ) -> Answer:
            """Answer a question, optionally using earlier turns of a chat.

            conversation_context only helps resolve follow-ups and intent.
            It is never document evidence and is never cited.
            """

            if not question or not question.strip():
                raise ValueError("Question cannot be empty.")

            original_question = question.strip()
            question = original_question
            conversation_context = (conversation_context or "").strip()

            timings: dict[str, float] = {}

            # One consistent view of registry, graph and assembler.
            with self._swap:
                registry = self.registry
                graph = self.graph
                assembler = self.assembler

            # ----------------------------------------------------
            # Resolve a follow-up BEFORE analysis and retrieval.
            # A first message has no context, so nothing changes.
            # ----------------------------------------------------

            started = perf_counter()

            question, resolution_calls = _resolve_followup(
                self.llm,
                original_question,
                conversation_context,
            )

            timings["resolve_followup"] = _lap(started)

            logger.info(
                "Question resolution | original=%r | resolved=%r | "
                "resolution_calls=%d",
                original_question,
                question,
                resolution_calls,
            )

            # ----------------------------------------------------
            # Analyze
            # ----------------------------------------------------

            (
                question,
                analysis,
                report,
                query_corrections,
                query_timings,
            ) = self._analyze_and_retrieve(question, registry, documents)
            timings.update(query_timings)

            if _rescue:
                analysis = recovery.analysis_for(_rescue, analysis)

            route, route_images = _shadow_route(self, question, analysis, report)
            live = _router_live()
            route["shadow"] = not live
            logger.info("v2_route %s", route)

            # With ROUTER_LIVE off nothing below changes: the old rules decide.
            router_mode = route.get("mode") if live else None
            router_matches = (
                _router_ocr_matches(route, route_images)
                if router_mode in ("image_only", "text_and_image")
                else []
            )

            if router_mode == "text_only":
                report = _without_ocr(report)

            # Decide whether OCR is independently sufficient BEFORE graph expansion.
            ocr_matches = report.get("ocr_matches", []) or []
            text_candidates = report.get("reranked_candidates", []) or report.get("candidates", []) or []
            independent_text_candidates = [
                item for item in text_candidates
                if isinstance(item, dict) and not item.get("ocr_seed")
            ]
            text_top_score = max(
                (float(item.get("score", 0.0) or 0.0) for item in independent_text_candidates),
                default=0.0,
            )
            ocr_top_score = max(
                (float(item.get("semantic_score", 0.0) or 0.0)
                 for item in ocr_matches if isinstance(item, dict)),
                default=0.0,
            )
            ocr_min = float(getattr(self.retriever, "min_semantic_score", 0.65))
            ocr_margin = float(os.getenv("OCR_TEXT_OVERRIDE_MARGIN", "0.03"))
            ocr_only = (
                bool(ocr_matches)
                and ocr_top_score >= ocr_min
                and ocr_top_score > text_top_score + ocr_margin
            )

            if router_mode == "image_only" and router_matches:
                ocr_matches, ocr_only = router_matches, True
            elif router_mode == "text_and_image" and router_matches:
                ocr_matches, ocr_only = router_matches, False
            elif router_mode == "text_only":
                ocr_matches, ocr_only = [], False

            # ----------------------------------------------------
            # Expand / assess / refine only for non-OCR-only answers
            # ----------------------------------------------------

            if ocr_only:
                # OCR is self-contained evidence. No graph expansion, chunk assessment,
                # refinement, or C4 recovery is relevant to this path.
                expansion = None
                assessment = None
                original_analysis = analysis
                original_report = report
                original_expansion = None
                original_assessment = None
                refinements = 0
                refined_scope = []
            else:
                started = perf_counter()

                candidates, promoted = _promote_candidates(report)

                expansion = self._expand(
                    graph,
                    candidates,
                    analysis,
                    promoted,
                )

                timings["expand"] = _lap(started)

                if os.getenv("EXPANSION_DEBUG") == "1":
                    logger.warning(
                        "EXPANSION_DEBUG mode=%s promoted=%s cand=%s rerank=%s exp=%s stats=%s",
                        expansion.mode,
                        list(promoted),
                        [c.get("chunk_id") for c in report["candidates"][:10]],
                        [
                            (r.get("chunk_id"), r.get("rerank_score"))
                            for r in (report.get("reranked_candidates") or [])[:6]
                        ],
                        expansion.chunk_ids,
                        expansion.stats.get("run_selection"),
                    )


                # ----------------------------------------------------
                # ----------------------------------------------------
                # Assess and refine scope (C3 + C4)
                # ----------------------------------------------------

                # Preserve the original unscoped retrieval as an immutable
                # recovery candidate. Refinement must not destroy it.
                original_analysis = analysis
                original_report = report
                original_expansion = expansion

                assessment = assess_retrieval(
                    original_analysis,
                    original_expansion,
                    report=original_report,
                    graph=graph,
                    settings=self.settings,
                    allow_reselect=True,
                )
                original_assessment = assessment

                refinements = 0
                refined_scope: list[str] = []

                while (
                    assessment.action == "refine_scope"
                    and refinements < self.max_refinements
                ):
                    refinements += 1

                    scope = list(assessment.suggested_scope or [])
                    if not scope:
                        break

                    refined_scope = scope

                    analysis = analyze_query(
                        question,
                        registry,
                        explicit_documents=scope,
                    )

                    started = perf_counter()

                    report = self.retriever.semantic_search(
                        question,
                        documents=scope,
                    )

                    if router_mode == "text_only":
                        report = _without_ocr(report)

                    candidates, promoted = _promote_candidates(report)

                    expansion = self._expand(
                        graph,
                        candidates,
                        analysis,
                        promoted,
                    )

                    timings["refine"] = round(
                        timings.get("refine", 0.0) + _lap(started),
                        4,
                    )

                    assessment = assess_retrieval(
                        analysis,
                        expansion,
                        report=report,
                        graph=graph,
                        settings=self.settings,
                        allow_reselect=True,
                    )

                # The question's own words single out one competing group
                # (the cross-encoder could not): expand that group first,
                # so it becomes the primary one, and assess once more.
                if (
                    assessment.action == "reselect_group"
                    and assessment.suggested_group
                ):
                    from dataclasses import replace as _replace

                    chosen = assessment.suggested_group
                    chosen_ids = [str(i) for i in chosen.get("seed_ids") or []]
                    chosen_set = set(chosen_ids)
                    by_id = {
                        str(c.get("chunk_id")): c
                        for c in candidates
                        if isinstance(c, dict)
                    }
                    front = [
                        by_id.get(i)
                        or {"chunk_id": i, "document": chosen.get("document")}
                        for i in chosen_ids
                    ]
                    rest = [
                        c for c in candidates
                        if not (
                            isinstance(c, dict)
                            and str(c.get("chunk_id")) in chosen_set
                        )
                    ]

                    started = perf_counter()
                    expansion = self._expand(
                        graph, front + rest, analysis, promoted
                    )
                    timings["reselect"] = _lap(started)

                    assessment = assess_retrieval(
                        analysis,
                        expansion,
                        report=report,
                        graph=graph,
                        settings=self.settings,
                        allow_reselect=True,
                    )

                    if assessment.action == "reselect_group":
                        # No second switch: fall back to the old behaviour.
                        assessment = assess_retrieval(
                            analysis,
                            expansion,
                            report=report,
                            graph=graph,
                            settings=_replace(
                                self.settings, group_semantic_floor=0.0
                            ),
                        )

                    if os.getenv("EXPANSION_DEBUG") == "1":
                        logger.warning(
                            "EXPANSION_DEBUG reselect group=%s=%s action=%s exp=%s",
                            chosen.get("field"),
                            chosen.get("value"),
                            assessment.action,
                            expansion.chunk_ids,
                        )

            if not ocr_only:
                if router_mode == "text_only":
                    ocr_matches = []
                elif router_mode == "text_and_image" and router_matches:
                    link_index = self._link_index(graph)
                    top_chunks = _top_text_chunk_ids(
                        report,
                        float(os.getenv("ROUTER_LINK_TOP_RATIO", "0.5")),
                        int(os.getenv("ROUTER_LINK_TOP_N", "5")),
                    )
                    ocr_matches = _filter_matches_by_links(
                        router_matches, link_index, top_chunks
                    )
                    route["link_filter"] = {
                        "top_text_chunks": (
                            sorted(top_chunks) if top_chunks is not None else None
                        ),
                        "asset_links": {
                            m["asset_id"]: sorted(
                                (link_index or {}).get(
                                    (str(m["document"]), str(m["asset_id"])), []
                                )
                            )
                            for m in router_matches
                        },
                        "kept": [m["asset_id"] for m in ocr_matches],
                        "dropped": [
                            m["asset_id"] for m in router_matches
                            if m not in ocr_matches
                        ],
                    }
                    if not ocr_matches:
                        route["effective_mode"] = "text_only"
                else:
                    # A refined retrieval report may contain a different OCR match set.
                    ocr_matches = report.get("ocr_matches", []) or []

            # ----------------------------------------------------
            # Assemble and validate the currently selected evidence
            # ----------------------------------------------------

            started = perf_counter()
            assembled = assembler.assemble_v2(
                expansion, analysis, ocr_matches, ocr_only=ocr_only
            )
            timings["assemble"] = _lap(started)
            logger.info(
                "V2 evidence selection: OCR-only=%s OCR-top=%.4f text-top=%.4f "
                "margin=%.3f router_live=%s router_mode=%s",
                ocr_only, ocr_top_score, text_top_score, ocr_margin,
                live, router_mode,
            )

            # OCR-only evidence bypasses the chunk-centric validator. For all
            # other modes, preserve the shared validator exactly as before.
            ocr_reference_map, ocr_guard_report = _filter_assembled_ocr(
                assembled
            )
            if ocr_only:
                verdict = _ocr_only_verdict(ocr_reference_map)
            else:
                assembled.references = {
                    number: reference
                    for number, reference in assembled.references.items()
                    if reference.get("evidence_type") != "image_ocr"
                }
                verdict = validate_context(
                    analysis, expansion, assembled, assessment, self.settings
                )
                assembled.references.update(ocr_reference_map)
            _record_ocr_validation(verdict, ocr_guard_report)

            # The router found a relevant image, but the text side cannot
            # support an answer: answer from the image evidence instead of
            # reporting "insufficient" while OCR evidence is in hand.
            if (
                not ocr_only
                and router_mode == "text_and_image"
                and ocr_reference_map
                and verdict.status == "insufficient"
            ):
                ocr_only = True
                assembled = assembler.assemble_v2(
                    None, analysis, ocr_matches, ocr_only=True
                )
                ocr_reference_map, ocr_guard_report = _filter_assembled_ocr(
                    assembled
                )
                verdict = _ocr_only_verdict(
                    ocr_reference_map, fallback_from="text_and_image"
                )
                _record_ocr_validation(verdict, ocr_guard_report)

            # ----------------------------------------------------
            # C4: Recover credible competing evidence when needed
            # ----------------------------------------------------

            recovery_started = perf_counter()

            allow_recovery = (
                not ocr_only
                and documents is None
                and bool(refined_scope)
                and refinements > 0
                and (
                    verdict.status in ("insufficient", "refine_scope")
                    or (
                        verdict.status == "ok_with_caveats"
                        and isinstance(getattr(verdict, "metrics", None), dict)
                        and verdict.metrics.get("keyword_coverage", 1.0)
                        < self.settings.low_coverage
                    )
                )
                and original_analysis.intent not in ("compare", "summary")
            )

            recovered = False

            if allow_recovery:
                by_document = getattr(original_expansion, "by_document", None)
                original_by_document = (
                    by_document() if callable(by_document) else (by_document or {})
                )
                scoped_documents = set(refined_scope)

                # A competitor must be outside the selected scope and
                # contribute multiple records to the original expansion.
                credible_competitors = [
                    document
                    for document, records in original_by_document.items()
                    if document not in scoped_documents
                    and isinstance(records, (list, tuple, set))
                    and len(records) >= 2
                ]

                if credible_competitors:
                    # Validate the original evidence independently.
                    original_assembled = assembler.assemble(
                        original_expansion,
                        original_analysis,
                    )

                    original_verdict = validate_context(
                        original_analysis,
                        original_expansion,
                        original_assembled,
                        original_assessment,
                        self.settings,
                    )

                    if original_verdict.status in ("ok", "ok_with_caveats"):
                        # Restore the complete original evidence state.
                        analysis = original_analysis
                        report = original_report
                        expansion = original_expansion
                        assessment = original_assessment
                        assembled = original_assembled
                        verdict = original_verdict
                        recovered = True

            if allow_recovery:
                timings["c4_recovery_check"] = _lap(recovery_started)

            # Record C4 outcome as verdict diagnostics, not fake timings.
            if isinstance(getattr(verdict, "metrics", None), dict):
                verdict.metrics["c4_recovery_attempted"] = allow_recovery
                verdict.metrics["c4_recovered"] = recovered

            if isinstance(getattr(verdict, "metrics", None), dict):
                verdict.metrics["v2_route"] = route

            if query_corrections and isinstance(
                getattr(verdict, "metrics", None),
                dict,
            ):
                verdict.metrics["query_corrections"] = query_corrections

            if isinstance(getattr(verdict, "metrics", None), dict):
                assembly_metrics = _evidence_assembly_metrics(
                    expansion,
                    assembled,
                )
                verdict.metrics["evidence_assembly"] = assembly_metrics
                logger.info(
                    "Evidence assembly | endpoint=/answer/v2 | metrics=%s",
                    assembly_metrics,
                )

            if _rescue:
                # A recheck never returns a deterministic dump: the LLM
                # arranges the list, and its answer is still verified.
                verdict.can_list_directly = False
                if verdict.status in recovery.BLOCKED:
                    forced = recovery.force_answerable(
                        verdict, _rescue, expansion
                    )
                    if forced is None:
                        return Answer(
                            status="insufficient",
                            reason=f"recheck:{_rescue} found nothing",
                            verdict=verdict.to_dict(),
                            timings=timings,
                        )
                    verdict = forced

            verdict_dict = verdict.to_dict()

            context_tokens = assembled.stats["tokens_final"]

            if _rescue is None and verdict.status in recovery.BLOCKED:
                rescued = self._rescue_answer(
                    question, documents, analysis, verdict, timings
                )
                if rescued is not None:
                    return rescued

            # ----------------------------------------------------
            # Error
            # ----------------------------------------------------

            if verdict.status == "error":
                return Answer(
                    status="error",
                    caveats=list(verdict.caveats),
                    reason=verdict.reason,
                    verdict=verdict_dict,
                    context_tokens=context_tokens,
                    timings=timings,
                )

            # ----------------------------------------------------
            # Clarification
            # ----------------------------------------------------

            if verdict.status == "clarify":
                clarification = public_clarification(
                    question,
                    verdict.reason,
                    verdict.clarification,
                )
                verdict_dict["clarification"] = clarification
                return Answer(
                    status="clarify",
                    clarification=clarification,
                    user_message=clarification["question"],
                    citations=[],
                    references=[],
                    images=[],
                    caveats=list(verdict.caveats),
                    reason=verdict.reason,
                    verdict=verdict_dict,
                    context_tokens=context_tokens,
                    timings=timings,
                )

            # ----------------------------------------------------
            # Insufficient evidence
            # ----------------------------------------------------

            if verdict.status in ("insufficient", "refine_scope"):
                return Answer(
                    status="insufficient",
                    caveats=list(verdict.caveats),
                    reason=verdict.reason,
                    verdict=verdict_dict,
                    context_tokens=context_tokens,
                    timings=timings,
                )

            # ----------------------------------------------------
            # Exhaustive listing
            # ----------------------------------------------------

            if verdict.can_list_directly:

                started = perf_counter()

                (
                    listing,
                    numbers,
                ) = self._generate_listing(expansion, assembled)

                timings["generate"] = _lap(started)

                listing_caveats = list(verdict.caveats)

                listing_references = _v2_references(
                    assembled, numbers,
                )

                # IMAGE INTEGRATION:
                # Resolve image metadata from all cited listing references.
                images = _mark_display_only(
                    _resolve_reference_images(
                        graph,
                        self.image_client,
                        listing_references,
                    )
                )

                return Answer(
                    status="answered",
                    answer=listing,
                    citations=numbers,
                    references=listing_references,
                    images=images,
                    caveats=[],
                    reason=verdict.reason,
                    verdict=verdict_dict,
                    llm_calls=resolution_calls,
                    context_tokens=context_tokens,
                    timings=timings,
                )

            # ----------------------------------------------------
            # Normal LLM generation
            # ----------------------------------------------------

            started = perf_counter()

            parts = assembled.parts

            single = len(parts) == 1

            calls = 0

            partials: list[str] = []

            generation_truncated = False

            generation_incomplete = False

            answer_system = _answer_system(ocr_only, bool(ocr_reference_map))
            if _rescue == "list":
                answer_system += recovery.LIST_RULES

            for index, part in enumerate(parts, 1):

                prompt = _evidence_prompt(
                    question,
                    part.text,
                    [],  # Internal confidence/warning metadata stays out of user-facing prose.
                    None if single else (index, len(parts)),
                    conversation_context=conversation_context,
                )

                (
                    generated_text,
                    finish_reason,
                    completion_calls,
                    still_incomplete,
                ) = self._complete_with_retry(
                    answer_system,
                    prompt,
                )

                partials.append(generated_text)

                generation_truncated |= (
                    still_incomplete
                    and finish_reason == "length"
                )

                generation_incomplete |= still_incomplete

                calls += completion_calls

            # ----------------------------------------------------
            # Collect useful partial answers
            # ----------------------------------------------------

            def _clean_partial(partial: str) -> str:
                """Remove insufficient-evidence markers without discarding useful text."""
                cleaned_lines = []
                for line in partial.splitlines():
                    if NOT_ENOUGH in line:
                        # A marker on its own is not an answer. If it appears
                        # alongside factual text, remove only the marker and
                        # the separators it leaves behind.
                        line = line.replace(NOT_ENOUGH, "").strip(" \t:;,-")
                    # Every other line stays as written: indentation, bullet and
                    # trailing colon are what the answer guards use to check
                    # each list item separately.
                    if line.strip():
                        cleaned_lines.append(line.rstrip())
                    elif cleaned_lines and cleaned_lines[-1] != "":
                        # One blank line stays: markdown needs it to start
                        # a new paragraph or heading after a list item.
                        cleaned_lines.append("")
                return "\n".join(cleaned_lines).strip()

            useful = [
                cleaned
                for partial in partials
                if partial and partial.strip()
                for cleaned in [_clean_partial(partial)]
                if cleaned
            ]

            text: str | None = None

            if useful:

                if single:
                    text = useful[0]

                else:
                    (
                        text,
                        finish_reason,
                        completion_calls,
                        still_incomplete,
                    ) = self._complete_with_retry(
                        MERGE_SYSTEM,
                        _merge_prompt(
                            question,
                            useful,
                            [],  # Do not ask the model to narrate internal evidence warnings.
                            conversation_context=conversation_context,
                        ),
                    )

                    generation_truncated |= (
                        still_incomplete
                        and finish_reason == "length"
                    )

                    generation_incomplete |= still_incomplete

                    calls += completion_calls

                    if not text.strip() or NOT_ENOUGH in text:
                        text = None

            timings["generate"] = _lap(started)

            # ----------------------------------------------------
            # Generation caveats
            # ----------------------------------------------------

            generation_caveats = list(verdict.caveats)

            if generation_truncated:
                generation_caveats.append(
                    "The generated answer may be truncated because the model "
                    "reached its output token limit."
                )

            elif generation_incomplete:
                generation_caveats.append(
                    "The generated answer may be incomplete."
                )

            # ----------------------------------------------------
            # No useful answer
            # ----------------------------------------------------

            if text is None:
                return Answer(
                    status="insufficient",
                    caveats=generation_caveats,
                    reason="the model found no answer in the evidence",
                    llm_calls=calls + resolution_calls,
                    verdict=verdict_dict,
                    context_tokens=context_tokens,
                    timings=timings,
                )

            # ----------------------------------------------------
            # Citation integrity: reject hallucinated citation numbers
            # ----------------------------------------------------

            invalid = _invalid_citations(text, assembled.references)
            if invalid:
                blocked_verdict = dict(verdict_dict or {})
                blocked_verdict["citation_validation"] = {
                    "passed": False,
                    "invalid_citations": invalid,
                }
                return Answer(
                    status="insufficient",
                    answer=None,
                    citations=[],
                    references=[],
                    images=[],
                    caveats=[
                        "The generated answer was withheld because it contains "
                        "citation numbers that do not exist in the assembled evidence."
                    ],
                    reason="invalid_citations",
                    verdict=blocked_verdict,
                    llm_calls=calls + resolution_calls,
                    context_tokens=context_tokens,
                    timings=timings,
                )

            # ----------------------------------------------------
            # One-pass numeric, citation and claim-support checks
            # ----------------------------------------------------
            from semantic_verifier import verify_semantic_claims_with_salvage
            verification = verify_semantic_claims_with_salvage(
                text, assembled.references, graph, self.llm
            )
            semantic_guard = verification.report
            calls += verification.verifier_attempts
            timings["semantic_verification"] = verification.semantic_seconds
            final_guard = verification.final_guardrail
            if final_guard is None:
                raise RuntimeError("Claim verification did not return its numeric/citation report.")
            timings["final_guardrail"] = verification.final_guardrail_seconds
            logger.info(
                "V2 numeric/citation guardrail | passed=%s | reason=%s",
                final_guard.passed,
                final_guard.reason,
            )
            if not final_guard.passed:
                blocked_verdict = dict(verdict_dict or {})
                blocked_verdict["final_guardrail"] = final_guard.to_dict()
                blocked_verdict["semantic_guardrail"] = semantic_guard.to_dict()
                return Answer(
                    status="insufficient",
                    answer=None,
                    citations=[],
                    references=[],
                    images=[],
                    caveats=[
                        "The generated answer was withheld because it failed final citation or numeric-grounding checks."
                    ],
                    reason=f"final_guardrail_blocked: {final_guard.reason}",
                    verdict=blocked_verdict,
                    llm_calls=calls + resolution_calls,
                    context_tokens=context_tokens,
                    timings=timings,
                )
            text = verification.answer
            if semantic_guard.reason == "passed_with_omissions":
                generation_caveats.append(
                    "Some generated claims were omitted because the cited "
                    "evidence did not support them."
                )
            logger.info(
                "V2 claim-support check | type=%s | passed=%s | reason=%s",
                semantic_guard.metrics.get("verifier_type"),
                semantic_guard.passed,
                semantic_guard.reason,
            )
            if not semantic_guard.passed:
                blocked_verdict = dict(verdict_dict or {})
                blocked_verdict["final_guardrail"] = final_guard.to_dict()
                blocked_verdict["semantic_guardrail"] = semantic_guard.to_dict()
                return Answer(
                    status="insufficient",
                    answer=None,
                    citations=[],
                    references=[],
                    images=[],
                    caveats=[
                        "The generated answer was withheld because one or more claims could not be verified against their cited evidence."
                    ],
                    reason=f"semantic_guardrail_blocked: {semantic_guard.reason}",
                    verdict=blocked_verdict,
                    llm_calls=calls + resolution_calls,
                    context_tokens=context_tokens,
                    timings=timings,
                )

            if isinstance(verdict_dict, dict):
                verdict_dict["final_guardrail"] = final_guard.to_dict()
                verdict_dict["semantic_guardrail"] = semantic_guard.to_dict()

            # ----------------------------------------------------
            # Citation validation
            # ----------------------------------------------------

            found = sorted(_cited_numbers(text))

            valid = [
                number
                for number in found
                if number in assembled.references
            ]

            caveats = list(generation_caveats)

            # ----------------------------------------------------
            # Final answer
            # ----------------------------------------------------

            answer_references = _v2_references(
                assembled, valid,
            )

            # IMAGE INTEGRATION:
            # Resolve image metadata only for validated citation references.
            images = _mark_display_only(
                _resolve_reference_images(
                    graph, self.image_client, answer_references,
                )
            )
            images = _merge_images(
                images, _v2_ocr_image_refs(answer_references),
            )

            if recovery.more_note_enabled():
                try:
                    more = recovery.more_available(
                        expansion, graph, analysis, assembled, valid
                    )
                except Exception:
                    logger.exception("more_available failed")
                    more = None
                if more:
                    text = recovery.append_more_note(
                        text, more, original_question
                    )
                    if isinstance(verdict_dict, dict):
                        verdict_dict["more_available"] = {
                            **more,
                            "follow_up": recovery.follow_up_question(
                                original_question
                            ),
                        }

            return Answer(
                status="answered",
                answer=text,
                citations=valid,
                references=answer_references,
                images=images,
                caveats=[],
                reason=verdict.reason,
                verdict=verdict_dict,
                llm_calls=calls + resolution_calls,
                context_tokens=context_tokens,
                timings=timings,
            )


def build_from_config_v2(
    retriever: Any = None,
    *,
    image_client: Any = None,
    **ocr_options,
) -> OrchestratorV2:
    """Construct an isolated Cohere-backed V2 engine.

    If no retriever is injected, V2 creates its own Cohere retriever; it never
    borrows or mutates the E5 retriever used by /answer.
    """
    from context_assembler_v2 import ContextAssemblerV2
    from cohere_retriever import CohereRetriever

    if retriever is None:
        retriever = CohereRetriever()
        # Cohere's task type replaces E5's textual passage prefix.
        ocr_options.setdefault("document_prefix", "")

    engine = build_from_config(retriever)
    if image_client is not None:
        engine.image_client = image_client
    # Upgrade this instance only; original orchestrator instance/class untouched.
    engine.__class__ = OrchestratorV2
    old = engine.assembler
    engine.assembler = ContextAssemblerV2(
        engine.graph, old.counter, old.budget, safety=old.safety,
        reserve_tokens=old.reserve, prune=old.prune, image_fields=old.image_fields,
    )
    adapter = OCRSeedAugmentingRetriever(
        engine.retriever, engine.graph, image_client=engine.image_client, **ocr_options
    )
    engine.retriever = adapter
    original_reload = engine.reload
    def reload_v2():
        result = original_reload()
        adapter.graph = engine.graph
        count = adapter.refresh_ocr_candidates()
        result["ocr_candidates"] = count
        return result
    engine.reload = reload_v2
    engine.ocr_retriever = adapter
    return engine
