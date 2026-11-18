"""Experimental /answer_v2 routes with OCR-aware retrieval and answering.

Conversation memory is optional, as on /answer:
- No conversation_id: a single question, no history.
- conversation_id: load earlier turns, answer with them, then store the turn
  and compact old messages into a rolling summary.

The memory store is the same one /answer uses (conversation_memory.sqlite3),
so a chat that switches between /answer and /answer_v2 keeps its history.
"""
from __future__ import annotations

import logging
from dataclasses import asdict
from threading import Lock
from typing import Any

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, Field

# Shared conversation-memory execution for both answer endpoints.
from answer_api import _answer_with_memory

logger = logging.getLogger("rag.answer_v2_api")
router = APIRouter()
_lock = Lock()


class AnswerV2Request(BaseModel):
    question: str = Field(min_length=1, max_length=4096)
    documents: list[str] | None = None
    conversation_id: str | None = Field(
        default=None,
        min_length=1,
        max_length=128,
    )


class OCRDiagnosticRequest(BaseModel):
    question: str = Field(min_length=1, max_length=4096)
    documents: list[str] | None = None


def _get_v2(app: Any):
    engine = getattr(app.state, "orchestrator_v2", None)
    if engine is not None:
        return engine

    with _lock:
        engine = getattr(app.state, "orchestrator_v2", None)
        if engine is None:
            from orchestrator_v2 import build_from_config_v2

            engine = build_from_config_v2(
                getattr(app.state, "retriever", None)
            )
            app.state.orchestrator_v2 = engine
    return engine


def _run_v2_answer(request: AnswerV2Request, engine: Any, app: Any):
    """Run /answer_v2 with optional conversation memory."""

    return _answer_with_memory(
        question=request.question,
        documents=request.documents,
        conversation_id=request.conversation_id,
        engine=engine,
        app=app,
        endpoint="/answer_v2",
    )


@router.post("/answer_v2")
def answer_v2(request: AnswerV2Request, http_request: Request):
    try:
        engine = _get_v2(http_request.app)

        result = _run_v2_answer(
            request=request,
            engine=engine,
            app=http_request.app,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        logger.exception(
            "answer_v2 failed: %s | question=%r | conversation_id=%r",
            exc,
            request.question,
            request.conversation_id,
        )
        raise HTTPException(status_code=500, detail=str(exc))
    return asdict(result)


@router.post("/answer_v2/ocr-diagnostic")
def answer_v2_ocr_diagnostic(
    request: OCRDiagnosticRequest,
    http_request: Request,
):
    """Score stored OCR candidates directly; bypass normal text retrieval."""
    try:
        engine = _get_v2(http_request.app)
        adapter = getattr(engine, "ocr_retriever", None)

        if adapter is None:
            raise HTTPException(
                status_code=503,
                detail="OCR retriever is not configured on orchestrator_v2",
            )

        started_candidates = adapter._load_candidates()
        scope = {
            str(doc).strip().casefold()
            for doc in (request.documents or [])
            if str(doc).strip()
        }

        candidates = [
            item for item in started_candidates
            if not scope or item.document.casefold() in scope
        ]

        # Score every OCR candidate. This does not call base.semantic_search.
        scored = adapter.matcher.score_all(request.question, candidates)
        selected = adapter.matcher.select_matches(scored)

        selected_keys = {
            (item.document.casefold(), item.asset_id)
            for item in selected
        }

        candidate_by_key = {
            (item.document.casefold(), item.asset_id): item
            for item in candidates
        }

        results = []
        for item in scored:
            key = (item.document.casefold(), item.asset_id)
            candidate = candidate_by_key.get(key)
            linked_chunks = []

            for chunk_id in item.chunk_ids:
                try:
                    record = adapter.graph.get(chunk_id, item.document)
                    graph_found = bool(record)
                except Exception as exc:
                    logger.warning(
                        "OCR diagnostic graph lookup failed: %s/%s: %s",
                        item.document, chunk_id, exc,
                    )
                    record = None
                    graph_found = False

                linked_chunks.append({
                    "chunk_id": str(chunk_id),
                    "document": item.document,
                    "graph_found": graph_found,
                    "text_preview": (
                        str(record.get("text") or record.get("content") or "")[:1500]
                        if record else None
                    ),
                    "metadata": record.get("metadata", {}) if record else None,
                })

            results.append({
                "asset_id": item.asset_id,
                "document": item.document,
                "selected": key in selected_keys,
                "above_semantic_threshold": (
                    item.semantic_score >= adapter.min_semantic_score
                ),
                "semantic_score": round(float(item.semantic_score), 6),
                "lexical_score": round(float(item.lexical_score), 6),
                "combined_score": round(float(item.combined_score), 6),
                "ocr_text": candidate.text[:8000] if candidate else None,
                "ocr_text_length": len(candidate.text) if candidate else 0,
                "linked_chunk_ids": list(item.chunk_ids),
                "linked_chunks": linked_chunks,
                "graph_link_count": sum(
                    chunk["graph_found"] for chunk in linked_chunks
                ),
            })

        results.sort(
            key=lambda x: x["combined_score"],
            reverse=True,
        )

        return {
            "diagnostic": "ocr_only",
            "question": request.question,
            "scope": sorted(scope) if scope else None,
            "image_collection": adapter.image_collection,
            "candidate_load_error": adapter._candidate_load_error,
            "thresholds": {
                "min_semantic_score": adapter.min_semantic_score,
                "lexical_weight": adapter.lexical_weight,
                "max_matches": adapter.max_matches,
            },
            "counts": {
                "loaded_ocr_candidates": len(started_candidates),
                "scoped_candidates": len(candidates),
                "scored_candidates": len(scored),
                "above_semantic_threshold": sum(
                    x.semantic_score >= adapter.min_semantic_score
                    for x in scored
                ),
                "selected_matches": len(selected),
                "source_chunks_found_in_graph": sum(
                    item["graph_link_count"] for item in results
                ),
                "source_chunks_total": sum(
                    len(item["linked_chunks"]) for item in results
                ),
            },
            "results": results,
        }

    except HTTPException:
        raise
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        logger.exception("answer_v2 OCR diagnostic failed")
        raise HTTPException(status_code=500, detail=str(exc))


@router.post("/answer_v2/reload")
def reload_v2(http_request: Request):
    try:
        return _get_v2(http_request.app).reload()
    except Exception as exc:
        logger.exception("answer_v2 reload failed")
        raise HTTPException(status_code=500, detail=str(exc))
