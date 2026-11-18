"""POST /answer: the orchestrated answer path.
POST /answer/reload: pick up documents ingested after startup.

Leaves /query and /ask unchanged. Mount it in app.py with:

    from answer_api import router as answer_router
    app.include_router(answer_router)

The orchestrator is built on the first call and kept on app.state. It
reuses the retriever the application already loaded, so the embedding
model is not loaded a second time.

Conversation memory is optional:
- No conversation_id: original behavior.
- conversation_id: load prior context, answer with it, then persist the
  turn and compact older messages into a rolling summary.
"""

from __future__ import annotations

import logging
import os
from dataclasses import asdict
from threading import Lock
from typing import Any

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, Field

logger = logging.getLogger("rag.answer_api")

router = APIRouter()

_lock = Lock()
_memory_lock = Lock()
_conversation_locks: dict[str, Lock] = {}


class AnswerRequest(BaseModel):
    question: str = Field(min_length=1, max_length=4096)
    documents: list[str] | None = None
    conversation_id: str | None = Field(
        default=None,
        min_length=1,
        max_length=128,
    )


def _get(app: Any):
    """Build the orchestrator once, reusing the app's retriever."""

    engine = getattr(app.state, "orchestrator", None)

    if engine is not None:
        return engine

    with _lock:
        engine = getattr(app.state, "orchestrator", None)

        if engine is None:
            from orchestrator import build_from_config

            engine = build_from_config(
                getattr(app.state, "retriever", None)
            )
            app.state.orchestrator = engine

    return engine


def _get_memory(app: Any):
    """Build conversation memory once per application."""

    memory = getattr(app.state, "conversation_memory", None)

    if memory is not None:
        return memory

    with _memory_lock:
        memory = getattr(app.state, "conversation_memory", None)

        if memory is None:
            from conversation_memory import ConversationMemory

            db_path = os.getenv(
                "CONVERSATION_MEMORY_DB",
                "conversation_memory.sqlite3",
            )

            memory = ConversationMemory(db_path=db_path)
            app.state.conversation_memory = memory

    return memory


def _lock_for(conversation_id: str) -> Lock:
    """One lock per conversation, so other conversations are not blocked."""

    with _memory_lock:
        return _conversation_locks.setdefault(conversation_id, Lock())


def _format_conversation_context(context: Any) -> str:
    """Convert memory output into a prompt-ready context string."""

    if context is None:
        return ""

    if isinstance(context, str):
        return context.strip()

    if isinstance(context, dict):
        summary = context.get("summary") or ""
        messages = context.get("messages") or []

        parts: list[str] = []

        if summary:
            parts.append(
                "Rolling conversation summary:\n"
                f"{summary}"
            )

        if messages:
            lines = []

            for message in messages:
                if isinstance(message, dict):
                    role = str(message.get("role", "unknown")).upper()
                    content = str(message.get("content", "")).strip()
                else:
                    role = "UNKNOWN"
                    content = str(message).strip()

                if content:
                    lines.append(f"{role}: {content}")

            if lines:
                parts.append(
                    "Recent conversation messages:\n"
                    + "\n".join(lines)
                )

        return "\n\n".join(parts).strip()

    return str(context).strip()


def _get_compaction_llm(engine: Any):
    """Get the orchestrator's existing LLM without creating another one."""

    for attribute in ("llm", "generator", "answer_llm"):
        candidate = getattr(engine, attribute, None)

        if candidate is not None and hasattr(candidate, "complete"):
            return candidate

    return None


def _assistant_text(result: Any) -> str:
    """Text worth remembering for this turn.

    Answers and listings have `answer`. A clarification has only a
    question. Insufficient/error results have nothing to store.
    """

    text = getattr(result, "answer", None)

    if isinstance(text, str) and text.strip():
        return text.strip()

    clarification = getattr(result, "clarification", None)

    if isinstance(clarification, dict):
        question = clarification.get("question")

        if isinstance(question, str) and question.strip():
            return question.strip()

    return ""


def _add_caveat(result: Any, message: str) -> None:
    caveats = getattr(result, "caveats", None)
    if isinstance(caveats, list) and message not in caveats:
        caveats.append(message)


def _run_conversation_answer(
    request: AnswerRequest,
    engine: Any,
    app: Any,
):
    """Execute an answer with optional conversation memory."""

    return _answer_with_memory(
        question=request.question,
        documents=request.documents,
        conversation_id=request.conversation_id,
        engine=engine,
        app=app,
        endpoint="/answer",
    )


def _answer_with_memory_core(
    question: str,
    documents: list[str] | None,
    conversation_id: str | None,
    engine: Any,
    app: Any,
    endpoint: str,
):
    """Run an answer with memory failures isolated from answering."""

    if not conversation_id:
        return engine.answer(
            question,
            documents=documents,
        )

    try:
        memory = _get_memory(app)
    except Exception:
        logger.exception(
            "Conversation memory initialization failed for %s; "
            "continuing without context",
            endpoint,
        )
        result = engine.answer(question, documents=documents)
        _add_caveat(
            result,
            "Conversation history could not be loaded; rephrase follow-up "
            "questions with their subject.",
        )
        return result

    # Serialize turns of ONE conversation so its messages stay ordered.
    with _lock_for(conversation_id):

        # Read history BEFORE storing the current question, so the
        # context holds only previous turns. On a first turn it is
        # empty and no follow-up resolution is attempted.
        memory_read_failed = False
        try:
            conversation_context = _format_conversation_context(
                memory.get_context(conversation_id)
            )
        except Exception:
            logger.exception(
                "Conversation memory read failed for %s on %s; "
                "continuing without context",
                conversation_id,
                endpoint,
            )
            conversation_context = ""
            memory_read_failed = True

        result = engine.answer(
            question,
            documents=documents,
            conversation_context=conversation_context,
        )
        if memory_read_failed:
            _add_caveat(
                result,
                "Conversation history could not be loaded; rephrase follow-up "
                "questions with their subject.",
            )

        # Persist the turn only after the engine has produced a result.
        # Memory problems must never invalidate a successful answer.
        try:
            memory.add_message(
                conversation_id,
                "user",
                question,
            )

            assistant_text = _assistant_text(result)

            if assistant_text:
                memory.add_message(
                    conversation_id,
                    "assistant",
                    assistant_text,
                )

                llm = _get_compaction_llm(engine)

                if llm is not None:
                    memory.compact(conversation_id, llm)
        except Exception:
            logger.exception(
                "Conversation memory update failed for %s",
                conversation_id,
            )

    return result


# REDACTION-WIRING: both /answer and /answer_v2 call this name.
def _answer_with_memory(
    question: str,
    documents: list[str] | None,
    conversation_id: str | None,
    engine: Any,
    app: Any,
    endpoint: str,
):
    """Same as the core, but restricted details are removed from what the
    model sees, what is returned and what is stored in conversation memory.
    Never blocks an answer: if redaction cannot load, the engine is used as is."""
    try:
        from redaction import RedactingEngine
        engine = RedactingEngine(engine)
    except Exception:
        logger.exception("Redaction unavailable; answering without it")
    return _answer_with_memory_core(
        question, documents, conversation_id, engine, app, endpoint
    )
