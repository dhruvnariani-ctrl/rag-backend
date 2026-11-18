"""Conversation-memory and redaction execution shared by answer endpoints."""

from __future__ import annotations

import logging
import os
from threading import Lock
from typing import Any

logger = logging.getLogger("rag.conversation_answer")

_memory_lock = Lock()
_conversation_locks: dict[str, Lock] = {}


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
    """Use one lock per conversation to preserve turn ordering."""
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
    """Return the existing orchestrator LLM without creating another."""
    for attribute in ("llm", "generator", "answer_llm"):
        candidate = getattr(engine, attribute, None)
        if candidate is not None and hasattr(candidate, "complete"):
            return candidate
    return None


def _assistant_text(result: Any) -> str:
    """Return answer or clarification text suitable for conversation memory."""
    answer_text = getattr(result, "answer", None)
    if isinstance(answer_text, str) and answer_text.strip():
        return answer_text.strip()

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


def _answer_with_memory_core(
    question: str,
    documents: list[str] | None,
    conversation_id: str | None,
    engine: Any,
    app: Any,
    endpoint: str,
):
    """Run the answer while isolating conversation-memory failures."""
    if not conversation_id:
        return engine.answer(question, documents=documents)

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

    with _lock_for(conversation_id):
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

        try:
            memory.add_message(conversation_id, "user", question)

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


def _answer_with_memory(
    question: str,
    documents: list[str] | None,
    conversation_id: str | None,
    engine: Any,
    app: Any,
    endpoint: str,
):
    """Apply redaction before answering, returning, and storing conversation data."""
    try:
        from redaction import RedactingEngine

        engine = RedactingEngine(engine)
    except Exception:
        logger.exception("Redaction unavailable; answering without it")

    return _answer_with_memory_core(
        question,
        documents,
        conversation_id,
        engine,
        app,
        endpoint,
    )
