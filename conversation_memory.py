
"""SQLite-backed conversation memory shared by the RAG answer endpoints.

Conversation history is contextual information only. It is not document evidence,
is not inserted into Qdrant, and must never be used for document citations.
"""
from __future__ import annotations

import logging
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

SUMMARY_SYSTEM_PROMPT = """
You maintain a compact, rolling summary of a user's conversation.

Preserve information that will help future turns:
- The user's actual goals and intent
- Important facts and project context
- Preferences and constraints
- Decisions already made
- Previously discussed names, identifiers, files, and references
- Current implementation status
- Unresolved issues and next steps

Rules:
- Do not invent facts or decisions.
- Preserve explicit distinctions and corrections.
- Prefer durable information over temporary conversational wording.
- Remove repetition and outdated information when superseded.
- Do not turn questions into established facts.
- Keep the summary concise, structured, and useful for future follow-up.
- Return only the updated summary, without commentary.
"""


def _completion_text(result: Any) -> str:
    """Extract generated text from common LLM completion result formats."""
    if result is None:
        return ""

    if isinstance(result, str):
        return result.strip()

    if isinstance(result, dict):
        for key in ("text", "content", "response", "output"):
            value = result.get(key)
            if isinstance(value, str) and value.strip():
                return value.strip()

    for attribute in ("text", "content", "response", "output"):
        value = getattr(result, attribute, None)
        if isinstance(value, str) and value.strip():
            return value.strip()

    return ""


class ConversationMemory:
    """Persistent conversation history with rolling summary compaction."""

    def __init__(
        self,
        db_path: str | Path,
        keep_messages: int = 20,
        summary_max_chars: int = 6000,
    ) -> None:
        if keep_messages < 1:
            raise ValueError("keep_messages must be >= 1")

        if summary_max_chars < 500:
            raise ValueError("summary_max_chars must be >= 500")

        self.db_path = str(db_path)
        self.keep_messages = keep_messages
        self.summary_max_chars = summary_max_chars
        self._lock = threading.RLock()

        if self.db_path != ":memory:":
            Path(self.db_path).expanduser().resolve().parent.mkdir(
                parents=True,
                exist_ok=True,
            )

        self._initialize_database()

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(
            self.db_path,
            timeout=30,
            check_same_thread=False,
        )
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA busy_timeout = 30000")
        return connection

    def _initialize_database(self) -> None:
        with self._lock, self._connect() as connection:
            if self.db_path != ":memory:":
                connection.execute("PRAGMA journal_mode = WAL")

            connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS conversations (
                    conversation_id TEXT PRIMARY KEY,
                    summary TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS conversation_messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    conversation_id TEXT NOT NULL,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (conversation_id)
                        REFERENCES conversations(conversation_id)
                        ON DELETE CASCADE
                );

                CREATE INDEX IF NOT EXISTS idx_conversation_messages
                ON conversation_messages(conversation_id, id);
                """
            )

    @staticmethod
    def _now() -> str:
        return datetime.now(timezone.utc).isoformat()

    @staticmethod
    def _validate_conversation_id(conversation_id: str) -> str:
        value = str(conversation_id).strip()
        if not value:
            raise ValueError("conversation_id cannot be empty")
        if len(value) > 200:
            raise ValueError("conversation_id cannot exceed 200 characters")
        return value

    @staticmethod
    def _validate_role(role: str) -> str:
        value = str(role).strip().lower()
        if value not in {"user", "assistant"}:
            raise ValueError("role must be 'user' or 'assistant'")
        return value

    def _ensure_conversation(
        self,
        connection: sqlite3.Connection,
        conversation_id: str,
    ) -> None:
        now = self._now()
        connection.execute(
            """
            INSERT INTO conversations (
                conversation_id, summary, created_at, updated_at
            )
            VALUES (?, '', ?, ?)
            ON CONFLICT(conversation_id) DO NOTHING
            """,
            (conversation_id, now, now),
        )

    def add_message(
        self,
        conversation_id: str,
        role: str,
        content: str,
    ) -> int:
        """Persist one user or assistant message and return its message ID."""
        conversation_id = self._validate_conversation_id(conversation_id)
        role = self._validate_role(role)
        content = str(content).strip()

        if not content:
            raise ValueError("message content cannot be empty")

        now = self._now()

        with self._lock, self._connect() as connection:
            self._ensure_conversation(connection, conversation_id)

            cursor = connection.execute(
                """
                INSERT INTO conversation_messages (
                    conversation_id, role, content, created_at
                )
                VALUES (?, ?, ?, ?)
                """,
                (conversation_id, role, content, now),
            )

            connection.execute(
                """
                UPDATE conversations
                SET updated_at = ?
                WHERE conversation_id = ?
                """,
                (now, conversation_id),
            )

            return int(cursor.lastrowid)

    def get_context(self, conversation_id: str) -> str:
        """Return rolling summary plus recent messages for the LLM."""
        conversation_id = self._validate_conversation_id(conversation_id)

        with self._lock, self._connect() as connection:
            conversation = connection.execute(
                """
                SELECT summary
                FROM conversations
                WHERE conversation_id = ?
                """,
                (conversation_id,),
            ).fetchone()

            summary = conversation["summary"] if conversation else ""

            rows = connection.execute(
                """
                SELECT role, content
                FROM conversation_messages
                WHERE conversation_id = ?
                ORDER BY id DESC
                LIMIT ?
                """,
                (conversation_id, self.keep_messages),
            ).fetchall()

        messages = list(reversed(rows))

        sections: list[str] = []

        if summary.strip():
            sections.append(
                "ROLLING CONVERSATION SUMMARY:\n"
                + summary.strip()
            )

        if messages:
            recent_text = "\n".join(
                f"{row['role'].upper()}: {row['content']}"
                for row in messages
            )
            sections.append(
                "RECENT CONVERSATION MESSAGES:\n"
                + recent_text
            )

        return "\n\n".join(sections)

    def compact(self, conversation_id: str, llm: Any) -> bool:
        """Summarize older messages and retain the newest keep_messages.

        Returns True if compaction happened, False if it was unnecessary.

        Older messages are deleted only after a valid summary is generated
        and successfully stored in the database.
        """
        conversation_id = self._validate_conversation_id(conversation_id)

        with self._lock:
            with self._connect() as connection:
                conversation = connection.execute(
                    """
                    SELECT summary
                    FROM conversations
                    WHERE conversation_id = ?
                    """,
                    (conversation_id,),
                ).fetchone()

                if conversation is None:
                    return False

                previous_summary = conversation["summary"] or ""

                rows = connection.execute(
                    """
                    SELECT id, role, content
                    FROM conversation_messages
                    WHERE conversation_id = ?
                    ORDER BY id ASC
                    """,
                    (conversation_id,),
                ).fetchall()

                excess = len(rows) - self.keep_messages

                if excess <= 0:
                    return False

                old_messages = rows[:excess]
                cutoff_id = int(old_messages[-1]["id"])

                old_text = "\n".join(
                    f"{row['role'].upper()}: {row['content']}"
                    for row in old_messages
                )

            summary_user_prompt = f"""
EXISTING ROLLING SUMMARY:
{previous_summary or "(No previous summary)"}

OLDER MESSAGES TO INCORPORATE:
{old_text}

Create an updated rolling summary incorporating the older messages.
Preserve important existing information unless it has been explicitly
corrected or superseded.
"""

            try:
                result = llm.complete(
                    SUMMARY_SYSTEM_PROMPT,
                    summary_user_prompt,
                )
                updated_summary = _completion_text(result)

                if not updated_summary:
                    logger.warning(
                        "Conversation summarization returned empty output: %s",
                        conversation_id,
                    )
                    return False

                updated_summary = updated_summary[
                    : self.summary_max_chars
                ].strip()

                if not updated_summary:
                    return False

            except Exception:
                logger.exception(
                    "Conversation summarization failed: %s",
                    conversation_id,
                )
                return False

            now = self._now()

            # Commit the summary and deletion together.
            with self._connect() as connection:
                connection.execute("BEGIN IMMEDIATE")

                connection.execute(
                    """
                    UPDATE conversations
                    SET summary = ?, updated_at = ?
                    WHERE conversation_id = ?
                    """,
                    (updated_summary, now, conversation_id),
                )

                connection.execute(
                    """
                    DELETE FROM conversation_messages
                    WHERE conversation_id = ?
                      AND id <= ?
                    """,
                    (conversation_id, cutoff_id),
                )

                connection.commit()

            logger.info(
                "Conversation compacted: %s; summarized %s messages",
                conversation_id,
                excess,
            )
            return True

    def clear(self, conversation_id: str) -> None:
        """Delete a conversation and all its messages."""
        conversation_id = self._validate_conversation_id(conversation_id)

        with self._lock, self._connect() as connection:
            connection.execute(
                """
                DELETE FROM conversation_messages
                WHERE conversation_id = ?
                """,
                (conversation_id,),
            )

            connection.execute(
                """
                DELETE FROM conversations
                WHERE conversation_id = ?
                """,
                (conversation_id,),
            )

    def stats(self, conversation_id: str) -> dict[str, Any]:
        """Return basic conversation storage statistics."""
        conversation_id = self._validate_conversation_id(conversation_id)

        with self._lock, self._connect() as connection:
            conversation = connection.execute(
                """
                SELECT summary, created_at, updated_at
                FROM conversations
                WHERE conversation_id = ?
                """,
                (conversation_id,),
            ).fetchone()

            count = connection.execute(
                """
                SELECT COUNT(*) AS count
                FROM conversation_messages
                WHERE conversation_id = ?
                """,
                (conversation_id,),
            ).fetchone()["count"]

        return {
            "conversation_id": conversation_id,
            "exists": conversation is not None,
            "message_count": int(count),
            "summary_chars": (
                len(conversation["summary"]) if conversation else 0
            ),
            "created_at": (
                conversation["created_at"] if conversation else None
            ),
            "updated_at": (
                conversation["updated_at"] if conversation else None
            ),
        }
