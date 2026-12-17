"""Persistent storage for chat messages: one local SQLite file.

Only the messages and their sent_at times are stored. The uploaded file and the
workflow checkpointer stay in memory.
"""

import json
import os
import sqlite3
from contextlib import closing
from pathlib import Path

from langchain_core.messages import BaseMessage, messages_from_dict, messages_to_dict

from api.paths import DATA_DIR

_CREATE_TABLE = """
CREATE TABLE IF NOT EXISTS chat_messages (
    session_id TEXT NOT NULL,
    position INTEGER NOT NULL,
    message TEXT NOT NULL,
    sent_at TEXT NULL,
    PRIMARY KEY (session_id, position)
)
"""


def default_db_path() -> Path:
    """CHAT_DB_PATH when set, otherwise data/chat_history.db."""
    configured_path = os.environ.get("CHAT_DB_PATH")
    if configured_path:
        return Path(configured_path)
    return DATA_DIR / "chat_history.db"


class ChatStore:
    """Loads, saves and deletes the messages of a chat session.

    The methods block: call them through asyncio.to_thread from async code. Each
    call opens its own short-lived connection and closes it again.
    """

    def __init__(self, db_path: str | Path):
        self.db_path = Path(db_path)

    def _connect(self) -> sqlite3.Connection:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        connection = sqlite3.connect(self.db_path)
        try:
            connection.execute(_CREATE_TABLE)
        except Exception:
            connection.close()
            raise
        return connection

    def load(
        self, session_id: str
    ) -> tuple[list[BaseMessage], list[str | None]] | None:
        """The session's messages and sent_at values in order, or None if it has none."""
        with closing(self._connect()) as connection:
            rows = connection.execute(
                "SELECT message, sent_at FROM chat_messages"
                " WHERE session_id = ? ORDER BY position",
                (session_id,),
            ).fetchall()
        if not rows:
            return None
        chat_history = messages_from_dict([json.loads(row[0]) for row in rows])
        return chat_history, [row[1] for row in rows]

    def save(
        self,
        session_id: str,
        chat_history: list[BaseMessage],
        sent_at: list[str | None],
    ) -> None:
        """Replace the session's stored messages, in one transaction."""
        # Serialised first, so a message that cannot be stored changes nothing.
        rows = [
            (
                session_id,
                position,
                json.dumps(message),
                sent_at[position] if position < len(sent_at) else None,
            )
            for position, message in enumerate(messages_to_dict(chat_history))
        ]
        with closing(self._connect()) as connection:
            # Commits on success, rolls back if either statement fails.
            with connection:
                connection.execute(
                    "DELETE FROM chat_messages WHERE session_id = ?", (session_id,)
                )
                connection.executemany(
                    "INSERT INTO chat_messages (session_id, position, message, sent_at)"
                    " VALUES (?, ?, ?, ?)",
                    rows,
                )

    def delete(self, session_id: str) -> bool:
        """Remove the session's messages. True when there were any."""
        with closing(self._connect()) as connection:
            with connection:
                cursor = connection.execute(
                    "DELETE FROM chat_messages WHERE session_id = ?", (session_id,)
                )
                return cursor.rowcount > 0
