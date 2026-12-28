"""Persistent storage for chat messages in PostgreSQL.

Has the same load, save and delete methods as ChatStore (SQLite), and is used
instead of it when DATABASE_URL is set.
"""

import json

import psycopg
from langchain_core.messages import BaseMessage, messages_from_dict, messages_to_dict

from api.chat_store import _CREATE_TABLE


class PostgresChatStore:
    """Loads, saves and deletes the messages of a chat session.

    The methods block: call them through asyncio.to_thread from async code. Each
    call opens its own short-lived connection. Leaving its `with` block commits
    on success, rolls back on an error, and closes it.
    """

    def __init__(self, url: str):
        self._url = url

    def _connect(self) -> psycopg.Connection:
        connection = psycopg.connect(self._url, connect_timeout=10)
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
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT message, sent_at FROM chat_messages"
                " WHERE session_id = %s ORDER BY position",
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
        with self._connect() as connection:
            connection.execute(
                "DELETE FROM chat_messages WHERE session_id = %s", (session_id,)
            )
            with connection.cursor() as cursor:
                cursor.executemany(
                    "INSERT INTO chat_messages (session_id, position, message, sent_at)"
                    " VALUES (%s, %s, %s, %s)",
                    rows,
                )

    def delete(self, session_id: str) -> bool:
        """Remove the session's messages. True when there were any."""
        with self._connect() as connection:
            cursor = connection.execute(
                "DELETE FROM chat_messages WHERE session_id = %s", (session_id,)
            )
            return cursor.rowcount > 0
