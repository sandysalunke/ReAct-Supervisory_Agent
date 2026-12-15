"""Guards for the part of the chat that the time-label change must leave alone.

The new label is computed in the browser from each message's ``sent_at``. The chat API must
keep returning the messages in conversation order, with their roles and content, and with the
raw ISO-8601 UTC ``sent_at`` exactly as stored: the screen orders the messages as the API
returns them and derives every label from that value. The workflow is replaced by a fake, as
in scripts/test_api.py; everything in api/chat.py runs for real.
"""
import os
import sys
import uuid
from datetime import datetime, timedelta
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

# Use a valid UUID for a dummy instrumentation key so azure monitor config doesn't fail
os.environ.setdefault(
    "APPLICATIONINSIGHTS_CONNECTION_STRING", f"InstrumentationKey={uuid.uuid4()}"
)

from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from api import chat
from api.app import app
from graphs import supervisor_graph

client = TestClient(app)


class EchoWorkflowService:
    """Stands in for the supervisor workflow: answers every prompt with an echo."""

    def __init__(self, request):
        self.request = request

    async def invoke(self, request):
        return self._completed(request["user_input"])

    async def resume(self, user_response, thread_id):
        return self._completed(user_response)

    @staticmethod
    def _completed(prompt):
        return {
            "thread_id": "thread-1",
            "workflow_status": "COMPLETED",
            "data": {
                "messages": [
                    HumanMessage(content=prompt),
                    AIMessage(content=f"echo: {prompt}"),
                ]
            },
        }


def _text(message: dict) -> str:
    return "".join(segment.get("text", "") for segment in message["segments"])


def _parse_utc(value) -> datetime:
    """The value as a datetime; fails unless it is an ISO-8601 time in UTC."""
    assert isinstance(value, str), value
    parsed = datetime.fromisoformat(value)
    assert parsed.utcoffset() == timedelta(0), value
    return parsed


def test_api_still_returns_messages_in_order_with_raw_utc_sent_at():
    session_id = None
    try:
        with patch.object(supervisor_graph, "WorkflowService", EchoWorkflowService):
            first = client.post("/api/chat", data={"message": "first question"})
            assert first.status_code == 200, first.text
            session_id = first.json()["session_id"]
            second = client.post(
                "/api/chat", data={"message": "second question", "session_id": session_id}
            )
            assert second.status_code == 200, second.text

        posted = first.json()["messages"] + second.json()["messages"]
        response = client.get(f"/api/chat/{session_id}")
        assert response.status_code == 200, response.text
        history = response.json()["messages"]

        # The conversation comes back in the order it happened, content untouched.
        assert [message["role"] for message in history] == [
            "user",
            "assistant",
            "user",
            "assistant",
        ]
        assert [_text(message) for message in history] == [
            "first question",
            "echo: first question",
            "second question",
            "echo: second question",
        ]

        # Every message still carries the raw UTC time, not a display label, in order.
        times = [_parse_utc(message.get("sent_at")) for message in history]
        assert times == sorted(times)
        assert [message["sent_at"] for message in history] == [
            message["sent_at"] for message in posted
        ]
    finally:
        if session_id is not None:
            client.delete(f"/api/chat/{session_id}")


def test_api_returns_stored_times_of_any_age_unchanged():
    # Stored times from different days, weeks and months, plus messages with no time.
    stored = [
        "2025-12-25T10:30:00.123456+00:00",
        "2026-05-06T09:15:00+00:00",
        None,
        "2026-05-13T21:05:00.000001+00:00",
        "2026-05-14T09:15:30.654321+00:00",
    ]
    session_id = f"aged-{uuid.uuid4().hex}"
    chat._sessions[session_id] = chat.ChatSession(
        chat_history=[
            HumanMessage(content="from last year"),
            AIMessage(content="from last week"),
            SystemMessage(content="a note without a time"),
            HumanMessage(content="from yesterday"),
            AIMessage(content="from today"),
        ],
        sent_at=list(stored),
    )
    try:
        response = client.get(f"/api/chat/{session_id}")
        assert response.status_code == 200, response.text
        history = response.json()["messages"]

        assert [message["role"] for message in history] == [
            "user",
            "assistant",
            "system",
            "user",
            "assistant",
        ]
        assert [_text(message) for message in history] == [
            "from last year",
            "from last week",
            "a note without a time",
            "from yesterday",
            "from today",
        ]
        # The stored value is handed over exactly, whatever its age; no time means no field.
        assert [message.get("sent_at") for message in history] == stored
        assert "sent_at" not in history[2]
    finally:
        chat._sessions.pop(session_id, None)
