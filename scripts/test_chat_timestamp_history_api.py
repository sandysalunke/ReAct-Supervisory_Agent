"""Guards for the chat API while the timestamp presentation changes (AC-5).

The change is to how the chat screen presents a message's time. The messages the screen
loads must stay the same: same order, same roles and content, and the stored ``sent_at``
values as ISO-8601 UTC, not as a display label. The workflow is replaced by a fake;
the chat API itself runs for real.
"""
import os
import sys
import uuid
from datetime import UTC, datetime, timedelta
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

# A valid dummy instrumentation key so the Azure Monitor configuration does not fail.
os.environ.setdefault(
    "APPLICATIONINSIGHTS_CONNECTION_STRING", f"InstrumentationKey={uuid.uuid4()}"
)

from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage, HumanMessage

from api import chat
from api.app import app

client = TestClient(app)


class EchoWorkflowService:
    """Stands in for the LangGraph workflow: answers with an echo of the prompt."""

    def __init__(self, request):
        self.request = request

    async def invoke(self, request):
        prompt = request["user_input"]
        return self._completed(prompt, f"echo: {prompt}")

    async def resume(self, user_response, thread_id):
        return self._completed(user_response, f"resumed {thread_id}")

    @staticmethod
    def _completed(prompt, answer):
        return {
            "thread_id": "thread-1",
            "workflow_status": "COMPLETED",
            "data": {
                "messages": [HumanMessage(content=prompt), AIMessage(content=answer)]
            },
        }


def _parse_utc(value):
    assert isinstance(value, str), value
    parsed = datetime.fromisoformat(value)
    assert parsed.utcoffset() == timedelta(0), value
    return parsed


def test_history_with_messages_of_several_ages_loads_in_order_with_stored_times():
    now = datetime.now(UTC)
    ages = [
        timedelta(days=40),
        timedelta(days=40) - timedelta(seconds=20),
        timedelta(days=9),
        timedelta(days=3),
        timedelta(days=1),
        timedelta(minutes=5),
    ]
    stored = [(now - age).isoformat() for age in ages]
    texts = [
        "an old question",
        "an old answer",
        "last week's question",
        "an answer from three days ago",
        "yesterday's question",
        "today's answer",
    ]
    history = [
        HumanMessage(content=texts[0]),
        AIMessage(content=texts[1]),
        HumanMessage(content=texts[2]),
        AIMessage(content=texts[3]),
        HumanMessage(content=texts[4]),
        AIMessage(content=texts[5]),
    ]
    session_id = f"ages-{uuid.uuid4().hex}"
    chat._sessions[session_id] = chat.ChatSession(
        chat_history=history, sent_at=list(stored)
    )
    try:
        response = client.get(f"/api/chat/{session_id}")
        assert response.status_code == 200, response.text
        messages = response.json()["messages"]
    finally:
        chat._sessions.pop(session_id, None)

    assert [message["role"] for message in messages] == [
        "user",
        "assistant",
        "user",
        "assistant",
        "user",
        "assistant",
    ]
    assert [message["segments"] for message in messages] == [
        [{"type": "text", "text": text}] for text in texts
    ]
    # The stored values come back untouched, whatever the age of the message.
    assert [message["sent_at"] for message in messages] == stored
    times = [_parse_utc(message["sent_at"]) for message in messages]
    assert times == sorted(times)


def test_sent_messages_and_reloaded_history_keep_order_and_iso_utc_times():
    from graphs import supervisor_graph

    started = datetime.now(UTC)
    with patch.object(supervisor_graph, "WorkflowService", EchoWorkflowService):
        first = client.post("/api/chat", data={"message": "hello"})
        assert first.status_code == 200, first.text
        first_body = first.json()
        session_id = first_body["session_id"]
        second = client.post(
            "/api/chat", data={"message": "and again", "session_id": session_id}
        )
        assert second.status_code == 200, second.text
        second_body = second.json()
    finished = datetime.now(UTC)

    try:
        posted = first_body["messages"] + second_body["messages"]
        assert [message["role"] for message in posted] == [
            "user",
            "assistant",
            "user",
            "assistant",
        ]
        assert [message["segments"][0]["text"] for message in posted] == [
            "hello",
            "echo: hello",
            "and again",
            "echo: and again",
        ]
        times = [_parse_utc(message["sent_at"]) for message in posted]
        assert times == sorted(times)
        assert started <= times[0] and times[-1] <= finished

        history = client.get(f"/api/chat/{session_id}")
        assert history.status_code == 200, history.text
        assert history.json()["messages"] == posted
    finally:
        assert client.delete(f"/api/chat/{session_id}").status_code == 204
