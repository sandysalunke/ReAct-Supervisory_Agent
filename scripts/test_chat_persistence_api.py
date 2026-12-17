"""Chat messages are kept in persistent storage (SQLite) and served from it.

The workflow is replaced by a fake; the chat API and the store run for real, on a
database file in the test's temporary directory. A backend restart is simulated by
emptying the in-memory sessions and opening a new store on the same file.
"""
import os
import sqlite3
import sys
import uuid
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

# A valid dummy instrumentation key so the Azure Monitor configuration does not fail.
os.environ.setdefault(
    "APPLICATIONINSIGHTS_CONNECTION_STRING", f"InstrumentationKey={uuid.uuid4()}"
)

from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from api import chat, chat_store
from api.app import app
from api.chat_store import ChatStore
from graphs import supervisor_graph

client = TestClient(app)


class FakeWorkflowService:
    """Interrupts or fails when asked to, otherwise echoes the prompt."""

    requests: list[dict] = []

    def __init__(self, request):
        self.request = request
        FakeWorkflowService.requests.append(request)

    async def invoke(self, request):
        prompt = request["user_input"]
        if prompt == "interrupt me":
            return {
                "thread_id": "thread-1",
                "workflow_status": "INTERRUPTED",
                "data": {
                    "messages": [
                        HumanMessage(content=prompt),
                        SystemMessage(
                            content="Should I continue?",
                            additional_kwargs={
                                "thread_id": "thread-1",
                                "workflow_status": "INTERRUPTED",
                                "interrupt_ids": ["interrupt-1"],
                            },
                        ),
                    ]
                },
            }
        if prompt == "fail":
            raise RuntimeError("planner exploded")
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


@pytest.fixture
def db_path(tmp_path, monkeypatch):
    """A store of this test's own, and in-memory sessions put back afterwards."""
    path = tmp_path / "chat.db"
    monkeypatch.setattr(chat, "_store", ChatStore(path))
    monkeypatch.setattr(chat, "_sessions", {})
    FakeWorkflowService.requests = []
    with patch.object(supervisor_graph, "WorkflowService", FakeWorkflowService):
        yield path


def _restart(monkeypatch, path):
    """What a backend restart does to the chat module: memory gone, same file."""
    monkeypatch.setattr(chat, "_sessions", {})
    monkeypatch.setattr(chat, "_store", ChatStore(path))


def _post(message, session_id=None):
    data = {"message": message}
    if session_id is not None:
        data["session_id"] = session_id
    response = client.post("/api/chat", data=data)
    assert response.status_code == 200, response.text
    return response.json()


def _stored_rows(path, session_id):
    with closing(sqlite3.connect(path)) as connection:
        return connection.execute(
            "SELECT position, sent_at FROM chat_messages"
            " WHERE session_id = ? ORDER BY position",
            (session_id,),
        ).fetchall()


def _texts(payload):
    return [message["segments"][0]["text"] for message in payload["messages"]]


def test_history_of_an_existing_session_is_returned(db_path):
    first = _post("hello")
    session_id = first["session_id"]
    second = _post("more", session_id)
    assert second["session_id"] == session_id

    history = client.get(f"/api/chat/{session_id}")
    assert history.status_code == 200
    body = history.json()
    assert body["session_id"] == session_id
    assert body["messages"] == first["messages"] + second["messages"]
    assert _texts(body) == ["hello", "echo: hello", "more", "echo: more"]


def test_a_successful_turn_is_written_to_the_database_file(db_path):
    first = _post("hello")
    session_id = first["session_id"]

    rows = _stored_rows(db_path, session_id)
    assert [position for position, _ in rows] == [0, 1]
    assert [sent_at for _, sent_at in rows] == [
        message["sent_at"] for message in first["messages"]
    ]

    second = _post("more", session_id)
    rows = _stored_rows(db_path, session_id)
    assert [position for position, _ in rows] == [0, 1, 2, 3]
    assert [sent_at for _, sent_at in rows] == [
        message["sent_at"] for message in first["messages"] + second["messages"]
    ]


def test_history_survives_a_backend_restart(db_path, monkeypatch):
    first = _post("hello")
    session_id = first["session_id"]
    second = _post("interrupt me", session_id)
    before = client.get(f"/api/chat/{session_id}").json()

    _restart(monkeypatch, db_path)
    assert session_id not in chat._sessions

    after = client.get(f"/api/chat/{session_id}")
    assert after.status_code == 200
    # Same messages, order, roles, sent_at values and interrupted flag.
    assert after.json()["messages"] == first["messages"] + second["messages"]
    assert after.json()["messages"] == before["messages"]
    assert after.json()["messages"][3]["interrupted"] is True
    assert after.json()["session_id"] == session_id
    # Only the messages are persisted, not the uploaded file.
    assert after.json()["uploaded_file_name"] == ""


def test_a_session_continues_under_the_same_id_after_a_restart(db_path, monkeypatch):
    first = _post("hello")
    session_id = first["session_id"]

    _restart(monkeypatch, db_path)

    second = _post("more", session_id)
    assert second["session_id"] == session_id
    # The workflow saw the stored turn as chat history.
    restored_history = FakeWorkflowService.requests[-1]["chat_history"]
    assert [type(message) for message in restored_history] == [HumanMessage, AIMessage]
    assert [message.content for message in restored_history] == ["hello", "echo: hello"]

    _restart(monkeypatch, db_path)
    history = client.get(f"/api/chat/{session_id}").json()
    assert history["messages"] == first["messages"] + second["messages"]


def test_an_unknown_session_is_not_found_and_shows_no_other_session(db_path):
    other = _post("private")
    unknown_id = str(uuid.uuid4())

    response = client.get(f"/api/chat/{unknown_id}")
    assert response.status_code == 404
    assert response.json() == {"detail": "Chat session not found."}
    assert "private" not in response.text
    assert unknown_id not in chat._sessions
    assert _stored_rows(db_path, unknown_id) == []

    # The other session is untouched.
    assert _texts(client.get(f"/api/chat/{other['session_id']}").json()) == [
        "private",
        "echo: private",
    ]


def test_a_deleted_session_is_gone_from_memory_and_from_the_database(
    db_path, monkeypatch
):
    session_id = _post("hello")["session_id"]
    kept_id = _post("keep me")["session_id"]
    assert len(_stored_rows(db_path, session_id)) == 2

    assert client.delete(f"/api/chat/{session_id}").status_code == 204

    assert client.get(f"/api/chat/{session_id}").status_code == 404
    assert _stored_rows(db_path, session_id) == []
    _restart(monkeypatch, db_path)
    assert client.get(f"/api/chat/{session_id}").status_code == 404
    # The other session keeps its messages.
    assert _texts(client.get(f"/api/chat/{kept_id}").json()) == [
        "keep me",
        "echo: keep me",
    ]


def test_a_session_can_be_deleted_after_a_restart(db_path, monkeypatch):
    session_id = _post("hello")["session_id"]
    _restart(monkeypatch, db_path)

    assert client.delete(f"/api/chat/{session_id}").status_code == 204
    assert _stored_rows(db_path, session_id) == []
    assert client.get(f"/api/chat/{session_id}").status_code == 404


def test_deleting_an_unknown_session_is_not_found_and_leaves_others_alone(db_path):
    kept_id = _post("keep me")["session_id"]

    response = client.delete(f"/api/chat/{uuid.uuid4()}")
    assert response.status_code == 404
    assert response.json() == {"detail": "Chat session not found."}

    assert len(_stored_rows(db_path, kept_id)) == 2
    assert _texts(client.get(f"/api/chat/{kept_id}").json()) == [
        "keep me",
        "echo: keep me",
    ]
    # Deleting twice: the second time the session is unknown.
    assert client.delete(f"/api/chat/{kept_id}").status_code == 204
    assert client.delete(f"/api/chat/{kept_id}").status_code == 404


def test_a_new_chat_gets_a_fresh_id_and_its_messages_are_stored(db_path, monkeypatch):
    without_id = _post("hello")
    assert uuid.UUID(without_id["session_id"])

    # As before: an id the server does not know is replaced by a new one.
    supplied = str(uuid.uuid4())
    with_unknown_id = _post("hi there", supplied)
    assert with_unknown_id["session_id"] not in (supplied, without_id["session_id"])
    assert _stored_rows(db_path, supplied) == []

    _restart(monkeypatch, db_path)
    assert client.get(f"/api/chat/{supplied}").status_code == 404
    for created, texts in (
        (without_id, ["hello", "echo: hello"]),
        (with_unknown_id, ["hi there", "echo: hi there"]),
    ):
        history = client.get(f"/api/chat/{created['session_id']}").json()
        assert history["messages"] == created["messages"]
        assert _texts(history) == texts


def test_a_failed_workflow_stores_nothing(db_path):
    session_id = _post("hello")["session_id"]

    failed = client.post("/api/chat", data={"message": "fail", "session_id": session_id})
    assert failed.status_code == 500
    assert "planner exploded" in failed.json()["detail"]
    assert client.post("/api/chat", data={"message": "   "}).status_code == 422

    assert len(_stored_rows(db_path, session_id)) == 2
    assert _texts(client.get(f"/api/chat/{session_id}").json()) == [
        "hello",
        "echo: hello",
    ]
    # The failed first message of a new chat left no rows either.
    client.post("/api/chat", data={"message": "fail"})
    with closing(sqlite3.connect(db_path)) as connection:
        session_ids = connection.execute(
            "SELECT DISTINCT session_id FROM chat_messages"
        ).fetchall()
    assert session_ids == [(session_id,)]


def test_a_failed_save_is_an_error_and_leaves_the_session_unchanged(
    db_path, monkeypatch
):
    session_id = _post("hello")["session_id"]

    def broken_save(*args):
        raise sqlite3.OperationalError("disk is full")

    with monkeypatch.context() as broken:
        broken.setattr(chat._store, "save", broken_save)
        failed = client.post(
            "/api/chat", data={"message": "more", "session_id": session_id}
        )
    assert failed.status_code == 500
    assert failed.json() == {"detail": "The chat history could not be stored."}

    # Memory and the store still agree: neither has the turn that was not saved.
    assert len(chat._sessions[session_id].chat_history) == 2
    assert len(_stored_rows(db_path, session_id)) == 2
    assert _texts(client.get(f"/api/chat/{session_id}").json()) == [
        "hello",
        "echo: hello",
    ]


def test_a_session_seeded_in_memory_is_stored_whole_on_its_next_turn(
    db_path, monkeypatch
):
    session_id = str(uuid.uuid4())
    chat._sessions[session_id] = chat.ChatSession(
        chat_history=[HumanMessage(content="old"), AIMessage(content="older answer")],
        sent_at=["2024-01-01T00:00:00+00:00"],
    )

    posted = _post("new", session_id)
    assert posted["session_id"] == session_id

    _restart(monkeypatch, db_path)
    history = client.get(f"/api/chat/{session_id}").json()
    assert _texts(history) == ["old", "older answer", "new", "echo: new"]
    assert history["messages"][0]["sent_at"] == "2024-01-01T00:00:00+00:00"
    # No time was recorded for the second message: sent_at is left out.
    assert "sent_at" not in history["messages"][1]
    assert history["messages"][2:] == posted["messages"]


def test_a_turn_that_ends_after_its_session_was_deleted_is_not_stored(db_path):
    session_id = _post("hello")["session_id"]

    class DeletingWorkflowService(FakeWorkflowService):
        async def invoke(self, request):
            # The DELETE arrives while this turn is still running.
            await chat.delete_session(session_id)
            return await super().invoke(request)

    with patch.object(supervisor_graph, "WorkflowService", DeletingWorkflowService):
        response = client.post(
            "/api/chat", data={"message": "late", "session_id": session_id}
        )
    assert response.status_code == 200

    assert _stored_rows(db_path, session_id) == []
    assert client.get(f"/api/chat/{session_id}").status_code == 404


def test_store_round_trip_keeps_messages_times_and_serialisation(tmp_path):
    path = tmp_path / "nested" / "store.db"
    messages = [
        HumanMessage(content="What were sales? 'quoted' \"double\" – ünïcödé"),
        AIMessage(content="Here is the chart.\n./data/images/chart.png"),
        SystemMessage(
            content="Should I continue?",
            additional_kwargs={
                "thread_id": "thread-9",
                "workflow_status": "INTERRUPTED",
                "interrupt_ids": ["interrupt-1", "interrupt-2"],
            },
        ),
    ]
    sent_at = ["2024-01-01T00:00:00+00:00", None, "2024-01-01T00:00:05+00:00"]

    ChatStore(path).save("session-a", messages, sent_at)
    # A second instance on the same file, as after a restart.
    loaded = ChatStore(path).load("session-a")

    assert loaded is not None
    loaded_messages, loaded_sent_at = loaded
    assert loaded_sent_at == sent_at
    assert [type(message) for message in loaded_messages] == [
        HumanMessage,
        AIMessage,
        SystemMessage,
    ]
    assert [message.content for message in loaded_messages] == [
        message.content for message in messages
    ]
    assert loaded_messages[2].additional_kwargs == messages[2].additional_kwargs
    assert [
        chat.serialize_message(message, time)
        for message, time in zip(loaded_messages, loaded_sent_at)
    ] == [chat.serialize_message(message, time) for message, time in zip(messages, sent_at)]


def test_store_keeps_sessions_apart_and_replaces_on_save(tmp_path):
    store = ChatStore(tmp_path / "store.db")
    assert store.load("session-a") is None
    assert store.delete("session-a") is False

    store.save("session-a", [HumanMessage(content="a1")], ["2024-01-01T00:00:00+00:00"])
    store.save("session-b", [HumanMessage(content="b1"), AIMessage(content="b2")], [])

    # A short sent_at list is padded with None.
    b_messages, b_sent_at = store.load("session-b")
    assert [message.content for message in b_messages] == ["b1", "b2"]
    assert b_sent_at == [None, None]

    # Saving replaces the session's rows; it does not append to them.
    store.save(
        "session-a",
        [HumanMessage(content="a1"), AIMessage(content="a2")],
        ["2024-01-01T00:00:00+00:00", "2024-01-01T00:00:01+00:00"],
    )
    a_messages, a_sent_at = store.load("session-a")
    assert [message.content for message in a_messages] == ["a1", "a2"]
    assert a_sent_at == ["2024-01-01T00:00:00+00:00", "2024-01-01T00:00:01+00:00"]

    assert store.delete("session-a") is True
    assert store.load("session-a") is None
    assert store.delete("session-a") is False
    assert [message.content for message in store.load("session-b")[0]] == ["b1", "b2"]


def test_store_treats_a_session_id_as_data_not_as_sql(tmp_path):
    store = ChatStore(tmp_path / "store.db")
    store.save("session-a", [HumanMessage(content="a1")], [None])
    hostile_id = "x' OR '1'='1"

    assert store.load(hostile_id) is None
    assert store.delete(hostile_id) is False
    assert store.delete("'; DROP TABLE chat_messages; --") is False
    assert [message.content for message in store.load("session-a")[0]] == ["a1"]

    store.save(hostile_id, [HumanMessage(content="odd id")], [None])
    assert [message.content for message in store.load(hostile_id)[0]] == ["odd id"]


def test_database_path_comes_from_the_environment_or_the_data_directory(monkeypatch):
    monkeypatch.setenv("CHAT_DB_PATH", os.path.join("somewhere", "chats.db"))
    assert chat_store.default_db_path() == Path("somewhere") / "chats.db"

    monkeypatch.delenv("CHAT_DB_PATH")
    assert chat_store.default_db_path() == chat_store.DATA_DIR / "chat_history.db"


def test_the_test_run_does_not_use_the_repository_data_directory():
    # conftest.py points CHAT_DB_PATH at a temporary file before api.chat is imported.
    data_dir = chat_store.DATA_DIR.resolve()
    assert not chat._store.db_path.resolve().is_relative_to(data_dir)
