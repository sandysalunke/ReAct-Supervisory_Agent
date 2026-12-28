import asyncio
import logging
import os
import threading
import uuid
from dataclasses import dataclass, field
from datetime import UTC, datetime

from fastapi import APIRouter, File, Form, HTTPException, Response, UploadFile
from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)

from api.chat_store import ChatStore, default_db_path
from api.files import image_url
from api.pg_chat_store import PostgresChatStore
from utils.image_display import split_local_image_paths

logger = logging.getLogger(__name__)
router = APIRouter(tags=["chat"])


@dataclass
class ChatSession:
    """Per-browser-session state (what Streamlit kept in st.session_state)."""

    chat_history: list[BaseMessage] = field(default_factory=list)
    # Parallel to chat_history: entry i is when message i was sent (UTC), or
    # None when unknown. Kept out of the messages, which go into agent prompts.
    sent_at: list[str | None] = field(default_factory=list)
    # Remembered so the user can keep referencing a file without re-uploading it.
    uploaded_file_path: str = ""
    uploaded_file_name: str = ""
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)


# A cache in front of _store. The messages and their sent_at times are persisted
# and survive a restart; the uploaded file and the lock live only here (and the
# workflow checkpointer is in memory too).
_sessions: dict[str, ChatSession] = {}
# PostgreSQL when DATABASE_URL is set, otherwise a local SQLite file.
_database_url = os.getenv("DATABASE_URL")
_store = (
    PostgresChatStore(_database_url)
    if _database_url
    else ChatStore(default_db_path())
)
# Makes "is the session still there? then save" one step with respect to a
# delete, so a turn that finishes after a DELETE cannot bring the session back.
_store_lock = threading.Lock()


def _save_if_current(
    session_id: str,
    session: ChatSession,
    chat_history: list[BaseMessage],
    sent_at: list[str | None],
) -> None:
    """Persist the session's messages, unless it was deleted in the meantime."""
    with _store_lock:
        if _sessions.get(session_id) is session:
            _store.save(session_id, chat_history, sent_at)


def _delete_stored(session_id: str) -> bool:
    with _store_lock:
        return _store.delete(session_id)


async def _restore_session(session_id: str) -> ChatSession | None:
    """The session from memory or, after a restart, from the store; else None."""
    session = _sessions.get(session_id)
    if session is not None:
        return session
    try:
        stored = await asyncio.to_thread(_store.load, session_id)
    except Exception as error:
        logger.exception("Could not read chat history for session %s", session_id)
        raise HTTPException(
            status_code=500, detail="The chat history could not be read."
        ) from error
    if stored is None:
        return None
    chat_history, sent_at = stored
    # setdefault: a concurrent request may have restored it while we were reading.
    return _sessions.setdefault(
        session_id, ChatSession(chat_history=chat_history, sent_at=sent_at)
    )


def _utc_now() -> str:
    return datetime.now(UTC).isoformat()
    
def _is_interrupted(message: BaseMessage) -> bool:
    return message.additional_kwargs.get("workflow_status") == "INTERRUPTED"


def _content_text(content) -> str:
    return content if isinstance(content, str) else str(content)


def serialize_message(message: BaseMessage, sent_at: str | None = None) -> dict:
    serialized = _serialize_content(message)
    if sent_at is not None:
        # Left out, not null, for messages without a recorded time.
        serialized["sent_at"] = sent_at
    return serialized

def _serialize_content(message: BaseMessage) -> dict:
    text = _content_text(message.content)

    if isinstance(message, AIMessage):
        segments = []
        for segment_text, image_path in split_local_image_paths(text):
            if image_path is None:
                if segment_text:
                    segments.append({"type": "text", "text": segment_text})
                continue
            url = image_url(image_path)
            if url is None:
                # Only images under ./data are served; show other paths as text.
                segments.append({"type": "text", "text": str(image_path)})
            else:
                segments.append({"type": "image", "url": url})
        return {"role": "assistant", "segments": segments}

    if isinstance(message, HumanMessage):
        role = "user"
    elif isinstance(message, ToolMessage):
        role = "tool"
    elif isinstance(message, SystemMessage):
        role = "system"
    else:
        role = message.type

    return {
        "role": role,
        "segments": [{"type": "text", "text": text}],
        "interrupted": _is_interrupted(message),
    }


def _session_payload(session_id: str, session: ChatSession) -> dict:
    # Read both lists once: send_message replaces them rather than mutating.
    chat_history = session.chat_history
    sent_at = session.sent_at
    return {
        "session_id": session_id,
        "messages": [
            serialize_message(
                message, sent_at[index] if index < len(sent_at) else None
            )
            for index, message in enumerate(chat_history)
        ],
        "uploaded_file_name": session.uploaded_file_name,
    }


def _save_upload(filename: str, file_object) -> str:
    # Imported here, in a worker thread: loading the document parsers takes
    # several seconds and must not block the event loop.
    from helpers import file_operations

    return file_operations.save_uploaded_file(filename, file_object)


async def _run_workflow(session: ChatSession, prompt: str) -> dict:
    from graphs.supervisor_graph import WorkflowService
    from utils.tracing import tracer

    chat_history = session.chat_history
    with tracer.start_as_current_span(
        "User workflow", attributes={"user.workflow": "Begins"}
    ):
        if chat_history and _is_interrupted(chat_history[-1]):
            # Resume the interrupted workflow with the user's answer.
            interrupted_kwargs = chat_history[-1].additional_kwargs
            thread_id = interrupted_kwargs.get("thread_id")
            request = {
                "thread_id": thread_id,
                "workflow_status": "INTERRUPTED",
                "interrupt_ids": interrupted_kwargs.get("interrupt_ids", []),
                "user_input": prompt,
                "uploaded_file": session.uploaded_file_path,
                "chat_history": chat_history,
            }
            return await WorkflowService(request).resume(prompt, thread_id)

        request = {
            "user_input": prompt,
            "uploaded_file": session.uploaded_file_path,
            "chat_history": chat_history,
        }
        return await WorkflowService(request).invoke(request)


@router.post("/chat")
async def send_message(
    message: str = Form(...),
    session_id: str | None = Form(None),
    file: UploadFile | None = File(None),
):
    prompt = message.strip()
    if not prompt:
        raise HTTPException(status_code=422, detail="The message must not be empty.")

    # Taken before waiting on the session lock: when the server got the message.
    received_at = _utc_now()
    session = None if session_id is None else await _restore_session(session_id)
    if session is None:
        session_id = str(uuid.uuid4())
        session = _sessions[session_id] = ChatSession()

    # One workflow at a time per session, so history stays in order.
    async with session.lock:
        if file is not None and file.filename:
            session.uploaded_file_path = await asyncio.to_thread(
                _save_upload, file.filename, file.file
            )
            session.uploaded_file_name = file.filename

        try:
            result = await _run_workflow(session, prompt)
        except Exception as error:
            logger.exception("Workflow failed for session %s", session_id)
            raise HTTPException(
                status_code=500, detail=f"The workflow failed: {error}"
            ) from error
        replied_at = _utc_now()

        new_messages = result["data"]["messages"]
        new_sent_at = [
            received_at if isinstance(new_message, HumanMessage) else replied_at
            for new_message in new_messages
        ]
        # Keep sent_at in step with chat_history: older messages have no time.
        known_sent_at = session.sent_at[: len(session.chat_history)]
        padding = [None] * (len(session.chat_history) - len(known_sent_at))
        sent_at = known_sent_at + padding + new_sent_at
        chat_history = session.chat_history + new_messages

        # Stored before the session is updated, so memory never holds a turn
        # that the store lacks.
        try:
            await asyncio.to_thread(
                _save_if_current, session_id, session, chat_history, sent_at
            )
        except Exception as error:
            logger.exception("Could not store chat history for session %s", session_id)
            raise HTTPException(
                status_code=500, detail="The chat history could not be stored."
            ) from error
        session.sent_at = sent_at
        session.chat_history = chat_history

    return {
        "session_id": session_id,
        "thread_id": result["thread_id"],
        "workflow_status": result["workflow_status"],
        "messages": [
            serialize_message(new_message, new_sent_at[index])
            for index, new_message in enumerate(new_messages)
        ],
        "uploaded_file_name": session.uploaded_file_name,
    }


@router.get("/chat/{session_id}")
async def get_session(session_id: str):
    session = await _restore_session(session_id)
    if session is None:
        raise HTTPException(status_code=404, detail="Chat session not found.")
    return _session_payload(session_id, session)


@router.delete("/chat/{session_id}", status_code=204)
async def delete_session(session_id: str):
    # Removed from memory first: a turn still running for it then skips its save.
    in_memory = _sessions.pop(session_id, None) is not None
    try:
        stored = await asyncio.to_thread(_delete_stored, session_id)
    except Exception as error:
        logger.exception("Could not delete chat history for session %s", session_id)
        raise HTTPException(
            status_code=500, detail="The chat history could not be deleted."
        ) from error
    if not (in_memory or stored):
        raise HTTPException(status_code=404, detail="Chat session not found.")
    return Response(status_code=204)
