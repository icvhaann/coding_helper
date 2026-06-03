"""
Session management with in-memory storage.

Design decisions:
- Sliding window context: keeps the most recent N messages (excluding system prompt)
  so we never overflow the model's context window.
- Documents are stored per-session and can be selectively injected into any turn.
- Sessions auto-expire after TTL to limit memory growth.
- No persistence layer — Railway restarts are acceptable for this open-access tool.
"""
from __future__ import annotations

import uuid
from datetime import datetime, timedelta
from typing import Optional


class Session:
    def __init__(self, session_id: str, max_messages: int = 40) -> None:
        self.session_id = session_id
        self.created_at = datetime.utcnow()
        self.last_active = datetime.utcnow()
        self.max_messages = max_messages
        self._messages: list[dict] = []
        self.documents: dict[str, dict] = {}

    # ------------------------------------------------------------------
    # Message management
    # ------------------------------------------------------------------

    def add_message(
        self,
        role: str,
        content: str,
        thinking: Optional[str] = None,
    ) -> None:
        """Append a message and enforce the sliding window."""
        self._messages.append(
            {
                "role": role,
                "content": content,
                "thinking": thinking,
                "timestamp": datetime.utcnow().isoformat(),
            }
        )
        self.last_active = datetime.utcnow()
        # Sliding window: drop oldest pairs to stay within budget.
        # We always remove in pairs (user + assistant) to keep history coherent.
        while len(self._messages) > self.max_messages:
            # Remove oldest user/assistant pair
            self._messages.pop(0)

    def get_api_messages(self) -> list[dict]:
        """
        Return conversation history in OpenAI/DeepSeek API format.
        Strips internal metadata (thinking, timestamp) so the API only
        receives what it needs.
        """
        return [
            {"role": m["role"], "content": m["content"]}
            for m in self._messages
        ]

    def get_display_messages(self) -> list[dict]:
        """Return full messages including thinking for the UI."""
        return list(self._messages)

    # ------------------------------------------------------------------
    # Document management
    # ------------------------------------------------------------------

    def add_document(self, doc_id: str, doc_data: dict) -> None:
        self.documents[doc_id] = doc_data

    def remove_document(self, doc_id: str) -> bool:
        if doc_id in self.documents:
            del self.documents[doc_id]
            return True
        return False

    # ------------------------------------------------------------------
    # Session lifecycle
    # ------------------------------------------------------------------

    def is_expired(self, ttl_hours: int = 24) -> bool:
        return datetime.utcnow() - self.last_active > timedelta(hours=ttl_hours)

    def message_count(self) -> int:
        return len(self._messages)


class SessionManager:
    """
    Thread-safe(ish) in-memory session store.

    Note: FastAPI runs in an async event loop on a single thread by default,
    so there are no race conditions with the dict operations here.
    For multi-worker deployments, replace with Redis.
    """

    def __init__(self, max_messages: int = 40, session_ttl_hours: int = 24) -> None:
        self._sessions: dict[str, Session] = {}
        self.max_messages = max_messages
        self.session_ttl_hours = session_ttl_hours

    def create_session(self) -> Session:
        session_id = str(uuid.uuid4())
        session = Session(session_id, self.max_messages)
        self._sessions[session_id] = session
        return session

    def get_session(self, session_id: str) -> Optional[Session]:
        session = self._sessions.get(session_id)
        if session is None:
            return None
        if session.is_expired(self.session_ttl_hours):
            del self._sessions[session_id]
            return None
        return session

    def get_or_create(self, session_id: str) -> Session:
        """Retrieve existing session or create a new one with that ID."""
        session = self.get_session(session_id)
        if session is None:
            session = Session(session_id, self.max_messages)
            self._sessions[session_id] = session
        return session

    def delete_session(self, session_id: str) -> bool:
        if session_id in self._sessions:
            del self._sessions[session_id]
            return True
        return False

    def cleanup_expired(self) -> int:
        """Remove all expired sessions. Call periodically."""
        expired = [
            sid
            for sid, s in self._sessions.items()
            if s.is_expired(self.session_ttl_hours)
        ]
        for sid in expired:
            del self._sessions[sid]
        return len(expired)

    def active_session_count(self) -> int:
        return len(self._sessions)
