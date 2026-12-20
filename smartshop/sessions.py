"""In-memory chat session store (bounded, thread-safe)."""

import threading
import time
import uuid
from datetime import datetime, timezone

DEFAULT_TTL_SECONDS = 6 * 3600
MAX_SESSIONS = 400
MAX_MESSAGES_PER_SESSION = 60


def _now_iso():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def new_id(prefix="s"):
    return f"{prefix}_{uuid.uuid4().hex[:16]}"


class SessionStore:
    def __init__(self, ttl_seconds=DEFAULT_TTL_SECONDS, max_sessions=MAX_SESSIONS):
        self.ttl = ttl_seconds
        self.max_sessions = max_sessions
        self._lock = threading.RLock()
        self._sessions = {}

    def _prune(self):
        now = time.time()
        expired = [sid for sid, s in self._sessions.items() if now - s["touched"] > self.ttl]
        for sid in expired:
            del self._sessions[sid]
        if len(self._sessions) > self.max_sessions:
            oldest = sorted(self._sessions.items(), key=lambda item: item[1]["touched"])
            for sid, _ in oldest[: len(self._sessions) - self.max_sessions]:
                del self._sessions[sid]

    def get(self, session_id=None, client_history=None):
        """Return an existing session or start a new one (optionally seeded with client history)."""
        with self._lock:
            self._prune()
            session = self._sessions.get(session_id) if session_id else None
            if session is None:
                sid = session_id if isinstance(session_id, str) and 0 < len(session_id) <= 64 else new_id()
                session = {
                    "id": sid,
                    "created": time.time(),
                    "touched": time.time(),
                    "messages": [],
                    "state": {
                        "prefs": None,
                        "last_result_ids": [],
                        "shown_ids": [],
                        "last_intent": None,
                        "topic_product_id": None,
                    },
                }
                if isinstance(client_history, list) and client_history:
                    for item in client_history[-20:]:
                        if not isinstance(item, dict):
                            continue
                        role = item.get("role")
                        text = item.get("text") or item.get("content") or ""
                        if role in ("user", "assistant") and isinstance(text, str) and text.strip():
                            session["messages"].append({
                                "id": new_id("m"),
                                "role": role,
                                "text": text[:4000],
                                "at": item.get("at") or _now_iso(),
                                "restored": True,
                            })
                self._sessions[sid] = session
            session["touched"] = time.time()
            return session

    def append(self, session, role, text, payload=None):
        with self._lock:
            message = {
                "id": new_id("m"),
                "role": role,
                "text": text[:4000],
                "at": _now_iso(),
            }
            if payload is not None:
                message["payload"] = payload
            session["messages"].append(message)
            if len(session["messages"]) > MAX_MESSAGES_PER_SESSION:
                session["messages"] = session["messages"][-MAX_MESSAGES_PER_SESSION:]
            session["touched"] = time.time()
            return message

    def history(self, session_id):
        with self._lock:
            session = self._sessions.get(session_id)
            if not session:
                return []
            return list(session["messages"])

    def clear(self, session_id):
        with self._lock:
            session = self._sessions.pop(session_id, None)
            return session is not None

    def count(self):
        with self._lock:
            return len(self._sessions)
