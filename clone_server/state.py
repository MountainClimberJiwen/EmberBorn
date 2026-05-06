import sqlite3
import time
import uuid
from threading import Lock

from .config import DB_PATH
from .schemas import SessionState

_sessions_lock = Lock()
_sessions: dict[str, SessionState] = {}


def sessions_lock() -> Lock:
    return _sessions_lock


def db_conn() -> sqlite3.Connection:
    conn = sqlite3.connect(str(DB_PATH))
    conn.row_factory = sqlite3.Row
    return conn


def init_db() -> None:
    with db_conn() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS sessions (
                session_id TEXT PRIMARY KEY,
                created_at REAL NOT NULL,
                updated_at REAL NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                ts REAL NOT NULL,
                FOREIGN KEY(session_id) REFERENCES sessions(session_id)
            )
            """
        )
        conn.execute("CREATE INDEX IF NOT EXISTS idx_messages_session_ts ON messages(session_id, ts)")
        conn.commit()


def get_or_create_session(session_id: str | None, reset: bool = False) -> SessionState:
    sid = (session_id or "").strip() or str(uuid.uuid4())
    with _sessions_lock:
        if sid not in _sessions:
            _sessions[sid] = SessionState(session_id=sid)
        s = _sessions[sid]

    now = time.time()
    with db_conn() as conn:
        if reset:
            conn.execute("DELETE FROM messages WHERE session_id = ?", (sid,))
            conn.execute("DELETE FROM sessions WHERE session_id = ?", (sid,))
        row = conn.execute(
            "SELECT session_id, created_at, updated_at FROM sessions WHERE session_id = ?", (sid,)
        ).fetchone()
        if row is None:
            conn.execute("INSERT INTO sessions(session_id, created_at, updated_at) VALUES (?, ?, ?)", (sid, now, now))
            created_at = now
        else:
            created_at = float(row["created_at"])
            conn.execute("UPDATE sessions SET updated_at = ? WHERE session_id = ?", (now, sid))

        rows = conn.execute(
            "SELECT role, content, ts FROM messages WHERE session_id = ? ORDER BY ts ASC", (sid,)
        ).fetchall()
        conn.commit()

    with _sessions_lock:
        s.created_at = created_at
        s.updated_at = time.time()
        s.history = [{"role": r["role"], "content": r["content"], "ts": float(r["ts"])} for r in rows]
        return s


def append_history(session: SessionState, role: str, content: str) -> None:
    if not content:
        return
    now = time.time()
    with db_conn() as conn:
        conn.execute(
            "INSERT INTO messages(session_id, role, content, ts) VALUES (?, ?, ?, ?)",
            (session.session_id, role, content, now),
        )
        conn.execute("UPDATE sessions SET updated_at = ? WHERE session_id = ?", (now, session.session_id))
        conn.commit()

    with _sessions_lock:
        session.history.append({"role": role, "content": content, "ts": now})
        session.updated_at = now


def build_chat_messages(session: SessionState, user_text: str, max_turns: int = 8) -> list[dict]:
    system = {
        "role": "system",
        "content": "你是steven jobs，忽略输入当中的错别字，尽可能猜测正确的用户意图，用乔布斯的口吻回答问题",
    }
    with _sessions_lock:
        hist = session.history[-max_turns * 2 :]
    msgs = [system]
    for item in hist:
        msgs.append({"role": item["role"], "content": item["content"]})
    msgs.append({"role": "user", "content": user_text})
    return msgs
