"""SQLite history, ownership enforcement, and persistent request budgets.

The local owner's existing history is retained during migration. Production UI
calls always pass the authenticated owner; omitted owners fail closed there.
"""

import json
import sqlite3
import time
import uuid
from contextlib import closing
from pathlib import Path

import numpy as np

from khmer_rag.config import CHAT_DB_PATH, PRODUCTION

DB_PATH = CHAT_DB_PATH
TITLE_MAX_CHARS = 48


def _owner(owner_id):
    if owner_id is None and not PRODUCTION:
        return "local"
    if not isinstance(owner_id, str) or not owner_id.strip():
        raise PermissionError("An authenticated history owner is required")
    if PRODUCTION and owner_id == "local":
        raise PermissionError("Local history is unavailable in production")
    return owner_id


def get_db():
    Path(DB_PATH).parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH, check_same_thread=False, timeout=5.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA busy_timeout=5000")
    conn.execute("PRAGMA foreign_keys=ON")
    return conn


def init_db():
    with closing(get_db()) as conn:
        # Serialize first-start migrations from simultaneous browser sessions.
        with conn:
            conn.execute("BEGIN IMMEDIATE")
            conn.execute("""CREATE TABLE IF NOT EXISTS conversations (
                id TEXT PRIMARY KEY, title TEXT NOT NULL,
                created_at INTEGER NOT NULL, updated_at INTEGER NOT NULL,
                owner_id TEXT NOT NULL DEFAULT 'local')""")
            columns = {row["name"] for row in conn.execute("PRAGMA table_info(conversations)")}
            if "owner_id" not in columns:
                conn.execute(
                    "ALTER TABLE conversations ADD COLUMN owner_id TEXT NOT NULL DEFAULT 'local'"
                )
            for statement in (
                """CREATE TABLE IF NOT EXISTS messages (
                    id TEXT PRIMARY KEY, conversation_id TEXT NOT NULL
                    REFERENCES conversations(id) ON DELETE CASCADE,
                    position INTEGER NOT NULL, payload TEXT NOT NULL, created_at INTEGER NOT NULL)""",
                """CREATE TABLE IF NOT EXISTS feedback_events (
                    id TEXT PRIMARY KEY, message_id TEXT NOT NULL
                    REFERENCES messages(id) ON DELETE CASCADE,
                    value TEXT NOT NULL CHECK (value IN ('up', 'down')), created_at INTEGER NOT NULL)""",
                "CREATE INDEX IF NOT EXISTS idx_messages_conversation ON messages(conversation_id, position)",
                "CREATE INDEX IF NOT EXISTS idx_feedback_events_message ON feedback_events(message_id, created_at)",
                "CREATE INDEX IF NOT EXISTS idx_conversations_owner ON conversations(owner_id, updated_at)",
                "CREATE TABLE IF NOT EXISTS request_events (owner_id TEXT NOT NULL, created_at REAL NOT NULL)",
                "CREATE INDEX IF NOT EXISTS idx_requests_time ON request_events(created_at)",
                "CREATE INDEX IF NOT EXISTS idx_requests_owner ON request_events(owner_id, created_at)",
            ):
                conn.execute(statement)


def derive_title(question):
    title = " ".join(str(question).split())
    if not title:
        return "សំណួរថ្មី"
    return title[: TITLE_MAX_CHARS - 1].rstrip() + "…" if len(title) > TITLE_MAX_CHARS else title


def list_conversations(*, owner_id=None):
    owner_id = _owner(owner_id)
    with closing(get_db()) as conn:
        rows = conn.execute(
            "SELECT id, title, created_at, updated_at FROM conversations WHERE owner_id = ? ORDER BY updated_at DESC",
            (owner_id,),
        ).fetchall()
    return [dict(r) for r in rows]


def create_conversation(title, *, owner_id=None):
    owner_id = _owner(owner_id)
    conv_id, now = str(uuid.uuid4()), int(time.time())
    with closing(get_db()) as conn, conn:
        conn.execute(
            "INSERT INTO conversations (id, title, created_at, updated_at, owner_id) VALUES (?, ?, ?, ?, ?)",
            (conv_id, str(title)[:TITLE_MAX_CHARS], now, now, owner_id),
        )
    return conv_id


def rename_conversation(conv_id, title, *, owner_id=None):
    owner_id = _owner(owner_id)
    title = " ".join(str(title).split())
    if title:
        with closing(get_db()) as conn, conn:
            conn.execute(
                "UPDATE conversations SET title = ? WHERE id = ? AND owner_id = ?",
                (title[:TITLE_MAX_CHARS], conv_id, owner_id),
            )


def delete_conversation(conv_id, *, owner_id=None):
    owner_id = _owner(owner_id)
    with closing(get_db()) as conn, conn:
        conn.execute("DELETE FROM conversations WHERE id = ? AND owner_id = ?", (conv_id, owner_id))


def load_messages(conv_id, *, owner_id=None):
    owner_id = _owner(owner_id)
    with closing(get_db()) as conn:
        rows = conn.execute(
            "SELECT m.payload FROM messages m JOIN conversations c ON c.id = m.conversation_id "
            "WHERE c.id = ? AND c.owner_id = ? ORDER BY m.position",
            (conv_id, owner_id),
        ).fetchall()
    return [json.loads(r["payload"]) for r in rows]


def _json_default(obj):
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    raise TypeError(f"Not JSON serializable: {type(obj).__name__}")


def _message_row(conn, msg_id, owner_id):
    return conn.execute(
        "SELECT m.payload FROM messages m JOIN conversations c ON c.id = m.conversation_id "
        "WHERE m.id = ? AND c.owner_id = ?",
        (str(msg_id), owner_id),
    ).fetchone()


def load_message(msg_id, *, owner_id=None):
    owner_id = _owner(owner_id)
    with closing(get_db()) as conn:
        row = _message_row(conn, msg_id, owner_id)
    return json.loads(row["payload"]) if row else None


def append_message(conv_id, msg, *, owner_id=None):
    owner_id, now = _owner(owner_id), int(time.time())
    with closing(get_db()) as conn, conn:
        conn.execute("BEGIN IMMEDIATE")
        if not conn.execute(
            "SELECT 1 FROM conversations WHERE id = ? AND owner_id = ?", (conv_id, owner_id)
        ).fetchone():
            raise PermissionError("Conversation unavailable")
        conn.execute(
            "INSERT INTO messages (id, conversation_id, position, payload, created_at) "
            "SELECT ?, ?, COALESCE(MAX(position), -1) + 1, ?, ? FROM messages WHERE conversation_id = ?",
            (
                msg["id"],
                conv_id,
                json.dumps(msg, ensure_ascii=False, default=_json_default),
                now,
                conv_id,
            ),
        )
        conn.execute("UPDATE conversations SET updated_at = ? WHERE id = ?", (now, conv_id))


def record_feedback(msg_id, value, *, owner_id=None):
    owner_id = _owner(owner_id)
    value = str(value or "").strip().lower()
    if value not in {"up", "down"}:
        return False
    now = int(time.time())
    with closing(get_db()) as conn, conn:
        conn.execute("BEGIN IMMEDIATE")
        row = _message_row(conn, msg_id, owner_id)
        if row is None:
            return False
        payload = json.loads(row["payload"])
        payload.update(feedback=value, feedback_updated_at=now)
        conn.execute(
            "UPDATE messages SET payload = ? WHERE id = ?",
            (json.dumps(payload, ensure_ascii=False, default=_json_default), str(msg_id)),
        )
        conn.execute(
            "INSERT INTO feedback_events (id, message_id, value, created_at) VALUES (?, ?, ?, ?)",
            (str(uuid.uuid4()), str(msg_id), value, now),
        )
    return True


def reserve_request(owner_id, *, per_minute, per_day, global_per_day, now=None):
    """Atomically admit a submission, including failed/cancelled attempts.

    Limits use rolling windows, survive reconnects and restarts, and never store
    question text. Events expire after 24 hours. Returns False when exhausted.
    """
    owner_id = _owner(owner_id)
    now = time.time() if now is None else now
    with closing(get_db()) as conn, conn:
        conn.execute("BEGIN IMMEDIATE")
        conn.execute("DELETE FROM request_events WHERE created_at <= ?", (now - 86400,))
        total = conn.execute("SELECT count(*) FROM request_events").fetchone()[0]
        daily, minute = conn.execute(
            "SELECT count(*), COALESCE(SUM(created_at > ?), 0) FROM request_events WHERE owner_id = ?",
            (now - 60, owner_id),
        ).fetchone()
        if total >= global_per_day or daily >= per_day or minute >= per_minute:
            return False
        conn.execute("INSERT INTO request_events VALUES (?, ?)", (owner_id, now))
    return True
