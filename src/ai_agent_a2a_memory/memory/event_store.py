"""Event Sourcing store for agent memory.

Records every interaction as an immutable event. Events are the source
of truth; derived state (summaries, vectors) can be rebuilt from events.

Event types:
- user_message: user said something
- agent_message: agent responded
- tool_call: agent called a tool
- tool_result: tool returned a result
- memory_note: explicit memory note (extracted facts/preferences)
- summary: compressed summary of a range of events
"""
from __future__ import annotations

import json
import sqlite3
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Optional


class EventType(str, Enum):
    USER_MESSAGE = "user_message"
    AGENT_MESSAGE = "agent_message"
    TOOL_CALL = "tool_call"
    TOOL_RESULT = "tool_result"
    MEMORY_NOTE = "memory_note"
    SUMMARY = "summary"


@dataclass
class MemoryEvent:
    """A single immutable event in the memory store."""
    id: str
    session_id: str
    event_type: EventType
    content: str
    metadata: dict[str, Any] = field(default_factory=dict)
    timestamp: float = field(default_factory=time.time)
    sequence: int = 0  # auto-assigned per session

    @property
    def datetime(self) -> str:
        return datetime.fromtimestamp(self.timestamp, tz=timezone.utc).isoformat()

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "session_id": self.session_id,
            "event_type": self.event_type.value,
            "content": self.content,
            "metadata": json.dumps(self.metadata, ensure_ascii=False),
            "timestamp": self.timestamp,
            "sequence": self.sequence,
        }

    @classmethod
    def from_row(cls, row: sqlite3.Row) -> "MemoryEvent":
        return cls(
            id=row["id"],
            session_id=row["session_id"],
            event_type=EventType(row["event_type"]),
            content=row["content"],
            metadata=json.loads(row["metadata"]) if row["metadata"] else {},
            timestamp=row["timestamp"],
            sequence=row["sequence"],
        )


class EventStore:
    """SQLite-backed event store for agent memory.

    Thread-safe for single-process use. Each session has its own
    monotonically increasing sequence number.
    """

    def __init__(self, db_path: str = ":memory:"):
        self.db_path = db_path
        self._conn = sqlite3.connect(db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self):
        self._conn.execute("""
            CREATE TABLE IF NOT EXISTS events (
                id TEXT PRIMARY KEY,
                session_id TEXT NOT NULL,
                event_type TEXT NOT NULL,
                content TEXT NOT NULL,
                metadata TEXT,
                timestamp REAL NOT NULL,
                sequence INTEGER NOT NULL,
                UNIQUE(session_id, sequence)
            )
        """)
        self._conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_events_session
            ON events(session_id, sequence)
        """)
        self._conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_events_type
            ON events(session_id, event_type)
        """)
        self._conn.commit()

    def append(
        self, session_id: str, event_type: EventType,
        content: str, metadata: Optional[dict[str, Any]] = None,
    ) -> MemoryEvent:
        """Append a new event to a session. Returns the event with sequence."""
        # Get next sequence number
        row = self._conn.execute(
            "SELECT COALESCE(MAX(sequence), 0) + 1 as next_seq FROM events WHERE session_id = ?",
            (session_id,),
        ).fetchone()
        sequence = row["next_seq"]

        event = MemoryEvent(
            id=str(uuid.uuid4()),
            session_id=session_id,
            event_type=event_type,
            content=content,
            metadata=metadata or {},
            sequence=sequence,
        )

        self._conn.execute(
            """INSERT INTO events (id, session_id, event_type, content, metadata, timestamp, sequence)
               VALUES (:id, :session_id, :event_type, :content, :metadata, :timestamp, :sequence)""",
            event.to_dict(),
        )
        self._conn.commit()
        return event

    def get_session_events(
        self, session_id: str,
        event_types: Optional[list[EventType]] = None,
        start_seq: Optional[int] = None,
        end_seq: Optional[int] = None,
        limit: Optional[int] = None,
    ) -> list[MemoryEvent]:
        """Retrieve events for a session, optionally filtered."""
        query = "SELECT * FROM events WHERE session_id = ?"
        params: list[Any] = [session_id]

        if event_types:
            placeholders = ",".join("?" * len(event_types))
            query += f" AND event_type IN ({placeholders})"
            params.extend(et.value for et in event_types)

        if start_seq is not None:
            query += " AND sequence >= ?"
            params.append(start_seq)
        if end_seq is not None:
            query += " AND sequence <= ?"
            params.append(end_seq)

        query += " ORDER BY sequence ASC"

        if limit:
            query += " LIMIT ?"
            params.append(limit)

        rows = self._conn.execute(query, params).fetchall()
        return [MemoryEvent.from_row(r) for r in rows]

    def get_recent_events(self, session_id: str, n: int = 10) -> list[MemoryEvent]:
        """Get the N most recent events (in chronological order)."""
        rows = self._conn.execute(
            """SELECT * FROM (
                   SELECT * FROM events WHERE session_id = ? ORDER BY sequence DESC LIMIT ?
               ) ORDER BY sequence ASC""",
            (session_id, n),
        ).fetchall()
        return [MemoryEvent.from_row(r) for r in rows]

    def get_event_count(self, session_id: str,
                        event_type: Optional[EventType] = None) -> int:
        if event_type:
            row = self._conn.execute(
                "SELECT COUNT(*) as cnt FROM events WHERE session_id = ? AND event_type = ?",
                (session_id, event_type.value),
            ).fetchone()
        else:
            row = self._conn.execute(
                "SELECT COUNT(*) as cnt FROM events WHERE session_id = ?",
                (session_id,),
            ).fetchone()
        return row["cnt"]

    def list_sessions(self) -> list[dict[str, Any]]:
        rows = self._conn.execute("""
            SELECT session_id, COUNT(*) as event_count,
                   MIN(timestamp) as first_ts, MAX(timestamp) as last_ts,
                   MAX(sequence) as last_seq
            FROM events GROUP BY session_id ORDER BY last_ts DESC
        """).fetchall()
        return [dict(r) for r in rows]

    def delete_session(self, session_id: str) -> int:
        cursor = self._conn.execute(
            "DELETE FROM events WHERE session_id = ?", (session_id,)
        )
        self._conn.commit()
        return cursor.rowcount

    def close(self):
        self._conn.close()
