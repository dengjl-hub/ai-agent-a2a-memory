"""Memory Manager: orchestrates event store, vector memory, and compression.

Responsibilities:
1. Record interactions as events (event sourcing)
2. Extract important facts/preferences into vector memory (semantic memory)
3. Compress old events into summaries (memory consolidation)
4. Retrieve relevant context for the LLM (context assembly)

This is the core of the long-term memory system.
"""
from __future__ import annotations

import re
import time
from typing import Any, Optional

from .event_store import EventStore, EventType, MemoryEvent
from .vector_memory import VectorMemory


class MemoryManager:
    """Orchestrates the full memory system.

    Combines event sourcing (full history), vector memory (semantic retrieval),
    and memory compression (summary consolidation).
    """

    def __init__(
        self,
        db_path: str = ":memory:",
        vector_dim: int = 384,
        compression_threshold: int = 50,
        summary_interval: int = 20,
    ):
        self.event_store = EventStore(db_path=db_path)
        self.vector_memory = VectorMemory(dim=vector_dim)
        self.compression_threshold = compression_threshold
        self.summary_interval = summary_interval

    # ─── Recording ──────────────────────────────────────────────────────────

    def record_user_message(self, session_id: str, text: str,
                            metadata: Optional[dict] = None) -> MemoryEvent:
        event = self.event_store.append(session_id, EventType.USER_MESSAGE, text, metadata)
        # Auto-extract facts from user messages
        self._maybe_extract_facts(session_id, event)
        return event

    def record_agent_message(self, session_id: str, text: str,
                             metadata: Optional[dict] = None) -> MemoryEvent:
        return self.event_store.append(session_id, EventType.AGENT_MESSAGE, text, metadata)

    def record_tool_call(self, session_id: str, tool_name: str, args: str,
                         metadata: Optional[dict] = None) -> MemoryEvent:
        content = f"Tool: {tool_name}\nArgs: {args}"
        meta = metadata or {}
        meta["tool_name"] = tool_name
        return self.event_store.append(session_id, EventType.TOOL_CALL, content, meta)

    def record_tool_result(self, session_id: str, tool_name: str, result: str,
                           metadata: Optional[dict] = None) -> MemoryEvent:
        content = f"Result from {tool_name}: {result}"
        meta = metadata or {}
        meta["tool_name"] = tool_name
        return self.event_store.append(session_id, EventType.TOOL_RESULT, content, meta)

    def add_memory_note(self, session_id: str, note: str,
                        metadata: Optional[dict] = None) -> MemoryEvent:
        """Explicitly add a memory note (fact/preference) and index it."""
        event = self.event_store.append(session_id, EventType.MEMORY_NOTE, note, metadata)
        self.vector_memory.add(note, metadata={
            "session_id": session_id,
            "event_id": event.id,
            "type": "fact",
            **(metadata or {}),
        })
        return event

    # ─── Retrieval ──────────────────────────────────────────────────────────

    def get_recent_context(self, session_id: str, n: int = 10) -> list[MemoryEvent]:
        """Get the N most recent conversation events."""
        return self.event_store.get_recent_events(session_id, n=n)

    def search_semantic(
        self, session_id: str, query: str, top_k: int = 5,
        threshold: float = 0.1, recency_boost: float = 0.3,
    ) -> list[dict[str, Any]]:
        """Search semantic memory for relevant facts."""
        results = self.vector_memory.search(
            query, top_k=top_k, threshold=threshold,
            metadata_filter={"session_id": session_id},
            recency_boost=recency_boost,
        )
        return [
            {
                "content": entry.content,
                "score": float(score),
                "metadata": entry.metadata,
                "timestamp": entry.timestamp,
            }
            for entry, score in results
        ]

    def get_summaries(self, session_id: str) -> list[MemoryEvent]:
        """Get all summary events for a session."""
        return self.event_store.get_session_events(
            session_id, event_types=[EventType.SUMMARY]
        )

    # ─── Compression / Consolidation ────────────────────────────────────────

    def should_compress(self, session_id: str) -> bool:
        """Check if compression is needed based on event count."""
        count = self.event_store.get_event_count(session_id)
        # Don't count summaries themselves
        summary_count = self.event_store.get_event_count(session_id, EventType.SUMMARY)
        raw_count = count - summary_count
        return raw_count >= self.compression_threshold

    def compress(self, session_id: str) -> Optional[MemoryEvent]:
        """Compress old events into a summary.

        Takes the oldest `summary_interval` non-summary events,
        generates a summary, and stores it as a SUMMARY event.
        """
        events = self.event_store.get_session_events(
            session_id,
            event_types=[
                EventType.USER_MESSAGE, EventType.AGENT_MESSAGE,
                EventType.TOOL_CALL, EventType.TOOL_RESULT,
                EventType.MEMORY_NOTE,
            ],
            limit=self.summary_interval,
        )

        if len(events) < 5:
            return None

        summary_text = self._generate_summary(events)

        # Store summary event
        summary_event = self.event_store.append(
            session_id, EventType.SUMMARY, summary_text,
            metadata={
                "covers_from": events[0].sequence,
                "covers_to": events[-1].sequence,
                "event_count": len(events),
            },
        )

        # Also index the summary in vector memory
        self.vector_memory.add(summary_text, metadata={
            "session_id": session_id,
            "event_id": summary_event.id,
            "type": "summary",
        })

        return summary_event

    def auto_compress(self, session_id: str) -> Optional[MemoryEvent]:
        """Compress if threshold is reached."""
        if self.should_compress(session_id):
            return self.compress(session_id)
        return None

    # ─── Context Assembly ───────────────────────────────────────────────────

    def build_context(
        self, session_id: str, current_query: str,
        max_events: int = 8, max_semantic: int = 3,
        include_summaries: bool = True,
    ) -> dict[str, Any]:
        """Assemble context for the LLM prompt.

        Combines:
        1. Recent conversation events (sliding window)
        2. Semantically relevant facts (vector search)
        3. Past summaries (if any)

        Returns a dict with structured context sections.
        """
        # 1. Recent events
        recent = self.get_recent_context(session_id, n=max_events)

        # 2. Semantic search
        semantic = self.search_semantic(session_id, current_query, top_k=max_semantic)

        # 3. Summaries
        summaries = self.get_summaries(session_id) if include_summaries else []

        # Format as text
        context_parts = []

        if summaries:
            context_parts.append("## Previous Conversation Summaries\n")
            for s in summaries[-2:]:  # last 2 summaries
                context_parts.append(f"- {s.content[:200]}\n")
            context_parts.append("")

        if semantic:
            context_parts.append("## Relevant Facts from Memory\n")
            for item in semantic:
                context_parts.append(f"- [{item['score']:.2f}] {item['content']}\n")
            context_parts.append("")

        if recent:
            context_parts.append("## Recent Conversation\n")
            for event in recent:
                role = "User" if event.event_type == EventType.USER_MESSAGE else "Assistant"
                if event.event_type in (EventType.TOOL_CALL, EventType.TOOL_RESULT):
                    role = "System"
                context_parts.append(f"**{role}**: {event.content[:300]}\n")

        return {
            "context_text": "\n".join(context_parts),
            "recent_events": [e.to_dict() for e in recent],
            "semantic_results": semantic,
            "summaries": [s.to_dict() for s in summaries],
            "stats": {
                "total_events": self.event_store.get_event_count(session_id),
                "semantic_entries": self.vector_memory.count(),
                "summary_count": len(summaries),
            },
        }

    # ─── Internal ───────────────────────────────────────────────────────────

    def _maybe_extract_facts(self, session_id: str, event: MemoryEvent):
        """Heuristic fact extraction from user messages.

        In production this would use an LLM. Here we use simple heuristics:
        - Statements with "I am", "I like", "I prefer", "my X is" → preferences
        - Statements with explicit facts (dates, names, numbers) → facts
        """
        text = event.content.lower()

        preference_patterns = [
            r"i (?:am|'m) (?:a |an )?(\w+)",
            r"i (?:like|love|prefer|enjoy) (.+)",
            r"i (?:don'?t|do not) (?:like|want|prefer) (.+)",
            r"my (\w+) (?:is|are) (.+)",
            r"i (?:work|study) (?:at|in|for) (.+)",
            r"i (?:live|stay) (?:in|at) (.+)",
        ]

        extracted = []
        for pattern in preference_patterns:
            matches = re.findall(pattern, text, re.IGNORECASE)
            for m in matches:
                fact = m if isinstance(m, str) else " ".join(m)
                if len(fact) > 3 and len(fact) < 100:
                    extracted.append(f"User stated: {fact.strip()}")

        # Also extract if message contains explicit personal info markers
        if any(kw in text for kw in ["my name is", "i am called", "i go by"]):
            extracted.append(f"User identity info: {event.content[:100]}")

        for fact in extracted[:3]:  # max 3 facts per message
            self.vector_memory.add(fact, metadata={
                "session_id": session_id,
                "event_id": event.id,
                "type": "extracted_fact",
            })

    def _generate_summary(self, events: list[MemoryEvent]) -> str:
        """Generate a summary of a batch of events.

        In production this would use an LLM. Here we use extractive summarization:
        pick the most informative user messages and key tool results.
        """
        user_msgs = [e for e in events if e.event_type == EventType.USER_MESSAGE]
        agent_msgs = [e for e in events if e.event_type == EventType.AGENT_MESSAGE]
        tool_calls = [e for e in events if e.event_type == EventType.TOOL_CALL]
        memory_notes = [e for e in events if e.event_type == EventType.MEMORY_NOTE]

        lines = [
            f"Summary of events #{events[0].sequence}-#{events[-1].sequence} "
            f"({len(events)} events, {len(user_msgs)} user turns)"
        ]

        if user_msgs:
            lines.append("\nKey user requests:")
            for msg in user_msgs[:5]:
                lines.append(f"- {msg.content[:100]}")

        if tool_calls:
            lines.append(f"\nTools used: {len(tool_calls)} call(s)")
            tools = set()
            for tc in tool_calls:
                if "tool_name" in tc.metadata:
                    tools.add(tc.metadata["tool_name"])
            if tools:
                lines.append(f"  Tools: {', '.join(tools)}")

        if memory_notes:
            lines.append("\nMemory notes added:")
            for note in memory_notes[:3]:
                lines.append(f"- {note.content[:100]}")

        if agent_msgs:
            lines.append(f"\nAgent responded {len(agent_msgs)} time(s).")
            # Take first and last agent response as bookends
            if len(agent_msgs) >= 2:
                lines.append(f"  First response: {agent_msgs[0].content[:80]}...")
                lines.append(f"  Last response: {agent_msgs[-1].content[:80]}...")

        return "\n".join(lines)

    def get_session_stats(self, session_id: str) -> dict[str, Any]:
        return {
            "total_events": self.event_store.get_event_count(session_id),
            "user_messages": self.event_store.get_event_count(session_id, EventType.USER_MESSAGE),
            "agent_messages": self.event_store.get_event_count(session_id, EventType.AGENT_MESSAGE),
            "tool_calls": self.event_store.get_event_count(session_id, EventType.TOOL_CALL),
            "memory_notes": self.event_store.get_event_count(session_id, EventType.MEMORY_NOTE),
            "summaries": self.event_store.get_event_count(session_id, EventType.SUMMARY),
            "semantic_entries": self.vector_memory.count(),
            "should_compress": self.should_compress(session_id),
        }

    def close(self):
        self.event_store.close()
