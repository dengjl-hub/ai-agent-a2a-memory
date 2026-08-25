"""Tests for Event Store."""
import pytest
from ai_agent_a2a_memory.memory.event_store import EventStore, EventType, MemoryEvent


class TestEventStoreAppend:
    def test_append_event(self, event_store):
        event = event_store.append("s1", EventType.USER_MESSAGE, "hello")
        assert event.id
        assert event.session_id == "s1"
        assert event.event_type == EventType.USER_MESSAGE
        assert event.content == "hello"
        assert event.sequence == 1

    def test_sequence_increments(self, event_store):
        e1 = event_store.append("s1", EventType.USER_MESSAGE, "a")
        e2 = event_store.append("s1", EventType.AGENT_MESSAGE, "b")
        e3 = event_store.append("s1", EventType.USER_MESSAGE, "c")
        assert e1.sequence == 1
        assert e2.sequence == 2
        assert e3.sequence == 3

    def test_sequence_independent_per_session(self, event_store):
        e1 = event_store.append("s1", EventType.USER_MESSAGE, "a")
        e2 = event_store.append("s2", EventType.USER_MESSAGE, "b")
        assert e1.sequence == 1
        assert e2.sequence == 1

    def test_append_with_metadata(self, event_store):
        event = event_store.append("s1", EventType.TOOL_CALL, "search",
                                    metadata={"tool": "web_search", "query": "test"})
        assert event.metadata["tool"] == "web_search"
        assert event.metadata["query"] == "test"


class TestEventStoreQuery:
    def test_get_session_events(self, event_store):
        for i in range(5):
            event_store.append("s1", EventType.USER_MESSAGE, f"msg {i}")
        events = event_store.get_session_events("s1")
        assert len(events) == 5
        assert events[0].sequence == 1
        assert events[-1].sequence == 5

    def test_get_recent_events(self, event_store):
        for i in range(10):
            event_store.append("s1", EventType.USER_MESSAGE, f"msg {i}")
        recent = event_store.get_recent_events("s1", n=3)
        assert len(recent) == 3
        assert recent[0].sequence == 8
        assert recent[-1].sequence == 10

    def test_filter_by_event_type(self, event_store):
        event_store.append("s1", EventType.USER_MESSAGE, "user")
        event_store.append("s1", EventType.AGENT_MESSAGE, "agent")
        event_store.append("s1", EventType.USER_MESSAGE, "user2")
        user_events = event_store.get_session_events(
            "s1", event_types=[EventType.USER_MESSAGE]
        )
        assert len(user_events) == 2

    def test_filter_by_sequence_range(self, event_store):
        for i in range(10):
            event_store.append("s1", EventType.USER_MESSAGE, f"msg {i}")
        ranged = event_store.get_session_events("s1", start_seq=3, end_seq=6)
        assert len(ranged) == 4
        assert ranged[0].sequence == 3
        assert ranged[-1].sequence == 6

    def test_limit(self, event_store):
        for i in range(10):
            event_store.append("s1", EventType.USER_MESSAGE, f"msg {i}")
        limited = event_store.get_session_events("s1", limit=3)
        assert len(limited) == 3


class TestEventStoreStats:
    def test_get_event_count(self, event_store):
        for i in range(5):
            event_store.append("s1", EventType.USER_MESSAGE, f"msg {i}")
        assert event_store.get_event_count("s1") == 5
        assert event_store.get_event_count("s1", EventType.USER_MESSAGE) == 5
        assert event_store.get_event_count("s1", EventType.AGENT_MESSAGE) == 0

    def test_list_sessions(self, event_store):
        event_store.append("s1", EventType.USER_MESSAGE, "a")
        event_store.append("s2", EventType.USER_MESSAGE, "b")
        event_store.append("s2", EventType.USER_MESSAGE, "c")
        sessions = event_store.list_sessions()
        assert len(sessions) == 2

    def test_delete_session(self, event_store):
        event_store.append("s1", EventType.USER_MESSAGE, "a")
        event_store.append("s1", EventType.USER_MESSAGE, "b")
        deleted = event_store.delete_session("s1")
        assert deleted == 2
        assert event_store.get_event_count("s1") == 0


class TestMemoryEvent:
    def test_to_dict(self, event_store):
        event = event_store.append("s1", EventType.USER_MESSAGE, "hello",
                                    metadata={"key": "value"})
        d = event.to_dict()
        assert d["session_id"] == "s1"
        assert d["event_type"] == "user_message"
        assert d["content"] == "hello"
        assert "metadata" in d

    def test_datetime_property(self, event_store):
        event = event_store.append("s1", EventType.USER_MESSAGE, "hello")
        assert "T" in event.datetime  # ISO format
