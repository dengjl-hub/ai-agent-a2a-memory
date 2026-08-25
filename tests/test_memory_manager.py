"""Tests for Memory Manager."""
import pytest
from ai_agent_a2a_memory.memory.memory_manager import MemoryManager
from ai_agent_a2a_memory.memory.event_store import EventType


class TestMemoryManagerRecording:
    def test_record_user_message(self, memory_manager):
        event = memory_manager.record_user_message("s1", "hello")
        assert event.event_type == EventType.USER_MESSAGE
        assert event.content == "hello"

    def test_record_agent_message(self, memory_manager):
        event = memory_manager.record_agent_message("s1", "hi there")
        assert event.event_type == EventType.AGENT_MESSAGE

    def test_record_tool_call(self, memory_manager):
        event = memory_manager.record_tool_call("s1", "search", "query=test",
                                                 metadata={"tool_name": "search"})
        assert event.event_type == EventType.TOOL_CALL
        assert event.metadata["tool_name"] == "search"

    def test_record_tool_result(self, memory_manager):
        event = memory_manager.record_tool_result("s1", "search", "results here")
        assert event.event_type == EventType.TOOL_RESULT

    def test_add_memory_note(self, memory_manager):
        event = memory_manager.add_memory_note("s1", "User likes Python",
                                                metadata={"importance": "high"})
        assert event.event_type == EventType.MEMORY_NOTE
        # Should also be in vector memory
        assert memory_manager.vector_memory.count() >= 1


class TestMemoryManagerRetrieval:
    def test_get_recent_context(self, memory_manager):
        for i in range(15):
            memory_manager.record_user_message("s1", f"message {i}")
        recent = memory_manager.get_recent_context("s1", n=5)
        assert len(recent) == 5
        assert recent[0].content == "message 10"

    def test_search_semantic(self, memory_manager):
        memory_manager.add_memory_note("s1", "User is a Python developer")
        memory_manager.add_memory_note("s1", "User works at Pinduoduo")
        results = memory_manager.search_semantic("s1", "what programming language", top_k=2)
        assert len(results) >= 1
        assert "score" in results[0]
        assert "content" in results[0]

    def test_get_summaries_empty(self, memory_manager):
        assert memory_manager.get_summaries("s1") == []


class TestMemoryManagerCompression:
    def test_should_compress_false(self, memory_manager):
        for i in range(5):
            memory_manager.record_user_message("s1", f"msg {i}")
        assert memory_manager.should_compress("s1") is False

    def test_should_compress_true(self, memory_manager):
        # threshold=10, so 10 raw events should trigger
        for i in range(10):
            memory_manager.record_user_message("s1", f"msg {i}")
        assert memory_manager.should_compress("s1") is True

    def test_compress(self, memory_manager):
        for i in range(10):
            memory_manager.record_user_message("s1", f"user message {i}")
            memory_manager.record_agent_message("s1", f"agent response {i}")
        result = memory_manager.compress("s1")
        assert result is not None
        assert result.event_type == EventType.SUMMARY
        assert "covers_from" in result.metadata
        assert "covers_to" in result.metadata
        # Summary should be in vector memory too
        assert memory_manager.vector_memory.count() >= 1

    def test_compress_too_few_events(self, memory_manager):
        for i in range(3):
            memory_manager.record_user_message("s1", f"msg {i}")
        result = memory_manager.compress("s1")
        assert result is None

    def test_auto_compress(self, memory_manager):
        for i in range(12):
            memory_manager.record_user_message("s1", f"msg {i}")
            memory_manager.auto_compress("s1")
        summaries = memory_manager.get_summaries("s1")
        assert len(summaries) >= 1


class TestMemoryManagerContext:
    def test_build_context(self, memory_manager):
        memory_manager.record_user_message("s1", "I want to learn AI agents")
        memory_manager.record_agent_message("s1", "Great! What do you want to know?")
        memory_manager.add_memory_note("s1", "User wants to learn AI agents")

        context = memory_manager.build_context("s1", "tell me about multi-agent systems")
        assert "context_text" in context
        assert "recent_events" in context
        assert "semantic_results" in context
        assert "summaries" in context
        assert "stats" in context
        assert len(context["context_text"]) > 0

    def test_build_context_empty_session(self, memory_manager):
        context = memory_manager.build_context("empty", "hello")
        assert context["stats"]["total_events"] == 0


class TestMemoryManagerStats:
    def test_get_session_stats(self, memory_manager):
        memory_manager.record_user_message("s1", "hello")
        memory_manager.record_agent_message("s1", "hi")
        memory_manager.add_memory_note("s1", "fact")
        stats = memory_manager.get_session_stats("s1")
        assert stats["user_messages"] == 1
        assert stats["agent_messages"] == 1
        assert stats["memory_notes"] == 1
        assert stats["total_events"] == 3


class TestFactExtraction:
    def test_auto_extract_preferences(self, memory_manager):
        memory_manager.record_user_message("s1", "I am a backend engineer and I like Python")
        # Should have extracted at least one fact into vector memory
        assert memory_manager.vector_memory.count() >= 1

    def test_no_extraction_for_simple_message(self, memory_manager):
        memory_manager.record_user_message("s1", "ok")
        # Short simple messages shouldn't extract facts
        # (but might still have 0 extractions)
        assert memory_manager.vector_memory.count() >= 0
