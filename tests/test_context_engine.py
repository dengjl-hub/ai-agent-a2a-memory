"""Tests for Context Engine."""
import pytest
from ai_agent_a2a_memory.memory.context_engine import (
    ContextEngine, ContextBudget, estimate_tokens, truncate_to_tokens,
)


class TestTokenEstimation:
    def test_english_text(self):
        tokens = estimate_tokens("Hello world, this is a test.")
        assert tokens > 0
        assert tokens < 20

    def test_chinese_text(self):
        tokens = estimate_tokens("你好世界，这是一个测试。")
        assert tokens > 0
        assert tokens < 20

    def test_mixed_text(self):
        tokens = estimate_tokens("Hello 你好 world 世界")
        assert tokens > 0

    def test_empty_string(self):
        assert estimate_tokens("") == 1


class TestTruncateToTokens:
    def test_short_text_no_truncation(self):
        text = "hello"
        assert truncate_to_tokens(text, 100) == text

    def test_long_text_truncated(self):
        text = "word " * 1000
        result = truncate_to_tokens(text, 10)
        assert len(result) < len(text)
        assert result.endswith("...")

    def test_empty_string(self):
        assert truncate_to_tokens("", 10) == ""


class TestContextBudget:
    def test_default_budget(self):
        budget = ContextBudget()
        assert budget.total > 0
        assert budget.system_prompt > 0
        assert budget.recent_conversation > 0

    def test_custom_budget(self):
        budget = ContextBudget(system_prompt=100, recent_conversation=200)
        assert budget.system_prompt == 100
        assert budget.recent_conversation == 200


class TestContextEngine:
    def test_build_prompt_basic(self, context_engine, memory_manager):
        memory_manager.record_user_message("s1", "hello")
        memory_manager.record_agent_message("s1", "hi there")
        prompt = context_engine.build_prompt("s1", "how are you?")
        assert "messages" in prompt
        assert "context_info" in prompt
        assert "tools" in prompt
        assert len(prompt["messages"]) >= 2  # system + user

    def test_build_prompt_has_system_prompt(self, context_engine, memory_manager):
        prompt = context_engine.build_prompt("s1", "hello")
        roles = [m["role"] for m in prompt["messages"]]
        assert "system" in roles

    def test_build_prompt_token_estimate(self, context_engine, memory_manager):
        memory_manager.record_user_message("s1", "test message")
        prompt = context_engine.build_prompt("s1", "query")
        assert prompt["context_info"]["total_tokens"] > 0
        assert prompt["context_info"]["message_count"] > 0

    def test_build_prompt_with_tools(self, context_engine, memory_manager):
        tools = [{"name": "search", "description": "Search the web"}]
        prompt = context_engine.build_prompt("s1", "hello", tools=tools)
        assert len(prompt["tools"]) == 1

    def test_build_prompt_semantic_memory(self, context_engine, memory_manager):
        memory_manager.add_memory_note("s1", "User is a Python developer")
        memory_manager.add_memory_note("s1", "User works at Pinduoduo")
        prompt = context_engine.build_prompt("s1", "what language should I use?")
        # Should have semantic results in context
        assert prompt["context_info"]["total_tokens"] > 0

    def test_build_prompt_empty_session(self, context_engine):
        prompt = context_engine.build_prompt("empty", "hello")
        assert len(prompt["messages"]) >= 1
        assert prompt["context_info"]["stats"]["total_events"] == 0

    def test_format_for_display(self, context_engine, memory_manager):
        memory_manager.record_user_message("s1", "hello")
        prompt = context_engine.build_prompt("s1", "hi")
        display = context_engine.format_for_display(prompt)
        assert "BUILT PROMPT" in display
        assert "Total tokens" in display
        assert "system" in display.lower() or "SYSTEM" in display

    def test_context_budget_respected(self, memory_manager):
        # Create a very small budget
        budget = ContextBudget(
            system_prompt=10,
            summaries=10,
            semantic_memory=10,
            recent_conversation=20,
            current_query=10,
            response_reserve=10,
        )
        engine = ContextEngine(memory_manager, system_prompt="x" * 1000, budget=budget)
        memory_manager.record_user_message("s1", "y" * 500)
        prompt = engine.build_prompt("s1", "z" * 500)
        # System prompt should be truncated
        system_msgs = [m for m in prompt["messages"] if m["role"] == "system"]
        if system_msgs:
            assert estimate_tokens(system_msgs[0]["content"]) <= 15  # small margin
