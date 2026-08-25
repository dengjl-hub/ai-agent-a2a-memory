"""Tests for A2A Agents."""
import pytest
import asyncio
from ai_agent_a2a_memory.a2a.agents import ResearcherAgent, WriterAgent, ReviewerAgent
from ai_agent_a2a_memory.a2a.models import Task, TaskState, text_message, MessageRole


def run_async(coro):
    """Helper to run async code in sync tests."""
    return asyncio.get_event_loop().run_until_complete(coro)


@pytest.fixture
def sample_task():
    msg = text_message(MessageRole.USER, "test query")
    return Task.create(msg)


class TestResearcherAgent:
    def test_agent_card(self, researcher_agent):
        card = researcher_agent.get_agent_card()
        assert card.name == "Researcher Agent"
        assert len(card.skills) >= 1
        assert card.skills[0].id == "research-topic"

    def test_handle_task_known_topic(self, researcher_agent, sample_task):
        # Recreate task with proper content
        msg = text_message(MessageRole.USER, "Research LangGraph and MCP")
        task = Task.create(msg)
        task.transition(TaskState.WORKING)

        result = run_async(researcher_agent.handle_task(task))
        assert result.status.state == TaskState.COMPLETED
        assert len(result.artifacts) >= 1
        assert result.artifacts[0].name == "research-report.md"

    def test_handle_task_unknown_topic(self, researcher_agent):
        msg = text_message(MessageRole.USER, "Research quantum cooking")
        task = Task.create(msg)
        task.transition(TaskState.WORKING)
        result = run_async(researcher_agent.handle_task(task))
        assert result.status.state == TaskState.COMPLETED
        assert len(result.artifacts) >= 1


class TestWriterAgent:
    def test_agent_card(self, writer_agent):
        card = writer_agent.get_agent_card()
        assert card.name == "Writer Agent"
        assert len(card.skills) >= 2  # write-article + summarize

    def test_write_article(self, writer_agent):
        msg = text_message(MessageRole.USER, "Write an article about LangGraph")
        task = Task.create(msg)
        task.transition(TaskState.WORKING)
        result = run_async(writer_agent.handle_task(task))
        assert result.status.state == TaskState.COMPLETED
        assert len(result.artifacts) >= 1
        assert result.artifacts[0].name == "article.md"
        assert len(result.artifacts[0].text) > 100

    def test_summarize(self, writer_agent):
        long_text = "This is a very long text. " * 50
        msg = text_message(MessageRole.USER, f"Summarize this: {long_text}")
        task = Task.create(msg)
        task.transition(TaskState.WORKING)
        result = run_async(writer_agent.handle_task(task))
        assert result.status.state == TaskState.COMPLETED
        assert result.artifacts[0].name == "summary.md"


class TestReviewerAgent:
    def test_agent_card(self, reviewer_agent):
        card = reviewer_agent.get_agent_card()
        assert card.name == "Reviewer Agent"
        assert len(card.skills) >= 1

    def test_review_content(self, reviewer_agent):
        content = "# Test Article\n\nThis is a well-structured article with headings. " * 20
        msg = text_message(MessageRole.USER, f"Review this: {content}")
        task = Task.create(msg)
        task.transition(TaskState.WORKING)
        result = run_async(reviewer_agent.handle_task(task))
        assert result.status.state == TaskState.COMPLETED
        # Should have both data artifact and text report
        assert len(result.artifacts) >= 2
        # Find data artifact
        data_artifacts = [a for a in result.artifacts
                          if any(p.type == "data" for p in a.parts)]
        assert len(data_artifacts) >= 1

    def test_review_short_content(self, reviewer_agent):
        msg = text_message(MessageRole.USER, "Review: short")
        task = Task.create(msg)
        task.transition(TaskState.WORKING)
        result = run_async(reviewer_agent.handle_task(task))
        assert result.status.state == TaskState.COMPLETED
        # Short content should have lower scores / issues
