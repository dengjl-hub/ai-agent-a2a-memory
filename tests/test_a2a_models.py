"""Tests for A2A data models."""
import pytest
from ai_agent_a2a_memory.a2a.models import (
    AgentCard, AgentInterface, AgentProvider, AgentSkill, Artifact,
    DataPart, FilePart, Message, MessageRole, Part, Task, TaskState,
    TaskStatus, TextPart, make_part, text_artifact, text_message,
)


class TestParts:
    def test_text_part(self):
        p = TextPart(text="hello")
        assert p.type == "text"
        assert p.text == "hello"

    def test_data_part(self):
        p = DataPart(data={"key": "value"}, mime_type="application/json")
        assert p.type == "data"
        assert p.data == {"key": "value"}

    def test_file_part(self):
        p = FilePart(file={"mimeType": "image/png", "data": "base64..."})
        assert p.type == "file"

    def test_make_part_text(self):
        p = make_part({"type": "text", "text": "hi"})
        assert isinstance(p, TextPart)
        assert p.text == "hi"

    def test_make_part_data(self):
        p = make_part({"type": "data", "data": {"a": 1}})
        assert isinstance(p, DataPart)

    def test_make_part_unknown_raises(self):
        with pytest.raises(ValueError):
            make_part({"type": "unknown"})


class TestMessage:
    def test_create_message(self):
        msg = text_message(MessageRole.USER, "hello")
        assert msg.role == MessageRole.USER
        assert len(msg.parts) == 1
        assert msg.text == "hello"
        assert msg.message_id  # auto-generated

    def test_message_with_custom_id(self):
        msg = Message(role=MessageRole.AGENT, parts=[TextPart(text="hi")],
                      message_id="custom-id")
        assert msg.message_id == "custom-id"

    def test_message_text_concatenation(self):
        msg = Message(role=MessageRole.USER,
                      parts=[TextPart(text="hello "), TextPart(text="world")])
        assert msg.text == "hello world"


class TestArtifact:
    def test_text_artifact(self):
        a = text_artifact("report.md", "# Report", description="Test report")
        assert a.name == "report.md"
        assert a.description == "Test report"
        assert a.text == "# Report"
        assert len(a.parts) == 1

    def test_artifact_with_data(self):
        a = Artifact(name="data.json", parts=[DataPart(data={"x": 1})])
        assert a.parts[0].type == "data"


class TestTask:
    def test_create_task(self):
        msg = text_message(MessageRole.USER, "test query")
        task = Task.create(msg)
        assert task.id
        assert task.context_id
        assert task.status.state == TaskState.SUBMITTED
        assert len(task.history) == 1
        assert msg.task_id == task.id

    def test_task_transition(self):
        msg = text_message(MessageRole.USER, "test")
        task = Task.create(msg)
        task.transition(TaskState.WORKING)
        assert task.status.state == TaskState.WORKING

    def test_task_add_message(self):
        msg = text_message(MessageRole.USER, "test")
        task = Task.create(msg)
        reply = text_message(MessageRole.AGENT, "response")
        task.add_message(reply)
        assert len(task.history) == 2
        assert reply.task_id == task.id

    def test_task_terminal_states(self):
        assert TaskState.COMPLETED.is_terminal
        assert TaskState.FAILED.is_terminal
        assert TaskState.CANCELED.is_terminal
        assert not TaskState.WORKING.is_terminal
        assert not TaskState.SUBMITTED.is_terminal

    def test_task_paused_states(self):
        assert TaskState.INPUT_REQUIRED.is_paused
        assert TaskState.AUTH_REQUIRED.is_paused
        assert not TaskState.WORKING.is_paused


class TestAgentCard:
    def test_create_agent_card(self):
        card = AgentCard(
            name="Test Agent",
            description="A test agent",
            supported_interfaces=[AgentInterface(url="http://localhost:8003/")],
            provider=AgentProvider(url="https://example.com", organization="TestOrg"),
            version="1.0.0",
            skills=[AgentSkill(id="test", name="Test", description="Test skill",
                               tags=["test"])],
        )
        assert card.name == "Test Agent"
        assert len(card.skills) == 1
        assert card.capabilities.streaming is False

    def test_agent_card_serialization(self):
        card = AgentCard(
            name="Test",
            description="Test",
            supported_interfaces=[AgentInterface(url="http://x/")],
            provider=AgentProvider(url="http://x", organization="X"),
            version="1.0.0",
        )
        data = card.model_dump(by_alias=True, exclude_none=True)
        assert "supportedInterfaces" in data
        assert "defaultInputModes" in data
