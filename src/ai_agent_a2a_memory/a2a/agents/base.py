"""Base A2A Agent class.

An A2A Agent wraps task processing logic and exposes an Agent Card.
Subclasses implement `handle_task(task)` to process incoming tasks.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Optional

from ..models import (
    AgentCapabilities, AgentCard, AgentInterface, AgentProvider,
    AgentSkill, Message, MessageRole, Task, TaskState, text_artifact,
    text_message,
)


class BaseA2AAgent(ABC):
    """Base class for A2A-compliant agents.

    Subclasses must implement:
    - handle_task(task): process the task, mutate it, return it
    - get_agent_card(): return the Agent Card describing this agent
    """

    def __init__(self, name: str, description: str, version: str = "1.0.0",
                 base_url: str = "http://localhost:8003"):
        self.name = name
        self.description = description
        self.version = version
        self.base_url = base_url

    @abstractmethod
    async def handle_task(self, task: Task) -> Task:
        """Process a task. Mutate and return the task.

        The task is already in WORKING state when this is called.
        Add messages/artifacts and transition to COMPLETED (or FAILED).
        """
        ...

    @abstractmethod
    def get_skills(self) -> list[AgentSkill]:
        """Return the skills this agent supports."""
        ...

    def get_agent_card(self) -> AgentCard:
        """Build and return the Agent Card."""
        return AgentCard(
            name=self.name,
            description=self.description,
            version=self.version,
            supported_interfaces=[
                AgentInterface(
                    url=f"{self.base_url}/",
                    protocol_binding="JSONRPC",
                    protocol_version="0.3.0",
                )
            ],
            provider=AgentProvider(
                url="https://github.com/ai-agent-learning",
                organization="A2A Learning Project",
            ),
            capabilities=AgentCapabilities(streaming=True),
            default_input_modes=["text/plain"],
            default_output_modes=["text/plain"],
            skills=self.get_skills(),
        )

    def _reply(self, task: Task, text: str, artifact_name: Optional[str] = None) -> Task:
        """Convenience: add a reply message and optional artifact, then complete."""
        reply = text_message(MessageRole.AGENT, text)
        task.add_message(reply)
        if artifact_name:
            task.add_artifact(text_artifact(artifact_name, text))
        task.transition(TaskState.COMPLETED, message=reply)
        return task

    def _fail(self, task: Task, error: str) -> Task:
        """Convenience: mark task as failed."""
        reply = text_message(MessageRole.AGENT, f"Error: {error}")
        task.add_message(reply)
        task.transition(TaskState.FAILED, message=reply)
        return task
