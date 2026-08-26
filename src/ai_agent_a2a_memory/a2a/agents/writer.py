"""Writer Agent: generates articles/reports based on research material.

Demonstrates an A2A agent that takes input (research findings) and
produces a structured written artifact.
"""
from __future__ import annotations

from typing import Optional

from ...llm import DeepSeekClient
from ..models import AgentSkill, Task, TaskState, text_artifact, text_message
from .base import BaseA2AAgent


class WriterAgent(BaseA2AAgent):
    """Agent that writes structured articles from research material."""

    def __init__(self, base_url: str = "http://localhost:8004",
                 llm_client: Optional[DeepSeekClient] = None):
        super().__init__(
            name="Writer Agent",
            description="Writes structured articles and reports based on input material.",
            version="1.0.0",
            base_url=base_url,
        )
        self.llm_client = llm_client

    def get_skills(self) -> list[AgentSkill]:
        return [
            AgentSkill(
                id="write-article",
                name="Article Writing",
                description="Write a structured article with introduction, body sections, and conclusion based on provided material.",
                tags=["writing", "content-generation", "article"],
                examples=["Write an article about LangGraph", "Generate a report on MCP"],
            ),
            AgentSkill(
                id="summarize",
                name="Text Summarization",
                description="Create concise summaries of long text while preserving key points.",
                tags=["summarization", "condensation"],
                examples=["Summarize this text", "Give me the key points"],
            ),
        ]

    async def handle_task(self, task: Task) -> Task:
        input_text = task.history[0].text

        # Determine if this is a summarization request
        is_summary = any(
            kw in input_text.lower()
            for kw in ["summarize", "summary", "key points", "tl;dr", "总结", "摘要"]
        )

        if is_summary:
            content = await self.llm_client.complete([
                {"role": "system", "content": "Summarize the supplied material in concise Markdown. Preserve important facts and conclusions."},
                {"role": "user", "content": input_text},
            ], max_tokens=400) if self.llm_client else self._summarize(input_text)
            artifact_name = "summary.md"
        else:
            content = await self.llm_client.complete([
                {"role": "system", "content": "You are a technical writer. Write a well-structured, accurate Markdown article based on the supplied topic and research material."},
                {"role": "user", "content": input_text},
            ], max_tokens=800) if self.llm_client else self._write_article(input_text)
            artifact_name = "article.md"

        reply = text_message(
            role="agent",
            text=f"Writing complete. Generated {artifact_name} ({len(content)} chars).",
        )
        task.add_message(reply)
        task.add_artifact(text_artifact(
            name=artifact_name,
            text=content,
            description="Generated written content",
        ))
        task.transition(TaskState.COMPLETED, message=reply)
        return task

    def _write_article(self, topic: str) -> str:
        """Generate a structured article about a topic."""
        topic_clean = topic.replace("write an article about", "").replace("Write an article about", "").strip()
        return f"""# {topic_clean.title()}: A Comprehensive Overview

## Introduction

{topic_clean.title()} has emerged as a significant topic in modern AI systems. This article explores its core concepts, architecture, practical applications, and future directions.

## Core Concepts

### 1. Definition and Purpose
{topic_clean.title()} is designed to address key challenges in building intelligent systems. It provides a structured approach to managing complexity, enabling more robust and maintainable AI applications.

### 2. Key Components
- **Component A**: Handles the primary functionality and serves as the foundation
- **Component B**: Manages state and transitions between different phases
- **Component C**: Provides integration points with external systems

## Architecture

The architecture follows a modular design pattern:

1. **Input Layer**: Receives and validates incoming requests
2. **Processing Layer**: Executes core logic with support for branching and cycles
3. **Output Layer**: Formats and delivers results with proper metadata

## Practical Applications

### Use Case 1: Multi-step Workflows
{topic_clean.title()} excels at orchestrating complex, multi-step workflows where each step depends on the results of previous steps.

### Use Case 2: Human-in-the-Loop Systems
It supports pausing execution for human review and resuming with additional input, making it suitable for high-stakes applications.

### Use Case 3: Long-running Tasks
The persistent state mechanism enables tasks that span multiple sessions or even days.

## Best Practices

1. **Start simple**: Begin with a linear flow before adding complexity
2. **Design state carefully**: Define clear state schemas that capture all necessary information
3. **Add observability**: Instrument each node to track execution and debug issues
4. **Handle errors**: Implement retry logic and fallback paths for robustness

## Conclusion

{topic_clean.title()} represents a powerful paradigm for building the next generation of AI applications. By providing structured state management and flexible execution models, it enables developers to build more capable, reliable, and maintainable intelligent systems.

---

*This article was generated by the Writer Agent as a demonstration of the A2A protocol.*
"""

    def _summarize(self, text: str) -> str:
        """Create a concise summary."""
        # Simple extractive summary: take first 3 sentences + key points
        sentences = text.replace("!", ".").replace("?", ".").split(".")
        sentences = [s.strip() for s in sentences if len(s.strip()) > 20]

        summary = "# Summary\n\n"
        summary += "## Key Points\n\n"
        for i, s in enumerate(sentences[:5], 1):
            summary += f"{i}. {s}.\n"

        summary += f"\n## Overview\n\n"
        summary += f"The text discusses {text[:100]}... and covers approximately {len(sentences)} key ideas. "
        summary += f"Total length: {len(text)} characters.\n"

        return summary
