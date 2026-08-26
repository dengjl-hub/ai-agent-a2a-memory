"""Researcher Agent: gathers information on a topic.

In a real system this would call search APIs / RAG. Here it demonstrates
the A2A agent pattern with a mock knowledge base.
"""
from __future__ import annotations

from typing import Optional

from ...llm import DeepSeekClient
from ..models import AgentSkill, Task, TaskState, text_artifact, text_message
from .base import BaseA2AAgent


# Mock knowledge base for demonstration
KNOWLEDGE_BASE = {
    "langgraph": "LangGraph is a library for building stateful, multi-actor applications with LLMs. It extends LangChain with primitives for cycles, branching, and persistent state. Key concepts: StateGraph, Nodes, Edges, Checkpointer.",
    "mcp": "The Model Context Protocol (MCP) is an open standard for connecting AI models with external tools and data sources. It uses a client-server architecture with stdio or HTTP transport. Servers expose tools, resources, and prompts.",
    "a2a": "The Agent-to-Agent (A2A) Protocol is a standard for communication between AI agents. It defines Agent Cards for discovery, Tasks for work units, and JSON-RPC for transport. Key concepts: AgentCard, Task, Message, Artifact, Part.",
    "rag": "Retrieval-Augmented Generation (RAG) combines information retrieval with text generation. It retrieves relevant documents from a knowledge base and includes them in the LLM prompt. Advanced variants: Multi-query, HyDE, Reranking, GraphRAG.",
    "agent memory": "Agent memory systems enable LLMs to retain information across conversations. Approaches include: sliding window, vector memory (semantic search), summary memory, and event sourcing. Production systems combine multiple memory types.",
}


class ResearcherAgent(BaseA2AAgent):
    """Agent that researches a topic and returns structured findings."""

    def __init__(self, base_url: str = "http://localhost:8003",
                 llm_client: Optional[DeepSeekClient] = None):
        super().__init__(
            name="Researcher Agent",
            description="Researches topics and returns structured findings with sources.",
            version="1.0.0",
            base_url=base_url,
        )
        self.llm_client = llm_client

    def get_skills(self) -> list[AgentSkill]:
        return [
            AgentSkill(
                id="research-topic",
                name="Topic Research",
                description="Research a given topic and return key findings, concepts, and references.",
                tags=["research", "information-gathering", "knowledge"],
                examples=["Research LangGraph", "What is MCP protocol?", "Tell me about A2A"],
            ),
        ]

    async def handle_task(self, task: Task) -> Task:
        query_text = task.history[0].text
        query = query_text.lower().strip()

        if self.llm_client:
            report = await self.llm_client.complete([
                {"role": "system", "content": "You are a research agent. Return a factual Markdown report with headings, key findings, and sources. Do not invent citations."},
                {"role": "user", "content": query_text},
            ], max_tokens=600)
            reply = text_message(role="agent", text="Research complete. DeepSeek generated the research report.")
            task.add_message(reply)
            task.add_artifact(text_artifact(
                name="research-report.md", text=report,
                description="DeepSeek-generated research report",
            ))
            task.transition(TaskState.COMPLETED, message=reply)
            return task

        # Simple keyword matching against mock KB
        findings = []
        for keyword, content in KNOWLEDGE_BASE.items():
            if keyword in query or any(w in query for w in keyword.split()):
                findings.append({"topic": keyword, "content": content})

        if not findings:
            # Generic response for unknown topics
            findings.append({
                "topic": "general",
                "content": f"Research findings for '{query}': This is a mock research result. In production, this would call search APIs and RAG systems to gather real information.",
            })

        # Build structured response
        result_text = "## Research Findings\n\n"
        for i, f in enumerate(findings, 1):
            result_text += f"### {i}. {f['topic'].title()}\n\n{f['content']}\n\n"

        result_text += f"**Sources**: {len(findings)} reference(s) found\n"
        result_text += f"**Query**: {task.history[0].text}\n"

        reply = text_message(
            role="agent",
            text=f"Research complete. Found {len(findings)} relevant topic(s).",
        )
        task.add_message(reply)
        task.add_artifact(text_artifact(
            name="research-report.md",
            text=result_text,
            description="Structured research report with findings",
        ))
        task.transition(TaskState.COMPLETED, message=reply)
        return task
