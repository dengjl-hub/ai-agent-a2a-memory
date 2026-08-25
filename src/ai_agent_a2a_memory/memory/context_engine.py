"""Context Engine: advanced context assembly and prompt engineering.

Builds optimized prompts by combining:
1. System prompt (role + instructions)
2. Long-term memory (summaries + semantic facts)
3. Short-term memory (recent conversation)
4. Current user query
5. Tool definitions (if applicable)

Implements context window management with token budgeting.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

from .memory_manager import MemoryManager


@dataclass
class ContextBudget:
    """Token budget allocation for different context sections."""
    system_prompt: int = 500
    summaries: int = 500
    semantic_memory: int = 300
    recent_conversation: int = 1000
    tool_definitions: int = 500
    current_query: int = 200
    response_reserve: int = 1000  # reserve for model output

    @property
    def total(self) -> int:
        return sum([
            self.system_prompt, self.summaries, self.semantic_memory,
            self.recent_conversation, self.tool_definitions,
            self.current_query, self.response_reserve,
        ])


# Rough token estimation: 1 token ≈ 4 chars for English, ≈ 1.5 chars for Chinese
def estimate_tokens(text: str) -> int:
    """Rough token count estimation."""
    # Count Chinese chars and other chars separately
    chinese_chars = sum(1 for c in text if '\u4e00' <= c <= '\u9fff')
    other_chars = len(text) - chinese_chars
    return int(chinese_chars / 1.5 + other_chars / 4) + 1


def truncate_to_tokens(text: str, max_tokens: int) -> str:
    """Truncate text to fit within a token budget."""
    if estimate_tokens(text) <= max_tokens:
        return text
    # Binary search for the right truncation point
    chars = len(text)
    while chars > 0 and estimate_tokens(text[:chars]) > max_tokens:
        chars = int(chars * 0.9)
    return text[:chars] + "..."


class ContextEngine:
    """Advanced context assembly engine with token budgeting.

    Builds optimized prompts by allocating token budgets to different
    memory sections and prioritizing the most relevant information.
    """

    def __init__(self, memory_manager: MemoryManager,
                 system_prompt: str = "",
                 budget: Optional[ContextBudget] = None):
        self.memory = memory_manager
        self.system_prompt = system_prompt
        self.budget = budget or ContextBudget()

    def build_prompt(
        self, session_id: str, query: str,
        tools: Optional[list[dict[str, Any]]] = None,
    ) -> dict[str, Any]:
        """Build a complete prompt with all context sections.

        Returns:
            dict with 'messages' (list of role/content dicts),
            'context_info' (metadata about what was included),
            and 'token_estimate'.
        """
        messages = []
        context_info = {"sections": {}}

        # 1. System prompt
        if self.system_prompt:
            sys_text = truncate_to_tokens(self.system_prompt, self.budget.system_prompt)
            messages.append({"role": "system", "content": sys_text})
            context_info["sections"]["system_prompt"] = estimate_tokens(sys_text)

        # 2. Build memory context
        memory_context = self.memory.build_context(
            session_id, query,
            max_events=10,
            max_semantic=5,
            include_summaries=True,
        )

        # 2a. Summaries
        summary_text = ""
        if memory_context["summaries"]:
            summary_lines = ["## Previous Summaries"]
            for s in memory_context["summaries"][-2:]:
                summary_lines.append(f"- {s['content'][:200]}")
            summary_text = "\n".join(summary_lines)
            summary_text = truncate_to_tokens(summary_text, self.budget.summaries)
            context_info["sections"]["summaries"] = estimate_tokens(summary_text)

        # 2b. Semantic memory
        semantic_text = ""
        if memory_context["semantic_results"]:
            sem_lines = ["## Relevant Facts"]
            for item in memory_context["semantic_results"]:
                sem_lines.append(f"- [{item['score']:.2f}] {item['content']}")
            semantic_text = "\n".join(sem_lines)
            semantic_text = truncate_to_tokens(semantic_text, self.budget.semantic_memory)
            context_info["sections"]["semantic_memory"] = estimate_tokens(semantic_text)

        # Combine memory sections into one user message (or system context)
        memory_parts = []
        if summary_text:
            memory_parts.append(summary_text)
        if semantic_text:
            memory_parts.append(semantic_text)

        if memory_parts:
            memory_block = "\n\n".join(memory_parts)
            messages.append({"role": "system", "content": memory_block})

        # 3. Recent conversation (as message history)
        recent = memory_context["recent_events"]
        conv_tokens = 0
        # Process in reverse to prioritize recent messages
        for event in reversed(recent):
            etype = event["event_type"]
            if etype == "user_message":
                role = "user"
            elif etype == "agent_message":
                role = "assistant"
            else:
                continue  # skip tool events in basic prompt

            content = event["content"]
            etokens = estimate_tokens(content)
            if conv_tokens + etokens > self.budget.recent_conversation:
                content = truncate_to_tokens(content, self.budget.recent_conversation - conv_tokens)
                etokens = estimate_tokens(content)

            messages.append({"role": role, "content": content})
            conv_tokens += etokens

            if conv_tokens >= self.budget.recent_conversation:
                break

        # Reorder messages: system first, then conversation in chronological order
        system_msgs = [m for m in messages if m["role"] == "system"]
        conv_msgs = [m for m in messages if m["role"] != "system"]
        # conv_msgs was built in reverse, so reverse back
        conv_msgs.reverse()
        messages = system_msgs + conv_msgs
        context_info["sections"]["recent_conversation"] = conv_tokens

        # 4. Current query
        query_text = truncate_to_tokens(query, self.budget.current_query)
        messages.append({"role": "user", "content": query_text})
        context_info["sections"]["current_query"] = estimate_tokens(query_text)

        # 5. Tools (if provided)
        if tools:
            context_info["sections"]["tools"] = len(tools)

        # Total token estimate
        total_tokens = sum(estimate_tokens(m["content"]) for m in messages)
        context_info["total_tokens"] = total_tokens
        context_info["message_count"] = len(messages)
        context_info["budget_total"] = self.budget.total
        context_info["stats"] = memory_context.get("stats", {})

        return {
            "messages": messages,
            "context_info": context_info,
            "tools": tools or [],
        }

    def format_for_display(self, prompt: dict[str, Any]) -> str:
        """Format the built prompt for human-readable display."""
        lines = ["=" * 60, "BUILT PROMPT", "=" * 60, ""]
        info = prompt["context_info"]
        lines.append(f"Total tokens: ~{info['total_tokens']}")
        lines.append(f"Messages: {info['message_count']}")
        lines.append(f"Budget: ~{info['budget_total']}")
        lines.append("")
        lines.append("Sections:")
        for section, tokens in info["sections"].items():
            lines.append(f"  - {section}: ~{tokens} tokens")
        lines.append("")
        lines.append("-" * 60)
        for i, msg in enumerate(prompt["messages"]):
            lines.append(f"\n[{i}] {msg['role'].upper()}:")
            lines.append(msg["content"][:500])
            if len(msg["content"]) > 500:
                lines.append(f"... ({len(msg['content'])} chars total)")
        lines.append("\n" + "=" * 60)
        return "\n".join(lines)
