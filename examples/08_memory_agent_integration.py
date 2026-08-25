"""Example 08: Memory + Agent Integration.

Demonstrates how to integrate the long-term memory system with an A2A agent:
1. Record each interaction in the event store
2. Auto-extract facts from user messages into vector memory
3. Build context (recent + semantic + summaries) before each response
4. Use context engineering with token budgeting
5. Auto-compress when threshold is reached

This is the complete memory-enabled agent loop.
"""
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from ai_agent_a2a_memory.memory import MemoryManager, ContextEngine, ContextBudget


def mock_llm_response(query: str, context: str) -> str:
    """Mock LLM response generator.

    In production, this would call an actual LLM API with the context.
    Here we generate a response that references the context.
    """
    has_memory = "Relevant Facts" in context or "Previous Summaries" in context
    has_recent = "Recent Conversation" in context

    response = f"Based on our conversation, here's my response to: '{query[:50]}'\n\n"

    if has_memory:
        response += "I've reviewed your past preferences and the relevant facts from our history. "
    if has_recent:
        response += "Considering our recent discussion, "

    response += (
        "I recommend focusing on practical implementation. "
        "Start with a simple prototype, then iterate based on what you learn. "
        "The key is to build something end-to-end that you can demonstrate. "
        "Would you like me to elaborate on any specific aspect?"
    )
    return response


def main():
    print("=" * 60)
    print("Memory + Agent Integration")
    print("Complete memory-enabled agent loop")
    print("=" * 60)

    # Initialize memory and context engine
    mm = MemoryManager(
        db_path=":memory:",
        vector_dim=384,
        compression_threshold=30,
        summary_interval=15,
    )

    system_prompt = (
        "You are a helpful AI career coach specializing in helping backend engineers "
        "transition to AI/ML engineering roles. You provide practical, actionable advice "
        "and remember the user's background, goals, and preferences across conversations."
    )

    budget = ContextBudget(
        system_prompt=300,
        summaries=400,
        semantic_memory=300,
        recent_conversation=800,
        current_query=200,
        response_reserve=800,
    )

    engine = ContextEngine(mm, system_prompt=system_prompt, budget=budget)
    session_id = "session-integration-demo"

    print(f"\n⚙️  System initialized:")
    print(f"   Session: {session_id}")
    print(f"   System prompt: {len(system_prompt)} chars")
    print(f"   Total token budget: ~{budget.total} tokens")

    # ─── Simulate a conversation with memory ────────────────────────────────
    conversation = [
        ("Hi, I'm a backend engineer with 3 years of Java experience. I want to transition to AI engineering.",
         "user"),
        ("Great to meet you! Transitioning from backend to AI is a great move. Your Java and distributed systems experience will be very valuable. What area of AI interests you most - ML engineering, AI application development, or research?",
         "agent"),
        ("I'm most interested in building AI applications, especially multi-agent systems. I've been learning LangChain and want to go deeper.",
         "user"),
        ("Excellent choice! Multi-agent systems are one of the hottest areas in AI application development. Since you already know LangChain, I recommend learning LangGraph for stateful multi-agent workflows, and the A2A protocol for agent communication. Would you like a structured learning plan?",
         "agent"),
        ("Yes, please give me a learning plan. I work 10-10:30-6 at Pinduoduo and have weekends free.",
         "user"),
        ("Based on your schedule, here's a 20-week plan: Weekdays 1.5h/night for theory, weekends 7h for projects. Phase 1 (W1-4): Python engineering + LLM APIs. Phase 2 (W5-8): LangGraph advanced + MCP + A2A. Phase 3 (W9-16): Build a multi-agent project. Phase 4 (W17-20): Interview prep. Shall I elaborate on any phase?",
         "agent"),
        ("Tell me more about the multi-agent project in phase 3.",
         "user"),
    ]

    print(f"\n💬 Simulating {len(conversation)} turns...")

    for i, (text, role) in enumerate(conversation):
        if role == "user":
            # Record user message (auto-extracts facts)
            mm.record_user_message(session_id, text)
            # Auto-compress if needed
            mm.auto_compress(session_id)

            # Build context for the agent
            prompt = engine.build_prompt(session_id, text)
            info = prompt["context_info"]

            print(f"\n   [{i+1}] USER: {text[:60]}...")
            print(f"        Context: {info['message_count']} msgs, ~{info['total_tokens']} tokens")
            print(f"        Sections: {list(info['sections'].keys())}")

            # Generate mock response
            response = mock_llm_response(text, prompt["messages"][-1]["content"])
            mm.record_agent_message(session_id, response)

        else:
            # This is a pre-written agent response (for demo)
            pass

    # ─── Show what the agent remembers ──────────────────────────────────────
    print("\n" + "=" * 60)
    print("What the Agent Remembers")
    print("=" * 60)

    stats = mm.get_session_stats(session_id)
    print(f"\n📊 Session stats:")
    for k, v in stats.items():
        print(f"   {k}: {v}")

    # Semantic search for user profile
    print(f"\n🧠 Semantic memory - 'user background':")
    results = mm.search_semantic(session_id, "user background experience", top_k=5)
    for item in results:
        print(f"   [{item['score']:.3f}] {item['content'][:70]}")

    print(f"\n🧠 Semantic memory - 'user goals':")
    results = mm.search_semantic(session_id, "career goals learning plan", top_k=5)
    for item in results:
        print(f"   [{item['score']:.3f}] {item['content'][:70]}")

    # ─── Final context assembly ─────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("Final Context Assembly")
    print("=" * 60)

    final_query = "What should I work on next?"
    prompt = engine.build_prompt(session_id, final_query, max_events=6, max_semantic=4)

    print(f"\n🔍 Query: '{final_query}'")
    print(f"\n📊 Prompt stats:")
    info = prompt["context_info"]
    print(f"   Messages: {info['message_count']}")
    print(f"   Total tokens: ~{info['total_tokens']}")
    print(f"   Budget: ~{info['budget_total']}")
    print(f"\n   Sections:")
    for section, tokens in info["sections"].items():
        print(f"      - {section}: ~{tokens} tokens")

    # Display the formatted prompt
    print(f"\n📄 Formatted prompt:")
    print(engine.format_for_display(prompt))

    print("\n✅ Key concepts learned:")
    print("   - Complete memory-enabled agent loop")
    print("   - Auto fact extraction from user messages")
    print("   - Context engineering with token budgeting")
    print("   - System prompt + summaries + semantic + recent conversation")
    print("   - Auto-compression on each message")
    print("   - Memory persists across sessions (SQLite)")
    print("   - This is production-ready architecture for agent memory")


if __name__ == "__main__":
    main()
