"""Example 07: Memory - Compression and Consolidation.

Demonstrates memory compression (consolidation):
- When event count exceeds threshold, old events are compressed into summaries
- Summaries are stored as SUMMARY events and indexed in vector memory
- Auto-compression triggers on each new message
- Compression preserves key information while reducing context size

This is analogous to human memory consolidation - short-term memory
(recent events) is consolidated into long-term memory (summaries).
"""
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from ai_agent_a2a_memory.memory import MemoryManager, EventType


def main():
    print("=" * 60)
    print("Memory System: Compression & Consolidation")
    print("=" * 60)

    # Create memory manager with low threshold for demo
    mm = MemoryManager(
        db_path=":memory:",
        vector_dim=384,
        compression_threshold=15,  # compress after 15 raw events
        summary_interval=10,        # summarize 10 events at a time
    )
    session_id = "session-compress-demo"

    print(f"\n⚙️  Configuration:")
    print(f"   Compression threshold: {mm.compression_threshold} events")
    print(f"   Summary interval: {mm.summary_interval} events per summary")
    print(f"   Session: {session_id}")

    # ─── Simulate a long conversation ──────────────────────────────────────
    print(f"\n💬 Simulating 25 turns of conversation...")

    topics = [
        "AI agents", "LangGraph", "MCP protocol", "A2A protocol",
        "vector databases", "RAG systems", "prompt engineering",
        "function calling", "multi-agent systems", "agent memory",
        "model context windows", "token optimization", "agent evaluation",
        "human-in-the-loop", "agent observability", "agent deployment",
        "fine-tuning vs prompting", "retrieval strategies", "agent security",
        "cost optimization", "latency reduction", "agent testing",
        "production deployment", "monitoring and alerting", "scaling agents",
    ]

    for i, topic in enumerate(topics):
        user_text = f"Tell me about {topic} and how it relates to building production AI systems."
        agent_text = f"Here's what I know about {topic}: it's an important concept for building reliable AI agents. Key points include understanding the fundamentals, practical applications, and common pitfalls. Would you like me to dive deeper into any specific aspect?"

        mm.record_user_message(session_id, user_text)
        mm.record_agent_message(session_id, agent_text)

        # Check if auto-compression triggered
        stats = mm.get_session_stats(session_id)
        if stats["summaries"] > 0 and i % 5 == 0:
            print(f"   Turn {i+1}: total={stats['total_events']}, "
                  f"summaries={stats['summaries']}, "
                  f"should_compress={stats['should_compress']}")

    # ─── Show results ───────────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("After 25 turns (50 events)")
    print("=" * 60)

    stats = mm.get_session_stats(session_id)
    print(f"\n📊 Session stats:")
    print(f"   Total events: {stats['total_events']}")
    print(f"   User messages: {stats['user_messages']}")
    print(f"   Agent messages: {stats['agent_messages']}")
    print(f"   Summaries: {stats['summaries']}")
    print(f"   Semantic entries: {stats['semantic_entries']}")
    print(f"   Should compress: {stats['should_compress']}")

    # Show summaries
    print(f"\n📝 Generated summaries:")
    summaries = mm.get_summaries(session_id)
    for i, s in enumerate(summaries, 1):
        covers_from = s.metadata.get("covers_from", "?")
        covers_to = s.metadata.get("covers_to", "?")
        event_count = s.metadata.get("event_count", "?")
        print(f"\n   Summary {i} (events #{covers_from}-#{covers_to}, {event_count} events):")
        print(f"   {s.content[:300]}...")

    # ─── Context assembly with compression ──────────────────────────────────
    print("\n" + "=" * 60)
    print("Context Assembly (with summaries)")
    print("=" * 60)

    query = "What did we discuss about agent memory and observability?"
    context = mm.build_context(session_id, query, max_events=5, max_semantic=3)

    print(f"\n🔍 Query: '{query}'")
    print(f"\n📊 Context stats:")
    for k, v in context["stats"].items():
        print(f"   {k}: {v}")

    print(f"\n📄 Context text (first 800 chars):")
    print(context["context_text"][:800])

    if len(context["context_text"]) > 800:
        print(f"... ({len(context['context_text'])} chars total)")

    # ─── Manual compression ─────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("Manual Compression")
    print("=" * 60)

    result = mm.compress(session_id)
    if result:
        print(f"\n✅ Manual compression generated:")
        print(f"   Covers events #{result.metadata.get('covers_from')}-#{result.metadata.get('covers_to')}")
        print(f"   Content: {result.content[:200]}...")
    else:
        print("\n   Not enough events to compress (need at least 5)")

    print("\n✅ Key concepts learned:")
    print("   - Memory compression: old events consolidated into summaries")
    print("   - Auto-compression: triggers when event count exceeds threshold")
    print("   - Summaries stored as events AND indexed in vector memory")
    print("   - Context assembly combines: summaries + semantic + recent events")
    print("   - Analogy: short-term memory → long-term memory consolidation")
    print("   - In production: use LLM for abstractive summarization")


if __name__ == "__main__":
    main()
