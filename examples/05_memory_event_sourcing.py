"""Example 05: Memory - Event Sourcing.

Demonstrates the event sourcing pattern for agent memory:
- Every interaction is recorded as an immutable event
- Events have types: user_message, agent_message, tool_call, tool_result, memory_note, summary
- Each session has monotonically increasing sequence numbers
- Events can be filtered by type, sequence range, and retrieved

Event sourcing is the foundation of reliable agent memory - you can
rebuild any derived state (summaries, vectors) from the event log.
"""
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from ai_agent_a2a_memory.memory import EventStore, EventType


def main():
    print("=" * 60)
    print("Memory System: Event Sourcing")
    print("=" * 60)

    # Create an in-memory event store
    store = EventStore(db_path=":memory:")
    session_id = "session-demo-001"

    print(f"\n📝 Recording events for session: {session_id}")

    # Simulate a conversation
    events = [
        (EventType.USER_MESSAGE, "Hello, I want to learn about AI agents."),
        (EventType.AGENT_MESSAGE, "Hi! I'd be happy to help you learn about AI agents. What specifically interests you?"),
        (EventType.USER_MESSAGE, "I want to understand multi-agent systems and how they communicate."),
        (EventType.TOOL_CALL, "search", {"tool_name": "web_search", "query": "multi-agent communication protocols"}),
        (EventType.TOOL_RESULT, "search", {"tool_name": "web_search", "result": "Found A2A protocol, MCP, and LangGraph as key technologies."}),
        (EventType.AGENT_MESSAGE, "Multi-agent systems use protocols like A2A (Agent-to-Agent) for communication. Agents can also use MCP to access shared tools and data sources."),
        (EventType.MEMORY_NOTE, "User is interested in multi-agent systems and communication protocols.", {"importance": "high"}),
        (EventType.USER_MESSAGE, "Can you recommend some resources to learn more?"),
        (EventType.AGENT_MESSAGE, "Sure! I recommend: 1) The A2A protocol specification, 2) LangGraph documentation, 3) Building a simple multi-agent pipeline as a hands-on project."),
    ]

    for i, item in enumerate(events):
        if len(item) == 3:
            etype, content, meta = item
        else:
            etype, content = item
            meta = {}
        event = store.append(session_id, etype, content, meta)
        print(f"   [{event.sequence:2d}] {etype.value:15s} | {content[:60]}")

    # ─── Query patterns ────────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("Querying the Event Store")
    print("=" * 60)

    # Total count
    total = store.get_event_count(session_id)
    print(f"\n📊 Total events: {total}")

    # By type
    user_count = store.get_event_count(session_id, EventType.USER_MESSAGE)
    agent_count = store.get_event_count(session_id, EventType.AGENT_MESSAGE)
    tool_count = store.get_event_count(session_id, EventType.TOOL_CALL)
    print(f"   User messages: {user_count}")
    print(f"   Agent messages: {agent_count}")
    print(f"   Tool calls: {tool_count}")

    # Recent events
    print(f"\n📜 Last 3 events:")
    recent = store.get_recent_events(session_id, n=3)
    for e in recent:
        print(f"   [{e.sequence}] {e.event_type.value}: {e.content[:50]}")

    # Filter by type
    print(f"\n🔧 All tool events:")
    tool_events = store.get_session_events(
        session_id, event_types=[EventType.TOOL_CALL, EventType.TOOL_RESULT]
    )
    for e in tool_events:
        print(f"   [{e.sequence}] {e.event_type.value}: {e.content[:60]}")

    # Sequence range
    print(f"\n📖 Events 3-6:")
    ranged = store.get_session_events(session_id, start_seq=3, end_seq=6)
    for e in ranged:
        print(f"   [{e.sequence}] {e.event_type.value}: {e.content[:50]}")

    # Sessions
    print(f"\n🗂️  All sessions:")
    sessions = store.list_sessions()
    for s in sessions:
        print(f"   {s['session_id']}: {s['event_count']} events, last_seq={s['last_seq']}")

    print("\n✅ Key concepts learned:")
    print("   - Event sourcing: every interaction is an immutable event")
    print("   - Event types: user_message, agent_message, tool_call, tool_result, memory_note, summary")
    print("   - Monotonic sequence numbers per session")
    print("   - Query by type, sequence range, recency")
    print("   - Derived state (summaries, vectors) can be rebuilt from events")
    print("   - SQLite-backed for persistence, or in-memory for testing")


if __name__ == "__main__":
    main()
