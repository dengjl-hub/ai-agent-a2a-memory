"""Example 06: Memory - Vector Semantic Search.

Demonstrates semantic memory retrieval:
- Store facts/preferences as vectors (embeddings)
- Search by semantic similarity, not just keyword matching
- Metadata filtering and recency boosting
- Access tracking (frequency + recency)

Uses a hash-based embedder (no API needed). In production, replace with
a real embedding model like bge-small-zh-v1.5 or text-embedding-3-small.
"""
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from ai_agent_a2a_memory.memory import VectorMemory, SimpleEmbedder


def main():
    print("=" * 60)
    print("Memory System: Vector Semantic Search")
    print("=" * 60)

    # Create vector memory with simple hash embedder
    vm = VectorMemory(dim=384)
    session_id = "session-demo-002"

    print(f"\n🧠 Adding memory entries (session: {session_id})...")

    # Add various facts and preferences
    facts = [
        ("User is a backend engineer with 3 years of Java experience.", {"type": "profile", "importance": "high"}),
        ("User works at Pinduoduo on the TEMU after-sales team.", {"type": "work", "importance": "high"}),
        ("User is learning AI agent development and wants to build multi-agent systems.", {"type": "goal", "importance": "high"}),
        ("User prefers Python for AI projects but uses Java for backend work.", {"type": "preference", "importance": "medium"}),
        ("User has experience with Redis, Kafka, MySQL, and Elasticsearch.", {"type": "skills", "importance": "medium"}),
        ("User is interested in the A2A protocol and MCP for agent communication.", {"type": "interest", "importance": "medium"}),
        ("User wants to transition to an AI engineer role within 1-2 years.", {"type": "career_goal", "importance": "high"}),
        ("User finds RAG too basic and wants to learn more advanced agent techniques.", {"type": "preference", "importance": "medium"}),
        ("User has a master's degree in software engineering from South China University of Technology.", {"type": "education", "importance": "low"}),
        ("User is based in Shanghai and works 10:00-22:30 on weekdays.", {"type": "schedule", "importance": "low"}),
    ]

    for content, meta in facts:
        entry = vm.add(content, metadata={"session_id": session_id, **meta})
        print(f"   + [{entry.id[:8]}] {content[:60]}...")

    print(f"\n📊 Total entries: {vm.count()}")

    # ─── Semantic Search ───────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("Semantic Search Demonstrations")
    print("=" * 60)

    queries = [
        ("What does the user do for work?", 3),
        ("What technology is the user learning?", 3),
        ("What are the user's career plans?", 3),
        ("What programming languages does the user know?", 3),
    ]

    for query, top_k in queries:
        print(f"\n🔍 Query: '{query}'")
        results = vm.search(query, top_k=top_k, threshold=0.05,
                            metadata_filter={"session_id": session_id})
        for i, (entry, score) in enumerate(results, 1):
            print(f"   {i}. [{score:.3f}] {entry.content[:70]}")
            print(f"      type={entry.metadata.get('type', '?')}, "
                  f"importance={entry.metadata.get('importance', '?')}")

    # ─── Recency Boost ─────────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("Recency Boost Comparison")
    print("=" * 60)

    # Access one entry multiple times to make it "recent"
    target = vm.all_entries()[0]
    for _ in range(5):
        vm.search(target.content, top_k=1, metadata_filter={"session_id": session_id})

    print(f"\n📌 Entry accessed 5 times: {target.content[:50]}...")
    print(f"   access_count={target.access_count}, last_accessed={target.last_accessed}")

    # Search with and without recency boost
    query = "What is the user's job?"
    print(f"\n🔍 Query: '{query}'")

    print("   Without recency boost:")
    results_no_boost = vm.search(query, top_k=3, recency_boost=0.0,
                                  metadata_filter={"session_id": session_id})
    for entry, score in results_no_boost:
        print(f"      [{score:.3f}] {entry.content[:50]}... (accesses={entry.access_count})")

    print("   With recency boost (0.5):")
    results_boost = vm.search(query, top_k=3, recency_boost=0.5,
                               metadata_filter={"session_id": session_id})
    for entry, score in results_boost:
        print(f"      [{score:.3f}] {entry.content[:50]}... (accesses={entry.access_count})")

    print("\n✅ Key concepts learned:")
    print("   - Semantic search: find relevant facts by meaning, not keywords")
    print("   - Embeddings: text → vector (hash-based for demo, real model in prod)")
    print("   - Cosine similarity: measure of semantic relatedness")
    print("   - Metadata filtering: narrow results by type/importance/session")
    print("   - Recency boost: frequently/recently accessed items rank higher")
    print("   - Access tracking: count and timestamp for each entry")


if __name__ == "__main__":
    main()
