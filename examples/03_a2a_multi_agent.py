"""Example 03: A2A Multi-Agent collaboration.

Demonstrates a pipeline of three A2A agents working together:
1. Researcher Agent: gathers information on a topic
2. Writer Agent: writes an article based on the research
3. Reviewer Agent: reviews the article quality

Each agent is an independent A2A server. The orchestrator sends tasks
to each agent via the A2A protocol and passes results along the pipeline.

This is the core pattern for building multi-agent systems with A2A.
"""
import asyncio
import sys
import os
import json

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from ai_agent_a2a_memory.a2a import A2AServer
from ai_agent_a2a_memory.a2a.agents import ResearcherAgent, WriterAgent, ReviewerAgent
from ai_agent_a2a_memory.llm import DeepSeekClient
from fastapi.testclient import TestClient


def create_agent_server(agent, port: int):
    """Create an A2A server and TestClient for an agent."""
    server = A2AServer(agent.get_agent_card(), agent.handle_task)
    return TestClient(server.app)


def send_task(client, text: str) -> dict:
    """Send a task to an A2A agent and return the result."""
    resp = client.post("/", json={
        "jsonrpc": "2.0", "id": 1,
        "method": "message/send",
        "params": {"message": {
            "role": "user",
            "parts": [{"type": "text", "text": text}],
        }},
    })
    return resp.json()["result"]


def get_artifact_text(task_result: dict) -> str:
    """Extract text from the first artifact of a task result."""
    if not task_result.get("artifacts"):
        return ""
    for artifact in task_result["artifacts"]:
        for part in artifact["parts"]:
            if part["type"] == "text":
                return part["text"]
    return ""


def main():
    print("=" * 60)
    print("A2A Multi-Agent Collaboration Pipeline")
    print("Researcher → Writer → Reviewer")
    print("=" * 60)

    # Create three independent A2A agents backed by the same DeepSeek client
    llm_client = DeepSeekClient.from_settings()
    researcher = ResearcherAgent(base_url="http://localhost:8003", llm_client=llm_client)
    writer = WriterAgent(base_url="http://localhost:8004", llm_client=llm_client)
    reviewer = ReviewerAgent(base_url="http://localhost:8005", llm_client=llm_client)

    client_r = create_agent_server(researcher, 8003)
    client_w = create_agent_server(writer, 8004)
    client_v = create_agent_server(reviewer, 8005)

    topic = "LangGraph for building multi-agent systems"

    # ─── Step 1: Research ─────────────────────────────────────────────────
    print(f"\n🔬 [Step 1] Researcher Agent: researching '{topic}'...")
    research_result = send_task(client_r, f"Research {topic}")
    research_text = get_artifact_text(research_result)
    print(f"    Task: {research_result['id'][:8]}... → {research_result['status']['state']}")
    print(f"    Research output: {len(research_text)} chars")
    print(f"    Preview: {research_text[:200]}...")

    # ─── Step 2: Write ────────────────────────────────────────────────────
    print(f"\n✍️  [Step 2] Writer Agent: writing article from research...")
    # Pass research output to writer
    write_input = f"Write an article about: {topic}\n\nResearch material:\n{research_text[:1000]}"
    write_result = send_task(client_w, write_input)
    article_text = get_artifact_text(write_result)
    print(f"    Task: {write_result['id'][:8]}... → {write_result['status']['state']}")
    print(f"    Article output: {len(article_text)} chars")
    print(f"    Preview: {article_text[:200]}...")

    # ─── Step 3: Review ───────────────────────────────────────────────────
    print(f"\n🔍 [Step 3] Reviewer Agent: reviewing article quality...")
    review_result = send_task(client_v, f"Review this article:\n\n{article_text[:2000]}")

    # Extract review data (DataPart artifact)
    review_data = None
    review_report = ""
    for artifact in review_result.get("artifacts", []):
        for part in artifact["parts"]:
            if part["type"] == "data":
                review_data = part["data"]
            elif part["type"] == "text":
                review_report = part["text"]

    print(f"    Task: {review_result['id'][:8]}... → {review_result['status']['state']}")

    if review_data:
        print(f"\n    📊 Review Results:")
        print(f"       Overall score: {review_data['overall_score']}/100 ({review_data['verdict']})")
        print(f"       Dimension scores:")
        for dim, score in review_data["dimension_scores"].items():
            print(f"         - {dim}: {score}/100")
        print(f"       Metrics:")
        for k, v in review_data["metrics"].items():
            print(f"         - {k}: {v}")
        if review_data["issues"]:
            print(f"       Issues ({len(review_data['issues'])}):")
            for issue in review_data["issues"]:
                print(f"         - [{issue['severity']}] {issue['message']}")
        if review_data["suggestions"]:
            print(f"       Suggestions ({len(review_data['suggestions'])}):")
            for s in review_data["suggestions"]:
                print(f"         - {s}")

    # ─── Summary ───────────────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("Pipeline Summary")
    print("=" * 60)
    print(f"  Topic: {topic}")
    print(f"  Researcher: {research_result['status']['state']} ({len(research_text)} chars)")
    print(f"  Writer:     {write_result['status']['state']} ({len(article_text)} chars)")
    print(f"  Reviewer:   {review_result['status']['state']} (score: {review_data['overall_score'] if review_data else 'N/A'})")

    print("\n✅ Key concepts learned:")
    print("   - Each agent is an independent A2A server with its own Agent Card")
    print("   - Orchestrator sends tasks via message/send and passes results forward")
    print("   - Artifacts carry structured data (DataPart) and text (TextPart)")
    print("   - Agents can be developed, tested, and deployed independently")
    print("   - This is the foundation of scalable multi-agent architectures")


if __name__ == "__main__":
    main()
