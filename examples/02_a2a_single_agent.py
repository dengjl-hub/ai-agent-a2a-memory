"""Example 02: A2A single agent communication.

Demonstrates the full A2A request lifecycle:
1. Client fetches Agent Card
2. Client sends a message (message/send)
3. Server creates a Task, processes it, returns result
4. Client can query task status (tasks/get)

Uses an in-process TestClient (no network needed).
"""
import asyncio
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from ai_agent_a2a_memory.a2a import A2AServer, TaskState
from ai_agent_a2a_memory.a2a.agents import ResearcherAgent
from ai_agent_a2a_memory.llm import DeepSeekClient
from fastapi.testclient import TestClient


def main():
    # Create server
    agent = ResearcherAgent(
        base_url="http://localhost:8003",
        llm_client=DeepSeekClient.from_settings(),
    )
    server = A2AServer(agent.get_agent_card(), agent.handle_task)
    client = TestClient(server.app)

    print("=" * 60)
    print("A2A Single Agent Communication")
    print("=" * 60)

    # Step 1: Fetch Agent Card
    print("\n[1] Fetching Agent Card...")
    resp = client.get("/.well-known/agent-card.json")
    card = resp.json()
    print(f"    Agent: {card['name']} v{card['version']}")
    print(f"    Skills: {[s['name'] for s in card['skills']]}")

    # Step 2: Send a message via JSON-RPC
    print("\n[2] Sending research task via message/send...")
    rpc_request = {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "message/send",
        "params": {
            "message": {
                "role": "user",
                "parts": [{"type": "text", "text": "Research LangGraph and MCP protocol"}],
                "messageId": "msg-001",
            }
        },
    }
    resp = client.post("/", json=rpc_request)
    result = resp.json()["result"]

    print(f"    Task ID: {result['id']}")
    print(f"    Status: {result['status']['state']}")
    print(f"    Artifacts: {len(result.get('artifacts', []))}")

    # Show the artifact content
    if result.get("artifacts"):
        artifact = result["artifacts"][0]
        print(f"\n    📄 Artifact: {artifact['name']}")
        text_parts = [p["text"] for p in artifact["parts"] if p["type"] == "text"]
        content = "".join(text_parts)
        print(f"    Content preview:\n{content[:500]}...")

    # Step 3: Query task status
    print("\n[3] Querying task via tasks/get...")
    rpc_request = {
        "jsonrpc": "2.0",
        "id": 2,
        "method": "tasks/get",
        "params": {"id": result["id"]},
    }
    resp = client.post("/", json=rpc_request)
    task = resp.json()["result"]
    print(f"    Task {task['id']}: state={task['status']['state']}, "
          f"history={len(task.get('history', []))} messages")

    # Step 4: List all tasks
    print("\n[4] Listing all tasks via tasks/list...")
    rpc_request = {
        "jsonrpc": "2.0",
        "id": 3,
        "method": "tasks/list",
        "params": {},
    }
    resp = client.post("/", json=rpc_request)
    listing = resp.json()["result"]
    print(f"    Total tasks: {listing['total']}")
    for t in listing["tasks"]:
        print(f"      - {t['id'][:8]}...: {t['status']['state']}")

    print("\n✅ Key concepts learned:")
    print("   - JSON-RPC 2.0 transport (method + params)")
    print("   - Task lifecycle: submitted → working → completed")
    print("   - message/send: create and process a task")
    print("   - tasks/get: query task state and artifacts")
    print("   - tasks/list: enumerate all tasks")
    print("   - Artifacts: structured outputs with Parts (text/data/file)")


if __name__ == "__main__":
    main()
