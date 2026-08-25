"""Example 04: A2A Streaming via SSE.

Demonstrates the message/stream endpoint which uses Server-Sent Events (SSE)
to provide real-time updates:
1. Task creation event
2. Status update (working)
3. Artifact updates (incremental chunks)
4. Final status update (completed)

Streaming is essential for long-running tasks and responsive UIs.
"""
import asyncio
import sys
import os
import json

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from ai_agent_a2a_memory.a2a import A2AServer
from ai_agent_a2a_memory.a2a.agents import ResearcherAgent
from ai_agent_a2a_memory.llm import DeepSeekClient
from fastapi.testclient import TestClient


def main():
    print("=" * 60)
    print("A2A Streaming (SSE)")
    print("=" * 60)

    agent = ResearcherAgent(
        base_url="http://localhost:8003",
        llm_client=DeepSeekClient.from_settings(),
    )
    server = A2AServer(agent.get_agent_card(), agent.handle_task)
    client = TestClient(server.app)

    # Send a streaming request
    print("\n📡 Sending streaming request to /message/stream...")
    print("   (Each line is an SSE event)\n")

    rpc_request = {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "message/stream",
        "params": {
            "message": {
                "role": "user",
                "parts": [{"type": "text", "text": "Research A2A protocol"}],
            }
        },
    }

    event_count = 0
    with client.stream("POST", "/message/stream", json=rpc_request) as response:
        print(f"   HTTP Status: {response.status_code}")
        print(f"   Content-Type: {response.headers.get('content-type')}")
        print()

        for line in response.iter_lines():
            if line.startswith("data: "):
                event_count += 1
                data = json.loads(line[6:])
                result = data.get("result", {})
                kind = result.get("kind", "unknown")

                if kind == "task":
                    print(f"   📦 [{event_count}] Task created:")
                    print(f"      ID: {result['id'][:12]}...")
                    print(f"      State: {result['status']['state']}")
                    print(f"      Context: {result['contextId'][:12]}...")

                elif kind == "status-update":
                    state = result["status"]["state"]
                    final = result.get("final", False)
                    marker = "🏁" if final else "🔄"
                    print(f"   {marker} [{event_count}] Status update: {state}"
                          f"{' (FINAL)' if final else ''}")

                elif kind == "artifact-update":
                    artifact = result["artifact"]
                    append = result.get("append", False)
                    last = result.get("lastChunk", False)
                    text = ""
                    for part in artifact.get("parts", []):
                        if part["type"] == "text":
                            text = part["text"]
                    print(f"   📄 [{event_count}] Artifact: {artifact.get('name', 'unnamed')}"
                          f" (append={append}, last={last})")
                    print(f"      Preview: {text[:100]}...")

                else:
                    print(f"   ❓ [{event_count}] Unknown event kind: {kind}")
                    print(f"      Keys: {list(result.keys())}")

    print(f"\n   Total events received: {event_count}")

    print("\n✅ Key concepts learned:")
    print("   - SSE (Server-Sent Events) for real-time updates")
    print("   - Event kinds: task, status-update, artifact-update")
    print("   - Artifact streaming: append=true for incremental chunks")
    print("   - lastChunk=true marks the final chunk of an artifact")
    print("   - final=true on status-update marks end of stream")
    print("   - Requires AgentCard.capabilities.streaming = true")


if __name__ == "__main__":
    main()
