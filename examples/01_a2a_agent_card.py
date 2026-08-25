"""Example 01: A2A Agent Card discovery.

Demonstrates how an A2A client discovers and reads an agent's Agent Card.
The Agent Card is the entry point for A2A communication - it describes
the agent's identity, capabilities, skills, and endpoint.

Run: python examples/01_a2a_agent_card.py
(No API key needed - uses in-process server)
"""
import asyncio
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from ai_agent_a2a_memory.a2a import A2AServer, A2AClient
from ai_agent_a2a_memory.a2a.agents import ResearcherAgent


async def main():
    # Create an A2A agent and server
    agent = ResearcherAgent(base_url="http://localhost:8003")
    server = A2AServer(agent.get_agent_card(), agent.handle_task)

    print("=" * 60)
    print("A2A Agent Card Discovery")
    print("=" * 60)

    # The Agent Card is what other agents fetch to understand this agent
    card = agent.get_agent_card()
    print(f"\n📋 Agent Card for: {card.name}")
    print(f"   Description: {card.description}")
    print(f"   Version: {card.version}")
    print(f"   Provider: {card.provider.organization}")
    print(f"   Endpoint: {card.supported_interfaces[0].url}")
    print(f"   Protocol: {card.supported_interfaces[0].protocol_binding} "
          f"v{card.supported_interfaces[0].protocol_version}")

    print(f"\n🔧 Capabilities:")
    print(f"   Streaming: {card.capabilities.streaming}")
    print(f"   Push notifications: {card.capabilities.push_notifications}")

    print(f"\n📚 Skills ({len(card.skills)}):")
    for skill in card.skills:
        print(f"   - [{skill.id}] {skill.name}")
        print(f"     {skill.description}")
        print(f"     Tags: {', '.join(skill.tags)}")
        if skill.examples:
            print(f"     Examples: {skill.examples[0]}")

    print(f"\n📥 Input modes: {', '.join(card.default_input_modes)}")
    print(f"📤 Output modes: {', '.join(card.default_output_modes)}")

    # Show the raw JSON (what would be served at /.well-known/agent-card.json)
    print("\n" + "=" * 60)
    print("Raw Agent Card JSON (served at /.well-known/agent-card.json)")
    print("=" * 60)
    import json
    print(json.dumps(card.model_dump(by_alias=True, exclude_none=True), indent=2, ensure_ascii=False))

    print("\n✅ Key concepts learned:")
    print("   - Agent Card = self-describing manifest for discovery")
    print("   - Published at /.well-known/agent-card.json")
    print("   - Contains: identity, capabilities, skills, endpoints")
    print("   - Other agents fetch this first before sending tasks")


if __name__ == "__main__":
    asyncio.run(main())
