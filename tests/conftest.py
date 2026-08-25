"""Shared test fixtures."""
import pytest
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from ai_agent_a2a_memory.a2a import A2AServer
from ai_agent_a2a_memory.a2a.agents import ResearcherAgent, WriterAgent, ReviewerAgent
from ai_agent_a2a_memory.memory import EventStore, VectorMemory, MemoryManager, ContextEngine


@pytest.fixture
def event_store():
    store = EventStore(db_path=":memory:")
    yield store
    store.close()


@pytest.fixture
def vector_memory():
    return VectorMemory(dim=128)


@pytest.fixture
def memory_manager():
    mm = MemoryManager(db_path=":memory:", vector_dim=128,
                       compression_threshold=10, summary_interval=5)
    yield mm
    mm.close()


@pytest.fixture
def context_engine(memory_manager):
    return ContextEngine(memory_manager, system_prompt="You are a test assistant.")


@pytest.fixture
def researcher_agent():
    return ResearcherAgent(base_url="http://localhost:8003")


@pytest.fixture
def researcher_server(researcher_agent):
    return A2AServer(researcher_agent.get_agent_card(), researcher_agent.handle_task)


@pytest.fixture
def writer_agent():
    return WriterAgent(base_url="http://localhost:8004")


@pytest.fixture
def reviewer_agent():
    return ReviewerAgent(base_url="http://localhost:8005")
