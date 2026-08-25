"""Main application: A2A Protocol Server + Memory System API.

Combines:
- A2A-compliant agent server (Researcher Agent by default)
- Long-term memory REST API
- Health and documentation endpoints

Run:
    uvicorn ai_agent_a2a_memory.main:app --host 0.0.0.0 --port 8003
"""
from __future__ import annotations

import os

from fastapi import FastAPI

from .a2a import A2AServer
from .a2a.agents import ResearcherAgent
from .api.routes import router as memory_router, set_memory_manager
from .config import settings
from .memory import MemoryManager


def create_app() -> FastAPI:
    """Create and configure the FastAPI application."""
    # Ensure data directory exists
    os.makedirs(os.path.dirname(settings.memory_db_path) or ".", exist_ok=True)

    # Initialize memory manager
    memory_mgr = MemoryManager(
        db_path=settings.memory_db_path,
        vector_dim=settings.memory_vector_dim,
        compression_threshold=settings.memory_compression_threshold,
        summary_interval=settings.memory_summary_interval,
    )
    set_memory_manager(memory_mgr)

    # Initialize A2A agent
    agent = ResearcherAgent(base_url=settings.a2a_base_url)
    a2a_server = A2AServer(agent.get_agent_card(), agent.handle_task)

    # Build the app (A2AServer creates its own FastAPI app)
    app = a2a_server.app
    app.title = "A2A + Memory System"
    app.description = "Agent-to-Agent Protocol Server with Long-term Memory System"
    app.version = "0.1.0"

    # Mount memory routes
    app.include_router(memory_router)

    # Store references for testing
    app.state.memory_manager = memory_mgr
    app.state.a2a_agent = agent
    app.state.a2a_server = a2a_server

    return app


app = create_app()


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "ai_agent_a2a_memory.main:app",
        host=settings.a2a_server_host,
        port=settings.a2a_server_port,
        reload=True,
    )
