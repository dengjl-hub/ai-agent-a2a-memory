"""API routes for memory system endpoints."""
from __future__ import annotations

from typing import Any, Optional

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from ..memory import MemoryManager


router = APIRouter(prefix="/memory", tags=["memory"])

# Global memory manager instance (initialized in main.py)
memory_manager: Optional[MemoryManager] = None


def set_memory_manager(mm: MemoryManager):
    global memory_manager
    memory_manager = mm


# ─── Request Models ────────────────────────────────────────────────────────

class RecordMessageRequest(BaseModel):
    session_id: str
    text: str
    metadata: dict[str, Any] = {}


class MemoryNoteRequest(BaseModel):
    session_id: str
    note: str
    metadata: dict[str, Any] = {}


class SearchRequest(BaseModel):
    session_id: str
    query: str
    top_k: int = 5
    threshold: float = 0.1


class ContextRequest(BaseModel):
    session_id: str
    query: str
    max_events: int = 8
    max_semantic: int = 3


# ─── Routes ─────────────────────────────────────────────────────────────────

@router.post("/user-message")
async def record_user_message(req: RecordMessageRequest):
    if not memory_manager:
        raise HTTPException(500, "Memory manager not initialized")
    event = memory_manager.record_user_message(req.session_id, req.text, req.metadata)
    memory_manager.auto_compress(req.session_id)
    return event.to_dict()


@router.post("/agent-message")
async def record_agent_message(req: RecordMessageRequest):
    if not memory_manager:
        raise HTTPException(500, "Memory manager not initialized")
    event = memory_manager.record_agent_message(req.session_id, req.text, req.metadata)
    return event.to_dict()


@router.post("/note")
async def add_memory_note(req: MemoryNoteRequest):
    if not memory_manager:
        raise HTTPException(500, "Memory manager not initialized")
    event = memory_manager.add_memory_note(req.session_id, req.note, req.metadata)
    return event.to_dict()


@router.get("/events/{session_id}")
async def get_events(session_id: str, limit: int = 20, event_type: Optional[str] = None):
    if not memory_manager:
        raise HTTPException(500, "Memory manager not initialized")
    from ..memory.event_store import EventType
    et = EventType(event_type) if event_type else None
    events = memory_manager.event_store.get_session_events(
        session_id, event_types=[et] if et else None, limit=limit,
    )
    return {"events": [e.to_dict() for e in events], "count": len(events)}


@router.post("/search")
async def search_memory(req: SearchRequest):
    if not memory_manager:
        raise HTTPException(500, "Memory manager not initialized")
    results = memory_manager.search_semantic(
        req.session_id, req.query, top_k=req.top_k, threshold=req.threshold,
    )
    return {"results": results, "count": len(results)}


@router.post("/context")
async def build_context(req: ContextRequest):
    if not memory_manager:
        raise HTTPException(500, "Memory manager not initialized")
    context = memory_manager.build_context(
        req.session_id, req.query,
        max_events=req.max_events, max_semantic=req.max_semantic,
    )
    return context


@router.post("/compress/{session_id}")
async def compress_session(session_id: str):
    if not memory_manager:
        raise HTTPException(500, "Memory manager not initialized")
    result = memory_manager.compress(session_id)
    if not result:
        return {"compressed": False, "reason": "Not enough events to compress"}
    return {"compressed": True, "summary": result.to_dict()}


@router.get("/stats/{session_id}")
async def get_stats(session_id: str):
    if not memory_manager:
        raise HTTPException(500, "Memory manager not initialized")
    return memory_manager.get_session_stats(session_id)


@router.get("/sessions")
async def list_sessions():
    if not memory_manager:
        raise HTTPException(500, "Memory manager not initialized")
    return {"sessions": memory_manager.event_store.list_sessions()}
