"""A2A Client for communicating with remote A2A agents.

Supports:
- Fetching Agent Card from /.well-known/agent-card.json
- Sending messages via JSON-RPC (message/send)
- Querying task status (tasks/get)
- Canceling tasks (tasks/cancel)
- Listing tasks (tasks/list)
- Streaming via SSE (message/stream)
"""
from __future__ import annotations

import json
from typing import Any, AsyncIterator, Optional

import httpx

from .models import (
    AgentCard, JSONRPCRequest, Message, MessageRole, Task, TaskState,
    text_message,
)


class A2AClient:
    """Client for an A2A-compliant agent server."""

    def __init__(self, base_url: str, timeout: float = 60.0):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self._agent_card: Optional[AgentCard] = None

    async def __aenter__(self):
        self._client = httpx.AsyncClient(timeout=self.timeout)
        return self

    async def __aexit__(self, *args):
        await self._client.aclose()

    # ─── Agent Card ────────────────────────────────────────────────────────

    async def get_agent_card(self, force_refresh: bool = False) -> AgentCard:
        """Fetch and cache the Agent Card."""
        if self._agent_card and not force_refresh:
            return self._agent_card
        resp = await self._client.get(
            f"{self.base_url}/.well-known/agent-card.json"
        )
        resp.raise_for_status()
        self._agent_card = AgentCard(**resp.json())
        return self._agent_card

    # ─── JSON-RPC helper ───────────────────────────────────────────────────

    async def _rpc(self, method: str, params: dict[str, Any]) -> dict[str, Any]:
        req = JSONRPCRequest(id=1, method=method, params=params)
        resp = await self._client.post(
            self.base_url + "/",
            json=req.model_dump(exclude_none=True),
        )
        resp.raise_for_status()
        body = resp.json()
        if "error" in body:
            raise RuntimeError(f"A2A RPC error: {body['error']}")
        return body["result"]

    # ─── Message / Task operations ─────────────────────────────────────────

    async def send_message(
        self, text: str, context_id: Optional[str] = None
    ) -> Task:
        """Send a text message and get the completed task back."""
        message = text_message(MessageRole.USER, text)
        params: dict[str, Any] = {"message": message.model_dump(by_alias=True)}
        if context_id:
            params["contextId"] = context_id
        result = await self._rpc("message/send", params)
        return Task(**result)

    async def get_task(self, task_id: str) -> Task:
        result = await self._rpc("tasks/get", {"id": task_id})
        return Task(**result)

    async def cancel_task(self, task_id: str) -> Task:
        result = await self._rpc("tasks/cancel", {"id": task_id})
        return Task(**result)

    async def list_tasks(
        self, state: Optional[TaskState] = None,
        context_id: Optional[str] = None,
    ) -> list[Task]:
        params: dict[str, Any] = {}
        if state:
            params["status"] = state.value
        if context_id:
            params["contextId"] = context_id
        result = await self._rpc("tasks/list", params)
        return [Task(**t) for t in result["tasks"]]

    # ─── Streaming ──────────────────────────────────────────────────────────

    async def stream_message(
        self, text: str
    ) -> AsyncIterator[dict[str, Any]]:
        """Send a message and stream SSE events.

        Yields dicts with 'kind' field: 'task', 'status-update', 'artifact-update'.
        """
        message = text_message(MessageRole.USER, text)
        req = JSONRPCRequest(
            id=1, method="message/stream",
            params={"message": message.model_dump(by_alias=True)},
        )
        async with self._client.stream(
            "POST", f"{self.base_url}/message/stream",
            json=req.model_dump(exclude_none=True),
        ) as resp:
            resp.raise_for_status()
            async for line in resp.aiter_lines():
                if line.startswith("data: "):
                    data = json.loads(line[6:])
                    if "result" in data:
                        yield data["result"]
