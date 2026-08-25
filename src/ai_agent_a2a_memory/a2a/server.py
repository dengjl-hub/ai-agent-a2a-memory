"""A2A Server implementation using FastAPI + JSON-RPC 2.0.

Exposes the standard A2A endpoints:
- GET /.well-known/agent-card.json  → Agent Card
- POST /                             → JSON-RPC endpoint (message/send, tasks/get, tasks/cancel, tasks/list)
- POST /message/stream               → SSE streaming endpoint
"""
from __future__ import annotations

import asyncio
import json
from typing import Any, Optional

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse

from .models import (
    AgentCard, Artifact, JSONRPCRequest, JSONRPCResponse, Message,
    MessageRole, Task, TaskArtifactUpdateEvent, TaskState,
    TaskStatusUpdateEvent, text_message,
)


class A2ATaskManager:
    """In-memory task manager for A2A server."""

    def __init__(self):
        self._tasks: dict[str, Task] = {}

    def create_task(self, message: Message, context_id: Optional[str] = None) -> Task:
        task = Task.create(message, context_id=context_id)
        self._tasks[task.id] = task
        return task

    def get_task(self, task_id: str) -> Optional[Task]:
        return self._tasks.get(task_id)

    def list_tasks(self, state: Optional[TaskState] = None,
                   context_id: Optional[str] = None) -> list[Task]:
        tasks = list(self._tasks.values())
        if state:
            tasks = [t for t in tasks if t.status.state == state]
        if context_id:
            tasks = [t for t in tasks if t.context_id == context_id]
        return tasks

    def cancel_task(self, task_id: str) -> Optional[Task]:
        task = self._tasks.get(task_id)
        if task and not task.status.state.is_terminal:
            task.transition(TaskState.CANCELED)
        return task


class A2AServer:
    """A2A-compliant server wrapping an agent handler.

    Usage:
        server = A2AServer(agent_card, handler)
        app = server.app
        uvicorn.run(app, port=8003)
    """

    def __init__(self, agent_card: AgentCard, handler):
        """
        Args:
            agent_card: The Agent Card to expose.
            handler: An async callable(task: Task) -> Task that processes tasks.
                     The handler should mutate the task (transition state, add artifacts/messages).
        """
        self.agent_card = agent_card
        self.handler = handler
        self.task_manager = A2ATaskManager()
        self.app = FastAPI(title=agent_card.name, version=agent_card.version)
        self._register_routes()

    def _register_routes(self):
        app = self.app

        @app.get("/.well-known/agent-card.json")
        async def get_agent_card():
            return self.agent_card.model_dump(by_alias=True, exclude_none=True)

        @app.get("/health")
        async def health():
            return {"status": "ok", "agent": self.agent_card.name}

        @app.post("/")
        async def jsonrpc_endpoint(request: Request):
            body = await request.json()
            req = JSONRPCRequest(**body)
            result = await self._dispatch(req)
            return JSONResponse(content=result.model_dump(exclude_none=True))

        @app.post("/message/stream")
        async def message_stream(request: Request):
            body = await request.json()
            req = JSONRPCRequest(**body)
            return StreamingResponse(
                self._stream_handler(req),
                media_type="text/event-stream",
            )

    async def _dispatch(self, req: JSONRPCRequest) -> JSONRPCResponse:
        try:
            if req.method == "message/send":
                result = await self._handle_message_send(req.params)
            elif req.method == "tasks/get":
                result = await self._handle_tasks_get(req.params)
            elif req.method == "tasks/cancel":
                result = await self._handle_tasks_cancel(req.params)
            elif req.method == "tasks/list":
                result = await self._handle_tasks_list(req.params)
            else:
                return JSONRPCResponse(
                    id=req.id,
                    error={"code": -32601, "message": f"Method not found: {req.method}"},
                )
            return JSONRPCResponse(id=req.id, result=result)
        except Exception as e:
            return JSONRPCResponse(
                id=req.id,
                error={"code": -32000, "message": str(e)},
            )

    async def _handle_message_send(self, params: dict[str, Any]) -> dict[str, Any]:
        msg_data = params["message"]
        msg_kwargs = {
            "role": MessageRole(msg_data["role"]),
            "parts": [_parse_part(p) for p in msg_data["parts"]],
        }
        if msg_data.get("messageId"):
            msg_kwargs["message_id"] = msg_data["messageId"]
        message = Message(**msg_kwargs)
        context_id = params.get("contextId")
        task = self.task_manager.create_task(message, context_id=context_id)

        # Process the task
        task.transition(TaskState.WORKING)
        task = await self.handler(task)

        return task.model_dump(by_alias=True, exclude_none=True)

    async def _handle_tasks_get(self, params: dict[str, Any]) -> dict[str, Any]:
        task_id = params["id"]
        task = self.task_manager.get_task(task_id)
        if not task:
            raise ValueError(f"Task not found: {task_id}")
        return task.model_dump(by_alias=True, exclude_none=True)

    async def _handle_tasks_cancel(self, params: dict[str, Any]) -> dict[str, Any]:
        task_id = params["id"]
        task = self.task_manager.cancel_task(task_id)
        if not task:
            raise ValueError(f"Task not found: {task_id}")
        return task.model_dump(by_alias=True, exclude_none=True)

    async def _handle_tasks_list(self, params: dict[str, Any]) -> dict[str, Any]:
        state = params.get("status")
        context_id = params.get("contextId")
        tasks = self.task_manager.list_tasks(
            state=TaskState(state) if state else None,
            context_id=context_id,
        )
        return {
            "tasks": [t.model_dump(by_alias=True, exclude_none=True) for t in tasks],
            "total": len(tasks),
        }

    async def _stream_handler(self, req: JSONRPCRequest):
        """SSE streaming: emit task creation, working, artifact chunks, completion."""
        msg_data = req.params["message"]
        msg_kwargs = {
            "role": MessageRole(msg_data["role"]),
            "parts": [_parse_part(p) for p in msg_data["parts"]],
        }
        if msg_data.get("messageId"):
            msg_kwargs["message_id"] = msg_data["messageId"]
        message = Message(**msg_kwargs)
        task = self.task_manager.create_task(message)

        def sse_event(data: dict) -> str:
            return f"data: {json.dumps(data, ensure_ascii=False)}\n\n"

        # Event 1: task submitted
        yield sse_event({
            "jsonrpc": "2.0", "id": req.id,
            "result": {**task.model_dump(by_alias=True, exclude_none=True), "kind": "task"},
        })

        # Event 2: working
        task.transition(TaskState.WORKING)
        yield sse_event({
            "jsonrpc": "2.0", "id": req.id,
            "result": TaskStatusUpdateEvent(
                task_id=task.id, context_id=task.context_id, status=task.status,
            ).model_dump(by_alias=True, exclude_none=True),
        })

        # Process handler (may yield intermediate artifacts)
        task = await self.handler(task)

        # Event 3: completed
        yield sse_event({
            "jsonrpc": "2.0", "id": req.id,
            "result": TaskStatusUpdateEvent(
                task_id=task.id, context_id=task.context_id,
                status=task.status, final=True,
            ).model_dump(by_alias=True, exclude_none=True),
        })


def _parse_part(data: dict[str, Any]):
    from .models import make_part
    return make_part(data)
