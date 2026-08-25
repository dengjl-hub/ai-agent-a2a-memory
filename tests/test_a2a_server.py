"""Tests for A2A Server."""
import pytest
from fastapi.testclient import TestClient
from ai_agent_a2a_memory.a2a import A2AServer, TaskState
from ai_agent_a2a_memory.a2a.agents import ResearcherAgent


@pytest.fixture
def client(researcher_server):
    return TestClient(researcher_server.app)


class TestAgentCardEndpoint:
    def test_get_agent_card(self, client):
        resp = client.get("/.well-known/agent-card.json")
        assert resp.status_code == 200
        data = resp.json()
        assert data["name"] == "Researcher Agent"
        assert "supportedInterfaces" in data
        assert "skills" in data

    def test_health_endpoint(self, client):
        resp = client.get("/health")
        assert resp.status_code == 200
        assert resp.json()["status"] == "ok"


class TestMessageSend:
    def test_send_message(self, client):
        resp = client.post("/", json={
            "jsonrpc": "2.0", "id": 1,
            "method": "message/send",
            "params": {"message": {
                "role": "user",
                "parts": [{"type": "text", "text": "Research LangGraph"}],
            }},
        })
        assert resp.status_code == 200
        result = resp.json()["result"]
        assert result["status"]["state"] == "completed"
        assert len(result["artifacts"]) >= 1
        assert result["artifacts"][0]["name"] == "research-report.md"

    def test_send_message_creates_task(self, client):
        resp = client.post("/", json={
            "jsonrpc": "2.0", "id": 1,
            "method": "message/send",
            "params": {"message": {
                "role": "user",
                "parts": [{"type": "text", "text": "test"}],
            }},
        })
        result = resp.json()["result"]
        assert "id" in result
        assert "contextId" in result
        assert len(result["history"]) >= 2  # user + agent


class TestTasksGet:
    def test_get_task(self, client):
        # First create a task
        send_resp = client.post("/", json={
            "jsonrpc": "2.0", "id": 1,
            "method": "message/send",
            "params": {"message": {
                "role": "user", "parts": [{"type": "text", "text": "test"}],
            }},
        })
        task_id = send_resp.json()["result"]["id"]

        # Then get it
        resp = client.post("/", json={
            "jsonrpc": "2.0", "id": 2,
            "method": "tasks/get",
            "params": {"id": task_id},
        })
        assert resp.status_code == 200
        assert resp.json()["result"]["id"] == task_id

    def test_get_nonexistent_task(self, client):
        resp = client.post("/", json={
            "jsonrpc": "2.0", "id": 1,
            "method": "tasks/get",
            "params": {"id": "nonexistent"},
        })
        # Should return error
        body = resp.json()
        assert "error" in body or body.get("result", {}).get("status", {}).get("state") == "unknown"


class TestTasksList:
    def test_list_tasks(self, client):
        # Create a couple tasks
        for i in range(2):
            client.post("/", json={
                "jsonrpc": "2.0", "id": i,
                "method": "message/send",
                "params": {"message": {
                    "role": "user", "parts": [{"type": "text", "text": f"test {i}"}],
                }},
            })

        resp = client.post("/", json={
            "jsonrpc": "2.0", "id": 99,
            "method": "tasks/list",
            "params": {},
        })
        result = resp.json()["result"]
        assert result["total"] >= 2
        assert len(result["tasks"]) >= 2


class TestTasksCancel:
    def test_cancel_completed_task(self, client):
        send_resp = client.post("/", json={
            "jsonrpc": "2.0", "id": 1,
            "method": "message/send",
            "params": {"message": {
                "role": "user", "parts": [{"type": "text", "text": "test"}],
            }},
        })
        task_id = send_resp.json()["result"]["id"]

        resp = client.post("/", json={
            "jsonrpc": "2.0", "id": 2,
            "method": "tasks/cancel",
            "params": {"id": task_id},
        })
        # Task already completed, cancel should not change state
        result = resp.json()["result"]
        assert result["status"]["state"] == "completed"


class TestStreaming:
    def test_stream_message(self, client):
        with client.stream("POST", "/message/stream", json={
            "jsonrpc": "2.0", "id": 1,
            "method": "message/stream",
            "params": {"message": {
                "role": "user", "parts": [{"type": "text", "text": "Research A2A"}],
            }},
        }) as response:
            assert response.status_code == 200
            events = []
            for line in response.iter_lines():
                if line.startswith("data: "):
                    import json
                    events.append(json.loads(line[6:]))
            assert len(events) >= 2  # at least task + status update
            kinds = [e.get("result", {}).get("kind") for e in events]
            assert "task" in kinds
            assert "status-update" in kinds


class TestJSONRPCErrors:
    def test_unknown_method(self, client):
        resp = client.post("/", json={
            "jsonrpc": "2.0", "id": 1,
            "method": "unknown/method",
            "params": {},
        })
        body = resp.json()
        assert "error" in body
        assert body["error"]["code"] == -32601
