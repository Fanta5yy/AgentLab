import asyncio
import json

import pytest

pytest.importorskip("fastapi", reason="install the server extra to exercise the Web API")
from fastapi.testclient import TestClient

from agentlab_server.app import create_app
from agentlab_server.config import ServerConfig


def test_snapshot_is_empty_and_scoped_to_one_server_lifetime(tmp_path):
    app = create_app()
    with TestClient(app) as client:
        health = client.get("/api/health").json()
        assert health["status"] == "ok"
        assert client.get("/api/bots").json() == {"serverId": health["serverId"], "bots": [], "groups": []}
        assert set(client.get("/openapi.json").json()["paths"]) == {"/api/bots", "/api/events", "/api/health"}
    with TestClient(app) as client:
        assert client.get("/api/health").json()["serverId"] != health["serverId"]
    assert not (tmp_path / "home" / ".agentlab").exists()


def test_http_errors_preserve_status_and_allow_header():
    with TestClient(create_app()) as client:
        for response, status in [(client.get("/api/missing"), 404), (client.post("/api/bots"), 405)]:
            assert response.status_code == status
            assert response.json()["error"]["code"] == f"http_{status}"
        assert response.headers["allow"] == "GET"


@pytest.mark.parametrize("shutdown", [False, True], ids=["disconnect", "server_shutdown"])
async def test_sse_handshake_and_close(monkeypatch, shutdown):
    from sse_starlette.sse import AppStatus

    monkeypatch.setattr(AppStatus, "should_exit", shutdown)
    app = create_app()
    async with app.router.lifespan_context(app) as state:
        # ASGITransport 会缓存整条流。在 ASGI 层分别模拟客户端断开与服务端退出。
        scope = dict(type="http", method="GET", path="/api/events", query_string=b"", headers=[],
                     http_version="1.1", scheme="http", state=state, asgi={"version": "3.0"})
        received = asyncio.Event()
        messages = []

        async def receive():
            await received.wait()
            return {"type": "http.disconnect"}

        async def send(message):
            messages.append(message)
            if message.get("body") and not shutdown:
                received.set()

        await asyncio.wait_for(app(scope, receive, send), timeout=3)
        if shutdown:
            assert messages[-1] == {"type": "http.response.body", "body": b"", "more_body": False}
        assert messages[0]["status"] == 200
        assert dict(messages[0]["headers"])[b"content-type"].startswith(b"text/event-stream")
        assert json.loads(messages[1]["body"].decode().removeprefix("data: ")) == {
            "kind": "hello", "serverId": state["server_id"]
        }


@pytest.mark.parametrize("value", ["-1", "0", "65536", "", "abc"])
def test_invalid_port(monkeypatch, value):
    monkeypatch.setenv("AGENTLAB_SERVER_PORT", value)
    with pytest.raises(ValueError, match="AGENTLAB_SERVER_PORT"):
        ServerConfig.from_env()


async def test_lifespan_closes_hosted_session_without_web_routes(tmp_path):
    from agentlab_server.execution import ExecutionConfig
    from agentlab_server.turns import TurnRequest, TurnStatus
    from tests.server.test_execution import HangingProvider

    provider = HangingProvider()
    app = create_app()
    async with app.router.lifespan_context(app) as state:
        context = state["execution"].open_session(ExecutionConfig(tmp_path), provider=provider)
        session = await context.__aenter__()
        handle = await session.start_turn(TurnRequest("stop on shutdown"))
        await asyncio.wait_for(provider.started.wait(), 3)
    try:
        assert (await handle.wait()).status == TurnStatus.CANCELLED
        with pytest.raises(RuntimeError, match="closed"):
            await session.start_turn(TurnRequest("late"))
    finally:
        await context.__aexit__(None, None, None)
