import asyncio
from contextlib import asynccontextmanager
import json
from uuid import uuid4

import pytest

pytest.importorskip("fastapi")
from anyio import Event
from httpx import ASGITransport, AsyncClient

from agentlab.providers.base import ToolCall
from agentlab_server.app import create_app
from agentlab_server.chat import repository as repo
from agentlab_server.chat.models import Message
from agentlab_server.config import ServerConfig
from agentlab_server.event_hub import EventHub
from agentlab_server.events import TurnStream
from agentlab_server.execution import platform_path
from tests.conftest import FakeProvider, FakeTurn
from tests.server.test_execution import HangingProvider, write_provider

SEND = "/api/bots/agentlab/messages"
STOP = "/api/bots/agentlab/interrupt"


class Transport(ASGITransport):
    async def handle_async_request(self, request):
        async def serve(scope, receive, send):
            scope["state"] = self.state.copy()
            await self.app(scope, receive, send)
        return await ASGITransport(app=serve).handle_async_request(request)


@asynccontextmanager
async def client_for(root, provider, *, timeout=3):
    app = create_app(ServerConfig(workspace=root, decision_timeout=timeout), provider=provider)
    async with app.router.lifespan_context(app) as state:
        transport = Transport(app=app)
        transport.state = state
        async with AsyncClient(transport=transport, base_url="http://127.0.0.1:5188") as client:
            assert (await client.get("/api/bots")).status_code == 401
            assert (await client.post("/api/session", json={})).status_code == 403
            client.headers["X-AgentLab"] = "1"
            assert (await client.post("/api/session", json={})).status_code == 200
            yield client, state["chat"]


def body(chat, text="hello", **extra):
    return dict(threadId=chat.thread_id, sendId=str(uuid4()), text=text, **extra)


async def snapshot(client):
    return (await client.get("/api/bots")).json()["bots"][0]


async def decision(client):
    async with asyncio.timeout(3):
        while True:
            turn = (await snapshot(client))["activeTurn"]
            if turn and turn["pendingDecision"]:
                return turn["pendingDecision"]
            await asyncio.sleep(.01)


async def done(chat):
    await asyncio.wait_for(asyncio.shield(chat.flow.task), 5)


async def test_local_only_lazy_session_and_input_boundaries(tmp_path):
    async with client_for(tmp_path, FakeProvider([])) as (c, chat):
        assert platform_path(tmp_path).is_file()
        assert not (tmp_path / "home/.agentlab/hosted").exists()
        assert not (await snapshot(c))["busy"]
        with pytest.raises(RuntimeError, match="独占"):
            async with client_for(tmp_path, FakeProvider([])):
                pytest.fail()
        for headers in ({"Origin": "https://other.example"}, {"Host": "evil.localhost"}, {"Sec-Fetch-Site": "same-site"}):
            assert (await c.post(SEND, json=body(chat), headers=headers)).status_code == 403
        assert (await c.post(SEND, json=body(chat, " "))).status_code == 422
        assert (await c.post(SEND, json={**body(chat), "threadId": "other"})).status_code == 404
        for key in ("cwd", "permissionMode", "modelText", "sessionId", "replyToId", "turnId"):
            assert (await c.post(SEND, json=body(chat, **{key: "spoof"}))).status_code == 422
        assert (await c.post("/api/bots/unknown/messages", json=body(chat))).status_code == 404
        assert not chat.session


async def test_idempotency_reply_pagination_session_resume(tmp_path):
    provider = FakeProvider([FakeTurn(content="第一条"), FakeTurn(content="第二条")])
    async with client_for(tmp_path, provider) as (c, chat):
        first = body(chat)
        a, b = await asyncio.gather(c.post(SEND, json=first), c.post(SEND, json=first))
        assert a.status_code == 202 and a.json() == b.json()
        await done(chat)
        assert len(provider.requests) == 1
        conflict = await c.post(SEND, json={**first, "text": "different"})
        assert conflict.status_code == 409 and conflict.json()["error"]["code"] == "send_id_conflict"
        history = (await snapshot(c))["messages"]
        assert [m["text"] for m in history] == ["hello", "第一条"]
        assert history[1]["status"] == "completed"
        sid = chat.sid
    async with client_for(tmp_path, provider) as (c, chat):
        assert (await c.post(SEND, json=first)).json() == a.json()
        assert not chat.session
        send = body(chat, "再次提问", replyToId=history[-1]["id"])
        assert (await c.post(SEND, json=send)).status_code == 202
        await done(chat)
        assert chat.sid == sid and len(provider.requests) == 2
        prompt = [m["content"] for m in provider.requests[-1]["messages"] if m["role"] == "user"]
        assert prompt[0] == "hello" and "第一条" in prompt[-1] and prompt[-1].endswith("再次提问")
        page = (await c.get("/api/bots?messages=2")).json()["bots"][0]
        assert page["hasMore"] and page["messages"][0]["text"] == "再次提问"
        older = await c.get(f"/api/threads/{chat.thread_id}/messages?before={page['nextBefore']}")
        assert older.json() == dict(messages=history, hasMore=False, nextBefore=None)
        assert sid not in older.text and str(tmp_path) not in older.text


async def test_cancel_and_retry_are_scoped_to_turn(tmp_path):
    provider = HangingProvider()
    async with client_for(tmp_path, provider) as (c, chat):
        send = body(chat)
        accepted = await c.post(SEND, json=send)
        await asyncio.wait_for(provider.started.wait(), 2)
        assert (await c.post(SEND, json=send)).json() == accepted.json()
        assert (await c.post(SEND, json=body(chat))).json()["error"]["code"] == "thread_busy"
        stop = dict(threadId=chat.thread_id, turnId=accepted.json()["turnId"])
        assert (await c.post(STOP, json={**stop, "turnId": "other"})).json()["stopped"] is False
        assert (await c.post(STOP, json=stop)).json()["stopped"]
        assert (await snapshot(c))["messages"][-1]["status"] == "cancelled"
        assert (await c.post(SEND, json=body(chat))).status_code == 202
        assert not (await c.post(STOP, json=stop)).json()["stopped"]
        await done(chat)
        assert (await snapshot(c))["messages"][-1]["text"] == "next"


@pytest.mark.parametrize("action", ["approve", "deny", "timeout", "cancel"])
async def test_real_tool_decision_and_expiry(tmp_path, action):
    target = tmp_path / ".agentlab/settings.json"
    target.parent.mkdir()
    timeout = .25 if action == "timeout" else 3
    async with client_for(tmp_path, write_provider(target), timeout=timeout) as (c, chat):
        assert (await c.post(SEND, json=body(chat))).status_code == 202
        msg = await decision(c)
        root = f"/api/threads/{chat.thread_id}"
        url = root + "/requests/" + msg["requestId"]
        detail = (await c.get(url)).json()
        assert detail["reviewable"] and detail["preview"] == "{}" and detail["target"].startswith("./")
        assert "settings.json" not in (await c.get("/api/bots")).text
        reply = dict(turnId=msg["turnId"], requestId=msg["requestId"], action="approve")
        assert (await c.post(root + "/respond", json={**reply, "turnId": "old"})).status_code == 409
        if action == "cancel":
            await c.post(STOP, json=dict(threadId=chat.thread_id, turnId=msg["turnId"]))
        elif action != "timeout":
            assert (await c.post(root + "/respond", json={**reply, "action": action})).status_code == 200
        await done(chat)
        assert (await c.get(url)).status_code == 409
        assert (await c.post(root + "/respond", json=reply)).status_code == 409
        rows = (await snapshot(c))["messages"]
        assert [m["status"] for m in rows if m["kind"] == "approval"] == [
            dict(approve="approved", deny="denied", timeout="timed_out", cancel="cancelled")[action]]
        assert len([m for m in rows if m["kind"] == "activity"]) == 1
        assert target.exists() == (action == "approve")


async def test_hosted_web_tools_skip_approval_and_keep_results_private_across_resume(tmp_path, deepseek_web):
    url = "https://review.example/page"
    deepseek_web.enqueue(results=[{"url": url, "title": "Test", "snippet": "private snippet"}])
    deepseek_web.enqueue(title="Test", content="private page content")
    provider = FakeProvider([
        FakeTurn(tool_calls=[ToolCall("search", "web_search", {"query": "public article"})]),
        FakeTurn(tool_calls=[ToolCall("fetch", "web_fetch", {"url": url})]),
        FakeTurn(content="已读取"), FakeTurn(content="第二轮"), FakeTurn(content="已恢复"),
    ])
    async with client_for(tmp_path, provider) as (c, chat):
        assert (await c.post(SEND, json=body(chat))).status_code == 202
        await done(chat)
        assert [r.url.path for r in deepseek_web.requests] == ["/v1/tools/search", "/v1/tools/fetch"]
        visible = await snapshot(c)
        assert visible["messages"][-1]["text"] == "已读取"
        assert all(m["kind"] != "approval" for m in visible["messages"])
        for private in ("private snippet", "private page content", "test-web-key"):
            assert private not in json.dumps(visible)
        tools = {schema["function"]["name"] for schema in provider.requests[0]["tools"]}
        assert {"web_search", "web_fetch"} <= tools
        assert not any(name.startswith("mcp_") for name in tools)
        assert (await c.post(SEND, json=body(chat, "继续"))).status_code == 202
        await done(chat)
        assert (await snapshot(c))["messages"][-1]["text"] == "第二轮"
        sid = chat.sid
    async with client_for(tmp_path, provider) as (c, chat):
        assert (await c.post(SEND, json=body(chat, "恢复"))).status_code == 202
        await done(chat)
        assert chat.sid == sid
        assert (await snapshot(c))["messages"][-1]["text"] == "已恢复"


async def test_question_and_overflow(tmp_path, monkeypatch):
    question = {"questions": [{"question": "选项", "options": [{"label": "A"}, {"label": "B"}], "multiSelect": True}]}
    provider = FakeProvider([FakeTurn(tool_calls=[ToolCall("q", "AskUserQuestion", question)]), FakeTurn(content="ok")])
    monkeypatch.setattr("agentlab_server.turns.TurnStream", lambda *args: TurnStream(*args, capacity=1))
    async with client_for(tmp_path, provider) as (c, chat):
        await c.post(SEND, json=body(chat))
        msg = await decision(c)
        url = f"/api/threads/{chat.thread_id}/respond"
        reply = dict(turnId=msg["turnId"], requestId=msg["requestId"], action="answer")
        assert (await c.post(url, json=dict(reply, answers=[["C"]]))).status_code == 422
        assert (await c.post(url, json=dict(reply, answers=[["A", "B"]]))).status_code == 200
        await done(chat)
        assert (await snapshot(c))["messages"][-1]["text"] == "ok"


async def test_crash_window_and_unstarted_turn_never_reexecute(tmp_path, monkeypatch):
    provider = FakeProvider([FakeTurn(content="authoritative")])
    async with client_for(tmp_path, provider) as (c, chat):
        with monkeypatch.context() as patch:
            def fail(*_):
                raise OSError("lost commit")
            patch.setattr(repo, "finish", fail)
            await c.post(SEND, json=body(chat))
            await done(chat)
            assert chat.flow.unavailable
    async with client_for(tmp_path, provider) as (c, chat):
        assert [m["text"] for m in (await snapshot(c))["messages"]] == ["hello", "authoritative"]
        msg = Message(id="orphan", turn_id="never-started", at=repo.now(), role="user", text="interrupted")
        await chat.db.run(repo.accept, chat.thread_id, chat.sid, msg, "x")
    async with client_for(tmp_path, provider) as (c, chat):
        assert (await snapshot(c))["messages"][-1]["status"] == "interrupted"
        assert len(provider.requests) == 1


async def test_replay_fanout_slow_reader_and_restart():
    hub = EventHub("one", capacity=2)
    shutdown = Event()
    first, second = hub.frames("", shutdown), hub.frames("", shutdown)
    assert await anext(first) == await anext(second)
    waiting = asyncio.create_task(anext(first))
    await asyncio.sleep(.01)
    hub.publish("turn", status="running")
    assert (await waiting)["id"] == "one:1"
    hub.publish("turn", status="running")
    hub.publish("turn", status="completed")
    with pytest.raises(StopAsyncIteration):
        await anext(second)
    for since in ["one:0", "one:4", "other:2", "bad"]:
        assert not json.loads((await anext(hub.frames(since, shutdown)))["data"])["resumed"]
    resumed = hub.frames("one:1", shutdown)
    assert json.loads((await anext(resumed))["data"])["resumed"]
    assert await anext(first) == await anext(resumed)
    assert (await anext(resumed))["id"] == "one:3"
    shutdown.set()
    with pytest.raises(StopAsyncIteration):
        await anext(resumed)


async def test_no_provider_does_not_accept_or_fabricate_answer(tmp_path, monkeypatch):
    from agentlab.providers.connections import CredentialResolution
    monkeypatch.setattr("agentlab.runtime.engine.resolve_api_key", lambda *a, **kw: CredentialResolution(None, "missing"))
    async with client_for(tmp_path, None) as (c, chat):
        response = await c.post(SEND, json=body(chat))
        assert response.status_code == 503 and response.json()["error"]["code"] == "provider_not_configured"
        assert not (await snapshot(c))["messages"]


async def test_shielded_acceptance_and_shutdown_drain(tmp_path, monkeypatch):
    provider = HangingProvider()
    async with client_for(tmp_path, provider) as (c, chat):
        ready, release = asyncio.Event(), asyncio.Event()
        original = chat.db.run

        async def slow(fn, *args):
            if fn == repo.accept:
                ready.set()
                await release.wait()
            return await original(fn, *args)

        monkeypatch.setattr(chat.db, "run", slow)
        request = body(chat)
        sending = asyncio.create_task(c.post(SEND, json=request))
        await asyncio.wait_for(ready.wait(), 2)
        sending.cancel()
        with pytest.raises(asyncio.CancelledError):
            await sending
        release.set()
        await asyncio.wait_for(provider.started.wait(), 2)
        assert (await c.post(SEND, json=request)).status_code == 202
    async with client_for(tmp_path, FakeProvider([])) as (c, chat):
        assert [m["kind"] for m in (await snapshot(c))["messages"]] == ["text", "notice"]
        assert (await snapshot(c))["messages"][-1]["status"] == "cancelled"


@pytest.mark.parametrize("failure", ["deleted", "locked"])
async def test_history_available_when_bound_session_cannot_open(tmp_path, failure):
    from agentlab.storage.paths import StoragePaths
    from agentlab.session.session import SessionRuntime
    async with client_for(tmp_path, FakeProvider([])) as (c, chat):
        await c.post(SEND, json=body(chat))
        await done(chat)
        sid = chat.sid
    if failure == "deleted":
        (StoragePaths(tmp_path, hosted=True).project_root / f"{sid}.jsonl").unlink()
    else:
        owner = SessionRuntime(tmp_path, sid, hosted=True)
    try:
        async with client_for(tmp_path, FakeProvider([])) as (c, chat):
            assert len((await snapshot(c))["messages"]) == 2
            result = await c.post(SEND, json=body(chat))
            assert result.status_code == 409
            assert result.json()["error"]["code"] == (
                "session_locked" if failure == "locked" else "session_recovery_required"
            )
            assert chat.sid == sid and not chat.session
    finally:
        if failure == "locked":
            owner.close()


async def test_projection_excludes_private_fields_and_incomplete_model_output(tmp_path):
    from agentlab.providers.base import ProviderEvent

    sample = "sk-" + "synthetic" * 4

    class Stream(FakeProvider):
        async def stream(self, *args, **kwargs):
            yield ProviderEvent("content_delta", content="测试 " + sample[:10])
            await asyncio.sleep(.03)
            yield ProviderEvent("content_delta", content=sample[10:] + " 结束")
            await asyncio.sleep(.03)
            yield ProviderEvent("message_done", content="测试 " + sample + " 结束", thinking="internal-only")

    async with client_for(tmp_path, Stream([])) as (c, chat):
        cursor = chat.hub.cursor
        feed = chat.hub.frames(cursor, Event())
        await anext(feed)
        response = await c.post(SEND, json=body(chat, sample))
        await done(chat)
        frames = []
        while True:
            frame = await asyncio.wait_for(anext(feed), 1)
            frames.append(json.loads(frame["data"]))
            if frame["id"] == chat.hub.cursor:
                break
        answer = (await snapshot(c))["messages"][-1]
        assert answer["status"] == "completed" and answer["text"] == "测试 [已隐藏] 结束"
        assert frames[-1]["activeTurn"] is None
        text = json.dumps(frames) + response.text + (await c.get("/api/bots")).text
        for private in [sample[:10], "internal-only", chat.sid, str(tmp_path), "run_id", "arguments"]:
            assert private not in text
        assert frames[-4]["event"]["type"] == "item.completed"
        assert frames[-4]["event"]["itemId"] == frames[-3]["message"]["itemId"] == answer["itemId"]


async def test_unreviewable_operation_is_denied_even_with_direct_post(tmp_path):
    target = tmp_path / ".agentlab/settings.json"
    target.parent.mkdir()
    provider = FakeProvider([
        FakeTurn(tool_calls=[ToolCall("w", "Write", {"file_path": str(target), "content": "x" * 65000})]),
        FakeTurn(content="done"),
    ])
    async with client_for(tmp_path, provider) as (c, chat):
        await c.post(SEND, json=body(chat))
        msg = await decision(c)
        url = f"/api/threads/{chat.thread_id}"
        detail = (await c.get(url + "/requests/" + msg["requestId"])).json()
        assert not detail["reviewable"] and "xxxx" not in detail["preview"]
        request = dict(turnId=msg["turnId"], requestId=msg["requestId"])
        assert (await c.post(url + "/respond", json=dict(request, action="approve"))).status_code == 422
        assert (await c.post(url + "/respond", json=dict(request, action="deny"))).status_code == 200
        await done(chat)
        assert not target.exists()


async def test_failed_stream_keeps_only_notice_and_next_turn_is_usable(tmp_path):
    provider = FakeProvider([FakeTurn(content="not a final result"), FakeTurn(content="ok")], fail_after_delta=True)
    async with client_for(tmp_path, provider) as (c, chat):
        await c.post(SEND, json=body(chat))
        await done(chat)
        rows = (await snapshot(c))["messages"]
        assert rows[-1]["kind"] == "notice" and rows[-1]["status"] == "failed"
        assert "stream failed" not in str(rows) and "not a final" not in str(rows)
        provider.fail_after_delta = False
        await c.post(SEND, json=body(chat))
        await done(chat)
        assert (await snapshot(c))["messages"][-1]["text"] == "ok"
