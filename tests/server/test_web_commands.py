"""Web 命令覆盖、模型隔离、旧线程和恢复权限。"""

import asyncio
import json
from types import SimpleNamespace

import pytest

pytest.importorskip("fastapi")

from agentlab.providers.base import ToolCall
from agentlab.tui.commands import SlashCommandRegistry
from agentlab.tui.handlers.registry import register_commands
from agentlab_server.chat.commands import ALIASES, BUILTINS, PLANNED, RESTRICTED
from tests.conftest import FakeProvider, FakeTurn
from tests.server.test_chat import SEND, STOP, body, client_for, done, snapshot
from tests.server.test_execution import HangingProvider


def url(chat):
    return f"/api/threads/{chat.thread_id}/commands"


async def command(client, chat, text, expected=200, **kwargs):
    response = await client.post(url(chat), json={"text": text, **kwargs})
    assert response.status_code == expected, (text, response.text)
    return response.json()


async def send(client, chat, text):
    response = await client.post(SEND, json=body(chat, text))
    assert response.status_code == 202, response.text
    await done(chat)
    return (await snapshot(client))["messages"][-1]


def test_every_terminal_command_is_accounted_for():
    registry = SlashCommandRegistry()
    register_commands(SimpleNamespace(commands=registry))
    for spec in registry.all():
        if spec.implemented:
            assert spec.name in BUILTINS or spec.name in RESTRICTED
        else:
            assert spec.name in PLANNED or spec.name in BUILTINS
        for alias in spec.aliases:
            assert ALIASES[alias] == spec.name


async def test_menu_and_local_commands_do_not_call_provider_or_publish(tmp_path):
    provider = FakeProvider([])
    (tmp_path / "AGENTS.md").write_text("example api_key=not-a-real-value")
    async with client_for(tmp_path, provider) as (c, chat):
        menu = (await c.get(url(chat))).json()["commands"]
        assert {i["name"] for i in menu} == BUILTINS.keys()
        assert not chat.session
        cursor = chat.hub.cursor
        for name in ("help", "status", "config", "settings", "doctor", "providers", "context", "model", "effort",
                     "sandbox", "permissions", "allowed-tools", "tasks", "agents", "bashes", "mcp", "diff",
                     "compact show", "compact list", "skills reload", "plan show", "undo", "rewind", "cost",
                     "recovery", "memory", "resume"):
            result = await command(c, chat, "/" + name)
            assert result["text"] and str(tmp_path) not in result["text"] and "not-a-real" not in result["text"]
        assert chat.hub.cursor == cursor and not (await snapshot(c))["messages"]
        for name in ("goal do", "parallel research", "subtask task", "unknown", "permissions auto",
                     "providers secret", "model https://spoof", "effort invalid", "agents run", "memory ../bad"):
            await command(c, chat, "/" + name, 422)
        for text in ("/", "/status", "/clear", "/missing", "/goal clear", "  /providers", "/compact list"):
            assert (await c.post(SEND, json=body(chat, text))).status_code == 422
        await command(c, chat, "/status", 422, sessionId="bad")
        assert not provider.requests
        await send(c, chat, "//help")
        assert provider.requests[0]["messages"][-1]["content"] == "/help"


async def test_new_resume_rename_and_session_model_are_isolated(tmp_path):
    provider = FakeProvider([])
    async with client_for(tmp_path, provider) as (c, chat):
        original = chat.thread_id
        await command(c, chat, "/rename 水果")
        assert "deepseek-v4-flash" in (await command(c, chat, "/model"))["choices"]
        await command(c, chat, "/model deepseek-v4-flash")
        assert "auto" in (await command(c, chat, "/effort"))["choices"]
        await command(c, chat, "/effort low")
        await send(c, chat, "杏子")
        assert provider.requests[-1]["model"] == "deepseek-v4-flash"
        first_sid = chat.sid
        old_body = body(chat)
        await command(c, chat, "/new")
        assert chat.thread_id != original and not (await snapshot(c))["messages"]
        assert (await c.post(SEND, json=old_body)).status_code == 404
        await command(c, chat, "/resume " + first_sid, 422)
        await send(c, chat, "星球")
        assert chat.sid != first_sid and "杏子" not in str(provider.requests[-1]["messages"])
        menu = await command(c, chat, "/continue")
        assert menu["threads"][0]["id"] == original
        assert menu["threads"][0]["label"] == "水果"
        assert first_sid not in json.dumps(menu)
        await command(c, chat, "/resume " + original)
    async with client_for(tmp_path, provider) as (c, chat):
        assert chat.thread_id == original and chat.sid == first_sid
        assert "low" in (await command(c, chat, "/effort"))["text"]
        assert (await snapshot(c))["description"] == "水果"
        await send(c, chat, "追问")
        assert "杏子" in str(provider.requests[-1]["messages"]) and "星球" not in str(provider.requests[-1]["messages"])
        assert not (tmp_path / "home/.agentlab/model-settings.json").exists()


async def test_workflow_btw_init_plan(tmp_path):
    provider = FakeProvider([FakeTurn("one"), FakeTurn("临时答案"), FakeTurn("ok")])
    async with client_for(tmp_path, provider) as (c, chat):
        assert not any(row["kind"] == "skill" for row in (await c.get(url(chat))).json()["commands"])
        for name in ("read-me", "reset"):
            path = tmp_path / ".agentlab/skills" / name
            path.mkdir(parents=True)
            (path / "SKILL.md").write_text("---\ndescription: 示例\nallowed-tools: [Read]\n---\n只读 $1")
        menu = await command(c, chat, "/skills reload")
        assert [x["name"] for x in menu["commands"] if x["kind"] == "skill"] == ["read-me"]
        await send(c, chat, "/read-me abc")
        assert "只读 abc" in provider.requests[0]["messages"][-1]["content"]
        assert {x["function"]["name"] for x in provider.requests[0]["tools"]} == {"Read", "Glob", "Grep", "read_tool_result"}
        assert (await command(c, chat, "/btw 临时问题"))["text"] == "临时答案"
        assert provider.requests[1]["tools"] == []
        await send(c, chat, "/init")
        assert "AGENTS.md" in provider.requests[2]["messages"][-1]["content"]
        assert "临时" not in str(provider.requests[2]["messages"])
        assert "临时" not in str(await snapshot(c))
        await command(c, chat, "/plan")
        assert "plan" in (await command(c, chat, "/permissions"))["text"]
        await command(c, chat, "/permissions default", 422)


async def test_busy_controls_and_cancelled_steer_do_not_leak(tmp_path):
    class Recording(HangingProvider):
        async def stream(self, messages, *args, **kwargs):
            self.requests.append(messages)
            async for event in super().stream(messages, *args, **kwargs):
                yield event

    provider = Recording()
    async with client_for(tmp_path, provider) as (c, chat):
        result = (await c.post(SEND, json=body(chat))).json()
        await asyncio.wait_for(provider.started.wait(), 2)
        for name in ("clear", "effort low", "model deepseek-flash", "plan", "undo", "recovery"):
            await command(c, chat, "/" + name, 409)
        await command(c, chat, "/status")
        await command(c, chat, "/steer 错轮指令", 422, turnId="old")
        await command(c, chat, "/steer 本轮补充", turnId=result["turnId"])
        await c.post(STOP, json={"threadId": chat.thread_id, "turnId": result["turnId"]})
        await send(c, chat, "next")
        assert "本轮补充" not in str(provider.requests[-1])


@pytest.mark.parametrize("name", ["undo", "rewind", "conflict"])
async def test_file_commands_preview_then_commit(tmp_path, name):
    path = tmp_path / "hello.txt"
    provider = FakeProvider([FakeTurn(tool_calls=[ToolCall("w", "Write", {"file_path": str(path), "content": "abc"})]),
                             FakeTurn("ok")])
    async with client_for(tmp_path, provider) as (c, chat):
        await send(c, chat, "write")
        assert "+abc" in (await command(c, chat, "/diff T1"))["text"]
        cmd = "/undo"
        if name == "rewind":
            cmd = (await command(c, chat, "/rewind"))["text"].splitlines()[1].split("  ")[0]
        preview = await command(c, chat, cmd)
        assert path.read_text() == "abc" and "hello.txt" in preview["text"]
        await command(c, chat, cmd, 409, confirmation="stale")
        assert path.read_text() == "abc"
        preview = await command(c, chat, cmd)
        assert "abc" not in str(await snapshot(c))
        if name == "conflict":
            path.write_text("updated")
            await command(c, chat, cmd, 409, confirmation=preview["confirmation"])
            assert path.read_text() == "updated"
        else:
            await command(c, chat, cmd, confirmation=preview["confirmation"])
            assert not path.exists()
            assert len((await snapshot(c))["messages"]) >= 3


async def test_manual_compaction_uses_one_receipt_and_no_summary_disclosure(tmp_path):
    provider = FakeProvider([FakeTurn("回答一"), FakeTurn("回答二"), FakeTurn("SUMMARY_PRIVATE")])
    async with client_for(tmp_path, provider) as (c, chat):
        await send(c, chat, "first question " * 50)
        await send(c, chat, "another question " * 50)
        request = body(chat, "/compact 保留目标")
        first = await c.post(SEND, json=request)
        await done(chat)
        assert (await c.post(SEND, json=request)).json() == first.json()
        assert len(provider.requests) == 3
        last = (await snapshot(c))["messages"][-1]
        assert last["status"] == "completed" and "上下文已压缩" in last["text"]
        assert "SUMMARY_PRIVATE" not in str(await snapshot(c))
        assert "model_summary" in (await command(c, chat, "/compact show"))["text"]


async def test_goal_is_thread_scoped_and_only_advances_on_explicit_send(tmp_path):
    provider = FakeProvider([])
    async with client_for(tmp_path, provider) as (c, chat):
        first = chat.thread_id
        await send(c, chat, "/goal 校准")
        assert len(provider.requests) == 1
        assert "校准" in (await command(c, chat, "/goal"))["text"]
        await command(c, chat, "/clear")
        assert "校准" not in (await command(c, chat, "/goal"))["text"]
        assert (await c.post(SEND, json=body(chat, "/goal run"))).status_code == 422
        await command(c, chat, "/resume " + first)
    async with client_for(tmp_path, provider) as (c, chat):
        await send(c, chat, "/goal run")
        assert len(provider.requests) == 2
        assert "校准" in provider.requests[-1]["messages"][-1]["content"]
        await command(c, chat, "/goal clear")
        assert "校准" not in (await command(c, chat, "/goal"))["text"]
        await send(c, chat, "//goal 普通消息")
        assert "普通消息" not in (await command(c, chat, "/goal"))["text"]


async def test_skills_root_escape_and_unconfigured_diagnostics(tmp_path, monkeypatch):
    from agentlab.providers.connections import CredentialResolution
    monkeypatch.setattr("agentlab.runtime.engine.resolve_api_key", lambda *a, **kw: CredentialResolution(None, "missing"))
    project = tmp_path / "project"
    (project / ".agentlab").mkdir(parents=True)
    (project / ".agentlab/skills").symlink_to(tmp_path)
    async with client_for(project, None) as (c, chat):
        report = (await command(c, chat, "/doctor"))["text"]
        assert "未配置" in report and "解析器" in report and "沙箱" in report
        assert not any(row["kind"] == "skill" for row in (await c.get(url(chat))).json()["commands"])
        await command(c, chat, "/btw question", 503)
        await command(c, chat, "/context", 503)
        assert not (await snapshot(c))["messages"]


def test_upgrade_pre_command_database_preserves_thread_and_messages():
    import sqlite3
    from agentlab_server.chat import repository as repo
    db = sqlite3.connect(":memory:")
    db.row_factory = sqlite3.Row
    db.executescript("""
        PRAGMA foreign_keys=ON;
        CREATE TABLE threads(id TEXT PRIMARY KEY,bot_id TEXT UNIQUE NOT NULL,workspace_key TEXT NOT NULL,
                             session_id TEXT, created_at INTEGER NOT NULL,updated_at INTEGER NOT NULL);
        CREATE TABLE messages(thread_id TEXT REFERENCES threads(id),text TEXT);
        INSERT INTO threads VALUES ('old','agentlab','project','hosted',1,2);
        INSERT INTO messages VALUES ('old','hello');
        PRAGMA user_version=1;
    """)
    thread = repo.initialize(db, "project")
    assert thread["id"] == "old" and thread["session_id"] == "hosted"
    assert db.execute("PRAGMA foreign_keys").fetchone()[0] == 1
    assert not db.execute("PRAGMA foreign_key_check").fetchall()
    assert repo.select_thread(db, "project", "")["id"] != "old"
    assert repo.select_thread(db, "project", "old")["session_id"] == "hosted"
    assert db.execute("SELECT text FROM messages").fetchone()[0] == "hello"
    db.close()


async def test_running_steer_reaches_next_model_call_only(tmp_path):
    started, release = asyncio.Event(), asyncio.Event()

    class Guided(FakeProvider):
        async def stream(self, *args, **kwargs):
            if not started.is_set():
                started.set()
                await release.wait()
            async for event in super().stream(*args, **kwargs):
                yield event

    provider = Guided([FakeTurn("开始"), FakeTurn("完成")])
    async with client_for(tmp_path, provider) as (c, chat):
        result = (await c.post(SEND, json=body(chat))).json()
        await asyncio.wait_for(started.wait(), 2)
        try:
            await command(c, chat, "/steer 只输出结果", turnId=result["turnId"])
        finally:
            release.set()
        await done(chat)
        assert len(provider.requests) == 2
        assert provider.requests[1]["messages"][-1]["content"] == "只输出结果"
        assert (await snapshot(c))["messages"][-1]["text"] == "完成"


async def test_confirmation_is_single_use_and_protected_workspace_is_not_reverted(tmp_path):
    from tests.server.test_chat import decision
    from tests.server.test_execution import write_provider
    target = tmp_path / ".agentlab/settings.json"
    target.parent.mkdir()
    async with client_for(tmp_path, write_provider(target)) as (c, chat):
        await c.post(SEND, json=body(chat))
        msg = await decision(c)
        await c.post(f"/api/threads/{chat.thread_id}/respond", json=dict(
            turnId=msg["turnId"], requestId=msg["requestId"], action="approve",
        ))
        await done(chat)
        await command(c, chat, "/undo", 422)
        await command(c, chat, "/diff T1", 422)
        assert target.read_text() == "{}"
