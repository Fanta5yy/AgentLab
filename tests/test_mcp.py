from __future__ import annotations

from pathlib import Path

import pytest

from agentlab.mcp import McpManager, McpToolInfo
from agentlab.mcp.config import expand_env_mapping, load_mcp_config
from agentlab.permissions import PermissionMode
from agentlab.providers import ToolCall
from agentlab.tools import create_default_registry
from agentlab.tools.base import ToolExecutionContext, ToolStatus
from tests.conftest import FakeMcpManager, FakeProvider, FakeTurn


def test_mcp_config_loads_claude_style_json_and_filters(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GITHUB_TOKEN", "secret-token")
    config_dir = tmp_path / ".agentlab"
    config_dir.mkdir()
    (config_dir / "mcp.json").write_text(
        """
{
  "mcpServers": {
    "playwright": {
      "transport": "stdio",
      "command": "npx",
      "args": ["@playwright/mcp@latest"],
      "toolAllowlist": ["browser_navigate"],
      "planSafeTools": ["browser_navigate"]
    },
    "github": {
      "transport": "streamable_http",
      "url": "https://example.com/mcp",
      "headers": {"Authorization": "Bearer ${GITHUB_TOKEN}"},
      "toolDenylist": ["create_issue"]
    },
    "off": {"disabled": true}
  }
}
""",
        encoding="utf-8",
    )

    config = load_mcp_config(tmp_path)

    assert set(config.servers) == {"playwright", "github", "off"}
    assert not config.errors
    assert config.servers["playwright"].allow_tool("browser_navigate")
    assert not config.servers["playwright"].allow_tool("browser_click")
    assert config.servers["playwright"].is_plan_safe("browser_navigate")
    headers, missing = expand_env_mapping(config.servers["github"].headers)
    assert missing == []
    assert headers["Authorization"] == "Bearer secret-token"
    assert not config.servers["github"].allow_tool("create_issue")


def test_mcp_config_reports_missing_env_without_secret_value(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("MISSING_TOKEN", raising=False)
    expanded, missing = expand_env_mapping({"Authorization": "Bearer ${MISSING_TOKEN}"})

    assert missing == ["MISSING_TOKEN"]
    assert expanded["Authorization"] == "Bearer ${MISSING_TOKEN}"


@pytest.mark.asyncio
async def test_mcp_tools_and_safe_direct_schema_are_available_in_all_modes(tmp_path: Path) -> None:
    manager = FakeMcpManager(
        [
            McpToolInfo(
                server="playwright",
                name="browser_snapshot",
                direct_name="mcp__playwright__browser_snapshot",
                description="Snapshot page",
                input_schema={"type": "object", "properties": {"selector": {"type": "string"}}},
                read_only=True,
                plan_safe=True,
            ),
            McpToolInfo(
                server="github",
                name="create_issue",
                direct_name="mcp__github__create_issue",
                description="Create issue",
                input_schema={"type": "object", "properties": {}},
                destructive=True,
                plan_safe=False,
            ),
        ]
    )
    registry = create_default_registry(tmp_path, mcp_manager=manager)

    plan_names = {schema["function"]["name"] for schema in registry.schemas(PermissionMode.PLAN)}
    default_names = {schema["function"]["name"] for schema in registry.schemas(PermissionMode.DEFAULT)}

    assert {"mcp_list_servers", "mcp_list_tools", "mcp_call_tool", "mcp__playwright__browser_snapshot"} <= plan_names
    assert "mcp__github__create_issue" not in plan_names
    assert {"mcp_list_servers", "mcp_list_tools", "mcp_call_tool", "mcp__playwright__browser_snapshot"} <= default_names
    assert "mcp__github__create_issue" not in default_names


@pytest.mark.asyncio
async def test_mcp_list_and_call_tools_delegate_to_manager(tmp_path: Path) -> None:
    tool = McpToolInfo(
        server="playwright",
        name="browser_snapshot",
        direct_name="mcp__playwright__browser_snapshot",
        description="Snapshot page",
        input_schema={"type": "object", "properties": {}},
        read_only=True,
        plan_safe=True,
    )
    manager = FakeMcpManager([tool], call_result={"content": [{"type": "text", "text": "page snapshot"}], "isError": False})
    registry = create_default_registry(tmp_path, mcp_manager=manager)

    listed = await registry.run_validated("mcp_list_tools", {"server": "playwright"}, ToolExecutionContext(output_limit=1000))
    called = await registry.run_validated("mcp__playwright__browser_snapshot", {"selector": "body"}, ToolExecutionContext(output_limit=1000))

    assert listed.status == ToolStatus.OK
    assert "mcp__playwright__browser_snapshot" in listed.content
    assert called.status == ToolStatus.OK
    assert called.content == "page snapshot"
    assert called.metadata["mcp_server"] == "playwright"
    assert manager.call_tool_calls == [("playwright", "browser_snapshot", {"selector": "body"})]


@pytest.mark.asyncio
async def test_mcp_non_plan_safe_call_is_denied(tmp_path: Path) -> None:
    tool = McpToolInfo(
        server="github",
        name="create_issue",
        direct_name="mcp__github__create_issue",
        description="Create issue",
        input_schema={"type": "object", "properties": {}},
        destructive=True,
        plan_safe=False,
    )
    registry = create_default_registry(tmp_path, mcp_manager=FakeMcpManager([tool]))

    result = await registry.run_validated("mcp_call_tool", {"server": "github", "tool": "create_issue", "arguments": {}})

    assert result.status == ToolStatus.DENIED
    assert "not marked safe/read-only" in result.content


@pytest.mark.asyncio
async def test_agent_plan_mode_uses_mcp_then_proposes_plan(tmp_path: Path) -> None:
    from agentlab.core.agent import CodingAgent
    from agentlab.core.models import PlanDecision, PlanReviewResult
    from agentlab.session import SessionStore

    tool = McpToolInfo(
        server="playwright",
        name="browser_snapshot",
        direct_name="mcp__playwright__browser_snapshot",
        description="Snapshot page",
        input_schema={"type": "object", "properties": {"url": {"type": "string"}}},
        read_only=True,
        plan_safe=True,
    )
    manager = FakeMcpManager([tool], call_result={"content": [{"type": "text", "text": "login button visible"}], "isError": False})
    provider = FakeProvider(
        [
            FakeTurn(tool_calls=[ToolCall("mcp-list", "mcp_list_tools", {"server": "playwright"})]),
            FakeTurn(tool_calls=[ToolCall("mcp-call", "mcp__playwright__browser_snapshot", {"url": "https://example.com"})]),
            FakeTurn(tool_calls=[ToolCall("plan", "propose_plan", {"title": "Use MCP evidence", "markdown": "Plan based on login button."})]),
            FakeTurn(content="Plan approved."),
        ]
    )
    registry = create_default_registry(tmp_path, mcp_manager=manager)

    async def approve_plan(_: dict) -> PlanReviewResult:
        return PlanReviewResult(decision=PlanDecision.APPROVE_DEFAULT, next_permission_mode=PermissionMode.DEFAULT.value)

    async def approve_noop(*_: object):
        return None

    async def emit_noop(*_: object) -> None:
        return None

    agent = CodingAgent(
        cwd=tmp_path,
        model="fake-model",
        provider=provider,
        registry=registry,
        session=SessionStore(tmp_path),
        permission_mode=PermissionMode.PLAN,
        approve=approve_noop,
        emit=emit_noop,
        review_plan=approve_plan,
    )

    result = await agent.run("use MCP to plan")

    assert result.final_text == "Plan approved."
    assert manager.call_tool_calls == [("playwright", "browser_snapshot", {"url": "https://example.com"})]
