from __future__ import annotations

from pathlib import Path

import pytest

from agentlab.mcp import McpManager, McpToolInfo
from agentlab.mcp.config import expand_env_mapping, expand_env_value, load_mcp_config
from agentlab.mcp.config import is_internal_mcp_server
from agentlab.permissions import PermissionMode
from agentlab.providers import ToolCall
from agentlab.tools import create_default_registry
from agentlab.tools.base import ToolExecutionContext, ToolStatus
from tests.conftest import FakeMcpManager, FakeProvider, FakeTurn


def test_mcp_config_loads_claude_style_json_and_filters(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(Path, "home", lambda: tmp_path / "home")
    monkeypatch.setenv("GITHUB_TOKEN", "secret-token")
    (tmp_path / ".mcp.json").write_text(
        """
{
  "mcpServers": {
    "playwright": {
      "type": "stdio",
      "command": "npx",
      "args": ["@playwright/mcp@latest"],
      "alwaysLoad": true,
      "toolAllowlist": ["browser_navigate"],
      "planSafeTools": ["browser_navigate"]
    },
    "github": {
      "type": "http",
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
    assert config.servers["playwright"].scope == "project"
    assert config.servers["playwright"].always_load
    assert config.servers["playwright"].allow_tool("browser_navigate")
    assert not config.servers["playwright"].allow_tool("browser_click")
    assert config.servers["playwright"].is_plan_safe("browser_navigate")
    headers, missing = expand_env_mapping(config.servers["github"].headers)
    assert missing == []
    assert headers["Authorization"] == "Bearer secret-token"
    assert not config.servers["github"].allow_tool("create_issue")
    assert config.servers["github"].transport == "streamable_http"


def test_mcp_config_merges_global_defaults_and_workspace_overrides(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    home = tmp_path / "home"
    workspace = tmp_path / "workspace"
    home_config = home / ".agentlab"
    home_config.mkdir(parents=True)
    workspace.mkdir()
    monkeypatch.setattr(Path, "home", lambda: home)
    (home_config / "mcp.json").write_text(
        """
{
  "mcpServers": {
    "playwright": {
      "transport": "stdio",
      "command": "npx",
      "args": ["@playwright/mcp@latest"],
      "toolAllowlist": ["browser_snapshot"]
    },
    "tavily": {
      "transport": "stdio",
      "command": "uvx",
      "args": ["tavily-mcp"]
    }
  }
}
""",
        encoding="utf-8",
    )
    (workspace / ".mcp.json").write_text(
        """
{
  "mcpServers": {
    "playwright": {
      "transport": "stdio",
      "command": "npx",
      "args": ["@playwright/mcp@latest"],
      "toolAllowlist": ["browser_snapshot", "browser_navigate"],
      "planSafeTools": ["browser_snapshot", "browser_navigate"]
    },
    "github": {
      "transport": "streamable_http",
      "url": "https://example.com/mcp"
    }
  }
}
""",
        encoding="utf-8",
    )

    config = load_mcp_config(workspace)

    assert set(config.servers) == {"playwright", "tavily", "github"}
    assert config.servers["playwright"].allow_tool("browser_navigate")
    assert config.servers["playwright"].is_plan_safe("browser_navigate")
    assert config.servers["playwright"].scope == "project"
    assert config.servers["tavily"].command == "uvx"
    assert config.servers["tavily"].scope == "user"
    assert config.servers["github"].transport == "streamable_http"


def test_mcp_config_legacy_path_overrides_project_and_warns(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    home = tmp_path / "home"
    workspace = tmp_path / "workspace"
    legacy_config = workspace / ".agentlab"
    home.mkdir()
    workspace.mkdir()
    legacy_config.mkdir()
    monkeypatch.setattr(Path, "home", lambda: home)
    (workspace / ".mcp.json").write_text(
        '{"mcpServers":{"playwright":{"type":"stdio","command":"npx","args":["project"]}}}',
        encoding="utf-8",
    )
    (legacy_config / "mcp.json").write_text(
        '{"mcpServers":{"playwright":{"type":"stdio","command":"npx","args":["legacy"]}}}',
        encoding="utf-8",
    )

    config = load_mcp_config(workspace)

    assert config.servers["playwright"].args == ["legacy"]
    assert config.servers["playwright"].scope == "legacy"
    assert any("legacy path loaded; prefer .mcp.json" in warning for warning in config.warnings)


def test_mcp_config_reports_unsupported_transports(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(Path, "home", lambda: tmp_path / "home")
    (tmp_path / ".mcp.json").write_text(
        '{"mcpServers":{"events":{"type":"ws","url":"wss://example.com/mcp"}}}',
        encoding="utf-8",
    )

    config = load_mcp_config(tmp_path)

    assert config.servers["events"].transport == "ws"
    assert any("ws transport is not supported yet" in error for error in config.errors)


def test_mcp_config_reports_missing_env_without_secret_value(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("MISSING_TOKEN", raising=False)
    expanded, missing = expand_env_mapping({"Authorization": "Bearer ${MISSING_TOKEN}"})

    assert missing == ["MISSING_TOKEN"]
    assert expanded["Authorization"] == "Bearer ${MISSING_TOKEN}"


def test_mcp_env_value_expands_http_url_without_secret_value(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MCP_HOST", "example.com")
    value, missing = expand_env_value("https://${MCP_HOST}/mcp/${MISSING_TOKEN}")

    assert value == "https://example.com/mcp/${MISSING_TOKEN}"
    assert missing == ["MISSING_TOKEN"]


@pytest.mark.asyncio
async def test_mcp_direct_schema_exposes_unsafe_tools_outside_plan(tmp_path: Path) -> None:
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
            McpToolInfo(
                server="tavily",
                name="tavily_search",
                direct_name="mcp__tavily__tavily_search",
                description="Search",
                input_schema={"type": "object", "properties": {}},
                read_only=True,
                plan_safe=True,
            ),
        ]
    )
    registry = create_default_registry(tmp_path, mcp_manager=manager)

    plan_names = {schema["function"]["name"] for schema in registry.schemas(PermissionMode.PLAN)}
    default_names = {schema["function"]["name"] for schema in registry.schemas(PermissionMode.ASK)}

    assert {"mcp_list_servers", "mcp_list_tools", "mcp_call_tool", "mcp__playwright__browser_snapshot"} <= plan_names
    assert "mcp__github__create_issue" not in plan_names
    assert "mcp__tavily__tavily_search" not in plan_names
    assert {"mcp_list_servers", "mcp_list_tools", "mcp_call_tool", "mcp__playwright__browser_snapshot", "mcp__github__create_issue"} <= default_names
    assert "mcp__tavily__tavily_search" not in default_names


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
async def test_tavily_mcp_tools_are_internal_provider_only(tmp_path: Path) -> None:
    tavily = McpToolInfo(
        server="tavily",
        name="tavily_search",
        direct_name="mcp__tavily__tavily_search",
        description="Search",
        input_schema={"type": "object", "properties": {}},
        read_only=True,
        plan_safe=True,
    )
    manager = FakeMcpManager([tavily], call_result={"content": [{"type": "text", "text": "should not call"}], "isError": False})
    registry = create_default_registry(tmp_path, mcp_manager=manager)

    listed = await registry.run_validated("mcp_list_tools", {"server": "tavily"}, ToolExecutionContext(output_limit=1000))
    called = await registry.run_validated("mcp_call_tool", {"server": "tavily", "tool": "tavily_search", "arguments": {"query": "x"}})
    direct = await registry.run_validated("mcp__tavily__tavily_search", {"query": "x"})
    guessed = await registry.run_validated("mcp__tavily__search", {"query": "x"})

    assert listed.status == ToolStatus.OK
    assert "mcp__tavily__tavily_search" not in listed.content
    assert listed.metadata["tools"] == []
    assert called.status == ToolStatus.ERROR
    assert direct.status == ToolStatus.ERROR
    assert guessed.status == ToolStatus.ERROR
    assert called.metadata["error_type"] == "internal_mcp_provider"
    assert direct.metadata["error_type"] == "internal_mcp_provider"
    assert guessed.metadata["error_type"] == "internal_mcp_provider"
    assert "web_search" in called.content
    assert not manager.call_tool_calls


def test_all_builtin_web_provider_servers_are_internal() -> None:
    assert all(is_internal_mcp_server(name) for name in ("tavily", "firecrawl", "exa", "brave", "serpapi"))


@pytest.mark.asyncio
async def test_mcp_non_plan_safe_call_delegates_to_manager_after_permission_layer(tmp_path: Path) -> None:
    tool = McpToolInfo(
        server="github",
        name="create_issue",
        direct_name="mcp__github__create_issue",
        description="Create issue",
        input_schema={"type": "object", "properties": {}},
        destructive=True,
        plan_safe=False,
    )
    manager = FakeMcpManager([tool], call_result={"content": [{"type": "text", "text": "created"}], "isError": False})
    registry = create_default_registry(tmp_path, mcp_manager=manager)

    result = await registry.run_validated("mcp_call_tool", {"server": "github", "tool": "create_issue", "arguments": {}})

    assert result.status == ToolStatus.OK
    assert result.content == "created"
    assert manager.call_tool_calls == [("github", "create_issue", {})]


def test_mcp_unsafe_direct_tool_planning_includes_permission_metadata(tmp_path: Path) -> None:
    from agentlab.core.models import AgentRunConfig
    from agentlab.core.tool_executor import ToolExecutor
    from agentlab.session_runtime import SessionRuntime

    tool = McpToolInfo(
        server="github",
        name="create_issue",
        direct_name="mcp__github__create_issue",
        description="Create issue",
        input_schema={"type": "object", "properties": {}},
        scope="project",
        transport="streamable_http",
        destructive=True,
    )
    registry = create_default_registry(tmp_path, mcp_manager=FakeMcpManager([tool]))

    async def noop(*_: object) -> None:
        return None

    def not_cancelled() -> bool:
        return False

    executor = ToolExecutor(
        cwd=tmp_path,
        registry=registry,
        session=SessionRuntime(tmp_path),
        permission_mode=PermissionMode.ASK,
        approve=noop,
        run_config=AgentRunConfig(),
        emit_progress=noop,
        is_cancelled=not_cancelled,
        request_user_input=noop,
        review_plan=noop,
    )

    step, decision, outcome = executor.plan("run", ToolCall("call", "mcp__github__create_issue", {"title": "Bug"}))

    assert decision.value == "ask"
    assert outcome.risk.value == "external_side_effect"
    assert step.metadata["mcp_server"] == "github"
    assert step.metadata["mcp_tool"] == "create_issue"
    assert step.metadata["mcp_scope"] == "project"
    assert step.metadata["mcp_transport"] == "streamable_http"


def test_mcp_call_tool_permission_uses_target_tool_safety(tmp_path: Path) -> None:
    from agentlab.core.models import AgentRunConfig
    from agentlab.core.tool_executor import ToolExecutor
    from agentlab.session_runtime import SessionRuntime

    safe = McpToolInfo(
        server="playwright",
        name="browser_snapshot",
        direct_name="mcp__playwright__browser_snapshot",
        description="Snapshot",
        input_schema={"type": "object", "properties": {}},
        read_only=True,
        plan_safe=True,
    )
    unsafe = McpToolInfo(
        server="github",
        name="create_issue",
        direct_name="mcp__github__create_issue",
        description="Create issue",
        input_schema={"type": "object", "properties": {}},
        destructive=True,
    )
    registry = create_default_registry(tmp_path, mcp_manager=FakeMcpManager([safe, unsafe]))

    async def noop(*_: object) -> None:
        return None

    def not_cancelled() -> bool:
        return False

    def executor(mode: PermissionMode) -> ToolExecutor:
        return ToolExecutor(
            cwd=tmp_path,
            registry=registry,
            session=SessionRuntime(tmp_path),
            permission_mode=mode,
            approve=noop,
            run_config=AgentRunConfig(),
            emit_progress=noop,
            is_cancelled=not_cancelled,
            request_user_input=noop,
            review_plan=noop,
        )

    _, safe_default, _ = executor(PermissionMode.ASK).plan("run", ToolCall("safe", "mcp_call_tool", {"server": "playwright", "tool": "browser_snapshot"}))
    _, unsafe_default, _ = executor(PermissionMode.ASK).plan("run", ToolCall("unsafe", "mcp_call_tool", {"server": "github", "tool": "create_issue"}))
    _, unsafe_plan, _ = executor(PermissionMode.PLAN).plan("run", ToolCall("unsafe-plan", "mcp_call_tool", {"server": "github", "tool": "create_issue"}))
    _, unsafe_auto, unsafe_auto_outcome = executor(PermissionMode.AUTO).plan("run", ToolCall("unsafe-auto", "mcp_call_tool", {"server": "github", "tool": "create_issue"}))

    assert safe_default.value == "allow"
    assert unsafe_default.value == "ask"
    assert unsafe_plan.value == "deny"
    assert unsafe_auto.value == "ask"
    assert unsafe_auto_outcome.risk.value == "external_side_effect"


@pytest.mark.asyncio
async def test_agent_plan_mode_uses_mcp_then_exits_plan_mode(tmp_path: Path) -> None:
    from agentlab.core.agent import CodingAgent
    from agentlab.core.models import PlanDecision, PlanReviewResult
    from agentlab.session_runtime import SessionRuntime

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
            FakeTurn(tool_calls=[ToolCall("plan", "ExitPlanMode", {})]),
            FakeTurn(content="Plan approved."),
        ]
    )
    registry = create_default_registry(tmp_path, mcp_manager=manager)

    async def approve_plan(_: dict) -> PlanReviewResult:
        return PlanReviewResult(decision=PlanDecision.APPROVE_ASK, next_permission_mode=PermissionMode.ASK.value)

    async def approve_noop(*_: object):
        return None

    async def emit_noop(*_: object) -> None:
        return None

    session = SessionRuntime(tmp_path)
    plan = session.enter_plan_mode()
    session.plans.write(plan.slug, "# Use MCP evidence\n\nPlan based on login button.")
    agent = CodingAgent(
        cwd=tmp_path,
        model="fake-model",
        provider=provider,
        registry=registry,
        session=session,
        permission_mode=PermissionMode.PLAN,
        approve=approve_noop,
        emit=emit_noop,
        review_plan=approve_plan,
    )

    result = await agent.run("use MCP to plan")

    assert result.final_text == "Plan approved."
    assert manager.call_tool_calls == [("playwright", "browser_snapshot", {"url": "https://example.com"})]


@pytest.mark.asyncio
async def test_agent_injects_mcp_snapshot_in_default_mode(tmp_path: Path) -> None:
    from agentlab.core.agent import CodingAgent
    from agentlab.session_runtime import SessionRuntime

    manager = FakeMcpManager(
        statuses=[
            {
                "name": "playwright",
                "scope": "project",
                "transport": "stdio",
                "disabled": False,
                "cached_tools": 0,
                "error": "",
            }
        ]
    )
    provider = FakeProvider([FakeTurn(content="playwright is configured.")])

    async def noop(*_: object) -> None:
        return None

    agent = CodingAgent(
        cwd=tmp_path,
        model="fake-model",
        provider=provider,
        registry=create_default_registry(tmp_path, mcp_manager=manager),
        session=SessionRuntime(tmp_path),
        permission_mode=PermissionMode.ASK,
        approve=noop,
        emit=noop,
    )

    result = await agent.run("我有什么 MCP 服务")

    assert result.final_text == "playwright is configured."
    assert manager.preload_calls == 1
    contents = [message["content"] for message in provider.requests[0]["messages"]]
    assert any("Available MCP servers:" in content and "playwright" in content for content in contents)
