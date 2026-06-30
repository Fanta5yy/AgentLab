from __future__ import annotations

import json
from pathlib import Path

import pytest

from agentlab.mcp import McpToolInfo
from agentlab.permissions import PermissionDecision, PermissionMode, decide_tool_permission
from agentlab.tools import create_default_registry
from agentlab.tools.base import ToolAnnotations, ToolExecutionContext, ToolStatus
from agentlab.tools.web import WebResearchBudget
from tests.conftest import FakeMcpManager


def tavily_tool(name: str, input_schema: dict | None = None) -> McpToolInfo:
    return McpToolInfo(
        server="tavily",
        name=name,
        direct_name=f"mcp__tavily__{name}",
        description=name,
        input_schema=input_schema or {"type": "object", "properties": {}},
        read_only=True,
        plan_safe=True,
    )


@pytest.mark.asyncio
async def test_web_search_compacts_tavily_results(tmp_path: Path) -> None:
    payload = {
        "query": "AgentLab news",
        "answer": "AgentLab is a local project.",
        "results": [
            {"title": "AgentLab", "url": "https://example.com/a", "content": "first source", "published_date": "2026-06-30"},
            {"title": "Docs", "url": "https://example.com/b", "content": "second source"},
        ],
    }
    manager = FakeMcpManager(
        [tavily_tool("tavily_search")],
        call_result={"content": [{"type": "text", "text": json.dumps(payload)}], "isError": False},
    )
    registry = create_default_registry(tmp_path, mcp_manager=manager)
    budget = WebResearchBudget(max_searches=1, max_fetches=2)

    result = await registry.run_validated(
        "web_search",
        {"query": "AgentLab news", "max_results": 2},
        ToolExecutionContext(mcp_manager=manager, web_budget=budget),
    )

    assert result.status == ToolStatus.OK
    assert result.metadata["web"] is True
    assert result.metadata["source_count"] == 2
    assert result.metadata["sources"][0]["url"] == "https://example.com/a"
    assert "AgentLab is a local project" in result.to_model_content()
    assert manager.call_tool_calls == [("tavily", "tavily_search", {"query": "AgentLab news", "max_results": 2})]


@pytest.mark.asyncio
async def test_web_search_omits_recency_when_tavily_schema_does_not_support_it(tmp_path: Path) -> None:
    manager = FakeMcpManager([tavily_tool("tavily_search")])
    registry = create_default_registry(tmp_path, mcp_manager=manager)

    result = await registry.run_validated(
        "web_search",
        {"query": "latest AI news", "recency_days": 7},
        ToolExecutionContext(mcp_manager=manager, web_budget=WebResearchBudget(max_searches=1, max_fetches=1)),
    )

    assert result.status == ToolStatus.OK
    assert manager.call_tool_calls == [("tavily", "tavily_search", {"query": "latest AI news", "max_results": 5})]


@pytest.mark.asyncio
async def test_web_search_passes_days_when_tavily_schema_supports_it(tmp_path: Path) -> None:
    schema = {"type": "object", "properties": {"query": {"type": "string"}, "max_results": {"type": "integer"}, "days": {"type": "integer"}}}
    manager = FakeMcpManager([tavily_tool("tavily_search", schema)])
    registry = create_default_registry(tmp_path, mcp_manager=manager)

    result = await registry.run_validated(
        "web_search",
        {"query": "latest AI news", "recency_days": 3},
        ToolExecutionContext(mcp_manager=manager, web_budget=WebResearchBudget(max_searches=1, max_fetches=1)),
    )

    assert result.status == ToolStatus.OK
    assert manager.call_tool_calls == [("tavily", "tavily_search", {"query": "latest AI news", "max_results": 5, "days": 3})]


@pytest.mark.asyncio
async def test_web_search_maps_recency_to_time_range_when_supported(tmp_path: Path) -> None:
    schema = {"type": "object", "properties": {"query": {"type": "string"}, "max_results": {"type": "integer"}, "time_range": {"type": "string"}}}
    manager = FakeMcpManager([tavily_tool("tavily_search", schema)])
    registry = create_default_registry(tmp_path, mcp_manager=manager)

    result = await registry.run_validated(
        "web_search",
        {"query": "latest AI news", "recency_days": 7},
        ToolExecutionContext(mcp_manager=manager, web_budget=WebResearchBudget(max_searches=1, max_fetches=1)),
    )

    assert result.status == ToolStatus.OK
    assert manager.call_tool_calls == [("tavily", "tavily_search", {"query": "latest AI news", "max_results": 5, "time_range": "week"})]


@pytest.mark.asyncio
async def test_web_fetch_truncates_and_tracks_source(tmp_path: Path) -> None:
    payload = {"results": [{"title": "Long Page", "url": "https://example.com/page", "content": "x" * 3000}]}
    manager = FakeMcpManager(
        [tavily_tool("tavily_extract")],
        call_result={"content": [{"type": "text", "text": json.dumps(payload)}], "isError": False},
    )
    registry = create_default_registry(tmp_path, mcp_manager=manager)

    result = await registry.run_validated(
        "web_fetch",
        {"url": "https://example.com/page", "max_content_tokens": 600},
        ToolExecutionContext(mcp_manager=manager, web_budget=WebResearchBudget(max_searches=1, max_fetches=1)),
    )

    assert result.status == ToolStatus.OK
    assert result.metadata["web_action"] == "fetch"
    assert result.metadata["truncated"] is True
    assert result.metadata["sources"][0]["url"] == "https://example.com/page"
    assert "truncated" in result.to_model_content()


@pytest.mark.asyncio
async def test_web_budget_exhaustion_is_non_retry_guidance(tmp_path: Path) -> None:
    manager = FakeMcpManager([tavily_tool("tavily_search")])
    registry = create_default_registry(tmp_path, mcp_manager=manager)
    budget = WebResearchBudget(max_searches=0, max_fetches=2)

    result = await registry.run_validated(
        "web_search",
        {"query": "too much"},
        ToolExecutionContext(mcp_manager=manager, web_budget=budget),
    )

    assert result.status == ToolStatus.DENIED
    assert result.metadata["error_type"] == "web_budget_exceeded"
    assert result.metadata["retryable"] is False
    assert not manager.call_tool_calls


@pytest.mark.asyncio
async def test_web_search_maps_tavily_plan_limit_to_error(tmp_path: Path) -> None:
    payload = {
        "error": "Research request failed",
        "status": 432,
        "detail": {"error": "This request exceeds your plan's set usage limit."},
    }
    manager = FakeMcpManager(
        [tavily_tool("tavily_search")],
        call_result={"content": [{"type": "text", "text": json.dumps(payload)}], "structuredContent": payload, "isError": False},
    )
    registry = create_default_registry(tmp_path, mcp_manager=manager)

    result = await registry.run_validated(
        "web_search",
        {"query": "Anthropic latest news"},
        ToolExecutionContext(mcp_manager=manager, web_budget=WebResearchBudget(max_searches=2, max_fetches=2)),
    )

    assert result.status == ToolStatus.ERROR
    assert result.metadata["error_type"] == "web_quota_exceeded"
    assert result.metadata["backend"] == "tavily"
    assert result.metadata["quota_error"] is True
    assert result.metadata["retryable"] is False
    assert "existing sources" in result.metadata["recommended_next_action"]


@pytest.mark.asyncio
async def test_web_backend_unavailable_is_clear(tmp_path: Path) -> None:
    registry = create_default_registry(tmp_path, mcp_manager=FakeMcpManager([]))

    result = await registry.run_validated("web_search", {"query": "latest"}, ToolExecutionContext(mcp_manager=FakeMcpManager([])))

    assert result.status == ToolStatus.ERROR
    assert result.metadata["error_type"] == "web_backend_unavailable"
    assert "TAVILY_API_KEY" in result.content


def test_web_tools_are_read_only_across_modes(tmp_path: Path) -> None:
    annotations = ToolAnnotations(read_only=True, side_effects=False, plan_safe=True)
    for mode in (PermissionMode.PLAN, PermissionMode.DEFAULT, PermissionMode.AUTO):
        assert decide_tool_permission(mode=mode, tool_name="web_search", tool_annotations=annotations, arguments={"query": "x"}, cwd=tmp_path) == PermissionDecision.ALLOW
        assert decide_tool_permission(mode=mode, tool_name="web_fetch", tool_annotations=annotations, arguments={"url": "https://example.com"}, cwd=tmp_path) == PermissionDecision.ALLOW
