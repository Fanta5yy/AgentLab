from __future__ import annotations

import builtins
import json
from pathlib import Path

import pytest

from agentlab.mcp import McpToolInfo
from agentlab.permissions import PermissionDecision, PermissionMode, decide_tool_permission
from agentlab.session import SessionStore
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
async def test_web_search_compacts_tavily_results_with_opencode_defaults(tmp_path: Path) -> None:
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
    budget = WebResearchBudget(max_searches=0, max_fetches=0)

    result = await registry.run_validated(
        "web_search",
        {"query": "AgentLab news"},
        ToolExecutionContext(mcp_manager=manager, web_budget=budget),
    )

    assert result.status == ToolStatus.OK
    assert result.metadata["web"] is True
    assert result.metadata["source_count"] == 2
    assert result.metadata["sources"][0]["url"] == "https://example.com/a"
    assert result.metadata["max_results"] == 8
    assert budget.searches == 1
    assert "AgentLab is a local project" in result.to_model_content()
    assert manager.call_tool_calls == [("tavily", "tavily_search", {"query": "AgentLab news", "max_results": 8})]


@pytest.mark.asyncio
async def test_web_search_maps_deep_search_when_tavily_schema_supports_it(tmp_path: Path) -> None:
    schema = {"type": "object", "properties": {"query": {"type": "string"}, "max_results": {"type": "integer"}, "search_depth": {"type": "string"}}}
    manager = FakeMcpManager([tavily_tool("tavily_search", schema)])
    registry = create_default_registry(tmp_path, mcp_manager=manager)

    result = await registry.run_validated(
        "web_search",
        {"query": "latest AI news", "max_results": 20, "search_type": "deep", "livecrawl": "preferred"},
        ToolExecutionContext(mcp_manager=manager, web_budget=WebResearchBudget(max_searches=1, max_fetches=1)),
    )

    assert result.status == ToolStatus.OK
    assert result.metadata["search_type"] == "deep"
    assert result.metadata["livecrawl"] == "preferred"
    assert manager.call_tool_calls == [("tavily", "tavily_search", {"query": "latest AI news", "max_results": 20, "search_depth": "advanced"})]


@pytest.mark.asyncio
async def test_web_search_does_not_expose_tavily_shape_in_schema(tmp_path: Path) -> None:
    manager = FakeMcpManager([tavily_tool("tavily_search")])
    registry = create_default_registry(tmp_path, mcp_manager=manager)

    schema = next(item for item in registry.schemas(PermissionMode.PLAN) if item["function"]["name"] == "web_search")
    properties = schema["function"]["parameters"]["properties"]
    names = {item["function"]["name"] for item in registry.schemas(PermissionMode.PLAN)}

    assert {"query", "max_results", "search_type", "livecrawl", "max_context_chars"} <= set(properties)
    assert "recency_days" not in properties
    assert "mcp__tavily__tavily_search" not in names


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
async def test_web_search_rejects_oversized_backend_response(tmp_path: Path) -> None:
    manager = FakeMcpManager(
        [tavily_tool("tavily_search")],
        call_result={"content": [{"type": "text", "text": "x" * (300 * 1024)}], "isError": False},
    )
    registry = create_default_registry(tmp_path, mcp_manager=manager)

    result = await registry.run_validated("web_search", {"query": "large"}, ToolExecutionContext(mcp_manager=manager))

    assert result.status == ToolStatus.ERROR
    assert result.metadata["error_type"] == "web_response_too_large"
    assert result.metadata["retryable"] is False


@pytest.mark.asyncio
async def test_web_fetch_uses_direct_http_and_spills_large_preview(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from agentlab.tools import web as web_module

    async def fake_fetch(url: str, output_format: str, *, timeout_seconds: int) -> tuple[str, str]:
        assert url == "https://example.com/page"
        assert output_format == "markdown"
        assert timeout_seconds == 30
        return "# Page\n\n" + "x" * 200, "text/html; charset=utf-8"

    monkeypatch.setattr(web_module, "_fetch_url", fake_fetch)
    session = SessionStore(tmp_path)
    registry = create_default_registry(tmp_path, mcp_manager=FakeMcpManager([tavily_tool("tavily_extract")]))

    result = await registry.run_validated(
        "web_fetch",
        {"url": "https://example.com/page"},
        ToolExecutionContext(session=session, artifact_session=session, tool_call_id="fetch-1", output_limit=120),
    )

    assert result.status == ToolStatus.OK
    assert result.metadata["backend"] == "direct_http"
    assert result.metadata["web_action"] == "fetch"
    assert result.metadata["truncated_for_model"] is True
    assert result.metadata["artifact_ref"] == "tool-results/fetch-1.txt"
    assert (session.session_dir / result.metadata["artifact_ref"]).read_text(encoding="utf-8").startswith("url: https://example.com/page")


@pytest.mark.asyncio
async def test_web_fetch_rejects_non_http_url(tmp_path: Path) -> None:
    registry = create_default_registry(tmp_path)

    result = await registry.run_validated("web_fetch", {"url": "ftp://example.com/file.txt"})

    assert result.status == ToolStatus.ERROR
    assert result.metadata["error_type"] == "invalid_url"
    assert "http:// or https://" in result.content


@pytest.mark.asyncio
async def test_web_fetch_maps_fetch_boundaries(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from agentlab.tools import web as web_module

    async def fake_fetch(url: str, output_format: str, *, timeout_seconds: int) -> tuple[str, str]:
        raise web_module._WebFetchError("unsupported_content_type", "Unsupported fetched image content type: image/png", content_type="image/png")

    monkeypatch.setattr(web_module, "_fetch_url", fake_fetch)
    registry = create_default_registry(tmp_path)

    result = await registry.run_validated("web_fetch", {"url": "https://example.com/image.png"})

    assert result.status == ToolStatus.ERROR
    assert result.metadata["error_type"] == "unsupported_content_type"
    assert result.metadata["content_type"] == "image/png"


def test_web_fetch_html_conversion_has_stdlib_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    from agentlab.tools import web as web_module

    original_import = builtins.__import__

    def block_html_deps(name: str, *args: object, **kwargs: object):
        if name in {"bs4", "markdownify"}:
            raise ModuleNotFoundError(name)
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", block_html_deps)

    markdown = web_module._convert_fetched_content(
        "<html><body><h1>Title</h1><script>bad()</script><p>Hello <a href='https://example.com'>site</a></p></body></html>",
        "text/html; charset=utf-8",
        "markdown",
    )
    text = web_module._convert_fetched_content("<html><body><p>Hello</p><style>x</style></body></html>", "text/html", "text")

    assert "# Title" in markdown
    assert "bad()" not in markdown
    assert "https://example.com" in markdown
    assert text == "Hello"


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
