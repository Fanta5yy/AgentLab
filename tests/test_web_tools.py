from __future__ import annotations

import builtins
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from agentlab.core.models import AgentRunConfig
from agentlab.mcp import McpToolInfo
from agentlab.security.models import PermissionMode
from agentlab.session.session import SessionRuntime
from agentlab.shell.config import SandboxNetworkConfig, ShellConfig
from agentlab.tools import create_default_registry
from agentlab.tools.base import ToolExecutionContext, ToolStatus
from agentlab.web.config import DEFAULT_SEARCH_PROVIDERS, WebConfig, load_web_config
from agentlab.web.fetch import FetchResponse, FetchTarget, WebFetchError, fetch_public_url
from agentlab.web.providers import BraveMcpSearchProvider
from tests.conftest import FakeMcpManager


def tavily_tool(input_schema: dict | None = None) -> McpToolInfo:
    return McpToolInfo(
        server="tavily", name="tavily_search", direct_name="mcp__tavily__tavily_search",
        description="search", input_schema=input_schema or {"type": "object", "properties": {"query": {"type": "string"}}}, read_only=True, plan_safe=True,
    )


def exa_tool(input_schema: dict | None = None) -> McpToolInfo:
    return McpToolInfo(
        server="exa", name="web_search_exa", direct_name="mcp__exa__web_search_exa",
        description="search", input_schema=input_schema or {"type": "object", "properties": {"query": {}, "num_results": {}}}, read_only=True, plan_safe=True,
    )


def search_tool(server: str, name: str, input_schema: dict | None = None) -> McpToolInfo:
    return McpToolInfo(
        server=server,
        name=name,
        direct_name=f"mcp__{server}__{name}",
        description="search",
        input_schema=input_schema or {"type": "object", "properties": {"query": {}}},
        read_only=True,
        plan_safe=True,
    )


@pytest.mark.asyncio
async def test_search_maps_supported_options_and_normalizes_sources(tmp_path: Path) -> None:
    schema = {"type": "object", "properties": {key: {} for key in ("query", "max_results", "search_depth", "livecrawl", "max_context_chars")}}
    payload = {"answer": "Current answer", "results": [{"title": "Source", "url": "https://example.com/a", "content": "evidence"}]}
    manager = FakeMcpManager([tavily_tool(schema)], call_result={"content": [{"type": "text", "text": json.dumps(payload)}], "isError": False})
    result = await create_default_registry(tmp_path, mcp_manager=manager).run_validated(
        "web_search", {"query": "latest", "max_results": 3, "search_type": "deep", "livecrawl": "preferred", "max_context_chars": 500}, ToolExecutionContext(mcp_manager=manager)
    )
    assert result.status == ToolStatus.OK
    assert result.metadata["sources"][0]["url"] == "https://example.com/a"
    assert manager.call_tool_calls == [("tavily", "tavily_search", {"query": "latest", "max_results": 3, "search_depth": "advanced", "livecrawl": "preferred", "max_context_chars": 500})]


@pytest.mark.asyncio
async def test_search_rejects_explicit_unsupported_option(tmp_path: Path) -> None:
    manager = FakeMcpManager([tavily_tool({"type": "object", "properties": {"query": {}}})])
    result = await create_default_registry(tmp_path, mcp_manager=manager).run_validated("web_search", {"query": "latest", "search_type": "deep"})
    assert result.status == ToolStatus.ERROR
    assert result.metadata["error_type"] == "web_option_unsupported"
    assert manager.call_tool_calls == []


@pytest.mark.asyncio
async def test_search_hides_unconfigured_provider_schema(tmp_path: Path) -> None:
    registry = create_default_registry(tmp_path, mcp_manager=FakeMcpManager([]))
    names = {item["function"]["name"] for item in registry.schemas(PermissionMode.DEFAULT)}
    assert "web_search" not in names
    assert "web_fetch" in names


@pytest.mark.asyncio
async def test_search_classifies_provider_quota(tmp_path: Path) -> None:
    payload = {"error": "usage limit", "status": 429}
    manager = FakeMcpManager([tavily_tool()], call_result={"structuredContent": payload, "isError": False})
    result = await create_default_registry(tmp_path, mcp_manager=manager).run_validated("web_search", {"query": "latest"})
    assert result.status == ToolStatus.ERROR
    assert result.metadata["error_type"] == "web_provider_quota"
    assert result.metadata["quota_error"] is True


@pytest.mark.asyncio
async def test_search_falls_back_from_tavily_to_exa_and_records_attempts(tmp_path: Path) -> None:
    class FallbackManager(FakeMcpManager):
        async def call_tool(self, server: str, name: str, arguments: dict | None = None) -> dict:
            self.call_tool_calls.append((server, name, dict(arguments or {})))
            if server == "tavily":
                return {"structuredContent": {"error": "usage limit", "status": 429}, "isError": False}
            return {
                "structuredContent": {"results": [{"title": "Exa source", "url": "https://example.com/exa", "content": "evidence"}]},
                "isError": False,
            }

    manager = FallbackManager([tavily_tool(), exa_tool()])
    config = WebConfig(search_providers=["tavily", "exa"])
    result = await create_default_registry(tmp_path, mcp_manager=manager, web_config=config).run_validated(
        "web_search", {"query": "current topic"}, ToolExecutionContext(mcp_manager=manager)
    )

    assert result.status == ToolStatus.OK
    assert result.metadata["provider"] == "exa"
    assert [item[0] for item in manager.call_tool_calls] == ["tavily", "exa"]
    assert [item["provider"] for item in result.metadata["provider_attempts"]] == ["tavily", "exa"]
    assert result.metadata["provider_attempts"][0]["error_type"] == "web_provider_quota"


@pytest.mark.asyncio
async def test_brave_and_serpapi_adapters_normalize_their_native_search_shapes(tmp_path: Path) -> None:
    class MultiProviderManager(FakeMcpManager):
        async def call_tool(self, server: str, name: str, arguments: dict | None = None) -> dict:
            self.call_tool_calls.append((server, name, dict(arguments or {})))
            if server == "brave":
                return {
                    "structuredContent": {"web": {"results": [{"title": "Brave result", "url": "https://brave.example/result", "description": "Brave snippet"}]}},
                    "isError": False,
                }
            return {
                "structuredContent": {"organic_results": [{"title": "SerpApi result", "link": "https://serpapi.example/result", "snippet": "SerpApi snippet"}]},
                "isError": False,
            }

    manager = MultiProviderManager(
        [
            search_tool("brave", "brave_web_search", {"type": "object", "properties": {"query": {}, "count": {}}}),
            search_tool("serpapi", "search", {"type": "object", "properties": {"params": {}}}),
        ]
    )
    brave = await create_default_registry(tmp_path, mcp_manager=manager, web_config=WebConfig(search_providers=["brave"])).run_validated(
        "web_search", {"query": "Brave", "max_results": 3}, ToolExecutionContext(mcp_manager=manager)
    )
    serpapi = await create_default_registry(tmp_path, mcp_manager=manager, web_config=WebConfig(search_providers=["serpapi"])).run_validated(
        "web_search", {"query": "SerpApi", "max_results": 3}, ToolExecutionContext(mcp_manager=manager)
    )

    assert brave.status == ToolStatus.OK
    assert brave.metadata["sources"][0]["url"] == "https://brave.example/result"
    assert manager.call_tool_calls[0] == ("brave", "brave_web_search", {"query": "Brave", "count": 3})
    assert serpapi.status == ToolStatus.OK
    assert serpapi.metadata["sources"][0]["url"] == "https://serpapi.example/result"
    assert manager.call_tool_calls[1] == ("serpapi", "search", {"params": {"q": "SerpApi", "num": 3}})


def test_default_search_chain_includes_all_supported_official_mcp_providers() -> None:
    assert DEFAULT_SEARCH_PROVIDERS == ["tavily", "firecrawl", "exa", "brave", "serpapi"]


def test_keyed_provider_is_skipped_until_its_env_var_is_set(monkeypatch: pytest.MonkeyPatch) -> None:
    manager = SimpleNamespace(config=SimpleNamespace(servers={"brave": SimpleNamespace(disabled=False)}))
    provider = BraveMcpSearchProvider(manager)

    monkeypatch.delenv("BRAVE_API_KEY", raising=False)
    assert not provider.configured()
    monkeypatch.setenv("BRAVE_API_KEY", "test-key")
    assert provider.configured()


@pytest.mark.asyncio
async def test_search_reports_all_provider_attempts_when_every_provider_fails(tmp_path: Path) -> None:
    class FailingManager(FakeMcpManager):
        async def call_tool(self, server: str, name: str, arguments: dict | None = None) -> dict:
            self.call_tool_calls.append((server, name, dict(arguments or {})))
            return {"structuredContent": {"error": f"{server} unavailable", "status": 503}, "isError": False}

    manager = FailingManager([tavily_tool(), exa_tool()])
    config = WebConfig(search_providers=["tavily", "exa"])
    result = await create_default_registry(tmp_path, mcp_manager=manager, web_config=config).run_validated(
        "web_search", {"query": "current topic"}, ToolExecutionContext(mcp_manager=manager)
    )

    assert result.status == ToolStatus.ERROR
    assert [item["provider"] for item in result.metadata["provider_attempts"]] == ["tavily", "exa"]
    assert all(item["error_type"] == "web_provider_error" for item in result.metadata["provider_attempts"])
    assert "tavily: web_provider_error" in result.content
    assert "exa: web_provider_error" in result.content


def test_legacy_single_provider_config_is_loaded_with_migration_diagnostic(tmp_path: Path) -> None:
    home = tmp_path / "home"
    config_path = home / ".agentlab" / "config.toml"
    config_path.parent.mkdir(parents=True)
    config_path.write_text("[web.search]\nprovider = \"tavily\"\n", encoding="utf-8")

    config = load_web_config(tmp_path / "workspace", home=home)

    assert config.search_providers == ["tavily"]
    assert config.diagnostics and "deprecated" in config.diagnostics[0]


@pytest.mark.asyncio
async def test_fetch_writes_full_artifact_and_preview(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from agentlab.tools import web as web_module

    async def fake_fetch(*args, **kwargs):
        return FetchResponse(url="https://example.com/page", status=200, reason="OK", headers={"content-type": "text/html"}, body=(b"<html><main><h1>Page</h1><p>" + b"x" * 400 + b"</p></main></html>"))

    monkeypatch.setattr(web_module, "fetch_public_url", fake_fetch)
    session = SessionRuntime(tmp_path)
    result = await create_default_registry(tmp_path, web_config=WebConfig()).run_validated(
        "web_fetch", {"url": "https://example.com/page"}, ToolExecutionContext(session=session, artifact_session=session, tool_call_id="fetch-1", output_limit=80)
    )
    assert result.status == ToolStatus.OK
    assert result.metadata["artifact_ref"].startswith("artifacts/")
    assert result.metadata["truncated_for_model"] is True
    digest = result.metadata["artifact_ref"].split("/", 1)[1]
    assert "Page" in session.artifacts.read(digest).decode()


@pytest.mark.asyncio
async def test_fetch_uses_effective_network_port_policy(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from agentlab.tools import web as web_module

    captured: dict[str, object] = {}

    async def fake_fetch(*args, **kwargs):
        captured.update(kwargs)
        return FetchResponse(url="https://example.com:8443/page", status=200, reason="OK", headers={"content-type": "text/plain"}, body=b"evidence")

    monkeypatch.setattr(web_module, "fetch_public_url", fake_fetch)
    config = AgentRunConfig(
        shell_config=ShellConfig(network=SandboxNetworkConfig(allowed_domains=("example.com",), allowed_ports=(80, 443, 8443)))
    )
    result = await create_default_registry(tmp_path).run_validated(
        "web_fetch",
        {"url": "https://example.com:8443/page"},
        ToolExecutionContext(run_config=config),
    )

    assert result.status == ToolStatus.OK
    assert captured["allowed_ports"] == (80, 443, 8443)


@pytest.mark.asyncio
async def test_fetch_returns_redirect_approval_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from agentlab.tools import web as web_module

    async def fake_fetch(*args, **kwargs):
        raise WebFetchError("web_redirect_requires_approval", "approval needed", redirect_url="https://other.example/x")

    monkeypatch.setattr(web_module, "fetch_public_url", fake_fetch)
    result = await create_default_registry(tmp_path, web_config=WebConfig()).run_validated("web_fetch", {"url": "https://example.com/x"})
    assert result.status == ToolStatus.ERROR
    assert result.metadata["error_type"] == "redirect_requires_approval"
    assert result.metadata["redirect_url"] == "https://other.example/x"


@pytest.mark.asyncio
async def test_fetch_never_auto_follows_cross_host_redirect_even_when_legacy_allowlist_matches(monkeypatch: pytest.MonkeyPatch) -> None:
    from agentlab.web import fetch as fetch_module

    async def fake_resolve(url: str, **_: object) -> FetchTarget:
        if "origin.example" in url:
            return FetchTarget(url=url, scheme="https", host="origin.example", port=443, path_and_query="/", addresses=("8.8.8.8",))
        return FetchTarget(url=url, scheme="https", host="target.example", port=443, path_and_query="/", addresses=("8.8.4.4",))

    async def fake_request(target: FetchTarget, **_: object) -> FetchResponse:
        return FetchResponse(
            url=target.url,
            status=302,
            reason="Found",
            headers={"location": "https://target.example/docs"},
            body=b"",
        )

    monkeypatch.setattr(fetch_module, "resolve_public_target", fake_resolve)
    monkeypatch.setattr(fetch_module, "_request", fake_request)

    with pytest.raises(WebFetchError) as exc:
        await fetch_public_url("https://origin.example", allowed_hosts=("target.example",), timeout_seconds=1)
    assert exc.value.error_type == "redirect_requires_approval"
    assert exc.value.redirect_url == "https://target.example/docs"


def test_fetch_html_conversion_has_stdlib_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    from agentlab.tools import web as web_module
    original_import = builtins.__import__

    def block_html_deps(name: str, *args: object, **kwargs: object):
        if name in {"bs4", "markdownify"}:
            raise ModuleNotFoundError(name)
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", block_html_deps)
    output = web_module._convert_fetched_content("<html><body><h1>Title</h1><script>bad()</script><p>Hello <a href='https://example.com'>site</a></p></body></html>", "text/html", "markdown")
    assert "# Title" in output and "bad()" not in output and "https://example.com" in output


@pytest.mark.asyncio
async def test_fetch_cache_and_stable_http_failure_categories(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from agentlab.tools import web as web_module

    web_module._FETCH_CACHE.clear()
    web_module._FETCH_CACHE_BYTES = 0
    calls = 0

    async def successful_fetch(*args, **kwargs):
        nonlocal calls
        calls += 1
        return FetchResponse(url="https://cache.example/page", status=200, reason="OK", headers={"content-type": "text/plain"}, body=b"evidence")

    monkeypatch.setattr(web_module, "fetch_public_url", successful_fetch)
    async def safe_cache_target(*args, **kwargs) -> FetchTarget:
        return FetchTarget(
            url="https://cache.example/page",
            scheme="https",
            host="cache.example",
            port=443,
            path_and_query="/page",
            addresses=("8.8.8.8",),
        )

    monkeypatch.setattr(web_module, "resolve_public_target", safe_cache_target)
    registry = create_default_registry(tmp_path)
    first = await registry.run_validated("web_fetch", {"url": "https://cache.example/page"})
    second = await registry.run_validated("web_fetch", {"url": "https://cache.example/page"})
    assert first.metadata["cache_hit"] is False
    assert second.metadata["cache_hit"] is True
    assert calls == 1

    async def forbidden_fetch(*args, **kwargs):
        return FetchResponse(
            url="https://challenge.example/page",
            status=403,
            reason="Forbidden",
            headers={"content-type": "text/html", "server": "cloudflare"},
            body=b"challenge",
        )

    monkeypatch.setattr(web_module, "fetch_public_url", forbidden_fetch)
    failed = await registry.run_validated("web_fetch", {"url": "https://challenge.example/page"})
    assert failed.status == ToolStatus.ERROR
    assert failed.metadata["error_type"] == "bot_challenge"
    assert failed.metadata["http_status"] == 403


@pytest.mark.parametrize(
    ("raw_error", "expected"),
    [
        ("blocked_by_policy", "blocked_by_policy"),
        ("redirect_requires_approval", "redirect_requires_approval"),
        ("timeout", "timeout"),
        ("dns_error", "dns_error"),
        ("tls_error", "tls_error"),
        ("not_found", "not_found"),
        ("rate_limited", "rate_limited"),
        ("bot_challenge", "bot_challenge"),
        ("login_required", "login_required"),
        ("response_too_large", "response_too_large"),
        ("unsupported_content_type", "unsupported_content_type"),
        ("extraction_empty", "extraction_empty"),
    ],
)
def test_fetch_failure_contract_keeps_stable_categories(raw_error: str, expected: str) -> None:
    from agentlab.tools import web as web_module

    result = web_module._fetch_error_result("https://source.example/page", WebFetchError(raw_error, "failure"))

    assert result.status == ToolStatus.ERROR
    assert result.metadata["error_type"] == expected
    assert result.metadata["url"] == "https://source.example/page"
    assert result.metadata["host"] == "source.example"
    assert "recommended_next_action" in result.metadata
