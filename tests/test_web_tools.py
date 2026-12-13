"""Exercise the real tools against a simulated DeepSeek HTTP transport."""

import asyncio
import json

import httpx
import pytest

from agentlab.core.models import AgentRunConfig, UsageInfo
from agentlab.providers.connections import persist_api_key
from agentlab.security.models import PermissionMode
from agentlab.session.session import SessionRuntime
from agentlab.shell.config import SandboxNetworkConfig, ShellConfig
from agentlab.tools import ToolStatus, create_default_registry
from agentlab.tools.base import ToolExecutionContext
from tests.conftest import FakeMcpManager, FakeProvider, FakeTurn

URL = "https://docs.example/page"
SEARCH = {"query": "DeepSeek site:docs.example", "max_results": 3}
FETCH = {"url": URL}


async def test_search_uses_only_official_key_and_minimal_arguments(tmp_path, deepseek_web):
    manager = FakeMcpManager()
    registry = create_default_registry(tmp_path, mcp_manager=manager)
    persist_api_key("deepseek", "test-stored-key")
    deepseek_web.enqueue(results=[
        {"title": "Documentation", "url": URL, "snippet": "short", "summary": "longer summary", "date": "2026-01-01"},
        {"title": "Other", "url": URL + "2", "snippet": "overview", "date": None},
        {"title": "invalid", "url": "file:///invalid"},
    ])
    result = await registry.run_validated("web_search", SEARCH)
    assert result.status == ToolStatus.OK
    request, = deepseek_web.requests
    assert request.method == "POST"
    assert str(request.url) == "https://api.deepseek.com/v1/tools/search"
    assert request.headers["Authorization"] == "Bearer test-stored-key"
    assert json.loads(request.content) == {"query": SEARCH["query"], "count": 3, "need_content": False}
    assert not manager.list_calls and not manager.call_tool_calls
    assert result.metadata["source_count"] == 2
    assert result.metadata["provider"] == "deepseek"
    assert result.metadata["sources"][0]["published_at"] == "2026-01-01"
    assert "longer summary" in result.content and "overview" in result.content
    assert "test-stored-key" not in repr(result)


async def test_search_preview_keeps_a_readable_ref_and_excludes_denied_sources(tmp_path, deepseek_web):
    registry = create_default_registry(tmp_path)
    session = SessionRuntime(tmp_path)
    try:
        ctx = ToolExecutionContext(
            session=session, tool_call_id="search-1", run_config=AgentRunConfig(web_fetch_denied_domains=("private.example",))
        )
        deepseek_web.enqueue(results=[
            {"title": "Excluded", "url": "https://private.example/path"},
            {"title": "Docs", "url": URL, "summary": "a" * 600 + " full result"},
        ])
        result = await registry.run_validated("web_search", {**SEARCH, "max_context_chars": 100}, ctx)
        assert result.truncated and len(result.metadata["model_content"]) <= 100
        ref = result.metadata["artifact_ref"]
        assert ref and ref in result.to_model_content()
        assert result.metadata["source_count"] == 1
        saved = await registry.run_validated("read_artifact", {"ref": ref}, ctx)
        assert saved.status == ToolStatus.OK
        assert URL in saved.content and "full result" in saved.content and "Excluded" not in saved.content
        assert len(deepseek_web.requests) == 1
    finally:
        session.close()


async def test_no_credential_hides_both_tools_and_never_falls_back(tmp_path, deepseek_web):
    registry = create_default_registry(tmp_path, env={"OPENAI_API_KEY": "unrelated"})
    names = {schema["function"]["name"] for schema in registry.schemas(PermissionMode.DEFAULT)}
    assert not names.intersection({"web_search", "web_fetch"})
    for name, args in (("web_search", SEARCH), ("web_fetch", FETCH)):
        result = await registry.run_validated(name, args)
        assert result.status == ToolStatus.ERROR
        assert result.metadata["error_type"] == "web_provider_unavailable"
        assert "DeepSeek" in result.content
    assert not deepseek_web.requests
    persist_api_key("deepseek", "test-new-key")
    names = {schema["function"]["name"] for schema in registry.schemas(PermissionMode.DEFAULT)}
    assert {"web_search", "web_fetch"} <= names


async def test_fetch_uses_snapshot_and_preserves_full_content(tmp_path, deepseek_web):
    env = {"DEEPSEEK_API_KEY": "test-snapshot", "AGENTLAB_CUSTOM_BASE_URL": "https://ignored.example"}
    registry = create_default_registry(tmp_path, env=env)
    env["DEEPSEEK_API_KEY"] = "test-other"
    deepseek_web.enqueue(title="Page", content="# Heading\n" + "内容" * 400)
    session = SessionRuntime(tmp_path)
    try:
        ctx = ToolExecutionContext(session=session, tool_call_id="fetch-1", output_limit=80)
        result = await registry.run_validated("web_fetch", {"url": URL + "#fragment"}, ctx)
        assert result.status == ToolStatus.OK
        request, = deepseek_web.requests
        assert str(request.url) == "https://api.deepseek.com/v1/tools/fetch"
        assert request.method == "POST"
        assert request.headers["Authorization"] == "Bearer test-snapshot"
        assert json.loads(request.content) == FETCH
        assert result.metadata["sources"][0]["title"] == "Page"
        assert result.metadata["artifact_ref"].startswith("artifacts/")
        assert result.metadata["truncated_for_model"]
        digest = result.metadata["artifact_ref"].split("/", 1)[1]
        artifact = session.artifacts.read(digest).decode()
        assert "# Heading" in artifact and "内容" * 400 in artifact
        assert "test-snapshot" not in artifact
        assert "test-snapshot" not in repr(result)
        assert not result.metadata["cache_hit"]
        assert (await registry.run_validated("web_fetch", FETCH)).metadata["cache_hit"]
        assert len(deepseek_web.requests) == 1
        ctx.run_config = AgentRunConfig(web_fetch_denied_domains=("docs.example",))
        assert (await registry.run_validated("web_fetch", FETCH, ctx)).status == ToolStatus.DENIED
        assert len(deepseek_web.requests) == 1
    finally:
        session.close()


async def test_fetch_prompt_uses_current_model_and_fresh_summary_on_cache_hit(tmp_path, deepseek_web):
    registry = create_default_registry(tmp_path)
    deepseek_web.enqueue(title="Page", content="untrusted article " * 50)
    provider = FakeProvider([FakeTurn(content="short answer", usage=UsageInfo(input_tokens=7))])
    ctx = ToolExecutionContext(provider=provider, model="other-model", output_limit=100)
    first = await registry.run_validated("web_fetch", FETCH, ctx)
    assert first.metadata["truncated"]
    second = await registry.run_validated("web_fetch", {**FETCH, "prompt": "Extract the date"}, ctx)
    assert second.metadata["cache_hit"] and second.metadata["summary_used"]
    assert second.metadata["web_summary_usage"]["input_tokens"] == 7
    assert second.content == "short answer"
    assert provider.requests[0]["model"] == "other-model"
    assert provider.requests[0]["tools"] == []
    assert len(deepseek_web.requests) == 1 and json.loads(deepseek_web.requests[0].content) == FETCH


async def test_fetch_cache_is_scoped_bounded_and_expires(tmp_path, deepseek_web, monkeypatch):
    from agentlab.tools import web

    now = 0
    monkeypatch.setattr(web, "monotonic", lambda: now)
    monkeypatch.setattr(web, "FETCH_CACHE_MAX_BYTES", 120)
    for n in range(5):
        deepseek_web.enqueue(title=str(n), content="x" * 60)
    registry = create_default_registry(tmp_path)
    for url in (URL, URL + "2", URL):
        assert not (await registry.run_validated("web_fetch", {"url": url})).metadata["cache_hit"]
    now = web.FETCH_CACHE_TTL_SECONDS + 1
    assert not (await registry.run_validated("web_fetch", FETCH)).metadata["cache_hit"]
    other = create_default_registry(tmp_path)
    assert not (await other.run_validated("web_fetch", FETCH)).metadata["cache_hit"]
    assert len(deepseek_web.requests) == 5


@pytest.mark.parametrize("args", [
    {"query": "   "}, {"query": "搜" * 129}, {"query": "x", "max_results": 51},
    {"query": "x", "search_type": "deep"}, {"query": "x", "livecrawl": "preferred"},
])
async def test_invalid_search_never_sends_request(tmp_path, deepseek_web, args):
    result = await create_default_registry(tmp_path).run_validated("web_search", args)
    assert result.metadata["error_type"] == "validation_error"
    assert not deepseek_web.requests


@pytest.mark.parametrize("url", [
    "http://localhost/a", "http://127.1", "http://[::1]", "https://user:pass@docs.example",
    "file:///private", "https://docs.example:9000", "https://dev.internal/path", "https://test.local",
    "https://nas/share", "https://docs.example/" + "x" * 8192, "https://[invalid",
])
async def test_forbidden_targets_never_leave_the_machine(tmp_path, deepseek_web, url):
    result = await create_default_registry(tmp_path).run_validated("web_fetch", {"url": url})
    assert result.status in (ToolStatus.DENIED, ToolStatus.ERROR)
    assert not deepseek_web.requests


async def test_port_override_and_invalid_legacy_format(tmp_path, deepseek_web):
    config = AgentRunConfig(shell_config=ShellConfig(network=SandboxNetworkConfig(allowed_ports=(8443,))))
    registry = create_default_registry(tmp_path)
    deepseek_web.enqueue(title="sample", content="Markdown")
    result = await registry.run_validated(
        "web_fetch", {"url": "https://docs.example:8443/sample"}, ToolExecutionContext(run_config=config)
    )
    assert result.status == ToolStatus.OK
    invalid = await registry.run_validated("web_fetch", {**FETCH, "format": "html"})
    assert invalid.metadata["error_type"] == "validation_error"
    assert len(deepseek_web.requests) == 1


@pytest.mark.parametrize(("status", "kind", "retryable"), [
    (400, "web_invalid_request", False), (401, "web_provider_auth", False), (402, "web_provider_quota", False),
    (403, "blocked_by_policy", False), (404, "not_found", False), (408, "web_provider_timeout", True),
    (429, "rate_limited", True), (500, "web_provider_error", True), (504, "web_provider_timeout", True),
])
async def test_failures_are_sanitized_without_retries_or_local_fallback(tmp_path, deepseek_web, status, kind, retryable):
    deepseek_web.enqueue(status, error={"message": "sensitive upstream response"})
    result = await create_default_registry(tmp_path).run_validated("web_fetch", FETCH)
    assert result.status == ToolStatus.ERROR
    assert result.metadata["error_type"] == kind
    assert result.metadata["http_status"] == status
    assert result.metadata["quota_error"] == (status == 402)
    assert result.metadata["rate_limited"] == (status == 429)
    assert result.metadata["retryable"] is retryable
    assert "sensitive upstream" not in repr(result) and "test-web-key" not in repr(result)
    assert len(deepseek_web.requests) == 1


async def test_no_redirects_and_empty_or_malformed_responses(tmp_path, deepseek_web):
    registry = create_default_registry(tmp_path)
    deepseek_web.responses.append(httpx.Response(307, headers={"location": URL}))
    deepseek_web.enqueue(title="Empty", content="  ")
    deepseek_web.responses.append(httpx.Response(200, text="malformed private payload"))
    deepseek_web.enqueue(results=[])
    for name, args, kind in [
        ("web_fetch", FETCH, "web_provider_error"), ("web_fetch", FETCH, "extraction_empty"),
        ("web_search", SEARCH, "web_provider_error"),
    ]:
        result = await registry.run_validated(name, args)
        assert result.metadata["error_type"] == kind
        assert "private payload" not in repr(result)
    result = await registry.run_validated("web_search", SEARCH)
    assert result.status == ToolStatus.OK and result.metadata["source_count"] == 0
    assert len(deepseek_web.requests) == 4


async def test_timeout_oversize_and_cancellation(tmp_path, deepseek_web, monkeypatch):
    registry = create_default_registry(tmp_path)
    deepseek_web.responses.append(httpx.ReadTimeout("sensitive exception"))
    result = await registry.run_validated("web_search", SEARCH)
    assert result.metadata["error_type"] == "web_provider_timeout"
    assert "sensitive exception" not in repr(result)
    monkeypatch.setattr("agentlab.web.deepseek.MAX_RESPONSE_BYTES", 100)
    deepseek_web.enqueue(title="Large", content="文" * 100)
    result = await registry.run_validated("web_fetch", FETCH)
    assert result.metadata["error_type"] == "response_too_large"

    started = asyncio.Event()

    async def hanging(request):
        started.set()
        await asyncio.sleep(60)

    deepseek_web.responses.append(hanging)
    task = asyncio.create_task(registry.run_validated("web_fetch", FETCH))
    await asyncio.wait_for(started.wait(), 2)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
