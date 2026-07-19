"""Search-provider contracts and the Tavily MCP adapter."""

from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol

from agentlab.mcp.manager import McpManager, McpToolInfo, render_mcp_result


MAX_SEARCH_RESPONSE_BYTES = 256 * 1024
SEARCH_TIMEOUT_SECONDS = 25


@dataclass(frozen=True, slots=True)
class SourceRecord:
    id: str
    title: str
    url: str
    snippet: str = ""
    published_at: str = ""
    source_tool: str = "web_search"

    def to_dict(self) -> dict[str, str]:
        return {
            "id": self.id,
            "title": self.title,
            "url": self.url,
            "snippet": self.snippet,
            "published_at": self.published_at,
            "source_tool": self.source_tool,
        }


@dataclass(frozen=True, slots=True)
class WebSearchRequest:
    query: str
    max_results: int = 8
    search_type: Literal["auto", "fast", "deep"] = "auto"
    livecrawl: Literal["fallback", "preferred"] = "fallback"
    max_context_chars: int = 10_000


@dataclass(frozen=True, slots=True)
class SearchProviderCapabilities:
    max_results: bool = True
    search_type: bool = False
    livecrawl: bool = False
    max_context_chars: bool = False

    def to_dict(self) -> dict[str, bool]:
        return {
            "max_results": self.max_results,
            "search_type": self.search_type,
            "livecrawl": self.livecrawl,
            "max_context_chars": self.max_context_chars,
        }


@dataclass(slots=True)
class WebSearchResponse:
    provider: str
    sources: list[SourceRecord] = field(default_factory=list)
    answer: str = ""
    raw_content: str = ""
    raw_result: dict[str, Any] = field(default_factory=dict)
    capabilities: SearchProviderCapabilities = field(default_factory=SearchProviderCapabilities)
    error_type: str = ""
    error_message: str = ""
    retryable: bool | None = None
    quota_error: bool = False
    rate_limited: bool = False
    status_code: int | str = ""

    @property
    def ok(self) -> bool:
        return not self.error_type


class SearchProvider(Protocol):
    name: str

    def configured(self) -> bool: ...

    async def search(self, request: WebSearchRequest, *, mcp_lock=None, output_limit: int = MAX_SEARCH_RESPONSE_BYTES) -> WebSearchResponse: ...


class UnavailableSearchProvider:
    """Placeholder used when configuration names an adapter not installed here."""

    def __init__(self, name: str) -> None:
        self.name = name or "unknown"

    def configured(self) -> bool:
        return False

    async def search(self, request: WebSearchRequest, *, mcp_lock=None, output_limit: int = MAX_SEARCH_RESPONSE_BYTES) -> WebSearchResponse:
        return _error(self.name, "web_provider_unavailable", f"Web search provider '{self.name}' is not available in this AgentLab build.")


class TavilyMcpSearchProvider:
    """Translate AgentLab's stable search request into Tavily's discovered schema."""

    name = "tavily"

    def __init__(self, manager: McpManager | None) -> None:
        self.manager = manager

    def configured(self) -> bool:
        if self.manager is None:
            return False
        config = getattr(self.manager, "config", None)
        servers = getattr(config, "servers", None)
        if isinstance(servers, dict):
            server = servers.get(self.name)
            return server is not None and not bool(getattr(server, "disabled", False))
        # Fake managers used in unit tests expose cached tools instead of config.
        return bool(getattr(self.manager, "cached_tool", lambda *_: None)(self.name, "tavily_search"))

    async def search(self, request: WebSearchRequest, *, mcp_lock=None, output_limit: int = MAX_SEARCH_RESPONSE_BYTES) -> WebSearchResponse:
        manager = self.manager
        if manager is None:
            return _error(self.name, "web_provider_unavailable", "Tavily MCP is not configured.")
        tool = await self._tool()
        if tool is None:
            return _error(self.name, "web_provider_unavailable", "Tavily search tool is not configured or could not be discovered.")
        capabilities = _capabilities(tool)
        unsupported = _unsupported_options(request, capabilities)
        if unsupported:
            return _error(
                self.name,
                "web_option_unsupported",
                "Tavily backend does not support requested options: " + ", ".join(unsupported),
                capabilities=capabilities,
            )
        arguments = {"query": request.query}
        if capabilities.max_results:
            arguments["max_results"] = request.max_results
        if request.search_type != "auto":
            arguments["search_depth"] = "advanced" if request.search_type == "deep" else "basic"
        if capabilities.livecrawl and request.livecrawl != "fallback":
            arguments["livecrawl"] = request.livecrawl
        if capabilities.max_context_chars:
            properties = tool.input_schema.get("properties", {}) if isinstance(tool.input_schema, dict) else {}
            if "max_context_chars" in properties:
                arguments["max_context_chars"] = request.max_context_chars
            elif "context_max_characters" in properties:
                arguments["context_max_characters"] = request.max_context_chars
        try:
            async with asyncio.timeout(SEARCH_TIMEOUT_SECONDS):
                if mcp_lock is None:
                    raw = await manager.call_tool(tool.server, tool.name, arguments)
                else:
                    async with mcp_lock:
                        raw = await manager.call_tool(tool.server, tool.name, arguments)
        except TimeoutError:
            return _error(self.name, "web_provider_timeout", f"Tavily call timed out after {SEARCH_TIMEOUT_SECONDS}s", retryable=True, capabilities=capabilities)
        except Exception as exc:
            return _error(self.name, "web_provider_unavailable", _safe_error(exc), retryable=True, capabilities=capabilities)
        raw_bytes = json.dumps(raw, ensure_ascii=False).encode("utf-8", errors="replace")
        if len(raw_bytes) > MAX_SEARCH_RESPONSE_BYTES:
            return _error(self.name, "web_response_too_large", f"Tavily response exceeded {MAX_SEARCH_RESPONSE_BYTES} bytes.", capabilities=capabilities)
        content, _ = render_mcp_result(raw, limit=min(output_limit, MAX_SEARCH_RESPONSE_BYTES))
        payload = _payload(raw, content)
        error = _payload_error(payload, raw)
        if error is not None:
            return _error(self.name, **error, capabilities=capabilities, raw_result=raw, raw_content=content)
        return WebSearchResponse(
            provider=self.name,
            sources=_sources(payload, request.max_results),
            answer=str(payload.get("answer") or "") if isinstance(payload, dict) else "",
            raw_content=content,
            raw_result=raw,
            capabilities=capabilities,
        )

    async def _tool(self) -> McpToolInfo | None:
        assert self.manager is not None
        for name in ("tavily_search", "search"):
            cached = self.manager.cached_tool(self.name, name)
            if cached is not None:
                return cached
        try:
            await self.manager.list_tools(self.name)
        except Exception:
            return None
        for name in ("tavily_search", "search"):
            cached = self.manager.cached_tool(self.name, name)
            if cached is not None:
                return cached
        return None


def create_search_provider(name: str, manager: McpManager | None) -> SearchProvider:
    """Provider registry boundary for future Exa/Parallel adapters."""

    normalized = str(name or "").strip().lower()
    if normalized == "tavily":
        return TavilyMcpSearchProvider(manager)
    return UnavailableSearchProvider(normalized)


def _capabilities(tool: McpToolInfo) -> SearchProviderCapabilities:
    properties = tool.input_schema.get("properties") if isinstance(tool.input_schema, dict) else None
    if not isinstance(properties, dict) or not properties:
        return SearchProviderCapabilities(max_results=True, search_type=True, livecrawl=True, max_context_chars=False)
    return SearchProviderCapabilities(
        max_results="max_results" in properties,
        search_type="search_depth" in properties,
        livecrawl="livecrawl" in properties,
        max_context_chars="max_context_chars" in properties or "context_max_characters" in properties,
    )


def _unsupported_options(request: WebSearchRequest, capabilities: SearchProviderCapabilities) -> list[str]:
    unsupported: list[str] = []
    if request.max_results != 8 and not capabilities.max_results:
        unsupported.append("max_results")
    if request.search_type != "auto" and not capabilities.search_type:
        unsupported.append("search_type")
    if request.livecrawl != "fallback" and not capabilities.livecrawl:
        unsupported.append("livecrawl")
    if request.max_context_chars != 10_000 and not capabilities.max_context_chars:
        unsupported.append("max_context_chars")
    return unsupported


def _payload(raw: dict[str, Any], content: str) -> Any:
    structured = raw.get("structuredContent") if isinstance(raw, dict) else None
    if structured not in (None, {}):
        return structured
    if isinstance(raw, dict):
        texts = [str(item.get("text") or "") for item in raw.get("content") or [] if isinstance(item, dict) and item.get("type") == "text"]
        if texts:
            try:
                return json.loads(texts[0])
            except json.JSONDecodeError:
                return {"text": texts[0]}
    try:
        return json.loads(content)
    except json.JSONDecodeError:
        return {"text": content}


def _sources(payload: Any, limit: int) -> list[SourceRecord]:
    results = payload.get("results") if isinstance(payload, dict) else None
    if not isinstance(results, list):
        return []
    sources: list[SourceRecord] = []
    for index, item in enumerate(results[:limit], start=1):
        if not isinstance(item, dict):
            continue
        url = str(item.get("url") or "").strip()
        if not url:
            continue
        sources.append(
            SourceRecord(
                id=f"S{index}",
                title=str(item.get("title") or url).strip(),
                url=url,
                snippet=" ".join(str(item.get("content") or item.get("snippet") or "").split())[:700],
                published_at=str(item.get("published_date") or item.get("published_at") or item.get("date") or "").strip(),
            )
        )
    return sources


def _payload_error(payload: Any, raw: dict[str, Any]) -> dict[str, Any] | None:
    data = payload if isinstance(payload, dict) else {}
    status = data.get("status") or raw.get("status") or raw.get("mcp_error_status")
    try:
        status_code = int(status)
    except (TypeError, ValueError):
        status_code = 0
    detail = data.get("detail")
    detail_text = str(detail.get("error") or detail.get("message") or "") if isinstance(detail, dict) else str(detail or "")
    message = " ".join(str(part) for part in (data.get("error"), detail_text) if part).strip()
    lower = message.lower()
    if not raw.get("isError") and not message and status_code < 400:
        return None
    quota = status_code in {402, 429, 432} or any(token in lower for token in ("quota", "usage limit", "plan limit"))
    rate_limited = status_code == 429 or "rate limit" in lower or "too many requests" in lower
    return {
        "error_type": "web_provider_quota" if quota else "web_provider_error",
        "message": message or "Tavily returned an error.",
        "retryable": False if quota else None,
        "quota_error": quota,
        "rate_limited": rate_limited,
        "status_code": status_code or str(status or ""),
    }


def _error(
    provider: str,
    error_type: str,
    message: str,
    *,
    retryable: bool | None = None,
    quota_error: bool = False,
    rate_limited: bool = False,
    status_code: int | str = "",
    capabilities: SearchProviderCapabilities | None = None,
    raw_result: dict[str, Any] | None = None,
    raw_content: str = "",
) -> WebSearchResponse:
    return WebSearchResponse(
        provider=provider,
        raw_result=raw_result or {},
        raw_content=raw_content,
        capabilities=capabilities or SearchProviderCapabilities(),
        error_type=error_type,
        error_message=message[:500],
        retryable=retryable,
        quota_error=quota_error,
        rate_limited=rate_limited,
        status_code=status_code,
    )


def _safe_error(exc: Exception) -> str:
    return " ".join(str(exc).split())[:500] or exc.__class__.__name__
