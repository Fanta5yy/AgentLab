"""Read-only web research tools with AgentLab-owned product boundaries."""

from __future__ import annotations

import asyncio
import html
import json
from dataclasses import dataclass
from html.parser import HTMLParser
from typing import Any, Literal
from urllib.error import HTTPError, URLError
from urllib.parse import urlparse
from urllib.request import Request, urlopen

from pydantic import AnyUrl, BaseModel, ConfigDict, Field

from agentlab.mcp.manager import McpManager, McpToolInfo, render_mcp_result
from agentlab.permissions import ToolCapability
from agentlab.tools.artifacts import preview_with_artifact
from agentlab.tools.base import Tool, ToolAnnotations, ToolExecutionContext, ToolResult, ToolStatus

MAX_SEARCH_RESULTS = 20
DEFAULT_SEARCH_RESULTS = 8
MAX_SEARCH_CONTEXT_CHARS = 50_000
DEFAULT_SEARCH_CONTEXT_CHARS = 10_000
MAX_SEARCH_RESPONSE_BYTES = 256 * 1024
SEARCH_TIMEOUT_SECONDS = 25
MAX_FETCH_RESPONSE_BYTES = 5 * 1024 * 1024
DEFAULT_FETCH_TIMEOUT_SECONDS = 30
MAX_FETCH_TIMEOUT_SECONDS = 120


@dataclass(slots=True)
class WebResearchBudget:
    """Legacy per-run usage tracker for web tools.

    The max_* fields are retained for telemetry/backward compatibility only.
    They no longer gate tool execution.
    """

    max_searches: int = 1
    max_fetches: int = 2
    searches: int = 0
    fetches: int = 0

    def allow_search(self) -> bool:
        return True

    def allow_fetch(self) -> bool:
        return True

    def record_search(self) -> None:
        self.searches += 1

    def record_fetch(self) -> None:
        self.fetches += 1

    def metadata(self) -> dict[str, int]:
        return {
            "web_searches": self.searches,
            "web_fetches": self.fetches,
            "web_search_limit": self.max_searches,
            "web_fetch_limit": self.max_fetches,
        }


class WebSearchArgs(BaseModel):
    model_config = ConfigDict(extra="ignore")

    query: str = Field(min_length=1)
    max_results: int = Field(default=DEFAULT_SEARCH_RESULTS, ge=1, le=MAX_SEARCH_RESULTS)
    search_type: Literal["auto", "fast", "deep"] = "auto"
    livecrawl: Literal["fallback", "preferred"] = "fallback"
    max_context_chars: int = Field(default=DEFAULT_SEARCH_CONTEXT_CHARS, ge=1, le=MAX_SEARCH_CONTEXT_CHARS)


class WebFetchArgs(BaseModel):
    model_config = ConfigDict(extra="ignore")

    url: AnyUrl
    format: Literal["markdown", "text", "html"] = "markdown"
    timeout_seconds: int = Field(default=DEFAULT_FETCH_TIMEOUT_SECONDS, ge=1, le=MAX_FETCH_TIMEOUT_SECONDS)


class WebSearchTool(Tool[WebSearchArgs]):
    name = "web_search"
    description = (
        "Search the public web for current external information. "
        "Optional controls support result count, search_type, livecrawl, and model context size."
    )
    args_model = WebSearchArgs
    annotations = ToolAnnotations(
        read_only=True,
        side_effects=False,
        capabilities=(ToolCapability.READ_WORKSPACE,),
        permission_subject="web_search",
        plan_safe=True,
    )

    def __init__(self, manager: McpManager | None = None) -> None:
        self.manager = manager

    async def run(self, args: WebSearchArgs, ctx: ToolExecutionContext) -> ToolResult:
        budget = _budget(ctx, default_searches=1, default_fetches=2)
        manager = ctx.mcp_manager or self.manager
        tool = await _tavily_tool(manager, ("tavily_search", "search"))
        if tool is None or manager is None:
            return _missing_tavily_result("web_search", budget)
        budget.record_search()
        mcp_args = _tavily_search_args(tool, args)
        result = await _call_tavily_backend(manager, tool, mcp_args, ctx)
        payload = _extract_payload(result)
        web_error = _web_error_metadata(result, payload)
        if web_error:
            metadata = dict(result.metadata)
            metadata.update(_web_metadata("search", budget, []))
            metadata.update(_search_option_metadata(args))
            metadata.update({"query": args.query, "raw_tool": tool.direct_name, **web_error})
            content = _web_error_content("web_search", args.query, web_error)
            metadata["model_content"] = content
            return ToolResult(ToolStatus.ERROR, content, metadata)
        sources = _sources_from_search_payload(payload, max_results=args.max_results)
        metadata = dict(result.metadata)
        metadata.update(_web_metadata("search", budget, sources))
        metadata.update(_search_option_metadata(args))
        metadata.update({"query": args.query, "raw_tool": tool.direct_name})
        model_content = _search_model_content(args.query, payload, sources, max_chars=args.max_context_chars)
        if model_content:
            metadata["model_content"] = model_content
        content = _render_web_content("Web search", result.content, sources)
        return ToolResult(result.status, content, metadata)


class WebFetchTool(Tool[WebFetchArgs]):
    name = "web_fetch"
    description = "Fetch content from one HTTP or HTTPS URL and return text, markdown, or HTML. Markdown is the default."
    args_model = WebFetchArgs
    annotations = ToolAnnotations(
        read_only=True,
        side_effects=False,
        capabilities=(ToolCapability.READ_WORKSPACE,),
        permission_subject="web_fetch",
        plan_safe=True,
    )

    def __init__(self, manager: McpManager | None = None) -> None:
        self.manager = manager

    async def run(self, args: WebFetchArgs, ctx: ToolExecutionContext) -> ToolResult:
        budget = _budget(ctx, default_searches=1, default_fetches=2)
        budget.record_fetch()
        url = str(args.url)
        if not _is_http_url(url):
            return _fetch_error_result(url, "invalid_url", "URL must use http:// or https://", budget)
        try:
            output, content_type = await _fetch_url(url, args.format, timeout_seconds=args.timeout_seconds)
        except _WebFetchError as exc:
            return _fetch_error_result(url, exc.error_type, exc.message, budget, content_type=exc.content_type)
        source = _source_record(1, title=url, url=url, snippet=output[:700], source_tool="web_fetch")
        full_content = f"url: {url}\ncontent_type: {content_type or 'unknown'}\nformat: {args.format}\n\n{output}"
        metadata = {
            **_web_metadata("fetch", budget, [source], backend="direct_http"),
            "url": url,
            "content_type": content_type,
            "format": args.format,
            "timeout_seconds": args.timeout_seconds,
            "full_char_count": len(full_content),
            "full_sha256": "",
        }
        preview, metadata = preview_with_artifact(ctx=ctx, tool_name=self.name, full_content=full_content, metadata=metadata)
        metadata["model_content"] = _fetch_model_content(url, preview, bool(metadata.get("truncated_for_model")))
        return ToolResult(ToolStatus.OK, preview, metadata)


async def _tavily_tool(manager: McpManager | None, names: tuple[str, ...]) -> McpToolInfo | None:
    if manager is None:
        return None
    for name in names:
        cached = manager.cached_tool("tavily", name)
        if cached is not None:
            return cached
    try:
        await manager.list_tools("tavily")
    except Exception:
        return None
    for name in names:
        cached = manager.cached_tool("tavily", name)
        if cached is not None:
            return cached
    return None


def _budget(ctx: ToolExecutionContext, *, default_searches: int, default_fetches: int) -> WebResearchBudget:
    if isinstance(ctx.web_budget, WebResearchBudget):
        return ctx.web_budget
    return WebResearchBudget(default_searches, default_fetches)


def _tavily_search_args(tool: McpToolInfo, args: WebSearchArgs) -> dict[str, Any]:
    mcp_args: dict[str, Any] = {"query": args.query}
    if _schema_supports(tool, "max_results"):
        mcp_args["max_results"] = args.max_results
    if _schema_supports(tool, "search_depth") and args.search_type != "auto":
        mcp_args["search_depth"] = "advanced" if args.search_type == "deep" else "basic"
    return mcp_args


def _schema_supports(tool: McpToolInfo, field: str) -> bool:
    properties = tool.input_schema.get("properties")
    if not isinstance(properties, dict) or not properties:
        return True
    return field in properties


async def _call_tavily_backend(manager: McpManager, tool: McpToolInfo, arguments: dict[str, Any], ctx: ToolExecutionContext) -> ToolResult:
    try:
        async with asyncio.timeout(SEARCH_TIMEOUT_SECONDS):
            if ctx.mcp_lock is not None:
                async with ctx.mcp_lock:
                    data = await _manager_call_tool(manager, tool, arguments)
            else:
                data = await _manager_call_tool(manager, tool, arguments)
    except TimeoutError:
        content = f"Tavily backend call timed out after {SEARCH_TIMEOUT_SECONDS}s"
        metadata = _tavily_metadata(tool, error_type="web_backend_timeout")
        metadata.update({"retryable": True, "model_content": content})
        return ToolResult(ToolStatus.ERROR, content, metadata)
    except Exception as exc:
        content = f"Tavily backend call failed: {_safe_error(exc)}"
        return ToolResult(ToolStatus.ERROR, content, _tavily_metadata(tool, error_type="tool_error"))
    raw_bytes = json.dumps(data, ensure_ascii=False).encode("utf-8", errors="replace")
    if len(raw_bytes) > MAX_SEARCH_RESPONSE_BYTES:
        content = f"Tavily backend response exceeded {MAX_SEARCH_RESPONSE_BYTES} bytes."
        metadata = _tavily_metadata(tool, error_type="web_response_too_large")
        metadata.update({"raw_result": {}, "truncated": True, "retryable": False, "model_content": content})
        return ToolResult(ToolStatus.ERROR, content, metadata)
    content, truncated = render_mcp_result(data, limit=min(ctx.output_limit, MAX_SEARCH_RESPONSE_BYTES))
    metadata = _tavily_metadata(tool)
    metadata.update({"raw_result": data, "truncated": truncated})
    status = ToolStatus.ERROR if data.get("isError") else ToolStatus.OK
    return ToolResult(status, content, metadata)


async def _manager_call_tool(manager: McpManager, tool: McpToolInfo, arguments: dict[str, Any]) -> dict[str, Any]:
    return await manager.call_tool(tool.server, tool.name, arguments)


def _tavily_metadata(tool: McpToolInfo, *, error_type: str | None = None) -> dict[str, Any]:
    return {
        "mcp": True,
        "mcp_server": tool.server,
        "mcp_tool": tool.name,
        "mcp_direct_name": tool.direct_name,
        "mcp_scope": tool.scope,
        "mcp_transport": tool.transport,
        "mcp_config_path": tool.config_path,
        "mcp_read_only": tool.read_only,
        "mcp_plan_safe": tool.plan_safe,
        "mcp_destructive": tool.destructive,
        "error_type": error_type,
    }


def _search_option_metadata(args: WebSearchArgs) -> dict[str, Any]:
    return {
        "max_results": args.max_results,
        "search_type": args.search_type,
        "livecrawl": args.livecrawl,
        "max_context_chars": args.max_context_chars,
        "request_timeout_seconds": SEARCH_TIMEOUT_SECONDS,
    }


def _missing_tavily_result(tool_name: str, budget: WebResearchBudget) -> ToolResult:
    content = (
        f"{tool_name} is unavailable because the internal Tavily MCP backend is not configured or could not be discovered. "
        "Use existing evidence or ask the user to configure Tavily MCP/TAVILY_API_KEY."
    )
    return ToolResult(
        ToolStatus.ERROR,
        content,
        {
            "error_type": "web_backend_unavailable",
            "web": True,
            "backend": "tavily",
            "retryable": False,
            "recommended_next_action": "Use existing evidence or ask the user to configure Tavily MCP/TAVILY_API_KEY.",
            **budget.metadata(),
            "model_content": content,
        },
    )


def _extract_payload(result: ToolResult) -> Any:
    raw = result.metadata.get("raw_result")
    texts = []
    if isinstance(raw, dict):
        structured = raw.get("structuredContent")
        if structured not in (None, {}):
            return structured
        texts = [str(item.get("text") or "") for item in raw.get("content") or [] if isinstance(item, dict) and item.get("type") == "text"]
    if texts:
        try:
            return json.loads(texts[0])
        except json.JSONDecodeError:
            return {"text": texts[0]}
    try:
        return json.loads(result.content)
    except json.JSONDecodeError:
        return {"text": result.content}


def _sources_from_search_payload(payload: Any, *, max_results: int) -> list[dict[str, str]]:
    data = payload if isinstance(payload, dict) else {}
    results = data.get("results")
    if not isinstance(results, list):
        return []
    sources = []
    for index, item in enumerate(results[:max_results], start=1):
        if not isinstance(item, dict):
            continue
        url = str(item.get("url") or "").strip()
        if not url:
            continue
        title = str(item.get("title") or url).strip()
        snippet = " ".join(str(item.get("content") or item.get("snippet") or "").split())
        published = str(item.get("published_date") or item.get("published_at") or item.get("date") or "").strip()
        sources.append(_source_record(index, title=title, url=url, snippet=snippet[:700], published_at=published, source_tool="web_search"))
    return sources


def _source_record(index: int, *, title: str, url: str, snippet: str = "", published_at: str = "", source_tool: str) -> dict[str, str]:
    return {
        "id": f"S{index}",
        "title": title,
        "url": url,
        "snippet": snippet,
        "published_at": published_at,
        "source_tool": source_tool,
    }


def _web_metadata(action: str, budget: WebResearchBudget, sources: list[dict[str, str]], *, backend: str = "tavily") -> dict[str, Any]:
    return {
        "web": True,
        "web_action": action,
        "backend": backend,
        "sources": sources,
        "source_count": len(sources),
        "quota_error": False,
        "rate_limited": False,
        **budget.metadata(),
    }


def _web_error_metadata(result: ToolResult, payload: Any) -> dict[str, Any]:
    data = payload if isinstance(payload, dict) else {}
    status = data.get("status") or result.metadata.get("mcp_error_status")
    try:
        status_code = int(status)
    except (TypeError, ValueError):
        status_code = 0
    error = str(data.get("error") or result.metadata.get("mcp_error_message") or "").strip()
    detail = data.get("detail")
    detail_text = ""
    if isinstance(detail, dict):
        detail_text = str(detail.get("error") or detail.get("message") or "")
    elif detail is not None:
        detail_text = str(detail)
    text = " ".join(part for part in (error, detail_text) if part).strip()
    lower = text.lower()
    if result.status != ToolStatus.ERROR and not error and status_code < 400:
        return {}
    quota_error = bool(result.metadata.get("quota_error")) or status_code in {402, 429, 432} or "usage limit" in lower or "quota" in lower or "plan" in lower
    rate_limited = bool(result.metadata.get("rate_limited")) or status_code == 429 or "rate limit" in lower or "too many requests" in lower
    message = text or result.content or "Tavily returned an error."
    return {
        "error_type": "web_quota_exceeded" if quota_error else str(result.metadata.get("error_type") or "web_backend_error"),
        "web_error_status": status_code or status,
        "web_error_message": message[:500],
        "quota_error": quota_error,
        "rate_limited": rate_limited,
        "retryable": False if quota_error else result.metadata.get("retryable"),
        "recommended_next_action": "Use existing sources and explain that Tavily quota or plan limits prevented deeper research." if quota_error else "Use existing evidence or try a narrower query later.",
    }


def _web_error_content(tool_name: str, target: str, metadata: dict[str, Any]) -> str:
    status = metadata.get("web_error_status") or "unknown"
    message = metadata.get("web_error_message") or "Tavily returned an error."
    next_action = metadata.get("recommended_next_action") or "Use existing evidence instead of retrying the same request."
    return f"{tool_name} failed via Tavily backend (status={status}) for {target}: {message}\n{next_action}"


def _search_model_content(query: str, payload: Any, sources: list[dict[str, str]], *, max_chars: int) -> str:
    lines = [f"query: {query}"]
    if isinstance(payload, dict) and payload.get("answer"):
        lines.append("answer: " + str(payload.get("answer"))[:1200])
    if sources:
        lines.append("sources:")
        for source in sources:
            line = f"{source['id']}. {source['title']} - {source['url']}"
            if source.get("published_at"):
                line += f" ({source['published_at']})"
            lines.append(line)
            if source.get("snippet"):
                lines.append(f"   snippet: {source['snippet'][:500]}")
    lines.append("Use these sources for a concise answer. For broader or multi-source research, delegate Agent(agent='research').")
    return "\n".join(lines)[:max_chars]


def _fetch_model_content(url: str, text: str, truncated: bool) -> str:
    suffix = "\n[truncated_for_model]" if truncated else ""
    return f"url: {url}\ncontent:\n{text[:8000]}{suffix}"


def _render_web_content(prefix: str, fallback: str, sources: list[dict[str, str]]) -> str:
    if not sources:
        return fallback
    lines = [f"{prefix} sources:"]
    for source in sources:
        lines.append(f"- {source['id']} {source['title']} {source['url']}")
        if source.get("snippet"):
            lines.append(f"  {source['snippet'][:300]}")
    return "\n".join(lines)


def _is_http_url(url: str) -> bool:
    scheme = urlparse(url).scheme.lower()
    return scheme in {"http", "https"}


class _WebFetchError(Exception):
    def __init__(self, error_type: str, message: str, *, content_type: str = "") -> None:
        super().__init__(message)
        self.error_type = error_type
        self.message = message
        self.content_type = content_type


async def _fetch_url(url: str, output_format: str, *, timeout_seconds: int) -> tuple[str, str]:
    headers = {
        "User-Agent": "AgentLab/0.1 (+https://github.com/agentlab)",
        "Accept": _accept_header(output_format),
        "Accept-Language": "en-US,en;q=0.9",
    }
    try:
        return await asyncio.to_thread(_fetch_url_sync, url, output_format, timeout_seconds=timeout_seconds, headers=headers)
    except _WebFetchError:
        raise
    except TimeoutError as exc:
        raise _WebFetchError("timeout", f"Request timed out after {timeout_seconds}s") from exc
    except OSError as exc:
        raise _WebFetchError("http_error", _safe_error(exc)) from exc


def _fetch_url_sync(url: str, output_format: str, *, timeout_seconds: int, headers: dict[str, str]) -> tuple[str, str]:
    request = Request(url, headers=headers, method="GET")
    try:
        with urlopen(request, timeout=timeout_seconds) as response:
            status = int(getattr(response, "status", 200) or 200)
            if status < 200 or status >= 300:
                raise _WebFetchError("http_status_error", f"HTTP status {status}")
            content_type = response.headers.get("content-type", "")
            mime = _mime_from(content_type)
            if _is_image_mime(mime):
                raise _WebFetchError("unsupported_content_type", f"Unsupported fetched image content type: {mime}", content_type=content_type)
            if not _is_textual_mime(mime):
                raise _WebFetchError("unsupported_content_type", f"Unsupported fetched file content type: {mime or 'unknown'}", content_type=content_type)
            body = bytearray()
            while True:
                chunk = response.read(64 * 1024)
                if not chunk:
                    break
                if len(body) + len(chunk) > MAX_FETCH_RESPONSE_BYTES:
                    raise _WebFetchError("response_too_large", f"Response too large: exceeds {MAX_FETCH_RESPONSE_BYTES} bytes", content_type=content_type)
                body.extend(chunk)
            content = _decode_body(bytes(body), content_type)
            return _convert_fetched_content(content, content_type, output_format), content_type
    except HTTPError as exc:
        raise _WebFetchError("http_status_error", f"HTTP status {exc.code}") from exc
    except URLError as exc:
        reason = getattr(exc, "reason", exc)
        if isinstance(reason, TimeoutError):
            raise _WebFetchError("timeout", f"Request timed out after {timeout_seconds}s") from exc
        raise _WebFetchError("http_error", _safe_error(exc)) from exc


def _accept_header(output_format: str) -> str:
    if output_format == "markdown":
        return "text/markdown;q=1.0, text/x-markdown;q=0.9, text/plain;q=0.8, text/html;q=0.7, */*;q=0.1"
    if output_format == "text":
        return "text/plain;q=1.0, text/markdown;q=0.9, text/html;q=0.8, */*;q=0.1"
    if output_format == "html":
        return "text/html;q=1.0, application/xhtml+xml;q=0.9, text/plain;q=0.8, text/markdown;q=0.7, */*;q=0.1"
    return "*/*"


def _mime_from(content_type: str) -> str:
    return content_type.split(";", 1)[0].strip().lower()


def _is_image_mime(mime: str) -> bool:
    return mime.startswith("image/")


def _is_textual_mime(mime: str) -> bool:
    return (
        not mime
        or mime.startswith("text/")
        or mime == "application/json"
        or mime.endswith("+json")
        or mime == "application/xml"
        or mime.endswith("+xml")
        or mime in {"application/javascript", "application/x-javascript"}
    )


def _decode_body(body: bytes, content_type: str) -> str:
    charset = "utf-8"
    for part in content_type.split(";")[1:]:
        key, _, value = part.strip().partition("=")
        if key.lower() == "charset" and value.strip():
            charset = value.strip()
            break
    return body.decode(charset, errors="replace")


def _convert_fetched_content(content: str, content_type: str, output_format: str) -> str:
    if "text/html" not in content_type.lower():
        return content
    if output_format == "html":
        return content
    try:
        from bs4 import BeautifulSoup
        from markdownify import markdownify as html_to_markdown
    except ModuleNotFoundError:
        return _fallback_html_to_text(content) if output_format == "text" else _fallback_html_to_markdown(content)
    soup = BeautifulSoup(content, "html.parser")
    for tag in soup(["script", "style", "meta", "link", "noscript", "iframe", "object", "embed"]):
        tag.decompose()
    if output_format == "text":
        return soup.get_text("\n", strip=True)
    return html_to_markdown(str(soup), heading_style="ATX").strip()


class _HTMLTextExtractor(HTMLParser):
    def __init__(self, *, markdown: bool = False) -> None:
        super().__init__(convert_charrefs=True)
        self.markdown = markdown
        self.parts: list[str] = []
        self.skip_depth = 0
        self.href_stack: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        tag = tag.lower()
        if self.skip_depth or tag in {"script", "style", "noscript", "iframe", "object", "embed"}:
            self.skip_depth += 1
            return
        if tag in {"p", "div", "section", "article", "header", "footer", "br"}:
            self._newline()
        elif tag in {"h1", "h2", "h3", "h4", "h5", "h6"}:
            self._newline()
            if self.markdown:
                self.parts.append("#" * int(tag[1]) + " ")
        elif tag == "li":
            self._newline()
            self.parts.append("- " if self.markdown else "")
        elif tag == "a" and self.markdown:
            href = next((value or "" for name, value in attrs if name.lower() == "href"), "")
            self.href_stack.append(href)

    def handle_endtag(self, tag: str) -> None:
        tag = tag.lower()
        if self.skip_depth:
            self.skip_depth -= 1
            return
        if tag == "a" and self.markdown and self.href_stack:
            href = self.href_stack.pop()
            if href:
                self.parts.append(f" ({href})")
        if tag in {"p", "div", "section", "article", "header", "footer", "li", "h1", "h2", "h3", "h4", "h5", "h6"}:
            self._newline()

    def handle_data(self, data: str) -> None:
        if self.skip_depth:
            return
        text = " ".join(html.unescape(data).split())
        if text:
            if self.parts and self.parts[-1] and not self.parts[-1].endswith(("\n", " ", "# ", "- ")):
                self.parts.append(" ")
            self.parts.append(text)

    def _newline(self) -> None:
        if not self.parts or self.parts[-1].endswith("\n\n"):
            return
        if self.parts[-1].endswith("\n"):
            self.parts.append("\n")
        else:
            self.parts.append("\n\n")

    def output(self) -> str:
        text = "".join(self.parts)
        lines = [" ".join(line.split()) for line in text.splitlines()]
        compact: list[str] = []
        blank = False
        for line in lines:
            if not line:
                if not blank and compact:
                    compact.append("")
                blank = True
                continue
            compact.append(line)
            blank = False
        return "\n".join(compact).strip()


def _fallback_html_to_text(content: str) -> str:
    parser = _HTMLTextExtractor(markdown=False)
    parser.feed(content)
    parser.close()
    return parser.output()


def _fallback_html_to_markdown(content: str) -> str:
    parser = _HTMLTextExtractor(markdown=True)
    parser.feed(content)
    parser.close()
    return parser.output()


def _fetch_error_result(url: str, error_type: str, message: str, budget: WebResearchBudget, *, content_type: str = "") -> ToolResult:
    content = f"web_fetch failed for {url}: {message}"
    return ToolResult(
        ToolStatus.ERROR,
        content,
        {
            **_web_metadata("fetch", budget, [], backend="direct_http"),
            "url": url,
            "content_type": content_type,
            "error_type": error_type,
            "retryable": error_type in {"timeout", "http_error"},
            "recommended_next_action": "Use existing evidence, try a narrower source URL, or ask the user for a source.",
            "model_content": content,
        },
    )


def _safe_error(exc: Exception) -> str:
    text = " ".join(str(exc).split())
    return text[:500] or exc.__class__.__name__
