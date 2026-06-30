"""Read-only web research tools backed by Tavily MCP."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

from pydantic import AnyUrl, BaseModel, Field, field_validator

from agentlab.mcp.manager import McpManager, McpToolInfo, render_mcp_result
from agentlab.permissions import ToolCapability
from agentlab.tools.base import Tool, ToolAnnotations, ToolExecutionContext, ToolResult, ToolStatus
from agentlab.tools.mcp import call_mcp_tool


@dataclass(slots=True)
class WebResearchBudget:
    """Per-run web budget shared by web tools in one agent loop."""

    max_searches: int = 1
    max_fetches: int = 2
    searches: int = 0
    fetches: int = 0

    def allow_search(self) -> bool:
        return self.searches < self.max_searches

    def allow_fetch(self) -> bool:
        return self.fetches < self.max_fetches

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
    query: str = Field(min_length=1)
    max_results: int = Field(default=5, ge=1, le=10)
    recency_days: int | None = Field(default=None, ge=1, le=3650)
    allowed_domains: list[str] = Field(default_factory=list)
    blocked_domains: list[str] = Field(default_factory=list)

    @field_validator("allowed_domains", "blocked_domains")
    @classmethod
    def clean_domains(cls, value: list[str]) -> list[str]:
        return [str(item).strip().lower() for item in value if str(item).strip()]


class WebFetchArgs(BaseModel):
    url: AnyUrl
    max_content_tokens: int = Field(default=6000, ge=500, le=20000)
    summary_only: bool = True


class WebSearchTool(Tool[WebSearchArgs]):
    name = "web_search"
    description = "Search the public web for current external information. Prefer this for quick lookup; delegate broader research to Agent(agent='research')."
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
        if not budget.allow_search():
            return _budget_result("web_search", budget, "Use existing sources or delegate a focused Agent(agent='research') task instead of continuing to search.")
        manager = ctx.mcp_manager or self.manager
        tool = await _tavily_tool(manager, ("tavily_search", "search"))
        if tool is None or manager is None:
            return _missing_tavily_result("web_search", budget)
        budget.record_search()
        mcp_args: dict[str, Any] = {
            "query": args.query,
            "max_results": args.max_results,
        }
        if args.recency_days is not None:
            mcp_args.update(_tavily_recency_args(tool, args.recency_days))
        if args.allowed_domains:
            mcp_args["include_domains"] = args.allowed_domains
        if args.blocked_domains:
            mcp_args["exclude_domains"] = args.blocked_domains
        result = await call_mcp_tool(manager, tool, mcp_args, ctx)
        payload = _extract_payload(result)
        web_error = _web_error_metadata(result, payload)
        if web_error:
            metadata = dict(result.metadata)
            metadata.update(_web_metadata("search", budget, []))
            metadata.update({"query": args.query, "raw_tool": tool.direct_name, **web_error})
            content = _web_error_content("web_search", args.query, web_error)
            metadata["model_content"] = content
            return ToolResult(ToolStatus.ERROR, content, metadata)
        sources = _sources_from_search_payload(payload)
        metadata = dict(result.metadata)
        metadata.update(_web_metadata("search", budget, sources))
        metadata.update({"query": args.query, "raw_tool": tool.direct_name})
        model_content = _search_model_content(args.query, payload, sources)
        if model_content:
            metadata["model_content"] = model_content
        content = _render_web_content("Web search", result.content, sources)
        return ToolResult(result.status, content, metadata)


class WebFetchTool(Tool[WebFetchArgs]):
    name = "web_fetch"
    description = "Fetch and extract text from one public URL. Use after the user provides a URL or web_search returns a relevant source."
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
        if not budget.allow_fetch():
            return _budget_result("web_fetch", budget, "Use the existing fetched pages or delegate a focused Agent(agent='research') task instead of fetching more pages.")
        manager = ctx.mcp_manager or self.manager
        tool = await _tavily_tool(manager, ("tavily_extract", "extract"))
        if tool is None or manager is None:
            return _missing_tavily_result("web_fetch", budget)
        budget.record_fetch()
        url = str(args.url)
        mcp_args = {"urls": [url], "extract_depth": "basic" if args.summary_only else "advanced"}
        result = await call_mcp_tool(manager, tool, mcp_args, ctx)
        payload = _extract_payload(result)
        web_error = _web_error_metadata(result, payload)
        if web_error:
            metadata = dict(result.metadata)
            metadata.update(_web_metadata("fetch", budget, []))
            metadata.update({"url": url, "raw_tool": tool.direct_name, **web_error})
            content = _web_error_content("web_fetch", url, web_error)
            metadata["model_content"] = content
            return ToolResult(ToolStatus.ERROR, content, metadata)
        extracted = _extract_fetch_text(payload)
        truncated_text, truncated = _truncate_to_token_budget(extracted, args.max_content_tokens)
        source = _source_record(1, title=_fetch_title(payload) or url, url=url, snippet=truncated_text[:700], source_tool="web_fetch")
        metadata = dict(result.metadata)
        metadata.update(_web_metadata("fetch", budget, [source]))
        metadata.update({"url": url, "raw_tool": tool.direct_name, "truncated": truncated or result.truncated})
        metadata["model_content"] = _fetch_model_content(url, truncated_text, metadata["truncated"])
        content = truncated_text or result.content
        return ToolResult(result.status, content, metadata)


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


def _tavily_recency_args(tool: McpToolInfo, recency_days: int) -> dict[str, Any]:
    properties = tool.input_schema.get("properties")
    if not isinstance(properties, dict):
        return {}
    if "days" in properties:
        return {"days": recency_days}
    if "time_range" in properties:
        return {"time_range": _recency_days_to_time_range(recency_days)}
    return {}


def _recency_days_to_time_range(days: int) -> str:
    if days <= 1:
        return "day"
    if days <= 7:
        return "week"
    if days <= 31:
        return "month"
    return "year"


def _budget_result(tool_name: str, budget: WebResearchBudget, guidance: str) -> ToolResult:
    metadata = {
        "error_type": "web_budget_exceeded",
        "web": True,
        "web_action": tool_name.removeprefix("web_"),
        "retryable": False,
        "recommended_next_action": guidance,
        **budget.metadata(),
    }
    content = f"{tool_name} budget exhausted ({budget.searches}/{budget.max_searches} searches, {budget.fetches}/{budget.max_fetches} fetches). {guidance}"
    metadata["model_content"] = content
    return ToolResult(ToolStatus.DENIED, content, metadata)


def _missing_tavily_result(tool_name: str, budget: WebResearchBudget) -> ToolResult:
    content = (
        f"{tool_name} is unavailable because the Tavily MCP search/extract tool is not configured or could not be discovered. "
        "Use existing evidence, ask the user to configure Tavily MCP/TAVILY_API_KEY, or use another configured read-only MCP source."
    )
    return ToolResult(
        ToolStatus.ERROR,
        content,
        {
            "error_type": "web_backend_unavailable",
            "web": True,
            "backend": "tavily",
            "retryable": False,
            "recommended_next_action": "Use existing evidence, ask the user to configure Tavily MCP/TAVILY_API_KEY, or use another configured read-only MCP source.",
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


def _sources_from_search_payload(payload: Any) -> list[dict[str, str]]:
    data = payload if isinstance(payload, dict) else {}
    results = data.get("results")
    if not isinstance(results, list):
        return []
    sources = []
    for index, item in enumerate(results[:10], start=1):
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


def _web_metadata(action: str, budget: WebResearchBudget, sources: list[dict[str, str]]) -> dict[str, Any]:
    return {
        "web": True,
        "web_action": action,
        "backend": "tavily",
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
        "retryable": False if quota_error else None,
        "recommended_next_action": "Use existing sources and explain that Tavily quota or plan limits prevented deeper research." if quota_error else "Use existing evidence or try a narrower query later.",
    }


def _web_error_content(tool_name: str, target: str, metadata: dict[str, Any]) -> str:
    status = metadata.get("web_error_status") or "unknown"
    message = metadata.get("web_error_message") or "Tavily returned an error."
    next_action = metadata.get("recommended_next_action") or "Use existing evidence instead of retrying the same request."
    return f"{tool_name} failed via Tavily backend (status={status}) for {target}: {message}\n{next_action}"


def _search_model_content(query: str, payload: Any, sources: list[dict[str, str]]) -> str:
    lines = [f"query: {query}"]
    if isinstance(payload, dict) and payload.get("answer"):
        lines.append("answer: " + str(payload.get("answer"))[:1200])
    if sources:
        lines.append("sources:")
        for source in sources[:5]:
            line = f"{source['id']}. {source['title']} - {source['url']}"
            if source.get("published_at"):
                line += f" ({source['published_at']})"
            lines.append(line)
            if source.get("snippet"):
                lines.append(f"   snippet: {source['snippet'][:500]}")
    lines.append("Use these sources for a concise answer. For broader or multi-source research, delegate Agent(agent='research').")
    return "\n".join(lines)[:8000]


def _fetch_model_content(url: str, text: str, truncated: bool) -> str:
    suffix = "\n[truncated]" if truncated else ""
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


def _extract_fetch_text(payload: Any) -> str:
    if isinstance(payload, str):
        return payload
    if isinstance(payload, list):
        return "\n\n".join(_extract_fetch_text(item) for item in payload if item)
    if not isinstance(payload, dict):
        return str(payload)
    for key in ("raw_content", "content", "text", "markdown", "summary"):
        value = payload.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    results = payload.get("results") or payload.get("documents") or payload.get("data")
    if isinstance(results, list) and results:
        return _extract_fetch_text(results[0])
    return json.dumps(payload, ensure_ascii=False, default=str)


def _fetch_title(payload: Any) -> str:
    if isinstance(payload, dict):
        for key in ("title", "name"):
            value = payload.get(key)
            if isinstance(value, str) and value.strip():
                return value.strip()
        results = payload.get("results") or payload.get("documents") or payload.get("data")
        if isinstance(results, list) and results:
            return _fetch_title(results[0])
    return ""


def _truncate_to_token_budget(text: str, max_tokens: int) -> tuple[str, bool]:
    max_chars = max_tokens * 4
    if len(text) <= max_chars:
        return text, False
    return text[: max(0, max_chars - 40)].rstrip() + "\n[truncated web fetch result]", True
