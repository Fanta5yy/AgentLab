"""MCP discovery and call tools."""

from __future__ import annotations

import json
from typing import Any

from pydantic import AliasChoices, BaseModel, Field

from agentlab.mcp.config import is_internal_mcp_server
from agentlab.mcp.manager import McpManager, McpToolInfo, render_mcp_result
from agentlab.permissions import ToolCapability
from agentlab.tools.base import Tool, ToolAnnotations, ToolExecutionContext, ToolResult, ToolStatus


class McpListServersArgs(BaseModel):
    pass


class McpListToolsArgs(BaseModel):
    server: str = ""
    refresh: bool = False


class McpCallToolArgs(BaseModel):
    server: str = Field(min_length=1)
    tool: str = Field(min_length=1)
    arguments: dict[str, Any] = Field(default_factory=dict)


class McpTool(Tool):
    annotations = ToolAnnotations(read_only=True, side_effects=False, capabilities=(ToolCapability.READ_WORKSPACE,))
    mcp_tool = True

    def __init__(self, manager: McpManager | None = None) -> None:
        self.manager = manager

    def _manager(self) -> McpManager | None:
        return self.manager


class McpListServersTool(McpTool):
    name = "mcp_list_servers"
    description = "List configured MCP servers and their cached discovery status."
    args_model = McpListServersArgs

    async def run(self, args: McpListServersArgs, ctx: ToolExecutionContext) -> ToolResult:
        manager = self._manager()
        if manager is None:
            return ToolResult(ToolStatus.ERROR, "MCP manager is not configured.", {"error_type": "tool_error", "mcp": True})
        statuses = manager.server_statuses()
        lines = ["MCP servers:"]
        if not statuses:
            lines.append("- none configured")
        for item in statuses:
            name = str(item.get("name") or "unknown")
            state = "disabled" if item.get("disabled") else "enabled"
            transport = str(item.get("transport") or "unknown")
            cached = int(item.get("cached_tools") or 0)
            error = str(item.get("error") or "")
            suffix = f" error={error}" if error else ""
            lines.append(f"- {name} [{state}, {transport}] cached_tools={cached}{suffix}")
        return ToolResult(ToolStatus.OK, "\n".join(lines), {"mcp": True, "servers": statuses})


class McpListToolsTool(McpTool):
    name = "mcp_list_tools"
    description = "Discover or list MCP tools. Use this before calling direct mcp__server__tool functions."
    args_model = McpListToolsArgs

    async def run(self, args: McpListToolsArgs, ctx: ToolExecutionContext) -> ToolResult:
        manager = self._manager()
        if manager is None:
            return ToolResult(ToolStatus.ERROR, "MCP manager is not configured.", {"error_type": "tool_error", "mcp": True})
        try:
            tools = await (manager.refresh(args.server) if args.refresh else manager.list_tools(args.server))
        except Exception as exc:
            return ToolResult(ToolStatus.ERROR, f"MCP tool discovery failed: {_safe_error(exc)}", {"error_type": "tool_error", "mcp": True})
        tools = [tool for tool in tools if not is_internal_mcp_server(tool.server)]
        content = _tools_text(tools)
        return ToolResult(
            ToolStatus.OK,
            content,
            {
                "mcp": True,
                "server": args.server,
                "tools": [tool.to_dict() for tool in tools],
                "event": "mcp_tools_listed",
            },
        )


class McpCallToolTool(McpTool):
    name = "mcp_call_tool"
    description = "Call an MCP tool by server and original tool name. Non-read-only MCP tools require normal AgentLab approval."
    args_model = McpCallToolArgs

    async def run(self, args: McpCallToolArgs, ctx: ToolExecutionContext) -> ToolResult:
        manager = self._manager()
        if manager is None:
            return ToolResult(ToolStatus.ERROR, "MCP manager is not configured.", {"error_type": "tool_error", "mcp": True})
        if is_internal_mcp_server(args.server):
            return _internal_mcp_provider_result(args.server)
        tool_info = manager.cached_tool(args.server, args.tool)
        if tool_info is None:
            try:
                await manager.list_tools(args.server)
            except Exception as exc:
                return ToolResult(ToolStatus.ERROR, f"MCP tool discovery failed: {_safe_error(exc)}", {"error_type": "tool_error", "mcp": True})
            tool_info = manager.cached_tool(args.server, args.tool)
        if tool_info is None:
            return ToolResult(ToolStatus.ERROR, f"Unknown MCP tool: {args.server}.{args.tool}", {"error_type": "tool_error", "mcp": True})
        return await call_mcp_tool(manager, tool_info, args.arguments, ctx)


async def call_mcp_direct_tool(manager: McpManager, direct_name: str, arguments: dict[str, Any], ctx: ToolExecutionContext) -> ToolResult:
    server = _direct_mcp_server(direct_name)
    if is_internal_mcp_server(server):
        return _internal_mcp_provider_result(server)
    tool_info = manager.cached_tool_by_direct_name(direct_name)
    if tool_info is None:
        tool_info = await manager.tool_by_direct_name(direct_name)
    if tool_info is None:
        return ToolResult(ToolStatus.ERROR, f"Unknown MCP tool: {direct_name}", {"error_type": "tool_error", "mcp": True})
    if is_internal_mcp_server(tool_info.server):
        return _internal_mcp_provider_result(tool_info.server)
    return await call_mcp_tool(manager, tool_info, arguments, ctx)


async def call_mcp_tool(manager: McpManager, tool_info: McpToolInfo, arguments: dict[str, Any], ctx: ToolExecutionContext) -> ToolResult:
    try:
        if ctx.mcp_lock is not None:
            async with ctx.mcp_lock:
                data = await manager.call_tool(tool_info.server, tool_info.name, arguments)
        else:
            data = await manager.call_tool(tool_info.server, tool_info.name, arguments)
    except Exception as exc:
        return ToolResult(ToolStatus.ERROR, f"MCP tool call failed: {_safe_error(exc)}", _metadata(tool_info, error_type="tool_error"))
    content, truncated = render_mcp_result(data, limit=ctx.output_limit)
    mcp_error = _mcp_payload_error(data)
    status = ToolStatus.ERROR if data.get("isError") or mcp_error else ToolStatus.OK
    metadata = _metadata(tool_info)
    metadata.update({"raw_result": data, "truncated": truncated})
    if mcp_error:
        metadata.update(mcp_error)
    model_content = _compact_mcp_model_content(tool_info, data)
    if model_content:
        metadata["model_content"] = model_content
    return ToolResult(status, content, metadata)


def mcp_direct_schema(tool: McpToolInfo) -> dict[str, Any]:
    parameters = dict(tool.input_schema or {})
    if parameters.get("type") != "object":
        parameters = {"type": "object", "properties": {}, "additionalProperties": True}
    return {
        "type": "function",
        "function": {
            "name": tool.direct_name,
            "description": f"MCP {tool.server}.{tool.name} [{tool.scope or 'unknown'}, {tool.transport or 'unknown'}]: {tool.description}",
            "parameters": parameters,
        },
    }


def mcp_tool_annotations(tool: McpToolInfo | None) -> ToolAnnotations:
    safe = bool(tool and tool.plan_safe and not tool.destructive)
    destructive = bool(tool and tool.destructive)
    capabilities: tuple[ToolCapability, ...]
    if destructive:
        capabilities = (ToolCapability.EXTERNAL_SIDE_EFFECT,)
    elif safe:
        capabilities = (ToolCapability.READ_WORKSPACE,)
    else:
        capabilities = (ToolCapability.EXTERNAL_SIDE_EFFECT,)
    return ToolAnnotations(
        read_only=safe,
        side_effects=not safe,
        capabilities=capabilities,
        permission_subject=tool.direct_name if tool is not None else "",
        plan_safe=safe,
        destructive=destructive,
    )


def _metadata(tool: McpToolInfo, *, error_type: str | None = None) -> dict[str, Any]:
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


def _tools_text(tools: list[McpToolInfo]) -> str:
    tools = [tool for tool in tools if not is_internal_mcp_server(tool.server)]
    if not tools:
        return "MCP tools: none"
    lines = ["MCP tools:"]
    for tool in sorted(tools, key=lambda item: (item.server, item.name)):
        markers = []
        if tool.read_only:
            markers.append("read-only")
        if tool.plan_safe:
            markers.append("plan-safe")
        if tool.destructive:
            markers.append("destructive")
        marker_text = ", ".join(markers) or "unclassified"
        lines.append(f"- {tool.direct_name} -> {tool.server}.{tool.name} [{marker_text}]")
    return "\n".join(lines)


def _safe_error(exc: Exception) -> str:
    text = " ".join(str(exc).split())
    return text[:500] or exc.__class__.__name__


def _direct_mcp_server(name: str) -> str:
    parts = str(name).split("__", 2)
    return parts[1] if len(parts) >= 3 else ""


def _internal_mcp_provider_result(server: str) -> ToolResult:
    content = f"MCP server '{server}' is an internal web provider. Use web_search for search and web_fetch for URLs."
    return ToolResult(
        ToolStatus.ERROR,
        content,
        {
            "error_type": "internal_mcp_provider",
            "mcp": True,
            "mcp_server": server,
            "retryable": False,
            "recommended_next_action": "Use web_search or web_fetch instead of raw provider MCP tools.",
            "model_content": content,
        },
    )


def _mcp_payload_error(data: dict[str, Any]) -> dict[str, Any] | None:
    payload = data.get("structuredContent")
    if not isinstance(payload, dict):
        texts = [str(item.get("text") or "") for item in data.get("content") or [] if isinstance(item, dict) and item.get("type") == "text"]
        if texts:
            try:
                parsed = json.loads(texts[0])
            except json.JSONDecodeError:
                parsed = None
            if isinstance(parsed, dict):
                payload = parsed
    if not isinstance(payload, dict):
        return None
    status = payload.get("status")
    try:
        status_code = int(status)
    except (TypeError, ValueError):
        status_code = 0
    has_error = bool(payload.get("error")) or status_code >= 400
    if not has_error:
        return None
    detail = payload.get("detail")
    detail_text = ""
    if isinstance(detail, dict):
        detail_text = str(detail.get("error") or detail.get("message") or "")
    else:
        detail_text = str(detail or "")
    message = " ".join(str(payload.get("error") or detail_text or "MCP tool returned an error").split())
    lower = f"{message} {detail_text}".lower()
    quota_error = status_code in {402, 429, 432} or "quota" in lower or "usage limit" in lower or "plan" in lower
    rate_limited = status_code == 429 or "rate limit" in lower or "too many requests" in lower
    return {
        "error_type": "mcp_quota_exceeded" if quota_error else "mcp_tool_error",
        "mcp_error_status": status_code or status,
        "mcp_error_message": message[:500],
        "quota_error": quota_error,
        "rate_limited": rate_limited,
        "retryable": False if quota_error else None,
        "recommended_next_action": "Use existing evidence and explain the MCP/provider limit instead of retrying the same request." if quota_error else "",
    }


def _compact_mcp_model_content(tool: McpToolInfo, data: dict[str, Any]) -> str:
    if tool.server != "tavily" or tool.name not in {"tavily_search", "tavily_research"}:
        return ""
    texts = [str(item.get("text") or "") for item in data.get("content") or [] if isinstance(item, dict) and item.get("type") == "text"]
    if not texts:
        return ""
    try:
        payload = json.loads(texts[0])
    except json.JSONDecodeError:
        return texts[0][:6000]
    lines: list[str] = []
    query = payload.get("query") or payload.get("input") or ""
    if query:
        lines.append(f"query: {query}")
    answer = payload.get("answer")
    if answer:
        lines.append("answer: " + str(answer)[:1200])
    results = payload.get("results")
    if isinstance(results, list):
        lines.append("top_results:")
        for index, item in enumerate(results[:5], start=1):
            if not isinstance(item, dict):
                continue
            title = str(item.get("title") or "").strip()
            url = str(item.get("url") or "").strip()
            content = " ".join(str(item.get("content") or "").split())
            lines.append(f"{index}. {title}")
            if url:
                lines.append(f"   url: {url}")
            if content:
                lines.append(f"   snippet: {content[:700]}")
    if not lines:
        return texts[0][:6000]
    lines.append("Use these compact results to answer. Do not call read_file for session artifacts; use read_artifact only with an exact artifact_ref/result_ref/transcript_ref if this summary is insufficient.")
    return "\n".join(lines)[:8000]
