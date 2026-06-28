"""Lazy MCP client manager."""

from __future__ import annotations

import json
import os
from contextlib import AsyncExitStack
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from mcp import ClientSession
from mcp.client.stdio import StdioServerParameters, stdio_client
from mcp.client.streamable_http import streamablehttp_client

from agentlab.mcp.config import (
    McpConfig,
    McpServerConfig,
    expand_env_mapping,
    expand_env_value,
    load_mcp_config,
    normalize_tool_segment,
    safe_config_summary,
)


@dataclass(slots=True)
class McpToolInfo:
    server: str
    name: str
    direct_name: str
    description: str
    input_schema: dict[str, Any]
    scope: str = ""
    transport: str = ""
    config_path: str = ""
    read_only: bool = False
    destructive: bool = False
    plan_safe: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "server": self.server,
            "name": self.name,
            "direct_name": self.direct_name,
            "description": self.description,
            "input_schema": self.input_schema,
            "scope": self.scope,
            "transport": self.transport,
            "config_path": self.config_path,
            "read_only": self.read_only,
            "destructive": self.destructive,
            "plan_safe": self.plan_safe,
        }


@dataclass(slots=True)
class _ServerRuntime:
    session: ClientSession
    stack: AsyncExitStack
    tools: dict[str, McpToolInfo] = field(default_factory=dict)
    error: str = ""
    discovered: bool = False


class McpManager:
    """Load MCP config, discover tools, and execute calls through MCP sessions."""

    def __init__(self, cwd: Path, config: McpConfig | None = None) -> None:
        self.cwd = cwd.resolve()
        self.config = config or load_mcp_config(self.cwd)
        self._servers: dict[str, _ServerRuntime] = {}
        self._errors: dict[str, str] = {}

    @property
    def configured(self) -> bool:
        return bool(self.config.servers)

    def server_names(self) -> list[str]:
        return sorted(self.config.servers)

    def server_statuses(self) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for name in self.server_names():
            server = self.config.servers[name]
            runtime = self._servers.get(name)
            rows.append(
                safe_config_summary(
                    name,
                    server,
                    error=self._errors.get(name, runtime.error if runtime else ""),
                    cached_tools=len(runtime.tools) if runtime else 0,
                )
            )
        for error in self.config.errors:
            rows.append({"name": "config", "scope": "config", "config_path": "", "transport": "", "disabled": True, "cached_tools": 0, "error": error})
        for warning in self.config.warnings:
            rows.append({"name": "config", "scope": "config", "config_path": "", "transport": "", "disabled": True, "cached_tools": 0, "warning": warning, "error": ""})
        return rows

    def runtime_snapshot(self) -> list[dict[str, Any]]:
        """Return redacted MCP runtime state suitable for system context."""

        return self.server_statuses()

    def snapshot_text(self) -> str:
        """Render configured MCP servers as a concise system prompt block."""

        statuses = self.runtime_snapshot()
        servers = [item for item in statuses if item.get("name") != "config"]
        diagnostics = [item for item in statuses if item.get("name") == "config"]
        if not servers and not diagnostics:
            return "Available MCP servers: none configured."
        lines = [
            "Available MCP servers:",
            "If the user asks what MCP services are available, answer from this list. If exact tool names or schemas are needed, call mcp_list_tools.",
        ]
        for item in servers:
            name = str(item.get("name") or "unknown")
            scope = str(item.get("scope") or "unknown")
            transport = str(item.get("transport") or "unknown")
            state = "disabled" if item.get("disabled") else "enabled"
            cached = int(item.get("cached_tools") or 0)
            always = ", alwaysLoad" if item.get("always_load") else ""
            error = str(item.get("error") or "")
            suffix = f", error={error}" if error else ""
            lines.append(f"- {name}: {state}, scope={scope}, transport={transport}, cached_tools={cached}{always}{suffix}")
        warnings = [str(item.get("warning") or item.get("error") or "") for item in diagnostics if item.get("warning") or item.get("error")]
        if warnings:
            lines.append("MCP config notes:")
            lines.extend(f"- {warning}" for warning in warnings[:5])
        return "\n".join(lines)

    async def preload_always_load(self) -> list[McpToolInfo]:
        """Discover tools for alwaysLoad servers before the first model turn."""

        tools: list[McpToolInfo] = []
        for name in self.server_names():
            server = self.config.servers[name]
            if server.disabled or not server.always_load:
                continue
            try:
                runtime = await self._connect(name)
            except Exception as exc:
                self._errors[name] = _safe_error(exc)
                continue
            tools.extend(runtime.tools.values())
        return tools

    def cached_tools(self, server: str = "") -> list[McpToolInfo]:
        tools: list[McpToolInfo] = []
        for name, runtime in self._servers.items():
            if server and name != server:
                continue
            tools.extend(runtime.tools.values())
        return sorted(tools, key=lambda item: (item.server, item.name))

    def cached_tool_by_direct_name(self, direct_name: str) -> McpToolInfo | None:
        for tool in self.cached_tools():
            if tool.direct_name == direct_name:
                return tool
        return None

    def cached_tool(self, server: str, name: str) -> McpToolInfo | None:
        runtime = self._servers.get(server)
        if runtime is None:
            return None
        return runtime.tools.get(name)

    async def close(self) -> None:
        for runtime in list(self._servers.values()):
            try:
                await runtime.stack.aclose()
            except RuntimeError as exc:
                if "cancel scope" not in str(exc).lower() and "asynchronous generator" not in str(exc).lower():
                    raise
            except BaseExceptionGroup as exc:
                if not _is_cleanup_exception_group(exc):
                    raise
        self._servers.clear()

    async def refresh(self, server: str = "") -> list[McpToolInfo]:
        if server:
            runtime = await self._connect(server, force=True)
            return list(runtime.tools.values())
        tools: list[McpToolInfo] = []
        for name in self.server_names():
            if self.config.servers[name].disabled:
                continue
            try:
                runtime = await self._connect(name, force=True)
            except Exception as exc:
                self._errors[name] = _safe_error(exc)
                continue
            tools.extend(runtime.tools.values())
        return tools

    async def list_tools(self, server: str = "") -> list[McpToolInfo]:
        tools: list[McpToolInfo] = []
        if server:
            runtime = await self._connect(server)
            return list(runtime.tools.values())
        for name in self.server_names():
            if self.config.servers[name].disabled:
                continue
            try:
                runtime = await self._connect(name)
            except Exception as exc:
                self._errors[name] = _safe_error(exc)
                continue
            tools.extend(runtime.tools.values())
        return tools

    async def tool_by_direct_name(self, direct_name: str) -> McpToolInfo | None:
        for tool in await self.list_tools():
            if tool.direct_name == direct_name:
                return tool
        return None

    async def call_tool(self, server: str, name: str, arguments: dict[str, Any] | None = None) -> dict[str, Any]:
        runtime = await self._connect(server)
        result = await runtime.session.call_tool(name, arguments or {})
        return _call_result_to_dict(result)

    async def call_direct_tool(self, direct_name: str, arguments: dict[str, Any] | None = None) -> tuple[McpToolInfo, dict[str, Any]]:
        tool = await self.tool_by_direct_name(direct_name)
        if tool is None:
            raise ValueError(f"Unknown MCP tool: {direct_name}")
        return tool, await self.call_tool(tool.server, tool.name, arguments or {})

    async def _connect(self, name: str, *, force: bool = False) -> _ServerRuntime:
        server = self.config.servers.get(name)
        if server is None:
            raise ValueError(f"Unknown MCP server: {name}")
        if server.disabled:
            raise ValueError(f"MCP server is disabled: {name}")
        validation_error = server.validate_transport()
        if validation_error:
            raise ValueError(f"{name}: {validation_error}")
        if force and name in self._servers:
            await self._servers[name].stack.aclose()
            self._servers.pop(name, None)
        runtime = self._servers.get(name)
        if runtime is not None and runtime.discovered:
            return runtime
        runtime = await self._open_session(name, server)
        runtime.tools = await self._discover_tools(name, server, runtime.session)
        runtime.discovered = True
        self._servers[name] = runtime
        self._errors.pop(name, None)
        return runtime

    async def _open_session(self, name: str, server: McpServerConfig) -> _ServerRuntime:
        stack = AsyncExitStack()
        try:
            if server.transport == "stdio":
                env_values, missing = expand_env_mapping(server.env)
                if missing:
                    raise ValueError(f"{name}: missing env vars: {', '.join(missing)}")
                merged_env = {**os.environ, **env_values}
                params = StdioServerParameters(command=server.command, args=server.args, env=merged_env)
                read_stream, write_stream = await stack.enter_async_context(stdio_client(params))
            else:
                headers, missing = expand_env_mapping(server.headers)
                url, url_missing = expand_env_value(server.url)
                missing = sorted(set(missing + url_missing))
                if missing:
                    raise ValueError(f"{name}: missing env vars: {', '.join(missing)}")
                read_stream, write_stream, _ = await stack.enter_async_context(
                    streamablehttp_client(
                        url,
                        headers=headers,
                        timeout=server.timeout,
                        sse_read_timeout=server.sse_read_timeout,
                    )
                )
            session = await stack.enter_async_context(ClientSession(read_stream, write_stream))
            await session.initialize()
            return _ServerRuntime(session=session, stack=stack)
        except Exception:
            await stack.aclose()
            raise

    async def _discover_tools(self, server_name: str, server: McpServerConfig, session: ClientSession) -> dict[str, McpToolInfo]:
        result = await session.list_tools()
        tools: dict[str, McpToolInfo] = {}
        used_direct_names: set[str] = set()
        for raw_tool in result.tools:
            name = str(raw_tool.name)
            if not server.allow_tool(name):
                continue
            annotations = raw_tool.annotations
            read_only = bool(getattr(annotations, "readOnlyHint", False)) if annotations is not None else False
            destructive = bool(getattr(annotations, "destructiveHint", False)) if annotations is not None else False
            plan_safe = read_only or server.is_plan_safe(name)
            direct_name = self._direct_name(server_name, name, used_direct_names)
            tools[name] = McpToolInfo(
                server=server_name,
                name=name,
                direct_name=direct_name,
                description=str(raw_tool.description or raw_tool.title or f"MCP tool {server_name}.{name}"),
                input_schema=dict(raw_tool.inputSchema or {"type": "object", "properties": {}}),
                scope=server.scope,
                transport=server.transport,
                config_path=server.config_path,
                read_only=read_only,
                destructive=destructive,
                plan_safe=plan_safe,
            )
        return tools

    def _direct_name(self, server_name: str, tool_name: str, used: set[str]) -> str:
        base = f"mcp__{server_name}__{normalize_tool_segment(tool_name)}"
        direct = base[:120]
        suffix = 2
        while direct in used:
            trimmed = base[: max(1, 116 - len(str(suffix)))]
            direct = f"{trimmed}_{suffix}"
            suffix += 1
        used.add(direct)
        return direct


def _call_result_to_dict(result: Any) -> dict[str, Any]:
    structured = getattr(result, "structuredContent", None)
    content = []
    for item in getattr(result, "content", []) or []:
        if hasattr(item, "model_dump"):
            content.append(item.model_dump(by_alias=True, exclude_none=True))
        else:
            content.append({"type": type(item).__name__, "value": str(item)})
    return {
        "content": content,
        "structuredContent": structured,
        "isError": bool(getattr(result, "isError", False)),
    }


def _safe_error(exc: Exception) -> str:
    text = " ".join(str(exc).split())
    return text[:500] or exc.__class__.__name__


def _is_cleanup_exception_group(exc: BaseExceptionGroup) -> bool:
    leaves: list[BaseException] = []

    def collect(group: BaseExceptionGroup) -> None:
        for item in group.exceptions:
            if isinstance(item, BaseExceptionGroup):
                collect(item)
            else:
                leaves.append(item)

    collect(exc)
    if not leaves:
        return False
    for item in leaves:
        text = str(item).lower()
        if isinstance(item, (GeneratorExit, StopAsyncIteration)):
            continue
        if isinstance(item, RuntimeError) and ("cancel scope" in text or "asynchronous generator" in text):
            continue
        return False
    return True


def render_mcp_result(data: dict[str, Any], *, limit: int) -> tuple[str, bool]:
    """Render MCP call result to a compact string and truncation flag."""

    chunks: list[str] = []
    structured = data.get("structuredContent")
    if structured not in (None, {}):
        chunks.append(json.dumps(structured, ensure_ascii=False, indent=2, default=str))
    for item in data.get("content") or []:
        if not isinstance(item, dict):
            chunks.append(str(item))
            continue
        if item.get("type") == "text" and item.get("text") is not None:
            chunks.append(str(item.get("text")))
        else:
            chunks.append(json.dumps(item, ensure_ascii=False, default=str))
    text = "\n\n".join(part for part in chunks if part).strip()
    if not text:
        text = "[empty MCP result]"
    if len(text) <= limit:
        return text, False
    return text[: max(0, limit - 40)].rstrip() + "\n[truncated MCP result]", True
