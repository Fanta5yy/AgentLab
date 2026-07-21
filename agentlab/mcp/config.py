"""MCP server configuration."""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any, Literal

from pydantic import AliasChoices, BaseModel, ConfigDict, Field, PrivateAttr, ValidationError, field_validator, model_validator

ENV_VAR_RE = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")
PROJECT_MCP_CONFIG_PATH = ".mcp.json"
LEGACY_MCP_CONFIG_PATH = ".agentlab/mcp.json"
GLOBAL_MCP_CONFIG_PATH = "~/.agentlab/mcp.json"
MCP_CONFIG_PATH = LEGACY_MCP_CONFIG_PATH
INTERNAL_PROVIDER_MCP_SERVERS = {"tavily", "firecrawl", "exa", "brave", "serpapi"}


def is_internal_mcp_server(name: str) -> bool:
    """Return whether an MCP server backs an AgentLab product tool."""

    return str(name).strip().lower() in INTERNAL_PROVIDER_MCP_SERVERS


class McpServerConfig(BaseModel):
    """One MCP server entry from an AgentLab MCP JSON config."""

    model_config = ConfigDict(populate_by_name=True, extra="ignore")

    transport: Literal["stdio", "streamable_http", "sse", "ws"] = Field(default="stdio", validation_alias=AliasChoices("transport", "type"))
    command: str = ""
    args: list[str] = Field(default_factory=list)
    env: dict[str, str] = Field(default_factory=dict)
    url: str = ""
    headers: dict[str, str] = Field(default_factory=dict)
    disabled: bool = False
    always_load: bool = Field(default=False, validation_alias=AliasChoices("alwaysLoad", "always_load"))
    timeout: float = Field(default=30.0, gt=0, le=600)
    sse_read_timeout: float = Field(default=300.0, gt=0, le=3600)
    tool_allowlist: list[str] = Field(default_factory=list, validation_alias=AliasChoices("toolAllowlist", "tool_allowlist"))
    tool_denylist: list[str] = Field(default_factory=list, validation_alias=AliasChoices("toolDenylist", "tool_denylist"))
    plan_safe_tools: list[str] = Field(default_factory=list, validation_alias=AliasChoices("planSafeTools", "plan_safe_tools"))
    _scope: str = PrivateAttr(default="user")
    _config_path: str = PrivateAttr(default="")

    @model_validator(mode="before")
    @classmethod
    def normalize_transport_aliases(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        copy = dict(data)
        raw = copy.get("transport", copy.get("type", "stdio"))
        normalized = str(raw).strip().lower().replace("-", "_")
        if normalized in {"http", "streamable_http"}:
            normalized = "streamable_http"
        copy["transport"] = normalized
        return copy

    @field_validator("args", "tool_allowlist", "tool_denylist", "plan_safe_tools")
    @classmethod
    def clean_list(cls, value: list[str]) -> list[str]:
        return [str(item).strip() for item in value if str(item).strip()]

    @field_validator("env", "headers")
    @classmethod
    def clean_mapping(cls, value: dict[str, str]) -> dict[str, str]:
        return {str(key).strip(): str(item) for key, item in value.items() if str(key).strip()}

    def validate_transport(self) -> str:
        if self.disabled:
            return ""
        if self.transport == "stdio" and not self.command.strip():
            return "stdio server requires command"
        if self.transport == "streamable_http" and not self.url.strip():
            return "streamable_http server requires url"
        if self.transport in {"sse", "ws"}:
            return f"{self.transport} transport is not supported yet"
        return ""

    def allow_tool(self, name: str) -> bool:
        if name in set(self.tool_denylist):
            return False
        allowlist = set(self.tool_allowlist)
        return not allowlist or name in allowlist

    def is_plan_safe(self, name: str) -> bool:
        return name in set(self.plan_safe_tools)

    @property
    def scope(self) -> str:
        return self._scope

    @property
    def config_path(self) -> str:
        return self._config_path

    def with_source(self, *, scope: str, path: Path) -> "McpServerConfig":
        self._scope = scope
        self._config_path = str(path)
        return self


class McpConfig(BaseModel):
    """Top-level MCP config."""

    model_config = ConfigDict(populate_by_name=True, extra="ignore")

    servers: dict[str, McpServerConfig] = Field(default_factory=dict, validation_alias=AliasChoices("mcpServers", "servers"))
    errors: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    path: str = ""

    def enabled_servers(self) -> dict[str, McpServerConfig]:
        return {name: server for name, server in self.servers.items() if not server.disabled}


def load_mcp_config(cwd: Path) -> McpConfig:
    """Load global and workspace MCP config without creating local config files."""

    global_path = Path.home() / ".agentlab" / "mcp.json"
    project_path = cwd.resolve() / PROJECT_MCP_CONFIG_PATH
    legacy_path = cwd.resolve() / LEGACY_MCP_CONFIG_PATH
    configs = [
        _load_mcp_config_file(global_path, GLOBAL_MCP_CONFIG_PATH, scope="user"),
        _load_mcp_config_file(project_path, PROJECT_MCP_CONFIG_PATH, scope="project"),
        _load_mcp_config_file(legacy_path, LEGACY_MCP_CONFIG_PATH, scope="legacy"),
    ]
    merged = McpConfig(path=":".join(str(config.path) for config in configs if config.path))
    for config in configs:
        merged.servers.update(config.servers)
        merged.errors.extend(config.errors)
        merged.warnings.extend(config.warnings)
    return merged


def _load_mcp_config_file(path: Path, label: str, *, scope: str) -> McpConfig:
    """Load one MCP config file and normalize server names."""

    if not path.exists():
        return McpConfig(path=str(path))
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        return McpConfig(path=str(path), errors=[f"{label}: invalid JSON: {exc}"])
    except OSError as exc:
        return McpConfig(path=str(path), errors=[f"{label}: {exc}"])
    try:
        config = McpConfig.model_validate(data)
    except ValidationError as exc:
        return McpConfig(path=str(path), errors=[f"{label}: {exc}"])
    config.path = str(path)
    errors = list(config.errors)
    warnings = list(config.warnings)
    if scope == "legacy" and config.servers:
        warnings.append(f"{label}: legacy path loaded; prefer {PROJECT_MCP_CONFIG_PATH}")
    cleaned: dict[str, McpServerConfig] = {}
    for raw_name, server in config.servers.items():
        name = normalize_server_name(raw_name)
        if not name:
            errors.append(f"{label}: ignored server with empty/invalid name {raw_name!r}")
            continue
        validation_error = server.validate_transport()
        if validation_error:
            errors.append(f"{label}: {raw_name}: {validation_error}")
        cleaned[name] = server.with_source(scope=scope, path=path)
    config.servers = cleaned
    config.errors = errors
    config.warnings = warnings
    return config


def normalize_server_name(value: str) -> str:
    """Normalize a server name into a function-name-safe identifier segment."""

    text = re.sub(r"[^A-Za-z0-9_-]+", "_", str(value).strip())
    text = text.strip("_-")
    if not text:
        return ""
    return text[:64]


def normalize_tool_segment(value: str) -> str:
    """Normalize a MCP tool name into a direct function-name segment."""

    text = re.sub(r"[^A-Za-z0-9_-]+", "_", str(value).strip())
    text = text.strip("_-")
    return (text or "tool")[:96]


def expand_env_mapping(values: dict[str, str]) -> tuple[dict[str, str], list[str]]:
    """Expand ${VAR} placeholders and return missing variable names."""

    missing: list[str] = []

    def replace(match: re.Match[str]) -> str:
        name = match.group(1)
        value = os.getenv(name)
        if value is None:
            missing.append(name)
            return f"${{{name}}}"
        return value

    expanded = {key: ENV_VAR_RE.sub(replace, value) for key, value in values.items()}
    return expanded, sorted(set(missing))


def expand_env_value(value: str) -> tuple[str, list[str]]:
    expanded, missing = expand_env_mapping({"value": value})
    return expanded["value"], missing


def safe_config_summary(name: str, server: McpServerConfig, *, error: str = "", cached_tools: int = 0) -> dict[str, Any]:
    """Return redacted status data safe for UI/session display."""

    return {
        "name": name,
        "scope": server.scope,
        "config_path": server.config_path,
        "transport": server.transport,
        "disabled": server.disabled,
        "command": server.command if server.transport == "stdio" else "",
        "url": server.url if server.transport == "streamable_http" else "",
        "always_load": server.always_load,
        "tool_allowlist": list(server.tool_allowlist),
        "tool_denylist": list(server.tool_denylist),
        "plan_safe_tools": list(server.plan_safe_tools),
        "cached_tools": cached_tools,
        "error": error,
    }
