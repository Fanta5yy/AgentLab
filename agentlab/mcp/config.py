"""Project MCP server configuration."""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any, Literal

from pydantic import AliasChoices, BaseModel, ConfigDict, Field, ValidationError, field_validator

ENV_VAR_RE = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")
MCP_CONFIG_PATH = ".agentlab/mcp.json"


class McpServerConfig(BaseModel):
    """One MCP server entry from .agentlab/mcp.json."""

    model_config = ConfigDict(populate_by_name=True, extra="ignore")

    transport: Literal["stdio", "streamable_http"] = "stdio"
    command: str = ""
    args: list[str] = Field(default_factory=list)
    env: dict[str, str] = Field(default_factory=dict)
    url: str = ""
    headers: dict[str, str] = Field(default_factory=dict)
    disabled: bool = False
    timeout: float = Field(default=30.0, gt=0, le=600)
    sse_read_timeout: float = Field(default=300.0, gt=0, le=3600)
    tool_allowlist: list[str] = Field(default_factory=list, validation_alias=AliasChoices("toolAllowlist", "tool_allowlist"))
    tool_denylist: list[str] = Field(default_factory=list, validation_alias=AliasChoices("toolDenylist", "tool_denylist"))
    plan_safe_tools: list[str] = Field(default_factory=list, validation_alias=AliasChoices("planSafeTools", "plan_safe_tools"))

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
        return ""

    def allow_tool(self, name: str) -> bool:
        if name in set(self.tool_denylist):
            return False
        allowlist = set(self.tool_allowlist)
        return not allowlist or name in allowlist

    def is_plan_safe(self, name: str) -> bool:
        return name in set(self.plan_safe_tools)


class McpConfig(BaseModel):
    """Top-level MCP config."""

    model_config = ConfigDict(populate_by_name=True, extra="ignore")

    servers: dict[str, McpServerConfig] = Field(default_factory=dict, validation_alias=AliasChoices("mcpServers", "servers"))
    errors: list[str] = Field(default_factory=list)
    path: str = ""

    def enabled_servers(self) -> dict[str, McpServerConfig]:
        return {name: server for name, server in self.servers.items() if not server.disabled}


def load_mcp_config(cwd: Path) -> McpConfig:
    """Load .agentlab/mcp.json without creating local config files."""

    path = cwd.resolve() / MCP_CONFIG_PATH
    if not path.exists():
        return McpConfig(path=str(path))
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        return McpConfig(path=str(path), errors=[f"{MCP_CONFIG_PATH}: invalid JSON: {exc}"])
    except OSError as exc:
        return McpConfig(path=str(path), errors=[f"{MCP_CONFIG_PATH}: {exc}"])
    try:
        config = McpConfig.model_validate(data)
    except ValidationError as exc:
        return McpConfig(path=str(path), errors=[f"{MCP_CONFIG_PATH}: {exc}"])
    config.path = str(path)
    errors = list(config.errors)
    cleaned: dict[str, McpServerConfig] = {}
    for raw_name, server in config.servers.items():
        name = normalize_server_name(raw_name)
        if not name:
            errors.append(f"{MCP_CONFIG_PATH}: ignored server with empty/invalid name {raw_name!r}")
            continue
        validation_error = server.validate_transport()
        if validation_error:
            errors.append(f"{MCP_CONFIG_PATH}: {raw_name}: {validation_error}")
        cleaned[name] = server
    config.servers = cleaned
    config.errors = errors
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


def safe_config_summary(name: str, server: McpServerConfig, *, error: str = "", cached_tools: int = 0) -> dict[str, Any]:
    """Return redacted status data safe for UI/session display."""

    return {
        "name": name,
        "transport": server.transport,
        "disabled": server.disabled,
        "command": server.command if server.transport == "stdio" else "",
        "url": server.url if server.transport == "streamable_http" else "",
        "tool_allowlist": list(server.tool_allowlist),
        "tool_denylist": list(server.tool_denylist),
        "plan_safe_tools": list(server.plan_safe_tools),
        "cached_tools": cached_tools,
        "error": error,
    }
