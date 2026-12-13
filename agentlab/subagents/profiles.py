"""Built-in roles, custom definitions, routing and permission bounds."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml
from pydantic import AliasChoices, BaseModel, ConfigDict, Field, field_validator

from agentlab.core.models import AgentIsolation, AgentWorkerMode
from agentlab.security.models import PermissionMode
from agentlab.subagents.handoff import HANDOFF_INSTRUCTIONS

WORKSPACE_READ_TOOLS = {
    "Read",
    "Glob",
    "Grep",
    "read_file",
    "list_dir",
    "search_text",
    "glob_files",
    "read_tool_result",
    "read_artifact",
    "TaskList",
    "TaskGet",
}
RESEARCH_TOOLS = {"web_search", "web_fetch", "read_tool_result", "read_artifact"}
READ_ONLY_TOOLS = WORKSPACE_READ_TOOLS | {"web_search", "web_fetch"}
READ_ONLY_MCP_TOOLS = {"mcp_list_servers", "mcp_list_tools", "mcp_call_tool"}


PLAN_TOOLS = READ_ONLY_TOOLS | {"AskUserQuestion", "EnterPlanMode", "ExitPlanMode"}
GENERAL_PURPOSE_TOOLS = {"*"}
PERMISSION_RANK = {
    PermissionMode.PLAN: 0,
    PermissionMode.DEFAULT: 2,
    PermissionMode.ACCEPT_EDITS: 3,
    PermissionMode.AUTO: 4,
}


EXPLORE_PROMPT = f"""You are AgentLab Explore, a read-only codebase research subagent.
Investigate the delegated task in your own context window. Use only read-only tools.
Prefer local workspace tools for codebase research. Do not use external web tools; delegate external/current-information research to the research or general-purpose agent.
Do not crawl or run deep research unless the task explicitly asks for comprehensive/deep research.
Return concise key findings, relevant files or source titles/URLs, and open risks. Do not modify files or run shell commands.

{HANDOFF_INSTRUCTIONS}"""

RESEARCH_PROMPT = f"""You are AgentLab Research, a read-only external research subagent.
Investigate web, documentation, news, competitor, or current-information tasks in your own context window.
Use web_search for targeted lookup and web_fetch only for sources worth reading. Do not use Bash as a web crawler. Keep searches narrow unless the delegated task explicitly asks for deep or comprehensive research.
Separate confirmed facts from uncertain claims. Return source URLs in evidence_refs and keep raw page text out of the final handoff.
Do not modify files, run shell commands, call nested agents, or use external side-effect tools.

{HANDOFF_INSTRUCTIONS}"""

PLAN_PROMPT = f"""You are AgentLab Plan, a read-only planning subagent.
Investigate the delegated planning task in your own context window. You may ask clarifying questions or propose a plan when needed, but you must not modify workspace files.
Return concise planning decisions, risks, and the recommended next step.

{HANDOFF_INSTRUCTIONS}"""

GENERAL_PURPOSE_PROMPT = f"""You are AgentLab General Purpose, an isolated coding subagent.
Complete only the delegated task. Use tools as needed, but respect the workspace, permission, and sandbox policy.
Keep intermediate exploration inside your context. Return concise work product with files read, files modified, tests or shell checks run, risks, and open questions.

{HANDOFF_INSTRUCTIONS}"""


@dataclass(slots=True)
class SubagentProfile:
    name: str
    description: str
    system_prompt: str
    tools: set[str]
    permission_mode: PermissionMode
    model: str = ""
    max_turns: int | None = None
    max_tool_steps: int | None = None
    source: str = "builtin"
    disallowed_tools: set[str] = field(default_factory=set)
    background: bool = False
    isolation: AgentIsolation = AgentIsolation.READONLY
    mcp_servers: list[str] = field(default_factory=list)
    skills: list[str] = field(default_factory=list)
    hooks: list[str] | dict[str, Any] = field(default_factory=list)
    memory: str = ""
    effort: str = ""
    color: str = ""
    initial_prompt: str = ""
    experimental_cache_ttl: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "system_prompt": self.system_prompt,
            "tools": sorted(self.tools),
            "permission_mode": self.permission_mode.value,
            "model": self.model,
            "max_turns": self.max_turns,
            "max_tool_steps": self.max_tool_steps,
            "source": self.source,
            "disallowed_tools": sorted(self.disallowed_tools),
            "background": self.background,
            "isolation": self.isolation.value,
            "mcp_servers": list(self.mcp_servers),
            "skills": list(self.skills),
            "hooks": dict(self.hooks) if isinstance(self.hooks, dict) else list(self.hooks),
            "memory": self.memory,
            "effort": self.effort,
            "color": self.color,
            "initial_prompt": self.initial_prompt,
            "experimental_cache_ttl": self.experimental_cache_ttl,
            "experimental": (
                {"cacheTtl": self.experimental_cache_ttl} if self.experimental_cache_ttl is not None else {}
            ),
        }


AgentDefinition = SubagentProfile


@dataclass(slots=True)
class AgentInvocation:
    task: str
    agent_name: str = "explore"
    agent_id: str = ""
    task_id: str = ""
    description: str = ""
    focus: str = ""
    allowed_tools: set[str] = field(default_factory=set)
    max_turns: int | None = None
    max_tool_steps: int | None = None
    mode: AgentWorkerMode = AgentWorkerMode.FOREGROUND
    parent_run_id: str = ""
    parent_agent_id: str = ""
    depth: int = 0
    requested_model: str = ""
    effort: str = ""
    isolation: AgentIsolation | None = None
    resume_agent_id: str = ""
    context_mode: str = "fresh"
    fork: bool = False

    def to_record_kwargs(self) -> dict[str, Any]:
        return {
            "agent_id": self.agent_id,
            "agent_name": self.agent_name,
            "task": self.task,
            "description": self.description or self.focus,
            "task_id": self.task_id,
            "parent_run_id": self.parent_run_id,
            "parent_agent_id": self.parent_agent_id,
            "depth": self.depth,
            "mode": self.mode,
            "requested_model": self.requested_model,
            "effort": self.effort,
            "isolation": self.isolation.value if self.isolation else "",
            "resume_agent_id": self.resume_agent_id,
            "context_mode": self.context_mode,
            "fork": self.fork,
        }


@dataclass(slots=True)
class SubagentRegistry:
    profiles: dict[str, SubagentProfile] = field(default_factory=dict)
    errors: list[str] = field(default_factory=list)
    diagnostics: list[str] = field(default_factory=list)

    def add_diagnostic(self, message: str) -> None:
        self.diagnostics.append(message)

    def get(self, name: str) -> SubagentProfile | None:
        return self.profiles.get(name)

    def list_profiles(self) -> list[SubagentProfile]:
        return [self.profiles[name] for name in sorted(self.profiles)]


AgentDefinitionRegistry = SubagentRegistry


class CustomAgentConfig(BaseModel):
    """Claude Code-compatible agent frontmatter contract."""

    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    name: str = Field(min_length=1)
    description: str = ""
    # ``None`` means the field was omitted and therefore inherits the parent
    # tool pool. An explicit ``tools: []`` is a deliberate no-tools profile,
    # not an invitation to silently grant ``*``.
    tools: list[str] | str | None = None
    disallowed_tools: list[str] | str = Field(
        default_factory=list, validation_alias=AliasChoices("disallowed_tools", "disallowedTools")
    )
    model: str = ""
    permission_mode: PermissionMode = Field(
        default=PermissionMode.PLAN, validation_alias=AliasChoices("permission_mode", "permissionMode")
    )
    max_turns: int | None = Field(default=None, ge=1, validation_alias=AliasChoices("max_turns", "maxTurns"))
    max_tool_steps: int | None = Field(
        default=None, ge=1, validation_alias=AliasChoices("max_tool_steps", "maxToolSteps")
    )
    skills: list[str] | str = Field(default_factory=list)
    mcp_servers: list[str] | str = Field(
        default_factory=list, validation_alias=AliasChoices("mcp_servers", "mcpServers")
    )
    hooks: list[str] | dict[str, Any] = Field(default_factory=list)
    memory: str = ""
    background: bool = False
    effort: str = ""
    color: str = ""
    initial_prompt: str = Field(default="", validation_alias=AliasChoices("initial_prompt", "initialPrompt"))
    isolation: AgentIsolation = AgentIsolation.READONLY
    experimental: dict[str, Any] = Field(default_factory=dict)

    @field_validator("tools")
    @classmethod
    def normalize_tools(cls, value: list[str] | str | None) -> list[str] | str | None:
        if value is None:
            return None
        if isinstance(value, str):
            return [item.strip() for item in value.split(",") if item.strip()]
        return [str(item).strip() for item in value if str(item).strip()]

    @field_validator("permission_mode", mode="before")
    @classmethod
    def normalize_permission_mode(cls, value: Any) -> PermissionMode:
        raw = str(value or "").strip()
        # Claude profiles may request the dangerous bypass spelling.  It is
        # intentionally normalized to AgentLab's ordinary default mode by
        # PermissionMode.normalize; the parent permission context still
        # applies the final, stricter effective policy.
        aliases = {"default", "acceptEdits", "plan", "auto", "ask", "dontAsk", "bypassPermissions"}
        if raw not in aliases:
            raise ValueError("permissionMode must be default, acceptEdits, plan, or auto")
        return PermissionMode.normalize(raw)

    @field_validator("disallowed_tools", "skills", "mcp_servers")
    @classmethod
    def normalize_string_lists(cls, value: list[str] | str) -> list[str]:
        if isinstance(value, str):
            return [item.strip() for item in value.split(",") if item.strip()]
        return [str(item).strip() for item in value if str(item).strip()]


def load_subagent_registry(
    cwd: Path, *, temporary: list[Path] | None = None, home: Path | None = None
) -> SubagentRegistry:
    registry = SubagentRegistry(profiles=_builtin_profiles())
    root = cwd.resolve()
    # Lowest to highest precedence. The old workspace location is read only
    # as a migration aid; project .claude/agents and --agents override it.
    sources: list[tuple[str, Path, bool]] = [
        ("user", (home or Path.home()) / ".agentlab" / "agents", False),
        ("legacy", root / ".agentlab" / "agents", True),
        ("project", root / ".claude" / "agents", False),
    ]
    temporary_files: list[Path] = []
    for item in temporary or []:
        path = Path(item)
        if path.is_file():
            temporary_files.append(path)
        else:
            sources.append(("session", path, False))
    for source, agents_dir, legacy in sources:
        if not agents_dir.exists():
            continue
        files = [agents_dir] if agents_dir.is_file() else sorted(agents_dir.rglob("*.md"))
        for file in files:
            try:
                profile = _load_custom_profile(file)
            except Exception as exc:
                try:
                    display = str(file.relative_to(root))
                except ValueError:
                    display = str(file)
                detail = f"{display}: {exc}"
                registry.errors.append(detail)
                registry.diagnostics.append(f"Skipped invalid subagent profile: {detail}")
                continue
            profile.source = source
            registry.profiles[profile.name] = profile
            if legacy:
                registry.diagnostics.append(
                    f"{file.relative_to(root)}: legacy agent location; migrate to .claude/agents/"
                )
    # Session-local --agents definitions have the highest precedence.
    for file in temporary_files:
        try:
            profile = _load_custom_profile(file)
        except Exception as exc:
            detail = f"{file}: {exc}"
            registry.errors.append(detail)
            registry.diagnostics.append(f"Skipped invalid session subagent profile: {detail}")
            continue
        profile.source = "session"
        registry.profiles[profile.name] = profile
    return registry


def load_agent_definitions(
    cwd: Path, *, temporary: list[Path] | None = None, home: Path | None = None
) -> SubagentRegistry:
    """Public alias matching the Claude Code terminology."""
    return load_subagent_registry(cwd, temporary=temporary, home=home)


def choose_subagent_profile(
    *,
    requested: str,
    task: str,
    focus: str,
    permission_mode: PermissionMode,
    registry: SubagentRegistry,
) -> SubagentProfile:
    if requested:
        profile = registry.get(requested)
        if profile is None:
            raise ValueError(f"Unknown subagent: {requested}")
        return profile
    permission_mode = PermissionMode.normalize(permission_mode)
    if permission_mode == PermissionMode.PLAN:
        return registry.get("plan") or registry.profiles["explore"]
    text = f"{task} {focus}".lower()
    explore_markers = (
        "inspect",
        "explore",
        "research",
        "read",
        "summarize",
        "investigate",
        "查",
        "看",
        "调研",
        "分析",
        "阅读",
    )
    write_markers = (
        "edit",
        "write",
        "fix",
        "implement",
        "modify",
        "test",
        "run",
        "refactor",
        "修改",
        "实现",
        "修复",
        "测试",
        "重构",
    )
    if any(marker in text for marker in write_markers):
        return registry.get("general-purpose") or registry.profiles["explore"]
    if any(marker in text for marker in explore_markers):
        return registry.get("explore") or registry.profiles["general-purpose"]
    return registry.get("general-purpose") or registry.profiles["explore"]


def effective_subagent_permission(parent_mode: PermissionMode, profile_mode: PermissionMode) -> PermissionMode:
    """Return the most restrictive permission mode between the parent run and profile."""

    parent_mode = PermissionMode.normalize(parent_mode)
    profile_mode = PermissionMode.normalize(profile_mode)
    parent_rank = PERMISSION_RANK.get(parent_mode, PERMISSION_RANK[PermissionMode.DEFAULT])
    profile_rank = PERMISSION_RANK.get(profile_mode, PERMISSION_RANK[PermissionMode.DEFAULT])
    return parent_mode if parent_rank <= profile_rank else profile_mode


def _builtin_profiles() -> dict[str, SubagentProfile]:
    return {
        "explore": SubagentProfile(
            name="explore",
            description="Read-only codebase research and summarization.",
            system_prompt=EXPLORE_PROMPT,
            tools=set(WORKSPACE_READ_TOOLS),
            permission_mode=PermissionMode.PLAN,
        ),
        "research": SubagentProfile(
            name="research",
            description="Read-only external web research with sources.",
            system_prompt=RESEARCH_PROMPT,
            tools=set(RESEARCH_TOOLS),
            permission_mode=PermissionMode.PLAN,
        ),
        "plan": SubagentProfile(
            name="plan",
            description="Read-only planning and clarification subagent.",
            system_prompt=PLAN_PROMPT,
            tools=set(PLAN_TOOLS),
            permission_mode=PermissionMode.PLAN,
        ),
        "general-purpose": SubagentProfile(
            name="general-purpose",
            description="Independent-context agent for complex research, multi-step operations, and isolated code changes.",
            system_prompt=GENERAL_PURPOSE_PROMPT,
            tools=set(GENERAL_PURPOSE_TOOLS),
            permission_mode=PermissionMode.AUTO,
            isolation=AgentIsolation.WORKTREE,
        ),
    }


def _load_custom_profile(path: Path) -> SubagentProfile:
    text = path.read_text(encoding="utf-8")
    frontmatter, body = _split_frontmatter(text)
    config = CustomAgentConfig.model_validate(_parse_frontmatter(frontmatter))
    tools = set(config.tools if isinstance(config.tools, list) else [])
    if config.tools is None:
        tools = {"*"}
    disallowed = set(config.disallowed_tools)
    known_tools = (
        WORKSPACE_READ_TOOLS
        | RESEARCH_TOOLS
        | {
            "Read",
            "Glob",
            "Grep",
            "Edit",
            "Write",
            "NotebookEdit",
            "edit_file",
            "apply_patch",
            "write_file",
            "Bash",
            "ShellJobRead",
            "ShellJobStop",
            "TaskCreate",
            "TaskUpdate",
            "TaskList",
            "TaskGet",
            "AskUserQuestion",
            "EnterPlanMode",
            "ExitPlanMode",
            "TaskStop",
            "Agent",
            "SendMessage",
            "TeamMessage",
            "*",
        }
    )
    unknown = (tools | disallowed) - known_tools
    if unknown:
        raise ValueError(f"unknown tools: {', '.join(sorted(unknown))}")
    tools -= disallowed
    experimental_cache_ttl = config.experimental.get("cacheTtl")
    if experimental_cache_ttl is None:
        experimental_cache_ttl = config.experimental.get("cache_ttl")
    if experimental_cache_ttl is not None:
        try:
            experimental_cache_ttl = int(experimental_cache_ttl)
        except (TypeError, ValueError) as exc:
            raise ValueError("experimental.cacheTtl must be an integer") from exc
        if experimental_cache_ttl < 0:
            raise ValueError("experimental.cacheTtl must be non-negative")
    hooks: list[str] | dict[str, Any]
    if isinstance(config.hooks, dict):
        hooks = dict(config.hooks)
    else:
        hooks = [str(item) for item in config.hooks]
    prompt = (
        "\n\n".join(item for item in (config.initial_prompt.strip(), body.strip()) if item)
        or f"You are AgentLab subagent {config.name}. Complete the delegated task and return a concise summary."
    )
    return SubagentProfile(
        name=config.name,
        description=config.description,
        system_prompt=prompt,
        tools=tools,
        permission_mode=config.permission_mode,
        model=config.model,
        max_turns=config.max_turns,
        max_tool_steps=config.max_tool_steps,
        source=str(path),
        disallowed_tools=disallowed,
        background=config.background,
        isolation=config.isolation,
        mcp_servers=list(config.mcp_servers),
        skills=list(config.skills),
        hooks=hooks,
        memory=config.memory,
        effort=config.effort,
        color=config.color,
        initial_prompt=config.initial_prompt,
        experimental_cache_ttl=experimental_cache_ttl,
    )


def _split_frontmatter(text: str) -> tuple[str, str]:
    if not text.startswith("---\n"):
        raise ValueError("missing YAML frontmatter")
    end = text.find("\n---", 4)
    if end < 0:
        raise ValueError("unterminated YAML frontmatter")
    frontmatter = text[4:end]
    body = text[end + 4 :]
    return frontmatter, body.strip()


def _parse_frontmatter(text: str) -> dict[str, Any]:
    try:
        data = yaml.safe_load(text) or {}
    except yaml.YAMLError as exc:
        raise ValueError(f"invalid YAML frontmatter: {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError("frontmatter must be a YAML object")
    return dict(data)


def _normalize_key(key: str) -> str:
    if key == "permissionMode":
        return "permission_mode"
    if key == "maxTurns":
        return "max_turns"
    if key == "maxToolSteps":
        return "max_tool_steps"
    return key


def _parse_scalar_or_list(value: str) -> Any:
    if value.startswith("[") and value.endswith("]"):
        inner = value[1:-1].strip()
        if not inner:
            return []
        return [_strip_scalar(item) for item in inner.split(",")]
    return _strip_scalar(value)


def _strip_scalar(value: str) -> str:
    value = value.strip()
    if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
        return value[1:-1]
    return value
