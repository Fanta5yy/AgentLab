"""AgentLab-owned Markdown slash workflow discovery and rendering."""

from __future__ import annotations

import re
import shlex
from dataclasses import dataclass, field
from pathlib import Path

import yaml
from pydantic import AliasChoices, BaseModel, ConfigDict, Field, field_validator

from agentlab.permissions import PermissionRule, PermissionRuleAction
from agentlab.tui.commands import CommandKind, CommandSource, SlashCommandSpec


MAX_SKILL_CHARS = 64 * 1024
_ARGUMENT_TOKEN = re.compile(r"\$(ARGUMENTS|[1-9])")


class SkillFrontmatter(BaseModel):
    """The intentionally small, user-invocable subset of Claude-style skill metadata."""

    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    description: str
    argument_hint: str = Field(default="", validation_alias=AliasChoices("argument-hint", "argument_hint"))
    arguments: tuple[str, ...] = ()
    allowed_tools: tuple[str, ...] = Field(
        default=(), validation_alias=AliasChoices("allowed-tools", "allowed_tools")
    )
    user_invocable: bool = Field(
        default=True, validation_alias=AliasChoices("user-invocable", "user_invocable")
    )

    @field_validator("description")
    @classmethod
    def validate_description(cls, value: str) -> str:
        value = " ".join(value.split())
        if not value:
            raise ValueError("description must not be empty")
        return value

    @field_validator("arguments", "allowed_tools", mode="before")
    @classmethod
    def coerce_string_list(cls, value: object) -> tuple[str, ...]:
        if value is None:
            return ()
        if isinstance(value, str):
            return (value,)
        if not isinstance(value, (list, tuple)):
            raise ValueError("must be a string or string list")
        return tuple(str(item).strip() for item in value if str(item).strip())


@dataclass(frozen=True, slots=True)
class LoadedSkill:
    name: str
    source: CommandSource
    path: Path
    body: str
    frontmatter: SkillFrontmatter

    @property
    def tool_allowlist(self) -> tuple[PermissionRule, ...]:
        return tuple(
            PermissionRule.parse(PermissionRuleAction.ALLOW, raw, source=f"skill:{self.name}")
            for raw in self.frontmatter.allowed_tools
        )

    def command_spec(self) -> SlashCommandSpec:
        return SlashCommandSpec(
            name=self.name,
            description=self.frontmatter.description,
            category="Project skills" if self.source == CommandSource.PROJECT_SKILL else "User skills",
            source=self.source,
            kind=CommandKind.PROMPT,
            argument={"hint": self.frontmatter.argument_hint},
        )

    def render(self, arguments: str) -> str:
        try:
            values = shlex.split(arguments)
        except ValueError as exc:
            if _ARGUMENT_TOKEN.search(self.body):
                raise ValueError(f"Invalid skill arguments: {exc}") from exc
            values = []

        def replace(match: re.Match[str]) -> str:
            token = match.group(1)
            if token == "ARGUMENTS":
                return arguments
            index = int(token) - 1
            return values[index] if index < len(values) else ""

        return _ARGUMENT_TOKEN.sub(replace, self.body).strip()


@dataclass(slots=True)
class SkillDiagnostic:
    path: Path
    message: str


@dataclass(slots=True)
class SkillCatalog:
    skills: dict[str, LoadedSkill] = field(default_factory=dict)
    diagnostics: list[SkillDiagnostic] = field(default_factory=list)

    @classmethod
    def load(cls, cwd: Path, *, builtin_names: set[str] | None = None, home: Path | None = None) -> "SkillCatalog":
        catalog = cls()
        reserved = {name.lower() for name in builtin_names or set()}
        home = home or Path.home()
        roots = (
            (home / ".agentlab" / "skills", CommandSource.USER_SKILL),
            (cwd.resolve() / ".agentlab" / "skills", CommandSource.PROJECT_SKILL),
        )
        for root, source in roots:
            catalog._load_root(root, source, reserved)
        return catalog

    def _load_root(self, root: Path, source: CommandSource, reserved: set[str]) -> None:
        try:
            root = root.resolve(strict=False)
        except OSError as exc:
            self.diagnostics.append(SkillDiagnostic(root, f"Could not resolve skill root: {exc}"))
            return
        if not root.is_dir():
            return
        for path in sorted(root.rglob("SKILL.md")):
            try:
                resolved = path.resolve()
                relative = resolved.relative_to(root)
            except (OSError, ValueError):
                self.diagnostics.append(SkillDiagnostic(path, "Skill path escapes its configured root."))
                continue
            if len(relative.parts) < 2:
                self.diagnostics.append(SkillDiagnostic(path, "SKILL.md must be in a named skill directory."))
                continue
            name = ":".join(relative.parts[:-1]).lower()
            if name in reserved:
                self.diagnostics.append(SkillDiagnostic(path, f"/{name} conflicts with a built-in command."))
                continue
            try:
                text = resolved.read_text(encoding="utf-8")
                if len(text) > MAX_SKILL_CHARS:
                    raise ValueError(f"Skill is larger than {MAX_SKILL_CHARS} characters.")
                frontmatter, body = _parse_skill_markdown(text)
                parsed = SkillFrontmatter.model_validate(frontmatter)
                if not parsed.user_invocable:
                    continue
                self.skills[name] = LoadedSkill(name, source, resolved, body, parsed)
            except (OSError, ValueError, yaml.YAMLError) as exc:
                self.diagnostics.append(SkillDiagnostic(path, str(exc) or exc.__class__.__name__))


def _parse_skill_markdown(text: str) -> tuple[dict[str, object], str]:
    if not text.startswith("---"):
        raise ValueError("Skill must start with YAML frontmatter delimited by '---'.")
    lines = text.splitlines(keepends=True)
    if not lines or lines[0].strip() != "---":
        raise ValueError("Skill frontmatter must start on the first line.")
    for index, line in enumerate(lines[1:], start=1):
        if line.strip() != "---":
            continue
        raw = "".join(lines[1:index])
        parsed = yaml.safe_load(raw) or {}
        if not isinstance(parsed, dict):
            raise ValueError("Skill frontmatter must be a YAML object.")
        return {str(key): value for key, value in parsed.items()}, "".join(lines[index + 1 :])
    raise ValueError("Skill frontmatter is missing its closing '---'.")
