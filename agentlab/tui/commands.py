"""Structured slash-command metadata, lookup, and completion."""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Iterable
from difflib import SequenceMatcher
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field, field_validator

from agentlab.extensions.skills import LoadedSkill, SkillSource

CommandHandler = Callable[[str], Awaitable[None]]


class CommandSource(StrEnum):
    BUILTIN = "builtin"
    AGENTLAB = "agentlab"
    USER_SKILL = "user_skill"
    PROJECT_SKILL = "project_skill"


class CommandKind(StrEnum):
    LOCAL = "local"
    PANEL = "panel"
    PROMPT = "prompt"
    PLACEHOLDER = "placeholder"


class CommandAvailability(StrEnum):
    AVAILABLE = "available"
    PLANNED = "planned"
    DISABLED = "disabled"


class CommandArgument(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    hint: str = ""
    completer: str = ""
    required: bool = False


class CommandInvocation(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str
    arguments: str = ""
    raw: str = ""
    via_alias: str = ""


class SlashCommandSpec(BaseModel):
    """One user-visible slash command.

    Handler is intentionally excluded from serialization so metadata can remain
    pure and dynamically loaded skills cannot inject executable Python code.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True, extra="forbid")

    name: str
    description: str
    category: str = "General"
    source: CommandSource = CommandSource.BUILTIN
    kind: CommandKind = CommandKind.LOCAL
    availability: CommandAvailability = CommandAvailability.AVAILABLE
    aliases: tuple[str, ...] = ()
    argument: CommandArgument = Field(default_factory=CommandArgument)
    disabled_reason: str = ""
    handler: CommandHandler | None = Field(default=None, exclude=True, repr=False)

    @field_validator("name")
    @classmethod
    def validate_name(cls, value: str) -> str:
        name = value.strip().lower()
        if not name or any(char.isspace() for char in name) or name.startswith("/"):
            raise ValueError("command name must be a non-empty slash token")
        if not all(char.isalnum() or char in {"-", "_", ":"} for char in name):
            raise ValueError("command name may contain only letters, digits, '-', '_', and ':'")
        return name

    @field_validator("aliases")
    @classmethod
    def normalize_aliases(cls, values: tuple[str, ...]) -> tuple[str, ...]:
        return tuple(value.strip().lower().removeprefix("/") for value in values if value.strip())

    @property
    def label(self) -> str:
        return f"/{self.name}{' ' + self.argument.hint if self.argument.hint else ''}"

    @property
    def implemented(self) -> bool:
        return self.availability == CommandAvailability.AVAILABLE


# Compatibility name used by existing TUI call sites and tests.
SlashCommand = SlashCommandSpec


def skill_command(skill: LoadedSkill) -> SlashCommandSpec:
    return SlashCommandSpec(
        name=skill.name,
        description=skill.frontmatter.description,
        category="Project skills" if skill.source == SkillSource.PROJECT_SKILL else "User skills",
        source=CommandSource(skill.source.value),
        kind=CommandKind.PROMPT,
        argument={"hint": skill.frontmatter.argument_hint},
    )


class SlashCommandRegistry:
    """Resolve commands by canonical name or alias without leaking UI state."""

    def __init__(self) -> None:
        self._commands: dict[str, SlashCommandSpec] = {}
        self._aliases: dict[str, str] = {}

    def register(
        self,
        name: str,
        description: str,
        handler: CommandHandler | None,
        *,
        argument_hint: str = "",
        argument_required: bool = False,
        aliases: Iterable[str] = (),
        category: str = "General",
        source: CommandSource = CommandSource.BUILTIN,
        kind: CommandKind = CommandKind.LOCAL,
        availability: CommandAvailability = CommandAvailability.AVAILABLE,
        disabled_reason: str = "",
        implemented: bool | None = None,
    ) -> SlashCommandSpec:
        if implemented is False:
            availability = CommandAvailability.PLANNED
        spec = SlashCommandSpec(
            name=name,
            description=description,
            category=category,
            source=source,
            kind=kind,
            availability=availability,
            aliases=tuple(aliases),
            argument=CommandArgument(hint=argument_hint, required=argument_required),
            disabled_reason=disabled_reason,
            handler=handler,
        )
        self.register_spec(spec)
        return spec

    def register_spec(self, spec: SlashCommandSpec, *, replace: bool = False) -> None:
        canonical = spec.name
        if canonical in self._commands and not replace:
            raise ValueError(f"Duplicate slash command: /{canonical}")
        for alias in spec.aliases:
            owner = self._aliases.get(alias)
            if alias == canonical or (owner is not None and owner != canonical):
                raise ValueError(f"Duplicate slash command alias: /{alias}")
        previous = self._commands.get(canonical)
        if previous is not None:
            for alias in previous.aliases:
                self._aliases.pop(alias, None)
        self._commands[canonical] = spec
        for alias in spec.aliases:
            self._aliases[alias] = canonical

    def unregister_source(self, source: CommandSource) -> None:
        for name, spec in list(self._commands.items()):
            if spec.source != source:
                continue
            self._commands.pop(name)
            for alias in spec.aliases:
                self._aliases.pop(alias, None)

    def resolve(self, name: str) -> tuple[SlashCommandSpec | None, str]:
        token = name.strip().lower().removeprefix("/")
        canonical = self._aliases.get(token, token)
        return self._commands.get(canonical), token if canonical != token else ""

    def parse(self, value: str) -> CommandInvocation | None:
        if not value.startswith("/"):
            return None
        token, separator, rest = value[1:].partition(" ")
        if not token:
            return None
        command, alias = self.resolve(token)
        if command is None:
            return None
        return CommandInvocation(
            name=command.name,
            arguments=rest.strip() if separator else "",
            raw=value,
            via_alias=alias,
        )

    async def execute(self, value: str) -> bool:
        invocation = self.parse(value)
        if invocation is None:
            return False
        command, _ = self.resolve(invocation.name)
        if command is None or command.handler is None:
            return False
        await command.handler(invocation.arguments)
        return True

    def suggest(self, value: str, *, recent: Iterable[str] = ()) -> list[SlashCommandSpec]:
        query = _command_query(value)
        commands = list(self._commands.values())
        if not query:
            recent_rank = {name: index for index, name in enumerate(recent)}
            return sorted(
                commands,
                key=lambda command: (
                    0 if command.name in recent_rank else 1,
                    recent_rank.get(command.name, 99),
                    _availability_rank(command.availability),
                    _source_rank(command.source),
                    command.name,
                ),
            )
        matches = [command for command in commands if _command_score(command, query) > 0]
        return sorted(
            matches,
            key=lambda command: (
                -_command_score(command, query),
                _availability_rank(command.availability),
                _source_rank(command.source),
                command.name,
            ),
        )

    def all(self) -> list[SlashCommandSpec]:
        return sorted(self._commands.values(), key=lambda command: (_source_rank(command.source), command.name))


def _command_query(value: str) -> str:
    if value.startswith("/"):
        tokens = value[1:].split(maxsplit=1)
        return tokens[0].lower() if tokens else ""
    return value.lower()


def _command_score(command: SlashCommandSpec, query: str) -> float:
    names = (command.name, *command.aliases)
    query = query.lower()
    if any(name == query for name in names):
        return 100.0
    if any(name.startswith(query) for name in names):
        return 80.0 - min(len(name) for name in names if name.startswith(query)) / 100
    haystack = f"{command.name} {' '.join(command.aliases)} {command.description}".lower()
    ratio = SequenceMatcher(None, query, haystack).ratio()
    return ratio if ratio >= 0.24 else 0.0


def _availability_rank(value: CommandAvailability) -> int:
    return {CommandAvailability.AVAILABLE: 0, CommandAvailability.PLANNED: 1, CommandAvailability.DISABLED: 2}[value]


def _source_rank(value: CommandSource) -> int:
    return {
        CommandSource.BUILTIN: 0,
        CommandSource.AGENTLAB: 1,
        CommandSource.PROJECT_SKILL: 2,
        CommandSource.USER_SKILL: 3,
    }[value]
