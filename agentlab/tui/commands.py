"""Slash command metadata and dispatch."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from dataclasses import dataclass


CommandHandler = Callable[[str], Awaitable[None]]


@dataclass(frozen=True, slots=True)
class SlashCommand:
    name: str
    description: str
    handler: CommandHandler
    argument_hint: str = ""
    implemented: bool = True

    @property
    def label(self) -> str:
        suffix = f" {self.argument_hint}" if self.argument_hint else ""
        return f"/{self.name}{suffix}"


class SlashCommandRegistry:
    def __init__(self) -> None:
        self._commands: dict[str, SlashCommand] = {}

    def register(
        self,
        name: str,
        description: str,
        handler: CommandHandler,
        *,
        argument_hint: str = "",
        implemented: bool = True,
    ) -> None:
        self._commands[name] = SlashCommand(name, description, handler, argument_hint, implemented)

    async def execute(self, value: str) -> bool:
        if not value.startswith("/"):
            return False
        name, _, rest = value[1:].partition(" ")
        command = self._commands.get(name.lower())
        if command is None:
            return False
        await command.handler(rest.strip())
        return True

    def suggest(self, value: str) -> list[SlashCommand]:
        if value.startswith("/"):
            words = value[1:].split(maxsplit=1)
            query = words[0].lower() if words else ""
        else:
            query = value.lower()
        matches = [command for command in self._commands.values() if command.name.startswith(query)]
        return sorted(matches, key=lambda command: command.name)

    def all(self) -> list[SlashCommand]:
        return sorted(self._commands.values(), key=lambda command: command.name)
