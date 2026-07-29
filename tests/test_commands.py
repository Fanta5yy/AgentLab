from __future__ import annotations

import pytest

from agentlab.tui.commands import CommandAvailability, CommandSource, SlashCommandRegistry


@pytest.mark.asyncio
async def test_registry_resolves_alias_and_exposes_planned_metadata() -> None:
    called: list[str] = []

    async def handler(arguments: str) -> None:
        called.append(arguments)

    registry = SlashCommandRegistry()
    registry.register("clear", "Fresh session", handler, aliases=("reset", "new"))
    registry.register("hooks", "Future hooks", handler, availability=CommandAvailability.PLANNED)

    parsed = registry.parse("/reset now")
    assert parsed is not None
    assert parsed.name == "clear"
    assert parsed.via_alias == "reset"
    assert await registry.execute("/new now") is True
    assert called == ["now"]
    assert registry.resolve("hooks")[0].implemented is False  # type: ignore[union-attr]


def test_empty_completion_prioritizes_recent_and_fuzzy_matches_description() -> None:
    registry = SlashCommandRegistry()
    registry.register("status", "Show runtime health", None)
    registry.register("compact", "Reduce conversation context", None)
    registry.register("review", "Inspect changes", None, source=CommandSource.PROJECT_SKILL)

    assert registry.suggest("/", recent=("compact",))[0].name == "compact"
    assert [item.name for item in registry.suggest("health")] == ["status"]


def test_command_argument_exposes_required_metadata() -> None:
    registry = SlashCommandRegistry()
    spec = registry.register("rename", "Rename session", None, argument_hint="TITLE", argument_required=True)

    assert spec.argument.required is True
