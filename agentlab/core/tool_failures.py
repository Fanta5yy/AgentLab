"""Shared repeated-tool-failure tracking for main and child agent loops."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any


@dataclass(slots=True)
class RepeatedToolFailureGuard:
    """Identify identical failing calls without coupling to a tool implementation."""

    threshold: int = 2
    _counts: dict[str, int] = field(default_factory=dict)

    def should_block(self, name: str, arguments: dict[str, Any]) -> bool:
        return self._counts.get(self.key(name, arguments), 0) >= self.threshold

    def record(self, name: str, arguments: dict[str, Any], *, failed: bool) -> None:
        key = self.key(name, arguments)
        if failed:
            self._counts[key] = self._counts.get(key, 0) + 1
        else:
            self._counts.pop(key, None)

    def clear(self) -> None:
        self._counts.clear()

    @staticmethod
    def key(name: str, arguments: dict[str, Any]) -> str:
        return f"{name}:{json.dumps(arguments, sort_keys=True, ensure_ascii=False, default=str)}"
