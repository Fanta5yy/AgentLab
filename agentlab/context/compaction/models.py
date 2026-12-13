"""Small immutable records shared by compaction stages."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(slots=True)
class CompactHookResult:
    display_message: str = ""
    injections: list[dict[str, Any]] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)
    usage: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class PreservedSegment:
    head_message_id: str = ""
    anchor_message_id: str = ""
    tail_message_id: str = ""

    def to_dict(self) -> dict[str, str]:
        return {
            "head_message_id": self.head_message_id,
            "anchor_message_id": self.anchor_message_id,
            "tail_message_id": self.tail_message_id,
        }
