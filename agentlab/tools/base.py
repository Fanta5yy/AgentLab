"""Tool primitives."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import Any, Generic, TypeVar

from pydantic import BaseModel

ArgsT = TypeVar("ArgsT", bound=BaseModel)


class ToolStatus(StrEnum):
    OK = "ok"
    ERROR = "error"
    DENIED = "denied"


@dataclass(slots=True)
class ToolResult:
    status: ToolStatus
    content: str
    metadata: dict[str, Any] | None = None

    def to_model_content(self) -> str:
        return f"status={self.status}\n{self.content}"


class Tool(Generic[ArgsT]):
    name: str
    description: str
    args_model: type[ArgsT]
    read_only: bool = False

    def schema(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.args_model.model_json_schema(),
            },
        }

    async def run(self, args: ArgsT) -> ToolResult:
        raise NotImplementedError

