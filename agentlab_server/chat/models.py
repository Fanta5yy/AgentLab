from typing import Literal
from uuid import UUID

from pydantic import Field, field_validator

from agentlab_server.contracts import WireModel

BOT = {"id": "agentlab", "name": "AgentLab", "color": "blue"}


class ChatError(Exception):
    def __init__(self, status: int, code: str, message: str):
        self.status, self.code, self.message = status, code, message


class Send(WireModel):
    thread_id: str
    send_id: UUID
    text: str = Field(min_length=1, max_length=32000)
    reply_to_id: str | None = None

    @field_validator("text")
    @classmethod
    def nonblank(cls, value):
        if not value.strip() or "\x00" in value:
            raise ValueError("empty text")
        return value


class Command(WireModel):
    text: str = Field(pattern=r"^/[^/\s\x00]", max_length=32000)
    turn_id: str | None = None
    confirmation: str | None = Field(default=None, max_length=64)


class Interrupt(WireModel):
    thread_id: str
    turn_id: str


class Respond(WireModel):
    turn_id: str
    request_id: str
    action: Literal["approve", "deny", "answer"]
    answers: tuple[str | tuple[str, ...], ...] = Field(default=(), max_length=32)


class Message(WireModel):
    id: str
    seq: int = 0
    turn_id: str
    role: Literal["user", "bot"] = "bot"
    kind: Literal["text", "notice", "activity", "approval"] = "text"
    text: str
    at: int
    item_id: str | None = None
    send_id: str | None = None
    reply_to_id: str | None = None
    reply_excerpt: str | None = None
    request_id: str | None = None
    status: str | None = None

    def wire(self) -> dict:
        return self.model_dump(by_alias=True, exclude_none=True)
