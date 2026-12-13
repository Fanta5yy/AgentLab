"""仅描述当前 Web 客户端可见的投影，不暴露会话与运行时对象。"""

from typing import Literal

from pydantic import BaseModel, ConfigDict
from pydantic.alias_generators import to_camel


class WireModel(BaseModel):
    model_config = ConfigDict(alias_generator=to_camel, populate_by_name=True, extra="forbid")


class Health(WireModel):
    status: Literal["ok"] = "ok"
    server_id: str


class Conversation(WireModel):
    id: str
    name: str
    thread_id: str


class Snapshot(WireModel):
    server_id: str
    bots: list[Conversation]
    groups: list[Conversation]


class Hello(WireModel):
    kind: Literal["hello"] = "hello"
    server_id: str


class ErrorDetail(WireModel):
    code: str
    message: str


class ErrorResponse(WireModel):
    error: ErrorDetail
