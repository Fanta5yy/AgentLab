"""可信 Python 调用方的单次决策。项目授权和永久权限不通过此接口修改。"""

from dataclasses import dataclass
from typing import Literal

from pydantic import BaseModel, ConfigDict


@dataclass(frozen=True, slots=True)
class Question:
    text: str
    options: tuple[str, ...]
    multiple: bool


@dataclass(frozen=True, slots=True)
class DecisionPrompt:
    id: str
    kind: str
    tool: str = ""
    target: str = ""
    preview: str = ""
    questions: tuple[Question, ...] = ()
    outcome: str = ""


class DecisionResponse(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    action: Literal["approve", "deny", "answer"]
    answers: tuple[str | tuple[str, ...], ...] = ()
