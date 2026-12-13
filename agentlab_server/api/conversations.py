"""本机 Web 会话。配置工作区时才挂载可写路由。"""

import re
import secrets
from typing import Annotated

from anyio import Event
from fastapi import APIRouter, Depends, Query, Request, Response
from sse_starlette import EventSourceResponse

from agentlab_server.chat.models import ChatError, Command, Interrupt, Respond, Send
from agentlab_server.chat.service import ChatService
from agentlab_server.contracts import Health


def local(request: Request, response: Response):
    headers = request.headers
    host = headers.get("host", "")
    if (not re.fullmatch(r"(?:127\.0\.0\.1|localhost)(?::[0-9]{1,5})?", host)
            or headers.get("origin", "http://" + host) != "http://" + host
            or headers.get("sec-fetch-site", "same-origin") != "same-origin"):
        raise ChatError(403, "origin_denied", "只允许本机同源访问。")
    if request.method == "POST" and (
        headers.get("x-agentlab") != "1" or headers.get("content-type", "").split(";")[0] != "application/json"
    ):
        raise ChatError(403, "invalid_client", "请通过本地工作区发送请求。")
    response.headers["Cache-Control"] = "no-store"


def authenticated(request: Request) -> ChatService:
    cookie = request.cookies.get(request.state.cookie_name, "")
    if not secrets.compare_digest(cookie.encode(), request.state.token.encode()):
        raise ChatError(401, "session_required", "请重新连接本地工作区。")
    return request.state.chat


Chat = Annotated[ChatService, Depends(authenticated)]
Limit = Annotated[int, Query(ge=1, le=100)]
router = APIRouter(prefix="/api", dependencies=[Depends(local)])


@router.get("/health")
async def health(request: Request) -> Health:
    return Health(server_id=request.state.server_id)


@router.post("/session")
async def session(request: Request, response: Response) -> Health:
    response.set_cookie(request.state.cookie_name, request.state.token, httponly=True, samesite="strict", path="/api")
    return Health(server_id=request.state.server_id)


@router.get("/bots")
async def snapshot(chat: Chat, messages: Limit = 50):
    return await chat.snapshot(messages)


@router.get("/threads/{thread_id}/commands")
async def commands(chat: Chat, thread_id: str):
    chat.check(thread_id)
    return {"commands": chat.commands.menu()}


@router.post("/threads/{thread_id}/commands")
async def command(chat: Chat, thread_id: str, body: Command):
    return await chat.submit(chat.commands.run, thread_id, body)


@router.get("/threads/{thread_id}/messages")
async def history(chat: Chat, thread_id: str, before: Annotated[int, Query(gt=0, lt=2**63)] | None = None,
                  limit: Limit = 50):
    return await chat.history(thread_id, before, limit)


@router.post("/bots/{bot_id}/messages", status_code=202)
async def send(chat: Chat, bot_id: str, body: Send):
    return await chat.submit(chat.send, bot_id, body)


@router.post("/bots/{bot_id}/interrupt")
async def interrupt(chat: Chat, bot_id: str, body: Interrupt):
    return await chat.submit(chat.interrupt, bot_id, body)


@router.get("/threads/{thread_id}/requests/{request_id}")
async def details(chat: Chat, thread_id: str, request_id: str):
    return chat.details(thread_id, request_id)


@router.post("/threads/{thread_id}/respond")
async def respond(chat: Chat, thread_id: str, body: Respond):
    return await chat.submit(chat.respond, thread_id, body)


@router.get("/events", response_class=EventSourceResponse)
async def events(request: Request, since: str = ""):
    try:
        chat = authenticated(request)
    except ChatError:
        # 原生 EventSource 无法附加自定义头。未握手的客户端仅获连接提示，不订阅事件。
        async def handshake():
            yield {"data": '{"kind":"session.required"}'}

        return EventSourceResponse(handshake(), headers={"Cache-Control": "no-store"})
    shutdown = Event()
    return EventSourceResponse(
        chat.hub.frames(request.headers.get("last-event-id") or since, shutdown),
        ping=15, send_timeout=10, shutdown_event=shutdown, shutdown_grace_period=1,
        headers={"Cache-Control": "no-store"},
    )
