"""平台的只读启动接口。"""

from collections.abc import AsyncIterator

from anyio import Event
from fastapi import APIRouter, Request
from sse_starlette import EventSourceResponse

from agentlab_server.contracts import Health, Hello, Snapshot

router = APIRouter(prefix="/api")


@router.get("/health")
async def health(request: Request) -> Health:
    return Health(server_id=request.state.server_id)


@router.get("/bots")
async def snapshot(request: Request) -> Snapshot:
    return Snapshot(server_id=request.state.server_id, bots=[], groups=[])


async def frames(server_id: str, shutdown: Event) -> AsyncIterator[dict[str, str]]:
    yield {"data": Hello(server_id=server_id).model_dump_json(by_alias=True)}
    # 正常停服时让生成器结束，代理才能把完整的流结束标记转发给浏览器。
    await shutdown.wait()


@router.get("/events", response_class=EventSourceResponse)
async def events(request: Request) -> EventSourceResponse:
    shutdown = Event()
    return EventSourceResponse(
        frames(request.state.server_id, shutdown),
        ping=15,
        send_timeout=10,
        shutdown_event=shutdown,
        shutdown_grace_period=1,
    )
