"""组装 API，每次服务启动分配新的实例标识，供客户端判断是否需要刷新快照。"""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from uuid import uuid4

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException

from agentlab_server.api import router
from agentlab_server.contracts import ErrorDetail, ErrorResponse
from agentlab_server.execution import ExecutionHost


@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncIterator[dict[str, object]]:
    host = ExecutionHost()
    try:
        yield {"server_id": uuid4().hex, "execution": host}
    finally:
        await host.close()


def error(status: int, code: str, message: str, headers: dict[str, str] | None = None) -> JSONResponse:
    body = ErrorResponse(error=ErrorDetail(code=code, message=message))
    return JSONResponse(body.model_dump(), status_code=status, headers=headers)


def create_app() -> FastAPI:
    app = FastAPI(title="AgentLab", lifespan=lifespan, docs_url=None, redoc_url=None)
    app.include_router(router)

    @app.exception_handler(HTTPException)
    async def http_error(_: Request, exc: HTTPException) -> JSONResponse:
        return error(exc.status_code, f"http_{exc.status_code}", str(exc.detail), exc.headers)

    @app.exception_handler(RequestValidationError)
    async def invalid_request(_: Request, exc: RequestValidationError) -> JSONResponse:
        return error(422, "invalid_request", "请求参数不符合接口约定")

    @app.exception_handler(Exception)
    async def internal_error(_: Request, exc: Exception) -> JSONResponse:
        return error(500, "internal_error", "服务内部错误")

    return app
