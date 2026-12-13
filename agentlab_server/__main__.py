"""在回环地址启动平台服务。"""

from agentlab_server.config import ServerConfig


def main() -> None:
    try:
        import uvicorn
        from agentlab_server.app import create_app
    except ModuleNotFoundError as exc:
        if exc.name not in {"uvicorn", "fastapi", "sse_starlette"}:
            raise
        raise SystemExit("请先安装 server 依赖，或运行 uv run --extra server agentlab-server") from exc
    try:
        config = ServerConfig.from_env()
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    uvicorn.run(create_app(), host="127.0.0.1", port=config.port)


if __name__ == "__main__":
    main()
