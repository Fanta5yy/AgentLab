"""在回环地址启动平台服务。"""

import argparse
from dataclasses import replace
from pathlib import Path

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
        parser = argparse.ArgumentParser(description="启动本机 AgentLab Web 服务")
        parser.add_argument("--workspace", type=Path, help="授权私聊使用的项目目录，省略时仅提供空工作区")
        args = parser.parse_args()
        config = ServerConfig.from_env()
        if args.workspace:
            path = args.workspace.expanduser().resolve()
            if not path.is_dir():
                parser.error("工作区必须是已存在的目录")
            config = replace(config, workspace=path)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    uvicorn.run(create_app(config), host="127.0.0.1", port=config.port)


if __name__ == "__main__":
    main()
