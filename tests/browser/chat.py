"""Opt-in Playwright smoke test. Run from the repo root, after building frontend/."""

import asyncio
from contextlib import ExitStack, contextmanager
import os
from pathlib import Path
import socket
import subprocess
from tempfile import TemporaryDirectory
import threading
import time
from urllib.request import urlopen

import uvicorn

from agentlab.providers.base import ProviderEvent, ToolCall
from agentlab_server.app import create_app
from agentlab_server.config import ServerConfig
from tests.conftest import FakeProvider


class BrowserProvider(FakeProvider):
    async def stream(self, messages, *args, **kwargs):
        self.requests.append(messages)
        last = messages[-1]
        text = last["content"]
        if last["role"] == "tool":
            yield ProviderEvent("message_done", content="工具调用结束")
        elif text == "快速整段":
            value = "连续中文打字机效果" * 16
            yield ProviderEvent("content_delta", content=value)
            yield ProviderEvent("message_done", content=value)
        elif text in {"批准写入", "拒绝写入"}:
            yield ProviderEvent("message_done", tool_calls=[
                ToolCall("write", "Write", {"file_path": str(self.target), "content": "{}"}),
            ])
        elif text.endswith("等待停止"):
            yield ProviderEvent("content_delta", content="正在等待下一步操作")
            await asyncio.Event().wait()
        else:
            yield ProviderEvent("content_delta", content="中文实时")
            await asyncio.sleep(.35)
            yield ProviderEvent("content_delta", content="回复已完成")
            yield ProviderEvent("message_done", content="中文实时回复已完成")


def port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def ready(url):
    for _ in range(150):
        try:
            with urlopen(url, timeout=.3):
                return
        except OSError:
            time.sleep(.1)
    raise TimeoutError(url)


@contextmanager
def vite(server_port, preview=False):
    local = port()
    args = ["node", "node_modules/vite/bin/vite.js", *(["preview"] if preview else []), "--port", str(local)]
    url = f"http://127.0.0.1:{local}"
    with subprocess.Popen(args, cwd="frontend", env=dict(os.environ, AGENTLAB_SERVER_PORT=str(server_port))) as proc:
        try:
            ready(url)
            yield url
        finally:
            proc.terminate()


def main():
    browser_env = os.environ.copy()
    with TemporaryDirectory() as tmp, ExitStack() as stack:
        os.environ["HOME"] = str(Path(tmp) / "home")
        root = Path(tmp).resolve() / "project"
        provider = BrowserProvider([])
        provider.target = root / ".agentlab/settings.json"
        provider.target.parent.mkdir(parents=True)
        local = port()
        app = create_app(ServerConfig(port=local, workspace=root), provider=provider)
        server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=local, log_level="warning"))
        thread = threading.Thread(target=server.run, daemon=True)
        thread.start()
        try:
            ready(f"http://127.0.0.1:{local}/api/health")
            dev = stack.enter_context(vite(local))
            prod = stack.enter_context(vite(local, preview=True))
            subprocess.run(["node", "tests/browser/chat.cjs", dev, prod], env=browser_env, check=True, timeout=75)
            assert provider.target.read_text() == "{}"
            assert len(provider.requests) == 10, "a request was lost or delivered twice"
        finally:
            server.should_exit = True
            thread.join(timeout=5)
            assert not thread.is_alive()


if __name__ == "__main__":
    main()
