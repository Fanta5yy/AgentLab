"""平台 SQLite 连接只在专用线程上使用。每次调用对应一个短事务。"""

import asyncio
import sqlite3
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import TypeVar

T = TypeVar("T")


class Database:
    def __init__(self, path: Path):
        self.path = path
        self._worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="platform-db")
        self._connection: sqlite3.Connection | None = None

    async def __aenter__(self):
        try:
            await asyncio.get_running_loop().run_in_executor(self._worker, self._open)
        except BaseException:
            await self.__aexit__()
            raise
        return self

    def _open(self):
        self.path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        self.path.touch(mode=0o600, exist_ok=True)
        db = self._connection = sqlite3.connect(self.path, timeout=0)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys=ON")
        # Phase 2 只有一个所有者。先拿独占锁，避免另一个服务误把执行中的轮次判为中断。
        db.execute("PRAGMA locking_mode=EXCLUSIVE")
        try:
            db.execute("BEGIN EXCLUSIVE")
        except sqlite3.OperationalError as exc:
            raise RuntimeError("无法独占聊天数据库，请检查该工作区是否已启动服务") from exc
        db.commit()

    def _transaction(self, fn, args):
        assert self._connection is not None
        with self._connection as db:
            return fn(db, *args)

    async def run(self, fn: Callable[..., T], *args) -> T:
        return await asyncio.get_running_loop().run_in_executor(self._worker, self._transaction, fn, args)

    async def __aexit__(self, *_):
        if self._connection:
            await asyncio.get_running_loop().run_in_executor(self._worker, self._connection.close)
        self._worker.shutdown()
