"""沿用 OpenMausBot 的实例游标和有限重放。所有浏览器共享一个环形缓冲区。"""

import asyncio
import json
from collections import deque
from collections.abc import AsyncIterator

from anyio import Event, create_task_group


class EventHub:
    def __init__(self, server_id: str, capacity: int = 500, max_bytes: int = 8_000_000):
        self.server_id = server_id
        self._seq = self._size = 0
        self._capacity, self._max_bytes = capacity, max_bytes
        self._frames: deque[tuple[int, str, int]] = deque()
        self._changed = asyncio.Event()

    @property
    def cursor(self):
        return f"{self.server_id}:{self._seq}"

    def publish(self, kind: str, **data) -> None:
        self._seq += 1
        if kind == "runtime":
            data["event"]["eventId"] = self.cursor
        payload = json.dumps(dict(kind=kind, cursor=self.cursor, **data), ensure_ascii=False)
        size = len(payload.encode())
        self._frames.append((self._seq, payload, size))
        self._size += size
        while len(self._frames) > self._capacity or self._size > self._max_bytes:
            self._size -= self._frames.popleft()[2]
        self._changed.set()
        self._changed = asyncio.Event()

    def _covered(self, seq: int) -> bool:
        return self._seq - len(self._frames) <= seq <= self._seq

    async def frames(self, since: str, shutdown: Event) -> AsyncIterator[dict[str, str]]:
        server, _, suffix = since.partition(":")
        seq = int(suffix) if server == self.server_id and len(suffix) < 20 and suffix.isdecimal() else -1
        resumed = self._covered(seq)
        if not resumed:
            seq = self._seq
        yield {"data": json.dumps(dict(kind="hello", serverId=self.server_id, cursor=self.cursor, resumed=resumed))}
        while not shutdown.is_set():
            if not self._covered(seq):
                return  # 消费太慢，客户端重新握手并获取快照。
            if seq < self._seq:
                seq, payload, _ = self._frames[seq - self._seq]
                yield {"id": f"{self.server_id}:{seq}", "data": payload}
                continue
            changed = self._changed
            async with create_task_group() as tasks:
                async def stop():
                    await shutdown.wait()
                    tasks.cancel_scope.cancel()

                tasks.start_soon(stop)
                await changed.wait()
                tasks.cancel_scope.cancel()
