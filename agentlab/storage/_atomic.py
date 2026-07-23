"""Small atomic-file and POSIX lock helpers shared by v4 stores."""

from __future__ import annotations

import json
import os
import tempfile
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator


class LockUnavailableError(RuntimeError):
    """Raised when a lifecycle lock is already owned by another process."""


class LifecycleLock:
    """Hold one non-blocking advisory lock until ``close`` is called."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._handle = path.open("a+", encoding="utf-8")
        try:
            self.path.chmod(0o600)
        except OSError:
            pass
        try:
            import fcntl

            fcntl.flock(self._handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except ImportError:  # pragma: no cover - AgentLab currently targets POSIX terminals
            pass
        except BlockingIOError as exc:
            self._handle.close()
            raise LockUnavailableError(f"Storage lock is already held: {path}") from exc

    def close(self) -> None:
        if self._handle.closed:
            return
        try:
            import fcntl

            fcntl.flock(self._handle.fileno(), fcntl.LOCK_UN)
        except ImportError:  # pragma: no cover
            pass
        finally:
            self._handle.close()

    def __enter__(self) -> "LifecycleLock":
        return self

    def __exit__(self, *_args: object) -> None:
        self.close()


@contextmanager
def exclusive_lock(path: Path) -> Iterator[None]:
    """Hold an advisory process lock without introducing a third-party dependency."""

    path.parent.mkdir(parents=True, exist_ok=True)
    handle = path.open("a+", encoding="utf-8")
    try:
        path.chmod(0o600)
    except OSError:
        pass
    try:
        try:
            import fcntl

            fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        except ImportError:  # pragma: no cover - AgentLab currently targets POSIX terminals
            pass
        yield
    finally:
        try:
            import fcntl

            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
        except ImportError:  # pragma: no cover
            pass
        handle.close()


def atomic_write_bytes(path: Path, data: bytes, *, mode: int = 0o600) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, raw_path = tempfile.mkstemp(prefix=f".{path.name}.", dir=str(path.parent))
    temp = Path(raw_path)
    try:
        os.fchmod(fd, mode)
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp, path)
        try:
            directory_fd = os.open(path.parent, os.O_RDONLY)
            try:
                os.fsync(directory_fd)
            finally:
                os.close(directory_fd)
        except OSError:
            pass
    finally:
        temp.unlink(missing_ok=True)


def atomic_write_json(path: Path, value: Any) -> None:
    atomic_write_bytes(path, (json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2) + "\n").encode("utf-8"))


def durable_unlink(path: Path) -> None:
    """Remove a file and durably record the directory entry change when possible."""

    path.unlink(missing_ok=True)
    try:
        directory_fd = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
    except OSError:
        pass
