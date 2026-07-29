"""Session-scoped lifecycle and durable output for Bash process groups."""

from __future__ import annotations

import asyncio
import inspect
import json
import os
import signal
import re
from time import monotonic
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Awaitable, Callable, Literal
from uuid import uuid4

from agentlab.storage._atomic import atomic_write_json


ShellJobStatus = Literal["queued", "running", "awaiting_input", "completed", "failed", "stopped", "interrupted"]
_INTERACTIVE_PROMPT_RE = re.compile(r"(?:password|passphrase|username|enter .*:|\[y/n\]|\(y/n\)|continue\?)[^\n]*$", re.IGNORECASE)
CompletionCallback = Callable[["ShellJobRecord"], Awaitable[None] | None]
CleanupCallback = Callable[[], Awaitable[None] | None]


def _now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


@dataclass(slots=True)
class ShellJobRecord:
    job_id: str
    command: str
    cwd: str
    status: ShellJobStatus = "queued"
    pid: int | None = None
    return_code: int | None = None
    started_at: str = ""
    completed_at: str = ""
    output_path: str = ""
    output_ref: str = ""
    sandboxed: bool = True
    timed_out: bool = False
    backgrounded: bool = False
    stopped: bool = False
    final_cwd: str = ""
    blocked_hosts: tuple[str, ...] = ()
    sandbox_status: dict[str, object] | None = None
    sandbox_violations: tuple[dict[str, str], ...] = ()
    partial_execution: bool = False
    effective_network_policy: dict[str, object] | None = None
    transaction_id: str = ""
    rewindable: bool = False
    transaction_state: str = ""
    awaiting_input: bool = False


@dataclass(slots=True)
class ActiveShellJob:
    record: ShellJobRecord
    process: asyncio.subprocess.Process
    stdout: list[str]
    stderr: list[str]
    completion: asyncio.Task[None] | None = None


class ShellJobManager:
    _instances: dict[str, "ShellJobManager"] = {}

    def __init__(self, session: Any) -> None:
        self.session = session
        self.root = Path(session.session_dir) / "shell-jobs"
        self.root.mkdir(parents=True, exist_ok=True, mode=0o700)
        self.active: dict[str, ActiveShellJob] = {}
        self.notify: Callable[[str, dict[str, Any]], Awaitable[None] | None] | None = None
        self._mark_stale_interrupted()

    @classmethod
    def for_session(cls, session: Any) -> "ShellJobManager":
        key = str(Path(session.session_dir).resolve())
        manager = cls._instances.get(key)
        if manager is None:
            manager = cls(session)
            cls._instances[key] = manager
        return manager

    async def start(
        self,
        *,
        argv: list[str],
        cwd: Path,
        env: dict[str, str],
        command: str,
        sandboxed: bool,
        final_cwd_path: Path,
        emit_progress,
        output_limit: int,
        interactive_stall_ms: int = 20_000,
        blocked_hosts: Callable[[], set[str]] | None = None,
        on_complete: CompletionCallback | None = None,
        cleanup: CleanupCallback | None = None,
    ) -> ActiveShellJob:
        job_id = f"bash-{uuid4().hex[:16]}"
        job_dir = self.root / job_id
        job_dir.mkdir(parents=True, exist_ok=False, mode=0o700)
        output_path = job_dir / "output.log"
        output_path.touch(mode=0o600)
        process = await asyncio.create_subprocess_exec(
            *argv,
            cwd=cwd,
            env=env,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            stdin=asyncio.subprocess.DEVNULL,
            preexec_fn=os.setsid if hasattr(os, "setsid") else None,
        )
        record = ShellJobRecord(
            job_id=job_id,
            command=command,
            cwd=str(cwd),
            status="running",
            pid=process.pid,
            started_at=_now(),
            output_path=str(output_path),
            sandboxed=sandboxed,
        )
        active = ActiveShellJob(record, process, [], [])
        self.active[job_id] = active
        self._save(record)
        self._event("shell_job_started", record)
        active.completion = asyncio.create_task(
            self._complete(
                active,
                output_path,
                final_cwd_path,
                emit_progress,
                output_limit,
                interactive_stall_ms,
                blocked_hosts=blocked_hosts,
                on_complete=on_complete,
                cleanup=cleanup,
            ),
            name=f"shell-job:{job_id}",
        )
        return active

    async def wait(self, job: ActiveShellJob, timeout_ms: int) -> bool:
        if job.completion is None:
            return False
        try:
            await asyncio.wait_for(asyncio.shield(job.completion), timeout=timeout_ms / 1000)
            return True
        except asyncio.TimeoutError:
            return False

    async def stop(self, job_id: str) -> ShellJobRecord | None:
        job = self.active.get(job_id)
        if job is None:
            return self.read(job_id)
        job.record.stopped = True
        self._signal(job.process, signal.SIGTERM)
        try:
            await asyncio.wait_for(job.process.wait(), timeout=2)
        except asyncio.TimeoutError:
            self._signal(job.process, signal.SIGKILL)
            await job.process.wait()
        if job.completion is not None:
            await job.completion
        return job.record

    async def interrupt(self, job_id: str) -> ShellJobRecord | None:
        job = self.active.get(job_id)
        if job is None:
            return self.read(job_id)
        job.record.status = "interrupted"
        self._signal(job.process, signal.SIGTERM)
        try:
            await asyncio.wait_for(job.process.wait(), timeout=2)
        except asyncio.TimeoutError:
            self._signal(job.process, signal.SIGKILL)
            await job.process.wait()
        if job.completion is not None:
            await job.completion
        return job.record

    async def stop_all(self) -> None:
        for job_id in list(self.active):
            await self.stop(job_id)

    def terminate_all_now(self) -> None:
        for job in list(self.active.values()):
            job.record.stopped = True
            self._signal(job.process, signal.SIGTERM)

    def release(self) -> None:
        key = str(Path(self.session.session_dir).resolve())
        self._instances.pop(key, None)

    def read(self, job_id: str) -> ShellJobRecord | None:
        path = self.root / job_id / "metadata.json"
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
            raw["blocked_hosts"] = tuple(raw.get("blocked_hosts") or ())
            raw["sandbox_violations"] = tuple(raw.get("sandbox_violations") or ())
            return ShellJobRecord(**raw)
        except (OSError, ValueError, TypeError, json.JSONDecodeError):
            return None

    def read_output(self, job_id: str, *, offset: int = 0, limit: int = 30_000) -> tuple[str, int, bool]:
        record = self.read(job_id)
        if record is None:
            raise FileNotFoundError(job_id)
        path = Path(record.output_path)
        data = path.read_bytes() if path.exists() else b""
        start = max(0, offset)
        selected = data[start : start + max(1, limit)]
        next_offset = start + len(selected)
        return selected.decode("utf-8", errors="replace"), next_offset, next_offset < len(data)

    def list(self) -> list[ShellJobRecord]:
        records = [record for path in sorted(self.root.glob("*/metadata.json")) if (record := self.read(path.parent.name))]
        return sorted(records, key=lambda item: item.started_at, reverse=True)

    async def _complete(
        self,
        job: ActiveShellJob,
        output_path: Path,
        final_cwd_path: Path,
        emit_progress,
        output_limit: int,
        interactive_stall_ms: int,
        *,
        blocked_hosts: Callable[[], set[str]] | None,
        on_complete: CompletionCallback | None,
        cleanup: CleanupCallback | None,
    ) -> None:
        lock = asyncio.Lock()
        captured = 0
        last_output_at = monotonic()
        saw_interactive_prompt = False

        async def drain(stream: asyncio.StreamReader | None, channel: str, bucket: list[str]) -> None:
            nonlocal captured, last_output_at, saw_interactive_prompt
            if stream is None:
                return
            while True:
                chunk = await stream.read(8192)
                if not chunk:
                    return
                text = chunk.decode("utf-8", errors="replace")
                last_output_at = monotonic()
                saw_interactive_prompt = saw_interactive_prompt or bool(_INTERACTIVE_PROMPT_RE.search(text))
                if captured < output_limit:
                    remaining = output_limit - captured
                    bucket.append(text[:remaining])
                    captured += min(len(text), remaining)
                async with lock:
                    with output_path.open("ab") as handle:
                        handle.write(f"[{channel}] ".encode("utf-8") + chunk)
                await emit_progress({"channel": channel, "chunk": text, "shell_job_id": job.record.job_id})
                if output_path.exists() and output_path.stat().st_size % (64 * 1024) < len(chunk):
                    try:
                        self.session.append(
                            "shell_job_progress",
                            {"job_id": job.record.job_id, "channel": channel, "output_bytes": output_path.stat().st_size},
                        )
                    except Exception:
                        pass

        readers = [
            asyncio.create_task(drain(job.process.stdout, "stdout", job.stdout)),
            asyncio.create_task(drain(job.process.stderr, "stderr", job.stderr)),
        ]
        async def watchdog() -> None:
            while job.process.returncode is None:
                await asyncio.sleep(0.25)
                if not job.record.backgrounded or not saw_interactive_prompt:
                    continue
                if (monotonic() - last_output_at) * 1000 < interactive_stall_ms:
                    continue
                job.record.awaiting_input = True
                job.record.status = "awaiting_input"
                job.record.stopped = True
                self._signal(job.process, signal.SIGTERM)
                return

        watchdog_task = asyncio.create_task(watchdog(), name=f"shell-job-watchdog:{job.record.job_id}")
        try:
            await job.process.wait()
            await asyncio.gather(*readers)
        except asyncio.CancelledError:
            self._signal(job.process, signal.SIGTERM)
            await job.process.wait()
            await asyncio.gather(*readers, return_exceptions=True)
            job.record.status = "interrupted"
            raise
        finally:
            watchdog_task.cancel()
            await asyncio.gather(watchdog_task, return_exceptions=True)
            job.record.return_code = job.process.returncode
            job.record.completed_at = _now()
            if job.record.status == "awaiting_input":
                pass
            elif job.record.stopped:
                job.record.status = "stopped"
            elif job.record.status not in {"interrupted", "awaiting_input"}:
                job.record.status = "completed" if job.process.returncode == 0 else "failed"
            try:
                final_cwd = Path(final_cwd_path.read_text(encoding="utf-8").strip()).resolve()
                job.record.final_cwd = str(final_cwd)
            except (OSError, ValueError):
                pass
            if blocked_hosts is not None:
                job.record.blocked_hosts = tuple(sorted(blocked_hosts()))
            try:
                if output_path.exists():
                    artifact = self.session.artifacts.put(output_path.read_bytes(), display_name=f"{job.record.job_id}.log")
                    job.record.output_ref = f"artifacts/{artifact.sha256}"
            except OSError:
                pass
            if on_complete is not None:
                try:
                    await _maybe_await(on_complete(job.record))
                except Exception as exc:
                    job.record.rewindable = False
                    job.record.transaction_state = f"error:{type(exc).__name__}"
            self._save(job.record)
            self.active.pop(job.record.job_id, None)
            event = (
                "shell_job_awaiting_input"
                if job.record.status == "awaiting_input"
                else "shell_job_stopped"
                if job.record.stopped
                else "shell_job_interrupted"
                if job.record.status == "interrupted"
                else "shell_job_completed"
            )
            self._event(event, job.record)
            if cleanup is not None:
                try:
                    await _maybe_await(cleanup())
                except Exception:
                    pass

    def _save(self, record: ShellJobRecord) -> None:
        atomic_write_json(self.root / record.job_id / "metadata.json", asdict(record))

    def _event(self, event: str, record: ShellJobRecord) -> None:
        payload = asdict(record)
        try:
            self.session.append(event, payload, force_fsync=event in {"shell_job_completed", "shell_job_stopped", "shell_job_interrupted", "shell_job_awaiting_input"})
        except Exception:
            pass
        if self.notify is not None:
            try:
                result = self.notify(event, payload)
                if inspect.isawaitable(result):
                    asyncio.create_task(result)
            except Exception:
                pass

    def _mark_stale_interrupted(self) -> None:
        for path in self.root.glob("*/metadata.json"):
            record = self.read(path.parent.name)
            if record is None or record.status not in {"queued", "running"}:
                continue
            record.status = "interrupted"
            record.completed_at = _now()
            self._save(record)
            self._event("shell_job_interrupted", record)

    @staticmethod
    def _signal(process: asyncio.subprocess.Process, sig: signal.Signals) -> None:
        if process.returncode is not None:
            return
        try:
            if hasattr(os, "killpg") and process.pid:
                os.killpg(process.pid, sig)
            elif sig == signal.SIGKILL:
                process.kill()
            else:
                process.terminate()
        except ProcessLookupError:
            return


async def _maybe_await(value: object) -> None:
    if inspect.isawaitable(value):
        await value
