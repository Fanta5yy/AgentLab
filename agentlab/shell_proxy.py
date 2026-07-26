"""Loopback HTTP/HTTPS CONNECT proxy enforcing one shared hostname policy."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from typing import Awaitable, Callable
from urllib.parse import urlsplit


DomainApproval = Callable[[str], Awaitable[bool]]
DomainDecisionSink = Callable[[str, str], None]


def normalize_domain(host: str) -> str:
    return host.strip().lower().rstrip(".")


def domain_matches(host: str, pattern: str) -> bool:
    host = normalize_domain(host)
    pattern = normalize_domain(pattern)
    if pattern == "*":
        return True
    if pattern.startswith("*."):
        suffix = pattern[1:]
        return host.endswith(suffix) and host != suffix[1:]
    return host == pattern


@dataclass(slots=True)
class DomainPolicy:
    allowed_patterns: tuple[str, ...] = ()
    denied_patterns: tuple[str, ...] = ()
    session_allowed: set[str] = field(default_factory=set)

    def decision(self, host: str) -> str:
        host = normalize_domain(host)
        if not host or any(domain_matches(host, pattern) for pattern in self.denied_patterns):
            return "deny"
        if host in self.session_allowed or any(domain_matches(host, pattern) for pattern in self.allowed_patterns):
            return "allow"
        return "ask"

    def allow_for_session(self, host: str) -> bool:
        host = normalize_domain(host)
        if self.decision(host) == "deny":
            return False
        self.session_allowed.add(host)
        return True


@dataclass(slots=True)
class DomainProxy:
    policy: DomainPolicy
    request_approval: DomainApproval | None = None
    interactive: bool = True
    on_decision: DomainDecisionSink | None = None
    blocked_hosts: set[str] = field(default_factory=set)
    server: asyncio.AbstractServer | None = None

    async def start(self) -> None:
        self.server = await asyncio.start_server(self._handle, "127.0.0.1", 0)

    @property
    def port(self) -> int:
        if self.server is None or not self.server.sockets:
            return 0
        return int(self.server.sockets[0].getsockname()[1])

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    async def close(self) -> None:
        if self.server is None:
            return
        self.server.close()
        await self.server.wait_closed()
        self.server = None

    async def _handle(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            request_line = await asyncio.wait_for(reader.readline(), timeout=10)
            if not request_line:
                return
            line = request_line.decode("latin-1", errors="replace").rstrip("\r\n")
            method, target, version = (line.split(" ", 2) + ["", ""])[:3]
            headers: list[bytes] = []
            host_header = ""
            while True:
                raw = await asyncio.wait_for(reader.readline(), timeout=10)
                if raw in {b"", b"\r\n", b"\n"}:
                    break
                headers.append(raw)
                if raw.lower().startswith(b"host:"):
                    host_header = raw.split(b":", 1)[1].decode("latin-1", errors="replace").strip()
            if method.upper() == "CONNECT":
                host, port = _split_host_port(target, 443)
                if not await self._allowed(host):
                    await _reject(writer, 403, f"Host not approved: {host}")
                    return
                upstream_reader, upstream_writer = await asyncio.open_connection(host, port)
                writer.write(b"HTTP/1.1 200 Connection Established\r\n\r\n")
                await writer.drain()
                await _tunnel(reader, writer, upstream_reader, upstream_writer)
                return
            parsed = urlsplit(target)
            host, port = _split_host_port(parsed.netloc or host_header, 80)
            if not host or not await self._allowed(host):
                await _reject(writer, 403, f"Host not approved: {host or '<missing>'}")
                return
            upstream_reader, upstream_writer = await asyncio.open_connection(host, port)
            path = parsed.path or "/"
            if parsed.query:
                path += "?" + parsed.query
            upstream_writer.write(f"{method} {path} {version or 'HTTP/1.1'}\r\n".encode("latin-1"))
            for header in headers:
                if not header.lower().startswith((b"proxy-connection:", b"connection:")):
                    upstream_writer.write(header)
            upstream_writer.write(b"Connection: close\r\n\r\n")
            await upstream_writer.drain()
            await _relay(upstream_reader, writer)
            upstream_writer.close()
            await upstream_writer.wait_closed()
        except (OSError, asyncio.TimeoutError, ValueError):
            if not writer.is_closing():
                await _reject(writer, 502, "Proxy connection failed")
        finally:
            writer.close()
            try:
                await writer.wait_closed()
            except OSError:
                pass

    async def _allowed(self, host: str) -> bool:
        host = normalize_domain(host)
        decision = self.policy.decision(host)
        if decision == "allow":
            self._emit(host, "allow")
            return True
        if decision == "deny" or not self.interactive or self.request_approval is None:
            self.blocked_hosts.add(host)
            self._emit(host, "deny")
            return False
        try:
            approved = await self.request_approval(host)
        except Exception:
            approved = False
        if approved and self.policy.allow_for_session(host):
            self._emit(host, "session_allow")
            return True
        self.blocked_hosts.add(host)
        self._emit(host, "deny")
        return False

    def _emit(self, host: str, decision: str) -> None:
        if self.on_decision is not None:
            self.on_decision(host, decision)


def _split_host_port(value: str, default_port: int) -> tuple[str, int]:
    raw = value.strip()
    if raw.startswith("[") and "]" in raw:
        host, _, suffix = raw[1:].partition("]")
        return host, int(suffix[1:]) if suffix.startswith(":") else default_port
    host, separator, port = raw.rpartition(":")
    if separator and port.isdigit():
        return host, int(port)
    return raw, default_port


async def _reject(writer: asyncio.StreamWriter, status: int, message: str) -> None:
    body = message.encode("utf-8")
    writer.write(f"HTTP/1.1 {status} Error\r\nContent-Length: {len(body)}\r\nConnection: close\r\n\r\n".encode("ascii") + body)
    await writer.drain()


async def _relay(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
    while chunk := await reader.read(65536):
        writer.write(chunk)
        await writer.drain()


async def _tunnel(
    client_reader: asyncio.StreamReader,
    client_writer: asyncio.StreamWriter,
    upstream_reader: asyncio.StreamReader,
    upstream_writer: asyncio.StreamWriter,
) -> None:
    async def pump(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            await _relay(reader, writer)
        finally:
            writer.close()

    await asyncio.gather(
        pump(client_reader, upstream_writer),
        pump(upstream_reader, client_writer),
        return_exceptions=True,
    )
