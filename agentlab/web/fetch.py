"""SSRF-safe, DNS-pinned HTTP fetching for public web research."""

from __future__ import annotations

import asyncio
import ssl
from dataclasses import dataclass
from typing import Iterable
from urllib.parse import urljoin, urlsplit

from agentlab.security.network import NetworkTargetError, resolve_public_network_target
from agentlab.web.config import normalize_host

MAX_RESPONSE_BYTES = 5 * 1024 * 1024
MAX_REDIRECTS = 5
HEADER_LIMIT = 64 * 1024


class WebFetchError(Exception):
    def __init__(
        self,
        error_type: str,
        message: str,
        *,
        content_type: str = "",
        redirect_url: str = "",
        http_status: int | None = None,
    ) -> None:
        super().__init__(message)
        self.error_type = error_type
        self.message = message
        self.content_type = content_type
        self.redirect_url = redirect_url
        self.http_status = http_status


@dataclass(frozen=True, slots=True)
class FetchTarget:
    url: str
    scheme: str
    host: str
    port: int
    path_and_query: str
    addresses: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class FetchResponse:
    url: str
    status: int
    reason: str
    headers: dict[str, str]
    body: bytes

    @property
    def content_type(self) -> str:
        return self.headers.get("content-type", "")


async def fetch_public_url(
    url: str,
    *,
    allowed_hosts: Iterable[str],
    allowed_ports: Iterable[int] | None = None,
    timeout_seconds: int,
    max_bytes: int = MAX_RESPONSE_BYTES,
) -> FetchResponse:
    """Fetch a public URL while pinning each hop to pre-validated DNS answers."""

    # Kept in the signature for callers from the previous policy shape.  Web
    # Fetch now deliberately stops at every cross-host redirect, so the target
    # can be independently authorized by public_web_read before another GET.
    del allowed_hosts
    current = url
    for redirect_count in range(MAX_REDIRECTS + 1):
        target = await resolve_public_target(current, allowed_ports=allowed_ports)
        response = await _request(target, timeout_seconds=timeout_seconds, max_bytes=max_bytes)
        if response.status not in {301, 302, 303, 307, 308}:
            return response
        location = response.headers.get("location", "").strip()
        if not location:
            return response
        if redirect_count >= MAX_REDIRECTS:
            raise WebFetchError("blocked_by_policy", f"Too many redirects (maximum {MAX_REDIRECTS}).")
        next_url = urljoin(current, location)
        next_target = await resolve_public_target(next_url, allowed_ports=allowed_ports)
        if next_target.host != target.host:
            raise WebFetchError(
                "redirect_requires_approval",
                f"Redirect from {target.host} requires approval for {next_target.host}.",
                redirect_url=next_url,
            )
        current = next_url
    raise WebFetchError("blocked_by_policy", f"Too many redirects (maximum {MAX_REDIRECTS}).")


async def resolve_public_target(url: str, *, allowed_ports: Iterable[int] | None = None) -> FetchTarget:
    """Validate a URL and resolve every address before opening a socket."""

    parts = urlsplit(url)
    scheme = parts.scheme.lower()
    if scheme not in {"http", "https"}:
        raise WebFetchError("blocked_by_policy", "URL must use http:// or https://")
    if parts.username is not None or parts.password is not None:
        raise WebFetchError("blocked_by_policy", "URLs with embedded credentials are not allowed.")
    host = normalize_host(parts.hostname or "")
    if not host:
        raise WebFetchError("blocked_by_policy", "A public hostname is required.")
    try:
        port = parts.port or (443 if scheme == "https" else 80)
    except ValueError as exc:
        raise WebFetchError("blocked_by_policy", "URL contains an invalid port.") from exc
    try:
        resolved = await resolve_public_network_target(host, port, allowed_ports=allowed_ports)
    except NetworkTargetError as exc:
        raise _web_target_error(exc) from exc
    path = parts.path or "/"
    if parts.query:
        path += "?" + parts.query
    return FetchTarget(url=url, scheme=scheme, host=resolved.host, port=resolved.port, path_and_query=path, addresses=resolved.addresses)


async def _public_addresses(host: str, port: int, *, allowed_ports: Iterable[int] | None = None) -> tuple[str, ...]:
    """Compatibility helper for callers that need only pinned addresses."""

    try:
        return (await resolve_public_network_target(host, port, allowed_ports=allowed_ports)).addresses
    except NetworkTargetError as exc:
        raise _web_target_error(exc) from exc


def _web_target_error(error: NetworkTargetError) -> WebFetchError:
    error_type = {
        "network_private_address": "blocked_by_policy",
        "network_ip_literal": "blocked_by_policy",
        "network_dns_error": "dns_error",
        "network_port_not_allowed": "blocked_by_policy",
    }.get(error.error_type, "blocked_by_policy")
    return WebFetchError(error_type, error.message)


async def _request(target: FetchTarget, *, timeout_seconds: int, max_bytes: int) -> FetchResponse:
    last_error: Exception | None = None
    for address in target.addresses:
        writer = None
        try:
            ssl_context = ssl.create_default_context() if target.scheme == "https" else None
            reader, writer = await asyncio.wait_for(
                asyncio.open_connection(
                    address,
                    target.port,
                    ssl=ssl_context,
                    server_hostname=target.host if ssl_context is not None else None,
                    limit=HEADER_LIMIT,
                ),
                timeout=timeout_seconds,
            )
            host_header = target.host if target.port == (443 if target.scheme == "https" else 80) else f"{target.host}:{target.port}"
            request = (
                f"GET {target.path_and_query} HTTP/1.1\r\n"
                f"Host: {host_header}\r\n"
                "User-Agent: AgentLab/0.1\r\n"
                "Accept: text/markdown, text/plain, text/html, application/json;q=0.8, */*;q=0.1\r\n"
                "Accept-Encoding: identity\r\n"
                "Connection: close\r\n\r\n"
            )
            writer.write(request.encode("ascii", errors="strict"))
            await asyncio.wait_for(writer.drain(), timeout=timeout_seconds)
            header_bytes = await asyncio.wait_for(reader.readuntil(b"\r\n\r\n"), timeout=timeout_seconds)
            status, reason, headers = _parse_headers(header_bytes)
            body = await _read_body(reader, headers, max_bytes=max_bytes, timeout_seconds=timeout_seconds)
            return FetchResponse(url=target.url, status=status, reason=reason, headers=headers, body=body)
        except WebFetchError:
            raise
        except ssl.SSLError as exc:
            last_error = exc
        except (OSError, asyncio.TimeoutError, asyncio.IncompleteReadError, asyncio.LimitOverrunError) as exc:
            last_error = exc
        finally:
            if writer is not None:
                writer.close()
                try:
                    await writer.wait_closed()
                except (OSError, ssl.SSLError):
                    pass
    if isinstance(last_error, asyncio.TimeoutError):
        raise WebFetchError("timeout", f"Request timed out after {timeout_seconds}s")
    if isinstance(last_error, ssl.SSLError):
        raise WebFetchError("tls_error", "TLS validation failed for the public host.")
    raise WebFetchError("http_error", " ".join(str(last_error or "Unable to connect").split())[:500])


def _parse_headers(value: bytes) -> tuple[int, str, dict[str, str]]:
    try:
        lines = value.decode("iso-8859-1").split("\r\n")
        _, status_text, reason = lines[0].split(" ", 2)
        status = int(status_text)
    except (UnicodeDecodeError, IndexError, ValueError) as exc:
        raise WebFetchError("http_error", "Invalid HTTP response headers.") from exc
    headers: dict[str, str] = {}
    for line in lines[1:]:
        if not line or ":" not in line:
            continue
        key, header_value = line.split(":", 1)
        headers[key.strip().lower()] = header_value.strip()
    return status, reason, headers


async def _read_body(reader: asyncio.StreamReader, headers: dict[str, str], *, max_bytes: int, timeout_seconds: int) -> bytes:
    length = headers.get("content-length")
    if length:
        try:
            declared = int(length)
        except ValueError as exc:
            raise WebFetchError("http_error", "Invalid Content-Length header.") from exc
        if declared > max_bytes:
            raise WebFetchError("response_too_large", f"Response too large: exceeds {max_bytes} bytes")
        return await asyncio.wait_for(reader.readexactly(declared), timeout=timeout_seconds) if declared else b""
    if "chunked" in headers.get("transfer-encoding", "").lower():
        parts = bytearray()
        while True:
            line = await asyncio.wait_for(reader.readline(), timeout=timeout_seconds)
            size_text = line.split(b";", 1)[0].strip()
            try:
                size = int(size_text, 16)
            except ValueError as exc:
                raise WebFetchError("http_error", "Invalid chunked response.") from exc
            if size == 0:
                await asyncio.wait_for(reader.readline(), timeout=timeout_seconds)
                return bytes(parts)
            if len(parts) + size > max_bytes:
                raise WebFetchError("response_too_large", f"Response too large: exceeds {max_bytes} bytes")
            parts.extend(await asyncio.wait_for(reader.readexactly(size), timeout=timeout_seconds))
            await asyncio.wait_for(reader.readexactly(2), timeout=timeout_seconds)
    body = await asyncio.wait_for(reader.read(max_bytes + 1), timeout=timeout_seconds)
    if len(body) > max_bytes:
        raise WebFetchError("response_too_large", f"Response too large: exceeds {max_bytes} bytes")
    return body
