from __future__ import annotations

import asyncio
import socket

import pytest

from agentlab.security.network import NetworkTargetError, PublicNetworkTarget, resolve_public_network_target
from agentlab.shell.proxy import DomainPolicy, DomainProxy, _open_pinned_connection
from agentlab.web.fetch import fetch_public_url


def _dns_rows(*addresses: str) -> list[tuple[int, int, int, str, tuple[str, int]]]:
    return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", (address, 0)) for address in addresses]


@pytest.mark.asyncio
async def test_public_target_rejects_ip_literals_and_non_global_dns(monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(NetworkTargetError, match="IP address literals") as literal:
        await resolve_public_network_target("8.8.8.8", 443)
    assert literal.value.error_type == "network_ip_literal"
    with pytest.raises(NetworkTargetError, match="Localhost") as localhost:
        await resolve_public_network_target("localhost", 443)
    assert localhost.value.error_type == "network_private_address"

    loop = asyncio.get_running_loop()

    async def mixed_answers(host: str, port: int, **_kwargs: object):
        assert (host, port) == ("approved.example", 443)
        return _dns_rows("8.8.8.8", "127.0.0.1")

    monkeypatch.setattr(loop, "getaddrinfo", mixed_answers)
    with pytest.raises(NetworkTargetError, match="non-public address") as private:
        await resolve_public_network_target("approved.example", 443)
    assert private.value.error_type == "network_private_address"


@pytest.mark.asyncio
async def test_public_target_accepts_only_default_or_explicit_ports(monkeypatch: pytest.MonkeyPatch) -> None:
    loop = asyncio.get_running_loop()

    async def public_answer(_host: str, _port: int, **_kwargs: object):
        return _dns_rows("8.8.8.8")

    monkeypatch.setattr(loop, "getaddrinfo", public_answer)
    with pytest.raises(NetworkTargetError) as blocked:
        await resolve_public_network_target("approved.example", 8443)
    assert blocked.value.error_type == "network_port_not_allowed"

    target = await resolve_public_network_target("approved.example", 8443, allowed_ports=(8443,))
    assert target == PublicNetworkTarget("approved.example", 8443, ("8.8.8.8",))


@pytest.mark.asyncio
async def test_proxy_rejects_non_global_dns_answers(monkeypatch: pytest.MonkeyPatch) -> None:
    proxy = DomainProxy(DomainPolicy(allowed_patterns=("approved.example",)))
    await proxy.start()
    try:
        reader, writer = await asyncio.open_connection("127.0.0.1", proxy.port)
        loop = asyncio.get_running_loop()

        async def private_answer(_host: str, _port: int, **_kwargs: object):
            return _dns_rows("169.254.169.254")

        monkeypatch.setattr(loop, "getaddrinfo", private_answer)
        writer.write(b"CONNECT approved.example:443 HTTP/1.1\r\nHost: approved.example:443\r\n\r\n")
        await writer.drain()
        response = await reader.read()
        assert b"403" in response
        assert b"non-public address" in response
        assert proxy.blocked_hosts == {"approved.example"}
        writer.close()
        await writer.wait_closed()
    finally:
        await proxy.close()


@pytest.mark.asyncio
async def test_proxy_rejects_nonstandard_ports_before_connecting() -> None:
    proxy = DomainProxy(DomainPolicy(allowed_patterns=("approved.example",)))
    await proxy.start()
    try:
        reader, writer = await asyncio.open_connection("127.0.0.1", proxy.port)
        writer.write(b"CONNECT approved.example:8443 HTTP/1.1\r\nHost: approved.example:8443\r\n\r\n")
        await writer.drain()
        response = await reader.read()
        assert b"403" in response
        assert b"Port 8443 is not approved" in response
        assert proxy.blocked_hosts == {"approved.example"}
        writer.close()
        await writer.wait_closed()
    finally:
        await proxy.close()


@pytest.mark.asyncio
async def test_proxy_allows_approved_https_connect_to_a_validated_address(monkeypatch: pytest.MonkeyPatch) -> None:
    """CONNECT authorization is deterministic and independent of a public CDN."""

    from agentlab.shell import proxy as proxy_module

    proxy = DomainProxy(DomainPolicy(allowed_patterns=("approved.example",)))
    await proxy.start()
    connected: list[PublicNetworkTarget] = []

    class UpstreamWriter:
        def write(self, _data: bytes) -> None:
            pass

        async def drain(self) -> None:
            pass

        def close(self) -> None:
            pass

    async def pinned_target(host: str, port: int, **_kwargs: object) -> PublicNetworkTarget:
        assert (host, port) == ("approved.example", 443)
        return PublicNetworkTarget("approved.example", 443, ("8.8.8.8",))

    async def open_pinned(target: PublicNetworkTarget):
        connected.append(target)
        upstream = asyncio.StreamReader()
        upstream.feed_eof()
        return upstream, UpstreamWriter()

    monkeypatch.setattr(proxy_module, "resolve_public_network_target", pinned_target)
    monkeypatch.setattr(proxy_module, "_open_pinned_connection", open_pinned)
    try:
        reader, writer = await asyncio.open_connection("127.0.0.1", proxy.port)
        writer.write(b"CONNECT approved.example:443 HTTP/1.1\r\nHost: approved.example:443\r\n\r\n")
        await writer.drain()
        assert await reader.readuntil(b"\r\n\r\n") == b"HTTP/1.1 200 Connection Established\r\n\r\n"
        assert connected == [PublicNetworkTarget("approved.example", 443, ("8.8.8.8",))]
        writer.close()
        await writer.wait_closed()
    finally:
        await proxy.close()


@pytest.mark.asyncio
async def test_pinned_proxy_connection_uses_resolved_addresses(monkeypatch: pytest.MonkeyPatch) -> None:
    attempts: list[tuple[str, int]] = []
    expected = object()

    async def fake_open(address: str, port: int):
        attempts.append((address, port))
        if address == "8.8.8.8":
            raise OSError("first address unavailable")
        return expected

    monkeypatch.setattr(asyncio, "open_connection", fake_open)
    target = PublicNetworkTarget("approved.example", 443, ("8.8.8.8", "1.1.1.1"))
    assert await _open_pinned_connection(target) is expected
    assert attempts == [("8.8.8.8", 443), ("1.1.1.1", 443)]


@pytest.mark.asyncio
async def test_web_fetch_connects_to_the_validated_dns_address(monkeypatch: pytest.MonkeyPatch) -> None:
    from agentlab.web import fetch as fetch_module

    target = PublicNetworkTarget("approved.example", 80, ("8.8.8.8",))
    attempts: list[tuple[str, int]] = []

    async def fake_resolve(host: str, port: int, *, allowed_ports: object = None) -> PublicNetworkTarget:
        assert (host, port, allowed_ports) == ("approved.example", 80, None)
        return target

    class Writer:
        def write(self, _data: bytes) -> None:
            pass

        async def drain(self) -> None:
            pass

        def close(self) -> None:
            pass

        async def wait_closed(self) -> None:
            pass

    async def fake_open(address: str, port: int, **_kwargs: object):
        attempts.append((address, port))
        reader = asyncio.StreamReader()
        reader.feed_data(b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\nOK")
        reader.feed_eof()
        return reader, Writer()

    monkeypatch.setattr(fetch_module, "resolve_public_network_target", fake_resolve)
    monkeypatch.setattr(asyncio, "open_connection", fake_open)
    response = await fetch_public_url("http://approved.example/path", allowed_hosts=(), timeout_seconds=1)

    assert response.status == 200
    assert response.body == b"OK"
    assert attempts == [("8.8.8.8", 80)]


@pytest.mark.asyncio
@pytest.mark.parametrize("approved", [True, False])
async def test_parallel_connections_share_one_exact_host_review(approved: bool) -> None:
    calls = []
    async def review(host: str) -> bool:
        calls.append(host)
        await asyncio.sleep(0)
        return approved
    proxy = DomainProxy(DomainPolicy(), request_approval=review)
    results = await asyncio.gather(*(proxy._allowed("repo.maven.apache.org") for _ in range(10)))
    assert results == [approved] * 10
    assert calls == ["repo.maven.apache.org"]
