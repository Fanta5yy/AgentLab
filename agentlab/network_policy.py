"""Shared validation for public network targets.

Both direct web fetches and the shell HTTP proxy resolve a hostname once,
validate every returned address, then connect to that concrete address.  That
keeps the hostname policy separate from DNS/SSRF protection and prevents a
second resolver lookup from changing the destination after approval.
"""

from __future__ import annotations

import asyncio
import ipaddress
import socket
from dataclasses import dataclass
from typing import Iterable
from urllib.parse import urlsplit


DEFAULT_PUBLIC_NETWORK_PORTS = frozenset((80, 443))


class NetworkTargetError(ValueError):
    """A target is not eligible for public outbound networking."""

    def __init__(self, error_type: str, message: str) -> None:
        super().__init__(message)
        self.error_type = error_type
        self.message = message


@dataclass(frozen=True, slots=True)
class PublicNetworkTarget:
    host: str
    port: int
    addresses: tuple[str, ...]


def normalize_domain(value: str) -> str:
    """Normalize a hostname or domain pattern for policy comparison."""

    text = str(value or "").strip()
    if not text:
        return ""
    if "://" in text:
        text = urlsplit(text).hostname or ""
    text = text.strip("[]").rstrip(".").lower()
    try:
        return text.encode("idna").decode("ascii")
    except UnicodeError:
        return ""


def domain_matches(host: str, pattern: str) -> bool:
    host = normalize_domain(host)
    pattern = normalize_domain(pattern)
    if pattern == "*":
        return True
    if pattern.startswith("*."):
        suffix = pattern[1:]
        return host.endswith(suffix) and host != suffix[1:]
    return host == pattern


def allowed_network_ports(extra_ports: Iterable[int] | None = None) -> frozenset[int]:
    """Return the standard web ports plus explicitly configured extensions."""

    ports = set(DEFAULT_PUBLIC_NETWORK_PORTS)
    for value in extra_ports or ():
        if isinstance(value, bool) or not isinstance(value, int) or not 1 <= value <= 65535:
            continue
        ports.add(value)
    return frozenset(ports)


async def resolve_public_network_target(
    host: str,
    port: int,
    *,
    allowed_ports: Iterable[int] | None = None,
) -> PublicNetworkTarget:
    """Resolve one public hostname and pin it to safe, concrete addresses."""

    normalized = validate_public_network_target_input(host, port, allowed_ports=allowed_ports)
    try:
        rows = await asyncio.get_running_loop().getaddrinfo(normalized, port, type=socket.SOCK_STREAM)
    except OSError as exc:
        raise NetworkTargetError("network_dns_error", f"Unable to resolve {normalized}: {str(exc)}") from exc
    addresses = tuple(dict.fromkeys(str(row[4][0]) for row in rows if row[4]))
    if not addresses:
        raise NetworkTargetError("network_dns_error", f"Unable to resolve {normalized}.")
    for address in addresses:
        try:
            parsed = ipaddress.ip_address(address)
        except ValueError as exc:
            raise NetworkTargetError("network_dns_error", f"Resolver returned an invalid address for {normalized}.") from exc
        mapped = getattr(parsed, "ipv4_mapped", None)
        if not parsed.is_global or (mapped is not None and not mapped.is_global):
            raise NetworkTargetError(
                "network_private_address",
                f"Refusing {normalized}: it resolves to non-public address {address}.",
            )
    return PublicNetworkTarget(host=normalized, port=port, addresses=addresses)


def validate_public_network_target_input(
    host: str,
    port: int,
    *,
    allowed_ports: Iterable[int] | None = None,
) -> str:
    """Validate the parts of a public target that do not require DNS."""

    normalized = normalize_domain(host)
    if not normalized:
        raise NetworkTargetError("network_invalid_host", "A public hostname is required.")
    if normalized == "localhost" or normalized.endswith(".localhost"):
        raise NetworkTargetError("network_private_address", "Localhost and private network hosts are not allowed.")
    try:
        ipaddress.ip_address(normalized)
    except ValueError:
        pass
    else:
        raise NetworkTargetError("network_ip_literal", "IP address literals are not allowed; use a public hostname.")
    if not isinstance(port, int) or isinstance(port, bool) or not 1 <= port <= 65535:
        raise NetworkTargetError("network_invalid_port", "Network target contains an invalid port.")
    if port not in allowed_network_ports(allowed_ports):
        raise NetworkTargetError("network_port_not_allowed", f"Port {port} is not approved for public network access.")
    return normalized
