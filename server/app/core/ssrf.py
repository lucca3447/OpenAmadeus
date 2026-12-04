"""Shared SSRF URL validation helpers (pure stdlib)."""

from __future__ import annotations

import asyncio
import ipaddress
import re
import socket
from typing import Iterable, Optional, Tuple, Union
from urllib.parse import urlparse

IPAddr = Union[ipaddress.IPv4Address, ipaddress.IPv6Address]

_CONTROL_OR_WS_RE = re.compile(r"[\x00-\x1f\x7f\s]")
_METADATA_HOSTS = frozenset({"metadata.google.internal", "metadata", "instance-data"})


def _unwrap_ip(ip: IPAddr) -> IPAddr:
    mapped = getattr(ip, "ipv4_mapped", None)
    return mapped if mapped is not None else ip


def parse_ip_literal(host: str) -> Optional[IPAddr]:
    """Parse standard or alternative (decimal/octal/hex/short) IP literals."""
    clean = (host or "").strip().strip("[]")
    if not clean:
        return None
    try:
        return _unwrap_ip(ipaddress.ip_address(clean))
    except ValueError:
        pass
    try:
        packed = socket.inet_aton(clean)
        return ipaddress.IPv4Address(packed)
    except OSError:
        return None


def _is_ip_allowed(ip: IPAddr, *, allow_local_bridge: bool) -> bool:
    unwrapped = _unwrap_ip(ip)
    if unwrapped.is_link_local or unwrapped.is_unspecified or unwrapped.is_multicast:
        return False
    if allow_local_bridge:
        return True
    return bool(unwrapped.is_global)


def validate_ssrf_url(
    url: object,
    *,
    allow_http_local: bool = False,
    allowed_local_port: Optional[int] = None,
    allow_local_bridge: bool = False,
    allowed_hosts: Optional[Iterable[str]] = None,
    require_root_path: bool = False,
) -> Tuple[bool, str]:
    """Validate URL syntax, port, path, credentials, IP literal, and DNS-resolved IPs."""
    if not isinstance(url, str):
        return False, "URL must be a string."
    cleaned = url.strip().rstrip("/") if require_root_path else url.strip()
    if not cleaned:
        return False, "URL cannot be empty."
    if _CONTROL_OR_WS_RE.search(cleaned):
        return False, "URL contains whitespace or control characters."
    if require_root_path and ("#" in cleaned or "?" in cleaned):
        return False, "Worker URL cannot include query parameters or fragments."

    try:
        parsed = urlparse(cleaned)
        scheme = (parsed.scheme or "").lower()
        port = parsed.port
    except ValueError as exc:
        return False, f"Invalid URL or port: {exc}"

    if scheme not in ("http", "https") or not parsed.netloc or not parsed.hostname:
        return False, f"Invalid URL scheme or host: {url!r}"
    if parsed.username is not None or parsed.password is not None:
        return False, "Embedded credentials are not allowed in URLs."
    if require_root_path and parsed.path not in ("", "/"):
        return False, "Worker URL cannot include a non-root path."

    host = parsed.hostname.lower().rstrip(".")
    if not host or host in _METADATA_HOSTS or host.endswith(".internal"):
        return False, f"Blocked metadata/internal host: {host}"

    if allow_http_local and host in ("127.0.0.1", "localhost", "::1"):
        eff_port = port if port is not None else (443 if scheme == "https" else 80)
        if allowed_local_port is not None and eff_port != allowed_local_port:
            return False, f"Loopback port {eff_port} does not match allowed port {allowed_local_port}."
        return True, parsed.geturl().rstrip("/") if require_root_path else parsed.geturl()

    if allowed_hosts is not None:
        normalized_allow = {str(h).strip().lower().rstrip(".") for h in allowed_hosts if str(h).strip()}
        if host not in normalized_allow:
            return False, f"Host '{host}' is not in allowed_http_hosts."

    if not allow_local_bridge and scheme != "https":
        return False, "Only https:// URLs are permitted for remote targets."

    literal_ip = parse_ip_literal(host)
    if literal_ip is not None:
        if not _is_ip_allowed(literal_ip, allow_local_bridge=allow_local_bridge):
            return False, f"Blocked IP host: {host}"
        return True, parsed.geturl().rstrip("/") if require_root_path else parsed.geturl()

    if not (allow_local_bridge and host in ("127.0.0.1", "localhost", "::1")):
        probe_port = port if port is not None else (443 if scheme == "https" else 80)
        try:
            infos = socket.getaddrinfo(host, probe_port, type=socket.SOCK_STREAM)
            for info in infos:
                addr_raw = str(info[4][0]).split("%", 1)[0]
                resolved_ip = parse_ip_literal(addr_raw)
                if resolved_ip is None:
                    continue
                if allow_local_bridge and resolved_ip.is_loopback:
                    continue
                if not _is_ip_allowed(resolved_ip, allow_local_bridge=allow_local_bridge):
                    return False, f"Host '{host}' resolved to blocked IP '{addr_raw}'."
        except socket.gaierror:
            # Offline CI / unresolvable hostnames cannot connect; keep syntax validation result.
            pass

    return True, parsed.geturl().rstrip("/") if require_root_path else parsed.geturl()


async def validate_ssrf_url_async(
    url: object,
    *,
    allow_http_local: bool = False,
    allowed_local_port: Optional[int] = None,
    allow_local_bridge: bool = False,
    allowed_hosts: Optional[Iterable[str]] = None,
    require_root_path: bool = False,
) -> Tuple[bool, str]:
    """Non-blocking wrapper around validate_ssrf_url (offloads DNS getaddrinfo off the event loop)."""
    return await asyncio.to_thread(
        validate_ssrf_url,
        url,
        allow_http_local=allow_http_local,
        allowed_local_port=allowed_local_port,
        allow_local_bridge=allow_local_bridge,
        allowed_hosts=allowed_hosts,
        require_root_path=require_root_path,
    )
