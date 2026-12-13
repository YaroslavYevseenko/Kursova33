"""Безпечна обробка URL: нормалізація та захист від SSRF."""
from __future__ import annotations

import ipaddress
import os
import socket
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

import httpcore
import httpx

from app.models.errors import UnsafeUrlError

ALLOWED_SCHEMES = {"http", "https"}
ALLOWED_PORTS = {None, 80, 443, 8080, 8443}
TRACKING_PARAMS = {"utm_source", "utm_medium", "utm_campaign", "utm_term", "utm_content", "gclid", "fbclid",
                   "yclid", "mc_cid", "mc_eid", "ref", "ref_src"}


def normalize_url(url: str) -> str:
    """Канонічна форма URL для виявлення дублікатів джерел."""
    parts = urlsplit(url.strip())
    host = (parts.hostname or "").lower()
    if host.startswith("www."):
        host = host[4:]
    port = f":{parts.port}" if parts.port and parts.port not in (80, 443) else ""
    query = urlencode(sorted((k, v) for k, v in parse_qsl(parts.query, keep_blank_values=True)
                             if k.lower() not in TRACKING_PARAMS))
    path = parts.path.rstrip("/") or "/"
    return urlunsplit((parts.scheme.lower(), host + port, path, query, ""))


def _ip_is_public(ip: ipaddress._BaseAddress) -> bool:
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped:
        ip = ip.ipv4_mapped
    return ip.is_global and not (ip.is_multicast or ip.is_reserved or ip.is_loopback or ip.is_link_local
                                 or ip.is_private or ip.is_unspecified)


def check_url_syntax(url: str) -> tuple[str, int | None]:
    if not url or len(url) > 2000:
        raise UnsafeUrlError("Порожній або занадто довгий URL")
    try:
        parts = urlsplit(url)
        port = parts.port
    except ValueError as exc:
        raise UnsafeUrlError(f"Некоректний URL: {exc}") from exc
    if parts.scheme.lower() not in ALLOWED_SCHEMES:
        raise UnsafeUrlError(f"Схема '{parts.scheme}' не дозволена (лише http/https)")
    if not parts.hostname:
        raise UnsafeUrlError("URL не містить імені хоста")
    if parts.username or parts.password:
        raise UnsafeUrlError("URL з обліковими даними не дозволені")
    if port not in ALLOWED_PORTS:
        raise UnsafeUrlError(f"Порт {port} не дозволений")
    return parts.hostname, port


def assert_public_url(url: str, allow_private: bool = False) -> None:
    """Перевіряє, що URL веде на публічну адресу Інтернету (захист від SSRF).

    Перевіряються всі IP-адреси, на які розв'язується ім'я хоста. Викликається
    для початкового URL і для КОЖНОГО перенаправлення.
    """
    host, port = check_url_syntax(url)
    if allow_private:
        return
    try:
        infos = socket.getaddrinfo(host, port or 443, proto=socket.IPPROTO_TCP)
    except socket.gaierror as exc:
        raise UnsafeUrlError(f"Не вдалося розв'язати ім'я хоста '{host}'") from exc
    for info in infos:
        ip = ipaddress.ip_address(info[4][0].split("%")[0])
        if not _ip_is_public(ip):
            raise UnsafeUrlError(f"Адреса {ip} хоста '{host}' не є публічною — завантаження заборонено")


# ---------------------------------------------------------------------- AUD-018: захист від DNS rebinding
class PinnedPublicBackend(httpcore.SyncBackend):
    """Мережевий бекенд httpcore, що розв'язує ім'я хоста САМ і з'єднується саме з перевіреною адресою.

    `assert_public_url` перевіряє адресу до запиту, але бібліотека HTTP розв'язувала ім'я повторно — між двома
    розв'язаннями зловмисний DNS-сервер міг повернути внутрішню адресу (TOCTOU). Тепер перевіряється та адреса,
    до якої фактично відкривається TCP-з'єднання. TLS (SNI, перевірка сертифіката) використовує початкове ім'я хоста.
    """

    def connect_tcp(self, host, port, timeout=None, local_address=None, socket_options=None):
        try:
            infos = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
        except socket.gaierror as exc:
            raise httpcore.ConnectError(f"DNS: {exc}") from exc
        addrs = list(dict.fromkeys(info[4][0].split("%")[0] for info in infos))
        for a in addrs:
            if not _ip_is_public(ipaddress.ip_address(a)):
                raise UnsafeUrlError(f"Адреса {a} хоста '{host}' не є публічною — завантаження заборонено")
        last: Exception | None = None
        for a in addrs:
            try:
                return super().connect_tcp(a, port, timeout=timeout, local_address=local_address,
                                           socket_options=socket_options)
            except httpcore.ConnectError as exc:
                last = exc
        raise last or httpcore.ConnectError(f"Не вдалося з'єднатися з '{host}'")


_PROXY_VARS = ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy")


def safe_transport() -> httpx.BaseTransport | None:
    """Транспорт із закріпленням перевіреної адреси. Якщо в середовищі налаштовано проксі, повертає None
    (з'єднання встановлює проксі-сервер; лишається попередня перевірка `assert_public_url`)."""
    if any(os.environ.get(v) for v in _PROXY_VARS):
        return None
    global _SSL_CONTEXT
    if _SSL_CONTEXT is None:
        _SSL_CONTEXT = httpx.create_ssl_context()  # завантаження сертифікатів — один раз на процес
    transport = httpx.HTTPTransport()
    transport._pool = httpcore.ConnectionPool(ssl_context=_SSL_CONTEXT,  # noqa: SLF001
                                              network_backend=PinnedPublicBackend())
    return transport


_SSL_CONTEXT = None
