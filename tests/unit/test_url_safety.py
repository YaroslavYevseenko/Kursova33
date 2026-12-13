import socket

import pytest

from app.models.errors import UnsafeUrlError
from app.services.search.url_safety import assert_public_url, check_url_syntax, normalize_url


@pytest.mark.parametrize("a,b", [
    ("https://www.Example.com/path/?utm_source=x&b=2&a=1#frag", "https://example.com/path?a=1&b=2"),
    ("http://example.com", "http://example.com/"),
    ("https://example.com:443/a/", "https://example.com/a"),
    ("https://example.com/a?gclid=123", "https://example.com/a"),
])
def test_normalize_url(a, b):
    assert normalize_url(a) == b


@pytest.mark.parametrize("url", [
    "ftp://example.com/file", "file:///C:/Windows/win.ini", "javascript:alert(1)", "http:///nohost",
    "http://user:pass@example.com/", "http://example.com:22/", "", "http://" + "a" * 2100 + ".com",
])
def test_bad_url_syntax_rejected(url):
    with pytest.raises(UnsafeUrlError):
        check_url_syntax(url)


@pytest.mark.parametrize("url", [
    "http://127.0.0.1/", "http://localhost/admin", "http://10.0.0.5/", "http://192.168.1.1/",
    "http://169.254.169.254/latest/meta-data/", "http://[::1]/", "http://0.0.0.0/", "http://172.16.0.1/",
])
def test_private_addresses_blocked(url):
    with pytest.raises(UnsafeUrlError):
        assert_public_url(url)


def test_hostname_resolving_to_private_ip_blocked(monkeypatch):
    monkeypatch.setattr(socket, "getaddrinfo", lambda *a, **k: [(2, 1, 6, "", ("10.1.2.3", 80))])
    with pytest.raises(UnsafeUrlError, match="не є публічною"):
        assert_public_url("http://innocent-looking.example/")


def test_public_ip_allowed(monkeypatch):
    monkeypatch.setattr(socket, "getaddrinfo", lambda *a, **k: [(2, 1, 6, "", ("93.184.216.34", 443))])
    assert_public_url("https://example.com/page")  # не кидає виняток


def test_unresolvable_host(monkeypatch):
    def boom(*a, **k):
        raise socket.gaierror("no")
    monkeypatch.setattr(socket, "getaddrinfo", boom)
    with pytest.raises(UnsafeUrlError, match="розв'язати"):
        assert_public_url("https://does-not-exist.invalid/")
