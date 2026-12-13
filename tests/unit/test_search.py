"""SearchService, провайдери пошуку (з імітацією HTTP) та WebPageParser."""
import socket

import httpx
import pytest

from app.config import Settings
from app.models.errors import FetchError, SearchConfigError, SearchError, SearchRateLimitError, UnsafeUrlError, \
    ValidationFailed
from app.services.search.base import SearchResult
from app.services.search.providers import BraveProvider, DemoProvider, GoogleCseProvider, SerperProvider
from app.services.search.search_service import SearchService, validate_query
from app.services.search.web_page_parser import WebPageParser


def mock_client(handler):
    return httpx.Client(transport=httpx.MockTransport(handler))


# ----------------------------------------------------------------------- запит
@pytest.mark.parametrize("q", ["", "   ", "\t\n", "a", "!!!", "x" * 301, None])
def test_invalid_queries_rejected(q):
    with pytest.raises(ValidationFailed):
        validate_query(q)


def test_query_whitespace_normalized():
    assert validate_query("  machine   learning \n") == "machine learning"
    assert validate_query("ШІ") == "ШІ"


# ----------------------------------------------------------------------- провайдери
def test_serper_parses_results_and_sends_key():
    seen = {}

    def handler(req: httpx.Request):
        seen["key"] = req.headers.get("X-API-KEY")
        seen["body"] = req.content
        return httpx.Response(200, json={"organic": [
            {"title": "A", "link": "https://a.com/1", "snippet": "sa", "position": 1},
            {"title": "B", "link": "https://b.com/2", "snippet": "sb"},
            {"title": "no link"}]})
    p = SerperProvider("KEY123", client=mock_client(handler))
    res = p.search("ontology", 5, "en")
    assert [r.url for r in res] == ["https://a.com/1", "https://b.com/2"]
    assert res[0].rank == 1 and res[0].provider == "serper" and not res[0].is_test_data
    assert seen["key"] == "KEY123"
    import json
    assert json.loads(seen["body"])["num"] == 5


@pytest.mark.parametrize("status,exc", [(401, SearchConfigError), (403, SearchConfigError),
                                        (429, SearchRateLimitError), (500, SearchError), (502, SearchError)])
def test_serper_http_errors(status, exc):
    p = SerperProvider("K", client=mock_client(lambda r: httpx.Response(status, json={"message": "x"})))
    with pytest.raises(exc):
        p.search("q", 5)


def test_provider_timeout_and_bad_json():
    def timeout(_):
        raise httpx.ReadTimeout("slow")
    with pytest.raises(SearchError, match="Тайм-аут"):
        SerperProvider("K", client=mock_client(timeout)).search("q", 5)
    with pytest.raises(SearchError, match="не JSON"):
        SerperProvider("K", client=mock_client(lambda r: httpx.Response(200, text="<html>"))).search("q", 5)
    with pytest.raises(SearchError):
        SerperProvider("K", client=mock_client(lambda r: httpx.Response(200, json=[1, 2]))).search("q", 5)


def test_unconfigured_provider_raises_config_error():
    with pytest.raises(SearchConfigError, match=".env"):
        SerperProvider("").search("q", 5)


def test_brave_and_google_cse_parsing():
    brave = BraveProvider("K", client=mock_client(lambda r: httpx.Response(200, json={"web": {"results": [
        {"title": "<strong>T</strong>", "url": "https://t.com", "description": "d <b>x</b>"}]}})))
    r = brave.search("q", 3)
    assert r[0].title == "T" and r[0].snippet == "d x"
    pages = []

    def cse(req):
        start = int(req.url.params["start"])
        pages.append(start)
        items = [{"title": f"t{start + i}", "link": f"https://e.com/{start + i}", "snippet": ""} for i in range(10)]
        return httpx.Response(200, json={"items": items if start < 20 else []})
    g = GoogleCseProvider("K", "CX", client=mock_client(cse))
    res = g.search("q", 15)
    assert len(res) == 15 and pages == [1, 11] and res[-1].rank == 15


def test_demo_provider_marks_test_data():
    res = DemoProvider().search("SpaceX rocket", 5)
    assert res and all(r.is_test_data and r.url.startswith("demo://") and r.title.startswith("[ТЕСТ]") for r in res)
    assert DemoProvider().search("zzzqqq-nonexistent", 5) == []


# ----------------------------------------------------------------------- SearchService
def svc(**providers):
    return SearchService(Settings(), providers=providers or {"demo": DemoProvider()})


def test_filter_marks_duplicates_and_exclusions():
    rs = [SearchResult("a", "https://www.site.com/x/?utm_source=1", "", 1, "p"),
          SearchResult("b", "https://site.com/x", "", 2, "p"),
          SearchResult("c", "https://pinterest.com/pin/1", "", 3, "p"),
          SearchResult("d", "https://doc.org/file.PDF", "", 4, "p"),
          SearchResult("e", "javascript:alert(1)", "", 5, "p"),
          SearchResult("f", "https://ok.org/page", "", 6, "p")]
    out = svc().filter_results(rs, ["pinterest.com"])
    reasons = [r.excluded_reason for r in out]
    assert reasons[0] is None and reasons[5] is None
    assert reasons[1] == "Дублікат джерела" and out[1].duplicate_of == rs[0].url
    assert reasons[2] == "Домен виключено фільтром"
    assert reasons[3] == "Непідтримуваний тип документа"
    assert reasons[4] is not None


def test_search_validates_number_and_provider():
    s = svc()
    with pytest.raises(ValidationFailed):
        s.search("q q", 0, "demo")
    with pytest.raises(ValidationFailed):
        s.search("q q", 21, "demo")
    with pytest.raises(ValidationFailed, match="Невідомий"):
        s.search("q q", 5, "bing")


class FakeParser:
    def __init__(self, pages):
        self.pages = pages

    def fetch_and_extract(self, url):
        val = self.pages[url]
        if isinstance(val, Exception):
            raise val
        from app.services.search.web_page_parser import ParsedPage
        return ParsedPage(title="T", text=val, final_url=url, truncated=False, extractor="test")


def test_fetch_documents_handles_failures_and_duplicates():
    long = "Kyiv is the capital of Ukraine. " * 20
    pages = {"https://a.com/1": long, "https://b.com/2": long + " ",  # дзеркало
             "https://c.com/3": FetchError("Сторінка недоступна (HTTP 404)"),
             "https://d.com/4": "short", "https://e.com/5": RuntimeError("boom")}
    s = SearchService(Settings(), providers={"demo": DemoProvider()}, parser=FakeParser(pages))
    results = [SearchResult("t", u, "", i + 1, "serper") for i, u in enumerate(pages)]
    progress = []
    docs = {d.url: d for d in s.fetch_documents(results, lambda d, t, u: progress.append((d, t)))}
    assert docs["https://a.com/1"].status == "ok"
    assert docs["https://b.com/2"].status == "skipped" and "Дублікат" in docs["https://b.com/2"].error
    assert docs["https://c.com/3"].status == "failed" and "404" in docs["https://c.com/3"].error
    assert docs["https://d.com/4"].status == "skipped"
    assert docs["https://e.com/5"].status == "failed" and "RuntimeError" in docs["https://e.com/5"].error
    assert progress[-1] == (5, 5)


# ----------------------------------------------------------------------- WebPageParser
HTML = """<html><head><title>Test page</title><script>var ad = 1;</script><style>.x{}</style></head><body>
<nav>Home | About | Contact</nav><div class="advert-banner">BUY NOW cheap pills</div>
<article><h1>Ontology</h1><p>An ontology is a formal representation of knowledge in a specific domain of interest.</p>
<p>Protégé is an open-source ontology editor developed by Stanford University in California.</p>
<p>Ontologies are widely used in decision support systems to structure domain knowledge.</p></article>
<footer>© 2026 All rights reserved</footer></body></html>"""


@pytest.fixture()
def public_dns(monkeypatch):
    def fake(host, *a, **k):
        ip = "10.0.0.1" if host.startswith("internal") else "93.184.216.34"
        return [(2, 1, 6, "", (ip, 80))]
    monkeypatch.setattr(socket, "getaddrinfo", fake)


def parser_with(handler, **kw):
    return WebPageParser(transport=httpx.MockTransport(handler), respect_robots=kw.pop("robots", False), **kw)


def test_extracts_main_text_without_boilerplate(public_dns):
    p = parser_with(lambda r: httpx.Response(200, text=HTML, headers={"Content-Type": "text/html; charset=utf-8"}))
    page = p.fetch_and_extract("https://example.com/ontology")
    assert "Protégé is an open-source ontology editor" in page.text
    for junk in ("var ad", "BUY NOW", "Home | About", "All rights reserved"):
        assert junk not in page.text
    assert page.title == "Test page"


def test_redirect_to_private_address_blocked(public_dns):
    def handler(req):
        if req.url.host == "example.com":
            return httpx.Response(302, headers={"Location": "http://internal.service/admin"})
        return httpx.Response(200, text="secret")
    with pytest.raises(UnsafeUrlError):
        parser_with(handler).fetch("https://example.com/r")


def test_too_many_redirects(public_dns):
    p = parser_with(lambda r: httpx.Response(302, headers={"Location": "/again"}), max_redirects=3)
    with pytest.raises(FetchError, match="перенаправлень"):
        p.fetch("https://example.com/loop")


@pytest.mark.parametrize("resp,msg", [
    (httpx.Response(404, text="nf"), "404"),
    (httpx.Response(503, text="x"), "503"),
    (httpx.Response(200, content=b"%PDF", headers={"Content-Type": "application/pdf"}), "Непідтримуваний"),
])
def test_unavailable_or_unsupported_pages(public_dns, resp, msg):
    with pytest.raises(FetchError, match=msg):
        parser_with(lambda r: resp).fetch("https://example.com/x")


def test_timeout_reported(public_dns):
    def handler(_):
        raise httpx.ConnectTimeout("slow")
    with pytest.raises(FetchError, match="Тайм-аут"):
        parser_with(handler).fetch("https://example.com/slow")


def test_size_limit_truncates(public_dns):
    big = "<p>" + "word " * 20_000 + "</p>"
    page = parser_with(lambda r: httpx.Response(200, text=big, headers={"Content-Type": "text/html"}),
                       max_bytes=50_000).fetch("https://example.com/big")
    assert page.truncated and len(page.content) == 50_000


def test_declared_huge_page_rejected(public_dns):
    big = "<p>" + "word " * 100_000 + "</p>"
    with pytest.raises(FetchError, match="занадто велика"):
        parser_with(lambda r: httpx.Response(200, text=big, headers={"Content-Type": "text/html"}),
                    max_bytes=10_000).fetch("https://example.com/big")


def test_robots_txt_disallow_respected(public_dns):
    def handler(req):
        if req.url.path == "/robots.txt":
            return httpx.Response(200, text="User-agent: *\nDisallow: /private", headers={"Content-Type": "text/plain"})
        return httpx.Response(200, text=HTML, headers={"Content-Type": "text/html"})
    p = parser_with(handler, robots=True)
    with pytest.raises(FetchError, match="robots.txt"):
        p.fetch("https://example.com/private/page")
    assert p.fetch("https://example.com/public").final_url == "https://example.com/public"


@pytest.mark.parametrize("robots_status,allowed", [(404, True), (403, True), (500, False), (503, False)])
def test_robots_txt_status_policy(public_dns, robots_status, allowed):
    """AUD-019 (RFC 9309): 4xx — дозволено все; 5xx — сайт вважається забороненим."""
    def handler(req):
        if req.url.path == "/robots.txt":
            return httpx.Response(robots_status, text="error")
        return httpx.Response(200, text=HTML, headers={"Content-Type": "text/html"})
    p = parser_with(handler, robots=True)
    if allowed:
        assert p.fetch("https://example.com/page").final_url == "https://example.com/page"
    else:
        with pytest.raises(FetchError, match="robots.txt"):
            p.fetch("https://example.com/page")


def test_robots_txt_network_error_disallows(public_dns):
    def handler(req):
        if req.url.path == "/robots.txt":
            raise httpx.ConnectError("refused")
        return httpx.Response(200, text=HTML, headers={"Content-Type": "text/html"})
    with pytest.raises(FetchError, match="robots.txt"):
        parser_with(handler, robots=True).fetch("https://example.com/page")


def test_cp1251_page_decoded(public_dns):
    text = "<html><body><p>" + "Київ є столицею України. " * 20 + "</p></body></html>"
    p = parser_with(lambda r: httpx.Response(200, content=text.encode("cp1251"),
                                             headers={"Content-Type": "text/html; charset=windows-1251"}))
    assert "Київ є столицею України" in p.fetch_and_extract("https://example.com/ua").text


def test_single_invalid_byte_does_not_switch_utf8_page_to_cp1251(public_dns):
    """RC2: сторінка в UTF-8 з одним некоректним байтом у CSS раніше декодувалась цілком як cp1251 («вЂ“»)."""
    body = ("<html><head><style>a:before{content:\"X\"}</style></head><body><p>"
            + "Otto von Bismarck – the Iron Chancellor of Germany. " * 20 + "</p></body></html>").encode("utf-8")
    body = body.replace(b"X", bytes([0xB3]))
    p = parser_with(lambda r: httpx.Response(200, content=body, headers={"Content-Type": "text/html; charset=utf-8"}))
    text = p.fetch_and_extract("https://example.com/en").text
    assert "Bismarck – the Iron Chancellor" in text and "вЂ" not in text


def test_undeclared_cp1251_page_still_decoded(public_dns):
    text = "<html><body><p>" + "Львів є культурною столицею України. " * 20 + "</p></body></html>"
    p = parser_with(lambda r: httpx.Response(200, content=text.encode("cp1251"), headers={"Content-Type": "text/html"}))
    assert "Львів є культурною столицею" in p.fetch_and_extract("https://example.com/ua2").text


# ------------------------------------------------------------------ AUD-018: DNS rebinding
def test_pinned_backend_rejects_private_address_at_connect_time(monkeypatch):
    """Перша перевірка бачить публічну адресу, а під час з'єднання DNS повертає внутрішню (rebinding)."""
    from app.models.errors import UnsafeUrlError
    from app.services.search import url_safety
    answers = iter(["93.184.216.34", "127.0.0.1"])

    def fake(host, *a, **k):
        return [(2, 1, 6, "", (next(answers), 80))]
    monkeypatch.setattr(socket, "getaddrinfo", fake)
    for v in url_safety._PROXY_VARS:
        monkeypatch.delenv(v, raising=False)
    connected = []
    monkeypatch.setattr(url_safety.httpcore.SyncBackend, "connect_tcp",
                        lambda self, host, port, **kw: connected.append(host))
    parser = WebPageParser(respect_robots=False)
    with pytest.raises(UnsafeUrlError, match="127.0.0.1"):
        parser.fetch("http://rebind.example/page")
    assert connected == []  # з'єднання з внутрішньою адресою не відкривалося


def test_pinned_backend_connects_to_checked_ip(monkeypatch):
    from app.services.search.url_safety import PinnedPublicBackend
    monkeypatch.setattr(socket, "getaddrinfo", lambda host, *a, **k: [(2, 1, 6, "", ("93.184.216.34", 443))])
    seen = []
    monkeypatch.setattr("httpcore.SyncBackend.connect_tcp", lambda self, host, port, **kw: seen.append((host, port)) or "ok")
    assert PinnedPublicBackend().connect_tcp("example.com", 443) == "ok"
    assert seen == [("93.184.216.34", 443)]


def test_proxy_environment_keeps_default_transport(monkeypatch):
    from app.services.search.url_safety import safe_transport
    monkeypatch.setenv("HTTPS_PROXY", "http://proxy.local:3128")
    assert safe_transport() is None
