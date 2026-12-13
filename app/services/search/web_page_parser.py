"""WebPageParser — безпечне завантаження вебсторінок та виділення основного тексту."""
from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass
from urllib.parse import urljoin, urlsplit
from urllib.robotparser import RobotFileParser

import httpx
import trafilatura
from bs4 import BeautifulSoup

from app.models.errors import FetchError, UnsafeUrlError
from app.services.search.url_safety import assert_public_url, safe_transport

log = logging.getLogger(__name__)

ALLOWED_CONTENT_TYPES = ("text/html", "application/xhtml+xml", "text/plain")
NOISE_TAGS = ["script", "style", "noscript", "nav", "header", "footer", "aside", "form", "iframe", "svg",
              "button", "input", "select", "template", "figure", "advertisement"]


@dataclass
class FetchedPage:
    url: str
    final_url: str
    content: bytes
    content_type: str
    encoding: str | None
    truncated: bool


@dataclass
class ParsedPage:
    title: str
    text: str
    final_url: str
    truncated: bool
    extractor: str


class WebPageParser:
    def __init__(self, timeout: float = 10.0, max_bytes: int = 3_000_000, max_redirects: int = 5,
                 user_agent: str = "OntologyBuilder/1.0", respect_robots: bool = True,
                 allow_private: bool = False, transport: httpx.BaseTransport | None = None):
        self.timeout = timeout
        self.max_bytes = max_bytes
        self.max_redirects = max_redirects
        self.user_agent = user_agent
        self.respect_robots = respect_robots
        self.allow_private = allow_private
        # AUD-018: без явно заданого транспорту (тести) використовується транспорт із закріпленням адреси
        self.transport = transport
        self._pin_addresses = transport is None and not allow_private
        self._robots: dict[str, tuple[float, RobotFileParser | None]] = {}
        self._lock = threading.Lock()

    def _client(self) -> httpx.Client:
        # новий транспорт для кожного клієнта: клієнт закриває свій транспорт під час виходу з контексту
        transport = safe_transport() if self._pin_addresses else self.transport
        return httpx.Client(timeout=httpx.Timeout(self.timeout), follow_redirects=False, transport=transport,
                            headers={"User-Agent": self.user_agent,
                                     "Accept": "text/html,application/xhtml+xml,text/plain;q=0.8",
                                     "Accept-Language": "uk,en;q=0.8"})

    # ------------------------------------------------------------------ fetch
    def fetch(self, url: str, max_bytes: int | None = None, check_robots: bool = True) -> FetchedPage:
        limit = max_bytes or self.max_bytes
        current = url
        with self._client() as client:
            for _ in range(self.max_redirects + 1):
                assert_public_url(current, self.allow_private)  # перевірка КОЖНОЇ адреси, вкл. перенаправлення
                if check_robots and self.respect_robots and not self.robots_allowed(current):
                    raise FetchError("Завантаження заборонено правилами robots.txt сайту")
                try:
                    with client.stream("GET", current) as resp:
                        if resp.is_redirect:
                            loc = resp.headers.get("Location")
                            if not loc:
                                raise FetchError("Перенаправлення без заголовка Location")
                            current = urljoin(current, loc)
                            continue
                        if resp.status_code >= 400:
                            raise FetchError(f"Сторінка недоступна (HTTP {resp.status_code})",
                                             {"http_status": resp.status_code})
                        ctype = resp.headers.get("Content-Type", "").split(";")[0].strip().lower()
                        if ctype and not ctype.startswith(ALLOWED_CONTENT_TYPES):
                            raise FetchError(f"Непідтримуваний тип вмісту '{ctype}'")
                        declared = resp.headers.get("Content-Length")
                        if declared and declared.isdigit() and int(declared) > limit * 4:
                            raise FetchError(f"Сторінка занадто велика ({int(declared)} байт)")
                        buf = bytearray()
                        truncated = False
                        for chunk in resp.iter_bytes():
                            buf.extend(chunk)
                            if len(buf) >= limit:
                                truncated = True
                                del buf[limit:]
                                break
                        return FetchedPage(url=url, final_url=str(current), content=bytes(buf),
                                           content_type=ctype or "text/html", encoding=resp.charset_encoding,
                                           truncated=truncated)
                except httpx.TimeoutException as exc:
                    raise FetchError("Тайм-аут завантаження сторінки", {"network": True}) from exc
                except httpx.HTTPError as exc:
                    raise FetchError(f"Мережева помилка: {type(exc).__name__}", {"network": True}) from exc
        raise FetchError("Забагато перенаправлень")

    # ------------------------------------------------------------------ robots.txt
    def robots_allowed(self, url: str) -> bool:
        parts = urlsplit(url)
        origin = f"{parts.scheme}://{parts.netloc}"
        with self._lock:
            cached = self._robots.get(origin)
        if cached is None or time.time() - cached[0] > 3600:
            parser: RobotFileParser | None = None
            try:
                page = self.fetch(origin + "/robots.txt", max_bytes=200_000, check_robots=False)
                parser = RobotFileParser()
                parser.parse(page.content.decode("utf-8", "replace").splitlines())
            except FetchError as exc:
                # AUD-019, RFC 9309 §2.3.1: 4xx («unavailable») — обмежень немає; 5xx та мережеві помилки
                # («unreachable») — сайт вважається повністю забороненим (кеш на годину, як і для успішних відповідей)
                status = exc.details.get("http_status")
                if (status is not None and status >= 500) or exc.details.get("network"):
                    parser = RobotFileParser()
                    parser.parse(["User-agent: *", "Disallow: /"])
                else:
                    parser = None
            except UnsafeUrlError:
                parser = None
            cached = (time.time(), parser)
            with self._lock:
                self._robots[origin] = cached
        parser = cached[1]
        return True if parser is None else parser.can_fetch(self.user_agent, url)

    # ------------------------------------------------------------------ extraction
    @staticmethod
    def decode(page: FetchedPage) -> str:
        """Декодування з урахуванням заявленого кодування. Поодинокі некоректні байти (наприклад, в inline-CSS)
        не повинні перемикати всю сторінку на cp1251 — це давало «вЂ“» замість «–» (знайдено в RC2)."""
        content = page.content
        candidates = list(dict.fromkeys(filter(None, [page.encoding, "utf-8"])))
        for enc in candidates:
            try:
                return content.decode(enc)
            except LookupError:
                continue
            except UnicodeDecodeError:
                text = content.decode(enc, "replace")
                if text.count("�") <=max(3, len(text) // 1000):  # ≤ 0,1 % некоректних символів
                    return text
        for enc in ("cp1251", "latin-1"):
            try:
                return content.decode(enc)
            except UnicodeDecodeError:
                continue
        return content.decode("utf-8", "replace")

    def extract(self, html: str, url: str = "", content_type: str = "text/html") -> tuple[str, str, str]:
        """Повертає (title, text, extractor). Спершу trafilatura, за невдачі — BeautifulSoup."""
        if content_type.startswith("text/plain"):
            return "", html.strip(), "plain"
        title = ""
        try:
            soup = BeautifulSoup(html, "html.parser")
            if soup.title and soup.title.string:
                title = soup.title.string.strip()
        except Exception:  # noqa: BLE001
            soup = None
        text = None
        try:
            # BUG-015: deduplicate=True вмикав спільний для всього процесу кеш trafilatura (LRU_TEST), у якому
            # накопичувались лічильники фрагментів з усіх попередніх задач; після кількох обробок тієї самої
            # сторінки її текст відкидався. Кожне виділення тексту має бути незалежним, тому кеш не
            # використовується; дублікати документів у межах задачі усуває SearchService._mark_content_duplicates.
            text = trafilatura.extract(html, url=url or None, include_comments=False, include_tables=False,
                                       favor_precision=True, deduplicate=False)
        except Exception as exc:  # noqa: BLE001 — trafilatura може падати на некоректному HTML
            log.warning("trafilatura failed for %s: %s", url, exc)
        if text and len(text) >= 200:
            return title, text.strip(), "trafilatura"
        if soup is None:
            return title, (text or "").strip(), "trafilatura"
        for tag in soup(NOISE_TAGS):
            tag.decompose()
        for tag in soup.select('[class*="advert"], [id*="advert"], [class*="cookie"], [class*="banner"], '
                               '[class*="sidebar"], [class*="menu"], [role="navigation"]'):
            tag.decompose()
        body = soup.find("article") or soup.find("main") or soup.body or soup
        paragraphs = [p.get_text(" ", strip=True) for p in body.find_all(["p", "li", "h1", "h2", "h3", "td"])]
        fallback = "\n".join(p for p in paragraphs if len(p.split()) >= 4)
        best = fallback if len(fallback) > len(text or "") else (text or "")
        return title, best.strip(), "beautifulsoup"

    def fetch_and_extract(self, url: str) -> ParsedPage:
        page = self.fetch(url)
        html = self.decode(page)
        title, text, extractor = self.extract(html, page.final_url, page.content_type)
        return ParsedPage(title=title, text=text, final_url=page.final_url, truncated=page.truncated,
                          extractor=extractor)
