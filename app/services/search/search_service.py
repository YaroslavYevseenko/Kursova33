"""SearchService — виконання пошукових запитів і отримання текстових даних з вебджерел."""
from __future__ import annotations

import hashlib
import logging
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Callable
from urllib.parse import urlsplit

from app.config import Settings
from app.models.errors import AppError, SearchConfigError, ValidationFailed
from app.models.ontology import utcnow
from app.services.search.base import SearchProvider, SearchResult, SourceDocument
from app.services.search.providers import (
    DEMO_SCHEME, BraveProvider, DemoProvider, GoogleCseProvider, SerperProvider,
)
from app.services.search.url_safety import check_url_syntax, normalize_url
from app.services.search.web_page_parser import WebPageParser

log = logging.getLogger(__name__)

UNSUPPORTED_EXT = (".pdf", ".doc", ".docx", ".xls", ".xlsx", ".ppt", ".pptx", ".zip", ".rar", ".mp4", ".mp3",
                   ".jpg", ".jpeg", ".png", ".gif", ".exe")
MIN_TEXT_CHARS = 200

ProgressCb = Callable[[int, int, str], None]


def validate_query(query: str | None) -> str:
    q = re.sub(r"\s+", " ", (query or "")).strip()
    if not q:
        raise ValidationFailed("Пошуковий запит не може бути порожнім")
    if len(q) < 2:
        raise ValidationFailed("Пошуковий запит занадто короткий (мінімум 2 символи)")
    if len(q) > 300:
        raise ValidationFailed("Пошуковий запит занадто довгий (максимум 300 символів)")
    if not re.search(r"\w", q):
        raise ValidationFailed("Пошуковий запит має містити хоча б одну літеру або цифру")
    return q


def _shingles(text: str, k: int = 5) -> set[int]:
    words = re.findall(r"\w+", text.lower())
    return {hash(" ".join(words[i:i + k])) for i in range(max(1, len(words) - k + 1))}


class SearchService:
    def __init__(self, settings: Settings, providers: dict[str, SearchProvider] | None = None,
                 parser: WebPageParser | None = None):
        self.settings = settings
        self.providers = providers or {
            "serper": SerperProvider(settings.serper_api_key, timeout=settings.search_timeout),
            "brave": BraveProvider(settings.brave_api_key, timeout=settings.search_timeout),
            "google_cse": GoogleCseProvider(settings.google_cse_api_key, settings.google_cse_cx,
                                            timeout=settings.search_timeout),
            "demo": DemoProvider(),
        }
        self.parser = parser or WebPageParser(
            timeout=settings.fetch_timeout, max_bytes=settings.fetch_max_bytes,
            max_redirects=settings.fetch_max_redirects, user_agent=settings.user_agent,
            respect_robots=settings.respect_robots_txt, allow_private=settings.allow_private_urls)

    # ------------------------------------------------------------------ providers
    def describe_providers(self) -> list[dict]:
        default = self.default_provider_name()
        return [{**p.describe(), "default": name == default} for name, p in self.providers.items()]

    def default_provider_name(self) -> str:
        preferred = self.settings.search_provider
        if preferred in self.providers and self.providers[preferred].is_configured():
            return preferred
        for name, p in self.providers.items():
            if p.is_configured() and not p.is_test_provider:
                return name
        return preferred if preferred in self.providers else "serper"

    def get_provider(self, name: str | None) -> SearchProvider:
        name = name or self.default_provider_name()
        if name not in self.providers:
            raise ValidationFailed(f"Невідомий пошуковий провайдер '{name}'")
        p = self.providers[name]
        if not p.is_configured():
            raise SearchConfigError(
                f"Провайдер '{p.display_name}' не налаштований. Додайте API-ключ у файл src/.env "
                f"(див. .env.example) або оберіть тестовий режим.")
        return p

    # ------------------------------------------------------------------ search
    def search(self, query: str, num_results: int = 10, provider: str | None = None,
               language: str | None = None, exclude_domains: list[str] | None = None) -> list[SearchResult]:
        query = validate_query(query)
        if not 1 <= num_results <= self.settings.max_search_results:
            raise ValidationFailed(f"Кількість результатів має бути від 1 до {self.settings.max_search_results}")
        p = self.get_provider(provider)
        log.info("search provider=%s query=%r n=%d", p.name, query, num_results)
        raw = p.search(query, num_results, language)
        return self.filter_results(raw, exclude_domains or [])

    def filter_results(self, results: list[SearchResult], exclude_domains: list[str]) -> list[SearchResult]:
        """Позначає дублікати, небезпечні та непідтримувані результати (не видаляючи їх зі списку)."""
        seen: dict[str, str] = {}
        excl = [d.lower().lstrip(".").removeprefix("www.") for d in exclude_domains if d.strip()]
        for r in results:
            if r.url.startswith(DEMO_SCHEME):
                key = r.url
            else:
                try:
                    check_url_syntax(r.url)
                except AppError as exc:
                    r.excluded_reason = exc.message
                    continue
                key = normalize_url(r.url)
                host = (urlsplit(r.url).hostname or "").lower().removeprefix("www.")
                if any(host == d or host.endswith("." + d) for d in excl):
                    r.excluded_reason = "Домен виключено фільтром"
                    continue
                if urlsplit(r.url).path.lower().endswith(UNSUPPORTED_EXT):
                    r.excluded_reason = "Непідтримуваний тип документа"
                    continue
            if key in seen:
                r.duplicate_of = seen[key]
                r.excluded_reason = "Дублікат джерела"
            else:
                seen[key] = r.url
        return results

    # ------------------------------------------------------------------ fetch
    def fetch_documents(self, results: list[SearchResult], progress: ProgressCb | None = None) -> list[SourceDocument]:
        usable = [r for r in results if not r.excluded_reason]
        docs = [SourceDocument(url=r.url, title=r.title, snippet=r.snippet, provider=r.provider, rank=r.rank,
                               is_test_data=r.is_test_data) for r in usable]
        total, done = len(docs), 0
        demo = self.providers.get("demo")

        def work(doc: SourceDocument) -> SourceDocument:
            try:
                if doc.url.startswith(DEMO_SCHEME):
                    if not isinstance(demo, DemoProvider):
                        raise ValidationFailed("Тестовий корпус недоступний")
                    text = demo.get_text(doc.url)
                    if text is None:
                        raise ValidationFailed("Документ тестового корпусу не знайдено")
                    doc.text, doc.final_url, doc.is_test_data = text, doc.url, True
                else:
                    page = self.parser.fetch_and_extract(doc.url)
                    doc.text, doc.final_url = page.text, page.final_url
                    if page.title and not doc.title:
                        doc.title = page.title
                doc.text = doc.text[: self.settings.max_text_chars_per_doc]
                if len(doc.text) < MIN_TEXT_CHARS:
                    doc.status, doc.error = "skipped", "Недостатньо текстового вмісту на сторінці"
                else:
                    doc.status = "ok"
            except AppError as exc:
                doc.status, doc.error = "failed", exc.message
            except Exception as exc:  # noqa: BLE001 — одна зламана сторінка не повинна зупиняти аналіз
                log.exception("unexpected error fetching %s", doc.url)
                doc.status, doc.error = "failed", f"Неочікувана помилка: {type(exc).__name__}"
            doc.retrieved_at = utcnow()
            return doc

        with ThreadPoolExecutor(max_workers=max(1, self.settings.fetch_concurrency)) as pool:
            futures = [pool.submit(work, d) for d in docs]
            for fut in as_completed(futures):
                d = fut.result()
                done += 1
                if progress:
                    progress(done, total, d.url)
        self._mark_content_duplicates(docs)
        # BUG-006: виключені фільтром джерела не зникають мовчки — повертаються зі статусом skipped і причиною
        skipped = [SourceDocument(url=r.url, title=r.title, snippet=r.snippet, provider=r.provider, rank=r.rank,
                                  is_test_data=r.is_test_data, status="skipped", error=r.excluded_reason)
                   for r in results if r.excluded_reason]
        return docs + skipped

    @staticmethod
    def _mark_content_duplicates(docs: list[SourceDocument]) -> None:
        """Усуває дубльовані джерела за вмістом (дзеркала, синдикація): точний хеш + Jaccard ≥ 0.9."""
        kept: list[tuple[str, set[int], SourceDocument]] = []
        for d in sorted((d for d in docs if d.status == "ok"), key=lambda d: d.rank):
            h = hashlib.sha256(re.sub(r"\s+", " ", d.text.lower()).encode()).hexdigest()
            sh = _shingles(d.text)
            for kh, ksh, kd in kept:
                if h == kh or (len(sh | ksh) and len(sh & ksh) / len(sh | ksh) >= 0.9):
                    d.status, d.error = "skipped", f"Дублікат вмісту джерела {kd.url}"
                    break
            else:
                kept.append((h, sh, d))
