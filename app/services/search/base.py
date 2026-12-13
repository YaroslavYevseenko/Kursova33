"""Абстракція пошукового провайдера (SearchProvider) та структури даних пошуку."""
from __future__ import annotations

import abc
import logging
from dataclasses import dataclass, field
from datetime import datetime

import httpx

from app.models.errors import SearchConfigError, SearchError, SearchRateLimitError
from app.models.ontology import utcnow

log = logging.getLogger(__name__)


@dataclass
class SearchResult:
    title: str
    url: str
    snippet: str
    rank: int
    provider: str
    is_test_data: bool = False
    duplicate_of: str | None = None  # нормалізований URL першого входження
    excluded_reason: str | None = None

    def as_dict(self) -> dict:
        return dict(self.__dict__)


@dataclass
class SourceDocument:
    """Отримане джерело: метадані пошуку + виділений основний текст."""
    url: str
    title: str
    snippet: str
    provider: str
    rank: int = 0
    text: str = ""
    language: str | None = None
    status: str = "pending"  # pending | ok | failed | skipped
    error: str | None = None
    is_test_data: bool = False
    final_url: str | None = None
    retrieved_at: datetime = field(default_factory=utcnow)


class SearchProvider(abc.ABC):
    """Інтерфейс пошукового сервісу. Новий сервіс = новий підклас + реєстрація в registry."""

    name: str = "base"
    display_name: str = "Base"
    is_test_provider: bool = False
    max_results: int = 10

    @abc.abstractmethod
    def is_configured(self) -> bool: ...

    @abc.abstractmethod
    def search(self, query: str, num_results: int, language: str | None = None) -> list[SearchResult]: ...

    def describe(self) -> dict:
        return {"name": self.name, "display_name": self.display_name, "configured": self.is_configured(),
                "is_test_provider": self.is_test_provider, "max_results": self.max_results}


class HttpSearchProvider(SearchProvider):
    """Спільна логіка HTTP-провайдерів: тайм-аути, коди помилок, ліміти."""

    def __init__(self, timeout: float = 15.0, client: httpx.Client | None = None):
        self.timeout = timeout
        self._client = client

    def _request(self, method: str, url: str, **kw) -> dict:
        if not self.is_configured():
            raise SearchConfigError(
                f"Пошуковий провайдер '{self.display_name}' не налаштований: додайте API-ключ у файл .env")
        client = self._client or httpx.Client(timeout=self.timeout)
        try:
            resp = client.request(method, url, **kw)
        except httpx.TimeoutException as exc:
            raise SearchError(f"Тайм-аут звернення до {self.display_name}") from exc
        except httpx.HTTPError as exc:
            raise SearchError(f"Мережева помилка звернення до {self.display_name}: {type(exc).__name__}") from exc
        finally:
            if self._client is None:
                client.close()
        if resp.status_code == 429:
            raise SearchRateLimitError(f"Перевищено ліміт запитів до {self.display_name}. Спробуйте пізніше.",
                                       {"retry_after": resp.headers.get("Retry-After")})
        if resp.status_code in (401, 403):
            raise SearchConfigError(f"{self.display_name} відхилив API-ключ (HTTP {resp.status_code})")
        if resp.status_code >= 400:
            raise SearchError(f"{self.display_name} повернув помилку HTTP {resp.status_code}")
        try:
            data = resp.json()
        except ValueError as exc:
            raise SearchError(f"{self.display_name} повернув некоректну відповідь (не JSON)") from exc
        if not isinstance(data, dict):
            raise SearchError(f"{self.display_name} повернув відповідь неочікуваної структури")
        return data
