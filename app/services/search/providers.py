"""Реалізації SearchProvider.

* SerperProvider    — результати пошуку Google через Serper.dev (основний; Google-сумісний).
* BraveProvider     — Brave Search API (незалежний вебіндекс).
* GoogleCseProvider — Google Custom Search JSON API (лише для наявних ключів: закритий для нових
                      клієнтів, Google оголосив його вимкнення 01.01.2027).
* DemoProvider      — ТЕСТОВИЙ режим: локальні тексти з data/demo_corpus. Результати завжди
                      позначені is_test_data=True і не видаються за справжній веб-пошук.
"""
from __future__ import annotations

import re
from pathlib import Path

from app.config import BASE_DIR
from app.models.errors import SearchError
from app.services.search.base import HttpSearchProvider, SearchProvider, SearchResult

DEMO_SCHEME = "demo://"


def _str(v) -> str:
    return v if isinstance(v, str) else ""


class SerperProvider(HttpSearchProvider):
    name = "serper"
    display_name = "Google (Serper.dev)"
    endpoint = "https://google.serper.dev/search"
    max_results = 20

    def __init__(self, api_key: str, **kw):
        super().__init__(**kw)
        self.api_key = api_key

    def is_configured(self) -> bool:
        return bool(self.api_key)

    def search(self, query, num_results, language=None):
        payload = {"q": query, "num": min(num_results, self.max_results)}
        if language in ("uk", "en"):
            payload["hl"] = language
            payload["gl"] = "ua" if language == "uk" else "us"
        data = self._request("POST", self.endpoint, json=payload,
                             headers={"X-API-KEY": self.api_key, "Content-Type": "application/json"})
        organic = data.get("organic")
        if organic is None:
            if data.get("message"):
                raise SearchError(f"Serper.dev: {data['message']}")
            return []
        return [SearchResult(title=_str(it.get("title")), url=_str(it.get("link")), snippet=_str(it.get("snippet")),
                             rank=i + 1, provider=self.name)
                for i, it in enumerate(organic) if isinstance(it, dict) and _str(it.get("link"))]


class BraveProvider(HttpSearchProvider):
    name = "brave"
    display_name = "Brave Search API"
    endpoint = "https://api.search.brave.com/res/v1/web/search"
    max_results = 20

    def __init__(self, api_key: str, **kw):
        super().__init__(**kw)
        self.api_key = api_key

    def is_configured(self) -> bool:
        return bool(self.api_key)

    def search(self, query, num_results, language=None):
        params = {"q": query, "count": min(num_results, self.max_results)}
        if language in ("uk", "en"):
            params["search_lang"] = language
        data = self._request("GET", self.endpoint, params=params,
                             headers={"X-Subscription-Token": self.api_key, "Accept": "application/json"})
        results = (data.get("web") or {}).get("results") or []
        return [SearchResult(title=re.sub(r"<[^>]+>", "", _str(it.get("title"))), url=_str(it.get("url")),
                             snippet=re.sub(r"<[^>]+>", "", _str(it.get("description"))), rank=i + 1,
                             provider=self.name)
                for i, it in enumerate(results) if isinstance(it, dict) and _str(it.get("url"))]


class GoogleCseProvider(HttpSearchProvider):
    name = "google_cse"
    display_name = "Google Custom Search JSON API"
    endpoint = "https://www.googleapis.com/customsearch/v1"
    max_results = 20  # API віддає до 10 за запит → до 2 сторінок

    def __init__(self, api_key: str, cx: str, **kw):
        super().__init__(**kw)
        self.api_key, self.cx = api_key, cx

    def is_configured(self) -> bool:
        return bool(self.api_key and self.cx)

    def search(self, query, num_results, language=None):
        out: list[SearchResult] = []
        start = 1
        while len(out) < min(num_results, self.max_results):
            params = {"key": self.api_key, "cx": self.cx, "q": query, "num": min(10, num_results - len(out)),
                      "start": start}
            if language in ("uk", "en"):
                params["lr"] = f"lang_{language}"
            items = self._request("GET", self.endpoint, params=params).get("items") or []
            if not items:
                break
            for it in items:
                if isinstance(it, dict) and _str(it.get("link")):
                    out.append(SearchResult(title=_str(it.get("title")), url=_str(it.get("link")),
                                            snippet=_str(it.get("snippet")), rank=len(out) + 1, provider=self.name))
            start += 10
        return out[:min(num_results, self.max_results)]


class DemoProvider(SearchProvider):
    """Тестовий провайдер: шукає в локальному корпусі текстів (data/demo_corpus/*.txt).

    Формат файлу: перші рядки `Title: ...`, `Keywords: ...`, порожній рядок, далі текст.
    """
    name = "demo"
    display_name = "ТЕСТОВИЙ РЕЖИМ (локальний корпус)"
    is_test_provider = True
    max_results = 50

    def __init__(self, corpus_dir: Path | None = None):
        self.corpus_dir = corpus_dir or (BASE_DIR / "data" / "demo_corpus")

    def is_configured(self) -> bool:
        return self.corpus_dir.is_dir()

    def documents(self) -> dict[str, dict]:
        docs = {}
        if not self.corpus_dir.is_dir():
            return docs
        for p in sorted(self.corpus_dir.glob("*.txt")):
            raw = p.read_text(encoding="utf-8")
            head, _, body = raw.partition("\n\n")
            meta = {}
            for line in head.splitlines():
                if ":" in line:
                    k, v = line.split(":", 1)
                    meta[k.strip().lower()] = v.strip()
            docs[DEMO_SCHEME + p.stem] = {"title": meta.get("title", p.stem), "keywords": meta.get("keywords", ""),
                                          "text": body.strip()}
        return docs

    def get_text(self, url: str) -> str | None:
        doc = self.documents().get(url)
        return doc["text"] if doc else None

    def search(self, query, num_results, language=None):
        terms = [t for t in re.findall(r"\w+", query.lower()) if len(t) > 1]
        scored = []
        for url, d in self.documents().items():
            hay = (d["title"] + " " + d["keywords"] + " " + d["text"]).lower()
            score = sum(hay.count(t) for t in terms)
            if score:
                scored.append((score, url, d))
        scored.sort(key=lambda x: (-x[0], x[1]))
        res = []
        for i, (_, url, d) in enumerate(scored[:num_results]):
            snippet = d["text"][:220].rsplit(" ", 1)[0] + "…"
            res.append(SearchResult(title=f"[ТЕСТ] {d['title']}", url=url, snippet=snippet, rank=i + 1,
                                    provider=self.name, is_test_data=True))
        return res
