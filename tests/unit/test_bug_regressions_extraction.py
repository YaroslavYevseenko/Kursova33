"""BUG-015: після кількох обробок тієї самої сторінки в одному процесі сервера її текст відкидався.

Причина: trafilatura.extract(..., deduplicate=True) рахував фрагменти тексту в спільному для всього процесу
кеші (trafilatura.deduplication.LRU_TEST). Лічильники накопичувались між незалежними задачами аналізу, і
фрагменти (а згодом увесь документ) вважались «дублікатами». Тести перевіряють, що виділення тексту не залежить
від попередніх і паралельних обробок і не змінює спільний кеш бібліотеки.
"""
from concurrent.futures import ThreadPoolExecutor

import pytest
from trafilatura.deduplication import LRU_TEST

from app.config import Settings
from app.services.search.base import SearchResult
from app.services.search.providers import DemoProvider
from app.services.search.search_service import SearchService
from app.services.search.web_page_parser import FetchedPage, WebPageParser

# Спільний для всіх сторінок блок (як меню чи підвал сайту) — саме такі фрагменти раніше відкидались.
COMMON = ("This portal is maintained by the regional knowledge engineering group and publishes reviews of "
          "software tools, research institutions and decision support technologies.")
TOPICS = {
    "https://site.example/protege": [
        "Protégé is a free open-source ontology editor developed by Stanford University in California.",
        "The editor supports the Web Ontology Language and provides plug-ins for reasoning and visualisation.",
        "Many research groups use Protégé to build domain ontologies for medicine, biology and engineering.",
    ],
    "https://site.example/kharkiv": [
        "Kharkiv Polytechnic Institute was founded in 1885 and became one of the largest technical universities.",
        "Its departments train engineers in power engineering, mechanics, chemistry and computer science.",
        "The university library keeps historical collections that document the development of Ukrainian science.",
    ],
    "https://site.example/numpy": [
        "NumPy is a library for the Python programming language that provides multidimensional array objects.",
        "SciPy builds on NumPy and adds modules for optimisation, integration, interpolation and statistics.",
        "Both projects are developed by open communities and are widely used in scientific computing research.",
    ],
}


def page_html(url: str) -> str:
    paras = "".join(f"<p>{p} {p}</p>" for p in TOPICS[url])
    return (f"<html><head><title>{url}</title></head><body><nav>Home | News | Contacts</nav><main><article>"
            f"<h1>{url.rsplit('/', 1)[-1]}</h1>{paras}<p>{COMMON}</p></article></main>"
            f"<footer><p>{COMMON}</p></footer></body></html>")


@pytest.fixture()
def parser(monkeypatch):
    def fake_fetch(self, url, max_bytes=None, check_robots=True):
        return FetchedPage(url=url, final_url=url, content=page_html(url).encode(), content_type="text/html",
                           encoding="utf-8", truncated=False)
    monkeypatch.setattr(WebPageParser, "fetch", fake_fetch)
    return WebPageParser(respect_robots=False)


def reference(parser) -> dict[str, str]:
    return {u: parser.extract(page_html(u), u)[1] for u in TOPICS}


def test_bug015_same_page_30_sequential_extractions(parser):
    url = "https://site.example/protege"
    texts = [parser.extract(page_html(url), url)[1] for _ in range(30)]
    assert len(set(texts)) == 1
    assert len(texts[0]) >= 200 and "Protégé" in texts[0] and COMMON in texts[0]


def test_bug015_repeated_processing_of_different_sources(parser):
    ref = reference(parser)
    for _ in range(15):
        for u in TOPICS:
            assert parser.extract(page_html(u), u)[1] == ref[u]


def test_bug015_parallel_extraction_of_same_and_different_pages(parser):
    ref = reference(parser)
    urls = list(TOPICS) * 20 + ["https://site.example/protege"] * 20
    with ThreadPoolExecutor(max_workers=8) as pool:
        got = list(pool.map(lambda u: (u, parser.extract(page_html(u), u)[1]), urls))
    assert all(text == ref[u] for u, text in got)


def test_bug015_shared_library_cache_not_used(parser):
    before = dict(LRU_TEST.cache)
    for u in TOPICS:
        parser.extract(page_html(u), u)
    assert dict(LRU_TEST.cache) == before


def analysis_task(service: SearchService, urls: list[str]) -> dict[str, tuple[str, str]]:
    results = [SearchResult(title="t", url=u, snippet="", rank=i + 1, provider="serper") for i, u in enumerate(urls)]
    return {d.url: (d.status, d.text) for d in service.fetch_documents(results)}


def test_bug015_no_text_loss_between_independent_analysis_tasks(parser):
    """Незалежні задачі отримання текстів (як у фоновому аналізі): послідовно й паралельно,
    з однаковими та різними наборами джерел. Жодне джерело не втрачає текст."""
    service = SearchService(Settings(), providers={"demo": DemoProvider()}, parser=parser)
    ref = reference(parser)
    sets = [list(TOPICS), ["https://site.example/protege"], ["https://site.example/numpy", "https://site.example/kharkiv"]]
    for _ in range(10):                                   # послідовні задачі
        for urls in sets:
            for u, (status, text) in analysis_task(service, urls).items():
                assert status == "ok" and text == ref[u]
    with ThreadPoolExecutor(max_workers=4) as pool:       # паралельні задачі
        runs = list(pool.map(lambda urls: analysis_task(service, urls), sets * 10))
    for run in runs:
        for u, (status, text) in run.items():
            assert status == "ok" and text == ref[u]
