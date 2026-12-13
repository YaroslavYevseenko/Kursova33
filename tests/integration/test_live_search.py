"""Тести зі справжнім веб-пошуком. Виконуються лише за наявності API-ключа в .env (позначка live)."""
import pytest

from app.config import Settings
from app.services.search.search_service import SearchService

settings = Settings()
KEYS = {"serper": settings.serper_api_key, "brave": settings.brave_api_key,
        "google_cse": settings.google_cse_api_key and settings.google_cse_cx}


@pytest.mark.live
@pytest.mark.parametrize("provider", list(KEYS))
def test_real_search_and_fetch(provider):
    if not KEYS[provider]:
        pytest.skip(f"Немає API-ключа для '{provider}' у .env — справжній пошук не перевірявся")
    svc = SearchService(settings)
    results = svc.search("ontology decision support system", 10, provider, "en")
    assert results and all(r.url.startswith("http") and not r.is_test_data for r in results)
    assert all(r.title and r.rank for r in results)
    # частина сайтів (наукові видавництва) відповідає 403 автоматизованим клієнтам — це очікувано,
    # тому перевіряється, що хоча б одне джерело отримано, а кожна відмова має причину
    docs = svc.fetch_documents(results)
    assert any(d.status == "ok" and len(d.text) > 200 for d in docs)
    assert all(d.error for d in docs if d.status != "ok")
