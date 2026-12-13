"""Спільні фікстури тестів. Тести використовують ОКРЕМУ тимчасову БД (не data/ontologies.db)."""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# RC2: тести поведінки NLP відкалібровано для базової конфігурації (моделі sm). Щоб значення ONTO_NLP_MODEL_SIZE з
# .env розробника не змінювало результатів, розмір моделі в тестах задається явно: ONTO_TEST_MODEL_SIZE (типово sm).
# Прогін з необов'язковими моделями lg: set ONTO_TEST_MODEL_SIZE=lg (результати — Release_2.0.0_RC2/TEST_REPORT.md).
os.environ["ONTO_NLP_MODEL_SIZE"] = os.environ.get("ONTO_TEST_MODEL_SIZE", "sm")

from app.config import Settings  # noqa: E402


def pytest_addoption(parser):
    parser.addoption("--live", action="store_true", default=False,
                     help="виконати тести зі справжнім платним веб-пошуком (витрачають кредити API)")


def pytest_collection_modifyitems(config, items):
    """AUD-021: тести з позначкою live за замовчуванням пропускаються, навіть якщо ключ є в .env."""
    if config.getoption("--live"):
        return
    skip = pytest.mark.skip(reason="платний веб-пошук: запустіть з --live, щоб виконати")
    for item in items:
        if "live" in item.keywords:
            item.add_marker(skip)


@pytest.fixture(scope="session")
def nlp_pipeline():
    from app.services.nlp.entity_classifier import EntityClassifier
    from app.services.nlp.entity_extractor import EntityExtractor
    from app.services.nlp.text_processor import TextProcessor
    from app.services.ontology.relation_extractor import RelationExtractor

    tp, ex, cl = TextProcessor(), EntityExtractor(), EntityClassifier()

    def run(texts: dict[str, str], min_cooc: int = 2):
        processed = [tp.process(sid, t) for sid, t in texts.items()]
        clusters = cl.classify(ex.extract(processed))
        rels = RelationExtractor(min_cooc).extract(clusters)
        return clusters, rels

    return run


def triples(rels, kind: str | None = "semantic") -> set[tuple[str, str, str]]:
    return {(r.subject.label, r.predicate, r.object.label) for r in rels if kind is None or r.kind == kind}


@pytest.fixture()
def test_settings(tmp_path) -> Settings:
    s = Settings()
    s.database_path = tmp_path / "test.db"
    s.log_dir = tmp_path / "logs"
    s.serper_api_key = ""
    s.brave_api_key = ""
    s.google_cse_api_key = ""
    s.google_cse_cx = ""
    s.search_provider = "serper"
    s.allowed_hosts = [*s.allowed_hosts, "testserver"]  # ім'я хоста starlette TestClient
    return s


@pytest.fixture()
def client(test_settings):
    from fastapi.testclient import TestClient

    from app.main import create_app
    with TestClient(create_app(test_settings)) as c:
        yield c


def wait_job(client, job_id: str, timeout: float = 180) -> dict:
    end = time.time() + timeout
    while time.time() < end:
        st = client.get(f"/api/analysis/{job_id}").json()
        if st["status"] in ("completed", "failed", "cancelled"):
            return st
        time.sleep(0.2)
    raise TimeoutError(job_id)
