"""Налаштування застосунку (читаються з .env та змінних середовища)."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent  # .../src
APP_VERSION = "2.0.0"

load_dotenv(BASE_DIR / ".env")


def _int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, default))
    except ValueError:
        return default


def _float(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, default))
    except ValueError:
        return default


@dataclass
class Settings:
    host: str = field(default_factory=lambda: os.getenv("APP_HOST", "127.0.0.1"))
    port: int = field(default_factory=lambda: _int("APP_PORT", 8000))
    # AUD-011: дозволені значення заголовка Host (захист від DNS rebinding) — через кому
    allowed_hosts: list[str] = field(default_factory=lambda: [
        h.strip().lower() for h in os.getenv("ALLOWED_HOSTS", "127.0.0.1,localhost,::1").split(",") if h.strip()])
    database_path: Path = field(
        default_factory=lambda: Path(os.getenv("DATABASE_PATH", str(BASE_DIR / "data" / "ontologies.db")))
    )
    log_dir: Path = field(default_factory=lambda: Path(os.getenv("LOG_DIR", str(BASE_DIR / "data" / "logs"))))
    base_iri: str = field(default_factory=lambda: os.getenv("ONTOLOGY_BASE_IRI", "http://example.org/ontology/"))

    # Пошук
    search_provider: str = field(default_factory=lambda: os.getenv("SEARCH_PROVIDER", "serper"))
    serper_api_key: str = field(default_factory=lambda: os.getenv("SERPER_API_KEY", ""))
    brave_api_key: str = field(default_factory=lambda: os.getenv("BRAVE_API_KEY", ""))
    google_cse_api_key: str = field(default_factory=lambda: os.getenv("GOOGLE_CSE_API_KEY", ""))
    google_cse_cx: str = field(default_factory=lambda: os.getenv("GOOGLE_CSE_CX", ""))
    search_timeout: float = field(default_factory=lambda: _float("SEARCH_TIMEOUT", 15.0))
    max_search_results: int = field(default_factory=lambda: _int("MAX_SEARCH_RESULTS", 20))

    # Завантаження сторінок
    fetch_timeout: float = field(default_factory=lambda: _float("FETCH_TIMEOUT", 10.0))
    fetch_max_bytes: int = field(default_factory=lambda: _int("FETCH_MAX_BYTES", 3_000_000))
    fetch_max_redirects: int = field(default_factory=lambda: _int("FETCH_MAX_REDIRECTS", 5))
    fetch_concurrency: int = field(default_factory=lambda: _int("FETCH_CONCURRENCY", 4))
    respect_robots_txt: bool = field(default_factory=lambda: os.getenv("RESPECT_ROBOTS_TXT", "true").lower() == "true")
    user_agent: str = field(
        default_factory=lambda: os.getenv(
            "USER_AGENT", "OntologyBuilder/1.0 (educational research project; +http://127.0.0.1)"
        )
    )
    # Тільки для тестів: дозволити локальні адреси (НЕ вмикати у звичайному режимі)
    allow_private_urls: bool = field(default_factory=lambda: os.getenv("ALLOW_PRIVATE_URLS", "false").lower() == "true")

    # NLP
    max_text_chars_per_doc: int = field(default_factory=lambda: _int("MAX_TEXT_CHARS_PER_DOC", 60_000))
    min_cooccurrence_for_association: int = field(default_factory=lambda: _int("MIN_COOCCURRENCE", 2))


settings = Settings()


def get_settings() -> Settings:
    return settings
