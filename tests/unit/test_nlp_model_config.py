"""Конфігурації моделей spaCy: sm (стандартна) / lg (необов'язкова) з поверненням до sm."""
from app.services.nlp import nlp_models


def _resolve(monkeypatch, size, installed):
    monkeypatch.setenv("ONTO_NLP_MODEL_SIZE", size)
    monkeypatch.setattr(nlp_models.spacy.util, "is_package", lambda name: name in installed)
    nlp_models.MODEL_STATUS.clear()
    names = nlp_models._resolve_models()
    return names, nlp_models.registry.status()


def test_default_is_sm(monkeypatch):
    names, st = _resolve(monkeypatch, "", {"en_core_web_sm", "uk_core_news_sm"})
    assert names == {"en": "en_core_web_sm", "uk": "uk_core_news_sm"} and not st["fallback"]


def test_lg_used_when_installed(monkeypatch):
    names, st = _resolve(monkeypatch, "lg", {"en_core_web_lg", "uk_core_news_lg"})
    assert names == {"en": "en_core_web_lg", "uk": "uk_core_news_lg"} and not st["fallback"]


def test_missing_lg_falls_back_to_sm_with_notice(monkeypatch):
    names, st = _resolve(monkeypatch, "lg", {"en_core_web_lg"})
    assert names == {"en": "en_core_web_lg", "uk": "uk_core_news_sm"}
    assert st["fallback"] and any("uk_core_news_lg" in n for n in st["notes"])


def test_unknown_size_falls_back_to_sm(monkeypatch):
    names, st = _resolve(monkeypatch, "trf", {"en_core_web_trf"})
    assert names["en"] == "en_core_web_sm" and st["fallback"]
