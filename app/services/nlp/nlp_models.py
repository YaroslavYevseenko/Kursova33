"""Завантаження моделей spaCy та визначення мови тексту."""
from __future__ import annotations

import logging
import os
import re
import threading

import spacy
from spacy.language import Language

log = logging.getLogger(__name__)

_MODEL_BASE = {"en": "en_core_web", "uk": "uk_core_news"}


SUPPORTED_SIZES = ("sm", "md", "lg")
# стан вибору моделей для /api/health: потрібний розмір, фактично використані моделі, повідомлення про заміну
MODEL_STATUS: dict = {}


def _resolve_models() -> dict[str, str]:
    """Розмір моделей spaCy: ONTO_NLP_MODEL_SIZE=sm|lg (md також приймається).

    sm — стандартна конфігурація продукту (≈ 60 МБ моделей); lg — необов'язкова (≈ 700 МБ, вектори
    слів; краще виявлення та класифікація індивідів — див. Release_2.0.0_RC2/NLP_EVALUATION.md).
    Якщо модель потрібного розміру не встановлено, використовується sm і записується попередження.
    """
    import app.config  # noqa: F401  — завантаження .env до читання змінних середовища
    raw = os.environ.get("ONTO_NLP_MODEL_SIZE", "").strip().lower() or "sm"
    size = raw if raw in SUPPORTED_SIZES else "sm"
    names, notes = {}, []
    if raw not in SUPPORTED_SIZES:
        notes.append(f"ONTO_NLP_MODEL_SIZE={raw!r} не підтримується (sm або lg) — використано sm")
    for lang, base in _MODEL_BASE.items():
        wanted = f"{base}_{size}"
        if size != "sm" and not spacy.util.is_package(wanted):
            notes.append(f"модель {wanted} не встановлено — для мови '{lang}' використано {base}_sm "
                         f"(встановлення: python -m spacy download {wanted})")
            wanted = f"{base}_sm"
        names[lang] = wanted
    for n in notes:
        log.warning(n)
    MODEL_STATUS.update({"requested_size": raw, "models": names, "fallback": bool(notes), "notes": notes})
    return names


MODEL_NAMES = _resolve_models()
SUPPORTED_LANGUAGES = tuple(MODEL_NAMES)

_EN_STOP = {"the", "and", "of", "to", "in", "is", "for", "that", "with", "as", "was", "on", "by", "are", "it",
            "this", "from", "an", "be", "or", "which", "has", "its", "at", "were", "have"}
_OTHER_LATIN_STOP = {"der", "die", "das", "und", "ist", "nicht", "mit", "den", "ein", "eine", "le", "la", "les", "et",
                     "est", "des", "une", "dans", "el", "los", "las", "y", "es", "una", "del", "il", "di", "che",
                     "per", "jest", "nie", "się", "och", "het", "een", "van", "ist", "im", "über"}
_UK_LETTERS = set("іїєґІЇЄҐ")
_RU_STOP = {"что", "это", "как", "его", "она", "они", "был", "была", "были", "также", "который", "которые", "года",
            "при", "или", "если", "между", "после", "где", "когда", "только", "более", "очень"}
_UK_STOP = {"що", "це", "як", "його", "вона", "вони", "був", "була", "були", "також", "який", "які", "року", "при",
            "або", "якщо", "між", "після", "де", "коли", "лише", "більш", "дуже", "та", "і", "й", "у", "в", "з", "на"}
_RU_LETTERS = set("ыэъёЫЭЪЁ")


def detect_language(text: str) -> str | None:
    """Евристичне визначення мови: 'uk', 'en' або None (непідтримувана/невизначена)."""
    sample = text[:20000]
    letters = [ch for ch in sample if ch.isalpha()]
    if len(letters) < 20:
        return None
    cyr = sum(1 for ch in letters if "Ѐ" <= ch <= "ӿ")
    if cyr / len(letters) > 0.5:
        # BUG-005: текст без специфічних літер (і, ї, є, ґ / ы, э, ъ, ё) вважається українським;
        # російським — лише якщо його специфічних літер більше
        uk = sum(1 for ch in sample if ch in _UK_LETTERS)
        ru = sum(1 for ch in sample if ch in _RU_LETTERS)
        if ru > uk:
            return None
        # AUD-005: російський текст без літер ы/э/ъ/ё (короткі фрагменти) — за службовими словами
        words = re.findall(r"[^\W\d_]+", sample.lower())
        ru_w = sum(1 for w in words if w in _RU_STOP)
        uk_w = sum(1 for w in words if w in _UK_STOP)
        return None if ru_w > max(2, 2 * uk_w) else "uk"
    words = re.findall(r"[^\W\d_]+", sample.lower())
    if not words:
        return None
    en = sum(1 for w in words if w in _EN_STOP)
    other = sum(1 for w in words if w in _OTHER_LATIN_STOP)
    if en / len(words) >= 0.08 and en >= other:
        return "en"
    # BUG-005: короткі англійські речення можуть не містити службових слів —
    # приймаємо, якщо немає ознак іншої мови (службові слова чи діакритика інших латинських мов)
    non_ascii = sum(1 for ch in letters if not ch.isascii())
    if other == 0 and non_ascii / len(letters) < 0.02:
        return "en"
    return None


_ABBREVIATIONS = {"mr", "mrs", "ms", "dr", "prof", "st", "jr", "sr", "inc", "ltd", "co", "corp", "vs", "etc", "e.g",
                  "i.e", "u.s", "u.k", "no", "vol", "fig", "approx", "dept", "ім", "м", "вул", "проф", "див", "т.д",
                  "т.п", "р", "рр", "ст", "с", "грн", "тис", "млн", "млрд",
                  # AUD-007: позначки мов в енциклопедичних вставках («лат. Leopolis») не завершують речення
                  "лат", "пол", "нім", "англ", "укр", "рос", "біл", "івр", "їд", "крим", "фр", "латиніз", "заст",
                  "д.-рус", "ст.-слов", "д.-грец", "стилізовано", "ім", "англ", "дослівно", "сучасн", "бл", "н.е"}


# BUG-003/BUG-014: крапка після назви з великою літерою в середині («SpaceX.», «OpenAI.») — окремий токен
CAMELCASE_PERIOD_SUFFIX = r"(?<=[a-z][A-Z])\."


def _customize_tokenizer(nlp: Language) -> None:
    suffixes = list(nlp.Defaults.suffixes or []) + [CAMELCASE_PERIOD_SUFFIX]
    nlp.tokenizer.suffix_search = spacy.util.compile_suffix_regex(suffixes).search


def _is_abbreviation(word: str) -> bool:
    w = word.lower().rstrip(".")
    return w in _ABBREVIATIONS or (len(w) == 1 and w.isalpha()) or "." in w


@Language.component("sentence_hints")
def sentence_hints(doc):
    """BUG-003: явні межі речень перед синтаксичним аналізатором.

    Токен після «.», «!» або «?» з великої літери починає нове речення, якщо перед крапкою
    не стоїть типове скорочення чи ініціал. Парсер spaCy поважає встановлені межі.
    (Відокремлення крапки від назв на кшталт «SpaceX.» виконує токенізатор — див. CAMELCASE_PERIOD_SUFFIX;
    попереднє розщеплення через retokenize залишало некоректне дерево залежностей — BUG-014.)
    """
    for i in range(1, len(doc)):
        # «Шевченко (1814, … Російська імперія) — український поет»: тире після дужки продовжує речення
        if doc[i].text in ("—", "–") and doc[i - 1].text.endswith(")"):
            doc[i].is_sent_start = False
    for i in range(2, len(doc)):
        prev, tok = doc[i - 1], doc[i]
        if prev.text not in (".", "!", "?") or not (tok.text[:1].isupper() or tok.text[:1].isdigit()):
            continue
        if _is_abbreviation(doc[i - 2].text):
            continue
        # BUG-014: не утворювати однослівних «речень» («…". SpaceX. July 10») — парсер лишає такий токен без зв'язку
        if i + 1 < len(doc) and doc[i + 1].text in (".", "!", "?"):
            continue
        tok.is_sent_start = True
    return doc


class NlpModelRegistry:
    """Лінивий потокобезпечний кеш моделей spaCy."""

    def __init__(self):
        self._models: dict[str, Language] = {}
        self._lock = threading.Lock()

    def get(self, lang: str) -> Language:
        if lang not in MODEL_NAMES:
            raise ValueError(f"Мова '{lang}' не підтримується")
        with self._lock:
            if lang not in self._models:
                log.info("loading spaCy model %s", MODEL_NAMES[lang])
                nlp = spacy.load(MODEL_NAMES[lang])
                nlp.max_length = 2_000_000
                _customize_tokenizer(nlp)
                if "parser" in nlp.pipe_names and "sentence_hints" not in nlp.pipe_names:
                    nlp.add_pipe("sentence_hints", first=True)
                self._models[lang] = nlp
            return self._models[lang]

    @staticmethod
    def status() -> dict:
        return dict(MODEL_STATUS)

    def available(self) -> dict[str, bool]:
        res = {}
        for lang, name in MODEL_NAMES.items():
            try:
                res[lang] = spacy.util.is_package(name)
            except Exception:  # noqa: BLE001
                res[lang] = False
        return res


registry = NlpModelRegistry()
