"""TextProcessor — очищення, нормалізація та попередня лінгвістична обробка тексту."""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field

from spacy.tokens import Doc

from app.services.nlp.nlp_models import NlpModelRegistry, detect_language, registry

_CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f\ufffe\uffff]")
_URL_RE = re.compile(r"https?://\S+|www\.\S+")
_EMAIL_RE = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")
_REF_RE = re.compile(r"\[\s*(\d+|[a-z]|citation needed|ред\.|edit|джерело\?)\s*\]", re.I)
# RC3: службові позначки енциклопедій — «[update]», «[non-primary source needed]», «[when?]», примітки «[к 1]»,
# «[прим. 2]», «[note 3]»
_WIKI_MARK_RE = re.compile(r"\[\s*(?:update|when\?|who\?|which\?|by whom\?|dubious[^\]\n]{0,30}|"
                           r"[^\[\]\n]{0,40}\bneeded|[^\[\]\n]{0,30}\bпотрібн\w*|уточнити|"
                           r"(?:[a-zа-яіїєґ]{1,6}\.?\s*)\d{1,3})\s*\]", re.I)
# RC3: рядки програмного коду та команд (приклади на сторінках документації, блоки коду) — не зв'язний текст
_CODE_LINE_RE = re.compile(
    r"^(?:>>>|\.\.\.\s|\$\s|#\s|//|/\*|\*/|import\s+\w|from\s+[\w.]+\s+import\b|"
    r"(?:pip3?|npm|yarn|conda|apt(?:-get)?|brew|sudo|git|docker|python3?|cd)\s+[\w-]|"
    r"(?:def|class|return|const|let|var|function|public|private|#include|SELECT|INSERT)\s+[\w(*]|"
    r"print\(|[\w.]+\(.*\)\s*[;{]?$|[\w.\[\]:, ]+\s*[+\-*/]?=\s*[^=\s])")
_APOSTROPHES = str.maketrans({"ʼ": "'", "’": "'", "`": "'", "‘": "'", "“": '"', "”": '"', "„": '"', "«": '"',
                              "»": '"', " ": " ", "​": "", "­": ""})
# рядки бібліографії / посилань (типові для вебсторінок) — джерело хибних «індивідів»
_CITATION_RE = re.compile(r"\b(pp?\.|doi|isbn|issn|s2cid|pmid|pmc\d*|arxiv|retrieved|archived|bibcode|"
                          r"vol\.|et al\.|ed\.|eds\.|proceedings|journal of)\b", re.I)
# AUD-007: українські (і змішані) бібліографічні маркери
_CITATION_UK_RE = re.compile(r"(\bс\.\s?\d|\bсс\.\s?\d|\bт\.\s?\d|\bвип\.|\bвид-во\b|\bвидавництво\b|\bред\.|"
                             r"\bупоряд\.|\bпереклад\b|—\s?[КМХЛ]\.\s?:|\b[КМХЛ]\.\s?:\s?[А-ЯІЇЄҐ]|№\s?\d|"
                             r"\bпроцитовано\b|\bархів\b|\bджерело\b|\bоригіналу\b|\bперевірено\b)", re.I)
# одного такого маркера достатньо, щоб вважати рядок службовим (архівні посилання Wikipedia)
_STRONG_CITATION_RE = re.compile(r"(архівовано|wayback machine|процитовано|retrieved \d|archived from|"
                                 r"посилання на джерело|isbn[\s:-]*\d)", re.I)
_BOILERPLATE_RE = re.compile(
    r"^(cookie|accept|subscribe|sign up|log in|share|follow us|all rights reserved|©|copyright|"
    r"читати також|підписуйтесь|поділитися|усі права захищені|реклама|перейти до|зміст\b|навігація)", re.I)
# заголовки завершальних розділів: після них — примітки, джерела, бібліографія, навігація
_TAIL_SECTIONS = {"примітки", "джерела", "література", "посилання", "див. також", "виноски", "джерела та література",
                  "references", "external links", "see also", "further reading", "notes", "bibliography",
                  "sources", "citations", "footnotes"}
# AUD-007: службові вставки енциклопедій — вимова, транскрипції, кнопки прослуховування, залишки шаблонів
_PRONUNCIATION_RE = re.compile(
    r"(?:МФА|IPA|[A-Z][a-z]+ pronunciation|вимова)\s*:\s*"                                 # мітка транскрипції
    r"|\[[^\[\]\n]*[ˈˌːʔəɪʊɛɔæɑʃʒθðŋɲʲ][^\[\]\n]*\]"                                       # [ˈkɪjiu̯]
    r"|/[^/\s][^/\n]{0,40}[ˈˌːəɪʊɛɔæɑʃʒθðŋ][^/\n]{0,40}/(?:\s*ⓘ)?(?:\s+[A-Za-z]*[A-Z]{2}[A-Za-z-]*)?"  # /raɪn/ RYNE
    r"|\(\s*прослухати\s*\)|ⓘ|\[⇨\]|\[\s*\]", re.I)
_DATE_ARTIFACT_RE = re.compile(r"(\d{3,4})\((?:\d{8}|\d{4}-\d{2}-\d{2})\)")
_TEMPLATE_RE = re.compile(r"\|[\w ]{2,40}=\s*")
_EMPTY_PARENS_RE = re.compile(r"\(\s*(?:[,;]|or|або)?\s*\)|(?<=\()\s*[;,]\s*")
_STRESS_RE = re.compile(r"[̀́]")  # знаки наголосу: «Ки́їв» → «Київ»
_CYR_STRESS_RE = re.compile(r"(?<=[Ѐ-ӿ])[̀́]")
_LATIN_STRESSED_IN_CYR_RE = re.compile(r"(?<=[Ѐ-ӿ])([aeiouyAEIOUY])[̀́]|"
                                       r"([aeiouyAEIOUY])[̀́](?=[Ѐ-ӿ])")
_LATIN_TO_CYR = dict(zip("aeiouyAEIOUY", "аеіоуиАЕІОУИ"))


@dataclass
class ProcessedText:
    source_id: str
    language: str | None
    text: str
    docs: list[Doc] = field(default_factory=list)
    error: str | None = None
    skipped: list[str] = field(default_factory=list)  # фрагменти непідтримуваною мовою (початок тексту)


class TextProcessor:
    def __init__(self, models: NlpModelRegistry | None = None, chunk_chars: int = 5000):
        self.models = models or registry
        self.chunk_chars = chunk_chars

    # ------------------------------------------------------------------ очищення
    def clean(self, text: str) -> str:
        text = unicodedata.normalize("NFC", text or "").translate(_APOSTROPHES)
        text = self._strip_stress(text)
        text = _CONTROL_RE.sub(" ", text)  # BUG-007: керівні символи не повинні потрапляти в онтологію
        text = _URL_RE.sub(" ", text)
        text = _EMAIL_RE.sub(" ", text)
        text = _REF_RE.sub("", text)
        text = _WIKI_MARK_RE.sub(" ", text)  # пробіл: «2026[update]Python» → «2026 Python»
        text = _PRONUNCIATION_RE.sub("", text)
        text = _TEMPLATE_RE.sub(" ", text)
        text = _DATE_ARTIFACT_RE.sub(lambda mt: mt.group(1), text)  # «1814(18140309)», «1866(1866-09-29)» — машинні дублікати дат
        text = _EMPTY_PARENS_RE.sub("", text)
        raw_lines = [re.sub(r"[ \t]+", " ", ln).strip() for ln in text.splitlines()]
        total = sum(len(ln) for ln in raw_lines) or 1
        lines, seen = [], 0
        for line in raw_lines:
            seen += len(line)
            if not line:
                continue
            # AUD-007: завершальні розділи («Примітки», «References») у другій половині сторінки — далі лише службове
            if line.lower().rstrip(":. ") in _TAIL_SECTIONS and seen > 0.4 * total and lines:
                break
            if _BOILERPLATE_RE.match(line) or self._is_citation(line) or self._is_code(line):
                continue
            # рядки меню/навігації: дуже короткі та без розділових знаків
            if len(line.split()) < 4 and not re.search(r"[.!?:;]", line):
                continue
            lines.append(line)
        return "\n".join(lines)

    @staticmethod
    def _strip_stress(text: str) -> str:
        """Знаки наголосу в кириличних словах («Ки́їв», «Київстáр» з латинською á) → без наголосу.

        Діакритика латинських слів («José», «Île-de-France») не змінюється.
        """
        if not _STRESS_RE.search(unicodedata.normalize("NFD", text)):
            return text
        t = unicodedata.normalize("NFD", text)
        t = _LATIN_STRESSED_IN_CYR_RE.sub(lambda m: _LATIN_TO_CYR[m.group(1) or m.group(2)], t)
        t = _CYR_STRESS_RE.sub("", t)
        return unicodedata.normalize("NFC", t)

    @staticmethod
    def _is_code(line: str) -> bool:
        """RC3: рядок програмного коду, команда встановлення чи виклик функції. Звичайне речення з назвами ПЗ
        («NumPy brings the power of C and Fortran to Python.») не відкидається: потрібна ознака коду на початку
        рядка або висока частка службових символів без звичайних слів."""
        if _CODE_LINE_RE.match(line) and not re.search(r"[a-zа-яіїєґ]{3,}\s+[a-zа-яіїєґ]{3,}\s+[a-zа-яіїєґ]{3,}.*[.!?]$", line):
            return True
        symbols = sum(ch in "=(){}[];<>_*#$|\\" for ch in line)
        words = re.findall(r"[^\W\d_]{3,}", line)
        return len(line) >= 8 and symbols / len(line) > 0.12 and len(words) < 6

    @staticmethod
    def _is_citation(line: str) -> bool:
        """Бібліографічний запис або архівне посилання, а не зв'язний текст (en та uk маркери)."""
        if _STRONG_CITATION_RE.search(line) and len(line) < 400:
            return True
        markers = len(_CITATION_RE.findall(line)) + len(_CITATION_UK_RE.findall(line))
        if markers >= 2:
            return True
        # «Прізвище І. П. Назва. — К. : Вид., 1999.» — ініціали + рік + мало дієслівного тексту
        return markers >= 1 and bool(re.search(r"\b[А-ЯІЇЄҐA-Z]\.\s?[А-ЯІЇЄҐA-Z]\.", line)) and \
            bool(re.search(r"\b(1[5-9]|20)\d\d\b", line)) and len(line) < 300

    def chunks(self, text: str) -> list[str]:
        """Розбиття на фрагменти за абзацами (обмежує пам'ять spaCy і не розриває речення)."""
        out, cur = [], ""
        for para in text.split("\n"):
            if len(cur) + len(para) + 1 > self.chunk_chars and cur:
                out.append(cur)
                cur = ""
            cur = f"{cur}\n{para}" if cur else para
        if cur:
            out.append(cur)
        return out

    # ------------------------------------------------------------------ обробка
    def process(self, source_id: str, text: str, language: str | None = None) -> ProcessedText:
        """Очищення та лінгвістична обробка.

        AUD-005: мова визначається автоматично для документа і для кожного фрагмента окремо; параметр `language`
        (мова пошуку) лише підказка для коротких фрагментів, мову яких не вдається визначити надійно.
        Фрагменти непідтримуваною мовою (зокрема російською) пропускаються й записуються в `skipped`.
        """
        cleaned = self.clean(text)
        doc_lang = detect_language(cleaned)
        if sum(ch.isalpha() for ch in cleaned) >= 60:
            language = None  # мову довшого тексту визначено (або не підтримано) автоматично — підказка не потрібна
        result = ProcessedText(source_id=source_id, language=doc_lang, text=cleaned)
        if not cleaned:
            result.error = "Після очищення текст порожній"
            return result
        # абзаци групуються у фрагменти однієї мови (змішані сторінки: англомовні цитати в українському тексті)
        groups: dict[str, list[str]] = {}
        runs: list[tuple[str | None, list[str]]] = []
        for para in cleaned.split("\n"):
            lang = self._chunk_language(para, doc_lang, language)
            if runs and runs[-1][0] == lang:
                runs[-1][1].append(para)
            else:
                runs.append((lang, [para]))
        for lang, paras in runs:
            for chunk in self.chunks("\n".join(paras)):
                if lang is None:
                    result.skipped.append(chunk[:80])
                    continue
                groups.setdefault(lang, []).append(chunk)
        if not groups:
            result.error = "Мову тексту не підтримано (підтримуються українська та англійська)"
            result.language = None
            return result
        result.language = max(groups, key=lambda k: sum(len(c) for c in groups[k]))
        for lang, chunks in groups.items():
            result.docs += list(self.models.get(lang).pipe(chunks, batch_size=8))
        return result

    @staticmethod
    def _chunk_language(chunk: str, doc_lang: str | None, hint: str | None) -> str | None:
        letters = sum(ch.isalpha() for ch in chunk)
        own = detect_language(chunk) if letters >= 60 else None
        if own is not None:
            return own
        if letters >= 200 or (letters >= 60 and doc_lang is None):
            return None  # достатньо тексту, але мова не підтримується (напр., російськомовний абзац)
        return doc_lang or hint
