"""Морфологія української мови для назв індивідів (AUD-003).

* `nominative(span)` — називна форма багатослівної назви з узгодженням означень з головним словом
  («Київської області» → «Київська область», «Михайла Грушевського» → «Михайло Грушевський»);
  залежні слова в непрямих відмінках («академія наук України») не змінюються.
* `stem_key(text)` — основа назви без флексій для об'єднання відмінкових форм
  («Говерла/Говерлу/Говерли/Говерлі» → «говерл»), якщо лематизатор не знає слова.

Використовується pymorphy3 (той самий аналізатор, що й у лематизаторі моделі uk_core_news_sm).
"""
from __future__ import annotations

import re
import threading

from spacy.tokens import Span, Token

_CASES = {"Nom": "nomn", "Gen": "gent", "Dat": "datv", "Acc": "accs", "Ins": "ablt", "Loc": "loct", "Voc": "voct"}
_AGREE_DEPS = {"amod", "det", "nummod"}
_NAME_DEPS = {"flat:name", "flat", "flat:title"}
_CYR = re.compile(r"[а-яіїєґ]", re.I)
_ENDINGS = sorted(["ями", "ами", "ові", "еві", "єві", "ого", "ому", "ими", "іми", "ою", "ею", "єю", "ій", "ий", "ої",
                   "ах", "ях", "ом", "ем", "єм", "ам", "ям", "ей", "их", "іх", "у", "ю", "а", "я", "і", "ї", "е",
                   "є", "о", "и", "ь"], key=len, reverse=True)

_lock = threading.Lock()
_analyzer = None


def analyzer():
    global _analyzer
    with _lock:
        if _analyzer is None:
            import pymorphy3
            _analyzer = pymorphy3.MorphAnalyzer(lang="uk")
        return _analyzer


def _case(tok: Token) -> str | None:
    c = tok.morph.get("Case")
    return _CASES.get(c[0]) if c else None


def _pick(word: str, case: str | None, pos: set[str]):
    parses = analyzer().parse(word)
    good = [p for p in parses if p.tag.POS in pos and (case is None or case in p.tag)]
    good.sort(key=lambda p: "Dist" in p.tag)  # діалектні/застарілі форми («східній» як лема) — в останню чергу
    return good[0] if good else None


def _restore_case(src: str, word: str) -> str:
    if src.isupper() and len(src) > 1:
        return word.upper()
    parts_src, parts = src.split("-"), word.split("-")
    if len(parts_src) != len(parts):
        return word[:1].upper() + word[1:] if src[:1].isupper() else word
    return "-".join(p[:1].upper() + p[1:] if s[:1].isupper() else p for s, p in zip(parts_src, parts))


def _inflect(tok: Token, grams: set[str], pos: set[str]) -> str | None:
    p = _pick(tok.text, _case(tok), pos)
    if p is None:
        return None
    if "nomn" in p.tag and not (grams - {"nomn"}):
        return tok.text
    inf = p.inflect(grams)
    return _restore_case(tok.text, inf.word) if inf else None


def nominative(span: Span) -> str | None:
    """Називна форма назви або None, якщо її не вдалося побудувати надійно."""
    root = span.root
    case = _case(root)
    if case is None or not _CYR.search(root.text):
        return None
    if case == "nomn":
        return span.text
    head = _pick(root.text, case, {"NOUN"})
    if head is None:
        return None
    number = "plur" if "plur" in head.tag else "sing"
    gender = head.tag.gender
    out: dict[int, str] = {}
    head_nom = head.inflect({"nomn"} | ({"plur"} if number == "plur" else set()))
    if head_nom is None:
        return None
    out[root.i] = _restore_case(root.text, head_nom.word)
    adj_grams = {"nomn", gender} if number == "sing" and gender else {"nomn", "plur"}
    for t in span:
        if t.i == root.i or _case(t) != case or not _CYR.search(t.text):
            continue
        if t.head.i == root.i and (t.dep_ in _AGREE_DEPS or (t.dep_ in _NAME_DEPS and t.pos_ == "ADJ")):
            w = _inflect(t, adj_grams, {"ADJF", "PRTF", "NUMR"})  # «Київської області», «Речі Посполитої»
        elif t.dep_ in _NAME_DEPS and (t.head.i == root.i or t.head.i in out):
            # «Михайла Сергійовича Грушевського»; прикметникові прізвища/прізвиська — «Ярослава Мудрого»
            w = _inflect(t, adj_grams, {"ADJF"}) or _inflect(t, {"nomn"}, {"NOUN"})
        else:
            continue
        if w is None:
            return None
        out[t.i] = w
    text = ""
    for t in span:
        text += out.get(t.i, t.text) + t.whitespace_
    return text.strip()


def stem(word: str) -> str:
    w = word.lower()
    for e in _ENDINGS:
        if w.endswith(e) and len(w) - len(e) >= 3:
            return w[: -len(e)]
    return w


def stem_key(key: str) -> str:
    """Основа ключа (кожне кириличне слово без флексії); латиниця не змінюється."""
    return " ".join(stem(w) if _CYR.search(w) else w for w in key.split())


def adjective_with_noun(adj_tokens: list[Token], noun: Token) -> str | None:
    """RC3: повна назва для члена переліку однорідних означень зі спільним іменником
    («Львівська, Івано-Франківська і Чернівецька області» → «Івано-Франківська область»;
    «Закарпатської, Львівської … областей» → «Закарпатська область»). Іменник — в однині називного відмінка,
    означення узгоджується з ним за родом. Частина перед дефісом («Івано-») не змінюється."""
    if not adj_tokens or not _CYR.search(noun.text):
        return None
    head = _pick(noun.text, _case(noun), {"NOUN"}) or _pick(noun.text, None, {"NOUN"})
    if head is None:
        return None
    # називний відмінок однини — нормальна форма іменника (у словнику uk немає граматеми «sing»)
    base = next((p for p in analyzer().parse(head.normal_form) if p.tag.POS == "NOUN" and "nomn" in p.tag), None)
    gender = (base.tag.gender if base is not None else None) or \
        {"Fem": "femn", "Masc": "masc", "Neut": "neut"}.get((noun.morph.get("Gender") or [""])[0])
    if not gender:
        return None
    noun_word = head.normal_form
    last = adj_tokens[-1]
    p = _pick(last.text, _case(last), {"ADJF"}) or _pick(last.text, None, {"ADJF"})
    if p is None:
        return None
    inf = p.inflect({"nomn", gender})
    if inf is None:
        return None
    prefix = "".join(t.text + ("" if t.text.endswith("-") or t.nbor(1).text.startswith("-") or t.whitespace_ == ""
                               else t.whitespace_) for t in adj_tokens[:-1])
    adj = prefix + _restore_case(last.text, inf.word)
    adj = re.sub(r"\s*-\s*", "-", adj)
    return f"{adj} {noun_word}"
