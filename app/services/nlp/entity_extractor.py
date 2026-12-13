"""EntityExtractor — автоматичне виявлення індивідів у текстах.

Джерела кандидатів:
  1. Named Entity Recognition (spaCy) — особи, організації, локації, події, продукти тощо;
  2. визначальні та гіперонімічні шаблони: «X is a <тип>», «<типи> such as X, Y», «компанія X», «X — це <тип>»;
  3. технічні власні назви, яких не розпізнав NER (CamelCase, назви з цифрами: «TensorFlow», «GPT-4»);
  4. багатослівні терміни предметної області («machine learning», «обробка природної мови»).

Потім згадки нормалізуються (лемматизація, видалення артиклів/суфіксів) та обережно
об'єднуються в індивіди: точний збіг ключа, прізвище → повне ім'я, абревіатура → повна назва.
"""
from __future__ import annotations

import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field

from spacy.matcher import PhraseMatcher
from spacy.tokens import Doc, Span, Token

from app.services.nlp.lexicon import (
    ACRONYM_STOP, CONCEPT_TERM_HEADS, DETERMINERS, NER_CLASS_MAP, NOISE_ENTITIES, ORG_SUFFIXES,
    STRONG_SOFTWARE_CONTEXT, TECH_TERM_HEADS, TYPE_HEADS,
)
from app.models.vocabulary import disjoint
from app.services.nlp import uk_morph
from app.services.nlp.nlp_models import registry
from app.services.nlp.text_processor import ProcessedText

KIND_NER = "ner"
KIND_PATTERN = "pattern"
KIND_TECHNAME = "techname"
KIND_TERM = "term"
KIND_REPEAT = "repeat"  # повторна згадка, пропущена NER, знайдена за вже відомою назвою


@dataclass
class Mention:
    text: str
    key: str
    lang: str
    source_id: str
    kind: str  # ner | pattern | techname | term | repeat (повторна згадка вже знайденої назви без мітки NER)
    ner_label: str | None
    span: Span
    type_hint: str | None = None  # клас з гіперонімічного шаблону
    cluster_id: int | None = None
    seq: int = 0
    label_override: str | None = None  # RC3: відновлена повна назва («Львівська область» з переліку означень)
    group: int | None = None  # RC3: номер переліку однорідних означень зі спільним іменником  # порядковий номер фрагмента тексту (для визначення порядку речень у джерелі)

    @property
    def sent(self) -> Span:
        return self.span.sent


@dataclass
class EntityCluster:
    id: int
    key: str
    mentions: list[Mention] = field(default_factory=list)
    label: str = ""
    aliases: list[str] = field(default_factory=list)
    class_name: str | None = None
    confidence: float | None = None
    confidence_method: str | None = None
    classification_note: str = ""

    @property
    def source_ids(self) -> list[str]:
        return list(dict.fromkeys(m.source_id for m in self.mentions))

    @property
    def lang(self) -> str:
        return Counter(m.lang for m in self.mentions).most_common(1)[0][0]

    @property
    def kinds(self) -> set[str]:
        return {m.kind for m in self.mentions}


_TECHNAME_RE = re.compile(r"^(?=.*[A-Za-z])([A-Z][a-z]+[A-Z][A-Za-z]*|[a-z]+[A-Z][A-Za-z]*|[A-Za-z]+[-.]?\d[\w.]*)$")
_BAD_CHARS_RE = re.compile(r"[\n\t|@#{}<>=/\\]")
# RC3: номер версії після назви («Ruby 3.3», «Django 4.2.1»); не дати («12.03.2020»)
VERSION_RE = re.compile(r"^v?\d{1,2}\.\d{1,2}(\.\d{1,3})?([a-z]+\d*)?$")


# BUG-009: відновлення називного відмінку топонімів на -ів/-їв (Києві → Київ, Харкові → Харків, Львова → Львів).
# Лематизатор pymorphy3 для частини таких назв повертає хибні леми («кий», «харко», «львов»).
_UK_TOPONYM_SUFFIXES = [("ові", "ів"), ("ова", "ів"), ("ову", "ів"), ("овом", "ів"),
                        ("еві", "ів"), ("ева", "ів"), ("еву", "ів"), ("евом", "ів"),
                        ("єві", "їв"), ("єва", "їв"), ("єву", "їв"), ("євом", "їв")]
_UK_LOC_LABELS = {"LOC", "GPE"}


def uk_lemma(tok: Token, ner_label: str | None = None) -> str:
    """Лема українського токена з корекцією для топонімів (застосовується лише до локацій)."""
    if ner_label in _UK_LOC_LABELS and tok.pos_ == "PROPN" and tok.morph.get("Case") not in ([], ["Nom"]):
        low = tok.text.lower()
        for suf, nom in sorted(_UK_TOPONYM_SUFFIXES, key=lambda x: -len(x[0])):
            if low.endswith(suf) and len(low) - len(suf) >= 2:
                return tok.text[: len(tok.text) - len(suf)] + nom
    return tok.lemma_


_PATRONYMIC_RE = re.compile(r"(ович|евич|йович|івна|ївна|ївни|івни|овича|йовича)$", re.I)


def _merge_hyphenated(doc: Doc) -> list[Span]:
    """BUG-009: «Новограді-Волинському» — дві сутності NER, з'єднані дефісом без пробілів, → одна згадка."""
    ents = []
    for e in doc.ents:
        # «Кам'янець-Подільський»: NER позначив лише частину після дефіса — додаємо першу частину складеної назви
        s = e.start
        if (s >= 2 and doc[s - 1].text in ("-", "–") and not doc[s - 2].whitespace_ and not doc[s - 1].whitespace_
                and doc[s - 2].text[:1].isupper() and re.fullmatch(r"[^\W\d_]+(?:'[^\W\d_]+)?", doc[s - 2].text)
                and doc[s - 2].ent_type == 0):
            e = Span(doc, s - 2, e.end, label=e.label_)
        # RC2: NER включив дефіс у першу частину («Кам'янець-» + «Подільської міської громади»)
        if ents and ents[-1].end == e.start and doc[e.start - 1].text in ("-", "–") and not doc[e.start - 1].whitespace_:
            ents[-1] = Span(doc, ents[-1].start, e.end, label=e.label_)
            continue
        ents.append(e)
    out: list[Span] = []
    i = 0
    while i < len(ents):
        cur = ents[i]
        while (i + 1 < len(ents) and ents[i + 1].start == cur.end + 1 and doc[cur.end].text in ("-", "–")
               and not doc[cur.end - 1].whitespace_ and not doc[cur.end].whitespace_):
            # тип складеної назви визначає остання (головна) частина: «Кирило-Мефодіївське братство»
            cur = Span(doc, cur.start, ents[i + 1].end, label=ents[i + 1].label_)
            i += 1
        out.append(cur)
        i += 1
    return out


def _tree_is_valid(doc: Doc) -> bool:
    """BUG-014: кожен токен або має батька, або є коренем речення (інакше Span.root кидає E039)."""
    for sent in doc.sents:
        roots = [t for t in sent if t.head.i == t.i]
        if len(roots) != 1 or any(not (sent.start <= t.head.i < sent.end) for t in sent):
            return False
    return True


_NAME_SUFFIXES = {"jr", "sr", "ii", "iii", "iv", "phd", "md"}
# RC3: прикметникова форма власної назви-означення («Львівська», «Закарпатської», «Скибова», «Магурська»)
_ADJ_FORM_RE = re.compile(r"(ськ|цьк|зьк|ов|ев|єв|ин|їн|ичн)(а|ої|ій|у|ою|ий|ого|ому|им|ім|е|і|их|ими)$", re.I)


def _split_at_commas(sp: Span) -> list[Span]:
    """RC3: NER інколи зливає елементи переліку в одну назву («Statsmodels, Pingouin», «Józio), Bronisława»).
    Кома всередині назви між словами з великої літери розділяє окремі назви; частини очищуються як звичайні
    згадки. Однорідні означення («Донецькій, Луганській … областях») відкидаються раніше окремою перевіркою."""
    # «AI and Machine Learning: PyTorch, TensorFlow» — заголовок рубрики перед двокрапкою злитий із першим
    # елементом переліку (лише якщо після згадки перелік продовжується комою)
    after = sp.doc[sp.end] if sp.end < len(sp.doc) else None
    colon_cuts = [t.i for t in sp[1:-1] if t.text == ":" and sp.doc[t.i + 1].text[:1].isupper()
                  and after is not None and after.text == ","]
    cuts = colon_cuts + [t.i for t in sp[1:-1] if t.text == "," and sp.doc[t.i + 1].text[:1].isupper()
            and (sp.doc[t.i - 1].text[:1].isupper() or sp.doc[t.i - 1].text == ")")
            # «Apple Computer, Inc.», «Martin Luther King, Jr.» — суфікс після коми є частиною назви
            and sp.doc[t.i + 1].lower_.rstrip(".") not in ORG_SUFFIXES | _NAME_SUFFIXES]
    # складена назва зі службовими словами з малої літери («Department for Business, Energy and Industrial
    # Strategy») — одна назва; злиті переліки складаються лише зі слів із великої літери
    if not cuts or any(t.is_alpha and t.text[:1].islower() for t in sp):
        return [sp]
    parts, start = [], sp.start
    for c in cuts + [sp.end]:
        part = _strip_span(sp.doc[start:c])
        if part is not None and len(part) and _is_valid_surface(part.text):
            parts.append(part)
        start = c + 1
    return parts


def _strip_span(span: Span) -> Span | None:
    """Видаляє артиклі, присвійне 's, розділові знаки на краях згадки."""
    start, end = span.start, span.end
    doc = span.doc
    while start < end and (doc[start].lower_ in DETERMINERS or doc[start].is_punct or doc[start].is_space):
        start += 1
    while end > start and (doc[end - 1].is_punct or doc[end - 1].lower_ in ("'s", "'") or doc[end - 1].is_space
                           or doc[end - 1].pos_ in ("ADP", "CCONJ", "SCONJ", "DET", "PART")):
        end -= 1  # «Machine Learning of» → «Machine Learning»
    if end <= start:
        return None
    # RC3: незбалансовані дужки — межа згадки проходить через дужку («Radium Institute (Institut du»,
    # «Python 3 to C++ (C++11», «Józio), Bronisława»): відкидаємо частину до зайвої закривної та після
    # незакритої відкривної дужки
    pairs = {")": "(", "]": "["}
    stack: list[int] = []
    for i in range(start, end):
        t = doc[i].text
        if t in ("(", "["):
            stack.append(i)
        elif t in pairs:
            if stack and doc[stack[-1]].text == pairs[t]:
                stack.pop()
            else:
                start, stack = i + 1, []
    if stack:
        end = stack[0]
    if (start, end) != (span.start, span.end):
        return _strip_span(doc[start:end]) if end > start else None
    return doc[start:end]


# RC3: фрагменти програмного коду — виклик функції «round(0.5», атрибут/модуль «np.int64», «x.max»,
# ідентифікатори зі знаком підкреслення «default_rng»
_CODE_SURFACE_RE = re.compile(r"[A-Za-z0-9_]\(|\b[a-z_][a-z0-9_]*\.[a-z_][A-Za-z0-9_]*|[A-Za-z0-9]_[A-Za-z0-9]")


def _is_valid_surface(text: str) -> bool:
    if len(text) < 2 or len(text) > 80 or _BAD_CHARS_RE.search(text) or _CODE_SURFACE_RE.search(text):
        return False
    if not re.search(r"[^\W\d_]", text):  # лише цифри/символи
        return False
    # RC3: незбалансовані дужки всередині назви («RAII)-like») — уривок коду чи розірваної конструкції
    if text.count("(") != text.count(")") or text.count("[") != text.count("]"):
        return False
    if text.lower() in NOISE_ENTITIES:
        return False
    if len(text.split()) > 7:
        return False
    letters = [ch for ch in text if ch.isalpha()]
    if len(letters) < 2 or (len(letters) <= 2 and text.islower()):  # «pp», «S.», «al»
        return False
    if re.fullmatch(r"[A-ZА-ЯІЇЄҐ]\.?( ?[A-ZА-ЯІЇЄҐ]\.)*", text):  # ініціали «T.», «J. R.»
        return False
    return True



# ------------------------------------------------------------------ альтернативні назви (AUD-004/AUD-009)
# Сигнали, що назва в дужках чи після коми є іншою назвою того самого індивіда
_ALIAS_CUES = {
    "en": {"also", "aka", "known", "abbreviated", "commonly", "trading", "stylized", "stylised", "short",
           "officially", "nicknamed", "anglicised", "anglicized", "translated"},
    "uk": {"також", "або", "відомий", "відома", "відоме", "відомі", "знаний", "стилізовано", "скорочено", "лат",
           "пол", "нім", "англ", "укр", "рос", "біл", "івр", "їд", "крим", "фр", "латиніз", "д.-рус", "ст.-слов",
           "д.-грец", "заст", "дослівно", "інакше", "офіційно"},
}
_ALIAS_LANG_TAGS = {"лат", "пол", "нім", "англ", "укр", "рос", "біл", "івр", "їд", "крим", "фр", "латиніз", "д.-рус",
                    "ст.-слов", "д.-грец", "заст"}


_FOREIGN_CYRILLIC_RE = re.compile("[ѣѧѫѩѭѵѳꙗъыэё]", re.I)
_SETTLEMENT_ABBR = {"с", "м", "смт", "хутір", "хут", "село", "селище", "сел"}


def _alias_links(ms: list[Mention], lang: str) -> list[tuple[Mention, Mention]]:
    """Пари «назва — альтернативна назва» з явних конструкцій одного речення.

    * «International Business Machines Corporation (IBM)», «Львів (лат. Leopolis, пол. Lwów)»;
    * «X, also known as Y», «X, відомий як Y», «X (commonly abbreviated to Y)», «X (стилізовано Y)».
    Назва після двокрапки («(ПФТС: MSICH)») не вважається альтернативною — це інший об'єкт.
    """
    out: list[tuple[Mention, Mention]] = []
    # RC3: члени відновленого переліку означень («Івано-Франківська область» з «Івано-Франківської та
    # Закарпатської областей») — окремі об'єкти, а не альтернативні назви попередньої назви
    ner = sorted((m for m in ms if m.kind in (KIND_NER, KIND_PATTERN) and m.group is None),
                 key=lambda m: m.span.start)
    for i, a in enumerate(ner):
        doc = a.span.doc
        sent_end = a.span.sent.end
        j = a.span.end
        while j < sent_end and doc[j].text in ('"', "»", "'"):  # «ПрАТ "Київстар" (англ. Kyivstar)»
            j += 1
        if j >= sent_end:
            continue
        if doc[j].text == "(":
            depth, k = 1, j + 1
            while k < sent_end and depth and k - j < 60:
                depth += doc[k].text.count("(") - doc[k].text.count(")")
                k += 1
            inner = [b for b in ner[i + 1:] if j < b.span.start and b.span.end < k]
            covered = {t for b in inner for t in range(b.span.start, b.span.end)}
            # дужки містять лише назви через кому: «(НАН України, Академія)», «(IBM)»
            names_only = bool(inner) and all(doc[t].is_punct or t in covered for t in range(j + 1, k - 1))
            for b in inner:
                before = doc[b.span.start - 1]
                after = doc[b.span.end] if b.span.end < len(doc) else None
                if after is not None and after.text == ":":
                    continue
                cue_window = {t.lower_.rstrip(".") for t in doc[max(j + 1, b.span.start - 4):b.span.start]}
                # RC3: «села Говерла (Івано-Франківська область)» — назва з родовим словом з малої літери в дужках
                # уточнює місце, а не є іншою назвою того самого об'єкта
                r = b.span.root
                if r.text[:1].islower() and r.pos_ == "NOUN" and TYPE_HEADS.get(lang, {}).get(r.lemma_.lower()) \
                        and not cue_window & _ALIAS_CUES.get(lang, set()):
                    continue
                only = b.span.start == j + 1 and after is not None and after.text in (")", ",", ";")
                if only or names_only or cue_window & _ALIAS_CUES.get(lang, set()) or before.lower_.rstrip(".") in _ALIAS_LANG_TAGS:
                    out.append((a, b))
            continue
        # «X, also known as Y» / «X, відомий як Y» / «X, or Y,» (на початку речення)
        if doc[j].text == "," and i + 1 < len(ner):
            b = ner[i + 1]
            gap = {t.lower_ for t in doc[j + 1:b.span.start]}
            if b.span.start - j <= 5 and b.span.end <= sent_end and gap and \
                    ({"known", "відомий", "відома", "відоме", "aka"} & gap or
                     (gap <= {"or", "the", "або"} and "or" in gap | {"або"} & gap and a.span.start == a.span.sent.start)):
                out.append((a, b))
    return out


def _extend_to_closing_quote(sp: Span) -> Span:
    """RC3: межа сутності всередині лапок («АЕС "» + «Тяньвань"» у моделі lg) — назва в лапках належить до згадки."""
    opens = [t for t in sp if t.text in ("«", "“", "„")]
    straight = sum(t.text == '"' for t in sp) % 2 == 1  # текст нормалізовано до прямих лапок
    if (opens and not any(t.text in ("»", "”") for t in sp if t.i > opens[-1].i)) or straight:
        doc = sp.doc
        close = next((j for j in range(sp.end, min(sp.end + 6, len(doc)))
                      if doc[j].text in ("»", "”", '"')), None)
        if close is not None and all(doc[j].text[:1].isupper() or not doc[j].is_alpha
                                     for j in range(sp.end, close)):
            sp = doc[sp.start:close + 1]
    return sp


class EntityExtractor:
    def __init__(self, min_term_freq: int = 2, min_techname_freq: int = 2, max_terms: int = 25):
        self.min_term_freq = min_term_freq
        self.min_techname_freq = min_techname_freq
        self.max_terms = max_terms
        self.skipped_chunks: list[tuple[str, str]] = []  # (source_id, причина) — BUG-014
        self.alias_links: list[tuple[Mention, Mention]] = []  # явно вказані альтернативні назви

    # ================================================================== нормалізація
    @staticmethod
    def normalize_key(span: Span, lang: str, ner_label: str | None = None) -> str:
        toks = [t for t in span if not t.is_punct]
        if lang == "uk":
            # для флективної мови — леми (Києва/Києві → київ); для латиниці всередині — сам текст
            parts = [uk_lemma(t, ner_label).lower() if re.search(r"[а-яіїєґ]", t.text.lower()) else t.lower_
                     for t in toks]
        else:
            parts = [t.lower_ for t in toks]
        parts = [p for p in parts if p not in ("'s", "'")]
        while len(parts) > 1 and parts[-1].rstrip(".") in ORG_SUFFIXES:
            parts.pop()
        key = " ".join(parts)
        key = re.sub(r"[\"'«»]", "", key)
        return re.sub(r"\s+", " ", key).strip()

    # ================================================================== кандидати
    def extract_mentions(self, texts: list[ProcessedText]) -> list[Mention]:
        mentions: list[Mention] = []
        techname_counts: Counter[str] = Counter()
        tech_candidates: list[Mention] = []
        term_candidates: list[Mention] = []
        taken_by_doc: dict[int, tuple[Doc, ProcessedText, set[int]]] = {}
        self.skipped_chunks = []
        self.alias_links = []
        self._doc_seq: dict[int, int] = {}
        for pt in texts:
            if not pt.docs or pt.language is None:
                continue
            for doc in pt.docs:
                if not _tree_is_valid(doc):
                    # BUG-014: фрагмент із некоректним деревом залежностей пропускається, а не обвалює аналіз
                    self.skipped_chunks.append((pt.source_id, "некоректне дерево залежностей"))
                    continue
                marks = (len(mentions), len(tech_candidates), len(term_candidates))
                try:
                    self._extract_doc(doc, pt, mentions, tech_candidates, techname_counts, term_candidates,
                                      taken_by_doc)
                except Exception as exc:  # noqa: BLE001 — BUG-014: ізоляція помилки одного фрагмента
                    del mentions[marks[0]:], tech_candidates[marks[1]:], term_candidates[marks[2]:]
                    taken_by_doc.pop(id(doc), None)
                    self.skipped_chunks.append((pt.source_id, f"{type(exc).__name__}: {exc}"[:200]))
        return self._finalize(mentions, tech_candidates, techname_counts, term_candidates, taken_by_doc)

    def _extract_doc(self, doc, pt, mentions, tech_candidates, techname_counts, term_candidates, taken_by_doc):
        """Кандидати з одного фрагмента тексту (doc): NER, шаблони, технічні назви, терміни.

        AUD-005: мова визначається для кожного фрагмента окремо (doc.lang_), тож у змішаному тексті
        українські й англійські абзаци обробляються відповідними моделями та словниками.
        """
        lang = doc.lang_ if doc.lang_ in NER_CLASS_MAP else pt.language
        taken: set[int] = set()
        taken_by_doc[id(doc)] = (doc, pt, taken)
        self._doc_seq[id(doc)] = len(self._doc_seq)
        doc_start = len(mentions)
        # 1. NER
        for ent in _merge_hyphenated(doc):
            if ent.label_ not in NER_CLASS_MAP[lang]:
                continue
            sp = _strip_span(_extend_to_closing_quote(ent))
            if sp is None or not _is_valid_surface(sp.text):
                continue
            # RC2: однорідні означення зі спільним іменником («Донецькій, Луганській … областях») — це кілька
            # об'єктів, а не одна назва; без надійного розділення таку згадку не створюємо
            if any(t.text in (",", ";") or (t.dep_ == "cc" and t.i > sp.start and sp.doc[t.i - 1].pos_ == "ADJ")
                   for t in sp[1:-1]) and sp[0].pos_ == "ADJ":
                continue
            for part in _split_at_commas(sp):
                self._add_ner_mention(part, ent, lang, pt, mentions, taken)
        self._extract_doc_rest(doc, pt, lang, mentions, tech_candidates, techname_counts, term_candidates, taken,
                               doc_start)

    def _add_ner_mention(self, sp, ent, lang, pt, mentions, taken) -> None:
        # RC3: номер версії наприкінці назви («Ruby 3.3», «Python 3.12») — ознака програмного продукту, а не частина
        # назви індивіда (моделі lg включають його в сутність PRODUCT)
        while len(sp) > 1 and VERSION_RE.match(sp[-1].text) and sp[-2].is_alpha:
            sp = sp.doc[sp.start:sp.end - 1]
        # RC2: «Амосов Микола Михайлович», «БАРВІНСЬКИЙ Олександр Григорович» — прізвище перед ім'ям та
        # по батькові (енциклопедичний порядок) належить до тієї самої згадки особи
        if (lang == "uk" and ent.label_ == "PER" and len(sp) == 2 and sp.start > 0
                and _PATRONYMIC_RE.search(sp[-1].text)):
            prev = sp.doc[sp.start - 1]
            if (prev.text[:1].isupper() and prev.is_alpha and prev.ent_type == 0 and prev.i not in taken
                    and (prev.is_sent_start or prev.nbor(-1).text in (".", "(", "—") or prev.nbor(-1).is_space)):
                sp = sp.doc[prev.i:sp.end]
        # загальні слова з малої літери («губернія»), помилково позначені NER, не є власними назвами
        if sp.text.islower() and not any(t.pos_ == "PROPN" for t in sp):
            return
        # AUD-007: давньоруські/російські форми в українському тексті («Свѧтославичъ») — варіанти назв, а не індивіди
        if lang == "uk" and _FOREIGN_CYRILLIC_RE.search(sp.text):
            return
        key = self.normalize_key(sp, lang, ent.label_)
        if not key or key in NOISE_ENTITIES:
            return
        mentions.append(Mention(sp.text, key, lang, pt.source_id, KIND_NER, ent.label_, sp))
        taken.update(range(sp.start, sp.end))

    def _extract_doc_rest(self, doc, pt, lang, mentions, tech_candidates, techname_counts, term_candidates,
                          taken, doc_start):
        # 2. гіперонімічні шаблони (додають type_hint до вже знайдених або нові згадки)
        for sp, cls in self._pattern_candidates(doc, lang):
            sp = _strip_span(sp)
            if sp is None or not _is_valid_surface(sp.text):
                continue
            key = self.normalize_key(sp, lang)
            existing = next((m for m in mentions[doc_start:] if m.span.start <= sp.root.i < m.span.end), None)
            if existing:
                existing.type_hint = cls
            elif self._looks_like_name(sp):
                mentions.append(Mention(sp.text, key, lang, pt.source_id, KIND_PATTERN, None, sp, cls))
                taken.update(range(sp.start, sp.end))
        if lang == "uk":
            self._coordinated_adjective_names(doc, pt, mentions, doc_start, taken)
        self.alias_links += _alias_links(mentions[doc_start:], lang)
        # 3. технічні власні назви поза NER
        for tok in doc:
            nxt = doc[tok.i + 1] if tok.i + 1 < len(doc) else None
            # RC3: латинська власна назва з номером версії — назва програмного продукту, навіть без мітки NER
            versioned = (tok.pos_ == "PROPN" and tok.text[:1].isupper() and tok.text.isascii() and tok.text.isalpha()
                         and nxt is not None and bool(VERSION_RE.match(nxt.text)))
            if tok.i in taken or not (_TECHNAME_RE.match(tok.text) or versioned) or tok.text.lower() in NOISE_ENTITIES:
                continue
            sp = doc[tok.i:tok.i + 1]
            m = Mention(tok.text, self.normalize_key(sp, lang), lang, pt.source_id,
                        KIND_TECHNAME, None, sp)
            tech_candidates.append(m)
            techname_counts[m.key] += 1
        # 4. терміни
        for sp, _head_cls in self._term_candidates(doc, lang, taken):
            term_candidates.append(Mention(sp.text, self._term_key(sp, lang), lang,
                                           pt.source_id, KIND_TERM, None, sp))

    def _finalize(self, mentions, tech_candidates, techname_counts, term_candidates, taken_by_doc):
        ner_keys = {m.key for m in mentions}
        accepted_tech = [m for m in tech_candidates
                         if techname_counts[m.key] >= self.min_techname_freq or m.key in ner_keys]
        for m in accepted_tech:  # BUG-012: позиції технічних назв зайняті — повторні згадки їх не дублюють
            taken_by_doc[id(m.span.doc)][2].update(range(m.span.start, m.span.end))
        mentions += accepted_tech
        mentions += self._repeated_mentions(mentions, taken_by_doc)
        ner_keys = {m.key for m in mentions}
        term_counts = Counter(m.key for m in term_candidates)
        top_terms = {k for k, c in term_counts.most_common(self.max_terms) if c >= self.min_term_freq}
        mentions += [m for m in term_candidates if m.key in top_terms and m.key not in ner_keys]
        for m in mentions:
            m.seq = self._doc_seq.get(id(m.span.doc), 0)
        return mentions

    @staticmethod
    def _repeated_mentions(mentions: list[Mention], taken_by_doc: dict) -> list[Mention]:
        """Виявлення повторних згадок: точні входження вже відомих назв, які модель NER пропустила.

        Шаблони — поверхневі форми з великої літери довжиною >= 3 символи; нові згадки не голосують
        за клас (ner_label = None), але використовуються для визначення відношень і підрахунку згадок.
        """
        forms: dict[str, dict[str, str]] = {}
        for m in mentions:
            if m.kind in (KIND_NER, KIND_PATTERN) and len(m.text) >= 3 and any(ch.isupper() for ch in m.text):
                forms.setdefault(m.lang, {}).setdefault(m.text, m.key)
        out: list[Mention] = []
        matchers: dict[str, PhraseMatcher] = {}
        for doc, pt, taken in taken_by_doc.values():
            lang = doc.lang_ if doc.lang_ in forms else pt.language
            if lang not in forms:
                continue
            if lang not in matchers:
                nlp = registry.get(lang)
                pm = PhraseMatcher(nlp.vocab, attr="ORTH")
                for text in forms[lang]:
                    pm.add(text, [nlp.make_doc(text)])
                matchers[lang] = pm
            spans = sorted((doc[s:e] for _, s, e in matchers[lang](doc)), key=lambda sp: (sp.start - sp.end, sp.start))
            for sp in spans:
                if any(i in taken for i in range(sp.start, sp.end)) or sp.text not in forms[lang]:
                    continue
                out.append(Mention(sp.text, forms[lang][sp.text], lang, pt.source_id, KIND_REPEAT, None, sp))
                taken.update(range(sp.start, sp.end))
        return out

    @staticmethod
    def _looks_like_name(sp: Span) -> bool:
        """Нова згадка з шаблону приймається лише якщо це власна назва (а не займенник/загальне слово)."""
        if any(t.pos_ == "PRON" for t in sp):
            return False
        return any(t.pos_ == "PROPN" or t.text[:1].isupper() or _TECHNAME_RE.match(t.text) for t in sp)

    @staticmethod
    def _np(tok: Token) -> Span:
        """Іменна група власної назви навколо токена (compound/flat/amod-ланцюжок)."""
        idx = {tok.i}
        for ch in tok.children:
            if ch.dep_ in ("compound", "flat", "flat:name", "flat:title", "nmod:poss") and ch.i < tok.i + 6:
                idx.update(t.i for t in ch.subtree)
            elif ch.dep_ == "amod" and ch.i < tok.i and ch.pos_ == "PROPN":
                idx.add(ch.i)
        lo, hi = min(idx), max(idx)
        if hi - lo + 1 != len(idx):  # некомпактна група → лише сам токен
            return tok.doc[tok.i:tok.i + 1]
        return tok.doc[lo:hi + 1]

    def _pattern_candidates(self, doc: Doc, lang: str):
        heads = TYPE_HEADS[lang]
        for tok in doc:
            if tok.pos_ not in ("NOUN", "PROPN"):
                continue
            lem = tok.lemma_.lower()
            prev = tok.doc[tok.i - 1] if tok.i > 0 else None
            cls = None
            if prev is not None and prev.head.i == tok.i and prev.dep_ in ("compound", "amod", "npadvmod"):
                cls = heads.get(f"{prev.lower_} {lem}")  # «operating system», «programming language»
            cls = cls or heads.get(lem)
            if cls is None:
                continue
            # «Windows, an operating system» — родове слово є прикладкою до власної назви
            if tok.dep_ == "appos" and tok.head.pos_ in ("PROPN", "X") and tok.head.i < tok.i:
                yield self._np(tok.head), cls
            # «X is a <HEAD>» (en: attr при дієслові be) / «X — це <HEAD>», «X є <HEAD>» (uk: nsubj при іменнику)
            subj = None
            if tok.dep_ == "attr" and tok.head.lemma_ == "be":
                subj = next((c for c in tok.head.children if c.dep_ in ("nsubj", "nsubjpass")), None)
            elif (tok.dep_ == "pobj" and tok.head.lower_ == "of" and tok.head.head.lower_ == "one"
                  and tok.head.head.dep_ == "attr" and tok.head.head.head.lemma_ == "be"):
                # «The Rhine is one of the major rivers», «Java is one of the Greater Sunda Islands»
                subj = next((c for c in tok.head.head.head.children if c.dep_ in ("nsubj", "nsubjpass")), None)
            elif lang == "uk":
                # AUD-002: лише визначальна конструкція з тире або зв'язкою («X — місто», «X є компанією»),
                # а не будь-який підмет при іменнику-типі (у вставках у дужках це давало хибні підказки)
                subj = next((c for c in tok.children if c.dep_ == "nsubj" and c.i < tok.i), None)
                if subj is not None and not any(
                        (c.dep_ == "cop" or (c.dep_ == "punct" and c.text in ("—", "–", "-"))) and subj.i < c.i < tok.i
                        for c in tok.children):
                    subj = None
            if subj is not None and subj.pos_ in ("PROPN", "NOUN", "X"):
                yield self._np(subj), cls
            elif lang == "uk" and tok.dep_ == "ROOT" and doc[tok.sent.start].text in ("—", "–") and                     tok.sent.start > 0 and not any(c.dep_ == "nsubj" for c in tok.children):
                # «Шевченко (1814, … — 1861, …) — український поет»: модель розділила речення на тире після дужок;
                # підмет — назва на початку попереднього речення
                prev = doc[tok.sent.start - 1].sent
                first = doc[prev.start]
                if first.pos_ in ("PROPN", "X") and first.text[:1].isupper():
                    root = first
                    while root.dep_ in ("flat:name", "flat", "flat:title") and root.head.i != root.i:
                        root = root.head
                    yield self._np(root), cls
            # «<HEADs> such as X, Y and Z», «<HEADs> including X», «<HEADs> like X»
            if lang == "en":
                for prep in tok.children:
                    if prep.dep_ == "prep" and (prep.lower_ in ("including", "like") or
                                                (prep.lower_ == "as" and prep.i > 0 and doc[prep.i - 1].lower_ == "such")):
                        for pobj in (c for c in prep.children if c.dep_ == "pobj"):
                            for item in [pobj, *[c for c in pobj.conjuncts]]:
                                yield self._np(item), cls
            # «компанія Google», «місто Київ» (uk: flat:title/appos/nmod власна назва після родового слова)
            for ch in tok.children:
                if ch.dep_ in ("flat:title", "appos") and ch.pos_ in ("PROPN", "X") and ch.i == tok.i + 1:
                    yield self._np(ch), cls
            # «the company Google» / «Google company»
            if lang == "en":
                for ch in tok.children:
                    if ch.dep_ in ("appos",) and ch.pos_ == "PROPN":
                        yield self._np(ch), cls
            # назви в лапках після родового слова: «поема «Енеїда»», «кінострічок «Земля», «Арсенал»», «the film "X"»
            yield from ((sp, cls) for sp in self._quoted_after(tok))
        # RC3: віддалене «<HEADs> …, like X and Y» («a number of libraries that enable coders to write programs …,
        # like TensorFlow and Keras»): прийменник не залежить від родового слова, але стоїть після коми в тому
        # самому реченні; родове слово — найближчий попередній іменник у множині з переліку типів (≤ 20 токенів)
        if lang == "en":
            for prep in doc:
                if prep.dep_ != "prep" or prep.i < 2 or doc[prep.i - 1].text != "," and not (
                        prep.lower_ == "as" and doc[prep.i - 1].lower_ == "such" and doc[prep.i - 2].text == ","):
                    continue
                if not (prep.lower_ in ("like", "including") or
                        (prep.lower_ == "as" and doc[prep.i - 1].lower_ == "such")):
                    continue
                if prep.head.lemma_.lower() in heads:
                    continue  # близький випадок уже оброблено вище
                head_noun = None
                for j in range(prep.i - 1, max(prep.sent.start, prep.i - 21) - 1, -1):
                    t = doc[j]
                    if t.tag_ == "NNS" and (heads.get(t.lemma_.lower()) or
                                            (j > 0 and heads.get(f"{doc[j - 1].lower_} {t.lemma_.lower()}"))):
                        head_noun = t
                        break
                if head_noun is None:
                    continue
                cls = heads.get(f"{doc[head_noun.i - 1].lower_} {head_noun.lemma_.lower()}") if head_noun.i else None
                cls = cls or heads.get(head_noun.lemma_.lower())
                for pobj in (c for c in prep.children if c.dep_ == "pobj"):
                    for item in [pobj, *pobj.conjuncts]:
                        if item.pos_ in ("PROPN", "X") or item.text[:1].isupper():
                            yield self._np(item), cls
        # «с. Моринці», «м. Полтава», «смт Сосниця», «хутір В'юнище» — населений пункт після скорочення
        if lang == "uk":
            for tok in doc:
                low = tok.lower_.rstrip(".")
                if low not in _SETTLEMENT_ABBR or tok.i + 1 >= len(doc):
                    continue
                j = tok.i + 1
                if doc[j].text == "." and low in ("с", "м"):
                    j += 1
                elif low in ("с", "м") and not tok.text.endswith("."):
                    continue
                if j < len(doc) and doc[j].text[:1].isupper() and doc[j].pos_ in ("PROPN", "NOUN", "ADJ", "X"):
                    end = j + 1
                    while end < len(doc) and doc[end].text in ("-",) and end + 1 < len(doc) and                             doc[end + 1].text[:1].isupper():
                        end += 2
                    yield doc[j:end], "Location"

    @staticmethod
    def _quoted_after(tok: Token, max_gap: int = 2, max_items: int = 6):
        """Назви в лапках, що йдуть одразу за родовим словом (можливо, переліком через кому чи «і/та/and»)."""
        doc, i, items = tok.doc, tok.i + 1, 0
        while i < len(doc) and i - tok.i <= max_gap and doc[i].text != '"':
            if doc[i].is_punct or doc[i].is_sent_start:
                return
            i += 1
        while i < len(doc) and doc[i].text == '"' and items < max_items:
            j = i + 1
            while j < len(doc) and doc[j].text != '"' and j - i <= 7:
                j += 1
            if j >= len(doc) or doc[j].text != '"' or j == i + 1 or not doc[i + 1].text[:1].isupper():
                return
            yield doc[i + 1:j]
            items += 1
            i = j + 1
            while i < len(doc) and (doc[i].text in (",", ";") or doc[i].lower_ in ("і", "й", "та", "and", "or", "або")):
                i += 1

    def _term_candidates(self, doc: Doc, lang: str, taken: set[int]):
        heads = TECH_TERM_HEADS[lang] | CONCEPT_TERM_HEADS[lang]
        for tok in doc:
            is_head_pos = tok.pos_ == "NOUN" or (
                tok.pos_ == "VERB" and tok.dep_ in ("compound", "conj", "nmod", "pobj", "dobj", "attr", "nsubj", "appos"))
            if not is_head_pos or tok.i in taken or not (tok.lemma_.lower() in heads or tok.lower_ in heads):
                continue
            idx = {tok.i}
            for ch in tok.children:
                if ch.dep_ in ("amod", "compound", "npadvmod") and ch.i < tok.i and ch.pos_ in ("ADJ", "NOUN")                         and not ch.is_stop:
                    idx.update(t.i for t in ch.subtree if t.pos_ in ("ADJ", "NOUN"))
                if lang == "uk" and ch.dep_ == "nmod" and tok.i < ch.i <= tok.i + 3 and ch.pos_ == "NOUN":
                    idx.update(t.i for t in ch.subtree if t.pos_ in ("ADJ", "NOUN"))
                if lang == "uk" and ch.dep_ == "amod" and ch.i == tok.i + 1 and ch.pos_ == "ADJ":
                    idx.add(ch.i)
            lo, hi = min(idx), max(idx)
            if hi - lo + 1 != len(idx) or not 2 <= len(idx) <= 4 or any(i in taken for i in idx):
                continue
            sp = doc[lo:hi + 1]
            if any(t.is_stop or t.like_num or t.is_punct or (t.text[:1].isupper() and t.i != sp.sent.start)
                   for t in sp):
                continue
            yield sp, None

    @staticmethod
    def _term_key(sp: Span, lang: str) -> str:
        if lang == "uk":
            return " ".join(t.lemma_.lower() for t in sp)
        # англ.: модифікатори як є, головне слово — лема (networks → network), якщо це іменник
        return " ".join(t.lemma_.lower() if t.i == sp.root.i and t.pos_ == "NOUN" else t.lower_ for t in sp)

    # ================================================================== кластеризація
    @staticmethod
    def _resolve_partial_names(mentions: list[Mention]) -> None:
        """AUD-009/AUD-004: часткове ім'я («Tesla», «Van Rossum», «Шевченко», «Guido») → повне ім'я особи,
        лише якщо в ТОМУ САМОМУ джерелі є рівно одна особа з таким прізвищем/іменем (контекстний доказ).
        Однакова назва в іншому джерелі (компанія «Tesla» у статті про Маска) не змінюється."""
        persons: dict[str, set[str]] = defaultdict(set)
        for m in mentions:
            if " " in m.key and (NER_CLASS_MAP[m.lang].get(m.ner_label or "") == "Person" or m.type_hint == "Person"):
                persons[m.source_id].add(m.key)
        # назва організації з юридичною формою («Siemens AG») у тому ж джерелі — не прізвище особи
        org_keys = {(m.source_id, m.key) for m in mentions
                    if len(m.text.split()) > len(m.key.split()) and m.text.split()[-1].lower().rstrip(".") in ORG_SUFFIXES}
        # частоти та класові сигнали ключів у межах джерела — для захисту від «захоплення» частої назви
        # рідкісною помилковою міткою PERSON («Stackless Python» [PERSON] ← 190 згадок «Python»)
        freq: Counter = Counter((m.source_id, m.key) for m in mentions)
        non_person: Counter = Counter()
        person_votes: Counter = Counter()
        for m in mentions:
            cls = NER_CLASS_MAP[m.lang].get(m.ner_label or "") or m.type_hint
            if cls == "Person":
                person_votes[(m.source_id, m.key)] += 1
            elif cls:
                non_person[(m.source_id, m.key)] += 1

        def dominant_other(src: str, short: str, full_key: str) -> bool:
            k = (src, short)
            return (freq[k] >= 10 and freq[k] > 5 * freq[(src, full_key)]
                    and non_person[k] > person_votes[k])

        for m in mentions:
            full = persons.get(m.source_id)
            if not full or m.kind == KIND_TERM or (m.source_id, m.key) in org_keys:
                continue
            words = m.key.split()
            if len(words) > 3:
                continue
            by_suffix = [f for f in full if f.split()[-len(words):] == words and len(f.split()) > len(words)]
            if len(by_suffix) == 1 and dominant_other(m.source_id, m.key, by_suffix[0]):
                continue
            if len(by_suffix) == 1:
                m.key = by_suffix[0]
                # мітка NER короткої форми («Washington» → GPE) суперечить зіставленню з особою того ж джерела;
                # зіставлення саме є доказом класу, тому суперечлива мітка не голосує
                if NER_CLASS_MAP[m.lang].get(m.ner_label or "") not in (None, "Person"):
                    m.ner_label = None
                continue
            if len(words) == 1 and NER_CLASS_MAP[m.lang].get(m.ner_label or "") == "Person" and m.key not in full:
                by_first = [f for f in full if f.split()[0] == words[0]]
                if len(by_first) == 1 and not dominant_other(m.source_id, m.key, by_first[0]):
                    m.key = by_first[0]

    def cluster(self, mentions: list[Mention]) -> list[EntityCluster]:
        self._resolve_partial_names(mentions)
        by_key: dict[str, list[Mention]] = defaultdict(list)
        for m in mentions:
            by_key[m.key].append(m)

        # класові сигнали ключа (для захисту від об'єднання різнотипних сутностей)
        def coarse(ms: list[Mention]) -> str | None:
            c = Counter(NER_CLASS_MAP[m.lang].get(m.ner_label or "", None) or m.type_hint for m in ms)
            c.pop(None, None)
            return c.most_common(1)[0][0] if c else None

        groups: dict[str, list[Mention]] = self._split_homonyms(dict(by_key), coarse)
        coarse_cls = {k: coarse(v) for k, v in groups.items()}

        def merge(src: str, dst: str) -> None:
            groups[dst].extend(groups.pop(src))

        # AUD-003: відмінкові форми, які лематизатор звів до різних лем («Говерла/Говерлу/Говерли»), — за основою
        by_stem: dict[str, list[str]] = defaultdict(list)
        for k, ms in groups.items():
            if any(m.lang == "uk" for m in ms) and all(m.kind != KIND_TERM for m in ms):
                by_stem[uk_morph.stem_key(k)].append(k)
        for keys in by_stem.values():
            if len(keys) < 2 or len({coarse_cls[k] for k in keys} - {None}) > 1:
                continue
            dst = max(keys, key=lambda k: (any(m.lang == "uk" and self._is_nominative(m) for m in groups[k]),
                                           len(groups[k]), k))
            for k in keys:
                if k != dst:
                    merge(k, dst)

        # явні альтернативні назви («IBM», «лат. Leopolis», «відомий як Ярослав Мудрий») — в одну групу
        alias_of: dict[str, str] = {}

        def find(k: str) -> str:
            while k in alias_of:
                k = alias_of[k]
            return k

        for a, b in getattr(self, "alias_links", []):
            ka, kb = find(a.key), find(b.key)
            if ka == kb or ka not in groups or kb not in groups:
                continue
            ca, cb = coarse_cls.get(ka), coarse_cls.get(kb)
            if ca and cb and ca != cb and not (b.text.isupper() and ca in ("Organization", "Location")):
                continue
            merge(kb, ka)
            alias_of[kb] = ka

        # (а) прізвище/однослівна назва → унікальна повна назва того ж типу
        multi = [k for k in groups if " " in k]
        for k in [k for k in list(groups) if " " not in k]:
            if k not in groups:
                continue
            cand = [mk for mk in multi if mk in groups and mk.split()[-1] == k
                    and coarse_cls.get(mk) == "Person" and coarse_cls.get(k) in ("Person", None)]
            if len(cand) == 1:
                merge(k, cand[0])
                continue
            # (б) абревіатура → повна назва організації/події
            orig = groups[k][0].text
            if orig.isupper() and 2 <= len(orig) <= 8:
                cand = [mk for mk in multi if mk in groups and coarse_cls.get(mk) in ("Organization", "Event", "LegalAct")
                        and "".join(w[0] for w in mk.split() if w not in ACRONYM_STOP).upper() == orig.upper()]
                if len(cand) == 1:
                    merge(k, cand[0])
                    continue
            # (в) префікс організації: «Microsoft» ↔ «Microsoft Research» НЕ об'єднуємо (різні сутності)

        clusters: list[EntityCluster] = []
        for i, (key, ms) in enumerate(sorted(groups.items(), key=lambda kv: -len(kv[1]))):
            cl = EntityCluster(id=i, key=key, mentions=ms)
            for m in ms:
                m.cluster_id = i
            cl.label, cl.aliases = self._choose_label(ms)
            clusters.append(cl)
        return clusters

    @staticmethod
    def _software_share(ms: list[Mention]) -> float:
        """Частка згадок, у реченні яких є сильна програмна лексика («programming», «library», «interpreter»)."""
        hits = 0
        for m in ms:
            if m.span is None:  # згадка без тексту (синтетична) — програмного контексту немає
                continue
            words = STRONG_SOFTWARE_CONTEXT.get(m.lang, set())
            if any(t.lemma_.lower() in words or t.lower_ in words for t in m.sent):
                hits += 1
        return hits / len(ms) if ms else 0.0

    @staticmethod
    def _split_homonyms(groups: dict[str, list[Mention]], coarse) -> dict[str, list[Mention]]:
        """AUD-004: однакова назва в різних джерелах із НЕСУМІСНИМИ класами («Washington» — особа в одному джерелі
        і штат в іншому) — різні індивіди.

        Ключ розділяється за джерелами, лише якщо класи джерел неперетинні згідно з TBox (Person/Location тощо);
        Organization/Location не розділяються (держава й уряд, місто й муніципалітет). Джерела без класового сигналу
        приєднуються до найбільшої групи. Омоніми в межах ОДНОГО джерела не розділяються (обмеження: мітки NER для
        окремих згадок занадто шумні)."""
        out: dict[str, list[Mention]] = {}
        for key, ms in groups.items():
            by_src: dict[str, list[Mention]] = defaultdict(list)
            for m in ms:
                by_src[m.source_id].append(m)
            src_cls = {sid: coarse(sms) for sid, sms in by_src.items()}
            classes = sorted({c for c in src_cls.values() if c})
            if len(by_src) < 2 or len(classes) < 2 or not any(
                    disjoint(a, b) for i, a in enumerate(classes) for b in classes[i + 1:]):
                out[key] = ms
                continue
            # RC3: назва в програмному контексті в КОЖНОМУ джерелі — одна програмна сутність, а розбіжні мітки
            # NER (ORG в одному джерелі, PERSON в іншому) — шум: NER не має типу «ПЗ» («Python» на трьох сайтах).
            # Справжні омоніми («Java» — мова й острів) мають джерело без програмного контексту й розділяються.
            if all(EntityExtractor._software_share(sms) >= 0.2 for sms in by_src.values()):
                out[key] = ms
                continue
            parts: dict[str, list[Mention]] = defaultdict(list)
            for sid, sms in by_src.items():
                if src_cls[sid]:
                    parts[src_cls[sid]].extend(sms)
            # сумісні класи (Organization/Location) об'єднуються жадібно, від найбільшої групи
            merged: dict[str, list[Mention]] = {}
            for c in sorted(parts, key=lambda c: -len(parts[c])):
                host = next((h for h in merged if not disjoint(c, h)), None)
                if host is None:
                    merged[c] = list(parts[c])
                else:
                    merged[host].extend(parts[c])
            parts = merged
            main = next(iter(parts))
            for sid, sms in by_src.items():
                if not src_cls[sid]:
                    parts[main].extend(sms)
            for c, pms in parts.items():
                out[key if c == main else f"{key}|{c.lower()}"] = pms
        return out

    @staticmethod
    def _lemma_label(m: Mention) -> str:
        """Називна форма для укр. згадок, що трапились лише в непрямих відмінках.

        BUG-009: лематизуються лише головне слово та узгоджені з ним означення (amod, flat:name);
        залежні слова в родовому відмінку («наук України») лишаються без змін.
        AUD-003: спершу — морфологічне відмінювання з узгодженням роду/числа («Київської області» → «Київська
        область»); спрощена лематизація — лише якщо відмінювання не вдалося.
        """
        root = m.span.root
        if len(m.span) == 1 and m.ner_label in _UK_LOC_LABELS and uk_lemma(root, m.ner_label) != root.lemma_:
            lem = uk_lemma(root, m.ner_label)  # BUG-009: «Києві» → «Київ» (pymorphy3 дає «Кий»)
            return lem[:1].upper() + lem[1:]
        try:
            nom = uk_morph.nominative(m.span)
        except Exception:  # noqa: BLE001 — морфологічний аналізатор не повинен зупиняти аналіз
            nom = None
        if nom:
            return nom
        root = m.span.root
        heads = {root.i} | {t.i for t in m.span if t.head.i == root.i and t.dep_ in ("amod", "flat:name", "flat", "conj")}
        hyphenated = any(t.text in ("-", "–") for t in m.span)
        out = []
        for t in m.span:
            if re.search(r"[а-яіїєґА-ЯІЇЄҐ]", t.text) and (t.i in heads or hyphenated):
                lem = uk_lemma(t, m.ner_label)
                if t.text[:1].isupper():
                    lem = lem[:1].upper() + lem[1:]
            else:
                lem = t.text
            out.append(lem)
        return " ".join(out).replace(" - ", "-").replace(" – ", "-")

    _group_seq = 0

    def _coordinated_adjective_names(self, doc, pt, mentions, doc_start, taken) -> None:
        """RC3: перелік однорідних означень зі спільним іменником з малої літери — кілька назв, а не одна:
        «Львівська, Івано-Франківська і Чернівецька області» → «Львівська область», «Івано-Франківська область»,
        «Чернівецька область»; «ряд зон: Скибова, Кросненська, Дуклянська» → «Скибова зона», … NER розпізнає
        такі означення як окремі урізані назви («Львівська», «Івано») — їх замінюємо відновленими назвами.
        Якщо повну назву побудувати не вдалося, урізані згадки відкидаються."""
        for noun in doc:
            if noun.pos_ != "NOUN" or not noun.text[:1].islower():
                continue
            first = next((c for c in noun.children if c.dep_ in ("amod", "appos") and c.text[:1].isupper()
                          and c.pos_ in ("ADJ", "PROPN") and c.i != noun.i), None)
            if first is None:
                continue
            members = [first] + [c for c in first.conjuncts if c.text[:1].isupper() and c.pos_ in ("ADJ", "PROPN")]
            members = sorted({m.i: m for m in members}.values(), key=lambda t: t.i)
            if any(_ADJ_FORM_RE.search(m.text) is None for m in members):
                continue
            # більшість членів — прикметники (за spaCy або словником pymorphy); «землі: Перемишльщина, Холмщина
            # та Буковина» — іменники-назви, а не означення
            adjectival = [m for m in members if m.pos_ == "ADJ" or uk_morph.analyzer().parse(m.text)[0].tag.POS == "ADJF"]
            if 2 * len(adjectival) <= len(members):
                continue
            # одне означення — лише складене через дефіс («Івано-Франківській області»), яке NER обриває на дефісі
            if len(members) < 2 and not any(c.dep_ == "compound" and c.i < first.i for c in first.children):
                continue
            EntityExtractor._group_seq += 1
            gid = EntityExtractor._group_seq
            hint = TYPE_HEADS["uk"].get(noun.lemma_.lower())
            spans = []
            for a in members:
                lo = min([a.i] + [c.i for c in a.children if c.dep_ == "compound" and c.i < a.i])
                while lo > 0 and doc[lo - 1].text == "-":
                    lo -= 1
                    if lo > 0 and doc[lo - 1].text[:1].isupper():
                        lo -= 1
                # одне означення безпосередньо перед іменником — назва охоплює й іменник (корінь — іменник)
                hi = noun.i + 1 if len(members) == 1 and noun.i == a.i + 1 else a.i + 1
                spans.append(doc[lo:hi])
            # урізані згадки NER на місці означень (і «Чернівецька області» — означення разом з іменником)
            cover = {t.i for sp in spans for t in sp} | {noun.i}
            mentions[doc_start:] = [m for m in mentions[doc_start:]
                                    if not ({t.i for t in m.span} & cover and {t.i for t in m.span} <= cover)]
            for sp in spans:
                adj_part = [t for t in sp if t.i != noun.i]
                name = uk_morph.adjective_with_noun(adj_part, noun)
                if name is None:
                    continue
                words = name.split()
                key = self.normalize_key(sp, "uk") if noun.i in {t.i for t in sp} else \
                    f"{uk_lemma(sp[-1]).lower() if len(sp) == 1 else self.normalize_key(sp, 'uk')} {noun.lemma_.lower()}"
                key = re.sub(r"\s+", " ", key).strip()
                m = Mention(name, key, "uk", pt.source_id, KIND_PATTERN, None, sp, hint or "Location"
                            if hint is None and any(t.ent_type_ in ("LOC", "GPE") for t in sp) else hint)
                m.label_override, m.group = name, gid
                if len(words) >= 2:
                    mentions.append(m)
                    taken.update(range(sp.start, sp.end))

    @staticmethod
    def _is_nominative(m: Mention) -> bool:
        """BUG-009: називний відмінок визначається за головним словом і узгодженими означеннями."""
        root = m.span.root
        core = [root] + [t for t in m.span if t.head.i == root.i and t.dep_ in ("amod", "flat:name", "flat")]
        return "Case=Nom" in str(root.morph) and all(t.morph.get("Case") in ([], ["Nom"]) for t in core)

    @classmethod
    def _choose_label(cls, ms: list[Mention]) -> tuple[str, list[str]]:
        lang = Counter(m.lang for m in ms).most_common(1)[0][0]
        overrides = [m.label_override for m in ms if m.label_override]
        if lang == "uk" and overrides and not any(m.lang == "uk" and cls._is_nominative(m) and not m.label_override
                                                  and len(m.text.split()) >= 2 for m in ms):
            counts = Counter(overrides)
        elif lang == "uk":
            nom = [m.text for m in ms if m.lang == "uk" and cls._is_nominative(m)]
            if not nom:
                nom = [m.text for m in ms if m.lang != "uk" or not m.span.root.morph.get("Case")]
            counts = Counter(nom or [cls._lemma_label(m) for m in ms if m.lang == "uk"])
        else:
            counts = Counter(m.text for m in ms if m.lang == "en") or Counter(m.text for m in ms)
        # пріоритет: найчастіша форма; за рівності — довша (повне ім'я)
        label = max(counts, key=lambda t: (counts[t], len(t.split()), len(t)))
        # AUD-009: часткове ім'я («Van Rossum», «Tesla») не є назвою індивіда, якщо є повна форма, що його містить
        words = label.casefold().split()
        fuller = [t for t in counts if len(t.split()) > len(words) and
                  (t.casefold().split()[-len(words):] == words or t.casefold().split()[:len(words)] == words)]
        if fuller:
            label = max(fuller, key=lambda t: (counts[t], len(t.split())))
        own_key = next((m.key for m in ms if m.text == label), ms[0].key)
        aliases = []
        for m in ms:
            if m.text.lower() == label.lower():
                continue
            if lang == "uk" and m.key == own_key:  # відмінкові форми тієї ж назви не є альтернативними назвами
                continue
            aliases.append(m.text)
        return label, list(dict.fromkeys(aliases))[:10]

    def extract(self, texts: list[ProcessedText]) -> list[EntityCluster]:
        return self.cluster(self.extract_mentions(texts))
