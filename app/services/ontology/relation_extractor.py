"""RelationExtractor — визначення семантичних відношень між індивідами (версія 2.0, AUD-001, AUD-015).

Методи (кожне відношення зберігає метод, речення-підставу, джерело та оцінку достовірності):
  1. ``path`` — шаблон на шляху синтаксичних залежностей між двома згадками одного речення:
     слово-тригер (дієслово/іменник: «founded», «headquartered», «столиця», «член») + сигнатура класів
     (domain → range) + напрям за синтаксичною роллю (підмет/агент, активний/пасивний стан).
  2. ``path+topic`` — те саме, але суб'єкт не названо в реченні: займенник («He», «Він»), іменна анафора
     («the company», «Підприємство») або пропущений підмет українського речення («Розташований у…»,
     «Член братства…»). Суб'єкт — головний індивід джерела (перша згадка-підмет першого речення).
  3. ``address`` — адресна послідовність локацій через кому («Redmond, Washington»; «с. Моринці,
     Звенигородський повіт, Київська губернія»): кожна ланка розташована в наступній.
  4. ``birth`` — місце народження в дужках біографічної довідки («Шевченко (1814, с. Моринці … — 1861, …)»):
     перша локація до тире; місце смерті (після тире) не використовується.

Обмеження, що відсікають типові хибні відношення реальних сторінок (AUD-001):
  * немає відношення лише через прийменник «in/в/у», якщо шлях проходить через дієслово чи перелік —
    прийменник приймається тільки як безпосередній модифікатор назви («Lviv in Ukraine»);
  * шлях не переходить між пунктами переліку назв і між клаузами; заперечення («did not acquire») відкидає збіг;
  * для locatedIn/bornIn об'єкт не може бути залежним словом проміжного іменника («у течії Дніпра» ≠ у Дніпрі),
    крім слів-частин території («на заході України»);
  * суперечливі напрями однієї пари (A locatedIn B і B locatedIn A) розв'язуються на користь більшої достовірності.

Достовірність (AUD-015) — евристична оцінка, НЕ калібрована ймовірність: базова точність методу, виміряна на
наборі розробки (dev), поєднана за правилом noisy-OR для незалежних підтверджень: 1 − Π(1 − pᵢ).
Пари, що лише неодноразово згадуються разом, отримують АСОЦІАТИВНИЙ зв'язок relatedTo (kind = associative),
який явно відрізняється від семантичних відношень і не має семантичного типу.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field

from spacy.tokens import Token

from app.services.nlp.entity_extractor import KIND_TERM, EntityCluster, Mention
from app.models.vocabulary import RELATION_CATALOG
from app.services.nlp.lexicon import TYPE_HEADS

MAX_PATH_INNER = 6
SUBJ_ROLES = {"nsubj", "csubj"}
PASSIVE_SUBJ_ROLES = {"nsubjpass", "nsubj:pass", "nsubj"}
OF_ROLES = {"prep", "poss", "nmod", "nmod:poss", "compound", "pobj", "obl", "case", "flat:title"}
NEGATIONS = {"not", "never", "n't", "не", "ні", "ніколи"}
CLAUSE_DEPS = {"advcl", "ccomp", "parataxis", "csubj", "conj", "xcomp"}
CONJ_WORDS = {"and", "or", "&", "і", "й", "та", "або", "чи"}
IN_PREPS = {"in", "в", "у", "within"}
DASHES = {"—", "–", "-"}
# слова-частини території: «на заході України», «in the north of France» — не розривають locatedIn
GEO_PART_NOUNS = {"north", "south", "east", "west", "part", "centre", "center", "heart", "region", "outskirts",
                  "coast", "shore", "bank", "banks", "coastline", "узбережжя", "берег", "березі", "узбережжі",
                  "захід", "схід", "північ", "південь", "частина", "центр", "серце", "околиця", "межа", "територія",
                  "заході", "сході", "півночі", "півдні", "частині", "центрі", "околиці", "межах", "території"}
# адміністративні одиниці — ознака адресної послідовності («повіт», «county»)
ADMIN_WORDS = {"county", "state", "province", "region", "district", "oblast", "canton", "prefecture", "municipality",
               "voivodeship", "governorate", "republic", "territory", "повіт", "губернія", "область", "район",
               "волость", "край", "воєводство", "громада", "округ", "кантон", "провінція", "штат", "регіон",
               "князівство", "імперія", "республіка", "рсфрр", "срср"}
ADDRESS_ABBREVIATIONS = {"с", "м", "смт", "с.", "м.", "смт.", "village", "of"}
ADMIN_RANK = {**dict.fromkeys(["громада", "волость", "ґміна", "municipality", "commune"], 1),
              **dict.fromkeys(["район", "повіт", "county", "district"], 2),
              **dict.fromkeys(["область", "губернія", "воєводство", "край", "state", "province", "oblast", "canton",
                               "region", "регіон", "кантон", "провінція", "штат"], 3),
              **dict.fromkeys(["імперія", "республіка", "королівство", "держава", "empire", "kingdom", "republic",
                               "federation", "федерація", "рсфрр", "срср", "country"], 4)}


def _admin_rank(name: str) -> int | None:
    words = [w.lower().strip(".,") for w in name.split()]
    ranks = [ADMIN_RANK[w] for w in words if w in ADMIN_RANK]
    return max(ranks) if ranks else None


LEADING_WORDS = {"the", "a", "an", "пат", "прат", "тов", "ат", "пп", "дп", "кп", "зат", "ват"}
PRON_PERSON = {"he", "she", "він", "вона"}
PRON_THING = {"it", "воно"}
POSS_PERSON = {"his", "her", "його", "її"}
POSS_THING = {"its"}
SUBJECT_DEPS = {"nsubj", "nsubjpass", "nsubj:pass"}

# Базова точність методів на наборі розробки (dev, 40 фрагментів; див. Release_2.0.0/NLP_EVALUATION.md).
NAMING_VERBS = {"name", "rename", "call", "dub", "назвати", "перейменувати", "називати", "іменувати"}
LINKING_VERBS = {"be", "become", "remain", "serve", "appoint", "elect", "name", "make", "бути", "стати", "залишатися",
                 "призначити", "обрати", "працювати"}
RIVER_WORDS = {"river", "річка", "берег", "bank"}
LIST_HEADS = {"місто", "село", "селище", "країна", "держава", "область", "регіон", "city", "town", "country", "state",
              "region", "village", "location", "site"}
METHOD_PRIOR = {"path": 0.75, "path+topic": 0.6, "address": 0.8, "birth": 0.85, "genitive": 0.8, "transitive": 0.6,
                "composition": 0.8}
CONFIDENCE_METHOD = ("heuristic: per-method precision measured on the development set, combined by noisy-OR over "
                     "independent supporting sentences; not a calibrated probability")


@dataclass
class RelationRule:
    predicate: str
    domain: set[str]
    range: set[str]
    triggers: dict[str, set[str]]
    agentive: bool = False  # агент дії (підмет в активному стані) є об'єктом відношення (…By)


RULES: list[RelationRule] = [
    RelationRule("bornIn", {"Person"}, {"Location"},
                 {"en": {"bear", "born", "birthplace", "native"},
                  "uk": {"народитися", "народжений", "уродженець", "уродженка", "народження", "народився",
                         "народилася"}}),
    RelationRule("foundedBy", {"Organization", "Location"}, {"Person", "Organization"},
                 {"en": {"found", "co-found", "cofound", "establish", "start", "create", "founder",
                         "co-founder", "cofounder", "creator", "co-founded", "founded"},
                  "uk": {"заснувати", "засновувати", "заснований", "створити", "створений", "засновник",
                         "співзасновник", "започаткувати", "заснування", "утворити", "утворений", "утворене",
                         "утворена", "заснована", "засноване"}}, agentive=True),
    RelationRule("acquiredBy", {"Organization", "Software", "Product"}, {"Organization"},
                 {"en": {"acquire", "buy", "purchase", "acquisition", "takeover", "acquirer"},
                  "uk": {"придбати", "купити", "придбаний", "поглинути", "придбання", "купівля", "приватизувати"}},
                 agentive=True),
    RelationRule("developedBy", {"Software", "Technology", "Product"}, {"Organization", "Person"},
                 {"en": {"develop", "create", "build", "design", "release", "make", "write", "invent",
                         "introduce", "produce", "developer", "creator", "author", "maker", "manufacture",
                         "manufacturer", "inventor", "designer", "publish"},
                  "uk": {"розробити", "розробляти", "розроблений", "створити", "створений", "розробник", "випустити",
                         "виробник", "виробляти", "винайти", "представити", "автор", "творець", "розробка"}},
                 agentive=True),
    RelationRule("worksFor", {"Person"}, {"Organization"},
                 {"en": {"work", "employ", "join", "ceo", "president", "director", "chairman", "chairwoman", "head",
                         "lead", "chief", "executive", "engineer", "scientist", "researcher", "professor", "manager",
                         "officer", "employee", "serve", "cto", "cfo", "coo", "vice", "chair", "hire", "member",
                         "shareholder", "fellow", "academician"},
                  "uk": {"працювати", "очолювати", "директор", "керівник", "президент", "співробітник", "працівник",
                         "професор", "приєднатися", "науковець", "інженер", "голова", "очільник", "дослідник",
                         "гендиректор", "член", "академік", "викладати", "викладач", "ректор"}}),
    RelationRule("partOf", {"Organization", "Software", "Technology", "Event"},
                 {"Organization", "Software", "Technology", "Event"},
                 {"en": {"part", "subsidiary", "division", "member", "unit", "branch", "belong", "component",
                         "module", "affiliate", "brand"},
                  "uk": {"частина", "підрозділ", "дочірній", "входити", "складова", "член", "належати", "філія",
                         "відділення", "складник"}}),
    RelationRule("uses", {"Organization", "Software", "Technology", "Person", "Product"},
                 {"Technology", "Software", "Product"},
                 # RC3: лише дієслова використання; «support», «integrate», «based on», «power» та іменники
                 # («the use of X») давали хибні трійки на реальних сторінках (0 з 18 правильних у RC2)
                 {"en": {"use", "utilize", "utilise", "rely", "adopt", "leverage"},
                  "uk": {"використовувати", "застосовувати", "використаний", "застосований"}}),
    RelationRule("participatedIn", {"Person", "Organization", "Location"}, {"Event"},
                 {"en": {"participate", "attend", "compete", "host", "win", "participant", "speak", "organize",
                         "lead", "command", "fight", "between"},
                  "uk": {"участь", "учасник", "відвідати", "виграти", "перемогти", "провести", "організувати",
                         "командувати", "очолити", "воювати"}}),
    RelationRule("locatedIn", {"Organization", "Event", "Person", "Location"}, {"Location"},
                 {"en": {"headquarter", "headquarters", "headquartered", "base", "locate", "situate", "office", "hq",
                         "campus", "live", "reside", "__in__"},
                  "uk": {"розташований", "розташовуватися", "знаходитися", "штаб-квартира", "базуватися", "офіс",
                         "розміщуватися", "жити", "проживати", "розташоване", "розташована", "розміщений", "__in__"}}),
    # географічна вкладеність: «X is a city in Y», «столиця України», «X — місто на заході України»;
    # «__in__» — прийменник як безпосередній модифікатор назви («Lviv in Ukraine»), а не через дієслово/перелік
    RelationRule("locatedIn", {"Location"}, {"Location"},
                 {"en": {"capital", "city", "town", "village", "region", "province", "part", "lie", "island",
                         "river", "mountain", "lake", "__in__"},
                  "uk": {"столиця", "місто", "село", "регіон", "область", "частина", "центр", "острів", "річка",
                         "гора", "озеро", "__in__"}}),
]


@dataclass
class RelationCandidate:
    subject: EntityCluster
    predicate: str
    object: EntityCluster
    kind: str
    method: str
    evidence: str
    source_id: str
    support: int = 1
    confidence: float | None = None
    methods: list[str] = field(default_factory=list)


@dataclass
class _PairStat:
    count: int = 0
    evidence: str = ""
    source_id: str = ""


@dataclass
class _Subject:
    """Неназваний у реченні суб'єкт (займенник, іменна анафора, пропущений підмет)."""
    cluster: EntityCluster
    anchor: Token
    zero: bool  # True — пропущений підмет (якір — присудок речення)


def _evidence(ma: Mention, mb: Mention | None = None, limit: int = 1000) -> str:
    """BUG-010: речення-підстава; для довгих речень — фрагмент(и) навколо обох згадок (з «…»)."""
    sent = ma.sent
    text, base = sent.text, sent.start_char
    if len(text.strip()) <= limit or mb is None:
        return text.strip()[:limit]

    def window(lo: int, hi: int, size: int) -> str:
        pad = max(0, (size - (hi - lo)) // 2)
        a, b = max(0, lo - pad), min(len(text), hi + pad)
        return ("…" if a > 0 else "") + text[a:b].strip() + ("…" if b < len(text) else "")

    spans = sorted([(ma.span.start_char - base, ma.span.end_char - base),
                    (mb.span.start_char - base, mb.span.end_char - base)])
    lo, hi = spans[0][0], spans[1][1]
    if hi - lo <= limit - 2:
        return window(lo, hi, limit - 2)
    half = (limit - 5) // 2  # згадки далеко одна від одної — два фрагменти
    return window(*spans[0], half) + " " + window(*spans[1], half)


def _anchor(m: Mention) -> Token:
    """Корінь згадки; для однорідних членів — перший член ряду (успадковує синтаксичну позицію)."""
    tok = m.span.root
    seen = 0
    while tok.dep_ == "conj" and tok.head is not tok and seen < 10:
        tok = tok.head
        seen += 1
    return tok


def _path(a: Token, b: Token) -> list[Token] | None:
    anc_a = [a, *a.ancestors]
    anc_b = [b, *b.ancestors]
    idx_b = {t.i: n for n, t in enumerate(anc_b)}
    for n, t in enumerate(anc_a):
        if t.i in idx_b:
            return anc_a[:n] + [t] + list(reversed(anc_b[:idx_b[t.i]]))
    return None


def _role(anchor: Token, trigger: Token) -> str | None:
    """Синтаксична роль згадки щодо тригера: мітка залежності першого токена під тригером."""
    if trigger.head.i == anchor.i and trigger.dep_ in ("acl", "relcl", "appos", "amod"):
        return "modified"
    prev = anchor
    for t in anchor.ancestors:
        if t.i == trigger.i:
            return prev.dep_
        prev = t
    return None


def _is_passive(t: Token) -> bool:
    if any(c.dep_ in ("auxpass", "nsubjpass", "aux:pass", "nsubj:pass", "agent") for c in t.children):
        return True
    if "Voice=Pass" in str(t.morph):
        return True
    if t.tag_ == "VBN" and t.dep_ in ("acl", "advcl", "ROOT"):
        return not any(c.dep_ in ("nsubj", "dobj", "obj") for c in t.children)
    return t.pos_ == "ADJ" and "VerbForm=Part" in str(t.morph)


def _negated(t: Token) -> bool:
    if any(c.dep_ in ("neg", "advmod", "advmod:neg", "part") and c.lower_ in NEGATIONS for c in t.children):
        return True
    return any(c.dep_ == "neg" for c in t.children)


def _shares_subject(t: Token) -> bool:
    """Дієприкметниковий/дієприслівниковий зворот або однорідний присудок без власного підмета."""
    if any(c.dep_ in SUBJECT_DEPS | {"expl"} for c in t.children):
        return False
    if t.dep_ == "conj" and t.head.pos_ in ("VERB", "AUX", "ADJ"):
        return True
    # лише обставинний зворот (advcl) поділяє підмет головного речення; означальний (acl: «a laboratory based
    # in London») стосується свого означуваного слова, а не підмета речення
    if t.dep_ == "advcl" and (t.tag_ in ("VBN", "VBG") or "VerbForm=Part" in str(t.morph)
                                       or "VerbForm=Conv" in str(t.morph)):
        return True
    return False


def _subject_side(x: Token, trig: Token) -> bool:
    """x — підмет/означуване слово для іменника-тригера: «Paris is the capital», «Київ — столиця»,
    «Kyiv, the capital of…», «the city of X»."""
    if any(c.dep_ == "case" for c in x.children) or x.dep_ == "pobj":
        return False  # «на Слобожанщині», «of France» — обставина/додаток, а не підмет
    t0 = trig
    while t0.dep_ == "conj" and t0.head.i != t0.i:
        t0 = t0.head
    if x.head.i == t0.i and x.dep_ in SUBJECT_DEPS | {"appos", "flat:title", "compound"}:
        return True
    if t0.dep_ in ("attr", "acomp") and x.head.i == t0.head.i and x.dep_ in SUBJECT_DEPS:
        return True
    if t0.head.i == x.i and t0.dep_ in ("appos", "acl", "relcl", "attr", "flat:title"):
        return True
    if t0.dep_ == "pobj" and t0.head.lower_ == "of" and t0.head.head.lower_ == "one":  # «one of the islands»
        one = t0.head.head
        return (one.dep_ == "attr" and x.head.i == one.head.i and x.dep_ in SUBJECT_DEPS) or one.head.i == x.i
    return False


def _in_list(tok: Token, spans: list[tuple[int, int]]) -> bool:
    """Токен з'єднує пункти переліку назв (conj між згадками) — шлях між різними твердженнями."""
    def inside(i: int) -> bool:
        return any(s <= i < e for s, e in spans)
    return tok.dep_ == "conj" and (inside(tok.i) or inside(tok.head.i))


class RelationExtractor:
    def __init__(self, min_cooccurrence: int = 2, max_assoc_per_entity: int = 5, include_associative: bool = True,
                 use_topic: bool = True):
        self.min_cooccurrence = min_cooccurrence
        self.max_assoc_per_entity = max_assoc_per_entity
        self.include_associative = include_associative
        self.use_topic = use_topic

    # ================================================================ тригери та напрям
    @staticmethod
    def _tokens(inner: list[Token], span_idx: set[int], anchors: tuple[Token, ...]) -> list[tuple[str, Token]]:
        toks: list[tuple[str, Token]] = []
        for t in inner:
            toks.append((t.lemma_.lower(), t))
            toks.append((t.lower_, t))
            for ch in t.children:  # частки та прийменники дієслова, складові іменника («co-founder»)
                if ch.dep_ in ("prt", "compound", "compound:prt", "fixed") and ch.i not in span_idx:
                    toks.append((ch.lemma_.lower(), t))
        return toks

    @staticmethod
    def _path_ok(path: list[Token], inner: list[Token], spans: list[tuple[int, int]], zero: bool = False) -> bool:
        if len(inner) > MAX_PATH_INNER:
            return False
        # однорідні присудки («столиця та найбільше місто України», «член X, член Y») допускаються лише тоді,
        # коли кінець шляху з боку головного члена — підмет (спільний для обох присудків), а не додаток
        for n, t in enumerate(path):
            if t.dep_ == "conj" and n > 0 and path[n - 1].i == t.head.i:
                head_side = path[:n]
                if not zero and head_side[0].dep_ not in SUBJECT_DEPS:
                    return False
            if t.dep_ == "conj" and n + 1 < len(path) and path[n + 1].i == t.head.i:
                head_side = path[n + 1:]
                if head_side[-1].dep_ not in SUBJECT_DEPS:
                    return False
        # BUG-001/003: шлях у межах однієї клаузи — не більше одного дієслова і без переходу між клаузами.
        # Не є окремою клаузою: дієприкметниковий зворот без власного підмета («Born in Salzburg, Mozart…»,
        # «Founded in 1976 by…, the company…») та однорідний присудок зі спільним підметом («founded and authorized»).
        on_path = {t.i for t in path}
        if sum(1 for t in inner if t.pos_ == "VERB" and not _shares_subject(t)) > 1:
            return False
        for t in path:
            if t.pos_ in ("VERB", "AUX") and t.dep_ in CLAUSE_DEPS and t.head.i in on_path and t.head.i != t.i \
                    and not _shares_subject(t):
                return False
            # BUG-013: перехід між пунктами переліку назв — різні твердження; однорідні присудки
            # («столиця та найбільше місто України») не є переліком назв і допускаються
            if t.head.i in on_path and t.head.i != t.i and _in_list(t, spans):
                return False
        return True

    @staticmethod
    def _args_ok(pred: str, path: list[Token], trig: Token, args: tuple[Token, ...], span_idx: set[int]) -> bool:
        """AUD-001: аргументи — безпосередні залежні тригера (можливо, через прийменник), а не залежні слова
        проміжного іменника («у середній течії Дніпра», «унаслідок приєднання Галицького князівства»).
        Для дієслівних тригерів агентивних відношень обставина місця («у Києві») не є ні агентом, ні пацієнсом."""
        idx = {t.i: n for n, t in enumerate(path)}
        if trig.i not in idx:
            return True
        k_t = idx[trig.i]
        for arg in args:
            if arg.i not in idx:
                continue
            k_o = idx[arg.i]
            seg = path[min(k_t, k_o) + 1:max(k_t, k_o)]
            for t in seg:
                if t.i in span_idx or t.pos_ != "NOUN":
                    continue
                # родове слово-прикладка позначає сам аргумент: «a framework developed by Google»,
                # «Компанія SoftServe розташована…», «the company was incorporated by…»
                if t.lemma_.lower() in TYPE_HEADS.get(t.doc.lang_, {}) or t.lower_ in TYPE_HEADS.get(t.doc.lang_, {}):
                    continue
                # описове слово при аргументі: «his childhood friend Paul Allen», «the Mahalangur Himal sub-range»
                if any(x.head.i == t.i and x.dep_ in ("appos", "compound", "flat", "flat:title", "flat:name")
                       for x in args):
                    continue
                if pred in ("locatedIn", "bornIn") and (t.lower_ in GEO_PART_NOUNS or t.lemma_.lower() in GEO_PART_NOUNS):
                    continue
                return False
            if pred in ("foundedBy", "acquiredBy", "developedBy", "worksFor", "partOf") and trig.pos_ in ("VERB", "ADJ"):
                cases = {c.lower_ for c in arg.children if c.dep_ == "case"}
                prep = arg.head.lower_ if arg.dep_ == "pobj" else ""
                if cases & {"у", "в", "на"} or prep in {"in", "at", "on"}:
                    return False
        return True

    @staticmethod
    def _noun_trigger_direct(rule: RelationRule, trig: Token, inner: list[Token]) -> bool:
        """Географічна вкладеність через іменник («X — місто в Y», «столиця Y»): між згадками лише сам тригер,
        прийменники та слова-частини території («на заході»)."""
        if rule.predicate != "locatedIn" or rule.domain != {"Location"} or trig.pos_ not in ("NOUN", "PROPN"):
            return True
        trig_words = set().union(*rule.triggers.values())
        return all(t.i == trig.i or t.pos_ in ("ADP", "PUNCT", "ADJ", "DET", "AUX", "NUM", "CCONJ")
                   or t.lemma_.lower() in trig_words or t.lower_ in {"one"} | GEO_PART_NOUNS
                   or t.lemma_.lower() in GEO_PART_NOUNS for t in inner)

    def _decide(self, rule: RelationRule, lem: str, trig: Token, a: Token, b: Token, ca: EntityCluster,
                cb: EntityCluster, a_virtual: bool) -> tuple[EntityCluster, EntityCluster] | None:
        cls_a, cls_b = ca.class_name, cb.class_name
        fits_ab = cls_a in rule.domain and cls_b in rule.range
        fits_ba = cls_b in rule.domain and cls_a in rule.range
        if not (fits_ab or fits_ba):
            return None
        dom_is_a = self._domain_is_first(a, b, trig, rule, lem, a_virtual)
        if fits_ab and not fits_ba:
            # напрям за сигнатурою класів не повинен суперечити синтаксису (Академія заснована у Києві ≠ Київ foundedBy)
            return (ca, cb) if dom_is_a is not False or lem == "__in__" else None
        if fits_ba and not fits_ab:
            return (cb, ca) if dom_is_a is not True or lem == "__in__" else None
        if dom_is_a is None:
            return None
        return (ca, cb) if dom_is_a else (cb, ca)

    @staticmethod
    def _domain_is_first(a: Token, b: Token, trigger: Token, rule: RelationRule, lem: str,
                         a_virtual: bool = False) -> bool | None:
        if lem == "__in__":
            return True  # «Lviv in Ukraine»: модифікована назва — вкладена
        if a_virtual:
            # неназваний суб'єкт є підметом речення (носієм ознаки-іменника «член X», «засновник X»)
            if trigger.pos_ in ("NOUN", "PROPN"):
                return not rule.agentive
            if _is_passive(trigger):
                return True
            return not rule.agentive
        ra, rb = _role(a, trigger), _role(b, trigger)
        if trigger.pos_ in ("NOUN", "PROPN") and rule.agentive and trigger.dep_ in ("dobj", "obj"):
            # RC2: «Nestlé Health Science has made several acquisitions: CM&D Pharma» — підмет дієслова при
            # іменнику-дії є агентом (range агентивного відношення)
            agent = next((c for c in trigger.head.children if c.dep_ in SUBJ_ROLES), None)
            if agent is not None and (a.i == agent.i) != (b.i == agent.i):
                return b.i == agent.i
        if trigger.pos_ in ("NOUN", "PROPN"):
            # іменний тригер: «Paris is the capital of France», «Nadella is the CEO of Microsoft»:
            # підмет (носій ознаки) — domain для звичайних правил, range для агентивних («founder of X»)
            sa, sb = _subject_side(a, trigger), _subject_side(b, trigger)
            if sa != sb:
                return (not sa) if rule.agentive else sa
            # «founder of X», «CEO of X», «столиця України»
            a_of, b_of = ra in OF_ROLES, rb in OF_ROLES
            if a_of == b_of:
                return None
            return a_of if rule.agentive else not a_of
        passive = _is_passive(trigger)
        if passive:
            a_subj, b_subj = ra in PASSIVE_SUBJ_ROLES | {"modified"}, rb in PASSIVE_SUBJ_ROLES | {"modified"}
        else:
            a_subj = ra in SUBJ_ROLES or (ra == "modified" and trigger.dep_ == "relcl")
            b_subj = rb in SUBJ_ROLES or (rb == "modified" and trigger.dep_ == "relcl")
        if a_subj == b_subj:
            return None
        if passive:
            return a_subj  # пасив: підмет — пацієнс → domain для обох типів правил
        return (not a_subj) if rule.agentive else a_subj

    def _apply_rules(self, lang, tokens, path, span_idx, a, b, ca, cb, a_virtual):
        for rule in RULES:
            trig = next(((lem, tok) for lem, tok in tokens if lem in rule.triggers.get(lang, ())), None)
            if trig is None:
                continue
            lem, ttok = trig
            if _negated(ttok) or any(_negated(t) for t in ttok.ancestors if t.pos_ in ("VERB", "AUX")
                                     and t.i in {p.i for p in path}):
                return None
            pair = self._decide(rule, lem, ttok, a, b, ca, cb, a_virtual)
            if pair is None:
                continue
            if not self._args_ok(rule.predicate, path, ttok, (a, b), span_idx):
                continue
            if lem != "__in__" and not self._noun_trigger_direct(rule, ttok, [t for t in path if t.i not in span_idx
                                                                             and t.i not in (a.i, b.i)]):
                continue
            if lem != "__in__" and rule.domain == {"Location"} and ttok.pos_ in ("NOUN", "PROPN"):
                sub_tok, obj_tok = (a, b) if pair[0] is ca else (b, a)
                # «Paris is the capital of France»: вкладена локація — підмет/означуване слово тригера
                if not a_virtual and not _subject_side(sub_tok, ttok):
                    continue
                # «річка Європи», «місто в Польщі», «on Java» — але не «(після Волги)», «з населенням»
                cases = {c.lower_ for c in obj_tok.children if c.dep_ == "case"}
                prep = obj_tok.head.lower_ if obj_tok.dep_ == "pobj" else ""
                if not cases <= IN_PREPS | {"на"} or (prep and prep not in IN_PREPS | {"of", "on", "at"}):
                    continue
            sub_tok, obj_tok = (a, b) if pair[0] is ca else (b, a)
            if not self._rc2_guards(rule, lem, ttok, path, span_idx, sub_tok, obj_tok, a_virtual):
                continue
            if not self._rc3_guards(rule, lem, ttok, path, span_idx, sub_tok, obj_tok, a_virtual):
                continue
            pred = rule.predicate
            if pred == "partOf" and pair[0].class_name == "Location" and pair[1].class_name == "Location":
                pred = "locatedIn"
            # «у Чернівцях проведено фестиваль», «the city hosted the Olympics»: місце проведення — це
            # розташування події, а не участь локації в ній
            if (pred == "participatedIn" and pair[0].class_name == "Location"
                    and lem in {"host", "провести", "проводити", "between"}):
                if lem == "between":
                    continue
                return pair[1], "locatedIn", pair[0], lem
            return pair[0], pred, pair[1], lem
        return None

    @staticmethod
    def _rc2_guards(rule, lem, trig, path, span_idx, sub_tok, obj_tok, a_virtual) -> bool:
        """Загальні синтаксичні обмеження (RC2), знайдені під час аналізу помилок на наборах розробки."""
        inner = [t for t in path if t.i not in span_idx]
        # 1. «the largest company in Europe»: «in» при найвищому ступені означає межі порівняння, а не місце
        if lem == "__in__":
            for t in inner:
                if t.lower_ in IN_PREPS and any(c.tag_ in ("JJS", "RBS") or "Degree=Sup" in str(c.morph)
                                                for c in t.head.children):
                    return False
        # 2. присвійний означник не є підметом дієслова: «Indonesia's capital city, Jakarta, is located on Java»
        if trig.pos_ in ("VERB", "AUX", "ADJ") and sub_tok.dep_ in ("poss", "nmod:poss"):
            return False
        # 3. «named Harvard College», «назване …»: назва, а не учасник відношення
        for x in (sub_tok, obj_tok):
            h = x.head
            if x.dep_ in ("oprd", "xcomp", "dobj", "obj", "attr") and h.lemma_.lower() in NAMING_VERBS:
                return False
        # 4. однорідний перелік іменників-тригерів («член X, член Y»): аргументи належать різним членам
        trig_words = set().union(*rule.triggers.values())
        noun_trigs = [t for t in inner if t.pos_ == "NOUN" and t.lemma_.lower() in trig_words]
        if len(noun_trigs) >= 2 and any(t.dep_ == "conj" for t in noun_trigs):
            return False
        # 5. іменний тригер з окремим (неназваним) носієм ознаки: «A member of X, he led the armies through Y»
        if not a_virtual and trig.pos_ == "NOUN" and lem != "__in__":
            if any(t.pos_ == "VERB" and t.i != trig.i and t.lemma_.lower() not in LINKING_VERBS for t in inner):
                return False
        # 6. місто «на березі річки Сян»: річка не є вмістилищем населеного пункту
        if rule.predicate == "locatedIn" and (obj_tok.head.lemma_.lower() in RIVER_WORDS
                                              or any(c.lemma_.lower() in RIVER_WORDS for c in obj_tok.children)):
            return False
        return True


    @staticmethod
    def _rc3_guards(rule, lem, trig, path, span_idx, sub_tok, obj_tok, a_virtual) -> bool:
        """Точкові обмеження RC3 за підтвердженими помилками AUD-001 на сторінках перевірки Serper."""
        if not a_virtual:
            # пункти списку / рядки, які spaCy об'єднав в одне «речення» («- Вододільно-Верховинські Карпати —
            # Львівська, … області\n- Стрийсько-Сянська Верховина»): відношення не перетинає межу рядка
            lo, hi = sorted((sub_tok.i, obj_tok.i))
            if any("\n" in t.text or "\n" in t.whitespace_ for t in sub_tok.doc[lo:hi]):
                return False
        if rule.predicate == "uses":
            # «uses» — лише дієслівна конструкція з чіткими ролями: «X uses Y», «X relies on Y» (активний стан:
            # підмет — користувач, прямий додаток / «on» — засіб) або «Y is used by X» (пасив з агентом).
            # Відкидаються «used for/from/in» (призначення, а не користувач), іменник «use of», підрядні речення
            # з іншим підметом («…as opposed to languages which use semicolons»)
            if trig.pos_ not in ("VERB", "AUX") and not (trig.pos_ == "ADJ" and "VerbForm=Part" in str(trig.morph)):
                return False
            ro = _role(obj_tok, trig)
            rs = None if a_virtual else _role(sub_tok, trig)
            if _is_passive(trig):
                obj_ok = ro in ("nsubjpass", "nsubj:pass", "nsubj") or (ro == "modified" and trig.dep_ == "acl")
                agent = next((c for c in trig.children if c.dep_ in ("agent", "obl:agent", "obl")
                              and (c.lower_ == "by" or any(x.lower_ == "by" for x in c.children)
                                   or "Case=Ins" in str(c.morph))), None)
                subj_ok = a_virtual or (agent is not None and (sub_tok.i == agent.i or agent in sub_tok.ancestors))
                return obj_ok and subj_ok
            if ro in ("dobj", "obj"):
                pass
            elif ro == "prep" and trig.lemma_.lower() == "rely":
                prep = next((t for t in obj_tok.ancestors if t.head.i == trig.i), None)
                if prep is None or prep.lower_ != "on":
                    return False
            else:
                return False
            return a_virtual or rs in SUBJ_ROLES or (rs == "modified" and trig.dep_ == "relcl")
        if rule.predicate in ("developedBy", "foundedBy", "uses") and not a_virtual and \
                (sub_tok.dep_ == "compound" or (sub_tok.dep_ == "nmod" and sub_tok.doc.lang_ == "en")) and \
                sub_tok.head.pos_ == "NOUN" and sub_tok.head.i not in span_idx:
            # «a Python 2 interpreter, which was released by Nokia» — назва лише означує інший об'єкт
            return False
        if rule.predicate == "locatedIn":
            inner = [t for t in path if t.i not in span_idx and t.i not in (sub_tok.i, obj_tok.i)]
            # «Ізяслав дістав престол у Києві, Святослав — Чернігівщину, …»: шлях через сурядні речення
            # (conj між дієсловами, parataxis) з'єднує різні твердження
            if any(t.dep_ in ("conj", "parataxis") and t.pos_ in ("VERB", "AUX", "NOUN", "PROPN")
                   and t.head.pos_ in ("VERB", "AUX") for t in inner):
                return False
            # «споруджено собор у місті Києві», «вулиця у містах Бориспіль та Ірпінь»: іменник-тригер із
            # прийменником позначає місце, тож названа при ньому локація — об'єкт, а не підмет
            if trig.pos_ == "NOUN" and lem != "__in__" and any(c.dep_ == "case" and c.lower_ in IN_PREPS | {"на"}
                                                               for c in trig.children):
                if sub_tok.head.i == trig.i and sub_tok.dep_ in ("flat:title", "appos", "flat", "nmod", "conj"):
                    return False
            # перейменування «місто Юріїв (нині — Тарту)», «Gyurgiv (now Bila Tserkva)» — інша назва, не вкладеність
            lo, hi = sorted((sub_tok.i, obj_tok.i))
            between = {t.lower_ for t in sub_tok.doc[lo:hi]}
            if between & {"нині", "тепер", "now", "today", "formerly", "колишній", "колишня", "сучасний", "сучасна",
                          "renamed", "перейменований", "перейменовано"}:
                return False
        if rule.predicate == "partOf":
            # «a component in the Python visualization landscape»: назва-означення іншого (не родового)
            # іменника позначає не ціле, а ознаку цього іменника
            h = obj_tok.head
            if (obj_tok.dep_ == "compound" and h.pos_ == "NOUN" and h.i not in span_idx
                    and h.lemma_.lower() not in TYPE_HEADS.get(h.doc.lang_, {})):
                return False
        return True

    # ================================================================ метод 1: шлях залежностей
    def _match(self, ma: Mention, mb: Mention, ca: EntityCluster, cb: EntityCluster, spans):
        """Повертає (subject_cluster, predicate, object_cluster, trigger) або None."""
        if ma.group is not None and ma.group == mb.group:
            return None  # RC3: члени одного переліку означень («Львівська, … області») не пов'язуються між собою
        lang = ma.lang
        for m in (ma, mb):
            # термін-модифікатор («machine learning framework») не є аргументом відношення
            r = m.span.root
            if m.kind == KIND_TERM and r.dep_ in ("compound", "npadvmod", "amod", "nmod") and \
                    not (m.span.start <= r.head.i < m.span.end):
                return None
        a, b = _anchor(ma), _anchor(mb)
        if a.i == b.i:
            return None
        path = _path(a, b)
        if path is None:
            return None
        span_idx = set(range(ma.span.start, ma.span.end)) | set(range(mb.span.start, mb.span.end))
        inner = [t for t in path[1:-1] if t.i not in span_idx]
        if not self._path_ok(path, inner, spans):
            return None
        tokens = self._tokens(inner, span_idx, (a, b))
        # прийменник «in/в/у» — лише безпосередній модифікатор назви: X → prep → Y (en) / Y(case) → X (uk);
        # не через межу дужок («Mount Everest (known in Nepali …, in Sherpa …)»)
        lo, hi = min(a.i, b.i), max(a.i, b.i)
        between = [t.text for t in a.doc[lo:hi]]
        paren_cross = between.count("(") != between.count(")")
        for x, y in (((a, b), (b, a)) if not paren_cross else ()):
            if y.head.i == x.i and any(c.dep_ == "case" and c.lower_ in IN_PREPS for c in y.children):
                tokens.append(("__in__", x))
            if y.dep_ == "pobj" and y.head.lower_ in IN_PREPS and y.head.head.i == x.i and len(inner) == 1:
                tokens.append(("__in__", x))
            # «Harvard University is a … university in Cambridge»: родове слово-опис + прийменник
            if y.dep_ == "pobj" and y.head.lower_ in IN_PREPS:
                desc = y.head.head
                if desc.pos_ == "NOUN" and desc.lemma_.lower() in TYPE_HEADS.get(lang, {}) and \
                        ((desc.dep_ in ("attr", "appos") and (desc.head.i == x.i or
                                                             (x.dep_ in SUBJECT_DEPS and x.head.i == desc.head.i)))):
                    tokens.append(("__in__", x))
            if lang == "uk" and y.head.i != x.i and any(c.dep_ == "case" and c.lower_ in IN_PREPS for c in y.children):
                desc = y.head
                if desc.pos_ == "NOUN" and desc.lemma_.lower() in TYPE_HEADS.get(lang, {}) and \
                        any(c.i == x.i and c.dep_ in SUBJECT_DEPS for c in desc.children):
                    tokens.append(("__in__", x))  # «Компанія X — підприємство у Львові»
        return self._apply_rules(lang, tokens, path, span_idx, a, b, ca, cb, False)

    def _match_virtual(self, subj: _Subject, mb: Mention, cb: EntityCluster, spans):
        """Відношення з неназваним суб'єктом (займенник / анафора / пропущений підмет)."""
        b = _anchor(mb)
        a = subj.anchor
        if a.i == b.i or mb.span.start <= a.i < mb.span.end:
            return None
        path = _path(a, b)
        if path is None:
            return None
        span_idx = set(range(mb.span.start, mb.span.end))
        inner = [t for t in (path[:-1] if subj.zero else path[1:-1]) if t.i not in span_idx]
        if not self._path_ok(path, inner, spans, zero=subj.zero):
            return None
        tokens = self._tokens(inner, span_idx, (b,))
        return self._apply_rules(mb.lang, tokens, path, span_idx, a, b, subj.cluster, cb, True)

    # ================================================================ неназвані суб'єкти
    @staticmethod
    def _topics(clusters: list[EntityCluster]) -> dict[str, EntityCluster]:
        """Головний індивід кожного джерела: згадка-підмет (або перша згадка) першого речення джерела."""
        best: dict[str, tuple[tuple, EntityCluster]] = {}
        for c in clusters:
            if c.class_name is None:
                continue
            for m in c.mentions:
                if m.kind == KIND_TERM:
                    continue
                sent = m.sent
                if sent.start != next(iter(m.span.doc.sents)).start:
                    continue
                # на початку речення можуть стояти лапки, артикль чи організаційно-правова форма («ПАТ "Мотор Січ"»)
                lead = [t for t in m.span.doc[sent.start:m.span.start]
                        if not (t.is_punct or t.lower_ in LEADING_WORDS)]
                is_subj = not lead or m.span.root.dep_ in SUBJECT_DEPS
                if not is_subj:
                    continue
                key = (m.seq, m.span.start)
                if m.source_id not in best or key < best[m.source_id][0]:
                    best[m.source_id] = (key, c)
        # тема — лише з першого фрагмента джерела
        first_seq: dict[str, int] = {}
        for c in clusters:
            for m in c.mentions:
                first_seq[m.source_id] = min(first_seq.get(m.source_id, m.seq), m.seq)
        return {sid: c for sid, (key, c) in best.items() if key[0] == first_seq.get(sid)}

    def _virtual_subjects(self, sent, ments: dict[int, Mention], topic: EntityCluster | None,
                          last_person: EntityCluster | None,
                          classes: dict[int, str | None] | None = None) -> list[_Subject]:
        out: list[_Subject] = []
        covered = {i for m in ments.values() for i in range(m.span.start, m.span.end)}
        mention_ids = set(ments)
        for tok in sent:
            if tok.i in covered:
                continue
            low = tok.lower_
            if tok.dep_ in SUBJECT_DEPS | {"poss", "nmod:poss", "det"} and tok.pos_ in ("PRON", "DET"):
                if low in PRON_PERSON | POSS_PERSON:
                    ref = topic if topic is not None and topic.class_name == "Person" else last_person
                elif low in PRON_THING | POSS_THING:
                    ref = topic if topic is not None and topic.class_name != "Person" else None
                else:
                    ref = None
                # RC3: названий раніше в тому самому реченні відповідний антецедент («Toyota, its subsidiary
                # Hino», «Toyota said that it will buy…») — займенник стосується його, а не головного індивіда джерела
                person_pron = low in PRON_PERSON | POSS_PERSON
                def _salient(m) -> bool:
                    # антецедент — підмет речення («Toyota said that it…») або назва, до якої прикладка з цим
                    # займенником («Toyota, its subsidiary Hino»); додаток у прийменниковій групі ним не є
                    r = m.span.root
                    return r.dep_ in SUBJECT_DEPS or r.dep_ == "ROOT" or (
                        tok.head.dep_ == "appos" and m.span.start <= tok.head.head.i < m.span.end)
                antecedent = classes is not None and any(
                    m.span.end <= tok.i and cid != getattr(ref, "id", None) and _salient(m)
                    and ((classes.get(cid) == "Person") == person_pron) and classes.get(cid) is not None
                    and (person_pron or classes.get(cid) in ("Organization", "Software", "Product"))
                    for cid, m in ments.items())
                if ref is not None and ref.id not in mention_ids and not antecedent:
                    out.append(_Subject(ref, tok, False))
            elif tok.dep_ in SUBJECT_DEPS and tok.pos_ == "NOUN" and topic is not None and topic.id not in mention_ids:
                # іменна анафора: «the company», «Підприємство», «the university»
                cls = TYPE_HEADS.get(sent.doc.lang_, {}).get(tok.lemma_.lower())
                det = any(c.lower_ in ("the", "this") for c in tok.children) or sent.doc.lang_ == "uk"
                if cls and det and cls == topic.class_name and tok.i - sent.start <= 3:
                    out.append(_Subject(topic, tok, False))
        if topic is not None and topic.id not in mention_ids and not out and sent.start > 0:
            root = sent.root
            has_subj = any(c.dep_ in SUBJECT_DEPS for c in root.children)
            if not has_subj and sent.doc.lang_ == "uk" and root.pos_ in ("VERB", "ADJ", "NOUN"):
                out.append(_Subject(topic, root, True))
        return out

    # ================================================================ методи 3–4: адреси та біографічні дужки
    @staticmethod
    def _address_chains(items: list[tuple[int, Mention]], by_id: dict[int, EntityCluster]):
        def self_is_list(ch) -> bool:
            first = ch[0][1].span.root
            last_end = ch[-1][1].span.end
            # корінь сурядного ряду: перша ланка або її голова, якщо сама ланка — conj
            top = first
            while top.dep_ == "conj" and top.head.i != top.i:
                top = top.head
            sub = list(top.subtree)
            members = [t for t in sub if t.dep_ == "conj" and t.i >= last_end and t.pos_ == "PROPN"]
            # сполучник (cc) у spaCy en кріпиться до попереднього члена ряду, в uk — до наступного
            return any(any(c.dep_ == "cc" and c.i < t.i for c in sub) for t in members)

        """Послідовності локацій через кому: «Detroit, Michigan, United States»."""
        locs = [(cid, m) for cid, m in items if by_id[cid].class_name == "Location"]
        chains, cur = [], []
        for cid, m in locs:
            if cur:
                prev = cur[-1][1]
                doc = m.span.doc
                gap = doc[prev.span.end:m.span.start]
                gap_words = [t.lower_ for t in gap if t.text not in (",", ".")]
                ok = (prev.span.end < m.span.start and [t.text for t in gap if t.text == ","] == [","]
                      and all(w in ADDRESS_ABBREVIATIONS for w in gap_words) and len(gap) <= 3
                      and not (prev.group is not None and prev.group == m.group))  # RC3: один перелік означень
                if ok:
                    cur.append((cid, m))
                    continue
                if len(cur) > 1:
                    chains.append(cur)
            cur = [(cid, m)]
        if len(cur) > 1:
            chains.append(cur)
        good = []
        for ch in chains:
            first, last = ch[0][1], ch[-1][1]
            doc = first.span.doc
            after = doc[last.span.end] if last.span.end < len(doc) else None
            # перелік «A, B і C» (сполучник після останньої ланки або перед нею) — не адреса;
            # RC3: також «A, B, and C» (кома перед сполучником)
            after2 = doc[last.span.end + 1] if last.span.end + 1 < len(doc) else None
            after3 = doc[last.span.end + 2] if last.span.end + 2 < len(doc) else None
            if after is not None and (after.lower_ in CONJ_WORDS or
                                      (after.text == "," and after2 is not None and after2.lower_ in CONJ_WORDS
                                       and after3 is not None and after3.text[:1].isupper())):
                continue
            # RC3: укр. перелік у тому самому непрямому відмінку («біля Борислава, Тустановичів, Мразниці») —
            # однорідні додатки, а не адреса (в адресі ланки після першої стоять у називному: «у Львові, Україна»)
            if len(ch) >= 3 and all(m.lang == "uk" for _, m in ch):
                cases = {tuple(m.span.root.morph.get("Case")) for _, m in ch}
                if len(cases) == 1 and cases != {("Nom",)} and cases != {()}:
                    continue
            before = doc[first.span.start - 1] if first.span.start > 0 else None
            before2 = doc[first.span.start - 2] if first.span.start > 1 else None
            words = {w.lower() for _, m in ch[1:] for w in m.text.split()}
            context_ok = (before is not None and (before.lower_ in IN_PREPS | {"at", "near", "біля", "поблизу"}
                                                  or before.text in ("(", ",") or before.like_num
                                                  or (before.lower_ in ("с.", "м.", "с", "м") and before2 is not None)))
            if not (context_ok or words & ADMIN_WORDS):
                continue
            if len({cid for cid, _ in ch}) < len(ch):
                continue
            # RC2: перелік після родового слова в множині («у містах Дніпро, Біла Церква, …», «in the cities of …»)
            prev_toks = [t for t in doc[max(0, first.span.start - 3):first.span.start] if t.is_alpha]
            if any(("Number=Plur" in str(t.morph) or t.tag_ in ("NNS",)) and t.lemma_.lower() in LIST_HEADS
                   for t in prev_toks):
                continue
            ranks_all = [_admin_rank(m.text) for _, m in ch]
            # RC2: адреса без слів-рангів рідко довша за «місто, регіон, країна»; довший ланцюжок однорідних
            # назв («у Києві, Харкові, Полтаві, Білій Церкві») — перелік
            if len(ch) > 3 and all(r is None for r in ranks_all):
                continue
            # адреса йде від меншої одиниці до більшої; спадна послідовність («області, району, громади») — перелік.
            # Ланцюжок розрізається в місцях порушення порядку (держава в імперії — допустима рівність рангу 4).
            ranks = [_admin_rank(m.text) for _, m in ch]
            part = [ch[0]]
            # перелік однорідних назв («Japan, Singapore, Hong Kong, and Australia»): сурядний ряд продовжується
            # після ланцюжка ще однією власною назвою зі сполучником and/та/і; без підтвердження рангами — не адреса
            if self_is_list(ch) and not all(r1 is not None and r2 is not None and r1 < r2
                                            for r1, r2 in zip(ranks, ranks[1:])):
                continue
            for (item, r1, r2) in zip(ch[1:], ranks, ranks[1:]):
                if r1 is not None and r2 is not None and (r1 > r2 or (r1 == r2 and r1 < 4)):
                    if len(part) > 1:
                        good.append(part)
                    part = [item]
                else:
                    part.append(item)
            if len(part) > 1:
                good.append(part)
        return good

    @staticmethod
    def _genitive_containment(items: list[tuple[int, Mention]], by_id):
        """«у Шевченківському районі міста Запоріжжя», «Ярославського повіту Підкарпатського воєводства»:
        назва адміністративної одиниці з залежною назвою-локацією в родовому відмінку без прийменника."""
        out = []
        locs = [(cid, m) for cid, m in items if by_id[cid].class_name == "Location" and m.lang == "uk"]
        for c1, m1 in locs:
            r1 = _admin_rank(m1.text)
            if r1 is None:
                continue
            for c2, m2 in locs:
                if c2 == c1 or m2.span.start < m1.span.end:
                    continue
                root2 = m2.span.root
                head = root2.head
                if head.i != m1.span.root.i and not (head.pos_ == "NOUN" and head.lemma_.lower() in
                                                      ("місто", "село", "селище") and head.head.i == m1.span.root.i):
                    continue
                if root2.dep_ not in ("nmod", "flat:title") or root2.morph.get("Case") != ["Gen"]:
                    continue
                if any(c.dep_ == "case" for c in root2.children):
                    continue
                r2 = _admin_rank(m2.text)
                if r2 is not None and r2 <= r1:
                    continue
                out.append(((c1, m1), (c2, m2)))
        return out

    _GEN_ADMIN = {"область", "район", "громада", "повіт", "губернія", "округ", "воєводство", "волость"}
    _SETTLEMENT = {"місто", "село", "селище", "смт", "м.", "с.", "м", "с", "хутір"}

    @classmethod
    def _genitive_address(cls, items: list[tuple[int, Mention]], by_id):
        """RC3: укр. адреса з родовим відмінком без коми — «у м. Буча Київської області», «в селі Гусятин
        Тернопільської області», «у Бучі Київської області»: назва адміністративної одиниці в родовому відмінку
        залежить (nmod) від назви населеного пункту або від родового слова при ній і стоїть одразу після неї."""
        out = []
        locs = [(cid, m) for cid, m in items if by_id[cid].class_name == "Location" and m.lang == "uk"]
        for c2, m2 in locs:
            r2 = m2.span.root
            if r2.lemma_.lower() not in cls._GEN_ADMIN or r2.morph.get("Case") != ["Gen"] or r2.dep_ != "nmod":
                continue
            for c1, m1 in locs:
                if c1 == c2 or m1.span.end != m2.span.start:
                    continue
                r1, h = m1.span.root, r2.head
                anchored = m1.span.start <= h.i < m1.span.end or (
                    h.lower_ in cls._SETTLEMENT or h.lemma_.lower() in cls._SETTLEMENT) and \
                    any(m1.span.start <= c.i < m1.span.end for c in h.children if c.dep_.startswith("flat"))
                if anchored and r1.lemma_.lower() not in cls._GEN_ADMIN:
                    out.append(((c1, m1), (c2, m2)))
        return out

    @staticmethod
    def _paren_location(items: list[tuple[int, Mention]], by_id):
        """RC2: «АЕС "Раджастан" (Індія)», «Vital Foods (New Zealand)» — назва організації чи локації, за якою в
        дужках стоїть ЛИШЕ назва локації. Для «"Кайга" і "Раджастан" (Індія)» уточнення стосується всього переліку."""
        out = []
        for c2, m2 in items:
            if by_id[c2].class_name != "Location":
                continue
            doc, s, e = m2.span.doc, m2.span.start, m2.span.end
            if s < 2 or e >= len(doc) or doc[s - 1].text != "(" or doc[e].text != ")":
                continue
            j = s - 2
            while j >= 0 and doc[j].text in ('"', "»", "”", "'"):
                j -= 1
            targets = []
            for c1, m1 in items:
                if c1 == c2 or by_id[c1].class_name not in ("Organization", "Location") or m1.span.end - 1 > j:
                    continue
                if m1.group is not None and m1.group == m2.group:
                    continue  # RC3: «Буркутська (Поркулецька) зона» — інша назва члена того самого переліку
                gap = [t for t in doc[m1.span.end:j + 1] if t.text not in ('"', "»", "”", "«", "“", "'")]
                if m1.span.end - 1 == j or not gap:
                    targets = [(c1, m1)]
                elif all(t.text in (",", "і", "й", "та", "and") or any(m.span.start <= t.i < m.span.end for _, m in items)
                         for t in gap):
                    targets.append((c1, m1))  # однорідний перелік перед дужками
            out += [((c1, m1), (c2, m2)) for c1, m1 in targets]
        return out

    @staticmethod
    def _composition(items: list[tuple[int, Mention]], by_id):
        """RC2: «До УНР входили території: Київщина, Поділля…», «X входить до складу Y», «Y comprises A, B and C».
        Частини — назви в підметі дієслова складу (разом з однорідним переліком після двокрапки), ціле — назва в
        «до (складу) Y» / підмет «comprise»."""
        out = []
        by_tok = {}
        for cid, m in items:
            for t in m.span:
                by_tok[t.i] = (cid, m)
        sent = items[0][1].sent if items else None
        if sent is None:
            return out
        for v in sent:
            lem = v.lemma_.lower()
            if lem in ("входити", "увійти"):
                whole = None
                for c in v.children:
                    cands = [c] + [x for x in c.children if x.dep_ in ("nmod",) and x.lemma_.lower() != "склад"]
                    if any(x.lower_ == "до" for x in c.children if x.dep_ == "case"):
                        if c.lemma_.lower() == "склад":
                            cands = [x for x in c.children if x.dep_ == "nmod"]
                        whole = next((by_tok[x.i] for x in cands if x.i in by_tok), None)
                        if whole:
                            break
                # «входити» неперехідне: додаток, який позначив парсер («входили території»), — теж підмет
                subj = next((c for c in v.children if c.dep_ in ("nsubj", "nsubj:pass", "obj")), None)
                if whole is None or subj is None:
                    continue
                # перелік після двокрапки, що пояснює підмет («території: Київщина, Поділля, …»)
                colon = next((t for t in sent if t.text == ":" and t.i > subj.i), None)
                extra = [t for t in sent if colon is not None and t.i > colon.i]
                parts = {}
                for t in list(subj.subtree) + extra:
                    if t.i in by_tok and by_tok[t.i][0] != whole[0]:
                        parts.setdefault(by_tok[t.i][0], by_tok[t.i])
                if _negated(v):
                    continue
                out += [(p, whole) for p in parts.values()]
            elif lem in ("comprise", "consist", "encompass") and v.pos_ == "VERB":
                subj = next((c for c in v.children if c.dep_ == "nsubj"), None)
                if subj is None or subj.i not in by_tok or _negated(v):
                    continue
                whole = by_tok[subj.i]
                objs = [c for c in v.children if c.dep_ in ("dobj", "obj")]
                objs += [g for c in v.children if c.dep_ == "prep" and c.lower_ == "of" for g in c.children if g.dep_ == "pobj"]
                parts = {}
                for o in objs:
                    for t in [o, *o.conjuncts]:
                        if t.i in by_tok and by_tok[t.i][0] != whole[0]:
                            parts.setdefault(by_tok[t.i][0], by_tok[t.i])
                out += [(p, whole) for p in parts.values()]
        return out

    @staticmethod
    def _birth_place(person: Mention, items: list[tuple[int, Mention]], by_id) -> tuple[int, Mention] | None:
        """«Особа (дата, [с.] Місце, … — дата, Місце смерті)» → перша локація до тире."""
        doc = person.span.doc
        j = person.span.end
        sent_end = person.sent.end
        if j >= sent_end or doc[j].text != "(":
            return None
        depth, k, dash = 1, j + 1, None
        while k < sent_end and depth:
            t = doc[k]
            depth += t.text.count("(") - t.text.count(")")
            if depth == 1 and t.text in DASHES and t.whitespace_ and dash is None:
                dash = k
            k += 1
        if dash is None:
            return None
        has_date = any(t.like_num for t in doc[j + 1:dash])
        if not has_date:
            return None
        for cid, m in items:
            if j < m.span.start and m.span.end <= dash and by_id[cid].class_name == "Location":
                return cid, m
        return None

    # ================================================================ main
    def extract(self, clusters: list[EntityCluster]) -> list[RelationCandidate]:
        by_id = {c.id: c for c in clusters}
        sentences: dict[tuple[int, int], dict[int, Mention]] = defaultdict(dict)
        all_in_sent: dict[tuple[int, int], list[tuple[int, Mention]]] = defaultdict(list)
        sent_objs: dict[tuple[int, int], object] = {}
        for c in clusters:
            for m in c.mentions:
                k = (id(m.span.doc), m.sent.start)
                sentences[k].setdefault(c.id, m)
                all_in_sent[k].append((c.id, m))
                sent_objs[k] = (m.seq, m.source_id, m.sent)
        topics = self._topics(clusters) if self.use_topic else {}

        found: dict[tuple[int, str, int], RelationCandidate] = {}
        cooc: dict[tuple[int, int], _PairStat] = defaultdict(_PairStat)
        related_pairs: set[frozenset[int]] = set()

        seen_in_sentence: set[tuple] = set()

        def add(s: EntityCluster, pred: str, o: EntityCluster, method: str, detail: str, evidence: str, sid: str):
            if s.id == o.id or s.label.casefold() == o.label.casefold():
                return
            key = (s.id, pred, o.id)
            if (key, method) in seen_in_sentence:  # одне речення — одне підтвердження
                return
            seen_in_sentence.add((key, method))
            rc = found.get(key)
            if rc is None:
                found[key] = RelationCandidate(s, pred, o, "semantic", f"{method}: {detail}", evidence, sid,
                                               methods=[method])
            else:
                rc.support += 1
                rc.methods.append(method)
            related_pairs.add(frozenset((s.id, o.id)))

        last_person: dict[str, EntityCluster | None] = {}
        for k in sorted(sentences, key=lambda k: (sent_objs[k][1], sent_objs[k][0], k[1])):
            ments = sentences[k]
            seq, sid, sent = sent_objs[k]
            seen_in_sentence.clear()
            items = sorted(ments.items(), key=lambda kv: kv[1].span.start)
            every = sorted(all_in_sent[k], key=lambda kv: kv[1].span.start)
            spans = [(m.span.start, m.span.end) for _, m in every]
            lang = items[0][1].lang
            # 1. пари згадок (усі згадки речення; повторна згадка того самого індивіда — окремий аргумент)
            for i in range(len(every)):
                for j in range(i + 1, len(every)):
                    (ida, ma), (idb, mb) = every[i], every[j]
                    if ida == idb:
                        continue
                    ca, cb = by_id[ida], by_id[idb]
                    if ma.span.start < mb.span.end and mb.span.start < ma.span.end:
                        continue  # перекриття згадок
                    hit = None
                    if ca.class_name and cb.class_name:
                        try:
                            hit = self._match(ma, mb, ca, cb, spans)
                        except RuntimeError:  # BUG-014: некоректне дерево залежностей — пару пропускаємо
                            hit = None
                    if hit:
                        s, pred, o, lem = hit
                        add(s, pred, o, "path", f"dependency-path pattern: trigger '{lem}' ({lang})",
                            _evidence(ma, mb), ma.source_id)
                    elif ma is ments.get(ida) and mb is ments.get(idb):
                        st = cooc[(min(ida, idb), max(ida, idb))]
                        st.count += 1
                        if not st.evidence:
                            st.evidence, st.source_id = _evidence(ma, mb), ma.source_id
            # 2. неназвані суб'єкти
            topic = topics.get(sid)
            if self.use_topic:
                for subj in self._virtual_subjects(sent, ments, topic, last_person.get(sid),
                                                   {cid: by_id[cid].class_name for cid in ments}):
                    for idb, mb in items:
                        cb = by_id[idb]
                        if not cb.class_name or cb.id == subj.cluster.id:
                            continue
                        try:
                            hit = self._match_virtual(subj, mb, cb, spans)
                        except RuntimeError:
                            hit = None
                        if hit:
                            s, pred, o, lem = hit
                            kind = "omitted subject" if subj.zero else f"reference '{subj.anchor.text}'"
                            add(s, pred, o, "path+topic",
                                f"dependency-path pattern: trigger '{lem}' ({lang}); subject = main individual "
                                f"of the source ({kind})", _evidence(mb), mb.source_id)
            # 3. адресні послідовності та родовий відмінок вкладеності («районі міста Запоріжжя»)
            for (c1, m1), (c2, m2) in self._genitive_containment(every, by_id):
                add(by_id[c1], "locatedIn", by_id[c2], "genitive",
                    "genitive containment 'X (of) Y' between administrative units", _evidence(m1, m2), m1.source_id)
            for (c1, m1), (c2, m2) in self._paren_location(every, by_id):
                add(by_id[c1], "locatedIn", by_id[c2], "address",
                    "location in parentheses after the name 'X (Y)'", _evidence(m1, m2), m1.source_id)
            for (c1, m1), (c2, m2) in self._genitive_address(every, by_id):
                add(by_id[c1], "locatedIn", by_id[c2], "address",
                    "address with a genitive administrative unit 'м. X Y-ської області'", _evidence(m1, m2),
                    m1.source_id)
            for (c1, m1), (c2, m2) in self._composition(every, by_id):
                s_cls, o_cls = by_id[c1].class_name, by_id[c2].class_name
                spec = RELATION_CATALOG["partOf"]
                if s_cls in spec.domain and o_cls in spec.range and not (s_cls == "Location" and o_cls != "Location"):
                    add(by_id[c1], "partOf", by_id[c2], "composition",
                        "composition construction ('входити до (складу) Y', 'Y comprises X')", _evidence(m1, m2),
                        m1.source_id)
            for ch in self._address_chains(every, by_id):
                for (c1, m1), (c2, m2) in zip(ch, ch[1:]):
                    add(by_id[c1], "locatedIn", by_id[c2], "address",
                        "address sequence 'X, Y' (comma-separated locations)", _evidence(m1, m2), m1.source_id)
            # 4. місце народження в біографічних дужках
            for cid, m in items:
                if by_id[cid].class_name == "Person":
                    bp = self._birth_place(m, every, by_id)
                    if bp:
                        add(by_id[cid], "bornIn", by_id[bp[0]], "birth",
                            "biographical parenthesis '(date, place — date, place)'", _evidence(m, bp[1]),
                            m.source_id)
            # остання згадана особа-підмет (для займенників he/she, він/вона)
            for cid, m in items:
                if by_id[cid].class_name == "Person" and m.span.root.dep_ in SUBJECT_DEPS:
                    last_person[sid] = by_id[cid]

        # транзитивне поширення в межах адресної послідовності: X locatedIn A, A locatedIn B (адреса) → X locatedIn B
        # Лише ланки з ТОГО САМОГО речення: «Royal Institution in London» + «London, Ontario» з іншого речення
        # (омонім) не дає «Royal Institution locatedIn Ontario» (виявлено під час повторного аудиту 2.0).
        address = {(s, o, rc.evidence) for (s, p, o), rc in found.items()
                   if p == "locatedIn" and {"address", "genitive"} & set(rc.methods)}
        for (s, p, o), rc in list(found.items()):
            if p in ("locatedIn", "bornIn") and not {"address", "genitive"} & set(rc.methods):
                nxt = o
                for _ in range(4):
                    step = next((b for a, b, ev in address if a == nxt and ev == rc.evidence), None)
                    if step is None or step == s:
                        break
                    if (s, p, step) not in found:
                        found[(s, p, step)] = RelationCandidate(
                            rc.subject, p, by_id[step], "semantic",
                            f"transitive: {rc.method.split(':')[0]} + address sequence", rc.evidence, rc.source_id,
                            methods=["transitive"])
                        related_pairs.add(frozenset((s, step)))
                    nxt = step

        # суперечливі напрями однієї пари (A locatedIn B і B locatedIn A) — лишається надійніший
        result = []
        for (s, p, o), rc in found.items():
            rc.confidence = self._confidence(rc)
            rev = found.get((o, p, s))
            if rev is not None and (self._confidence(rev), rev.support) > (rc.confidence, rc.support):
                continue
            if rev is not None and (self._confidence(rev), rev.support) == (rc.confidence, rc.support) and o < s:
                continue
            result.append(rc)

        if self.include_associative:
            assoc = [(k, st) for k, st in cooc.items()
                     if st.count >= self.min_cooccurrence and frozenset(k) not in related_pairs]
            assoc.sort(key=lambda kv: -kv[1].count)
            per_entity: Counter = Counter()
            for (x, y), st in assoc:
                if per_entity[x] >= self.max_assoc_per_entity or per_entity[y] >= self.max_assoc_per_entity:
                    continue
                per_entity[x] += 1
                per_entity[y] += 1
                result.append(RelationCandidate(by_id[x], "relatedTo", by_id[y], "associative",
                                                 f"co-occurrence in {st.count} sentences (associative, not a "
                                                 f"confirmed semantic relation)", st.evidence, st.source_id,
                                                 st.count))
        return result

    @staticmethod
    def _confidence(rc: RelationCandidate) -> float:
        miss = 1.0
        for m in rc.methods:
            miss *= 1.0 - METHOD_PRIOR.get(m, 0.5)
        return round(1.0 - miss, 3)
