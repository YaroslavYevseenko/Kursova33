"""EntityClassifier — автоматичне віднесення виявлених індивідів до класів онтології.

Метод: зважене голосування ознак по всіх згадках індивіда:
  * мітка NER (вага 1.0 за згадку);
  * гіперонімічний шаблон «X is a <тип>», «компанія X» (вага 2.0);
  * ознаки в назві («... University», «... Conference») (вага 1.5, один раз на індивід);
  * контекст програмного продукту поруч зі згадкою для Product/техназв (вага 0.5);
  * сильний програмний контекст («programming language», «compiler») для ORG/PERSON/PRODUCT (вага 1.5, AUD-008);
  * для термінів — головне слово («learning» → Technology, «management» → Concept) (вага 1.0).

Оцінка впевненості = частка голосів класу-переможця (евристика, НЕ калібрована ймовірність).
Якщо частка < порогу або голосів немає — індивід лишається некласифікованим.
"""
from __future__ import annotations

import re

from collections import Counter

from app.services.nlp.entity_extractor import KIND_TECHNAME, KIND_TERM, VERSION_RE, EntityCluster
from app.services.nlp.lexicon import (
    CONCEPT_TERM_HEADS, NAME_CUES, NER_CLASS_MAP, REGION_SUFFIX_EXCEPTIONS, REGION_SUFFIXES, SOFTWARE_CONTEXT, STRONG_SOFTWARE_CONTEXT, TECH_LANGUAGE_CONTEXT,
    TECH_TERM_HEADS,
)

CONFIDENCE_METHOD = "heuristic: vote share (NER labels, lexical patterns, context cues); not a calibrated probability"



_CAMEL_BRAND_RE = re.compile(r"^[A-Z][a-z]+[A-Z][A-Za-z]*$")
_CAMEL_NAME_PREFIX_RE = re.compile(r"^(Mc|Mac|De|Di|Da|Du|La|Le|Van|Von|Fitz)[A-Z]")
# RC3: номер версії одразу після назви («Python 3.9», «Django 4.2.1», «Windows 3.1») — ознака програмного продукту
_VERSION_RE = VERSION_RE
_NER_UNTYPED_FOR_SOFTWARE = ("Organization", "Product")  # NER не має типу «ПЗ» і систематично ставить ці мітки

class EntityClassifier:
    def __init__(self, min_share: float = 0.5, min_total: float = 1.0, context_window: int = 6):
        self.min_share = min_share
        self.min_total = min_total
        self.window = context_window

    def _context(self, m, width: int) -> set[str]:
        doc = m.span.doc
        lo, hi = max(m.span.sent.start, m.span.start - width), min(m.span.sent.end, m.span.end + width)
        # слова інших назв («GitHub» поруч із «Microsoft») не є контекстом типу
        toks = [t for t in doc[lo:hi] if not (m.span.start <= t.i < m.span.end) and t.pos_ != "PROPN"
                and not t.ent_type_]
        ctx = {t.lemma_.lower() for t in toks} | {t.lower_ for t in toks}
        ctx |= {f"{a.lower_} {b.lower_}" for a, b in zip(toks, toks[1:])}
        return ctx

    @staticmethod
    def _syntactic_context(m) -> set[str]:
        """Слова, синтаксично пов'язані зі згадкою: голова (до 2 рівнів), залежні, сусідні залежні голови
        та їхні означення («Java is a … programming language», «compiled Java code», «the Java compiler»)."""
        root = m.span.root
        near = [root.head, root.head.head, *root.children, *root.head.children]
        toks = []
        for t in near:
            if m.span.start <= t.i < m.span.end or t.pos_ == "PROPN" or t.ent_type_:
                continue
            toks.append(t)
            toks.extend(c for c in t.children if c.dep_ in ("compound", "amod") and c.pos_ != "PROPN")
        words = {t.lemma_.lower() for t in toks} | {t.lower_ for t in toks}
        return words

    def votes(self, cl: EntityCluster) -> Counter:
        return self._analyse(cl)[0]

    def _analyse(self, cl: EntityCluster) -> tuple[Counter, dict]:
        """Голоси класів і зведення ознак кластера (для правил рівня кластера: RC3)."""
        v: Counter = Counter()
        sw_mentions = 0  # згадки з програмним контекстом (сильним чи звичайним) або з номером версії
        for m in cl.mentions:
            ner_cls = NER_CLASS_MAP[m.lang].get(m.ner_label or "")
            # AUD-008: явний програмний контекст переважає мітки ORG/PERSON/PRODUCT («Java», «CPython», «Perl»)
            strong = self._syntactic_context(m) & STRONG_SOFTWARE_CONTEXT[m.lang] if m.kind != KIND_TERM else set()
            nxt = m.span.doc[m.span.end] if m.span.end < len(m.span.doc) else None
            # лише однослівні латинські назви: після багатослівних назв органів числа «2.1» — номери пунктів
            versioned = (m.kind != KIND_TERM and len(m.span) == 1 and m.span.text.isascii()
                         and nxt is not None and bool(_VERSION_RE.match(nxt.text)))
            if strong or versioned:
                sw_mentions += 1
            if strong and ner_cls in (None, "Organization", "Person", "Product"):
                tech = self._context(m, self.window) & TECH_LANGUAGE_CONTEXT[m.lang]
                v["Technology" if tech else "Software"] += 1.5
                continue
            software_ctx = False
            if ner_cls in ("Product", None) and m.kind != KIND_TERM:
                software_ctx = bool(self._context(m, self.window) & SOFTWARE_CONTEXT[m.lang])
            if versioned and not software_ctx:
                software_ctx = True
                if ner_cls in ("Organization", "Product"):
                    ner_cls = "Product"  # «Python 3.9»: версія — ознака продукту, а не організації
            if software_ctx:
                sw_mentions += 0 if (strong or versioned) else 1
            if ner_cls == "Person" and m.lang == "en" and m.span.start > 0 and                     m.span.doc[m.span.start - 1].lower_ == "the":
                ner_cls = None  # «the Rhine», «the Seine»: власні імена осіб не вживаються з означеним артиклем
            if ner_cls == "Person" and len(m.span) == 1 and _CAMEL_BRAND_RE.match(m.span.text) \
                    and not _CAMEL_NAME_PREFIX_RE.match(m.span.text):
                # RC2: одне слово з великою літерою всередині («LinkedIn», «GitHub», «PayPal») — назва бренду,
                # а не ім'я особи (крім прізвищ «McDonald», «DiCaprio», «LeBron», «O'Neil»)
                ner_cls = "Organization"
            if ner_cls == "Product" and software_ctx:
                v["Software"] += 1.0  # уточнення: продукт у контексті ПЗ → програмний продукт
            elif ner_cls:
                v[ner_cls] += 1.0
            elif software_ctx:
                v["Software"] += 0.5
            if m.kind == KIND_TERM:
                heads = {m.span.root.lemma_.lower(), m.span.root.lower_}
                if heads & TECH_TERM_HEADS[m.lang]:
                    v["Technology"] += 1.0
                elif heads & CONCEPT_TERM_HEADS[m.lang]:
                    v["Concept"] += 1.0
        # Визначення «X is a <тип>» описує сутність загалом, тому важить більше за одну мітку NER.
        # AUD-002: вага одностайних підказок обмежена (2·k + 3, k — кількість підказок), щоб одна хибна
        # підказка не переважала десятки узгоджених міток NER («Ярослав Мудрий»: 79 × PER проти 1 підказки).
        hints = Counter(m.type_hint for m in cl.mentions if m.type_hint)
        if len(hints) == 1:
            (cls_name, cnt), = hints.items()
            v[cls_name] += min(max(2.0 * cnt, len(cl.mentions) + 1), 2.0 * cnt + 3)
        else:
            for cls_name, cnt in hints.items():
                v[cls_name] += 2.0 * cnt
        # ознаки в назві (беремо найдовшу форму). RC2: слова порівнюються і за лемою («громади» → «громада»);
        # якщо ознакою є ГОЛОВНЕ слово назви («Львівська міська громада», «Scotia Plate»), назва визначає тип
        # сама по собі й важить більше за одностайні мітки NER (вони для таких назв систематично хибні).
        longest = max(cl.mentions, key=lambda m: len(m.text))
        cues = NAME_CUES[longest.lang]
        root = longest.span.root
        head_cue = cues.get(root.lemma_.lower()) or cues.get(root.lower_)
        if head_cue and len(longest.span) > 1:
            v[head_cue] += max(1.5, len(cl.mentions) + 0.5)
        else:
            words = [w.strip(".,").lower() for w in longest.text.split()]
            words += [t.lemma_.lower() for t in longest.span]
            for w in words:
                cue = cues.get(w)
                if cue:
                    v[cue] += 1.5
                    break
            else:
                forms = {longest.text.lower(), root.lemma_.lower(), cl.label.lower()}
                if (len(longest.span) == 1 and not forms & REGION_SUFFIX_EXCEPTIONS
                        and any(f.endswith(x) for f in forms for x in REGION_SUFFIXES.get(longest.lang, ()))):
                    v["Location"] += 1.5  # «Київщина», «Холмщина»
        name_cue = head_cue or next((cues.get(w) for w in
                                     [w.strip(".,").lower() for w in longest.text.split()] if cues.get(w)), None)
        hint_classes = set(hints)
        # RC3: стала програмна ознака переважає мітки NER ORG/PRODUCT. NER не має типу «програмний продукт»,
        # тому для назв мов і бібліотек систематично ставить ORG/PRODUCT («Python» — 155 × ORG у lg). Якщо
        # програмний контекст має ≥ 3 згадки й ≥ 15 % згадок (або визначення «X is a <тип ПЗ>» плюс ≥ 2 такі
        # згадки), а визначальних ознак організації (підказка чи ознака в назві) немає — голоси ORG/PRODUCT
        # зараховуються програмному продукту. Голоси Person/Location не змінюються.
        n = len(cl.mentions)
        sw_hint = bool(hint_classes & {"Software", "Technology"})
        org_defined = "Organization" in hint_classes or name_cue == "Organization"
        if not org_defined and ((sw_mentions >= 3 and sw_mentions >= 0.15 * n) or (sw_hint and sw_mentions >= 2)):
            moved = sum(v.pop(k, 0) for k in _NER_UNTYPED_FOR_SOFTWARE)
            if moved:
                v["Software"] += moved
        meta = {"strong": bool(hints) or bool(name_cue) or sum(v.values()) >= 3, "n": n}
        return v, meta

    def classify(self, clusters: list[EntityCluster]) -> list[EntityCluster]:
        analysed = {cl.id: self._analyse(cl) for cl in clusters}
        list_votes = self._list_homogeneity(clusters, analysed)
        for cl in clusters:
            v, _meta = analysed[cl.id]
            if cl.id in list_votes:
                cls_name, anchors = list_votes[cl.id]
                v = Counter(v)
                v[cls_name] += 2.0 + sum(v.values())  # слабкі власні ознаки поступаються однорідності переліку
            total = sum(v.values())
            if not total:
                cl.class_name, cl.confidence = None, None
                cl.confidence_method = None
                cl.classification_note = "Немає ознак для класифікації"
                if cl.kinds == {KIND_TECHNAME}:
                    cl.classification_note = "Технічна назва без контекстних ознак типу"
                continue
            (best, score), *rest = v.most_common()
            # Software ⊑ Technology: голоси за підклас підтверджують і надклас («Java» — мова й платформа)
            if best in ("Software", "Technology") and v.get("Software") and v.get("Technology"):
                score = v["Software"] + v["Technology"]
                best = "Software" if v["Software"] > v["Technology"] else "Technology"
            share = score / total
            cl.confidence = round(share, 3)
            cl.confidence_method = CONFIDENCE_METHOD
            if share <= self.min_share or total < self.min_total:  # BUG-002: потрібна строга більшість
                cl.class_name = None
                cl.classification_note = ("Недостатньо ознак: " if total < self.min_total else "Неоднозначно: ") + \
                    ", ".join(f"{k}={s:g}" for k, s in v.most_common(3))
            else:
                cl.class_name = best
                cl.classification_note = ", ".join(f"{k}={s:g}" for k, s in v.most_common(3))
            if cl.id in list_votes:
                cl.classification_note += f"; однорідний перелік із: {', '.join(list_votes[cl.id][1][:3])}"
        return clusters

    @staticmethod
    def _first_class(v: Counter) -> str | None:
        if not v:
            return None
        (best, score), *_ = v.most_common()
        return best if score / sum(v.values()) > 0.5 else None

    def _list_homogeneity(self, clusters: list[EntityCluster], analysed: dict) -> dict[int, tuple[str, list[str]]]:
        """RC3: члени одного сурядного переліку назв зазвичай належать до одного класу («Matplotlib, Seaborn,
        Altair, Holoviz, Vispy»). Індивід зі слабкими власними ознаками (однослівна назва, ≤ 2 згадки, без визначення й
        ознаки в назві, сума голосів < 3) отримує клас «якорів» — членів переліку з надійними ознаками, якщо всі якорі
        мають один клас, слабкі члени мають ≥ 3 різні класи (розкид міток NER свідчить, що модель не
        знає цих назв) і або якорів ≥ 2, або перелік має ≥ 4 члени. Перелік — сурядні зв'язки (conj) у реченні."""
        by_tok: dict[tuple[int, int], EntityCluster] = {}
        for cl in clusters:
            for m in cl.mentions:
                by_tok[(id(m.span.doc), m.span.root.i)] = cl
        first = {cid: self._first_class(v) for cid, (v, _) in analysed.items()}
        result: dict[int, tuple[str, list[str]]] = {}
        for cl in clusters:
            v, meta = analysed[cl.id]
            # лише однослівні назви: багатослівні імена («Амосов Микола Михайлович») NER розпізнає надійно,
            # а хибний розбір сурядності в довгому реченні не повинен змінювати їхній клас
            if meta["strong"] or meta["n"] > 2 or any(len(m.span) > 1 for m in cl.mentions):
                continue
            for m in cl.mentions:
                root = m.span.root
                members = {}
                for t in root.conjuncts:
                    other = by_tok.get((id(root.doc), t.i))
                    if other is not None and other.id != cl.id:
                        members[other.id] = other
                if not members:
                    continue
                anchors = [o for o in members.values() if analysed[o.id][1]["strong"] and first[o.id]]
                anchor_classes = {first[o.id] for o in anchors}
                if len(anchor_classes) != 1:
                    continue
                cls_name = next(iter(anchor_classes))
                weak_classes = {first[o.id] for o in members.values() if not analysed[o.id][1]["strong"]}
                weak_classes.add(first[cl.id])
                # розкид класів слабких членів (≥ 3 різні, включно з «немає класу») — ознака, що NER не знає цих
                # назв; якщо слабкі члени узгоджені між собою («Ізяслав — Київ, Святослав — Чернігівщину,
                # Всеволод — Переяслав»: змішаний перелік осіб і місць), правило не застосовується
                if len(weak_classes) >= 3 and (len(anchors) >= 2 or len(members) + 1 >= 4):
                    if first[cl.id] != cls_name:
                        result[cl.id] = (cls_name, [o.label or o.key for o in anchors])
                    break
        return result
