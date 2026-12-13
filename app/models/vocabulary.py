"""Базовий словник онтології: стандартні класи та типи відношень.

Словник є точкою розширення (NFR-05): нові класи/відношення додаються тут
або створюються користувачем під час редагування.
"""
from __future__ import annotations

from dataclasses import dataclass, field

UNCLASSIFIED_LABEL = "Некласифіковано"


@dataclass(frozen=True)
class ClassSpec:
    name: str  # локальне ім'я в IRI (CamelCase)
    label_uk: str
    description: str
    parent: str | None = None
    color: str = "#64748b"


@dataclass(frozen=True)
class RelationSpec:
    name: str  # локальне ім'я властивості (lowerCamelCase)
    label_uk: str
    description: str
    domain: tuple[str, ...] = ()
    range: tuple[str, ...] = ()
    kind: str = "semantic"  # semantic | associative
    symmetric: bool = False
    transitive: bool = False


CLASS_CATALOG: dict[str, ClassSpec] = {
    c.name: c
    for c in [
        ClassSpec("Person", "Особа", "Людина, персоналія", color="#2563eb"),
        ClassSpec("Organization", "Організація", "Компанія, установа, спільнота", color="#16a34a"),
        ClassSpec("Location", "Локація", "Географічний об'єкт: країна, місто, регіон, споруда", color="#d97706"),
        ClassSpec("Event", "Подія", "Подія, захід, історичний факт", color="#dc2626"),
        ClassSpec("Technology", "Технологія", "Технологія, метод, технічна галузь", color="#7c3aed"),
        ClassSpec("Software", "Програмний продукт", "Програмне забезпечення, бібліотека, сервіс", "Technology", "#9333ea"),
        ClassSpec("Product", "Продукт", "Фізичний або комерційний продукт", color="#0891b2"),
        ClassSpec("CreativeWork", "Твір", "Книга, фільм, публікація, інший твір", color="#db2777"),
        ClassSpec("LegalAct", "Нормативний акт", "Закон, регламент, стандарт", color="#4d7c0f"),
        ClassSpec("Concept", "Поняття", "Абстрактне поняття предметної області", color="#475569"),
    ]
}

RELATION_CATALOG: dict[str, RelationSpec] = {
    r.name: r
    for r in [
        RelationSpec("worksFor", "працює в", "Особа працює в організації / очолює її", ("Person",), ("Organization",)),
        RelationSpec("foundedBy", "заснована", "Організацію (або поселення, державу) заснувала особа чи організація",
                     ("Organization", "Location"), ("Person", "Organization")),
        RelationSpec("developedBy", "розроблено", "Продукт/технологію розробила організація або особа",
                     ("Software", "Technology", "Product"), ("Organization", "Person")),
        RelationSpec("locatedIn", "розташовано в", "Об'єкт розташований у географічному об'єкті",
                     ("Organization", "Location", "Event", "Person"), ("Location",), transitive=True),
        RelationSpec("bornIn", "народився в", "Місце народження особи", ("Person",), ("Location",)),
        RelationSpec("partOf", "є частиною", "Об'єкт є частиною/підрозділом іншого",
                     ("Organization", "Location", "Software", "Technology", "Event"),
                     ("Organization", "Location", "Software", "Technology", "Event"), transitive=True),
        RelationSpec("acquiredBy", "придбано", "Організацію/продукт придбала організація",
                     ("Organization", "Software", "Product"), ("Organization",)),
        RelationSpec("uses", "використовує", "Об'єкт використовує технологію/продукт",
                     ("Organization", "Software", "Technology", "Person", "Product"), ("Technology", "Software", "Product")),
        RelationSpec("participatedIn", "бере участь у", "Учасник події", ("Person", "Organization", "Location"), ("Event",)),
        RelationSpec("relatedTo", "пов'язано з",
                     "Асоціативний зв'язок: сутності неодноразово згадуються разом в одному реченні. "
                     "Не є підтвердженим семантичним відношенням.", kind="associative", symmetric=True),
    ]
}


# AUD-014: попарна неперетинність класів (owl:disjointWith). Включено лише пари, для яких спільний індивід
# неможливий за визначенням класів. НЕ оголошено неперетинними: Organization/Location (держави та історичні
# утворення описуються в джерелах і як організації, і як території), Product/Software/Technology (програмний
# продукт є і продуктом, і технологією), CreativeWork/Software, Concept/Technology (абстрактна технологія).
_DISJOINT_GROUPS = [
    ("Person", ("Organization", "Location", "Event", "Technology", "Product", "CreativeWork", "LegalAct", "Concept")),
    ("Event", ("Organization", "Location", "Technology", "Product", "CreativeWork", "LegalAct", "Concept")),
    ("Location", ("Technology", "Product", "CreativeWork", "LegalAct", "Concept")),
    ("Organization", ("Technology", "Product", "CreativeWork", "LegalAct", "Concept")),
    ("LegalAct", ("Technology", "Product", "CreativeWork", "Concept")),
]
DISJOINT_PAIRS: frozenset[frozenset[str]] = frozenset(
    frozenset((a, b)) for a, others in _DISJOINT_GROUPS for b in others)


def class_ancestors(name: str) -> list[str]:
    out, cur = [], CLASS_CATALOG.get(name)
    while cur is not None:
        out.append(cur.name)
        cur = CLASS_CATALOG.get(cur.parent) if cur.parent else None
    return out


def disjoint(a: str, b: str) -> bool:
    """Чи є класи каталогу неперетинними (з урахуванням ієрархії: Software ⊑ Technology)."""
    return any(frozenset((x, y)) in DISJOINT_PAIRS for x in class_ancestors(a) or [a]
               for y in class_ancestors(b) or [b])


def class_color(name: str) -> str:
    spec = CLASS_CATALOG.get(name)
    return spec.color if spec else "#64748b"
