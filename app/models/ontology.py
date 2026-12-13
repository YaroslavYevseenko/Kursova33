"""Доменна модель онтології (клас Ontology та допоміжні класи з діаграми класів)."""
from __future__ import annotations

import re
import unicodedata
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone


def new_id() -> str:
    return uuid.uuid4().hex


def utcnow() -> datetime:
    return datetime.now(timezone.utc).replace(microsecond=0)


_TRANSLIT = {
    "а": "a", "б": "b", "в": "v", "г": "h", "ґ": "g", "д": "d", "е": "e", "є": "ie", "ж": "zh", "з": "z",
    "и": "y", "і": "i", "ї": "i", "й": "i", "к": "k", "л": "l", "м": "m", "н": "n", "о": "o", "п": "p",
    "р": "r", "с": "s", "т": "t", "у": "u", "ф": "f", "х": "kh", "ц": "ts", "ч": "ch", "ш": "sh",
    "щ": "shch", "ь": "", "ю": "iu", "я": "ia", "ъ": "", "ы": "y", "э": "e", "ё": "e", "'": "", "’": "",
}


def make_local_name(label: str, style: str = "upper") -> str:
    """Перетворює підпис на коректне NCName для IRI (транслітерація + CamelCase)."""
    chars = []
    for ch in label:
        low = ch.lower()
        if low in _TRANSLIT:
            tr = _TRANSLIT[low]
            chars.append(tr.capitalize() if ch != low else tr)
        else:
            chars.append(ch)
    text = "".join(chars)
    text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode("ascii")
    parts = [p for p in re.split(r"[^A-Za-z0-9]+", text) if p]
    if not parts:
        return "Item"
    if style == "lower":
        name = parts[0][0].lower() + parts[0][1:] + "".join(p[0].upper() + p[1:] for p in parts[1:])
    else:
        name = "".join(p[0].upper() + p[1:] for p in parts)
    if name[0].isdigit():
        name = "_" + name
    return name[:80]


@dataclass
class Source:
    url: str
    title: str = ""
    snippet: str = ""
    provider: str = ""
    language: str | None = None
    status: str = "ok"  # ok | failed | skipped
    error: str | None = None
    is_test_data: bool = False
    retrieved_at: datetime = field(default_factory=utcnow)
    id: str = field(default_factory=new_id)


@dataclass
class OntologyClass:
    name: str  # локальне ім'я в IRI
    label: str
    description: str = ""
    parent_id: str | None = None
    origin: str = "auto"  # auto | manual | imported
    id: str = field(default_factory=new_id)


@dataclass
class Individual:
    label: str
    local_name: str
    class_ids: list[str] = field(default_factory=list)
    aliases: list[str] = field(default_factory=list)
    description: str = ""
    confidence: float | None = None
    confidence_method: str | None = None
    mention_count: int = 0
    source_ids: list[str] = field(default_factory=list)
    origin: str = "auto"
    id: str = field(default_factory=new_id)


@dataclass
class Relation:
    subject_id: str
    predicate: str
    object_id: str
    kind: str = "semantic"  # semantic | associative
    confidence: float | None = None
    method: str | None = None
    evidence: str = ""
    source_id: str | None = None
    support_count: int = 1
    origin: str = "auto"
    id: str = field(default_factory=new_id)

    def key(self) -> tuple[str, str, str]:
        return (self.subject_id, self.predicate, self.object_id)


class OntologyIntegrityError(ValueError):
    """Порушення структурної цілісності онтології."""


@dataclass
class Ontology:
    name: str
    description: str = ""
    query: str = ""
    base_iri: str = "http://example.org/ontology/"
    provider: str = ""
    is_test_data: bool = False
    id: str = field(default_factory=new_id)
    created_at: datetime = field(default_factory=utcnow)
    updated_at: datetime = field(default_factory=utcnow)
    classes: dict[str, OntologyClass] = field(default_factory=dict)
    individuals: dict[str, Individual] = field(default_factory=dict)
    relations: dict[str, Relation] = field(default_factory=dict)
    sources: dict[str, Source] = field(default_factory=dict)

    # --- IRI ---
    @property
    def iri(self) -> str:
        base = self.base_iri if self.base_iri.endswith(("/", "#")) else self.base_iri + "/"
        return f"{base}{self.id}"

    def element_iri(self, local_name: str) -> str:
        return f"{self.iri}#{local_name}"

    # --- Пошук ---
    def class_by_name(self, name: str) -> OntologyClass | None:
        return next((c for c in self.classes.values() if c.name == name), None)

    def unique_local_name(self, base: str, taken: set[str] | None = None) -> str:
        taken = taken if taken is not None else (
            {c.name for c in self.classes.values()} | {i.local_name for i in self.individuals.values()}
        )
        name, n = base, 2
        while name in taken:
            name = f"{base}_{n}"
            n += 1
        return name

    # --- Модифікація з перевіркою цілісності ---
    def add_class(self, cls: OntologyClass) -> OntologyClass:
        if self.class_by_name(cls.name):
            raise OntologyIntegrityError(f"Клас '{cls.name}' вже існує")
        if cls.parent_id and cls.parent_id not in self.classes:
            raise OntologyIntegrityError("Батьківський клас не існує")
        self.classes[cls.id] = cls
        return cls

    def add_individual(self, ind: Individual) -> Individual:
        for cid in ind.class_ids:
            if cid not in self.classes:
                raise OntologyIntegrityError(f"Клас {cid} не існує")
        self.individuals[ind.id] = ind
        return ind

    def add_relation(self, rel: Relation) -> Relation:
        if rel.subject_id not in self.individuals or rel.object_id not in self.individuals:
            raise OntologyIntegrityError("Відношення посилається на неіснуючий індивід")
        if rel.subject_id == rel.object_id:
            raise OntologyIntegrityError("Відношення індивіда до самого себе не допускається")
        for existing in self.relations.values():
            if existing.key() == rel.key():
                existing.support_count += rel.support_count
                return existing
        self.relations[rel.id] = rel
        return rel

    def remove_individual(self, ind_id: str) -> None:
        self.individuals.pop(ind_id, None)
        for rid in [r.id for r in self.relations.values() if ind_id in (r.subject_id, r.object_id)]:
            del self.relations[rid]

    def touch(self) -> None:
        self.updated_at = utcnow()
