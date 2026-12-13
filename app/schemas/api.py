"""Pydantic-схеми запитів і відповідей REST API."""
from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from app.models.ontology import Ontology
from app.models.vocabulary import CLASS_CATALOG, RELATION_CATALOG, class_color

Lang = Literal["uk", "en"]


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


# ---------------------------------------------------------------- пошук / аналіз
class SearchRequest(StrictModel):
    query: str = Field(..., max_length=300, description="Ключове слово або пошуковий запит")
    num_results: int = Field(8, ge=1, le=20)
    provider: str | None = Field(None, max_length=30)
    language: Lang | None = None
    exclude_domains: list[str] = Field(default_factory=list, max_length=50)


class SearchResultOut(BaseModel):
    title: str
    url: str
    snippet: str
    rank: int
    provider: str
    is_test_data: bool
    duplicate_of: str | None = None
    excluded_reason: str | None = None


class SearchResponse(BaseModel):
    query: str
    provider: str
    is_test_data: bool
    results: list[SearchResultOut]


class SelectedSource(StrictModel):
    url: str = Field(..., max_length=2000)
    title: str = Field("", max_length=500)
    snippet: str = Field("", max_length=2000)
    rank: int = Field(0, ge=0, le=1000)
    provider: str = Field("", max_length=30)
    is_test_data: bool = False


class AnalysisRequest(StrictModel):
    query: str = Field(..., max_length=300)
    num_results: int = Field(8, ge=1, le=20)
    provider: str | None = Field(None, max_length=30)
    language: Lang | None = None
    name: str | None = Field(None, max_length=200)
    description: str = Field("", max_length=5000)
    sources: list[SelectedSource] | None = Field(None, max_length=50,
                                                 description="Обрані джерела; якщо відсутні — аналізуються всі результати пошуку")
    exclude_domains: list[str] = Field(default_factory=list, max_length=50)
    include_associative: bool = True
    max_individuals: int = Field(150, ge=5, le=500)


class JobOut(BaseModel):
    id: str
    kind: str
    status: str
    stage: str | None
    stage_label: str | None
    progress: int
    log: list[dict]
    result: dict | None
    error: dict | None
    params: dict
    created_at: datetime
    finished_at: datetime | None
    stages: list[dict]


# ---------------------------------------------------------------- онтології
class OntologyCreate(StrictModel):
    name: str = Field(..., min_length=1, max_length=200)
    description: str = Field("", max_length=5000)


class OntologyUpdate(StrictModel):
    name: str | None = Field(None, min_length=1, max_length=200)
    description: str | None = Field(None, max_length=5000)


class OntologyCopy(StrictModel):
    name: str | None = Field(None, min_length=1, max_length=200)


class ClassCreate(StrictModel):
    label: str = Field(..., min_length=1, max_length=200)
    name: str | None = Field(None, max_length=100, description="Локальне ім'я IRI; якщо не задано — з назви")
    description: str = Field("", max_length=2000)
    parent_id: str | None = Field(None, max_length=32)


class ClassUpdate(StrictModel):
    label: str | None = Field(None, min_length=1, max_length=200)
    description: str | None = Field(None, max_length=2000)
    parent_id: str | None = Field(None, max_length=32)


class IndividualCreate(StrictModel):
    label: str = Field(..., min_length=1, max_length=300)
    class_ids: list[str] = Field(default_factory=list, max_length=20)
    description: str = Field("", max_length=2000)
    aliases: list[str] = Field(default_factory=list, max_length=20)


class IndividualUpdate(StrictModel):
    label: str | None = Field(None, min_length=1, max_length=300)
    class_ids: list[str] | None = Field(None, max_length=20)
    description: str | None = Field(None, max_length=2000)
    aliases: list[str] | None = Field(None, max_length=20)


class RelationCreate(StrictModel):
    subject_id: str = Field(..., max_length=32)
    predicate: str = Field(..., min_length=1, max_length=100)
    object_id: str = Field(..., max_length=32)
    evidence: str = Field("", max_length=2000)

    @field_validator("predicate")
    @classmethod
    def _pred(cls, v: str) -> str:
        return v.strip()


class RelationUpdate(StrictModel):
    subject_id: str | None = Field(None, max_length=32)
    predicate: str | None = Field(None, min_length=1, max_length=100)
    object_id: str | None = Field(None, max_length=32)


class CreatedOut(BaseModel):
    id: str


# ---------------------------------------------------------------- серіалізація онтології
def ontology_to_dict(ont: Ontology) -> dict:
    classes = []
    counts: dict[str, int] = {}
    for i in ont.individuals.values():
        for cid in i.class_ids:
            counts[cid] = counts.get(cid, 0) + 1
    for c in ont.classes.values():
        classes.append({"id": c.id, "name": c.name, "label": c.label, "description": c.description,
                        "parent_id": c.parent_id, "origin": c.origin, "color": class_color(c.name),
                        "iri": ont.element_iri(c.name), "individual_count": counts.get(c.id, 0)})
    return {
        "id": ont.id, "name": ont.name, "description": ont.description, "query": ont.query,
        "iri": ont.iri, "base_iri": ont.base_iri, "provider": ont.provider, "is_test_data": ont.is_test_data,
        "created_at": ont.created_at, "updated_at": ont.updated_at,
        "classes": sorted(classes, key=lambda c: c["label"].lower()),
        "individuals": sorted(({
            "id": i.id, "label": i.label, "local_name": i.local_name, "iri": ont.element_iri(i.local_name),
            "class_ids": i.class_ids, "aliases": i.aliases, "description": i.description,
            "confidence": i.confidence, "confidence_method": i.confidence_method,
            "mention_count": i.mention_count, "source_ids": i.source_ids, "origin": i.origin,
        } for i in ont.individuals.values()), key=lambda x: x["label"].lower()),
        "relations": [{
            "id": r.id, "subject_id": r.subject_id, "predicate": r.predicate, "object_id": r.object_id,
            "kind": r.kind, "confidence": r.confidence, "method": r.method, "evidence": r.evidence,
            "source_id": r.source_id, "support_count": r.support_count, "origin": r.origin,
            "label": RELATION_CATALOG[r.predicate].label_uk if r.predicate in RELATION_CATALOG else r.predicate,
        } for r in ont.relations.values()],
        "sources": [{
            "id": s.id, "url": s.url, "title": s.title, "snippet": s.snippet, "provider": s.provider,
            "language": s.language, "status": s.status, "error": s.error, "is_test_data": s.is_test_data,
            "retrieved_at": s.retrieved_at,
        } for s in ont.sources.values()],
    }


def vocabulary_dict() -> dict:
    return {
        "classes": [{"name": c.name, "label": c.label_uk, "description": c.description, "parent": c.parent,
                     "color": c.color} for c in CLASS_CATALOG.values()],
        "relations": [{"name": r.name, "label": r.label_uk, "description": r.description, "domain": list(r.domain),
                       "range": list(r.range), "kind": r.kind} for r in RELATION_CATALOG.values()],
    }
