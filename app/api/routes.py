"""API Controller — REST-ендпоінти (HTTP/JSON)."""
from __future__ import annotations

from typing import Literal

from fastapi import APIRouter, Depends, File, Query, Response, UploadFile, status
from fastapi.responses import JSONResponse

from app.api.container import Container, get_container
from app.config import APP_VERSION
from app.controllers.ontology_controller import AnalysisParams
from app.models.errors import NotFoundError, ValidationFailed
from app.schemas.api import (
    AnalysisRequest, ClassCreate, ClassUpdate, CreatedOut, IndividualCreate, IndividualUpdate, JobOut,
    OntologyCopy, OntologyCreate, OntologyUpdate, RelationCreate, RelationUpdate, SearchRequest, SearchResponse,
    ontology_to_dict, vocabulary_dict,
)
from app.services.nlp.nlp_models import registry
from app.services.search.base import SearchResult

router = APIRouter(prefix="/api")
C = Depends(get_container)
MAX_IMPORT_BYTES = 10_000_000


# ------------------------------------------------------------------ службові
@router.get("/health", tags=["service"])
def health(c: Container = C):
    return {"status": "ok", "version": APP_VERSION, "nlp_models": registry.available(), "nlp": registry.status(),
            "default_provider": c.search.default_provider_name()}


@router.get("/providers", tags=["search"])
def providers(c: Container = C):
    return {"default": c.search.default_provider_name(), "providers": c.search.describe_providers()}


@router.get("/vocabulary", tags=["ontologies"])
def vocabulary():
    return vocabulary_dict()


# ------------------------------------------------------------------ пошук та аналіз
@router.post("/search", response_model=SearchResponse, tags=["search"])
def search(req: SearchRequest, c: Container = C):
    results = c.controller.search(req.query, req.num_results, req.provider, req.language, req.exclude_domains)
    provider = c.search.get_provider(req.provider)
    return {"query": req.query, "provider": provider.name, "is_test_data": provider.is_test_provider,
            "results": [r.as_dict() for r in results]}


@router.post("/analysis", response_model=JobOut, status_code=status.HTTP_202_ACCEPTED, tags=["analysis"])
def start_analysis(req: AnalysisRequest, c: Container = C):
    selected = None
    if req.sources is not None:
        selected = [SearchResult(title=s.title, url=s.url, snippet=s.snippet, rank=s.rank or i + 1,
                                 provider=s.provider or (req.provider or ""),
                                 is_test_data=s.is_test_data or s.url.startswith("demo://"))
                    for i, s in enumerate(req.sources)]
    job = c.controller.start_analysis(AnalysisParams(
        query=req.query, num_results=req.num_results, provider=req.provider, language=req.language, name=req.name,
        description=req.description, selected=selected, exclude_domains=req.exclude_domains,
        include_associative=req.include_associative, max_individuals=req.max_individuals))
    return job.snapshot()


@router.get("/analysis/{job_id}", response_model=JobOut, tags=["analysis"])
def get_job(job_id: str, c: Container = C):
    job = c.jobs.get(job_id)
    if job is None:
        raise NotFoundError("Задачу не знайдено")
    return job.snapshot()


@router.post("/analysis/{job_id}/cancel", response_model=JobOut, tags=["analysis"])
def cancel_job(job_id: str, c: Container = C):
    job = c.jobs.cancel(job_id)
    if job is None:
        raise NotFoundError("Задачу не знайдено")
    return job.snapshot()


# ------------------------------------------------------------------ онтології
@router.get("/ontologies", tags=["ontologies"])
def list_ontologies(c: Container = C):
    return c.manager.list()


@router.post("/ontologies", response_model=CreatedOut, status_code=201, tags=["ontologies"])
def create_ontology(req: OntologyCreate, c: Container = C):
    return {"id": c.manager.create_empty(req.name, req.description, c.settings.base_iri)}


@router.post("/ontologies/import", response_model=CreatedOut, status_code=201, tags=["ontologies"])
async def import_ontology(file: UploadFile = File(...), c: Container = C):
    data = await file.read(MAX_IMPORT_BYTES + 1)
    if len(data) > MAX_IMPORT_BYTES:
        raise ValidationFailed("Файл занадто великий (максимум 10 МБ)")
    return {"id": c.manager.import_file(data, file.filename or "", c.settings.base_iri)}


@router.get("/ontologies/{oid}", tags=["ontologies"])
def get_ontology(oid: str, c: Container = C):
    return ontology_to_dict(c.manager.load(oid))


@router.patch("/ontologies/{oid}", tags=["ontologies"])
def update_ontology(oid: str, req: OntologyUpdate, c: Container = C):
    c.manager.update_meta(oid, req.name, req.description)
    return ontology_to_dict(c.manager.load(oid))


@router.delete("/ontologies/{oid}", status_code=204, tags=["ontologies"])
def delete_ontology(oid: str, c: Container = C):
    c.manager.delete(oid)
    return Response(status_code=204)


@router.post("/ontologies/{oid}/copy", response_model=CreatedOut, status_code=201, tags=["ontologies"])
def copy_ontology(oid: str, req: OntologyCopy, c: Container = C):
    return {"id": c.manager.duplicate(oid, req.name)}


@router.get("/ontologies/{oid}/validate", tags=["ontologies"])
def validate_ontology(oid: str, c: Container = C):
    return c.manager.validate(oid)


@router.get("/ontologies/{oid}/export", tags=["export"])
def export_ontology(oid: str, format: Literal["owl", "rdf", "ttl", "jsonld"] = Query("owl"), c: Container = C):
    data, mime, filename = c.manager.export(oid, format)
    return Response(content=data, media_type=f"{mime}; charset=utf-8",
                    headers={"Content-Disposition": f'attachment; filename="{filename}"'})


# ------------------------------------------------------------------ класи
@router.post("/ontologies/{oid}/classes", response_model=CreatedOut, status_code=201, tags=["classes"])
def create_class(oid: str, req: ClassCreate, c: Container = C):
    return {"id": c.manager.create_class(oid, req.label, req.name, req.description, req.parent_id)}


@router.patch("/ontologies/{oid}/classes/{cid}", tags=["classes"])
def update_class(oid: str, cid: str, req: ClassUpdate, c: Container = C):
    c.manager.update_class(oid, cid, req.label, req.description, req.parent_id, "parent_id" in req.model_fields_set)
    return {"ok": True}


@router.delete("/ontologies/{oid}/classes/{cid}", status_code=204, tags=["classes"])
def delete_class(oid: str, cid: str, c: Container = C):
    c.manager.delete_class(oid, cid)
    return Response(status_code=204)


# ------------------------------------------------------------------ індивіди
@router.post("/ontologies/{oid}/individuals", response_model=CreatedOut, status_code=201, tags=["individuals"])
def create_individual(oid: str, req: IndividualCreate, c: Container = C):
    return {"id": c.manager.create_individual(oid, req.label, req.class_ids, req.description, req.aliases)}


@router.patch("/ontologies/{oid}/individuals/{iid}", tags=["individuals"])
def update_individual(oid: str, iid: str, req: IndividualUpdate, c: Container = C):
    c.manager.update_individual(oid, iid, req.label, req.description, req.aliases, req.class_ids)
    return {"ok": True}


@router.delete("/ontologies/{oid}/individuals/{iid}", tags=["individuals"])
def delete_individual(oid: str, iid: str, c: Container = C):
    removed = c.manager.delete_individual(oid, iid)
    return JSONResponse({"ok": True, "removed_relations": removed})


# ------------------------------------------------------------------ відношення
@router.post("/ontologies/{oid}/relations", response_model=CreatedOut, status_code=201, tags=["relations"])
def create_relation(oid: str, req: RelationCreate, c: Container = C):
    return {"id": c.manager.create_relation(oid, req.subject_id, req.predicate, req.object_id, req.evidence)}


@router.patch("/ontologies/{oid}/relations/{rid}", tags=["relations"])
def update_relation(oid: str, rid: str, req: RelationUpdate, c: Container = C):
    c.manager.update_relation(oid, rid, req.subject_id, req.predicate, req.object_id)
    return {"ok": True}


@router.delete("/ontologies/{oid}/relations/{rid}", status_code=204, tags=["relations"])
def delete_relation(oid: str, rid: str, c: Container = C):
    c.manager.delete_relation(oid, rid)
    return Response(status_code=204)
