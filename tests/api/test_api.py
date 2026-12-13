"""REST API: коди відповідей, валідація, фактична коректність даних, обробка помилок пошуку."""
import httpx
import pytest
from rdflib import BNode, Graph
from rdflib.namespace import OWL, RDF, RDFS

from app.services.search.providers import SerperProvider
from tests.conftest import wait_job


# ------------------------------------------------------------------ helpers
def make_ontology(client) -> dict:
    oid = client.post("/api/ontologies", json={"name": "API test", "description": "d"}).json()["id"]
    org = client.post(f"/api/ontologies/{oid}/classes", json={"label": "Організація", "name": "Organization"}).json()["id"]
    per = client.post(f"/api/ontologies/{oid}/classes", json={"label": "Особа", "name": "Person"}).json()["id"]
    ms = client.post(f"/api/ontologies/{oid}/individuals", json={"label": "Microsoft", "class_ids": [org]}).json()["id"]
    bg = client.post(f"/api/ontologies/{oid}/individuals", json={"label": "Bill Gates", "class_ids": [per]}).json()["id"]
    rel = client.post(f"/api/ontologies/{oid}/relations", json={"subject_id": ms, "predicate": "foundedBy", "object_id": bg}).json()["id"]
    return {"oid": oid, "org": org, "per": per, "ms": ms, "bg": bg, "rel": rel}


def mock_serper(client, handler):
    client.app.state.container.search.providers["serper"] = SerperProvider("TEST", client=httpx.Client(
        transport=httpx.MockTransport(handler)))


# ------------------------------------------------------------------ service endpoints
def test_health_and_docs(client):
    h = client.get("/api/health").json()
    assert h["status"] == "ok" and h["nlp_models"] == {"en": True, "uk": True}
    assert client.get("/docs").status_code == 200
    spec = client.get("/openapi.json").json()
    assert "/api/analysis" in spec["paths"] and "/api/ontologies/{oid}/export" in spec["paths"]


def test_index_and_security_headers(client):
    r = client.get("/")
    assert r.status_code == 200 and "OntoBuilder" in r.text
    assert "default-src 'self'" in r.headers["content-security-policy"]
    assert r.headers["x-content-type-options"] == "nosniff" and r.headers["x-frame-options"] == "DENY"


def test_providers_listing_reports_configuration(client):
    p = client.get("/api/providers").json()
    by = {x["name"]: x for x in p["providers"]}
    assert not by["serper"]["configured"] and by["demo"]["configured"] and by["demo"]["is_test_provider"]


# ------------------------------------------------------------------ search
@pytest.mark.parametrize("body", [{"query": ""}, {"query": "   "}, {"query": "a"}, {"query": "x" * 301},
                                  {"query": "ok query", "num_results": 0}, {"query": "ok query", "num_results": 21},
                                  {"query": "ok", "language": "de"}, {"query": "ok", "unexpected": 1}, {}])
def test_search_validation(client, body):
    r = client.post("/api/search", json=body)
    assert r.status_code == 422, r.text
    assert r.json()["error"]["code"] == "validation_error"


def test_search_without_api_key_returns_503_with_hint(client):
    r = client.post("/api/search", json={"query": "ontology", "provider": "serper"})
    assert r.status_code == 503 and ".env" in r.json()["error"]["message"]


def test_search_demo_marks_test_data(client):
    r = client.post("/api/search", json={"query": "SpaceX", "provider": "demo", "num_results": 5}).json()
    assert r["is_test_data"] and r["results"] and all(x["is_test_data"] for x in r["results"])


def test_search_with_mocked_google_results(client):
    mock_serper(client, lambda req: httpx.Response(200, json={"organic": [
        {"title": "A", "link": "https://a.example/x", "snippet": "s"},
        {"title": "A dup", "link": "https://www.a.example/x/", "snippet": "s"}]}))
    r = client.post("/api/search", json={"query": "ontology", "provider": "serper", "num_results": 5}).json()
    assert not r["is_test_data"] and len(r["results"]) == 2
    assert r["results"][1]["excluded_reason"] == "Дублікат джерела"


@pytest.mark.parametrize("status,code,http", [(429, "search_rate_limited", 429), (401, "search_not_configured", 503),
                                              (500, "search_error", 502)])
def test_search_api_errors_mapped(client, status, code, http):
    mock_serper(client, lambda req: httpx.Response(status, json={}))
    r = client.post("/api/search", json={"query": "ontology", "provider": "serper"})
    assert r.status_code == http and r.json()["error"]["code"] == code


# ------------------------------------------------------------------ analysis jobs
def test_analysis_demo_end_to_end(client):
    r = client.post("/api/analysis", json={"query": "technology companies", "provider": "demo", "num_results": 10,
                                           "name": "Tech"})
    assert r.status_code == 202 and r.json()["status"] in ("queued", "running")
    st = wait_job(client, r.json()["id"])
    assert st["status"] == "completed", st
    stats = st["result"]["stats"]
    assert stats["individuals"] > 20 and stats["semantic_relations"] > 10 and st["result"]["is_test_data"]
    o = client.get(f"/api/ontologies/{st['result']['ontology_id']}").json()
    assert o["name"] == "Tech" and o["query"] == "technology companies" and o["is_test_data"]
    names = {i["id"]: i["label"] for i in o["individuals"]}
    triples = {(names[x["subject_id"]], x["predicate"], names[x["object_id"]]) for x in o["relations"]}
    assert ("Microsoft", "foundedBy", "Bill Gates") in triples
    assert ("Satya Nadella", "worksFor", "Microsoft") in triples
    assert all(s["is_test_data"] for s in o["sources"])
    # кожен індивід посилається на джерело; кожне відношення — на існуючі індивіди
    assert all(i["source_ids"] for i in o["individuals"])
    assert all(x["subject_id"] in names and x["object_id"] in names for x in o["relations"])


def test_analysis_with_selected_sources(client):
    r = client.post("/api/analysis", json={"query": "space", "provider": "demo",
                                           "sources": [{"url": "demo://space_en", "title": "Space", "provider": "demo"}]})
    st = wait_job(client, r.json()["id"])
    assert st["status"] == "completed"
    o = client.get(f"/api/ontologies/{st['result']['ontology_id']}").json()
    assert [s["url"] for s in o["sources"]] == ["demo://space_en"]
    assert any(i["label"] == "SpaceX" for i in o["individuals"])


def test_analysis_validation_and_missing_key(client):
    assert client.post("/api/analysis", json={"query": " "}).status_code == 422
    assert client.post("/api/analysis", json={"query": "abc", "provider": "demo", "sources": []}).status_code == 422
    assert client.post("/api/analysis", json={"query": "abc", "provider": "serper"}).status_code == 503


def test_analysis_fails_gracefully_when_all_pages_unavailable(client):
    r = client.post("/api/analysis", json={"query": "x y", "provider": "demo",
                                           "sources": [{"url": "http://127.0.0.1:9/private", "title": "t"},
                                                       {"url": "demo://missing_doc", "title": "t"}]})
    st = wait_job(client, r.json()["id"])
    assert st["status"] == "failed"
    assert "Не вдалося отримати текст" in st["error"]["message"]
    assert len(st["error"]["details"]["failed"]) == 2


def test_analysis_search_rate_limit_reported_in_job(client):
    mock_serper(client, lambda req: httpx.Response(429, json={}))
    r = client.post("/api/analysis", json={"query": "ontology", "provider": "serper"})
    st = wait_job(client, r.json()["id"])
    assert st["status"] == "failed" and st["error"]["code"] == "search_rate_limited"


def test_job_not_found(client):
    assert client.get("/api/analysis/doesnotexist").status_code == 404


# ------------------------------------------------------------------ ontology CRUD
def test_crud_flow_and_status_codes(client):
    ids = make_ontology(client)
    oid = ids["oid"]
    lst = client.get("/api/ontologies").json()
    assert lst[0]["id"] == oid and lst[0]["individuals"] == 2 and lst[0]["relations"] == 1
    r = client.patch(f"/api/ontologies/{oid}", json={"name": "Renamed"})
    assert r.status_code == 200 and r.json()["name"] == "Renamed"
    assert client.patch(f"/api/ontologies/{oid}", json={"name": ""}).status_code == 422
    # класи
    assert client.post(f"/api/ontologies/{oid}/classes", json={"label": "Org", "name": "Organization"}).status_code == 409
    assert client.patch(f"/api/ontologies/{oid}/classes/{ids['org']}", json={"parent_id": ids["org"]}).status_code == 422
    # індивіди
    assert client.post(f"/api/ontologies/{oid}/individuals", json={"label": "X", "class_ids": ["nope"]}).status_code == 404
    assert client.patch(f"/api/ontologies/{oid}/individuals/{ids['ms']}", json={"class_ids": [ids['org'], ids['per']]}).status_code == 200
    o = client.get(f"/api/ontologies/{oid}").json()
    ms = next(i for i in o["individuals"] if i["id"] == ids["ms"])
    assert set(ms["class_ids"]) == {ids["org"], ids["per"]} and ms["confidence_method"] == "manual"
    # відношення
    base = f"/api/ontologies/{oid}/relations"
    assert client.post(base, json={"subject_id": ids["ms"], "predicate": "foundedBy", "object_id": ids["bg"]}).status_code == 409
    assert client.post(base, json={"subject_id": ids["ms"], "predicate": "founded by", "object_id": ids["bg"]}).status_code == 422
    assert client.post(base, json={"subject_id": ids["ms"], "predicate": "uses", "object_id": ids["ms"]}).status_code == 422
    assert client.post(base, json={"subject_id": ids["ms"], "predicate": "uses", "object_id": "ghost"}).status_code == 404
    assert client.patch(f"{base}/{ids['rel']}", json={"predicate": "relatedTo"}).status_code == 200
    rel = client.get(f"/api/ontologies/{oid}").json()["relations"][0]
    assert rel["predicate"] == "relatedTo" and rel["kind"] == "associative"
    # видалення індивіда прибирає відношення
    d = client.delete(f"/api/ontologies/{oid}/individuals/{ids['bg']}")
    assert d.status_code == 200 and d.json()["removed_relations"] == 1
    assert client.get(f"/api/ontologies/{oid}").json()["relations"] == []
    assert client.delete(f"/api/ontologies/{oid}/relations/{ids['rel']}").status_code == 404
    # видалення онтології
    assert client.delete(f"/api/ontologies/{oid}").status_code == 204
    assert client.get(f"/api/ontologies/{oid}").status_code == 404
    assert client.delete(f"/api/ontologies/{oid}").status_code == 404


def test_cross_ontology_element_access_denied(client):
    a, b = make_ontology(client), make_ontology(client)
    assert client.patch(f"/api/ontologies/{a['oid']}/individuals/{b['ms']}", json={"label": "hack"}).status_code == 404
    assert client.delete(f"/api/ontologies/{a['oid']}/classes/{b['org']}").status_code == 404


def test_xss_payload_returned_as_data_not_markup(client):
    ids = make_ontology(client)
    evil = '<img src=x onerror="alert(1)">'
    client.patch(f"/api/ontologies/{ids['oid']}/individuals/{ids['ms']}", json={"label": evil})
    r = client.get(f"/api/ontologies/{ids['oid']}")
    assert r.headers["content-type"].startswith("application/json")
    assert any(i["label"] == evil for i in r.json()["individuals"])


@pytest.mark.parametrize("fmt,parse", [("owl", "xml"), ("rdf", "xml"), ("ttl", "turtle"), ("jsonld", "json-ld")])
def test_export_formats(client, fmt, parse):
    ids = make_ontology(client)
    r = client.get(f"/api/ontologies/{ids['oid']}/export?format={fmt}")
    assert r.status_code == 200 and "attachment" in r.headers["content-disposition"]
    g = Graph().parse(data=r.content, format=parse)
    assert len(list(g.subjects(RDF.type, OWL.NamedIndividual))) == 2
    named = [c for c in g.subjects(RDF.type, OWL.Class) if not isinstance(c, BNode)]
    assert len(named) == 2  # анонімні класи — вирази owl:unionOf у domain/range
    # AUD-014: TBox — domain/range для використаної властивості та неперетинність Person/Organization
    assert any(True for _ in g.subject_objects(RDFS.domain)) and any(True for _ in g.subject_objects(RDFS.range))
    assert any(True for _ in g.subject_objects(OWL.disjointWith))


def test_export_unknown_format_and_missing(client):
    ids = make_ontology(client)
    assert client.get(f"/api/ontologies/{ids['oid']}/export?format=pdf").status_code == 422
    assert client.get("/api/ontologies/nope/export?format=owl").status_code == 404


def test_import_and_copy(client):
    ids = make_ontology(client)
    owl = client.get(f"/api/ontologies/{ids['oid']}/export?format=owl").content
    r = client.post("/api/ontologies/import", files={"file": ("x.owl", owl, "application/rdf+xml")})
    assert r.status_code == 201
    imp = client.get(f"/api/ontologies/{r.json()['id']}").json()
    assert {i["label"] for i in imp["individuals"]} == {"Microsoft", "Bill Gates"} and len(imp["relations"]) == 1
    bad = client.post("/api/ontologies/import", files={"file": ("x.owl", b"not rdf at all <", "text/plain")})
    assert bad.status_code == 422
    empty = client.post("/api/ontologies/import", files={"file": ("x.owl", b"", "text/plain")})
    assert empty.status_code == 422
    cp = client.post(f"/api/ontologies/{ids['oid']}/copy", json={"name": "Copy"})
    assert cp.status_code == 201
    c = client.get(f"/api/ontologies/{cp.json()['id']}").json()
    assert c["name"] == "Copy" and len(c["individuals"]) == 2 and c["id"] != ids["oid"]


def test_validate_endpoint(client):
    ids = make_ontology(client)
    client.post(f"/api/ontologies/{ids['oid']}/individuals", json={"label": "Lonely"})
    v = client.get(f"/api/ontologies/{ids['oid']}/validate").json()
    assert v["ok"] and any("Lonely" in w for w in v["warnings"])


def test_unknown_route_and_method(client):
    assert client.get("/api/nope").status_code == 404
    assert client.put("/api/ontologies").status_code == 405


# ------------------------------------------------------------------ AUD-011: Host і Origin
def test_foreign_host_rejected(client):
    assert client.get("/api/health", headers={"Host": "attacker.example"}).status_code == 400
    assert client.get("/api/health", headers={"Host": "127.0.0.1:8000"}).status_code == 200
    assert client.get("/api/health", headers={"Host": "[::1]:8000"}).status_code == 200


def test_cross_site_mutation_rejected(client):
    ids = make_ontology(client)
    owl = client.get(f"/api/ontologies/{ids['oid']}/export?format=owl").content
    files = {"file": ("x.owl", owl, "application/rdf+xml")}
    assert client.post("/api/ontologies/import", files=files,
                       headers={"Origin": "https://evil.example"}).status_code == 403
    assert client.post("/api/ontologies/import", files=files, headers={"Origin": "null"}).status_code == 403
    assert client.post("/api/ontologies/import", files=files,
                       headers={"Sec-Fetch-Site": "cross-site"}).status_code == 403
    assert client.post("/api/ontologies/import", files=files,
                       headers={"Origin": "http://127.0.0.1:8000"}).status_code == 201
    assert client.delete(f"/api/ontologies/{ids['oid']}", headers={"Origin": "https://evil.example"}).status_code == 403


# ------------------------------------------------------------------ AUD-017: стан задач після перезапуску
def test_job_state_survives_restart(test_settings):
    from fastapi.testclient import TestClient
    from app.controllers.jobs import Job, JobStore
    from app.database.db import Database
    from app.main import create_app
    with TestClient(create_app(test_settings)) as c:
        r = c.post("/api/analysis", json={"query": "Microsoft", "provider": "demo", "num_results": 3})
        jid = r.json()["id"]
        c.app.state.container.jobs.wait(jid)
        done = c.get(f"/api/analysis/{jid}").json()
        assert done["status"] == "completed"
    # імітація задачі, що виконувалась у момент зупинки сервера
    store = JobStore(Database(test_settings.database_path))
    store.save(Job(id="runningjob", kind="analysis", params={}, status="running", stage="fetch"))
    with TestClient(create_app(test_settings)) as c:
        again = c.get(f"/api/analysis/{jid}").json()
        assert again["status"] == "completed" and again["result"]["ontology_id"] == done["result"]["ontology_id"]
        lost = c.get("/api/analysis/runningjob").json()
        assert lost["status"] == "failed" and lost["error"]["code"] == "interrupted"
