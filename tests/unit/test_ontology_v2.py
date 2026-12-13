"""Онтологічний рівень версії 2.0: відбір індивідів (AUD-006), впевненість (AUD-015), TBox (AUD-014),
рівні валідації, повний round-trip імпорту (AUD-013)."""
from datetime import datetime, timezone

from rdflib import Graph
from rdflib.namespace import OWL, RDF, RDFS

from app.models.ontology import Individual, Ontology, OntologyClass, Relation, Source
from app.models.vocabulary import disjoint
from app.services.nlp.entity_extractor import EntityCluster, Mention
from app.services.ontology.ontology_builder import OntologyBuilder
from app.services.ontology.ontology_exporter import OntologyExporter, OntologyImporter
from app.services.ontology.ontology_validator import OntologyValidator
from app.services.ontology.relation_extractor import RelationCandidate
from app.services.search.base import SourceDocument


def cluster(i, label, cls, n, src="u1"):
    ms = [Mention(text=label, key=label.lower(), lang="en", source_id=src, kind="ner", ner_label=None, span=None)
          for _ in range(n)]
    return EntityCluster(id=i, key=label.lower(), mentions=ms, label=label, class_name=cls)


def rel(s, p, o, conf=0.75, kind="semantic"):
    return RelationCandidate(subject=s, predicate=p, object=o, kind=kind, method="path", evidence=f"{s.label} … {o.label}",
                             source_id="u1", confidence=conf)


# ------------------------------------------------------------------ AUD-006
def test_selection_keeps_relation_endpoints_over_frequent_isolated():
    frequent = [cluster(i, f"Frequent{i}", "Organization", 50 - i) for i in range(5)]
    a, b = cluster(10, "Rare Person", "Person", 1), cluster(11, "Rare Org", "Organization", 1)
    chosen = OntologyBuilder.select(frequent + [a, b], [rel(a, "worksFor", b)], limit=4)
    ids = {c.id for c in chosen}
    assert {10, 11} <= ids and len(ids) == 4
    assert {0, 1} <= ids  # решту місць займають найчастіші


def test_selection_prefers_confident_relations_and_ignores_associative():
    cs = [cluster(i, f"E{i}", "Organization", 1) for i in range(6)]
    rels = [rel(cs[0], "partOf", cs[1], conf=0.4), rel(cs[2], "partOf", cs[3], conf=0.9),
            rel(cs[4], "relatedTo", cs[5], conf=None, kind="associative")]
    chosen = {c.id for c in OntologyBuilder.select(cs, rels, limit=2)}
    assert chosen == {2, 3}


def test_builder_passes_confidence_and_reports_drops():
    a, b, c = cluster(1, "Bill Gates", "Person", 3), cluster(2, "Microsoft", "Organization", 9), cluster(3, "X", None, 9)
    docs = [SourceDocument(url="u1", title="t", snippet="", provider="test", status="ok")]
    ont, stats = OntologyBuilder().build(name="n", description="", query="q", base_iri="http://e.org/o/",
                                         provider="test", documents=docs, clusters=[a, b, c],
                                         relations=[rel(b, "foundedBy", a, conf=0.82)], max_individuals=2)
    r = next(iter(ont.relations.values()))
    assert r.confidence == 0.82
    assert stats["individuals_dropped_by_limit"] == 1 and stats["semantic_relations_dropped"] == 0
    assert stats["isolated_individuals"] == 0


# ------------------------------------------------------------------ валідатор
def small_ontology():
    ont = Ontology(name="t", base_iri="http://e.org/o/")
    person = ont.add_class(OntologyClass(name="Person", label="Особа"))
    org = ont.add_class(OntologyClass(name="Organization", label="Організація"))
    loc = ont.add_class(OntologyClass(name="Location", label="Локація"))
    src = Source(url="https://example.org/a", title="A")
    ont.sources[src.id] = src
    ind = {}
    for label, cid in [("Ann", person.id), ("Acme", org.id), ("Kyiv", loc.id), ("Ukraine", loc.id), ("Europe", loc.id)]:
        ind[label] = ont.add_individual(Individual(label=label, local_name=label, class_ids=[cid], source_ids=[src.id]))
    return ont, ind, src, (person, org, loc)


def test_validator_levels():
    ont, ind, src, (person, org, loc) = small_ontology()
    v = OntologyValidator()
    ont.add_relation(Relation(ind["Ann"].id, "worksFor", ind["Acme"].id, evidence="Ann works for Acme.", source_id=src.id,
                              confidence=0.8))
    assert v.validate(ont).issues == []

    ont.add_relation(Relation(ind["Kyiv"].id, "worksFor", ind["Acme"].id, confidence=0.3))  # domain, без доказу
    for a, b in (("Kyiv", "Ukraine"), ("Ukraine", "Europe"), ("Europe", "Kyiv")):
        ont.add_relation(Relation(ind[a].id, "locatedIn", ind[b].id, evidence="e", source_id=src.id, confidence=0.8))
    ind["Ann"].class_ids.append(loc.id)  # Person ∩ Location
    rep = v.validate(ont)
    assert rep.ok  # логічні та фактичні проблеми — попередження, не помилки
    msgs = " | ".join(rep.warnings)
    assert "domain" in msgs and "неперетинних" in msgs and "Цикл транзитивної" in msgs
    assert "речення-доказу" in msgs and "Низька впевненість" in msgs
    assert {i.level for i in rep.issues} == {"logical", "factual"}


def test_validator_reverse_contradiction_and_structural_error():
    ont, ind, src, _ = small_ontology()
    ont.add_relation(Relation(ind["Kyiv"].id, "locatedIn", ind["Ukraine"].id, evidence="e", source_id=src.id))
    ont.add_relation(Relation(ind["Ukraine"].id, "locatedIn", ind["Kyiv"].id, evidence="e", source_id=src.id))
    assert any("Взаємовиключні" in w for w in OntologyValidator().validate(ont).warnings)
    ont.relations[next(iter(ont.relations))].confidence = 1.5
    rep = OntologyValidator().validate(ont)
    assert not rep.ok and rep.issues[0].level == "structural"


def test_disjointness_respects_hierarchy():
    assert disjoint("Person", "Location") and disjoint("Software", "Person")
    assert not disjoint("Organization", "Location") and not disjoint("Software", "Technology")


# ------------------------------------------------------------------ TBox і round-trip
def test_export_tbox_and_full_roundtrip():
    ont, ind, src, _ = small_ontology()
    failed = Source(url="https://down.example/x", title="Down", status="failed", error="HTTP 503", language="uk")
    ont.sources[failed.id] = failed
    ont.created_at = datetime(2026, 1, 2, 3, 4, 5, tzinfo=timezone.utc)
    ont.add_relation(Relation(ind["Ann"].id, "worksFor", ind["Acme"].id, evidence="e", source_id=src.id, confidence=0.75))
    ont.add_relation(Relation(ind["Kyiv"].id, "locatedIn", ind["Ukraine"].id, evidence="e", source_id=src.id))
    data, _, _ = OntologyExporter().export(ont, "ttl")
    g = Graph().parse(data=data, format="turtle")
    ns = ont.iri + "#"
    from rdflib import URIRef
    assert (URIRef(ns + "locatedIn"), RDF.type, OWL.TransitiveProperty) in g
    assert (URIRef(ns + "worksFor"), RDFS.domain, URIRef(ns + "Person")) in g
    assert (URIRef(ns + "worksFor"), RDFS.range, URIRef(ns + "Organization")) in g
    assert (URIRef(ns + "Location"), OWL.disjointWith, URIRef(ns + "Person")) in g

    back = OntologyImporter().parse(data, "turtle")
    assert back.created_at == ont.created_at
    by_url = {s.url: s for s in back.sources.values()}
    assert by_url["https://down.example/x"].status == "failed" and by_url["https://down.example/x"].error == "HTTP 503"
    assert by_url["https://example.org/a"].title == "A"
    assert {r.confidence for r in back.relations.values()} == {0.75, None}
    assert {c.name for c in back.classes.values()} == {"Person", "Organization", "Location"}
