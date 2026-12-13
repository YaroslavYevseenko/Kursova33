"""Модель онтології, валідатор, RDF/OWL-експорт та імпорт."""
import json

import pytest
from rdflib import Graph, Namespace, URIRef
from rdflib.namespace import OWL, RDF, RDFS, SKOS

from app.models.errors import ValidationFailed
from app.models.ontology import (
    Individual, Ontology, OntologyClass, OntologyIntegrityError, Relation, Source, make_local_name,
)
from app.services.ontology.ontology_exporter import OntologyExporter, OntologyImporter
from app.services.ontology.ontology_validator import OntologyValidator


def sample() -> Ontology:
    o = Ontology(name="Тест", description="Опис", query="tech companies")
    org = o.add_class(OntologyClass("Organization", "Організація"))
    tech = o.add_class(OntologyClass("Technology", "Технологія"))
    sw = o.add_class(OntologyClass("Software", "Програмний продукт", parent_id=tech.id))
    per = o.add_class(OntologyClass("Person", "Особа"))
    s = Source(url="https://example.com/a", title="A")
    o.sources[s.id] = s
    ms = o.add_individual(Individual("Microsoft", "Microsoft", [org.id], ["Microsoft Corp"], confidence=0.9,
                                     confidence_method="heuristic", mention_count=3, source_ids=[s.id]))
    win = o.add_individual(Individual("Windows", "Windows", [sw.id]))
    bg = o.add_individual(Individual("Bill Gates", "BillGates", [per.id]))
    o.add_individual(Individual("Невідоме", "Nevidome", []))
    o.add_relation(Relation(win.id, "developedBy", ms.id, evidence="Microsoft developed Windows.", source_id=s.id))
    o.add_relation(Relation(ms.id, "foundedBy", bg.id))
    o.add_relation(Relation(ms.id, "relatedTo", win.id, kind="associative"))
    return o


@pytest.mark.parametrize("label,name", [("Bill Gates", "BillGates"), ("Київ", "Kyiv"), ("Львівська політехніка", "LvivskaPolitekhnika"),
                                        ("3M", "_3M"), ("!!!", "Item"), ("machine learning", "MachineLearning"),
                                        ("François Chollet", "FrancoisChollet")])
def test_local_names(label, name):
    assert make_local_name(label) == name


def test_integrity_guards():
    o = sample()
    a, b = list(o.individuals)[:2]
    with pytest.raises(OntologyIntegrityError):
        o.add_relation(Relation(a, "uses", "missing"))
    with pytest.raises(OntologyIntegrityError):
        o.add_relation(Relation(a, "uses", a))
    with pytest.raises(OntologyIntegrityError):
        o.add_individual(Individual("X", "X", ["no-such-class"]))
    with pytest.raises(OntologyIntegrityError):
        o.add_class(OntologyClass("Person", "dup"))
    n = len(o.relations)
    existing = next(r for r in o.relations.values() if r.predicate == "developedBy")
    o.add_relation(Relation(existing.subject_id, "developedBy", existing.object_id))  # дублікат → support_count++
    assert len(o.relations) == n and existing.support_count == 2


def test_remove_individual_cascades_relations():
    o = sample()
    ms = next(i for i in o.individuals.values() if i.label == "Microsoft")
    o.remove_individual(ms.id)
    assert all(ms.id not in (r.subject_id, r.object_id) for r in o.relations.values())


def test_validator_detects_problems():
    o = sample()
    assert OntologyValidator().validate(o).ok
    rep = OntologyValidator().validate(o)
    assert any("Невідоме" in w for w in rep.warnings)  # некласифікований індивід — попередження
    bad = sample()
    r = next(iter(bad.relations.values()))
    r.object_id = "ghost"
    next(iter(bad.individuals.values())).local_name = "bad name"
    list(bad.classes.values())[0].parent_id = "ghost-parent"
    errs = OntologyValidator().validate(bad).errors
    assert any("неіснуючий індивід" in e for e in errs)
    assert any("локальне ім'я" in e for e in errs)
    assert any("батьківський" in e for e in errs)


def test_validator_detects_class_cycle():
    o = Ontology(name="c")
    a = o.add_class(OntologyClass("A", "A"))
    b = o.add_class(OntologyClass("B", "B", parent_id=a.id))
    a.parent_id = b.id
    assert any("Цикл" in e for e in OntologyValidator().validate(o).errors)


@pytest.mark.parametrize("fmt,rdflib_fmt", [("owl", "xml"), ("rdf", "xml"), ("ttl", "turtle"), ("jsonld", "json-ld")])
def test_export_is_valid_rdf_with_all_elements(fmt, rdflib_fmt):
    o = sample()
    data, mime, fname = OntologyExporter().export(o, fmt)
    assert fname.endswith("." + {"owl": "owl", "rdf": "rdf", "ttl": "ttl", "jsonld": "jsonld"}[fmt])
    g = Graph().parse(data=data, format=rdflib_fmt)
    ns = Namespace(o.iri + "#")
    assert (URIRef(o.iri), RDF.type, OWL.Ontology) in g
    for c in ("Organization", "Technology", "Software", "Person"):
        assert (ns[c], RDF.type, OWL.Class) in g
    assert (ns.Software, RDFS.subClassOf, ns.Technology) in g
    assert (ns.Microsoft, RDF.type, OWL.NamedIndividual) in g
    assert (ns.Microsoft, RDF.type, ns.Organization) in g
    assert (ns.Microsoft, SKOS.altLabel, None) in g
    assert (ns.Windows, ns.developedBy, ns.Microsoft) in g
    assert (ns.Microsoft, ns.foundedBy, ns.BillGates) in g
    assert (ns.developedBy, RDF.type, OWL.ObjectProperty) in g
    assert (ns.relatedTo, RDF.type, OWL.SymmetricProperty) in g
    # некласифікований індивід — без rdf:type класу, лише NamedIndividual
    types = set(g.objects(ns.Nevidome, RDF.type))
    assert types == {OWL.NamedIndividual}
    # жодне відношення не втрачено при експорті
    obj_triples = [(s, p, o_) for s, p, o_ in g if str(p).startswith(o.iri + "#") and isinstance(o_, URIRef)
                   and (o_, RDF.type, OWL.NamedIndividual) in g]
    assert len(obj_triples) == len(o.relations)


def test_export_rejects_broken_ontology():
    o = sample()
    next(iter(o.relations.values())).subject_id = "ghost"
    with pytest.raises(ValidationFailed):
        OntologyExporter().export(o, "owl")
    with pytest.raises(ValidationFailed):
        OntologyExporter().export(sample(), "docx")


def test_round_trip_import_preserves_structure():
    o = sample()
    data, _, _ = OntologyExporter().export(o, "owl")
    back = OntologyImporter().parse(data, filename="x.owl")
    assert back.id != o.id
    assert back.name == o.name and back.query == o.query
    assert sorted(c.name for c in back.classes.values()) == sorted(c.name for c in o.classes.values())
    assert sorted(i.label for i in back.individuals.values()) == sorted(i.label for i in o.individuals.values())
    key = lambda ont: sorted((ont.individuals[r.subject_id].label, r.predicate, ont.individuals[r.object_id].label, r.kind)
                             for r in ont.relations.values())
    assert key(back) == key(o)
    sw = back.class_by_name("Software")
    assert back.classes[sw.parent_id].name == "Technology"
    ms = next(i for i in back.individuals.values() if i.label == "Microsoft")
    assert ms.aliases == ["Microsoft Corp"] and ms.confidence == pytest.approx(0.9)
    win = next(r for r in back.relations.values() if r.predicate == "developedBy")
    assert win.evidence == "Microsoft developed Windows." and win.source_id in back.sources


def test_import_garbage_rejected():
    with pytest.raises(ValidationFailed):
        OntologyImporter().parse(b"<not rdf", filename="a.owl")
    with pytest.raises(ValidationFailed):
        OntologyImporter().parse(json.dumps({"a": 1}).encode() + b"{{", filename="a.ttl")


def test_owl_loadable_by_owlready2(tmp_path):
    owlready2 = pytest.importorskip("owlready2")
    data, _, _ = OntologyExporter().export(sample(), "owl")
    f = tmp_path / "t.owl"
    f.write_bytes(data)
    world = owlready2.World()
    onto = world.get_ontology(str(f)).load()
    assert {c.name for c in onto.classes()} >= {"Organization", "Software", "Person"}
    ms = onto.search_one(iri="*#Microsoft")
    assert ms is not None and "Organization" in {c.name for c in ms.is_a}
    assert {p.name for p in onto.object_properties()} >= {"developedBy", "foundedBy"}
