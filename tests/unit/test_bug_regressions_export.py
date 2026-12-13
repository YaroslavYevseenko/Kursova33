"""Регресійні тести для дефектів експорту / цілісності (див. reports/bugs)."""
from rdflib import Graph

from app.models.ontology import Individual, Ontology, OntologyClass, Relation
from app.services.nlp.text_processor import TextProcessor
from app.services.ontology.ontology_exporter import OntologyExporter


def test_bug007_control_characters_do_not_break_rdf_xml():
    o = Ontology(name="Ctrl\x0c test")
    c = o.add_class(OntologyClass("Organization", "Org\x01"))
    a = o.add_individual(Individual("Acme\x0bCorp", "AcmeCorp", [c.id], aliases=["A\x1fC"]))
    b = o.add_individual(Individual("Beta", "Beta", [c.id]))
    o.add_relation(Relation(a.id, "partOf", b.id, evidence="Acme\x0bCorp is part of Beta\x00."))
    for fmt, parser in (("owl", "xml"), ("rdf", "xml"), ("ttl", "turtle"), ("jsonld", "json-ld")):
        data, _, _ = OntologyExporter().export(o, fmt)
        g = Graph().parse(data=data, format=parser)
        labels = {str(x) for x in g.objects()}
        assert "Acme Corp" in labels, fmt


def test_bug007_text_processor_strips_control_characters():
    out = TextProcessor().clean("Acme\x0bCorp was founded by John\x1fSmith in Paris in 1990.")
    assert "\x0b" not in out and "\x1f" not in out
    assert "Acme Corp was founded by John Smith in Paris in 1990." in out
