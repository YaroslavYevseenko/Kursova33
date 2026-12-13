"""OntologyExporter / OntologyImporter — серіалізація онтології в RDF/OWL засобами RDFLib.

Структура експорту (сумісна з Protégé):
  * owl:Ontology з rdfs:label, rdfs:comment, dcterms:created/modified, onto:searchQuery;
  * класи — owl:Class (+ rdfs:subClassOf, owl:disjointWith для неперетинних класів каталогу);
  * типи відношень — owl:ObjectProperty з rdfs:domain/rdfs:range (owl:unionOf класів каталогу, присутніх в
    онтології), owl:TransitiveProperty (locatedIn, partOf), owl:SymmetricProperty (relatedTo);
  * усі джерела (зокрема недоступні/пропущені) — onto:consultedSource з назвою, статусом, мовою, датою отримання;
  * індивіди — owl:NamedIndividual + rdf:type <Клас>, rdfs:label, skos:altLabel, dcterms:source;
  * відношення — трійки <s> <p> <o> та owl:Axiom з анотаціями походження (evidence, джерело, метод).
"""
from __future__ import annotations

import re

from rdflib import BNode, Graph, Literal, Namespace, URIRef
from rdflib.collection import Collection
from rdflib.namespace import DCTERMS, OWL, RDF, RDFS, SKOS, XSD

from app.models.errors import ValidationFailed
from app.models.ontology import Individual, Ontology, OntologyClass, Relation, Source, make_local_name, new_id
from app.models.vocabulary import DISJOINT_PAIRS, RELATION_CATALOG
from app.services.ontology.ontology_validator import NCNAME_RE, OntologyValidator

# Простір імен для власних анотаційних властивостей застосунку
ONTO = Namespace("http://example.org/ontology-builder/vocab#")

# BUG-007: символи, заборонені в XML 1.0 (керівні U+0000-U+001F, крім TAB/LF/CR, та U+FFFE/U+FFFF)
XML_ILLEGAL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\ufffe\uffff]")


def xml_safe(text: str) -> str:
    return XML_ILLEGAL_RE.sub(" ", text)


FORMATS = {
    "owl": ("xml", "application/rdf+xml", "owl"),
    "rdf": ("xml", "application/rdf+xml", "rdf"),
    "ttl": ("turtle", "text/turtle", "ttl"),
    "jsonld": ("json-ld", "application/ld+json", "jsonld"),
}


class OntologyExporter:
    def __init__(self, validator: OntologyValidator | None = None):
        self.validator = validator or OntologyValidator()

    def to_graph(self, ont: Ontology) -> Graph:
        report = self.validator.validate(ont)
        if not report.ok:
            raise ValidationFailed("Онтологія не пройшла перевірку цілісності", {"errors": report.errors})

        ns = Namespace(ont.iri + "#")
        g = Graph()
        g.bind("owl", OWL)
        g.bind("rdfs", RDFS)
        g.bind("skos", SKOS)
        g.bind("dcterms", DCTERMS)
        g.bind("onto", ONTO)
        g.bind("", ns)

        o = URIRef(ont.iri)
        g.add((o, RDF.type, OWL.Ontology))
        g.add((o, RDFS.label, Literal(ont.name)))
        if ont.description:
            g.add((o, RDFS.comment, Literal(ont.description)))
        g.add((o, DCTERMS.identifier, Literal(ont.id)))
        g.add((o, DCTERMS.created, Literal(ont.created_at.isoformat(), datatype=XSD.dateTime)))
        g.add((o, DCTERMS.modified, Literal(ont.updated_at.isoformat(), datatype=XSD.dateTime)))
        if ont.query:
            g.add((o, ONTO.searchQuery, Literal(ont.query)))
        if ont.provider:
            g.add((o, ONTO.searchProvider, Literal(ont.provider)))
        if ont.is_test_data:
            g.add((o, ONTO.isTestData, Literal(True)))

        for ap, label in [(ONTO.searchQuery, "search query"), (ONTO.searchProvider, "search provider"),
                          (ONTO.isTestData, "built from test data"), (ONTO.confidence, "confidence"),
                          (ONTO.confidenceMethod, "confidence method"), (ONTO.relationKind, "relation kind"),
                          (ONTO.evidence, "evidence sentence"), (ONTO.extractionMethod, "extraction method"),
                          (ONTO.mentionCount, "mention count"), (ONTO.supportCount, "support count"),
                          (ONTO.consultedSource, "consulted source"), (ONTO.sourceStatus, "source status"),
                          (ONTO.sourceLanguage, "source language"), (ONTO.sourceError, "source error"),
                          (ONTO.sourceProvider, "source provider"), (ONTO.retrievedAt, "retrieved at"),
                          (ONTO.sourceUrl, "source URL")]:
            g.add((ap, RDF.type, OWL.AnnotationProperty))
            g.add((ap, RDFS.label, Literal(label, lang="en")))
        for ap in (DCTERMS.source, DCTERMS.created, DCTERMS.modified, DCTERMS.identifier, DCTERMS.title,
                   SKOS.altLabel):
            g.add((ap, RDF.type, OWL.AnnotationProperty))

        for c in ont.classes.values():
            cu = ns[c.name]
            g.add((cu, RDF.type, OWL.Class))
            g.add((cu, RDFS.label, Literal(c.label)))
            if c.description:
                g.add((cu, RDFS.comment, Literal(c.description)))
            if c.parent_id:
                g.add((cu, RDFS.subClassOf, ns[ont.classes[c.parent_id].name]))

        # AUD-014: неперетинність — лише для класів каталогу, присутніх в онтології
        present = {c.name for c in ont.classes.values()}
        for pair in sorted(DISJOINT_PAIRS, key=sorted):
            a, b = sorted(pair)
            if a in present and b in present:
                g.add((ns[a], OWL.disjointWith, ns[b]))

        def class_expr(names: list[str]):
            if len(names) == 1:
                return ns[names[0]]
            node, members = BNode(), BNode()
            g.add((node, RDF.type, OWL.Class))
            Collection(g, members, [ns[n] for n in names])
            g.add((node, OWL.unionOf, members))
            return node

        for pred in sorted({r.predicate for r in ont.relations.values()}):
            pu = ns[pred]
            g.add((pu, RDF.type, OWL.ObjectProperty))
            spec = RELATION_CATALOG.get(pred)
            g.add((pu, RDFS.label, Literal(spec.label_uk if spec else pred, lang="uk" if spec else None)))
            if spec:
                g.add((pu, RDFS.comment, Literal(spec.description, lang="uk")))
                g.add((pu, ONTO.relationKind, Literal(spec.kind)))
                if spec.symmetric:
                    g.add((pu, RDF.type, OWL.SymmetricProperty))
                if spec.transitive:
                    g.add((pu, RDF.type, OWL.TransitiveProperty))
                # domain/range обмежено класами, присутніми в онтології (щоб не вводити порожніх класів);
                # якщо жоден клас області визначення не присутній, аксіома не додається
                for axiom, allowed in ((RDFS.domain, spec.domain), (RDFS.range, spec.range)):
                    names = [n for n in allowed if n in present]
                    if names:
                        g.add((pu, axiom, class_expr(names)))

        for src in ont.sources.values():
            ref = URIRef(src.url) if _safe_uri(src.url) else Literal(src.url)
            if src.status == "ok":
                g.add((o, DCTERMS.source, ref))
            # AUD-013: усі джерела, зокрема недоступні, з метаданими (для повного відновлення під час імпорту)
            node = BNode()
            g.add((o, ONTO.consultedSource, node))
            g.add((node, ONTO.sourceUrl, Literal(src.url)))
            g.add((node, ONTO.sourceStatus, Literal(src.status)))
            if src.title:
                g.add((node, DCTERMS.title, Literal(src.title)))
            if src.language:
                g.add((node, ONTO.sourceLanguage, Literal(src.language)))
            if src.error:
                g.add((node, ONTO.sourceError, Literal(src.error[:500])))
            if src.provider:
                g.add((node, ONTO.sourceProvider, Literal(src.provider)))
            if src.is_test_data:
                g.add((node, ONTO.isTestData, Literal(True)))
            g.add((node, ONTO.retrievedAt, Literal(src.retrieved_at.isoformat(), datatype=XSD.dateTime)))

        for ind in ont.individuals.values():
            iu = ns[ind.local_name]
            g.add((iu, RDF.type, OWL.NamedIndividual))
            for cid in ind.class_ids:
                g.add((iu, RDF.type, ns[ont.classes[cid].name]))
            g.add((iu, RDFS.label, Literal(ind.label)))
            for a in ind.aliases:
                g.add((iu, SKOS.altLabel, Literal(a)))
            if ind.description:
                g.add((iu, RDFS.comment, Literal(ind.description)))
            if ind.confidence is not None:
                g.add((iu, ONTO.confidence, Literal(round(ind.confidence, 4), datatype=XSD.decimal)))
            if ind.confidence_method:
                g.add((iu, ONTO.confidenceMethod, Literal(ind.confidence_method)))
            if ind.mention_count:
                g.add((iu, ONTO.mentionCount, Literal(ind.mention_count, datatype=XSD.integer)))
            for sid in ind.source_ids:
                src = ont.sources[sid]
                g.add((iu, DCTERMS.source, URIRef(src.url) if _safe_uri(src.url) else Literal(src.url)))

        for r in ont.relations.values():
            s = ns[ont.individuals[r.subject_id].local_name]
            p = ns[r.predicate]
            ob = ns[ont.individuals[r.object_id].local_name]
            g.add((s, p, ob))
            ax = BNode()
            g.add((ax, RDF.type, OWL.Axiom))
            g.add((ax, OWL.annotatedSource, s))
            g.add((ax, OWL.annotatedProperty, p))
            g.add((ax, OWL.annotatedTarget, ob))
            g.add((ax, ONTO.relationKind, Literal(r.kind)))
            g.add((ax, ONTO.supportCount, Literal(r.support_count, datatype=XSD.integer)))
            if r.method:
                g.add((ax, ONTO.extractionMethod, Literal(r.method)))
            if r.evidence:
                g.add((ax, ONTO.evidence, Literal(r.evidence[:1000])))
            if r.confidence is not None:
                g.add((ax, ONTO.confidence, Literal(round(r.confidence, 4), datatype=XSD.decimal)))
            if r.source_id and r.source_id in ont.sources:
                url = ont.sources[r.source_id].url
                g.add((ax, DCTERMS.source, URIRef(url) if _safe_uri(url) else Literal(url)))
        return self._sanitize(g)

    @staticmethod
    def _sanitize(g: Graph) -> Graph:
        """BUG-007: замінює недопустимі в XML символи в рядкових літералах (для коректного RDF/XML)."""
        bad = [(s, p, o) for s, p, o in g if isinstance(o, Literal) and isinstance(o.value, str)
               and XML_ILLEGAL_RE.search(str(o))]
        for s, p, o in bad:
            g.remove((s, p, o))
            g.add((s, p, Literal(xml_safe(str(o)), lang=o.language, datatype=o.datatype)))
        return g

    def export(self, ont: Ontology, fmt: str) -> tuple[bytes, str, str]:
        if fmt not in FORMATS:
            raise ValidationFailed(f"Непідтримуваний формат '{fmt}'. Доступні: {', '.join(FORMATS)}")
        rdflib_fmt, mime, ext = FORMATS[fmt]
        data = self.to_graph(ont).serialize(format=rdflib_fmt, encoding="utf-8")
        filename = f"{make_local_name(ont.name) or 'ontology'}.{ext}"
        return data, mime, filename


def _parse_dt(text: str):
    from datetime import datetime, timezone
    dt = datetime.fromisoformat(text.replace("Z", "+00:00"))
    return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)


def _safe_uri(url: str) -> bool:
    return url.startswith(("http://", "https://")) and not any(ch in url for ch in ' <>"{}|\\^`')


class OntologyImporter:
    """Завантаження онтології з файлу RDF/OWL (зворотна операція до експорту)."""

    def parse(self, data: bytes, fmt: str | None = None, filename: str = "", base_iri: str = "") -> Ontology:
        if fmt is None:
            ext = filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
            fmt = {"owl": "xml", "rdf": "xml", "xml": "xml", "ttl": "turtle", "jsonld": "json-ld",
                   "json": "json-ld", "nt": "nt"}.get(ext)
        g = Graph()
        try:
            g.parse(data=data, format=fmt or "xml")
        except Exception as exc:  # noqa: BLE001 — будь-яка помилка парсера означає некоректний файл
            raise ValidationFailed(f"Не вдалося прочитати RDF/OWL-файл: {exc}") from exc

        onto_nodes = list(g.subjects(RDF.type, OWL.Ontology))
        onode = onto_nodes[0] if onto_nodes else None
        name = str(g.value(onode, RDFS.label) or "") if onode is not None else ""
        ont = Ontology(name=name or (filename or "Імпортована онтологія"),
                       description=str(g.value(onode, RDFS.comment) or "") if onode is not None else "",
                       query=str(g.value(onode, ONTO.searchQuery) or "") if onode is not None else "",
                       provider=str(g.value(onode, ONTO.searchProvider) or "import") if onode is not None else "import",
                       is_test_data=bool(onode is not None and g.value(onode, ONTO.isTestData)),
                       base_iri=base_iri or "http://example.org/ontology/")

        def local(u: URIRef) -> str:
            s = str(u)
            for sep in ("#", "/"):
                if sep in s:
                    s = s.rsplit(sep, 1)[-1]
            return s if NCNAME_RE.match(s or "") else make_local_name(s)

        taken: set[str] = set()
        cls_by_uri: dict[URIRef, OntologyClass] = {}
        for cu in set(g.subjects(RDF.type, OWL.Class)):
            if not isinstance(cu, URIRef):
                continue
            nm = ont.unique_local_name(local(cu), taken)
            taken.add(nm)
            c = OntologyClass(name=nm, label=str(g.value(cu, RDFS.label) or nm),
                              description=str(g.value(cu, RDFS.comment) or ""), origin="imported")
            cls_by_uri[cu] = c
            ont.classes[c.id] = c
        for cu, c in cls_by_uri.items():
            parent = g.value(cu, RDFS.subClassOf)
            if parent in cls_by_uri:
                c.parent_id = cls_by_uri[parent].id

        src_by_url: dict[str, Source] = {}
        if onode is not None:
            created = g.value(onode, DCTERMS.created)
            if created is not None:
                try:
                    ont.created_at = _parse_dt(str(created))
                except ValueError:
                    pass
            # AUD-013: джерела рівня онтології з метаданими (зокрема недоступні)
            for node in g.objects(onode, ONTO.consultedSource):
                url = str(g.value(node, ONTO.sourceUrl) or "")
                if not url or url in src_by_url:
                    continue
                src = Source(url=url, title=str(g.value(node, DCTERMS.title) or ""),
                             provider=str(g.value(node, ONTO.sourceProvider) or ont.provider),
                             language=str(g.value(node, ONTO.sourceLanguage)) if g.value(node, ONTO.sourceLanguage) else None,
                             status=str(g.value(node, ONTO.sourceStatus) or "ok"),
                             error=str(g.value(node, ONTO.sourceError)) if g.value(node, ONTO.sourceError) else None,
                             is_test_data=bool(g.value(node, ONTO.isTestData)))
                ret = g.value(node, ONTO.retrievedAt)
                if ret is not None:
                    try:
                        src.retrieved_at = _parse_dt(str(ret))
                    except ValueError:
                        pass
                src_by_url[url] = src
                ont.sources[src.id] = src
            # файли попередніх версій: лише dcterms:source на рівні онтології
            for ref in g.objects(onode, DCTERMS.source):
                url = str(ref)
                if url not in src_by_url:
                    src_by_url[url] = Source(url=url, provider=ont.provider)
                    ont.sources[src_by_url[url].id] = src_by_url[url]

        def source_for(url: str) -> Source:
            if url not in src_by_url:
                src_by_url[url] = Source(url=url, provider=ont.provider)
                ont.sources[src_by_url[url].id] = src_by_url[url]
            return src_by_url[url]

        ind_by_uri: dict[URIRef, Individual] = {}
        for iu in set(g.subjects(RDF.type, OWL.NamedIndividual)):
            if not isinstance(iu, URIRef):
                continue
            nm = ont.unique_local_name(local(iu), taken)
            taken.add(nm)
            conf = g.value(iu, ONTO.confidence)
            ind = Individual(
                label=str(g.value(iu, RDFS.label) or nm), local_name=nm,
                class_ids=[cls_by_uri[t].id for t in g.objects(iu, RDF.type) if t in cls_by_uri],
                aliases=sorted(str(a) for a in g.objects(iu, SKOS.altLabel)),
                description=str(g.value(iu, RDFS.comment) or ""),
                confidence=float(conf) if conf is not None else None,
                confidence_method=str(g.value(iu, ONTO.confidenceMethod)) if g.value(iu, ONTO.confidenceMethod) else None,
                mention_count=int(g.value(iu, ONTO.mentionCount) or 0),
                source_ids=[source_for(str(s)).id for s in g.objects(iu, DCTERMS.source)],
                origin="imported")
            ind_by_uri[iu] = ind
            ont.individuals[ind.id] = ind

        # анотації аксіом (походження відношень)
        axioms = {}
        for ax in g.subjects(RDF.type, OWL.Axiom):
            key = (g.value(ax, OWL.annotatedSource), g.value(ax, OWL.annotatedProperty), g.value(ax, OWL.annotatedTarget))
            axioms[key] = ax

        for s, p, o in g:
            if s in ind_by_uri and o in ind_by_uri and p != RDF.type:
                pred = local(p)
                if not pred or not pred[0].islower():
                    pred = pred[:1].lower() + pred[1:]
                ax = axioms.get((s, p, o))
                kind = str(g.value(ax, ONTO.relationKind)) if ax is not None and g.value(ax, ONTO.relationKind) else (
                    RELATION_CATALOG[pred].kind if pred in RELATION_CATALOG else "semantic")
                conf = g.value(ax, ONTO.confidence) if ax is not None else None
                src = g.value(ax, DCTERMS.source) if ax is not None else None
                rel = Relation(subject_id=ind_by_uri[s].id, predicate=pred, object_id=ind_by_uri[o].id,
                               kind=kind if kind in ("semantic", "associative") else "semantic",
                               confidence=float(conf) if conf is not None else None,
                               method=str(g.value(ax, ONTO.extractionMethod)) if ax is not None and g.value(ax, ONTO.extractionMethod) else "imported",
                               evidence=str(g.value(ax, ONTO.evidence) or "") if ax is not None else "",
                               source_id=source_for(str(src)).id if src is not None else None,
                               support_count=int(g.value(ax, ONTO.supportCount) or 1) if ax is not None else 1,
                               origin="imported")
                if rel.subject_id != rel.object_id:
                    ont.add_relation(rel)
        ont.id = new_id()
        return ont
