"""OntologyBuilder — формування онтології з результатів аналізу (індивіди, класи, відношення, джерела)."""
from __future__ import annotations

from app.models.errors import ValidationFailed
from app.models.ontology import Individual, Ontology, OntologyClass, Relation, Source, make_local_name
from app.models.vocabulary import CLASS_CATALOG
from app.services.nlp.entity_extractor import EntityCluster
from app.services.ontology.ontology_validator import OntologyValidator
from app.services.ontology.relation_extractor import RelationCandidate
from app.services.search.base import SourceDocument


class OntologyBuilder:
    def __init__(self, validator: OntologyValidator | None = None):
        self.validator = validator or OntologyValidator()

    def build(self, *, name: str, description: str, query: str, base_iri: str, provider: str,
              documents: list[SourceDocument], clusters: list[EntityCluster],
              relations: list[RelationCandidate], max_individuals: int = 150) -> tuple[Ontology, dict]:
        ont = Ontology(name=name, description=description, query=query, base_iri=base_iri, provider=provider,
                       is_test_data=any(d.is_test_data for d in documents))

        # джерела (включно з недоступними — для прозорості походження)
        src_by_url: dict[str, Source] = {}
        for d in documents:
            if d.url in src_by_url:
                continue
            s = Source(url=d.url, title=d.title, snippet=d.snippet, provider=d.provider, language=d.language,
                       status=d.status, error=d.error, is_test_data=d.is_test_data, retrieved_at=d.retrieved_at)
            src_by_url[d.url] = s
            ont.sources[s.id] = s
        src_id_map = {d.url: src_by_url[d.url].id for d in documents}

        selected = self.select(clusters, relations, max_individuals)
        dropped = len(clusters) - len(selected)

        # класи, що фактично використовуються (+ батьківські)
        def ensure_class(cname: str) -> OntologyClass:
            existing = ont.class_by_name(cname)
            if existing:
                return existing
            spec = CLASS_CATALOG.get(cname)
            parent = ensure_class(spec.parent) if spec and spec.parent else None
            return ont.add_class(OntologyClass(name=cname, label=spec.label_uk if spec else cname,
                                               description=spec.description if spec else "",
                                               parent_id=parent.id if parent else None, origin="auto"))

        # BUG-016: класи (разом із батьківськими) створюються до іменування індивідів. Інакше індивід, обраний
        # раніше (напр. з міткою «Software»), займав локальне ім'я, яке пізніше отримував клас каталогу з тим самим
        # іменем, — і перевірка цілісності відхиляла всю онтологію. Класи й індивіди мають спільний простір імен IRI.
        cls_by_cluster = {cl.id: ensure_class(cl.class_name) for cl in selected if cl.class_name}
        taken: set[str] = {c.name for c in ont.classes.values()}
        ind_by_cluster: dict[int, Individual] = {}
        for cl in selected:
            cls_ids = [cls_by_cluster[cl.id].id] if cl.id in cls_by_cluster else []
            local = ont.unique_local_name(make_local_name(cl.label), taken)
            taken.add(local)
            note = cl.classification_note
            ind = Individual(label=cl.label, local_name=local, class_ids=cls_ids, aliases=cl.aliases,
                             description=f"Ознаки класифікації: {note}" if note else "",
                             confidence=cl.confidence, confidence_method=cl.confidence_method,
                             mention_count=len(cl.mentions),
                             source_ids=[src_id_map[u] for u in cl.source_ids if u in src_id_map])
            ont.add_individual(ind)
            ind_by_cluster[cl.id] = ind

        rel_dropped = {"semantic": 0, "associative": 0}
        for rc in relations:
            s, o = ind_by_cluster.get(rc.subject.id), ind_by_cluster.get(rc.object.id)
            if s is None or o is None or s.id == o.id:
                rel_dropped[rc.kind if rc.kind in rel_dropped else "semantic"] += 1
                continue
            ont.add_relation(Relation(subject_id=s.id, predicate=rc.predicate, object_id=o.id, kind=rc.kind,
                                      confidence=rc.confidence, method=rc.method, evidence=rc.evidence,
                                      source_id=src_id_map.get(rc.source_id), support_count=rc.support))

        report = self.validator.validate(ont)
        if not report.ok:
            raise ValidationFailed("Сформована онтологія не пройшла перевірку цілісності", {"errors": report.errors})
        stats = {
            "documents_total": len(documents),
            "documents_ok": sum(d.status == "ok" for d in documents),
            "entities_found": len(clusters),
            "individuals": len(ont.individuals),
            "individuals_dropped_by_limit": dropped,
            "unclassified": sum(1 for i in ont.individuals.values() if not i.class_ids),
            "classes": len(ont.classes),
            "semantic_relations": sum(r.kind == "semantic" for r in ont.relations.values()),
            "associative_relations": sum(r.kind == "associative" for r in ont.relations.values()),
            "relations_dropped": sum(rel_dropped.values()),
            "semantic_relations_dropped": rel_dropped["semantic"],
            "associative_relations_dropped": rel_dropped["associative"],
            "isolated_individuals": len(ont.individuals) - len(
                {r.subject_id for r in ont.relations.values()} | {r.object_id for r in ont.relations.values()}),
            "warnings": report.warnings[:20],
            "validation_summary": report.summary(),
        }
        return ont, stats

    @staticmethod
    def select(clusters: list[EntityCluster], relations: list[RelationCandidate],
               limit: int) -> list[EntityCluster]:
        """AUD-006: відбір індивідів у межах ліміту.

        1) учасники семантичних відношень — парами, у порядку спадання впевненості відношення (відношення
           зберігається лише тоді, коли в онтологію потрапили обидва його учасники);
        2) решта місць — класифіковані кандидати, потім некласифіковані, за кількістю згадок.
        Асоціативні зв'язки (спільні згадки) пріоритету не дають: вони не є підтвердженими фактами.
        """
        if len(clusters) <= limit:
            return list(clusters)
        by_id = {c.id: c for c in clusters}
        chosen: dict[int, EntityCluster] = {}
        sem = sorted((r for r in relations if r.kind == "semantic"),
                     key=lambda r: (-(r.confidence or 0), -r.support, r.subject.label, r.object.label))
        for r in sem:
            need = [c for c in (r.subject, r.object) if c.id not in chosen and c.id in by_id]
            if len(chosen) + len(need) > limit:
                continue
            for c in need:
                chosen[c.id] = c
        rest = sorted((c for c in clusters if c.id not in chosen),
                      key=lambda c: (c.class_name is None, -len(c.mentions), c.label))
        for c in rest[:max(0, limit - len(chosen))]:
            chosen[c.id] = c
        # стабільний порядок: як у вихідному ранжуванні за частотою
        return sorted(chosen.values(), key=lambda c: (c.class_name is None, -len(c.mentions), c.label))
