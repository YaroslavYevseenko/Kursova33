"""OntologyRepository — збереження/завантаження онтологій у SQLite.

Кожен публічний метод виконується в окремій транзакції. Посилання між
елементами перевіряються на належність до тієї самої онтології.
"""
from __future__ import annotations

import json
from datetime import timezone

from sqlalchemy import delete, func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.database.db import Database
from app.database.orm import (
    ClassRow, IndividualRow, IndividualSourceRow, MembershipRow, OntologyRow, RelationRow, SourceRow,
)
from app.models.errors import ConflictError, NotFoundError, ValidationFailed
from app.models.ontology import (
    Individual, Ontology, OntologyClass, Relation, Source, new_id, utcnow,
)


def _aware(dt):
    return dt.replace(tzinfo=timezone.utc) if dt is not None and dt.tzinfo is None else dt


class OntologyRepository:
    def __init__(self, db: Database):
        self.db = db

    # ------------------------------------------------------------------ helpers
    @staticmethod
    def _get_ontology(s: Session, oid: str) -> OntologyRow:
        row = s.get(OntologyRow, oid)
        if row is None:
            raise NotFoundError(f"Онтологію '{oid}' не знайдено")
        return row

    @staticmethod
    def _get_owned(s: Session, model, oid: str, eid: str, what: str):
        row = s.get(model, eid)
        if row is None or row.ontology_id != oid:
            raise NotFoundError(f"{what} '{eid}' не знайдено в онтології")
        return row

    @staticmethod
    def _touch(s: Session, oid: str) -> None:
        s.get(OntologyRow, oid).updated_at = utcnow()

    @staticmethod
    def _flush(s: Session, conflict_msg: str) -> None:
        try:
            s.flush()
        except IntegrityError as exc:
            raise ConflictError(conflict_msg, {"db": str(exc.orig)}) from exc

    # ------------------------------------------------------------------ whole ontology
    def save_new(self, ont: Ontology) -> str:
        """Зберігає повну онтологію в одній транзакції (атомарно)."""
        with self.db.session() as s:
            if s.get(OntologyRow, ont.id) is not None:
                raise ConflictError("Онтологія з таким ідентифікатором уже існує")
            s.add(OntologyRow(id=ont.id, name=ont.name, description=ont.description, query=ont.query,
                              base_iri=ont.base_iri, provider=ont.provider, is_test_data=ont.is_test_data,
                              created_at=ont.created_at, updated_at=ont.updated_at))
            s.flush()
            # класи: спочатку без батьків, потім батьківські посилання (порядок не важливий)
            for c in ont.classes.values():
                s.add(ClassRow(id=c.id, ontology_id=ont.id, name=c.name, label=c.label,
                               description=c.description, parent_id=None, origin=c.origin))
            s.flush()
            for c in ont.classes.values():
                if c.parent_id:
                    s.get(ClassRow, c.id).parent_id = c.parent_id
            for src in ont.sources.values():
                s.add(SourceRow(id=src.id, ontology_id=ont.id, url=src.url, title=src.title[:500],
                                snippet=src.snippet, provider=src.provider, language=src.language,
                                status=src.status, error=src.error, is_test_data=src.is_test_data,
                                retrieved_at=src.retrieved_at))
            for ind in ont.individuals.values():
                s.add(IndividualRow(id=ind.id, ontology_id=ont.id, label=ind.label, local_name=ind.local_name,
                                    aliases_json=json.dumps(ind.aliases, ensure_ascii=False),
                                    description=ind.description, confidence=ind.confidence,
                                    confidence_method=ind.confidence_method, mention_count=ind.mention_count,
                                    origin=ind.origin))
            s.flush()
            for ind in ont.individuals.values():
                for cid in dict.fromkeys(ind.class_ids):
                    s.add(MembershipRow(individual_id=ind.id, class_id=cid))
                for sid in dict.fromkeys(ind.source_ids):
                    if sid in ont.sources:
                        s.add(IndividualSourceRow(individual_id=ind.id, source_id=sid))
            for r in ont.relations.values():
                s.add(RelationRow(id=r.id, ontology_id=ont.id, subject_id=r.subject_id, predicate=r.predicate,
                                  object_id=r.object_id, kind=r.kind, confidence=r.confidence, method=r.method,
                                  evidence=r.evidence, source_id=r.source_id if r.source_id in ont.sources else None,
                                  support_count=r.support_count, origin=r.origin))
            self._flush(s, "Порушення цілісності під час збереження онтології")
        return ont.id

    def load(self, oid: str) -> Ontology:
        with self.db.session() as s:
            row = self._get_ontology(s, oid)
            ont = Ontology(id=row.id, name=row.name, description=row.description, query=row.query,
                           base_iri=row.base_iri, provider=row.provider, is_test_data=row.is_test_data,
                           created_at=_aware(row.created_at), updated_at=_aware(row.updated_at))
            for c in row.classes:
                ont.classes[c.id] = OntologyClass(id=c.id, name=c.name, label=c.label, description=c.description,
                                                  parent_id=c.parent_id, origin=c.origin)
            for src in row.sources:
                ont.sources[src.id] = Source(id=src.id, url=src.url, title=src.title, snippet=src.snippet,
                                             provider=src.provider, language=src.language, status=src.status,
                                             error=src.error, is_test_data=src.is_test_data,
                                             retrieved_at=_aware(src.retrieved_at))
            for i in row.individuals:
                ont.individuals[i.id] = Individual(
                    id=i.id, label=i.label, local_name=i.local_name,
                    class_ids=[m.class_id for m in i.memberships], aliases=json.loads(i.aliases_json or "[]"),
                    description=i.description, confidence=i.confidence, confidence_method=i.confidence_method,
                    mention_count=i.mention_count, source_ids=[l.source_id for l in i.source_links], origin=i.origin)
            for r in row.relations:
                ont.relations[r.id] = Relation(id=r.id, subject_id=r.subject_id, predicate=r.predicate,
                                               object_id=r.object_id, kind=r.kind, confidence=r.confidence,
                                               method=r.method, evidence=r.evidence, source_id=r.source_id,
                                               support_count=r.support_count, origin=r.origin)
            return ont

    def list_summaries(self) -> list[dict]:
        with self.db.session() as s:
            rows = s.scalars(select(OntologyRow).order_by(OntologyRow.updated_at.desc())).all()
            counts = {}
            for model, key in ((ClassRow, "classes"), (IndividualRow, "individuals"),
                               (RelationRow, "relations"), (SourceRow, "sources")):
                for oid, n in s.execute(select(model.ontology_id, func.count()).group_by(model.ontology_id)):
                    counts.setdefault(oid, {})[key] = n
            return [
                {"id": r.id, "name": r.name, "description": r.description, "query": r.query,
                 "provider": r.provider, "is_test_data": r.is_test_data,
                 "created_at": _aware(r.created_at), "updated_at": _aware(r.updated_at),
                 **{k: counts.get(r.id, {}).get(k, 0) for k in ("classes", "individuals", "relations", "sources")}}
                for r in rows
            ]

    def exists(self, oid: str) -> bool:
        with self.db.session() as s:
            return s.get(OntologyRow, oid) is not None

    def delete(self, oid: str) -> None:
        with self.db.session() as s:
            row = self._get_ontology(s, oid)
            s.delete(row)

    def update_meta(self, oid: str, **fields) -> None:
        with self.db.session() as s:
            row = self._get_ontology(s, oid)
            for k, v in fields.items():
                if v is not None:
                    setattr(row, k, v)
            row.updated_at = utcnow()

    # ------------------------------------------------------------------ classes
    def create_class(self, oid: str, name: str, label: str, description: str, parent_id: str | None,
                     origin: str = "manual") -> str:
        with self.db.session() as s:
            self._get_ontology(s, oid)
            if parent_id:
                self._get_owned(s, ClassRow, oid, parent_id, "Батьківський клас")
            if s.scalar(select(ClassRow).where(ClassRow.ontology_id == oid, ClassRow.name == name)):
                raise ConflictError(f"Клас з іменем '{name}' уже існує")
            cid = new_id()
            s.add(ClassRow(id=cid, ontology_id=oid, name=name, label=label, description=description,
                           parent_id=parent_id, origin=origin))
            self._flush(s, f"Клас з іменем '{name}' уже існує")
            self._touch(s, oid)
            return cid

    def update_class(self, oid: str, cid: str, label: str | None, description: str | None,
                     parent_id: str | None, set_parent: bool) -> None:
        with self.db.session() as s:
            row = self._get_owned(s, ClassRow, oid, cid, "Клас")
            if label is not None:
                row.label = label
            if description is not None:
                row.description = description
            if set_parent:
                if parent_id:
                    self._get_owned(s, ClassRow, oid, parent_id, "Батьківський клас")
                    # заборона циклів в ієрархії
                    cur = parent_id
                    while cur:
                        if cur == cid:
                            raise ValidationFailed("Ієрархія класів не може містити цикл")
                        cur = s.get(ClassRow, cur).parent_id
                row.parent_id = parent_id
            self._touch(s, oid)

    def delete_class(self, oid: str, cid: str) -> None:
        """Видаляє клас; належність індивідів до класу видаляється каскадно, підкласи стають кореневими."""
        with self.db.session() as s:
            row = self._get_owned(s, ClassRow, oid, cid, "Клас")
            s.delete(row)
            self._touch(s, oid)

    # ------------------------------------------------------------------ individuals
    def _check_classes(self, s: Session, oid: str, class_ids: list[str]) -> list[str]:
        uniq = list(dict.fromkeys(class_ids))
        for cid in uniq:
            self._get_owned(s, ClassRow, oid, cid, "Клас")
        return uniq

    def create_individual(self, oid: str, label: str, local_name: str, class_ids: list[str], description: str,
                          aliases: list[str]) -> str:
        with self.db.session() as s:
            self._get_ontology(s, oid)
            class_ids = self._check_classes(s, oid, class_ids)
            iid = new_id()
            s.add(IndividualRow(id=iid, ontology_id=oid, label=label, local_name=local_name,
                                aliases_json=json.dumps(aliases, ensure_ascii=False), description=description,
                                origin="manual", mention_count=0))
            self._flush(s, "Індивід з таким локальним ім'ям уже існує")
            for cid in class_ids:
                s.add(MembershipRow(individual_id=iid, class_id=cid))
            self._touch(s, oid)
            return iid

    def update_individual(self, oid: str, iid: str, label: str | None, description: str | None,
                          aliases: list[str] | None, class_ids: list[str] | None) -> None:
        with self.db.session() as s:
            row = self._get_owned(s, IndividualRow, oid, iid, "Індивід")
            if label is not None:
                row.label = label
            if description is not None:
                row.description = description
            if aliases is not None:
                row.aliases_json = json.dumps(aliases, ensure_ascii=False)
            if class_ids is not None:
                class_ids = self._check_classes(s, oid, class_ids)
                s.execute(delete(MembershipRow).where(MembershipRow.individual_id == iid))
                for cid in class_ids:
                    s.add(MembershipRow(individual_id=iid, class_id=cid))
                # ручна зміна класифікації: автоматична оцінка впевненості більше не застосовна
                row.confidence = None
                row.confidence_method = "manual"
            self._touch(s, oid)

    def delete_individual(self, oid: str, iid: str) -> int:
        """Видаляє індивід разом з усіма його відношеннями. Повертає кількість видалених відношень."""
        with self.db.session() as s:
            row = self._get_owned(s, IndividualRow, oid, iid, "Індивід")
            res = s.execute(delete(RelationRow).where(
                (RelationRow.subject_id == iid) | (RelationRow.object_id == iid)))
            s.delete(row)
            self._touch(s, oid)
            return res.rowcount or 0

    def local_names(self, oid: str) -> set[str]:
        with self.db.session() as s:
            names = set(s.scalars(select(IndividualRow.local_name).where(IndividualRow.ontology_id == oid)))
            names |= set(s.scalars(select(ClassRow.name).where(ClassRow.ontology_id == oid)))
            return names

    # ------------------------------------------------------------------ relations
    def create_relation(self, oid: str, subject_id: str, predicate: str, object_id: str, kind: str,
                        evidence: str) -> str:
        with self.db.session() as s:
            self._get_ontology(s, oid)
            self._get_owned(s, IndividualRow, oid, subject_id, "Індивід-суб'єкт")
            self._get_owned(s, IndividualRow, oid, object_id, "Індивід-об'єкт")
            if subject_id == object_id:
                raise ValidationFailed("Відношення індивіда до самого себе не допускається")
            dup = s.scalar(select(RelationRow).where(
                RelationRow.ontology_id == oid, RelationRow.subject_id == subject_id,
                RelationRow.predicate == predicate, RelationRow.object_id == object_id))
            if dup:
                raise ConflictError("Таке відношення вже існує", {"relation_id": dup.id})
            rid = new_id()
            s.add(RelationRow(id=rid, ontology_id=oid, subject_id=subject_id, predicate=predicate,
                              object_id=object_id, kind=kind, evidence=evidence, origin="manual",
                              method="manual", support_count=1))
            self._flush(s, "Таке відношення вже існує")
            self._touch(s, oid)
            return rid

    def update_relation(self, oid: str, rid: str, subject_id: str | None, predicate: str | None,
                        object_id: str | None, kind: str | None) -> None:
        with self.db.session() as s:
            row = self._get_owned(s, RelationRow, oid, rid, "Відношення")
            if subject_id is not None:
                self._get_owned(s, IndividualRow, oid, subject_id, "Індивід-суб'єкт")
                row.subject_id = subject_id
            if object_id is not None:
                self._get_owned(s, IndividualRow, oid, object_id, "Індивід-об'єкт")
                row.object_id = object_id
            if predicate is not None:
                row.predicate = predicate
            if kind is not None:
                row.kind = kind
            if row.subject_id == row.object_id:
                raise ValidationFailed("Відношення індивіда до самого себе не допускається")
            row.method = "manual"
            row.confidence = None
            self._flush(s, "Таке відношення вже існує")
            self._touch(s, oid)

    def delete_relation(self, oid: str, rid: str) -> None:
        with self.db.session() as s:
            row = self._get_owned(s, RelationRow, oid, rid, "Відношення")
            s.delete(row)
            self._touch(s, oid)
