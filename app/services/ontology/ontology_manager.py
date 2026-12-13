"""OntologyManager — редагування, збереження, завантаження та експорт онтологій."""
from __future__ import annotations

import logging
import re

from app.models.errors import ConflictError, ValidationFailed
from app.models.ontology import Ontology, make_local_name
from app.models.vocabulary import RELATION_CATALOG
from app.repositories.ontology_repository import OntologyRepository
from app.services.ontology.ontology_exporter import OntologyExporter, OntologyImporter
from app.services.ontology.ontology_validator import OntologyValidator, PREDICATE_RE

log = logging.getLogger(__name__)


def _clean(text: str | None, max_len: int, field: str, required: bool = False) -> str | None:
    if text is None:
        return None
    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", "", text).strip()
    if required and not text:
        raise ValidationFailed(f"Поле '{field}' не може бути порожнім")
    if len(text) > max_len:
        raise ValidationFailed(f"Поле '{field}' перевищує {max_len} символів")
    return text


class OntologyManager:
    def __init__(self, repository: OntologyRepository, validator: OntologyValidator | None = None,
                 exporter: OntologyExporter | None = None, importer: OntologyImporter | None = None):
        self.repo = repository
        self.validator = validator or OntologyValidator()
        self.exporter = exporter or OntologyExporter(self.validator)
        self.importer = importer or OntologyImporter()

    # ---------------------------------------------------------------- ontologies
    def save(self, ont: Ontology) -> str:
        report = self.validator.validate(ont)
        if not report.ok:
            raise ValidationFailed("Онтологія не пройшла перевірку цілісності", {"errors": report.errors})
        return self.repo.save_new(ont)

    def load(self, oid: str) -> Ontology:
        return self.repo.load(oid)

    def list(self) -> list[dict]:
        return self.repo.list_summaries()

    def delete(self, oid: str) -> None:
        self.repo.delete(oid)

    def update_meta(self, oid: str, name: str | None, description: str | None) -> None:
        self.repo.update_meta(oid, name=_clean(name, 200, "name", required=name is not None),
                              description=_clean(description, 5000, "description"))

    def create_empty(self, name: str, description: str, base_iri: str) -> str:
        ont = Ontology(name=_clean(name, 200, "name", True), description=_clean(description, 5000, "description") or "",
                       base_iri=base_iri, provider="manual")
        return self.save(ont)

    def duplicate(self, oid: str, name: str | None = None) -> str:
        """«Зберегти як»: створює незалежну копію онтології з новими ідентифікаторами."""
        data, _, _ = self.exporter.export(self.load(oid), "ttl")
        copy = self.importer.parse(data, fmt="turtle")
        src = self.load(oid)
        copy.name = _clean(name, 200, "name", True) if name else f"{src.name} (копія)"
        copy.base_iri = src.base_iri
        return self.save(copy)

    def validate(self, oid: str) -> dict:
        return self.validator.validate(self.load(oid)).as_dict()

    def export(self, oid: str, fmt: str) -> tuple[bytes, str, str]:
        return self.exporter.export(self.load(oid), fmt)

    def import_file(self, data: bytes, filename: str, base_iri: str) -> str:
        if not data:
            raise ValidationFailed("Файл порожній")
        ont = self.importer.parse(data, filename=filename, base_iri=base_iri)
        return self.save(ont)

    # ---------------------------------------------------------------- classes
    def create_class(self, oid: str, label: str, name: str | None, description: str, parent_id: str | None) -> str:
        label = _clean(label, 200, "label", True)
        local = make_local_name(name or label)
        if local in self.repo.local_names(oid):
            raise ConflictError(f"Елемент з іменем '{local}' уже існує")
        return self.repo.create_class(oid, local, label, _clean(description, 2000, "description") or "", parent_id)

    def update_class(self, oid: str, cid: str, label: str | None, description: str | None,
                     parent_id: str | None, set_parent: bool) -> None:
        self.repo.update_class(oid, cid, _clean(label, 200, "label", label is not None),
                               _clean(description, 2000, "description"), parent_id, set_parent)

    def delete_class(self, oid: str, cid: str) -> None:
        self.repo.delete_class(oid, cid)

    # ---------------------------------------------------------------- individuals
    def create_individual(self, oid: str, label: str, class_ids: list[str], description: str,
                          aliases: list[str]) -> str:
        label = _clean(label, 300, "label", True)
        local = Ontology(name="x").unique_local_name(make_local_name(label), self.repo.local_names(oid))
        aliases = [a for a in (_clean(a, 300, "alias") for a in aliases) if a]
        return self.repo.create_individual(oid, label, local, class_ids,
                                           _clean(description, 2000, "description") or "", aliases)

    def update_individual(self, oid: str, iid: str, label: str | None, description: str | None,
                          aliases: list[str] | None, class_ids: list[str] | None) -> None:
        if aliases is not None:
            aliases = [a for a in (_clean(a, 300, "alias") for a in aliases) if a]
        self.repo.update_individual(oid, iid, _clean(label, 300, "label", label is not None),
                                    _clean(description, 2000, "description"), aliases, class_ids)

    def delete_individual(self, oid: str, iid: str) -> int:
        return self.repo.delete_individual(oid, iid)

    # ---------------------------------------------------------------- relations
    @staticmethod
    def _predicate(predicate: str) -> str:
        predicate = (predicate or "").strip()
        if not PREDICATE_RE.match(predicate):
            raise ValidationFailed("Тип відношення має бути ідентифікатором у стилі lowerCamelCase (напр. worksFor)")
        if len(predicate) > 100:
            raise ValidationFailed("Тип відношення занадто довгий")
        return predicate

    def create_relation(self, oid: str, subject_id: str, predicate: str, object_id: str, evidence: str) -> str:
        predicate = self._predicate(predicate)
        kind = RELATION_CATALOG[predicate].kind if predicate in RELATION_CATALOG else "semantic"
        return self.repo.create_relation(oid, subject_id, predicate, object_id, kind,
                                         _clean(evidence, 2000, "evidence") or "")

    def update_relation(self, oid: str, rid: str, subject_id: str | None, predicate: str | None,
                        object_id: str | None) -> None:
        kind = None
        if predicate is not None:
            predicate = self._predicate(predicate)
            kind = RELATION_CATALOG[predicate].kind if predicate in RELATION_CATALOG else "semantic"
        self.repo.update_relation(oid, rid, subject_id, predicate, object_id, kind)

    def delete_relation(self, oid: str, rid: str) -> None:
        self.repo.delete_relation(oid, rid)
