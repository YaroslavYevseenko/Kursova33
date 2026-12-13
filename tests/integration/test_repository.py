"""Цілісність SQLite-сховища: зовнішні ключі, каскади, транзакції, збереження після перезапуску."""
import sqlite3

import pytest

from app.database.db import Database
from app.models.errors import ConflictError, NotFoundError, ValidationFailed
from app.repositories.ontology_repository import OntologyRepository
from app.services.ontology.ontology_manager import OntologyManager
from tests.unit.test_ontology import sample


@pytest.fixture()
def db(tmp_path):
    d = Database(tmp_path / "it.db")
    yield d
    d.dispose()


@pytest.fixture()
def mgr(db):
    return OntologyManager(OntologyRepository(db))


def counts(db: Database, oid: str | None = None) -> dict:
    con = sqlite3.connect(db.path)
    res = {}
    for t in ("ontologies", "classes", "individuals", "individual_classes", "relations", "sources", "individual_sources"):
        res[t] = con.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]
    con.close()
    return res


def test_foreign_keys_enabled(db):
    with db.engine.connect() as c:
        assert c.exec_driver_sql("PRAGMA foreign_keys").scalar() == 1


def test_save_load_round_trip(mgr):
    o = sample()
    oid = mgr.save(o)
    back = mgr.load(oid)
    assert back.name == o.name and back.query == o.query and back.created_at == o.created_at
    assert {c.name for c in back.classes.values()} == {c.name for c in o.classes.values()}
    assert {i.label: sorted(i.class_ids) for i in back.individuals.values()} == \
           {i.label: sorted(i.class_ids) for i in o.individuals.values()}
    assert {r.key() for r in back.relations.values()} == {r.key() for r in o.relations.values()}
    ms = next(i for i in back.individuals.values() if i.label == "Microsoft")
    assert ms.aliases == ["Microsoft Corp"] and ms.source_ids and ms.confidence == pytest.approx(0.9)


def test_persistence_after_restart(tmp_path):
    path = tmp_path / "persist.db"
    d1 = Database(path)
    oid = OntologyManager(OntologyRepository(d1)).save(sample())
    d1.dispose()
    d2 = Database(path)
    assert OntologyManager(OntologyRepository(d2)).load(oid).name == "Тест"
    d2.dispose()


def test_delete_ontology_cascades_everything(mgr, db):
    oid = mgr.save(sample())
    mgr.save(sample())
    before = counts(db)
    mgr.delete(oid)
    after = counts(db)
    assert after["ontologies"] == before["ontologies"] - 1
    for t in ("classes", "individuals", "relations", "sources", "individual_classes"):
        assert after[t] == before[t] // 2, t
    with pytest.raises(NotFoundError):
        mgr.load(oid)


def test_delete_individual_removes_its_relations(mgr, db):
    o = sample()
    oid = mgr.save(o)
    ms = next(i for i in o.individuals.values() if i.label == "Microsoft")
    removed = mgr.delete_individual(oid, ms.id)
    assert removed == 3
    back = mgr.load(oid)
    assert all(ms.id not in (r.subject_id, r.object_id) for r in back.relations.values())
    con = sqlite3.connect(db.path)
    orphan = con.execute("SELECT COUNT(*) FROM relations r LEFT JOIN individuals i ON r.subject_id=i.id "
                         "LEFT JOIN individuals j ON r.object_id=j.id WHERE i.id IS NULL OR j.id IS NULL").fetchone()[0]
    con.close()
    assert orphan == 0


def test_delete_class_keeps_individuals(mgr):
    o = sample()
    oid = mgr.save(o)
    org = o.class_by_name("Organization")
    mgr.delete_class(oid, org.id)
    back = mgr.load(oid)
    ms = next(i for i in back.individuals.values() if i.label == "Microsoft")
    assert ms.class_ids == [] and org.id not in back.classes


def test_relation_to_missing_or_foreign_individual_rejected(mgr):
    o1, o2 = sample(), sample()
    oid1, _ = mgr.save(o1), mgr.save(o2)
    a = next(iter(o1.individuals))
    foreign = next(iter(o2.individuals))
    with pytest.raises(NotFoundError):
        mgr.create_relation(oid1, a, "uses", "nonexistent", "")
    with pytest.raises(NotFoundError):
        mgr.create_relation(oid1, a, "uses", foreign, "")  # індивід з іншої онтології
    with pytest.raises(ValidationFailed):
        mgr.create_relation(oid1, a, "uses", a, "")
    with pytest.raises(ValidationFailed):
        mgr.create_relation(oid1, a, "Bad Predicate!", list(o1.individuals)[1], "")


def test_duplicate_relation_conflict(mgr):
    o = sample()
    oid = mgr.save(o)
    r = next(iter(o.relations.values()))
    with pytest.raises(ConflictError):
        mgr.create_relation(oid, r.subject_id, r.predicate, r.object_id, "")


def test_update_relation_to_duplicate_conflict(mgr):
    o = sample()
    oid = mgr.save(o)
    rels = list(o.relations.values())
    with pytest.raises(ConflictError):
        mgr.update_relation(oid, rels[1].id, rels[0].subject_id, rels[0].predicate, rels[0].object_id)


def test_class_hierarchy_cycle_rejected(mgr):
    o = sample()
    oid = mgr.save(o)
    tech, sw = o.class_by_name("Technology"), o.class_by_name("Software")
    with pytest.raises(ValidationFailed, match="цикл"):
        mgr.update_class(oid, tech.id, None, None, sw.id, True)
    with pytest.raises(ValidationFailed):
        mgr.update_class(oid, tech.id, None, None, tech.id, True)


def test_duplicate_class_name_conflict(mgr):
    oid = mgr.save(sample())
    with pytest.raises(ConflictError):
        mgr.create_class(oid, "Person", None, "", None)
    cid = mgr.create_class(oid, "Дослідницька лабораторія", None, "", None)
    assert any(c.name == "DoslidnytskaLaboratoriia" for c in mgr.load(oid).classes.values())
    assert cid


def test_individual_local_names_unique(mgr):
    oid = mgr.save(sample())
    a = mgr.create_individual(oid, "Microsoft", [], "", [])
    names = [i.local_name for i in mgr.load(oid).individuals.values() if i.label == "Microsoft"]
    assert len(names) == 2 and len(set(names)) == 2 and a


def test_atomic_save_rolls_back_on_error(mgr, db):
    o = sample()
    next(iter(o.relations.values())).object_id = "ghost"
    with pytest.raises(ValidationFailed):
        mgr.save(o)  # валідатор
    o2 = sample()
    first = next(iter(o2.individuals.values()))
    o2.individuals[first.id].class_ids = ["ghost-class"]  # обійти валідатор неможливо → репозиторій напряму
    with pytest.raises(Exception):
        mgr.repo.save_new(o2)
    assert counts(db)["ontologies"] == 0 and counts(db)["individuals"] == 0


def test_manual_reclassification_resets_confidence(mgr):
    o = sample()
    oid = mgr.save(o)
    ms = next(i for i in o.individuals.values() if i.label == "Microsoft")
    mgr.update_individual(oid, ms.id, None, None, None, [o.class_by_name("Software").id])
    back = mgr.load(oid).individuals[ms.id]
    assert back.confidence is None and back.confidence_method == "manual"
    assert back.class_ids == [o.class_by_name("Software").id]


def test_sql_injection_strings_stored_literally(mgr):
    evil = "Robert'); DROP TABLE individuals;--"
    oid = mgr.save(sample())
    iid = mgr.create_individual(oid, evil, [], "", [evil])
    assert mgr.load(oid).individuals[iid].label == evil
    assert len(mgr.list()) == 1
