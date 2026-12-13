"""BUG-016: на неповному наборі джерел онтологія не проходила перевірку цілісності («Дубльоване ім'я 'Software'»).

Причина: класи створювались під час іменування індивідів. Індивід, обраний раніше (мітка «Software»), займав
локальне ім'я, а пізніше клас каталогу з тим самим іменем створювався для іншого індивіда (або як батьківський
клас). Класи й індивіди мають спільний простір імен IRI. Тести не залежать від виділення тексту (BUG-015).
"""
import itertools

import pytest

from app.services.ontology.ontology_builder import OntologyBuilder
from app.services.search.base import SourceDocument
from tests.unit.test_ontology_v2 import cluster

DOCS = [SourceDocument(url="u1", title="t", snippet="", provider="test", status="ok")]


def build(clusters):
    return OntologyBuilder().build(name="n", description="", query="q", base_iri="http://e.org/o/", provider="test",
                                   documents=DOCS, clusters=clusters, relations=[], max_individuals=500)


@pytest.mark.parametrize("order", list(itertools.permutations(range(3))))
def test_bug016_individual_named_like_class_does_not_break_ontology(order):
    """Відтворення ситуації з реального аналізу: «Software» (класифіковано як організацію) обрано раніше,
    ніж програмний продукт, для якого створюється клас Software. Перевіряються всі порядки відбору."""
    items = [cluster(1, "Software", "Organization", 9), cluster(2, "Statista", "Software", 5),
             cluster(3, "Python", "Software", 3)]
    ont, stats = build([items[i] for i in order])          # не повинно завершуватися ValidationFailed
    names = [c.name for c in ont.classes.values()] + [i.local_name for i in ont.individuals.values()]
    assert len(names) == len(set(names))                   # спільний простір імен без конфліктів
    assert {c.name for c in ont.classes.values()} >= {"Software", "Organization"}
    labels = {i.label: i for i in ont.individuals.values()}
    assert set(labels) == {"Software", "Statista", "Python"}  # різні сутності не об'єднано
    assert labels["Software"].local_name != "Software"       # ім'я класу каталогу не перейменовується
    assert ont.class_by_name("Software").id in labels["Statista"].class_ids


def test_bug016_parent_class_created_later_does_not_collide():
    """Те саме для батьківського класу: Technology — батько Software, створюється неявно."""
    ont, _ = build([cluster(1, "Technology", "Organization", 9), cluster(2, "NumPy", "Software", 5)])
    names = [c.name for c in ont.classes.values()] + [i.local_name for i in ont.individuals.values()]
    assert len(names) == len(set(names))
    assert ont.class_by_name("Technology") is not None
    assert ont.class_by_name("Software").parent_id == ont.class_by_name("Technology").id
    assert {i.label for i in ont.individuals.values()} == {"Technology", "NumPy"}


def test_bug016_regular_names_unchanged():
    """Виправлення не змінює імена індивідів, які не конфліктують із класами."""
    ont, _ = build([cluster(1, "Microsoft", "Organization", 9), cluster(2, "Bill Gates", "Person", 3)])
    assert {i.local_name for i in ont.individuals.values()} == {"Microsoft", "BillGates"}
