"""RC2: нові правила відношень і класифікації (тексти складено окремо від наборів оцінювання)."""
from tests.conftest import triples


def by_label(clusters, label):
    return next((c for c in clusters if c.label == label), None)


def test_uk_composition_list_after_colon(nlp_pipeline):
    text = "До складу Галицького королівства входили землі: Перемишльщина, Холмщина та Буковина."
    _, rels = nlp_pipeline({"t": text})
    t = triples(rels)
    assert any(r[1] == "partOf" and r[2].startswith("Галицьк") for r in t)


def test_uk_enters_composition_of_region(nlp_pipeline):
    _, rels = nlp_pipeline({"t": "Місто Бориспіль входить до складу Київської області."})
    assert ("Бориспіль", "partOf", "Київська область") in triples(rels) or \
        ("Бориспіль", "locatedIn", "Київська область") in triples(rels)


def test_negated_composition_is_ignored(nlp_pipeline):
    _, rels = nlp_pipeline({"t": "Місто Бориспіль не входить до складу Київської області."})
    assert not [r for r in triples(rels) if r[0] == "Бориспіль" and r[2] == "Київська область"]


def test_location_in_parentheses(nlp_pipeline):
    _, rels = nlp_pipeline({"t": "Компанія постачала обладнання для АЕС «Тяньвань» (Китай) у 2008 році."})
    assert any(r[1] == "locatedIn" and r[2] == "Китай" for r in triples(rels))


def test_superlative_scope_is_not_location(nlp_pipeline):
    _, rels = nlp_pipeline({"t": "Siemens is the largest engineering company in Europe."})
    assert ("Siemens", "locatedIn", "Europe") not in triples(rels)


def test_possessor_is_not_subject_of_located(nlp_pipeline):
    _, rels = nlp_pipeline({"t": "Indonesia's capital city, Jakarta, is located on Java's northwestern coast."})
    assert ("Indonesia", "locatedIn", "Java") not in triples(rels)


def test_acquisitions_made_by_subject(nlp_pipeline):
    text = "In 2015, Danone Nutricia has made several acquisitions: Medlab Pharma and Gerber Labs."
    _, rels = nlp_pipeline({"t": text})
    t = triples(rels)
    assert not [r for r in t if r[1] == "acquiredBy" and r[0].startswith("Danone")]


def test_admin_units_classified_as_location(nlp_pipeline):
    clusters, _ = nlp_pipeline({"t": "Бориспільська міська громада утворена у 2020 році. Центром Бориспільської "
                                     "міської громади є Бориспіль."})
    c = next((c for c in clusters if c.label.startswith("Бориспільська міська громада")), None)
    assert c is not None and c.class_name == "Location"


def test_uk_city_list_after_plural_head_is_not_address(nlp_pipeline):
    _, rels = nlp_pipeline({"t": "Вулиці на його честь є у містах Луцьк, Рівне, Житомир, Умань, Ніжин."})
    assert not [r for r in triples(rels) if r[1] == "locatedIn"]


def test_long_chain_without_admin_words_is_list(nlp_pipeline):
    _, rels = nlp_pipeline({"t": "Пам'ятники поетові встановлені у Луцьку, Рівному, Житомирі, Умані."})
    assert not [r for r in triples(rels) if r[1] == "locatedIn"]


def test_three_part_address_still_works(nlp_pipeline):
    _, rels = nlp_pipeline({"t": "Mazda is headquartered in Fuchu, Hiroshima, Japan."})
    assert ("Hiroshima", "locatedIn", "Japan") in triples(rels)
