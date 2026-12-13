"""Набір складних конструкцій (версія 2.0): заперечення, пасив, переліки, бібліографія, прикладки, омоніми,
відмінкові форми, змішані мови, неназваний суб'єкт. Тексти синтетичні (написані для тестування), тому
результати цього набору НЕ використовуються як оцінка якості — лише як регресійні перевірки поведінки.
"""
import pytest

from app.services.nlp.nlp_models import detect_language
from app.services.nlp.text_processor import TextProcessor
from tests.conftest import triples


def labels(clusters):
    return {c.label for c in clusters}


def by_label(clusters, label):
    return next(c for c in clusters if c.label == label)


# ------------------------------------------------------------------ заперечення та пасив
@pytest.mark.parametrize("text,bad", [
    ("Oracle never acquired Netflix.", ("Netflix", "acquiredBy", "Oracle")),
    ("Компанія Microsoft не придбала компанію Netflix.", ("Netflix", "acquiredBy", "Microsoft")),
])
def test_negation_blocks_relation(nlp_pipeline, text, bad):
    _, rels = nlp_pipeline({"t": text})
    assert bad not in triples(rels)


def test_passive_with_agent_direction(nlp_pipeline):
    _, rels = nlp_pipeline({"t": "LinkedIn was acquired by Microsoft in 2016."})
    t = triples(rels)
    assert ("LinkedIn", "acquiredBy", "Microsoft") in t and ("Microsoft", "acquiredBy", "LinkedIn") not in t


# ------------------------------------------------------------------ переліки (AUD-001)
def test_list_of_countries_is_not_containment(nlp_pipeline):
    text = "Kyiv has partner cities in Poland, Czechia, Hungary and Serbia."
    _, rels = nlp_pipeline({"t": text})
    t = triples(rels)
    for a in ("Poland", "Czechia", "Hungary", "Serbia"):
        for b in ("Poland", "Czechia", "Hungary", "Serbia"):
            assert (a, "locatedIn", b) not in t


def test_uk_list_members_not_related(nlp_pipeline):
    text = "Місто має міст-побратимів у Польщі, Чехії, Угорщині та Сербії."
    _, rels = nlp_pipeline({"t": text})
    assert not [r for r in triples(rels) if r[1] == "locatedIn" and r[0] in {"Польща", "Чехія", "Угорщина"}]


def test_coordinated_founders_distributed(nlp_pipeline):
    _, rels = nlp_pipeline({"t": "Apple was founded by Steve Jobs, Steve Wozniak and Ronald Wayne."})
    t = triples(rels)
    assert {("Apple", "foundedBy", n) for n in ("Steve Jobs", "Steve Wozniak", "Ronald Wayne")} <= t


# ------------------------------------------------------------------ адреси та прикладки
def test_address_sequence(nlp_pipeline):
    _, rels = nlp_pipeline({"t": "General Motors is headquartered in Detroit, Michigan, United States."})
    t = triples(rels)
    assert ("General Motors", "locatedIn", "Detroit") in t
    assert ("Detroit", "locatedIn", "Michigan") in t and ("Michigan", "locatedIn", "United States") in t
    assert ("Michigan", "locatedIn", "Detroit") not in t


def test_uk_descending_admin_list_is_not_chain(nlp_pipeline):
    text = "Львів — адміністративний центр Львівської області, Львівського району, Львівської міської громади."
    _, rels = nlp_pipeline({"t": text})
    t = triples(rels)
    assert ("Львівська область", "locatedIn", "Львівський район") not in t


def test_birth_parenthesis_ignores_death_place(nlp_pipeline):
    text = ("Іван Петрович Котляревський (29 серпня 1769, Полтава — 29 жовтня 1838, Київ) — український письменник. "
            "Він писав українською мовою.")
    _, rels = nlp_pipeline({"t": text})
    t = triples(rels)
    assert ("Іван Петрович Котляревський", "bornIn", "Полтава") in t
    assert ("Іван Петрович Котляревський", "bornIn", "Київ") not in t


# ------------------------------------------------------------------ бібліографія та службовий шум (AUD-007)
def test_uk_bibliography_and_archive_lines_removed():
    text = ("Говерла — найвища гора України, розташована в Карпатах на межі областей.\n"
            "Архівовано з джерела 12 травня 2020. Процитовано 1 червня 2021.\n"
            "Шевченко Т. Г. Кобзар. — К. : Дніпро, 1985. — 640 с.\n"
            "Примітки\nДжерело на сайті видавництва Каменяр, Львів, 2001.")
    cleaned = TextProcessor().clean(text)
    assert "Говерла" in cleaned
    assert "Архівовано" not in cleaned and "Каменяр" not in cleaned and "Кобзар" not in cleaned


def test_stress_marks_and_pronunciation_removed():
    cleaned = TextProcessor().clean("Ки́їв (МФА: [ˈkɪjiu̯] ( прослухати)) — столиця України, найбільше місто країни.")
    assert cleaned.startswith("Київ") and "МФА" not in cleaned and "прослухати" not in cleaned


# ------------------------------------------------------------------ відмінкові форми (AUD-003)
def test_uk_case_forms_merged_and_nominative_label(nlp_pipeline):
    text = ("Говерла — найвища гора України. Туристи щоліта підіймаються на Говерлу. "
            "Біля Говерли розташовані озера. На Говерлі встановлено хрест. Говерла входить до Чорногори.")
    clusters, _ = nlp_pipeline({"t": text})
    gov = [c for c in clusters if c.label.startswith("Говерл")]
    assert len(gov) == 1 and gov[0].label == "Говерла"


def test_uk_adjective_agreement_in_label(nlp_pipeline):
    text = "Він народився в селі неподалік від центру Київської області та працював у Харківській області."
    clusters, _ = nlp_pipeline({"t": text})
    assert {"Київська область", "Харківська область"} <= labels(clusters)


# ------------------------------------------------------------------ омоніми та часткові імена (AUD-004, AUD-009)
def test_partial_name_merged_only_within_source(nlp_pipeline):
    texts = {"bio": "Nikola Tesla was a Serbian-American inventor. Tesla worked for Continental Edison in Paris.",
             "car": "Tesla is an American electric vehicle company. Tesla sells cars in Europe."}
    clusters, _ = nlp_pipeline(texts)
    person = by_label(clusters, "Nikola Tesla")
    assert person.source_ids == ["bio"]
    assert any(c.label == "Tesla" and "car" in c.source_ids for c in clusters)


def test_multiword_surname_merged(nlp_pipeline):
    text = ("Guido van Rossum is a Dutch programmer. Van Rossum created Python. "
            "In 2019 Van Rossum retired from Dropbox.")
    clusters, _ = nlp_pipeline({"t": text})
    assert "Van Rossum" not in labels(clusters)


def test_parenthetical_alias_merged(nlp_pipeline):
    text = ("International Business Machines Corporation (IBM) is an American technology company. "
            "IBM is headquartered in Armonk.")
    clusters, _ = nlp_pipeline({"t": text})
    ibm = [c for c in clusters if "IBM" in c.label or "IBM" in c.aliases]
    assert len(ibm) == 1


# ------------------------------------------------------------------ класифікація (AUD-002, AUD-008)
def test_programming_language_not_person(nlp_pipeline):
    text = ("Java is a high-level programming language. Java code is compiled to bytecode. "
            "Programmers write Java applications.")
    clusters, _ = nlp_pipeline({"t": text})
    assert by_label(clusters, "Java").class_name in ("Technology", "Software")


def test_single_wrong_hint_does_not_override_many_ner_labels(nlp_pipeline):
    sents = " ".join(f"Ярослав Мудрий правив у Києві {n} року." for n in range(1020, 1032))
    clusters, _ = nlp_pipeline({"t": "Ярослав Мудрий — місто князя. " + sents})
    assert by_label(clusters, "Ярослав Мудрий").class_name == "Person"


# ------------------------------------------------------------------ неназваний суб'єкт
def test_pronoun_subject_resolves_to_main_individual(nlp_pipeline):
    text = "Bill Gates is an American businessman. He co-founded Microsoft with Paul Allen."
    _, rels = nlp_pipeline({"t": text})
    assert ("Microsoft", "foundedBy", "Bill Gates") in triples(rels)


def test_uk_omitted_subject_membership(nlp_pipeline):
    text = "Тарас Шевченко — український поет. Член Кирило-Мефодіївського братства."
    _, rels = nlp_pipeline({"t": text})
    assert ("Тарас Шевченко", "worksFor", "Кирило-Мефодіївське братство") in triples(rels)


def test_relations_have_confidence_and_method(nlp_pipeline):
    _, rels = nlp_pipeline({"t": "Microsoft is headquartered in Redmond."})
    r = next(r for r in rels if r.kind == "semantic")
    assert 0 < r.confidence < 1 and r.method.startswith("path")


# ------------------------------------------------------------------ мови (AUD-005)
@pytest.mark.parametrize("text,lang", [
    ("Это большой город, который был основан в XII веке и является столицей области.", None),
    ("Київ — столиця України, одне з найдавніших міст Європи.", "uk"),
    ("Kyiv is the capital and most populous city of Ukraine.", "en"),
])
def test_language_detection(text, lang):
    assert detect_language(text) == lang


def test_mixed_language_text_uses_model_per_fragment():
    tp = TextProcessor(chunk_chars=200)
    text = ("Kyiv is the capital and most populous city of Ukraine, located on the Dnipro river.\n"
            "Київ — столиця України, розташований на річці Дніпро, одне з найдавніших міст Європи.")
    pt = tp.process("mixed", text)
    assert {d.lang_ for d in pt.docs} == {"en", "uk"}


# ------------------------------------------------------------------ омоніми між джерелами (AUD-004)
def test_cross_source_homonyms_split_by_disjoint_class(nlp_pipeline):
    texts = {"person": "George Washington was an American general. Washington led the army. Washington was born in Virginia.",
             "state": "Seattle is the largest city in Washington. The state of Washington borders Oregon. "
                      "Washington has a large technology industry."}
    clusters, _ = nlp_pipeline(texts)
    wash = [c for c in clusters if c.label in ("Washington", "George Washington")]
    classes = {c.class_name for c in wash}
    assert {"Person", "Location"} <= classes
    loc = next(c for c in wash if c.class_name == "Location")
    assert loc.source_ids == ["state"]


def test_country_and_government_not_split(nlp_pipeline):
    texts = {"a": "Ukraine is a country in Eastern Europe. Ukraine borders Poland.",
             "b": "Ukraine signed an agreement with the European Union. Ukraine joined the organization."}
    clusters, _ = nlp_pipeline(texts)
    assert len([c for c in clusters if c.label == "Ukraine"]) == 1


def test_split_homonyms_unit():
    from collections import Counter
    from app.services.nlp.entity_extractor import EntityExtractor, Mention

    def m(src, cls):
        return Mention(text="Jordan", key="jordan", lang="en", source_id=src, kind="ner", ner_label=None, span=None,
                       type_hint=cls)

    def coarse(ms):
        c = Counter(x.type_hint for x in ms)
        c.pop(None, None)
        return c.most_common(1)[0][0] if c else None
    groups = {"jordan": [m("a", "Person"), m("a", "Person"), m("b", "Location"), m("c", None), m("d", "Organization")]}
    out = EntityExtractor._split_homonyms(groups, coarse)
    assert set(out) == {"jordan", "jordan|location"}
    assert {x.source_id for x in out["jordan"]} == {"a", "c"}  # без класу — до найбільшої групи
    assert {x.source_id for x in out["jordan|location"]} == {"b", "d"}  # Organization сумісна з Location


def test_rare_person_label_does_not_capture_frequent_name(nlp_pipeline):
    """Повторний аудит 2.0: одна помилкова мітка PERSON для «Stackless Python» не повинна перейменовувати
    всі згадки частої назви «Python» у тому ж джерелі."""
    text = " ".join(["Python is a programming language."] * 4 + ["Python supports modules and Python has classes."] * 4
                    + ["Developers like Python.", "Stackless Python is an alternative implementation."])
    clusters, _ = nlp_pipeline({"t": text})
    assert "Python" in labels(clusters)


# ------------------------------------------------------------------ повторний аудит 2.0: переліки та транзитивність
def test_country_list_with_trailing_conjunct_is_not_address(nlp_pipeline):
    _, rels = nlp_pipeline({"t": "The bus is widely used in Japan, Singapore, Hong Kong, and Australia."})
    t = triples(rels)
    assert not [r for r in t if r[1] == "locatedIn" and r[0] in {"Japan", "Singapore", "Hong Kong"}]


def test_transitive_inference_stays_within_sentence(nlp_pipeline):
    text = ("The couple were invited to the Royal Institution in London. "
            "A school named after her opened in London, Ontario, Canada.")
    _, rels = nlp_pipeline({"t": text})
    t = triples(rels)
    assert ("Royal Institution", "locatedIn", "Ontario") not in t
    assert ("Royal Institution", "locatedIn", "Canada") not in t
