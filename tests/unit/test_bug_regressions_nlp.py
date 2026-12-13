"""Регресійні тести для підтверджених дефектів NLP (див. reports/bugs)."""
from tests.conftest import triples


def test_bug001_no_relation_across_subordinate_clause(nlp_pipeline):
    """BUG-001: відношення не повинно «перестрибувати» через підрядне речення."""
    text = ("Google was founded by Larry Page and Sergey Brin while they were students at Stanford University. "
            "DeepMind, a research laboratory based in London, was acquired by Google in 2014.")
    _, rels = nlp_pipeline({"t": text})
    t = triples(rels)
    assert ("Google", "foundedBy", "Larry Page") in t
    assert ("Google", "foundedBy", "Sergey Brin") in t
    assert ("DeepMind", "acquiredBy", "Google") in t
    assert ("Google", "foundedBy", "Stanford University") not in t
    assert ("Stanford University", "foundedBy", "Larry Page") not in t
    assert ("Google", "locatedIn", "London") not in t


def test_bug002_definition_beats_conflicting_ner_and_ties_unclassified(nlp_pipeline):
    """BUG-002: визначення «X is a <тип>» має переважати помилкову мітку NER; нічия → некласифіковано."""
    text = ("Keras is a deep learning library written by François Chollet. Keras is part of TensorFlow. "
            "SpaceX is an American aerospace company founded by Elon Musk in 2002. "
            "SpaceX is headquartered in Hawthorne, California. SpaceX developed the Falcon 9 rocket.")
    clusters, _ = nlp_pipeline({"t": text})
    by = {c.label: c for c in clusters}
    assert by["Keras"].class_name != "Person"
    assert by["SpaceX"].class_name == "Organization"
    for c in clusters:
        if c.class_name is not None:
            assert c.confidence is not None and c.confidence > 0.5


def test_bug003_sentence_boundary_respected(nlp_pipeline):
    """BUG-003: два речення не повинні зливатися в одне (хибне відношення Shotwell → NASA)."""
    text = "Gwynne Shotwell is the president of SpaceX. Bill Nelson worked for NASA as its administrator."
    _, rels = nlp_pipeline({"t": text})
    t = triples(rels)
    assert ("Bill Nelson", "worksFor", "NASA") in t
    assert ("Gwynne Shotwell", "worksFor", "NASA") not in t


def test_bug004_generic_acronym_not_an_individual(nlp_pipeline):
    """BUG-004: загальне скорочення (API) не є індивідом-організацією."""
    text = "Keras is part of TensorFlow and provides a high-level API. The API is simple."
    clusters, rels = nlp_pipeline({"t": text})
    assert "API" not in {c.label for c in clusters}


def test_bug005_short_valid_texts_language_detected():
    """BUG-005: короткі коректні англійські/українські тексти не повинні відкидатися як «непідтримувана мова»."""
    from app.services.nlp.nlp_models import detect_language
    assert detect_language("Bill Gates founded Microsoft.") == "en"
    assert detect_language("Steve Jobs founded Apple. Steve Wozniak co-founded Apple too.") == "en"
    assert detect_language("Тарас Шевченко народився в Моринцях.") == "uk"
    assert detect_language("Москва является столицей, это крупнейший город страны.") is None
    assert detect_language("Der schnelle braune Fuchs springt über den faulen Hund im Wald.") is None


def test_bug009_ukrainian_names_normalized(nlp_pipeline):
    """BUG-009: українські назви в непрямих відмінках не повинні давати хибні назви/дублікати («Кий», «Харко»)."""
    text = ("Офіс компанії MacPaw розташований у Києві. Київ є столицею України. "
            "Компанія Kharkiv Software розташована в Харкові. Харків є великим містом. "
            "Національна академія наук України розташована в Києві. Іван Франко працював у Львові. Львів є містом.")
    clusters, _ = nlp_pipeline({"t": text})
    labels = [c.label for c in clusters]
    assert "Кий" not in labels and "Харко" not in labels and "Львов" not in labels
    assert labels.count("Київ") == 1 and labels.count("Харків") == 1 and labels.count("Львів") == 1
    assert "Національна академія наук України" in labels


def test_bug010_evidence_contains_both_entities(nlp_pipeline):
    """BUG-010: підстава відношення в довгому «реченні» має містити обидві згадки."""
    filler = ", ".join(f"the catalogue entry number {i} lists generic shared vocabulary terms" for i in range(30))
    text = (f"Researchers compared many resources including {filler}, and Paris and Berlin were mentioned together, "
            f"and again Paris and Berlin were compared by analysts in the same long list without any full stop "
            f"while Paris and Berlin appear once more. Paris and Berlin are cities.")
    _, rels = nlp_pipeline({"t": text}, min_cooc=1)
    assert rels
    for r in rels:
        assert len(r.evidence) <= 1000
        assert any(m.text in r.evidence for m in r.subject.mentions), r.evidence[:120]
        assert any(m.text in r.evidence for m in r.object.mentions), r.evidence[:120]


def test_bug012_no_double_counted_mentions():
    """BUG-012: одна позиція тексту не може бути двома згадками (techname + repeat)."""
    from collections import Counter

    from app.services.nlp.entity_extractor import EntityExtractor
    from app.services.nlp.text_processor import TextProcessor
    text = ("SpaceX is a company. Engineers at SpaceX build rockets. SpaceX launched a satellite. "
            "Analysts praised SpaceX again. Later SpaceX hired staff.")
    ms = EntityExtractor().extract_mentions([TextProcessor().process("t", text)])
    pos = Counter((id(m.span.doc), m.span.start) for m in ms)
    assert all(v == 1 for v in pos.values())
    assert sum(1 for m in ms if m.text == "SpaceX") == text.count("SpaceX")


def test_bug012_single_conflicting_hint_does_not_dominate():
    """BUG-012: «space program» не робить організацію програмним продуктом; суперечливі підказки не масштабуються."""
    from app.services.nlp.entity_classifier import EntityClassifier
    from app.services.nlp.entity_extractor import EntityExtractor
    from app.services.nlp.text_processor import TextProcessor
    text = ("Zentrix is an aerospace company based in Denver. In 2005, Zentrix announced a commercial space "
            "program, a program that would run for a decade. Zentrix hired engineers. Zentrix opened a factory. "
            "Zentrix signed a contract. Zentrix tested an engine.")
    cl = EntityClassifier().classify(EntityExtractor().extract([TextProcessor().process("t", text)]))
    z = next(c for c in cl if c.label == "Zentrix")
    assert z.class_name == "Organization", z.classification_note
    assert "Software" not in z.classification_note


def test_bug013_no_locatedin_between_coordinated_list_items(nlp_pipeline):
    """BUG-013: елементи одного переліку не пов'язуються між собою відношенням locatedIn."""
    text = ("The company operates launch sites at Cape Canaveral and Kennedy Space Center in Florida, "
            "Vandenberg in California, and Starbase in Texas.")
    _, rels = nlp_pipeline({"t": text})
    t = triples(rels)
    for bad in [("Florida", "locatedIn", "California"), ("Texas", "locatedIn", "California"),
                ("Florida", "locatedIn", "Texas"), ("Texas", "locatedIn", "Kennedy Space Center")]:
        assert bad not in t, t


def test_bug013_launch_is_not_founding(nlp_pipeline):
    """BUG-013: «launched astronauts» не означає заснування/розробку."""
    text = ("In May 2020, SpaceX launched two NASA astronauts, Doug Hurley and Bob Behnken, into orbit aboard "
            "the Crew Dragon spacecraft.")
    _, rels = nlp_pipeline({"t": text})
    assert not any(p in ("foundedBy", "developedBy") and ("Hurley" in o or "Behnken" in o) for _, p, o in triples(rels))


def test_bug014_reference_fragments_do_not_corrupt_parse_tree(nlp_pipeline):
    """BUG-014: фрагменти бібліографії «…". SpaceX. July 10, 2008» не повинні ламати дерево залежностей."""
    from app.services.nlp.nlp_models import registry
    texts = ['Musk founded the company in 2002 (see press release). SpaceX. July 10, 2008. Falcon 1 reached orbit.',
             '"Falcon 9 Launch Update". SpaceX. July 20, 2008. Retrieved later. Google was founded by Larry Page.']
    nlp = registry.get("en")
    for t in texts:
        doc = nlp(t)
        for tok in doc:
            assert not (tok.head.i == tok.i and tok.dep_ == "" and not tok.is_sent_start), (tok.i, tok.text)
        for ent in doc.ents:
            ent.root  # не повинно кидати RuntimeError E039
    _, rels = nlp_pipeline({"a": texts[0], "b": texts[1]})
    assert ("Google", "foundedBy", "Larry Page") in triples(rels)


def test_bug014_one_bad_chunk_does_not_fail_whole_extraction(monkeypatch):
    """BUG-014: непередбачена помилка на одному фрагменті тексту не зупиняє аналіз інших."""
    from app.services.nlp.entity_extractor import EntityExtractor
    from app.services.nlp.text_processor import TextProcessor
    tp = TextProcessor()
    good = tp.process("good", "Bill Gates founded Microsoft in Albuquerque.")
    bad = tp.process("bad", "Larry Page founded Google in California.")
    ex = EntityExtractor()
    orig = ex._pattern_candidates

    def boom(doc, lang):
        if "Google" in doc.text:
            raise RuntimeError("[E039] simulated invalid parse tree")
        return orig(doc, lang)
    monkeypatch.setattr(ex, "_pattern_candidates", boom)
    clusters = ex.extract([good, bad])
    assert "Microsoft" in {c.label for c in clusters}
    assert ex.skipped_chunks and ex.skipped_chunks[0][0] == "bad"
