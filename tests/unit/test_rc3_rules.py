"""RC3: класифікація програмних продуктів, очищення технічних текстів, точкові правила відношень.
Тексти складено окремо від наборів оцінювання й від сторінок перевірки Serper."""
from tests.conftest import triples


def by_label(clusters, label):
    return [c for c in clusters if c.label == label]


SOFTWARE = {"Software", "Technology"}


def test_version_number_marks_software(nlp_pipeline):
    clusters, _ = nlp_pipeline({"t": "Ruby 3.2 improved the speed of the runtime. Ruby 3.3 was released in December. "
                                     "Many teams upgraded to Ruby 3.3 quickly."})
    (ruby,) = by_label(clusters, "Ruby")
    assert ruby.class_name in SOFTWARE, ruby.classification_note


def test_dates_are_not_versions(nlp_pipeline):
    clusters, _ = nlp_pipeline({"t": "Київ 12.03.2020 прийняв делегацію. Делегація прибула до Києва."})
    assert all(c.class_name not in SOFTWARE for c in by_label(clusters, "Київ"))


def test_same_software_in_several_sources_is_one_individual(nlp_pipeline):
    clusters, _ = nlp_pipeline({
        "a": "Haskell is a purely functional programming language. Haskell has a strong static type system.",
        "b": "Developers compile Haskell code with the GHC compiler. The Haskell syntax is concise.",
        "c": "Haskell programmers use the interpreter for experiments. Haskell libraries are on Hackage."})
    hs = by_label(clusters, "Haskell")
    assert len(hs) == 1
    assert hs[0].class_name in SOFTWARE, hs[0].classification_note


def test_distant_like_after_plural_type_noun(nlp_pipeline):
    clusters, _ = nlp_pipeline({"t": "The toolkit ships several libraries that help analysts build statistical "
                                     "models faster and with fewer errors, like Statsmodels, Pingouin and Lifelines."})
    # (перелік із двох назв через «and» NER часто зливає в одну назву — окреме обмеження, див. звіт RC3)
    for name in ("Statsmodels", "Pingouin", "Lifelines"):
        found = by_label(clusters, name)
        assert found and found[0].class_name in SOFTWARE, name


def test_distant_like_keeps_places(nlp_pipeline):
    clusters, _ = nlp_pipeline({"t": "He visited several countries in Europe over many years with his family, "
                                     "like France and Spain."})
    assert by_label(clusters, "France")[0].class_name == "Location"


def test_mixed_list_of_rulers_and_places_keeps_places(nlp_pipeline):
    text = ("Князь розподілив землі між синами: Ізяслав отримав Київ, Святослав — Чернігів, Всеволод — Переяслав, "
            "В'ячеслав — Смоленськ. Ізяслав княжив у Києві. Святослав княжив у Чернігові. Всеволод княжив у Переяславі.")
    clusters, _ = nlp_pipeline({"t": text})
    for place in ("Смоленськ", "Переяслав"):
        assert all(c.class_name != "Person" for c in by_label(clusters, place)), place


# ------------------------------------------------------------------ очищення технічних текстів
def test_code_lines_and_commands_are_removed():
    from app.services.nlp.text_processor import TextProcessor
    text = ("Quickstart for the Orbix toolkit, which helps analysts process large tables.\n"
            "pip install orbix\n"
            "import orbix as ob\n"
            "tbl = ob.read_table(\"data.csv\", sep=\";\")\n"
            "tbl.describe(axis=0)\n"
            "# result: 42 rows\n"
            "Orbix was created by Mira Holm at Delft University of Technology in 2019.")
    out = TextProcessor().clean(text)
    assert "pip install" not in out and "import orbix" not in out and "read_table" not in out
    assert "describe(" not in out and "# result" not in out
    assert "Orbix was created by Mira Holm" in out and "Quickstart for the Orbix toolkit" in out


def test_prose_about_software_is_kept():
    from app.services.nlp.text_processor import TextProcessor
    lines = ["Nearly every analyst working in Kotlin relies on the Ktor framework for services.",
             "In Kotlin, println(x) writes the value of x to the console.",
             "Docker containers simplify deployment of web applications in large companies.",
             "Return of the Jedi was released in 1983 and became very popular."]
    out = TextProcessor().clean("\n".join(lines))
    for line in lines:
        assert line in out


def test_code_fragments_are_not_individuals(nlp_pipeline):
    clusters, _ = nlp_pipeline({"t": "Older releases used banker's rounding, so round(0.5) returned 0 in Zeta. "
                                     "The call np.int64(7).reshape(3) failed in Zeta as well."})
    labels = {c.label for c in clusters}
    assert not any("(" in lb or "np." in lb for lb in labels), labels


def test_unbalanced_bracket_is_trimmed():
    from app.services.nlp.entity_extractor import _strip_span
    from app.services.nlp.nlp_models import registry
    doc = registry.get("en")("She headed the Radium Institute (Institut du radium) in Paris.")
    sp = _strip_span(doc[3:8])  # «Radium Institute (Institut du»
    assert sp is not None and sp.text == "Radium Institute"


def test_wiki_maintenance_marks_are_removed():
    from app.services.nlp.text_processor import TextProcessor
    out = TextProcessor().clean("As of 2026[update]Python Software Foundation supports the project in Delft. "
                                "Князь помер у Білгороді[к 1] навесні того року.[non-primary source needed]")
    assert "[" not in out and "2026 Python Software Foundation" in out and "Білгороді навесні" in out


# ---------------------------------------------------------------- RC3: переліки означень і відношення
def test_coordinated_adjectives_with_shared_noun_are_separate_names(nlp_pipeline):
    clusters, _ = nlp_pipeline({"t": "Ворохта знаходиться в Івано-Франківській області. Хребет займає територію "
                                     "Закарпатської, Львівської та Чернівецької областей."})
    labels = {c.label for c in clusters}
    for name in ("Івано-Франківська область", "Закарпатська область", "Львівська область", "Чернівецька область"):
        assert name in labels, labels
    # урізаних назв-означень («Івано», «Львівська») немає
    assert not labels & {"Івано", "Львівська", "Закарпатська", "Чернівецька"}


def test_members_of_one_adjective_list_are_not_related(nlp_pipeline):
    _, rels = nlp_pipeline({"t": "Хребет займає територію Закарпатської, Львівської та Чернівецької областей."})
    names = {"Закарпатська область", "Львівська область", "Чернівецька область"}
    assert not [r for r in triples(rels) if r[0] in names and r[2] in names]


def test_region_in_parentheses_is_a_qualifier_not_an_alias(nlp_pipeline):
    clusters, rels = nlp_pipeline({"t": "Дістатися можна від села Говерла (Івано-Франківська область) "
                                        "чи Бистрець (Закарпатська область)."})
    (hov,) = by_label(clusters, "Говерла")
    assert all("область" not in m.text for m in hov.mentions)
    assert ("Говерла", "locatedIn", "Івано-Франківська область") in triples(rels)


def test_renaming_is_not_location_inside(nlp_pipeline):
    _, rels = nlp_pipeline({"t": "Місто Юріїв (нині — Тарту) заснував Ярослав Мудрий."})
    assert not [r for r in triples(rels) if r[1] == "locatedIn"]


def test_genitive_administrative_unit_address(nlp_pipeline):
    _, rels = nlp_pipeline({"t": "Ділянка розташована у місті Буча Київської області. "
                                 "Він народився в селі Гусятин Тернопільської області."})
    t = triples(rels)
    assert ("Буча", "locatedIn", "Київська область") in t
    assert ("Гусятин", "locatedIn", "Тернопільська область") in t
