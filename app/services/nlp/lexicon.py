"""Мовні лексикони для NLP-модуля (англійська та українська).

Усі списки — лематизовані форми (spaCy lemma_, нижній регістр).
Розширення на нову мову = новий набір словників у цьому модулі.
"""
from __future__ import annotations

# --------------------------------------------------------------------------- NER → клас
NER_CLASS_MAP = {
    "en": {"PERSON": "Person", "ORG": "Organization", "GPE": "Location", "LOC": "Location", "FAC": "Location",
           "EVENT": "Event", "PRODUCT": "Product", "WORK_OF_ART": "CreativeWork", "LAW": "LegalAct"},
    "uk": {"PER": "Person", "ORG": "Organization", "LOC": "Location"},
}

# --------------------------------------------------------------------------- родові слова (гіперніми)
# Використовуються в шаблонах «X is a <HEAD>», «<HEADs> such as X», «компанія X», «X — це <HEAD>»
TYPE_HEADS = {
    "en": {
        **dict.fromkeys(["company", "corporation", "firm", "startup", "organization", "organisation", "university",
                         "institute", "agency", "foundation", "nonprofit", "laboratory", "lab", "bank", "ministry",
                         "government", "publisher", "consortium", "conglomerate", "subsidiary", "manufacturer",
                         "retailer", "party", "college", "school", "team", "club", "association", "society",
                         "committee", "council", "enterprise", "brand"], "Organization"),
        **dict.fromkeys(["city", "country", "state", "region", "province", "capital", "town", "village", "continent",
                         "river", "island", "county", "district", "nation", "republic", "mountain", "lake", "sea"],
                        "Location"),
        **dict.fromkeys(["framework", "library", "software", "application", "app", "browser", "database", "compiler",
                         "editor", "package", "api", "chatbot", "toolkit", "sdk", "ide", "interpreter", "os",
                         "suite", "assistant", "software program", "computer program", "tool", "utility", "plugin",
                         "plug-in", "extension", "firmware", "middleware", "game", "video game"], "Software"),
        **dict.fromkeys(["technology", "technique", "method", "algorithm", "protocol", "architecture", "paradigm",
                         "standard", "language", "programming language", "neural network"], "Technology"),
        **dict.fromkeys(["operating system", "search engine", "web browser", "web framework", "language model",
                         "social network", "mobile app", "web service", "database system", "cloud platform"],
                        "Software"),
        **dict.fromkeys(["conference", "war", "battle", "election", "summit", "festival", "championship", "olympics",
                         "tournament", "revolution", "crisis", "pandemic", "competition", "expo", "exhibition",
                         "ceremony", "hackathon", "conflict"], "Event"),
        **dict.fromkeys(["scientist", "engineer", "entrepreneur", "businessman", "businesswoman", "politician",
                         "writer", "physicist", "mathematician", "researcher", "professor", "poet", "artist",
                         "programmer", "inventor", "economist", "philosopher", "chemist", "biologist", "actor",
                         "singer", "investor", "founder", "ceo", "developer", "journalist", "novelist"], "Person"),
        **dict.fromkeys(["product", "device", "smartphone", "phone", "car", "vehicle", "chip", "processor", "console",
                         "computer", "laptop", "tablet", "aircraft", "rocket", "satellite", "drone"], "Product"),
        **dict.fromkeys(["book", "novel", "film", "movie", "album", "song", "paper", "series", "poem", "opera",
                         "symphony", "play", "painting", "magazine", "newspaper"], "CreativeWork"),
        **dict.fromkeys(["law", "regulation", "act", "directive", "treaty", "constitution"], "LegalAct"),
    },
    "uk": {
        **dict.fromkeys(["компанія", "корпорація", "фірма", "організація", "університет", "інститут", "агентство",
                         "фонд", "лабораторія", "банк", "міністерство", "уряд", "стартап", "виробник", "партія",
                         "академія", "асоціація", "товариство", "підприємство", "концерн", "холдинг", "видавництво"],
                        "Organization"),
        **dict.fromkeys(["місто", "країна", "держава", "область", "регіон", "столиця", "село", "континент", "річка",
                         "острів", "район", "республіка", "гора", "озеро", "море", "селище", "хутір", "повіт", "губернія",
                         "волость", "воєводство", "громада", "край"], "Location"),
        **dict.fromkeys(["бібліотека", "фреймворк", "програма", "застосунок", "додаток", "браузер", "компілятор",
                         "редактор", "пакет", "сервіс", "чат-бот", "інтерпретатор", "операційний система",
                         "пошуковий система", "мовний модель", "соціальний мережа", "утиліта", "плагін",
                         "розширення", "гра", "відеогра", "програмний забезпечення"], "Software"),
        **dict.fromkeys(["технологія", "метод", "алгоритм", "протокол", "архітектура", "парадигма", "стандарт", "мова"],
                        "Technology"),
        **dict.fromkeys(["конференція", "війна", "битва", "вибори", "саміт", "фестиваль", "чемпіонат", "олімпіада",
                         "турнір", "революція", "криза", "пандемія", "змагання", "виставка", "форум", "хакатон",
                         "конфлікт"],
                        "Event"),
        **dict.fromkeys(["вчений", "науковець", "інженер", "підприємець", "політик", "письменник", "фізик",
                         "математик", "дослідник", "професор", "поет", "художник", "програміст", "винахідник",
                         "економіст", "філософ", "хімік", "актор", "співак", "інвестор", "засновник", "президент"],
                        "Person"),
        **dict.fromkeys(["продукт", "пристрій", "смартфон", "телефон", "автомобіль", "чип", "процесор", "комп'ютер",
                         "ноутбук", "планшет", "літак", "ракета", "супутник", "дрон"], "Product"),
        **dict.fromkeys(["книга", "роман", "фільм", "альбом", "пісня", "стаття", "поема", "серіал", "кінострічка",
                         "п'єса", "повість", "вірш", "збірка", "опера", "картина", "журнал", "газета", "твір"],
                        "CreativeWork"),
        **dict.fromkeys(["закон", "регламент", "директива", "договір", "конституція", "кодекс"], "LegalAct"),
    },
}

# Ознаки в назві сутності (токени назви, нижній регістр)
NAME_CUES = {
    "en": {
        **dict.fromkeys(["inc", "corp", "corporation", "ltd", "llc", "gmbh", "university", "institute", "foundation",
                         "company", "group", "agency", "association", "laboratories", "labs", "bank", "college",
                         "ministry", "academy", "committee", "council", "court", "tribunal", "party", "museum",
                         "theatre", "theater", "society", "union", "federation", "league", "consortium", "school",
                         "factory", "works", "motorenwerke", "fabrik", "flugmaschinenfabrik"], "Organization"),
        **dict.fromkeys(["conference", "summit", "war", "olympics", "championship", "festival", "expo", "cup",
                         "revolution", "election", "elections", "battle", "pandemic", "crisis", "uprising"], "Event"),
        **dict.fromkeys(["act", "regulation", "directive", "treaty"], "LegalAct"),
        # RC2: географічні родові слова в назві («Scotia Plate», «Iberian Peninsula», «Graubünden Canton»)
        **dict.fromkeys(["plate", "peninsula", "river", "sea", "ocean", "island", "islands", "mountains", "valley",
                         "bay", "gulf", "strait", "basin", "desert", "county", "province", "region", "district",
                         "canton", "lake", "coast", "channel"], "Location"),
        **dict.fromkeys(["symphony", "sonata", "concerto", "suite", "requiem", "opera", "novel", "trilogy"],
                        "CreativeWork"),
    },
    "uk": {
        **dict.fromkeys(["університет", "інститут", "фонд", "компанія", "корпорація", "агентство", "асоціація",
                         "академія", "банк", "міністерство", "тов", "пат", "театр", "суд", "трибунал", "завод",
                         "комбінат", "комітет", "товариство", "спілка", "партія", "музей", "гімназія", "колегіум",
                         "училище", "ліцей", "консерваторія", "бібліотека", "видавництво", "братство"],
                        "Organization"),
        **dict.fromkeys(["конференція", "саміт", "війна", "олімпіада", "чемпіонат", "фестиваль", "форум", "битва",
                         "повстання", "революція"], "Event"),
        **dict.fromkeys(["закон", "регламент", "кодекс"], "LegalAct"),
        # RC2: адміністративні та географічні одиниці в назві — локації, а не організації
        # («Львівська міська громада», «Харківська агломерація», «Шацьке поозер'я»)
        **dict.fromkeys(["громада", "агломерація", "область", "район", "повіт", "губернія", "волость", "воєводство",
                         "край", "регіон", "округ", "князівство", "маркграфство", "королівство", "низовина",
                         "височина", "плато", "півострів", "острів", "затока", "поозер'я", "узбережжя",
                         "водосховище", "долина", "хребет", "гори"], "Location"),
    },
}
# Однослівні назви історико-географічних регіонів на «-щина» («Київщина», «Холмщина») — локації
REGION_SUFFIXES = {"uk": ("щина",), "en": ()}
REGION_SUFFIX_EXCEPTIONS = {"батьківщина", "вітчизна"}

# Контекстні слова поруч зі згадкою, що вказують на програмний продукт
SOFTWARE_CONTEXT = {
    "en": {"software", "library", "framework", "open-source", "source", "app", "application", "programming",
           "api", "release", "version", "download", "install", "browser", "platform", "code", "package", "github",
           "repository", "operating"},
    "uk": {"програмний", "бібліотека", "фреймворк", "відкритий", "застосунок", "програмування", "версія",
           "встановити", "платформа", "код", "репозиторій", "операційний", "програма"},
}

# AUD-008: сильний програмний контекст — переважає мітки NER ORG/PERSON (мови програмування, ПЗ)
STRONG_SOFTWARE_CONTEXT = {
    "en": {"programming", "software", "compiler", "compiled", "compile", "bytecode", "interpreter", "interpreted",
           "runtime", "syntax", "library", "framework", "open-source", "source code", "codebase",
           "operating system", "kernel", "api", "programmer", "programmers", "scripting"},
    "uk": {"програмування", "програмний", "компілятор", "інтерпретатор", "синтаксис", "бібліотека", "фреймворк",
           "операційний", "програміст", "скриптовий", "байт-код", "код"},
}
# слова поруч, що вказують на мову/технологію (а не конкретний програмний продукт)
TECH_LANGUAGE_CONTEXT = {"en": {"language", "languages", "syntax", "programming"}, "uk": {"мова", "мови", "синтаксис"}}

# Головні слова термінів-технологій (для виявлення неіменованих сутностей: «machine learning»)
TECH_TERM_HEADS = {
    "en": {"learning", "intelligence", "network", "processing", "vision", "computing", "blockchain", "recognition",
           "algorithm", "protocol", "database", "encryption", "robotics", "analytics", "mining", "cryptography",
           "language", "model", "reality", "printing", "engine", "translation", "storage", "detection", "system",
           "segmentation", "classification", "regression", "transformer", "graph", "ontology", "web", "internet"},
    "uk": {"навчання", "інтелект", "мережа", "обробка", "зір", "обчислення", "блокчейн", "розпізнавання", "алгоритм",
           "протокол", "шифрування", "робототехніка", "аналітика", "криптографія", "модель", "мова", "реальність",
           "друк", "переклад", "система", "класифікація", "онтологія", "інтернет", "база"},
}
CONCEPT_TERM_HEADS = {
    "en": {"management", "economy", "policy", "security", "theory", "support", "decision", "knowledge", "science",
           "development", "governance", "sustainability", "privacy", "ethics", "medicine", "education", "energy"},
    "uk": {"управління", "економіка", "політика", "безпека", "теорія", "підтримка", "рішення", "знання", "наука",
           "розвиток", "етика", "медицина", "освіта", "енергетика"},
}

# Шум: службові «сутності», типові для вебсторінок
NOISE_ENTITIES = {
    "cookie", "cookies", "privacy policy", "terms of use", "terms", "copyright", "all rights reserved",
    "subscribe", "newsletter", "click", "read more", "share", "login", "sign in", "реклама",
    "january", "february", "march", "april", "june", "july", "august", "september", "october", "november",
    "december", "monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday",
    # BUG-004: загальні технічні скорочення не є іменованими індивідами
    "api", "apis", "ai", "it", "ceo", "cto", "cfo", "gpu", "cpu", "sdk", "http", "https", "ui", "ux", "ml", "nlp",
    "json", "xml", "css", "sql", "os", "id", "usb", "ram", "ші", "ит", "іт",
    "bc", "bce", "ad", "ce", "до н. е", "н. е", "ст", "тис", "млн", "млрд",
    # AUD-007: позначки мов і скорочення з енциклопедичних вставок («лат. Leopolis», «МФА»)
    "мфа", "укр", "лат", "пол", "нім", "англ", "рос", "фр", "ісп", "іт", "біл", "крим", "івр", "їд", "заст",
    "д.-грец", "ст.-слов", "д.-рус", "латиніз", "стилізовано", "прослухати", "вікіпедія", "wikipedia",
    "архівовано", "wayback machine", "вікісховище", "commons",
    "підписатися", "увійти", "поділитися", "читати далі", "edit", "isbn", "doi", "pdf", "html", "url", "faq", "rss",
}

DETERMINERS = {"the", "a", "an", "this", "that", "these", "those"}
ORG_SUFFIXES = {"inc", "corp", "corporation", "ltd", "llc", "co", "plc", "gmbh", "ag", "sa", "тов", "пат", "ат"}
ACRONYM_STOP = {"of", "and", "the", "for", "&", "і", "та", "й"}
