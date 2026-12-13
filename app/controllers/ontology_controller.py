"""OntologyController — координація роботи системи (діаграма класів, рис. 1).

Запускає пошук (SearchService), конвеєр автоматичного формування онтології
(TextProcessor → EntityExtractor → EntityClassifier → RelationExtractor → OntologyBuilder)
та делегує операції редагування/збереження/експорту OntologyManager.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field

from app.config import Settings
from app.controllers.jobs import Job, JobManager
from app.models.errors import ValidationFailed
from app.services.nlp.entity_classifier import EntityClassifier
from app.services.nlp.entity_extractor import EntityExtractor
from app.services.nlp.text_processor import TextProcessor
from app.services.ontology.ontology_builder import OntologyBuilder
from app.services.ontology.ontology_manager import OntologyManager
from app.services.ontology.relation_extractor import RelationExtractor
from app.services.search.base import SearchResult
from app.services.search.search_service import SearchService, validate_query

log = logging.getLogger(__name__)


@dataclass
class AnalysisParams:
    query: str
    num_results: int = 8
    provider: str | None = None
    language: str | None = None
    name: str | None = None
    description: str = ""
    selected: list[SearchResult] | None = None  # джерела, обрані користувачем; None → усі результати пошуку
    exclude_domains: list[str] = field(default_factory=list)
    include_associative: bool = True
    max_individuals: int = 150


class OntologyController:
    def __init__(self, settings: Settings, search: SearchService, manager: OntologyManager, jobs: JobManager,
                 text_processor: TextProcessor | None = None, extractor: EntityExtractor | None = None,
                 classifier: EntityClassifier | None = None, builder: OntologyBuilder | None = None):
        self.settings = settings
        self.search_service = search
        self.manager = manager
        self.jobs = jobs
        self.text_processor = text_processor or TextProcessor()
        self.extractor = extractor or EntityExtractor()
        self.classifier = classifier or EntityClassifier()
        self.builder = builder or OntologyBuilder(manager.validator)

    # ------------------------------------------------------------------ пошук
    def search(self, query: str, num_results: int, provider: str | None, language: str | None,
               exclude_domains: list[str]) -> list[SearchResult]:
        return self.search_service.search(query, num_results, provider, language, exclude_domains)

    # ------------------------------------------------------------------ автоматичне формування
    def start_analysis(self, p: AnalysisParams) -> Job:
        p.query = validate_query(p.query)
        if p.selected is not None and not p.selected:
            raise ValidationFailed("Не обрано жодного джерела для аналізу")
        if p.selected is None:
            self.search_service.get_provider(p.provider)  # одразу повідомити про відсутній ключ
        public = {"query": p.query, "num_results": p.num_results, "provider": p.provider, "language": p.language,
                  "selected_count": len(p.selected) if p.selected is not None else None}
        return self.jobs.submit("analysis", public, lambda job: self._pipeline(job, p))

    def _pipeline(self, job: Job, p: AnalysisParams) -> dict:
        # 1. Веб-пошук
        if p.selected is None:
            job.set_stage("search", 3, f"Пошук: «{p.query}»")
            results = self.search_service.search(p.query, p.num_results, p.provider, p.language, p.exclude_domains)
            usable = [r for r in results if not r.excluded_reason]
            job.info(f"Отримано результатів: {len(results)}, придатних для аналізу: {len(usable)}")
            if not usable:
                raise ValidationFailed("Пошук не повернув жодного придатного результату")
        else:
            job.set_stage("search", 3, f"Використання обраних джерел: {len(p.selected)}")
            results = self.search_service.filter_results(p.selected, p.exclude_domains)
        provider = (results[0].provider if results else p.provider) or ""
        if any(r.is_test_data for r in results):
            job.info("УВАГА: використовується ТЕСТОВИЙ корпус, а не справжній веб-пошук", "warning")

        # 2. Завантаження сторінок
        job.set_stage("fetch", 8)

        def on_fetch(done: int, total: int, url: str) -> None:
            job.set_stage("fetch", 8 + int(32 * done / max(total, 1)), f"Завантажено {done}/{total}: {url[:90]}")

        docs = self.search_service.fetch_documents(results, on_fetch)
        for d in docs:
            if d.status != "ok":
                job.info(f"Пропущено {d.url[:90]}: {d.error}", "warning")
        ok_docs = [d for d in docs if d.status == "ok"]
        if not ok_docs:
            raise ValidationFailed("Не вдалося отримати текст із жодного джерела",
                                   {"failed": [{"url": d.url, "error": d.error} for d in docs]})

        # 3. Попередня обробка
        processed = []
        for n, d in enumerate(ok_docs, 1):
            job.set_stage("preprocess", 40 + int(25 * n / len(ok_docs)), f"Обробка тексту {n}/{len(ok_docs)}")
            # AUD-005: мова визначається для кожного джерела й фрагмента; мова пошуку — лише підказка для дуже коротких текстів
            pt = self.text_processor.process(d.url, d.text, p.language)
            d.language = pt.language
            if pt.error:
                d.status, d.error = "skipped", pt.error
                job.info(f"Пропущено {d.url[:90]}: {pt.error}", "warning")
                continue
            langs = sorted({doc.lang_ for doc in pt.docs})
            job.info(f"Мова джерела {d.url[:90]}: {', '.join(langs)}")
            if pt.skipped:
                job.info(f"У джерелі {d.url[:90]} пропущено фрагментів непідтримуваною мовою: {len(pt.skipped)}",
                         "warning")
            processed.append(pt)
        if not processed:
            raise ValidationFailed("Жоден текст не вдалося обробити (непідтримувана мова або порожній вміст)")

        # 4–6. Індивіди, класи, відношення
        job.set_stage("entities", 70)
        extractor = EntityExtractor(self.extractor.min_term_freq, self.extractor.min_techname_freq,
                                    self.extractor.max_terms)  # окремий екземпляр — потокобезпечно
        clusters = extractor.extract(processed)
        for sid, reason in extractor.skipped_chunks:
            job.info(f"Пропущено фрагмент тексту {sid[:90]}: {reason}", "warning")
        job.info(f"Виявлено кандидатів-індивідів: {len(clusters)}")
        if not clusters:
            raise ValidationFailed("У текстах не виявлено жодного індивіда")
        job.set_stage("classify", 78)
        self.classifier.classify(clusters)
        job.set_stage("relations", 84)
        rel_extractor = RelationExtractor(self.settings.min_cooccurrence_for_association,
                                          include_associative=p.include_associative)
        relations = rel_extractor.extract(clusters)
        job.info(f"Знайдено відношень: {len(relations)}")

        # 7. Формування
        job.set_stage("build", 92)
        ont, stats = self.builder.build(
            name=(p.name or p.query)[:200], description=p.description or f"Автоматично сформована онтологія за "
            f"запитом «{p.query}»", query=p.query, base_iri=self.settings.base_iri, provider=provider,
            documents=docs, clusters=clusters, relations=relations, max_individuals=p.max_individuals)

        # 8. Збереження
        job.set_stage("save", 97)
        oid = self.manager.save(ont)
        return {"ontology_id": oid, "stats": stats, "is_test_data": ont.is_test_data}
