"""Збирання залежностей застосунку (простий DI-контейнер)."""
from __future__ import annotations

from dataclasses import dataclass

from fastapi import Request

from app.config import Settings
from app.controllers.jobs import JobManager, JobStore
from app.controllers.ontology_controller import OntologyController
from app.database.db import Database
from app.repositories.ontology_repository import OntologyRepository
from app.services.ontology.ontology_manager import OntologyManager
from app.services.search.search_service import SearchService


@dataclass
class Container:
    settings: Settings
    db: Database
    manager: OntologyManager
    search: SearchService
    jobs: JobManager
    controller: OntologyController

    @classmethod
    def build(cls, settings: Settings, search: SearchService | None = None) -> "Container":
        db = Database(settings.database_path)
        manager = OntologyManager(OntologyRepository(db))
        search = search or SearchService(settings)
        jobs = JobManager(store=JobStore(db))
        controller = OntologyController(settings, search, manager, jobs)
        return cls(settings, db, manager, search, jobs, controller)

    def close(self) -> None:
        self.jobs.shutdown()
        self.db.dispose()


def get_container(request: Request) -> Container:
    return request.app.state.container
