"""Фонові задачі для тривалих операцій (веб-пошук + NLP), щоб не блокувати сервер."""
from __future__ import annotations

import json
import logging
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Callable

from sqlalchemy import delete, select

from app.database.orm import JobRow
from app.models.errors import AppError
from app.models.ontology import new_id, utcnow

log = logging.getLogger(__name__)

STAGES = [
    ("search", "Веб-пошук"),
    ("fetch", "Завантаження сторінок"),
    ("preprocess", "Попередня обробка тексту"),
    ("entities", "Виявлення індивідів"),
    ("classify", "Класифікація індивідів"),
    ("relations", "Визначення відношень"),
    ("build", "Формування онтології"),
    ("save", "Збереження"),
]


class JobCancelled(Exception):
    pass


@dataclass
class Job:
    id: str
    kind: str
    params: dict
    status: str = "queued"  # queued | running | completed | failed | cancelled
    stage: str | None = None
    stage_label: str | None = None
    progress: int = 0
    log: list[dict] = field(default_factory=list)
    result: dict | None = None
    error: dict | None = None
    created_at: datetime = field(default_factory=utcnow)
    finished_at: datetime | None = None
    cancel_requested: bool = False
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)
    _on_change: Callable[["Job"], None] | None = field(default=None, repr=False)

    def changed(self) -> None:
        if self._on_change is not None:
            self._on_change(self)

    def set_stage(self, stage: str, progress: int, message: str | None = None) -> None:
        if self.cancel_requested:
            raise JobCancelled()
        with self._lock:
            self.stage = stage
            self.stage_label = dict(STAGES).get(stage, stage)
            self.progress = max(self.progress, min(100, progress))
        self.info(message or self.stage_label)
        self.changed()

    def info(self, message: str, level: str = "info") -> None:
        with self._lock:
            self.log.append({"time": utcnow().isoformat(), "level": level, "message": message})
            if len(self.log) > 300:
                del self.log[:100]

    def snapshot(self) -> dict:
        with self._lock:
            return {"id": self.id, "kind": self.kind, "status": self.status, "stage": self.stage,
                    "stage_label": self.stage_label, "progress": self.progress, "log": list(self.log[-50:]),
                    "result": self.result, "error": self.error, "params": self.params,
                    "created_at": self.created_at, "finished_at": self.finished_at,
                    "stages": [{"id": s, "label": l} for s, l in STAGES]}


class JobStore:
    """AUD-017: збереження знімків задач у SQLite. Задачі, що виконувались під час зупинки сервера,
    після запуску позначаються як перервані (продовжити виконання неможливо — стан NLP-конвеєра не серіалізується)."""

    def __init__(self, db, keep: int = 200):
        self.db = db
        self.keep = keep

    def save(self, job: Job) -> None:
        snap = job.snapshot()
        snap.pop("stages", None)
        snap["log"] = snap["log"][-50:]
        data = json.dumps(snap, ensure_ascii=False, default=str)
        try:
            with self.db.session() as s:
                row = s.get(JobRow, job.id)
                if row is None:
                    s.add(JobRow(id=job.id, kind=job.kind, status=job.status, data=data, created_at=job.created_at))
                else:
                    row.status, row.data = job.status, data
        except Exception:  # noqa: BLE001 — збій журналювання задачі не повинен зупиняти саму задачу
            log.exception("job %s: state not persisted", job.id)

    def load(self, job_id: str) -> Job | None:
        with self.db.session() as s:
            row = s.get(JobRow, job_id)
            if row is None:
                return None
            d = json.loads(row.data)
        return Job(id=d["id"], kind=d["kind"], params=d.get("params") or {}, status=d["status"], stage=d.get("stage"),
                   stage_label=d.get("stage_label"), progress=d.get("progress", 0), log=d.get("log") or [],
                   result=d.get("result"), error=d.get("error"), created_at=_dt(d.get("created_at")) or utcnow(),
                   finished_at=_dt(d.get("finished_at")))

    def mark_interrupted(self) -> int:
        n = 0
        with self.db.session() as s:
            for row in s.scalars(select(JobRow).where(JobRow.status.in_(("queued", "running")))):
                d = json.loads(row.data)
                d["status"] = row.status = "failed"
                d["error"] = {"code": "interrupted", "message": "Задачу перервано: сервер було зупинено або перезапущено "
                                                                "під час її виконання. Запустіть аналіз повторно.",
                              "details": {}}
                d["finished_at"] = utcnow().isoformat()
                row.data = json.dumps(d, ensure_ascii=False, default=str)
                n += 1
            old = list(s.scalars(select(JobRow.id).order_by(JobRow.created_at.desc()).offset(self.keep)))
            if old:
                s.execute(delete(JobRow).where(JobRow.id.in_(old)))
        return n


def _dt(value: str | None) -> datetime | None:
    if not value:
        return None
    from datetime import timezone
    dt = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)


class JobManager:
    def __init__(self, max_workers: int = 2, keep: int = 50, store: JobStore | None = None):
        self._pool = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="job")
        self._jobs: dict[str, Job] = {}
        self._lock = threading.Lock()
        self.keep = keep
        self.store = store
        if store is not None:
            n = store.mark_interrupted()
            if n:
                log.warning("%d unfinished job(s) from the previous run marked as interrupted", n)

    def submit(self, kind: str, params: dict, fn: Callable[[Job], dict]) -> Job:
        job = Job(id=new_id(), kind=kind, params=params, _on_change=self.store.save if self.store else None)
        job.changed()
        with self._lock:
            self._jobs[job.id] = job
            if len(self._jobs) > self.keep:
                for old in sorted(self._jobs.values(), key=lambda j: j.created_at)[: len(self._jobs) - self.keep]:
                    if old.status in ("completed", "failed", "cancelled"):
                        self._jobs.pop(old.id, None)
        self._pool.submit(self._run, job, fn)
        return job

    def _run(self, job: Job, fn: Callable[[Job], dict]) -> None:
        job.status = "running"
        job.changed()
        try:
            job.result = fn(job)
            job.status, job.progress = "completed", 100
            job.info("Готово")
        except JobCancelled:
            job.status = "cancelled"
            job.info("Операцію скасовано користувачем", "warning")
        except AppError as exc:
            job.status = "failed"
            job.error = {"code": exc.code, "message": exc.message, "details": exc.details}
            job.info(exc.message, "error")
            log.warning("job %s failed: %s", job.id, exc.message)
        except Exception as exc:  # noqa: BLE001 — будь-яка непередбачена помилка фіксується в задачі
            job.status = "failed"
            job.error = {"code": "internal_error", "message": f"Внутрішня помилка: {type(exc).__name__}: {exc}"}
            job.info(job.error["message"], "error")
            log.exception("job %s crashed", job.id)
        finally:
            job.finished_at = utcnow()
            job.changed()

    def get(self, job_id: str) -> Job | None:
        with self._lock:
            job = self._jobs.get(job_id)
        if job is None and self.store is not None:
            job = self.store.load(job_id)  # задача попереднього запуску сервера (лише для перегляду)
        return job

    def cancel(self, job_id: str) -> Job | None:
        with self._lock:
            job = self._jobs.get(job_id)
        if job and job.status in ("queued", "running"):
            job.cancel_requested = True
        elif job is None and self.store is not None:
            job = self.store.load(job_id)
        return job

    def shutdown(self) -> None:
        self._pool.shutdown(wait=False, cancel_futures=True)

    def wait(self, job_id: str, timeout: float = 120) -> Any:
        """Для тестів: очікування завершення задачі."""
        import time
        end = time.time() + timeout
        while time.time() < end:
            job = self.get(job_id)
            if job and job.status in ("completed", "failed", "cancelled"):
                return job
            time.sleep(0.05)
        raise TimeoutError(job_id)
