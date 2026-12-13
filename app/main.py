"""Точка входу FastAPI-застосунку «Програмний засіб створення онтології для СППР»."""
from __future__ import annotations

import logging
import logging.handlers
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.exceptions import HTTPException as StarletteHTTPException

from app.api.container import Container
from app.api.routes import router
from app.config import APP_VERSION, Settings, get_settings
from app.models.errors import AppError

APP_DIR = Path(__file__).resolve().parent
log = logging.getLogger("app")


def setup_logging(settings: Settings) -> None:
    root = logging.getLogger()
    if any(getattr(h, "_ontology_app", False) for h in root.handlers):
        return
    root.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s")
    console = logging.StreamHandler()
    console.setFormatter(fmt)
    console._ontology_app = True  # type: ignore[attr-defined]
    root.addHandler(console)
    try:
        settings.log_dir.mkdir(parents=True, exist_ok=True)
        fh = logging.handlers.RotatingFileHandler(settings.log_dir / "app.log", maxBytes=2_000_000, backupCount=3,
                                                  encoding="utf-8")
        fh.setFormatter(fmt)
        fh._ontology_app = True  # type: ignore[attr-defined]
        root.addHandler(fh)
    except OSError:
        log.warning("file logging disabled")


def _error(status: int, code: str, message: str, details: dict | None = None) -> JSONResponse:
    return JSONResponse(status_code=status, content={"error": {"code": code, "message": message,
                                                               "details": details or {}}})


def _hostname(value: str) -> str:
    """Ім'я хоста без порту та шляху: «127.0.0.1:8000» → «127.0.0.1», «[::1]:8000» → «::1»."""
    value = value.strip().lower().split("/", 1)[0]
    if value.startswith("["):
        return value[1:value.find("]")] if "]" in value else value
    return value.rsplit(":", 1)[0] if value.count(":") == 1 else value


def create_app(settings: Settings | None = None, container: Container | None = None) -> FastAPI:
    settings = settings or get_settings()
    setup_logging(settings)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        yield
        app.state.container.close()

    app = FastAPI(title="Ontology Builder API", version=APP_VERSION, lifespan=lifespan,
                  description="Програмний засіб створення онтології для системи підтримки прийняття рішень. "
                              "Автоматичне формування онтологій з результатів веб-пошуку, редагування, "
                              "збереження та експорт RDF/OWL.")
    app.state.container = container or Container.build(settings)

    @app.exception_handler(AppError)
    async def app_error(_: Request, exc: AppError):
        if exc.status_code >= 500:
            log.warning("%s: %s", exc.code, exc.message)
        return _error(exc.status_code, exc.code, exc.message, exc.details)

    @app.exception_handler(RequestValidationError)
    async def validation_error(_: Request, exc: RequestValidationError):
        errs = [{"field": ".".join(str(p) for p in e.get("loc", [])[1:]), "message": e.get("msg", "")}
                for e in exc.errors()]
        return _error(422, "validation_error", "Некоректні вхідні дані", {"fields": errs})

    @app.exception_handler(StarletteHTTPException)
    async def http_error(_: Request, exc: StarletteHTTPException):
        msg = {404: "Ресурс не знайдено", 405: "Метод не дозволений"}.get(exc.status_code, str(exc.detail))
        return _error(exc.status_code, "http_error", msg)

    @app.exception_handler(Exception)
    async def unhandled(_: Request, exc: Exception):
        log.exception("unhandled error")
        return _error(500, "internal_error", "Внутрішня помилка сервера. Подробиці — у журналі data/logs/app.log")

    allowed_hosts = set(settings.allowed_hosts)
    if settings.host not in ("0.0.0.0", "::", ""):
        allowed_hosts.add(settings.host.lower())

    @app.middleware("http")
    async def security_headers(request: Request, call_next):
        response = await call_next(request)
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("X-Frame-Options", "DENY")
        response.headers.setdefault("Referrer-Policy", "no-referrer")
        if not request.url.path.startswith(("/docs", "/redoc", "/openapi")):
            response.headers.setdefault(
                "Content-Security-Policy",
                "default-src 'self'; img-src 'self' data:; style-src 'self' 'unsafe-inline'; script-src 'self'; "
                "connect-src 'self'; frame-ancestors 'none'")
        return response

    @app.middleware("http")
    async def host_and_origin_guard(request: Request, call_next):
        """AUD-011: перевірка Host (DNS rebinding) і Origin/Sec-Fetch-Site для змінювальних запитів (CSRF).

        Застосунок локальний і не має автентифікації, тому будь-який сайт, відкритий у браузері користувача,
        міг би надіслати «простий» запит (form/multipart) на 127.0.0.1. Запити з чужим Origin відхиляються."""
        host = _hostname(request.headers.get("host", ""))
        if host not in allowed_hosts:
            return _error(400, "invalid_host", "Недозволений заголовок Host")
        if request.method not in ("GET", "HEAD", "OPTIONS"):
            origin = request.headers.get("origin")
            if origin is not None:
                if origin == "null" or _hostname(origin.split("://", 1)[-1]) not in allowed_hosts:
                    return _error(403, "forbidden_origin", "Запит з іншого сайту відхилено")
            elif request.headers.get("sec-fetch-site") == "cross-site":
                return _error(403, "forbidden_origin", "Запит з іншого сайту відхилено")
        return await call_next(request)

    app.include_router(router)
    app.mount("/static", StaticFiles(directory=APP_DIR / "static"), name="static")

    @app.get("/", include_in_schema=False)
    def index():
        return FileResponse(APP_DIR / "templates" / "index.html", headers={"Cache-Control": "no-cache"})

    return app


def run() -> None:
    import uvicorn
    s = get_settings()
    print(f"Ontology Builder {APP_VERSION}: http://{s.host}:{s.port}  (API docs: http://{s.host}:{s.port}/docs)")
    uvicorn.run("app.main:create_app", factory=True, host=s.host, port=s.port, log_level="info")


if __name__ == "__main__":
    run()
