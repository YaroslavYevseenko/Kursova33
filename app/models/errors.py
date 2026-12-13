"""Доменні винятки, які API перетворює на HTTP-відповіді."""


class AppError(Exception):
    status_code = 400
    code = "error"

    def __init__(self, message: str, details: dict | None = None):
        super().__init__(message)
        self.message = message
        self.details = details or {}


class NotFoundError(AppError):
    status_code = 404
    code = "not_found"


class ConflictError(AppError):
    status_code = 409
    code = "conflict"


class ValidationFailed(AppError):
    status_code = 422
    code = "validation_error"


class SearchError(AppError):
    """Помилка зовнішнього пошукового сервісу."""
    status_code = 502
    code = "search_error"


class SearchConfigError(SearchError):
    status_code = 503
    code = "search_not_configured"


class SearchRateLimitError(SearchError):
    status_code = 429
    code = "search_rate_limited"


class UnsafeUrlError(AppError):
    code = "unsafe_url"


class FetchError(AppError):
    status_code = 502
    code = "fetch_error"
