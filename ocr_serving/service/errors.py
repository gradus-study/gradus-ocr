"""HTTP service error types and secret-safe message sanitization."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any


def sanitize_error_message(message: str, secrets: Sequence[str] = ()) -> str:
    """Strip any known secret values from an error message before returning it to a client."""
    cleaned = str(message or "")
    for secret in secrets:
        if secret and len(secret) >= 4:
            cleaned = cleaned.replace(secret, "[REDACTED]")
    return cleaned


class ServiceError(Exception):
    """Base structured HTTP error rendered as ``{"error": {"code", "message", "retryable"}}``."""

    status_code: int = 500
    code: str = "internal"
    retryable: bool = True

    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
        code: str | None = None,
        retryable: bool | None = None,
        extra: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        if status_code is not None:
            self.status_code = status_code
        if code is not None:
            self.code = code
        if retryable is not None:
            self.retryable = retryable
        self.extra: dict[str, Any] = dict(extra or {})

    def to_payload(self, secrets: Sequence[str] = ()) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "error": {
                "code": self.code,
                "message": sanitize_error_message(self.message, secrets),
                "retryable": self.retryable,
            }
        }
        payload.update(self.extra)
        return payload


class UnauthorizedError(ServiceError):
    status_code = 401
    code = "unauthorized"
    retryable = False


class BadRequestError(ServiceError):
    status_code = 400
    code = "bad_request"
    retryable = False


class PayloadTooLargeError(ServiceError):
    status_code = 413
    code = "payload_too_large"
    retryable = False


class CostRefusedError(ServiceError):
    status_code = 422
    code = "cost_refused"
    retryable = True

    def __init__(self, message: str, *, estimate_usd: float, worst_case_usd: float) -> None:
        super().__init__(
            message,
            extra={
                "estimate_usd": round(float(estimate_usd), 6),
                "worst_case_usd": round(float(worst_case_usd), 6),
            },
        )


class BudgetExhaustedError(ServiceError):
    status_code = 422
    code = "budget_exhausted"
    retryable = False


class NotFoundError(ServiceError):
    status_code = 404
    code = "not_found"
    retryable = False


class IdempotencyConflictError(ServiceError):
    status_code = 409
    code = "idempotency_conflict"
    retryable = False


class ConflictError(ServiceError):
    status_code = 409
    code = "conflict"
    retryable = True


class BusyError(ServiceError):
    status_code = 503
    code = "busy"
    retryable = True


class RateLimitedError(ServiceError):
    status_code = 429
    code = "rate_limited"
    retryable = True


class InternalError(ServiceError):
    status_code = 500
    code = "internal"
    retryable = True
