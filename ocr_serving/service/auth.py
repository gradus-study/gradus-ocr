"""Bearer token authentication for the HTTP OCR service."""

from __future__ import annotations

from collections.abc import Callable
import hmac
import os

from .errors import BusyError, UnauthorizedError

TOKEN_ENV_VAR = "GRADUS_OCR_SERVICE_TOKEN"


class TokenAuth:
    """Validates ``Authorization: Bearer <token>`` using constant-time comparison.

    If no token is configured in the environment (or supplier), every protected endpoint
    fails closed with 503 ``busy`` rather than allowing unauthenticated access.
    """

    def __init__(self, token_supplier: Callable[[], str | None] | None = None) -> None:
        self._token_supplier = token_supplier or (lambda: os.environ.get(TOKEN_ENV_VAR))

    def configured_token(self) -> str | None:
        raw = self._token_supplier()
        if raw is None:
            return None
        stripped = raw.strip()
        return stripped or None

    def secret_values(self) -> tuple[str, ...]:
        token = self.configured_token()
        return (token,) if token else ()

    def verify(self, authorization_header: str | None) -> None:
        expected = self.configured_token()
        if expected is None:
            raise BusyError("service token is not configured")
        if not authorization_header:
            raise UnauthorizedError("missing Authorization header")
        scheme, _, provided = authorization_header.partition(" ")
        if scheme.lower() != "bearer" or not provided:
            raise UnauthorizedError("invalid Authorization header")
        if not hmac.compare_digest(provided.strip(), expected):
            raise UnauthorizedError("invalid bearer token")
