"""FastAPI application factory for the gradus-ocr HTTP job service."""

from __future__ import annotations

from collections.abc import Callable
import gzip
import json
from pathlib import Path
import shutil
import tempfile
from typing import Annotated

from fastapi import Depends, FastAPI, File, Form, Header, Request, Response, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.types import ASGIApp, Receive, Scope, Send

from .auth import TokenAuth
from .budget import BudgetLedger
from .errors import (
    BadRequestError,
    PayloadTooLargeError,
    ServiceError,
    sanitize_error_message,
)
from .jobs import JobService, ServiceConfig
from .runner import ModalGpuRunner
from .storage import (
    ModalBlobStore,
    ModalBudgetStore,
    ModalIdempotencyStore,
    ModalJobStore,
)


def build_modal_job_service(service_config: ServiceConfig | None = None) -> JobService:
    """Create a ``JobService`` wired to Modal Dicts, Volumes, and ``ocr_batch``."""
    return JobService(
        jobs=ModalJobStore(),
        idempotency=ModalIdempotencyStore(),
        budget=BudgetLedger(ModalBudgetStore()),
        blobs=ModalBlobStore(),
        runner=ModalGpuRunner(),
        service_config=service_config,
    )


UPLOAD_CHUNK_BYTES = 64 * 1024


class _UploadLimitMiddleware:
    """Enforce ``Content-Length`` and streaming byte limit before FastAPI parses multipart bodies."""

    def __init__(
        self,
        app: ASGIApp,
        *,
        max_upload_bytes: int,
        secrets_supplier: Callable[[], tuple[str, ...]],
    ) -> None:
        self.app = app
        self.max_upload_bytes = max_upload_bytes
        self.secrets_supplier = secrets_supplier

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http" or scope.get("method") != "POST" or scope.get("path") != "/v1/jobs":
            await self.app(scope, receive, send)
            return

        headers = {k.lower(): v for k, v in scope.get("headers") or []}
        raw_cl = headers.get(b"content-length")
        if raw_cl is None:
            resp = JSONResponse(
                status_code=413,
                content=PayloadTooLargeError("Content-Length header is required").to_payload(
                    self.secrets_supplier()
                ),
            )
            await resp(scope, receive, send)
            return
        try:
            content_length = int(raw_cl.decode("ascii"))
        except (UnicodeDecodeError, ValueError):
            resp = JSONResponse(
                status_code=400,
                content=BadRequestError("invalid Content-Length header").to_payload(
                    self.secrets_supplier()
                ),
            )
            await resp(scope, receive, send)
            return
        if content_length < 0:
            resp = JSONResponse(
                status_code=400,
                content=BadRequestError("invalid Content-Length header").to_payload(
                    self.secrets_supplier()
                ),
            )
            await resp(scope, receive, send)
            return
        if content_length > self.max_upload_bytes:
            resp = JSONResponse(
                status_code=413,
                content=PayloadTooLargeError(
                    f"request body exceeds {self.max_upload_bytes} bytes"
                ).to_payload(self.secrets_supplier()),
            )
            await resp(scope, receive, send)
            return

        received = 0
        limit = self.max_upload_bytes
        response_started = False
        limit_exceeded: PayloadTooLargeError | None = None

        async def _limited_receive() -> dict:
            nonlocal received, limit_exceeded
            message = await receive()
            if message.get("type") == "http.request":
                body = message.get("body") or b""
                received += len(body)
                if received > limit:
                    limit_exceeded = PayloadTooLargeError(f"uploaded payload exceeds {limit} bytes")
                    raise limit_exceeded
            return message

        async def _tracking_send(message: dict) -> None:
            nonlocal response_started
            if limit_exceeded is not None:
                return
            if message.get("type") == "http.response.start":
                response_started = True
            await send(message)

        try:
            await self.app(scope, _limited_receive, _tracking_send)
        except PayloadTooLargeError as exc:
            limit_exceeded = exc
        if limit_exceeded is not None and not response_started:
            resp = JSONResponse(
                status_code=413,
                content=limit_exceeded.to_payload(self.secrets_supplier()),
            )
            await resp(scope, receive, send)


def create_app(
    job_service: JobService | None = None,
    auth: TokenAuth | None = None,
    service_config: ServiceConfig | None = None,
) -> FastAPI:
    cfg = service_config or getattr(job_service, "_cfg", None) or ServiceConfig()
    svc = job_service or build_modal_job_service(cfg)
    token_auth = auth or TokenAuth()

    app = FastAPI(title="gradus-ocr", version="1", docs_url=None, redoc_url=None)
    app.add_middleware(
        _UploadLimitMiddleware,
        max_upload_bytes=cfg.max_upload_bytes,
        secrets_supplier=token_auth.secret_values,
    )

    def _require_auth(authorization: Annotated[str | None, Header()] = None) -> None:
        token_auth.verify(authorization)

    @app.exception_handler(ServiceError)
    async def _handle_service_error(_request: Request, exc: ServiceError) -> JSONResponse:
        return JSONResponse(
            status_code=exc.status_code,
            content=exc.to_payload(secrets=token_auth.secret_values()),
        )

    @app.exception_handler(RequestValidationError)
    async def _handle_validation_error(_request: Request, exc: RequestValidationError) -> JSONResponse:
        msg = sanitize_error_message(str(exc.errors()[:3]), token_auth.secret_values())
        return JSONResponse(
            status_code=400,
            content={"error": {"code": "bad_request", "message": msg, "retryable": False}},
        )

    @app.exception_handler(StarletteHTTPException)
    async def _handle_http_exception(_request: Request, exc: StarletteHTTPException) -> JSONResponse:
        status = exc.status_code
        code_map = {
            400: ("bad_request", False),
            401: ("unauthorized", False),
            404: ("not_found", False),
            409: ("idempotency_conflict", False),
            413: ("payload_too_large", False),
            429: ("rate_limited", True),
            503: ("busy", True),
        }
        code, retryable = code_map.get(status, ("internal" if status >= 500 else "bad_request", status >= 500))
        msg = sanitize_error_message(str(exc.detail), token_auth.secret_values())
        return JSONResponse(
            status_code=status,
            content={"error": {"code": code, "message": msg, "retryable": retryable}},
        )

    @app.exception_handler(Exception)
    async def _handle_unexpected(_request: Request, _exc: Exception) -> JSONResponse:
        return JSONResponse(
            status_code=500,
            content={"error": {"code": "internal", "message": "internal server error", "retryable": True}},
        )

    @app.get("/v1/healthz")
    async def healthz() -> dict:
        return svc.healthz()

    @app.get("/v1/budget", dependencies=[Depends(_require_auth)])
    async def get_budget() -> dict:
        return await svc.get_budget()

    @app.post("/v1/jobs", dependencies=[Depends(_require_auth)], status_code=202)
    async def create_job(
        request: Request,
        client_job_id: Annotated[str, Form()],
        files: Annotated[list[UploadFile], File()],
        max_usd: Annotated[float | None, Form()] = None,
        max_usd_worst: Annotated[float | None, Form()] = None,
        max_pages_per_call: Annotated[int | None, Form()] = None,
        max_containers: Annotated[int | None, Form()] = None,
        timeout_s: Annotated[int | None, Form()] = None,
    ) -> JSONResponse:
        content_length = request.headers.get("content-length")
        if content_length is None:
            raise PayloadTooLargeError("Content-Length header is required")
        try:
            cl_val = int(content_length)
        except ValueError as exc:
            raise BadRequestError("invalid Content-Length header") from exc
        if cl_val < 0:
            raise BadRequestError("invalid Content-Length header")
        if cl_val > cfg.max_upload_bytes:
            raise PayloadTooLargeError(f"request body exceeds {cfg.max_upload_bytes} bytes")

        tmp_dir = Path(tempfile.mkdtemp(prefix="ocr_upload_"))
        try:
            total_bytes = 0
            loaded_files: list[tuple[str, Path]] = []
            for idx, upload in enumerate(files):
                dest = tmp_dir / f"upload_{idx}.pdf"
                with dest.open("wb") as out:
                    while chunk := await upload.read(UPLOAD_CHUNK_BYTES):
                        total_bytes += len(chunk)
                        if total_bytes > cfg.max_upload_bytes:
                            raise PayloadTooLargeError(
                                f"uploaded payload exceeds {cfg.max_upload_bytes} bytes"
                            )
                        out.write(chunk)
                loaded_files.append((upload.filename or "upload.pdf", dest))

            result = await svc.create_job(
                files=loaded_files,
                client_job_id=client_job_id,
                max_usd=max_usd,
                max_usd_worst=max_usd_worst,
                max_pages_per_call=max_pages_per_call,
                max_containers=max_containers,
                timeout_s=timeout_s,
            )
            return JSONResponse(status_code=202, content=result)
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)

    @app.get("/v1/jobs/{job_id}", dependencies=[Depends(_require_auth)])
    async def get_job(job_id: str) -> dict:
        return await svc.get_job(job_id)

    @app.get("/v1/jobs/{job_id}/books/{sha256}", dependencies=[Depends(_require_auth)])
    async def get_book(
        job_id: str,
        sha256: str,
        accept_encoding: Annotated[str | None, Header()] = None,
    ) -> Response:
        book = await svc.get_book(job_id, sha256)
        raw_json = json.dumps(book, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        if accept_encoding and "gzip" in accept_encoding.lower():
            return Response(
                content=gzip.compress(raw_json),
                media_type="application/json",
                headers={"Content-Encoding": "gzip", "Vary": "Accept-Encoding"},
            )
        return Response(content=raw_json, media_type="application/json")

    @app.post("/v1/jobs/{job_id}/cancel", dependencies=[Depends(_require_auth)], status_code=202)
    async def cancel_job(job_id: str) -> JSONResponse:
        return JSONResponse(status_code=202, content=await svc.cancel_job(job_id))

    @app.delete("/v1/jobs/{job_id}", dependencies=[Depends(_require_auth)], status_code=204)
    async def delete_job(job_id: str) -> Response:
        await svc.delete_job(job_id)
        return Response(status_code=204)

    return app
