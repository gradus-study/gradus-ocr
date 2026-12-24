"""Core job orchestration, validation, idempotency, cancellation, and FIFO advancement."""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import secrets
from typing import Any

from ocr_serving import config, plan
from ocr_serving.rescan import runner as rescan_runner
from .budget import BudgetLedger
from .errors import (
    BadRequestError,
    BudgetExhaustedError,
    ConflictError,
    CostRefusedError,
    IdempotencyConflictError,
    NotFoundError,
)
from .runner import CallProbeResult, CallStateProbe, GpuRunner, ModalErrorClassifier
from .state import JobStateMachine
from .storage import BlobStore, IdempotencyStore, JobStore

TERMINAL_STATES = frozenset({"succeeded", "partial", "failed", "cancelled", "timeout"})
JOB_STATES = ("queued", "running", "succeeded", "partial", "failed", "cancelled", "timeout")
BOOK_STATES = ("pending", "done", "failed")
PDF_MAGIC = b"%PDF-"
RETENTION_ENV_VAR = "OCR_JOB_RETENTION_DAYS"


@dataclass(frozen=True)
class ServiceConfig:
    max_usd_default: float = config.MAX_USD_DEFAULT
    max_usd_worst_default: float = config.MAX_USD_WORST_DEFAULT
    max_pages_per_call_default: int = config.MAX_PAGES_PER_CALL_DEFAULT
    max_pages_per_call_cap: int = config.MAX_PAGES_PER_CALL_CAP
    max_containers_default: int = config.MAX_CONTAINERS_DEFAULT
    max_containers_cap: int = config.MAX_CONTAINERS_CAP
    timeout_s_cap: int = config.TIMEOUT_S_CAP
    max_upload_bytes: int = config.MAX_UPLOAD_BYTES
    retention_days: float = config.JOB_RETENTION_DAYS_DEFAULT
    missing_call_queue_margin_s: float = config.MISSING_CALL_QUEUE_MARGIN_S
    result_visibility_timeout_s: float = config.RESULT_VISIBILITY_TIMEOUT_S

    def effective_retention_days(self) -> float:
        raw = os.environ.get(RETENTION_ENV_VAR)
        if raw is None or not raw.strip():
            return self.retention_days
        try:
            val = float(raw.strip())
            return val if val > 0 else self.retention_days
        except ValueError:
            return self.retention_days


def _utc_now(now: datetime | None = None) -> datetime:
    if now is not None:
        return now.astimezone(timezone.utc) if now.tzinfo else now.replace(tzinfo=timezone.utc)
    return datetime.now(timezone.utc)


def _iso(dt: datetime) -> str:
    return dt.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")


def _parse_iso(value: str) -> datetime:
    if value.endswith("Z"):
        value = value[:-1] + "+00:00"
    dt = datetime.fromisoformat(value)
    return dt.astimezone(timezone.utc) if dt.tzinfo else dt.replace(tzinfo=timezone.utc)


def _public_job_view(job: dict[str, Any]) -> dict[str, Any]:
    books = []
    for b in job.get("books") or []:
        entry: dict[str, Any] = {"sha256": b["sha256"], "state": b["state"]}
        if "failed_page_indexes" in b:
            entry["failed_page_indexes"] = list(b["failed_page_indexes"])
        books.append(entry)
    view = {
        "job_id": job["job_id"],
        "state": job["state"],
        "books": books,
        "failures": list(job.get("failures") or []),
        "estimate_usd": round(float(job.get("estimate_usd") or 0.0), 6),
        "actual_usd": round(float(job.get("actual_usd") or 0.0), 6),
        "gpu_s": round(float(job.get("gpu_s") or 0.0), 2),
        "cold_start": bool(job.get("cold_start", False)),
        "over_cap": bool(job.get("over_cap", False)),
        "needs_manual_reconcile": bool(job.get("needs_manual_reconcile", False)),
        "stop_unconfirmed": False,
        "created_at": job["created_at"],
        "updated_at": job["updated_at"],
    }
    if job.get("code") is not None:
        view["code"] = job["code"]
    if job.get("cancel_requested_at") is not None:
        view["cancel_requested_at"] = job["cancel_requested_at"]
    return view


class JobService:
    """Single-writer serialized HTTP OCR job service with FIFO queue and ``advance()``."""

    def __init__(
        self,
        *,
        jobs: JobStore,
        idempotency: IdempotencyStore,
        budget: BudgetLedger,
        blobs: BlobStore,
        runner: GpuRunner,
        service_config: ServiceConfig | None = None,
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        self._jobs = jobs
        self._idempotency = idempotency
        self._budget = budget
        self._blobs = blobs
        self._runner = runner
        self._cfg = service_config or ServiceConfig()
        self._clock = clock or getattr(budget, "now_utc", None) or (lambda: datetime.now(timezone.utc))
        self._lock: asyncio.Lock | None = None
        self._lock_loop: asyncio.AbstractEventLoop | None = None
        self._sm = JobStateMachine()
        self._probe = CallStateProbe(
            self._runner,
            call_done_store=self._jobs,
            missing_call_queue_margin_s=self._cfg.missing_call_queue_margin_s,
            clock=self._clock,
        )

    def _get_lock(self) -> asyncio.Lock:
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            if self._lock is None:
                self._lock = asyncio.Lock()
            return self._lock
        if self._lock is None or self._lock_loop is not loop:
            self._lock = asyncio.Lock()
            self._lock_loop = loop
        return self._lock

    def _now(self, now: datetime | None = None) -> datetime:
        if now is not None:
            return _utc_now(now)
        return _utc_now(self._clock())

    def healthz(self) -> dict[str, Any]:
        return {
            "version": "1",
            "engine_version": rescan_runner._engine_version(),
            "contracts": {
                "ocr_pages": 2,
                "ocr_serving_batch": 1,
                "ocr_jobs": 1,
            },
        }

    def _validate_params(
        self,
        *,
        client_job_id: str,
        max_usd: float | None,
        max_usd_worst: float | None,
        max_pages_per_call: int | None,
        max_containers: int | None,
        timeout_s: int | None,
    ) -> tuple[str, float, float, int, int, int | None]:
        cid = (client_job_id or "").strip()
        if not cid or len(cid) > 128:
            raise BadRequestError("client_job_id is required and must be 1..128 characters")
        try:
            eff_max_usd = plan.check_max_usd(self._cfg.max_usd_default if max_usd is None else max_usd)
            eff_max_usd_worst = plan.check_max_usd(
                self._cfg.max_usd_worst_default if max_usd_worst is None else max_usd_worst
            )
        except ValueError as exc:
            raise BadRequestError(str(exc)) from exc

        eff_pages = self._cfg.max_pages_per_call_default if max_pages_per_call is None else max_pages_per_call
        if type(eff_pages) is not int or not 1 <= eff_pages <= self._cfg.max_pages_per_call_cap:
            raise BadRequestError(
                f"max_pages_per_call must be an integer in [1, {self._cfg.max_pages_per_call_cap}]"
            )

        eff_containers = self._cfg.max_containers_default if max_containers is None else max_containers
        if type(eff_containers) is not int or not 1 <= eff_containers <= self._cfg.max_containers_cap:
            raise BadRequestError(
                f"max_containers must be an integer in [1, {self._cfg.max_containers_cap}]"
            )

        if timeout_s is not None:
            if type(timeout_s) is not int or not 1 <= timeout_s <= self._cfg.timeout_s_cap:
                raise BadRequestError(f"timeout_s must be an integer in [1, {self._cfg.timeout_s_cap}]")
        return cid, eff_max_usd, eff_max_usd_worst, eff_pages, eff_containers, timeout_s

    @staticmethod
    def _parse_pdfs(files: Sequence[tuple[str, bytes | Path]]) -> tuple[list[plan.PdfItem], dict[str, bytes | Path]]:
        import pymupdf

        if not files:
            raise BadRequestError("at least one PDF file is required")
        items: list[plan.PdfItem] = []
        raw_by_sha: dict[str, bytes | Path] = {}
        for filename, data in files:
            if isinstance(data, Path):
                with data.open("rb") as f:
                    head = f.read(len(PDF_MAGIC))
                if not head.startswith(PDF_MAGIC):
                    raise BadRequestError(f"{filename or 'file'} is not a valid PDF (bad magic bytes)")
                try:
                    with pymupdf.open(filename=str(data), filetype="pdf") as doc:
                        pages = doc.page_count
                except Exception as exc:  # noqa: BLE001
                    raise BadRequestError(f"cannot read PDF {filename or 'file'}: {type(exc).__name__}") from exc
                if pages <= 0:
                    raise BadRequestError(f"PDF {filename or 'file'} has no pages")
                hasher = hashlib.sha256()
                with data.open("rb") as f:
                    while chunk := f.read(64 * 1024):
                        hasher.update(chunk)
                sha = hasher.hexdigest()
            else:
                if not data.startswith(PDF_MAGIC):
                    raise BadRequestError(f"{filename or 'file'} is not a valid PDF (bad magic bytes)")
                try:
                    with pymupdf.open(stream=data, filetype="pdf") as doc:
                        pages = doc.page_count
                except Exception as exc:  # noqa: BLE001
                    raise BadRequestError(f"cannot read PDF {filename or 'file'}: {type(exc).__name__}") from exc
                if pages <= 0:
                    raise BadRequestError(f"PDF {filename or 'file'} has no pages")
                sha = hashlib.sha256(data).hexdigest()
            items.append(plan.PdfItem(name=filename or f"{sha[:12]}.pdf", sha256=sha, page_count=pages))
            raw_by_sha[sha] = data
        try:
            plan.check_unique(items)
        except ValueError as exc:
            raise BadRequestError(str(exc)) from exc
        return items, raw_by_sha

    @staticmethod
    def _request_fingerprint(
        items: Sequence[plan.PdfItem],
        *,
        max_usd: float,
        max_usd_worst: float,
        max_pages_per_call: int,
        max_containers: int,
        timeout_s: int | None,
    ) -> str:
        canonical = {
            "files": [[it.sha256, it.page_count] for it in items],
            "max_usd": round(max_usd, 6),
            "max_usd_worst": round(max_usd_worst, 6),
            "max_pages_per_call": max_pages_per_call,
            "max_containers": max_containers,
            "timeout_s": timeout_s,
        }
        encoded = json.dumps(canonical, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()

    @staticmethod
    def _compute_job_cost(
        current: dict[str, Any],
        *,
        probe_results: Sequence[CallProbeResult] | None = None,
        is_terminal: bool = False,
    ) -> tuple[float, float, bool]:
        call_batches: list[list[str]] = list(current.get("call_batches") or [])
        call_timeouts: list[int] = list(current.get("call_timeouts") or [])
        not_started = {int(i) for i in (current.get("not_started_batches") or [])}

        total_gpu_s = 0.0
        for idx, _batch_shas in enumerate(call_batches):
            if idx in not_started:
                continue
            pr = probe_results[idx] if (probe_results is not None and idx < len(probe_results)) else None
            actual_batch_gpu: float | None = None
            if pr is not None and pr.is_terminal:
                if isinstance(pr.done_record, dict):
                    raw_done_gpu = pr.done_record.get("gpu_s")
                    if isinstance(raw_done_gpu, (int, float)) and not isinstance(raw_done_gpu, bool):
                        val = float(raw_done_gpu)
                        if math.isfinite(val) and (val > 0 or (val == 0 and not _batch_shas)):
                            actual_batch_gpu = val
                if (
                    actual_batch_gpu is None
                    and pr.status is not None
                    and pr.status.state == "succeeded"
                    and isinstance(pr.status.result, dict)
                ):
                    raw_gpu = (pr.status.result.get("timing") or {}).get("gpu_s")
                    if isinstance(raw_gpu, (int, float)) and not isinstance(raw_gpu, bool):
                        val = float(raw_gpu)
                        if math.isfinite(val) and val > 0:
                            actual_batch_gpu = val

            if actual_batch_gpu is not None:
                total_gpu_s += actual_batch_gpu
            elif is_terminal:
                if idx < len(call_timeouts):
                    batch_worst_gpu = float(call_timeouts[idx])
                else:
                    worst_usd = float(current.get("worst_case_usd") or 0.0)
                    batch_worst_gpu = worst_usd / (config.PRICE_PER_GPU_S * max(1, len(call_batches)))
                total_gpu_s += batch_worst_gpu

        if not call_batches and is_terminal and total_gpu_s == 0.0:
            total_gpu_s = float(current.get("worst_case_usd") or 0.0) / config.PRICE_PER_GPU_S

        gpu_s = round(max(float(current.get("gpu_s") or 0.0), total_gpu_s), 2)
        actual_usd = round(max(float(current.get("actual_usd") or 0.0), total_gpu_s * config.PRICE_PER_GPU_S), 6)
        over_cap = actual_usd > float(current.get("max_usd") or 0.0)
        return gpu_s, actual_usd, over_cap

    def _delete_job_records(self, job: dict[str, Any]) -> None:
        job_id = job["job_id"]
        self._blobs.delete_job_blobs(job_id)
        if job.get("run_id"):
            self._blobs.delete_run(job["run_id"])
        if job.get("client_job_id"):
            self._idempotency.delete(job["client_job_id"])
        self._jobs.delete_job(job_id)

    def _cleanup_expired_locked(self, jobs_by_id: dict[str, dict[str, Any]], *, now: datetime) -> None:
        retention_seconds = self._cfg.effective_retention_days() * 86400.0
        for job_id, job in list(jobs_by_id.items()):
            sm_state = self._sm.state_of(job)
            if sm_state not in self._sm.TERMINAL_STATES or sm_state == "needs_manual_reconcile":
                continue
            ref_ts = job.get("updated_at") or job.get("created_at")
            if not ref_ts:
                continue
            age = (now - _parse_iso(ref_ts)).total_seconds()
            if age >= retention_seconds:
                try:
                    self._delete_job_records(job)
                except Exception:  # noqa: BLE001 - retry on next advance()
                    continue
                jobs_by_id.pop(job_id, None)

        for cid in self._idempotency.list_keys():
            rec = self._idempotency.get(cid)
            if not isinstance(rec, dict) or rec.get("status") != "pending":
                continue
            existing_jid = rec.get("job_id")
            if existing_jid and (existing_jid in jobs_by_id or self._jobs.get_job(existing_jid) is not None):
                continue
            ref_ts = rec.get("created_at")
            if not ref_ts:
                continue
            age = (now - _parse_iso(ref_ts)).total_seconds()
            if age >= retention_seconds:
                try:
                    if rec.get("run_id"):
                        self._blobs.delete_run(rec["run_id"])
                except Exception:  # noqa: BLE001 - retry on next advance()
                    continue
                self._idempotency.delete(cid)

    def _advance_running_job_locked(self, job: dict[str, Any], *, now: datetime) -> dict[str, Any]:
        """Probe active ``running`` job, update incremental books/costs, and settle if terminal."""
        job_id = job["job_id"]
        call_ids: list[str] = list(job.get("call_ids") or [])
        call_batches: list[list[str]] = list(job.get("call_batches") or [])
        call_timeouts: list[int] = list(job.get("call_timeouts") or [])
        not_started = {int(i) for i in (job.get("not_started_batches") or [])}
        cancel_requested = bool(job.get("cancel_requested", False))
        spawn_at = _parse_iso(job["spawn_started_at"]) if job.get("spawn_started_at") else _parse_iso(job["created_at"])

        results: list[CallProbeResult] = []
        for idx in range(len(call_batches)):
            if idx in not_started:
                results.append(CallProbeResult(kind="TERMINAL", status=None))
                continue
            cid = call_ids[idx] if idx < len(call_ids) and call_ids[idx] else None
            t_s = call_timeouts[idx] if idx < len(call_timeouts) else None
            res = self._probe.probe(
                cid,
                job_id=job_id,
                batch_index=idx,
                timeout_s=t_s,
                spawn_at=spawn_at,
                now=now,
                cancel_requested=cancel_requested,
            )
            if cancel_requested and res.kind in ("RUNNING", "UNKNOWN") and cid is not None:
                res = self._probe.cancel_and_probe(
                    cid,
                    job_id=job_id,
                    batch_index=idx,
                    timeout_s=t_s,
                    spawn_at=spawn_at,
                    now=now,
                    cancel_requested=cancel_requested,
                )
            results.append(res)

        completed_books: dict[str, dict[str, Any]] = {}
        new_failures: list[dict[str, str]] = []
        result_failures: list[dict[str, str]] = []
        cold_start_any = False
        timed_out_any = False

        for idx, res in enumerate(results):
            batch_shas = call_batches[idx] if idx < len(call_batches) else []
            if not res.is_terminal or res.status is None:
                continue
            st = res.status
            if st.state == "succeeded" and isinstance(st.result, dict):
                timing = st.result.get("timing") or {}
                cold_start_any = cold_start_any or bool(timing.get("cold_start", False))
                for book in st.result.get("books") or []:
                    sha = book.get("sha256")
                    if sha:
                        completed_books[sha] = book
                        if self._blobs.get_book(job_id, sha) is None:
                            self._blobs.put_book(job_id, sha, book)
                for fail in st.result.get("failures") or []:
                    fail_copy = dict(fail)
                    new_failures.append(fail_copy)
                    result_failures.append(fail_copy)
            elif st.state != "succeeded":
                if st.state == "timeout":
                    timed_out_any = True
                for sha in batch_shas:
                    new_failures.append(
                        {"sha256": sha, "stage": st.state, "error": st.error or f"call {st.state}"}
                    )

        any_running = any(r.is_running for r in results)
        any_unknown = any(r.is_unknown for r in results)
        all_terminal = len(results) == len(call_batches) and not any_running and not any_unknown

        existing_failures = {(f["sha256"], f.get("stage", "")): f for f in job.get("failures") or []}
        books_out = []
        done_count = 0
        failed_count = 0
        for b in job.get("books") or []:
            sha = b["sha256"]
            entry = dict(b)
            book_obj = completed_books.get(sha)
            if book_obj is None:
                book_obj = self._blobs.get_book(job_id, sha)
            if book_obj is not None:
                entry["state"] = "done"
                entry["failed_page_indexes"] = list(
                    (book_obj.get("status") or {}).get("failed_page_indexes") or []
                )
            elif entry["state"] == "pending":
                applicable_failures = result_failures if cancel_requested else new_failures
                for fail in applicable_failures:
                    if fail["sha256"] == sha:
                        entry["state"] = "failed"
                        existing_failures.setdefault((sha, fail.get("stage", "")), fail)
                        break
            if entry["state"] == "done":
                done_count += 1
            elif entry["state"] == "failed":
                failed_count += 1
            books_out.append(entry)

        for fail in (result_failures if cancel_requested else new_failures):
            sha = fail["sha256"]
            if not any(b["sha256"] == sha and b["state"] == "done" for b in books_out):
                existing_failures.setdefault((sha, fail.get("stage", "")), fail)

        any_manual_reconcile = any(r.needs_manual_reconcile for r in results)
        pending_by_sha = {b["sha256"]: b["state"] == "pending" for b in books_out}
        waiting_for_results = False
        result_wait_started_at = job.get("result_wait_started_at")
        if (
            all_terminal
            and not any_manual_reconcile
            and not job.get("spawn_failed", False)
        ):
            for idx, res in enumerate(results):
                if idx in not_started:
                    continue
                if not (
                    res.is_terminal
                    and res.status is not None
                    and res.status.state == "succeeded"
                    and isinstance(res.done_record, dict)
                    and bool(res.done_record.get("ok", False))
                ):
                    continue
                batch_shas = call_batches[idx] if idx < len(call_batches) else []
                if any(pending_by_sha.get(sha, False) for sha in batch_shas):
                    finished_at = res.done_record.get("finished_at")
                    if isinstance(finished_at, str) and finished_at:
                        wait_since = _parse_iso(finished_at)
                    elif isinstance(result_wait_started_at, str) and result_wait_started_at:
                        wait_since = _parse_iso(result_wait_started_at)
                    else:
                        wait_since = now
                    if not result_wait_started_at:
                        result_wait_started_at = _iso(wait_since)
                    if (now - wait_since).total_seconds() >= self._cfg.result_visibility_timeout_s:
                        any_manual_reconcile = True
                    else:
                        waiting_for_results = True
                    break

        if waiting_for_results:
            target_state = "running"
        elif all_terminal:
            if any_manual_reconcile:
                target_state = "needs_manual_reconcile"
            elif job.get("spawn_failed", False):
                target_state = "failed"
            elif cancel_requested:
                target_state = "cancelled"
            elif failed_count == 0 and done_count == len(books_out):
                target_state = "succeeded"
            elif done_count > 0:
                target_state = "partial"
            elif timed_out_any:
                target_state = "timeout"
            else:
                target_state = "failed"
        else:
            target_state = "running"

        self._sm.validate_transition(self._sm.state_of(job), target_state, job_id)
        is_terminal = target_state in self._sm.TERMINAL_STATES
        gpu_s, actual_usd, over_cap = self._compute_job_cost(
            {**job, "books": books_out},
            probe_results=results,
            is_terminal=is_terminal,
        )
        ts = _iso(now)
        updated = {
            **job,
            "books": books_out,
            "failures": list(existing_failures.values()),
            "gpu_s": gpu_s,
            "actual_usd": actual_usd,
            "cold_start": bool(job.get("cold_start", False) or cold_start_any),
            "over_cap": over_cap,
            "updated_at": ts,
        }
        if result_wait_started_at is not None:
            updated["result_wait_started_at"] = result_wait_started_at
        updated = self._sm.apply_state_fields(updated, target_state)

        if is_terminal:
            if not updated.get("budget_settled", False):
                self._budget.settle(
                    job_id,
                    actual_usd,
                    period_key=updated.get("budget_period_key"),
                    now=now,
                )
                updated["budget_settled"] = True
            self._jobs.put_job(updated)
            return updated

        self._jobs.put_job(updated)
        return updated

    def _start_queued_job_locked(self, head: dict[str, Any], *, now: datetime) -> dict[str, Any]:
        """Reserve budget, mark ``running`` with ``spawn_started_at``, and spawn GPU batches."""
        job_id = head["job_id"]
        ts = _iso(now)
        try:
            self._budget.reserve(
                job_id,
                float(head["worst_case_usd"]),
                period_key=head.get("budget_period_key"),
                now=now,
            )
        except BudgetExhaustedError as exc:
            self._sm.validate_transition("queued", "failed", job_id)
            err_msg = str(exc)[:300]
            books_out = [
                {**b, "state": "failed" if b.get("state") == "pending" else b.get("state", "failed")}
                for b in (head.get("books") or [])
            ]
            failures_out = list(head.get("failures") or []) + [
                {"sha256": b["sha256"], "stage": "budget", "error": err_msg}
                for b in (head.get("books") or [])
            ]
            failed_job = self._sm.apply_state_fields(
                {
                    **head,
                    "code": "budget_exhausted",
                    "books": books_out,
                    "failures": failures_out,
                    "actual_usd": 0.0,
                    "gpu_s": 0.0,
                    "budget_settled": True,
                    "updated_at": ts,
                },
                "failed",
            )
            self._jobs.put_job(failed_job)
            return failed_job

        self._sm.validate_transition("queued", "running", job_id)
        running_job = self._sm.apply_state_fields(
            {
                **head,
                "spawn_started_at": ts,
                "budget_reserved": True,
                "updated_at": ts,
            },
            "running",
        )
        self._jobs.put_job(running_job)

        call_batches: list[list[str]] = list(running_job.get("call_batches") or [])
        call_timeouts: list[int] = list(running_job.get("call_timeouts") or [])
        source_paths: dict[str, str] = dict(running_job.get("source_paths") or {})
        books_by_sha = {b["sha256"]: b for b in (running_job.get("books") or [])}
        eff_containers = int(running_job.get("max_containers") or self._cfg.max_containers_default)
        call_ids: list[str] = list(running_job.get("call_ids") or [])

        for idx in range(len(call_ids), len(call_batches)):
            payload = [
                {
                    "sha256": sha,
                    "page_count": books_by_sha[sha]["page_count"],
                    "source_path": source_paths[sha],
                }
                for sha in call_batches[idx]
            ]
            try:
                cid = self._runner.spawn_batch(
                    payload,
                    {},
                    timeout_s=call_timeouts[idx],
                    max_containers=eff_containers,
                    job_id=job_id,
                    batch_index=idx,
                )
            except Exception as exc:  # noqa: BLE001
                err_msg = f"{type(exc).__name__}: {exc}"[:300]
                uncertain = ModalErrorClassifier.is_uncertain_spawn_error(exc)
                if not call_ids and not uncertain:
                    self._budget.release(job_id, period_key=running_job.get("budget_period_key"), now=now)
                    books_out = [
                        {**b, "state": "failed"} for b in (running_job.get("books") or [])
                    ]
                    failures_out = list(running_job.get("failures") or []) + [
                        {"sha256": b["sha256"], "stage": "spawn", "error": err_msg}
                        for b in (running_job.get("books") or [])
                    ]
                    failed_job = self._sm.apply_state_fields(
                        {
                            **running_job,
                            "books": books_out,
                            "failures": failures_out,
                            "actual_usd": 0.0,
                            "gpu_s": 0.0,
                            "budget_settled": True,
                            "updated_at": _iso(now),
                        },
                        "failed",
                    )
                    self._jobs.put_job(failed_job)
                    return failed_job

                not_started_from = idx + 1 if uncertain else idx
                not_started = list(range(not_started_from, len(call_batches)))
                not_started_shas = {
                    sha
                    for b_idx in not_started
                    for sha in call_batches[b_idx]
                }
                books_out = [
                    {**b, "state": "failed"}
                    if b.get("state") == "pending" and b["sha256"] in not_started_shas
                    else b
                    for b in (running_job.get("books") or [])
                ]
                failures_out = list(running_job.get("failures") or []) + [
                    {"sha256": b["sha256"], "stage": "spawn", "error": err_msg}
                    for b in (running_job.get("books") or [])
                    if b.get("state") == "pending" and b["sha256"] in not_started_shas
                ]
                running_job = {
                    **running_job,
                    "books": books_out,
                    "call_ids": call_ids,
                    "not_started_batches": not_started,
                    "cancel_requested": True,
                    "cancel_requested_at": running_job.get("cancel_requested_at") or _iso(now),
                    "spawn_failed": True,
                    "spawn_complete": not uncertain,
                    "failures": failures_out,
                    "updated_at": _iso(now),
                }
                self._jobs.put_job(running_job)
                return self._advance_running_job_locked(running_job, now=now)

            call_ids.append(cid)
            running_job = {
                **running_job,
                "call_ids": list(call_ids),
                "updated_at": _iso(now),
            }
            self._jobs.put_job(running_job)

        running_job = {
            **running_job,
            "spawn_complete": True,
            "updated_at": _iso(now),
        }
        self._jobs.put_job(running_job)
        return running_job

    @staticmethod
    def _has_missing_call_id(job: dict[str, Any]) -> bool:
        call_batches = list(job.get("call_batches") or [])
        call_ids = list(job.get("call_ids") or [])
        not_started = {int(i) for i in (job.get("not_started_batches") or [])}
        for idx in range(len(call_batches)):
            if idx in not_started:
                continue
            if idx >= len(call_ids) or not call_ids[idx]:
                return True
        return False

    def _reconcile_late_books_locked(self, job: dict[str, Any], *, now: datetime) -> dict[str, Any]:
        """Backfill book states from late ``call_done`` or book blobs without re-settling ledger."""
        job_id = job["job_id"]
        books = list(job.get("books") or [])
        if not any(b.get("state") != "done" for b in books):
            return job
        call_ids = list(job.get("call_ids") or [])
        call_batches = list(job.get("call_batches") or [])
        not_started = {int(i) for i in (job.get("not_started_batches") or [])}
        completed_books: dict[str, dict[str, Any]] = {}
        late_failures: list[dict[str, Any]] = []
        for idx in range(len(call_batches)):
            if idx in not_started:
                continue
            try:
                done_rec = self._jobs.get_call_done(job_id, idx)
            except Exception:  # noqa: BLE001
                done_rec = None
            if not isinstance(done_rec, dict) or not bool(done_rec.get("ok", False)):
                continue
            cid = call_ids[idx] if idx < len(call_ids) and call_ids[idx] else None
            res = self._probe._probe_from_done_record(cid, done_rec)
            if res.status is not None and isinstance(res.status.result, dict):
                for book in res.status.result.get("books") or []:
                    sha = book.get("sha256")
                    if sha:
                        completed_books[sha] = book
                        if self._blobs.get_book(job_id, sha) is None:
                            self._blobs.put_book(job_id, sha, book)
                for fail in res.status.result.get("failures") or []:
                    if isinstance(fail, dict) and fail.get("sha256"):
                        late_failures.append(dict(fail))

        existing_failures = {(f["sha256"], f.get("stage", "")): f for f in job.get("failures") or []}
        changed = False
        books_out = []
        for b in books:
            entry = dict(b)
            if entry.get("state") != "done":
                sha = entry["sha256"]
                book_obj = completed_books.get(sha)
                if book_obj is None:
                    book_obj = self._blobs.get_book(job_id, sha)
                if book_obj is not None:
                    entry["state"] = "done"
                    entry["failed_page_indexes"] = list(
                        (book_obj.get("status") or {}).get("failed_page_indexes") or []
                    )
                    changed = True
                elif entry.get("state") == "pending":
                    for fail in late_failures:
                        if fail["sha256"] == sha:
                            entry["state"] = "failed"
                            existing_failures.setdefault((sha, fail.get("stage", "")), fail)
                            changed = True
                            break
            books_out.append(entry)

        done_shas = {b["sha256"] for b in books_out if b.get("state") == "done"}
        for fail in late_failures:
            sha = fail["sha256"]
            if sha not in done_shas:
                key = (sha, fail.get("stage", ""))
                if key not in existing_failures:
                    existing_failures[key] = fail
                    changed = True

        failures_out = [f for f in existing_failures.values() if f.get("sha256") not in done_shas]
        if not changed and len(failures_out) == len(job.get("failures") or []):
            return job
        updated = {**job, "books": books_out, "failures": failures_out, "updated_at": _iso(now)}
        if job.get("state") in ("partial", "failed"):
            done_count = len(done_shas)
            failed_count = sum(1 for b in books_out if b.get("state") == "failed")
            if failed_count == 0 and done_count == len(books_out) and not job.get("spawn_failed", False):
                target_state = "succeeded"
            elif done_count > 0:
                target_state = "partial"
            else:
                target_state = job["state"]
            if target_state != job.get("state"):
                updated = self._sm.apply_state_fields(updated, target_state)
        self._jobs.put_job(updated)
        return updated

    async def _advance_locked(self, *, now: datetime | None = None) -> None:
        current_time = self._now(now)
        jobs_by_id: dict[str, dict[str, Any]] = {}
        for jid in self._jobs.list_job_ids():
            job = self._jobs.get_job(jid)
            if job is not None:
                jobs_by_id[jid] = job

        self._cleanup_expired_locked(jobs_by_id, now=current_time)

        for jid, tjob in list(jobs_by_id.items()):
            if tjob.get("state") in ("cancelled", "timeout", "partial", "failed"):
                jobs_by_id[jid] = self._reconcile_late_books_locked(tjob, now=current_time)

        running_jobs = [j for j in jobs_by_id.values() if j.get("state") == "running"]
        for rjob in running_jobs:
            updated = self._advance_running_job_locked(rjob, now=current_time)
            jobs_by_id[updated["job_id"]] = updated
            if updated.get("state") == "running":
                return

        for mjob in jobs_by_id.values():
            if self._sm.state_of(mjob) != "needs_manual_reconcile":
                continue
            if not self._has_missing_call_id(mjob):
                continue
            spawn_at = (
                _parse_iso(mjob["spawn_started_at"])
                if mjob.get("spawn_started_at")
                else _parse_iso(mjob["created_at"])
            )
            max_timeout = max((int(t) for t in (mjob.get("call_timeouts") or [])), default=config.TIMEOUT_S_DEFAULT)
            unblock_at = spawn_at + timedelta(seconds=max_timeout + self._cfg.missing_call_queue_margin_s)
            if current_time < unblock_at:
                return

        queued_jobs = sorted(
            (j for j in jobs_by_id.values() if j.get("state") == "queued"),
            key=lambda j: (int(j.get("queue_seq") or 0), str(j.get("created_at") or ""), str(j["job_id"])),
        )
        for qjob in queued_jobs:
            started = self._start_queued_job_locked(qjob, now=current_time)
            if started.get("state") == "running":
                return

    async def advance(self, *, now: datetime | None = None) -> None:
        async with self._get_lock():
            await self._advance_locked(now=now)

    async def create_job(
        self,
        *,
        files: Sequence[tuple[str, bytes | Path]],
        client_job_id: str,
        max_usd: float | None = None,
        max_usd_worst: float | None = None,
        max_pages_per_call: int | None = None,
        max_containers: int | None = None,
        timeout_s: int | None = None,
        now: datetime | None = None,
    ) -> dict[str, Any]:
        cid, eff_max_usd, eff_max_usd_worst, eff_pages, eff_containers, eff_timeout = self._validate_params(
            client_job_id=client_job_id,
            max_usd=max_usd,
            max_usd_worst=max_usd_worst,
            max_pages_per_call=max_pages_per_call,
            max_containers=max_containers,
            timeout_s=timeout_s,
        )
        items, raw_by_sha = self._parse_pdfs(files)
        try:
            calls = plan.batch_pdfs(items, eff_pages)
        except ValueError as exc:
            raise BadRequestError(str(exc)) from exc

        est = plan.estimate(calls, cold_start=True)
        worst = plan.worst_case_usd(calls, cold_start=True, override=eff_timeout)
        if est.usd > eff_max_usd or worst > eff_max_usd_worst:
            raise CostRefusedError(
                f"estimated ${est.usd:.4f} (worst ${worst:.4f}) exceeds cap "
                f"(max_usd=${eff_max_usd:.4f}, max_usd_worst=${eff_max_usd_worst:.4f})",
                estimate_usd=est.usd,
                worst_case_usd=worst,
            )

        self._budget.budget_period()
        self._budget.total_budget_usd()

        fingerprint = self._request_fingerprint(
            items,
            max_usd=eff_max_usd,
            max_usd_worst=eff_max_usd_worst,
            max_pages_per_call=eff_pages,
            max_containers=eff_containers,
            timeout_s=eff_timeout,
        )

        async with self._get_lock():
            created_dt = self._now(now)
            await self._advance_locked(now=created_dt)

            existing = self._idempotency.get(cid)
            if existing is not None:
                if existing.get("fingerprint") != fingerprint:
                    raise IdempotencyConflictError("client_job_id already used with different files or parameters")
                if existing.get("status") == "ready" and "response" in existing:
                    return existing["response"]
                existing_jid = existing.get("job_id")
                existing_job = self._jobs.get_job(existing_jid) if existing_jid else None
                if existing_job is not None:
                    response = {
                        "job_id": existing_job["job_id"],
                        "estimate_usd": round(float(existing_job.get("estimate_usd") or 0.0), 6),
                        "worst_case_usd": round(float(existing_job.get("worst_case_usd") or 0.0), 6),
                        "books": [
                            {"sha256": b["sha256"], "page_count": b["page_count"]}
                            for b in (existing_job.get("books") or [])
                        ],
                    }
                    self._idempotency.put(
                        cid,
                        {"fingerprint": fingerprint, "status": "ready", "job_id": existing_job["job_id"], "response": response},
                    )
                    return response
                if existing.get("run_id"):
                    self._blobs.delete_run(existing["run_id"])
                self._idempotency.delete(cid)

            snap = self._budget.snapshot(now=created_dt)
            if snap["spent_usd"] + worst > snap["total_usd"] + 1e-9:
                raise BudgetExhaustedError(
                    f"budget exhausted: spent=${snap['spent_usd']:.4f} + worst_case=${worst:.4f} "
                    f"> total=${snap['total_usd']:.4f}"
                )

            job_id = secrets.token_hex(16)
            run_id = secrets.token_hex(8)
            ts = _iso(created_dt)
            self._idempotency.put(
                cid,
                {
                    "fingerprint": fingerprint,
                    "status": "pending",
                    "job_id": job_id,
                    "run_id": run_id,
                    "created_at": ts,
                },
            )

            source_paths: dict[str, str] = {}
            for item in items:
                source_paths[item.sha256] = self._blobs.put_pdf(run_id, item.sha256, raw_by_sha[item.sha256])

            max_seq = 0
            for jid in self._jobs.list_job_ids():
                j = self._jobs.get_job(jid)
                if j is not None:
                    max_seq = max(max_seq, int(j.get("queue_seq") or 0))

            call_batches = [[it.sha256 for it in call_items] for call_items in calls]
            call_timeouts = [
                plan.timeout_for(call_items, cold_start=True, override=eff_timeout) for call_items in calls
            ]
            job_record = {
                "job_id": job_id,
                "client_job_id": cid,
                "run_id": run_id,
                "queue_seq": max_seq + 1,
                "state": "queued",
                "books": [{"sha256": it.sha256, "page_count": it.page_count, "state": "pending"} for it in items],
                "failures": [],
                "estimate_usd": round(est.usd, 6),
                "worst_case_usd": round(worst, 6),
                "max_usd": round(eff_max_usd, 6),
                "max_containers": eff_containers,
                "actual_usd": 0.0,
                "gpu_s": 0.0,
                "cold_start": False,
                "over_cap": False,
                "needs_manual_reconcile": False,
                "call_ids": [],
                "call_batches": call_batches,
                "call_timeouts": call_timeouts,
                "source_paths": source_paths,
                "not_started_batches": [],
                "spawn_complete": False,
                "spawn_failed": False,
                "cancel_requested": False,
                "budget_reserved": False,
                "budget_settled": False,
                "budget_period_key": self._budget.period_key_for(created_dt),
                "created_at": ts,
                "updated_at": ts,
            }
            self._jobs.put_job(job_record)

            response = {
                "job_id": job_id,
                "estimate_usd": round(est.usd, 6),
                "worst_case_usd": round(worst, 6),
                "books": [{"sha256": it.sha256, "page_count": it.page_count} for it in items],
            }
            self._idempotency.put(
                cid,
                {"fingerprint": fingerprint, "status": "ready", "job_id": job_id, "response": response},
            )
            await self._advance_locked(now=created_dt)
            return response

    async def get_job(self, job_id: str, *, now: datetime | None = None) -> dict[str, Any]:
        async with self._get_lock():
            await self._advance_locked(now=now)
            job = self._jobs.get_job(job_id)
            if job is None:
                raise NotFoundError(f"job {job_id} not found")
            return _public_job_view(job)

    async def get_book(self, job_id: str, sha256: str, *, now: datetime | None = None) -> dict[str, Any]:
        async with self._get_lock():
            await self._advance_locked(now=now)
            job = self._jobs.get_job(job_id)
            if job is None:
                raise NotFoundError(f"job {job_id} not found")
            if not any(b["sha256"] == sha256 for b in job.get("books") or []):
                raise NotFoundError(f"book {sha256} not found in job {job_id}")
            book = self._blobs.get_book(job_id, sha256)
            if book is None:
                raise NotFoundError(f"book {sha256} result is not available")
            return book

    async def cancel_job(self, job_id: str, *, now: datetime | None = None) -> dict[str, Any]:
        async with self._get_lock():
            current_time = self._now(now)
            job = self._jobs.get_job(job_id)
            if job is None:
                raise NotFoundError(f"job {job_id} not found")
            sm_state = self._sm.state_of(job)
            if sm_state == "queued":
                ts = _iso(current_time)
                self._sm.validate_transition("queued", "cancelled", job_id)
                self._budget.release(job_id, period_key=job.get("budget_period_key"), now=current_time)
                job = self._sm.apply_state_fields(
                    {
                        **job,
                        "cancel_requested": True,
                        "cancel_requested_at": job.get("cancel_requested_at") or ts,
                        "budget_settled": True,
                        "updated_at": ts,
                    },
                    "cancelled",
                )
                self._jobs.put_job(job)
            elif sm_state not in self._sm.TERMINAL_STATES:
                ts = _iso(current_time)
                job = {
                    **job,
                    "cancel_requested": True,
                    "cancel_requested_at": job.get("cancel_requested_at") or ts,
                    "updated_at": ts,
                }
                self._jobs.put_job(job)

            await self._advance_locked(now=current_time)
            refreshed = self._jobs.get_job(job_id)
            return _public_job_view(refreshed or job)

    async def delete_job(self, job_id: str, *, now: datetime | None = None) -> None:
        async with self._get_lock():
            await self._advance_locked(now=now)
            job = self._jobs.get_job(job_id)
            if job is None:
                raise NotFoundError(f"job {job_id} not found")
            sm_state = self._sm.state_of(job)
            if sm_state not in self._sm.TERMINAL_STATES:
                raise ConflictError(f"job {job_id} is {job['state']}; cannot delete non-terminal job")
            if sm_state == "needs_manual_reconcile":
                raise ConflictError(f"job {job_id} needs manual reconcile; cannot delete")
            self._delete_job_records(job)

    async def get_budget(self, *, now: datetime | None = None) -> dict[str, Any]:
        async with self._get_lock():
            await self._advance_locked(now=now)
            return self._budget.snapshot(now=now)
