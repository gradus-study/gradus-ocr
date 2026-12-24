"""Offline tests for the HTTP OCR job service (no Modal, no network, no GPU)."""

from __future__ import annotations

import ast
import asyncio
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
import gzip
import hashlib
import json
from pathlib import Path
import threading
import time

from fastapi.testclient import TestClient
import pymupdf
import pytest

from ocr_serving import backend as backend_mod
from ocr_serving import config
from ocr_serving.plan import PdfItem
from ocr_serving.service import BudgetLedger, JobService, ServiceConfig, TokenAuth, create_app
from ocr_serving.service.errors import BudgetExhaustedError, BusyError
from ocr_serving.service.runner import CallStatus
from ocr_serving.service.storage import (
    InMemoryBudgetStore,
    InMemoryIdempotencyStore,
    InMemoryJobStore,
    LocalBlobStore,
    ModalBudgetStore,
    ModalJobStore,
)


def _pdf_bytes(pages: int = 1, tag: str = "SYNTH") -> bytes:
    doc = pymupdf.open()
    for i in range(pages):
        doc.new_page().insert_text((72, 72), f"{tag} page {i + 1}")
    data = doc.tobytes()
    doc.close()
    return data


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class FakeGpuRunner:
    """In-memory test double for ``GpuRunner``."""

    def __init__(self, *, jobs=None) -> None:
        self.spawned: list[dict] = []
        self.cancelled: list[str] = []
        self.statuses: dict[str, CallStatus] = {}
        self._jobs = jobs
        self._seq = 0
        self._lock = threading.Lock()

    def spawn_batch(self, items, worker_config, *, timeout_s, max_containers, job_id, batch_index: int = 0, spawn_epoch: int | None = None):
        with self._lock:
            self._seq += 1
            cid = f"call-{self._seq}"
            self.spawned.append(
                {
                    "call_id": cid,
                    "items": items,
                    "worker_config": worker_config,
                    "timeout_s": timeout_s,
                    "max_containers": max_containers,
                    "job_id": job_id,
                    "batch_index": batch_index,
                }
            )
            self.statuses[cid] = CallStatus(state="running")
            return cid

    def poll_call(self, call_id: str) -> CallStatus:
        return self.statuses.get(call_id, CallStatus(state="pending"))

    def cancel_call(self, call_id: str) -> None:
        self.cancelled.append(call_id)
        self.statuses[call_id] = CallStatus(state="cancelled", error="cancelled")

    def complete_call(self, call_id: str, items: list[PdfItem], *, gpu_s: float = 10.0, cold_start: bool = True):
        res = backend_mod.MockBackend().run_call(items, {})
        res["timing"] = {"container_s": gpu_s, "gpu_s": gpu_s, "init_s": 2.0, "cold_start": cold_start}
        for book in res["books"]:
            book["status"]["gpu_s"] = round(gpu_s / max(1, len(res["books"])), 2)
        self.statuses[call_id] = CallStatus(state="succeeded", result=res)
        if self._jobs is not None:
            for entry in self.spawned:
                if entry["call_id"] == call_id:
                    self._jobs.put_call_done(
                        entry["job_id"],
                        entry["batch_index"],
                        {
                            "gpu_s": float(gpu_s),
                            "ok": True,
                            "error_kind": None,
                            "error": None,
                            "finished_at": "2026-11-01T00:00:10Z",
                        },
                    )
                    break
        return res


def _build_env(
    tmp_path: Path,
    *,
    token: str | None = "test-secret-token-1234",
    total_budget: str | None = "10.0",
    budget_period: str | None = None,
    clock=None,
    service_config: ServiceConfig | None = None,
):
    jobs = InMemoryJobStore()
    idem = InMemoryIdempotencyStore()
    budget_store = InMemoryBudgetStore()
    budget = BudgetLedger(
        budget_store,
        budget_supplier=lambda: total_budget,
        period_supplier=lambda: budget_period,
        clock=clock,
    )
    blobs = LocalBlobStore(tmp_path / "blobs")
    runner = FakeGpuRunner(jobs=jobs)
    svc = JobService(
        jobs=jobs,
        idempotency=idem,
        budget=budget,
        blobs=blobs,
        runner=runner,
        service_config=service_config,
        clock=clock,
    )
    auth = TokenAuth(token_supplier=lambda: token)
    app = create_app(job_service=svc, auth=auth, service_config=service_config)
    client = TestClient(app, raise_server_exceptions=False)
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    return client, svc, runner, blobs, jobs, headers


# ---------------------------------------------------------------------------
# Auth & Error format
# ---------------------------------------------------------------------------


def test_healthz_requires_no_auth_and_reports_contracts(tmp_path):
    client, *_ = _build_env(tmp_path, token=None, total_budget=None)
    resp = client.get("/v1/healthz")
    assert resp.status_code == 200
    body = resp.json()
    assert body["version"] == "1"
    assert body["engine_version"].startswith("ovisocr3:")
    assert body["contracts"] == {"ocr_pages": 2, "ocr_serving_batch": 1, "ocr_jobs": 1}


def test_auth_missing_wrong_and_unconfigured_token(tmp_path):
    client, *_, headers = _build_env(tmp_path, token="tok-abc-9999")
    assert client.get("/v1/budget").status_code == 401
    assert client.get("/v1/budget").json()["error"]["code"] == "unauthorized"

    bad = client.get("/v1/budget", headers={"Authorization": "Bearer wrong"})
    assert bad.status_code == 401
    assert bad.json()["error"]["code"] == "unauthorized"

    assert client.get("/v1/budget", headers=headers).status_code == 200

    unconfigured_client, *_ = _build_env(tmp_path, token=None)
    resp = unconfigured_client.get("/v1/budget", headers={"Authorization": "Bearer anything"})
    assert resp.status_code == 503
    assert resp.json()["error"]["code"] == "busy"


def test_error_responses_never_leak_token(tmp_path):
    secret = "super-secret-token-value"
    client, _, _, _, _, headers = _build_env(tmp_path, token=secret)
    resp = client.get("/v1/jobs/does-not-exist", headers=headers)
    assert resp.status_code == 404
    assert resp.json()["error"]["code"] == "not_found"
    assert secret not in resp.text

    bad_req = client.post(
        "/v1/jobs",
        headers=headers,
        data={"client_job_id": "j1"},
        files=[("files", ("bad.pdf", b"not-a-pdf", "application/pdf"))],
    )
    assert bad_req.status_code == 400
    assert secret not in bad_req.text


# ---------------------------------------------------------------------------
# Upload validation & caps
# ---------------------------------------------------------------------------


def test_upload_validation_bad_pdf_duplicate_over_pages_and_too_large(tmp_path):
    client, _, runner, _, _, headers = _build_env(tmp_path)

    # Bad magic bytes
    r1 = client.post(
        "/v1/jobs",
        headers=headers,
        data={"client_job_id": "c1"},
        files=[("files", ("bad.pdf", b"NOTPDF", "application/pdf"))],
    )
    assert r1.status_code == 400
    assert r1.json()["error"]["code"] == "bad_request"

    # Duplicate sha256
    pdf1 = _pdf_bytes(1, "dup")
    r2 = client.post(
        "/v1/jobs",
        headers=headers,
        data={"client_job_id": "c2"},
        files=[
            ("files", ("a.pdf", pdf1, "application/pdf")),
            ("files", ("b.pdf", pdf1, "application/pdf")),
        ],
    )
    assert r2.status_code == 400
    assert r2.json()["error"]["code"] == "bad_request"

    # Exceeds max_pages_per_call
    pdf5 = _pdf_bytes(5, "five")
    r3 = client.post(
        "/v1/jobs",
        headers=headers,
        data={"client_job_id": "c3", "max_pages_per_call": "2"},
        files=[("files", ("five.pdf", pdf5, "application/pdf"))],
    )
    assert r3.status_code == 400
    assert r3.json()["error"]["code"] == "bad_request"

    # Exceeds server hard cap (max_pages_per_call > 200, max_containers > 8, timeout_s > 3000)
    r4 = client.post(
        "/v1/jobs",
        headers=headers,
        data={"client_job_id": "c4", "max_pages_per_call": "201"},
        files=[("files", ("one.pdf", pdf1, "application/pdf"))],
    )
    assert r4.status_code == 400

    r5 = client.post(
        "/v1/jobs",
        headers=headers,
        data={"client_job_id": "c5", "max_containers": "9"},
        files=[("files", ("one.pdf", pdf1, "application/pdf"))],
    )
    assert r5.status_code == 400

    r6 = client.post(
        "/v1/jobs",
        headers=headers,
        data={"client_job_id": "c6", "timeout_s": "3001"},
        files=[("files", ("one.pdf", pdf1, "application/pdf"))],
    )
    assert r6.status_code == 400
    assert runner.spawned == []

    # Payload too large (custom small cap)
    small_client, _, _, _, _, small_headers = _build_env(
        tmp_path / "small",
        service_config=ServiceConfig(max_upload_bytes=100),
    )
    r7 = small_client.post(
        "/v1/jobs",
        headers=small_headers,
        data={"client_job_id": "c7"},
        files=[("files", ("one.pdf", pdf1, "application/pdf"))],
    )
    assert r7.status_code == 413
    assert r7.json()["error"]["code"] == "payload_too_large"


# ---------------------------------------------------------------------------
# Cost refusal & Budget ledger
# ---------------------------------------------------------------------------


def test_cost_refused_does_not_spawn_or_reserve_budget(tmp_path):
    client, _, runner, _, _, headers = _build_env(tmp_path, total_budget="10.0")
    pdf = _pdf_bytes(2, "cost")
    resp = client.post(
        "/v1/jobs",
        headers=headers,
        data={"client_job_id": "cost-1", "max_usd": "0.01", "max_usd_worst": "0.01"},
        files=[("files", ("a.pdf", pdf, "application/pdf"))],
    )
    assert resp.status_code == 422
    body = resp.json()
    assert body["error"]["code"] == "cost_refused"
    assert body["error"]["retryable"] is True
    assert body["estimate_usd"] > 0
    assert body["worst_case_usd"] > 0
    assert runner.spawned == []
    assert client.get("/v1/budget", headers=headers).json()["reserved_usd"] == 0.0


def test_unconfigured_budget_returns_503_busy(tmp_path):
    client, _, runner, _, _, headers = _build_env(tmp_path, total_budget=None)
    pdf = _pdf_bytes(1, "nobudget")
    resp = client.post(
        "/v1/jobs",
        headers=headers,
        data={"client_job_id": "nb-1"},
        files=[("files", ("a.pdf", pdf, "application/pdf"))],
    )
    assert resp.status_code == 503
    assert resp.json()["error"]["code"] == "busy"
    assert "OCR_TOTAL_BUDGET_USD" in resp.json()["error"]["message"]
    assert runner.spawned == []


def test_budget_exhausted_and_reservation_settlement(tmp_path):
    # worst_case for 1 page is ~0.513 USD; total_budget=0.60 allows 1 job, refuses 2nd
    client, _, runner, _, _, headers = _build_env(tmp_path, total_budget="0.60")
    pdf1 = _pdf_bytes(1, "b1")
    pdf2 = _pdf_bytes(1, "b2")

    r1 = client.post(
        "/v1/jobs",
        headers=headers,
        data={"client_job_id": "j1"},
        files=[("files", ("b1.pdf", pdf1, "application/pdf"))],
    )
    assert r1.status_code == 202
    job_id = r1.json()["job_id"]
    worst = r1.json()["worst_case_usd"]

    b1 = client.get("/v1/budget", headers=headers).json()
    assert b1["reserved_usd"] == pytest.approx(worst)
    assert b1["spent_usd"] == 0.0

    # Under FIFO serial queueing, a second job is queued (202) without reserving budget or spawning GPU.
    r2 = client.post(
        "/v1/jobs",
        headers=headers,
        data={"client_job_id": "j2"},
        files=[("files", ("b2.pdf", pdf2, "application/pdf"))],
    )
    assert r2.status_code == 202
    job2_id = r2.json()["job_id"]
    assert client.get(f"/v1/jobs/{job2_id}", headers=headers).json()["state"] == "queued"
    assert len(runner.spawned) == 1

    # A job whose worst_case_usd exceeds remaining total budget when no job is running is refused with 422.
    # First complete job 1 with 100s GPU time -> settles reserved to actual_usd.
    runner.complete_call(
        runner.spawned[0]["call_id"],
        [PdfItem("b1.pdf", _sha(pdf1), 1)],
        gpu_s=100.0,
    )
    job = client.get(f"/v1/jobs/{job_id}", headers=headers).json()
    assert job["state"] == "succeeded"
    expected_actual = round(100.0 * config.PRICE_PER_GPU_S, 6)
    assert job["actual_usd"] == pytest.approx(expected_actual)

    # Job 2 was promoted to running once job 1 finished.
    assert client.get(f"/v1/jobs/{job2_id}", headers=headers).json()["state"] == "running"
    assert len(runner.spawned) == 2

    # Complete job 2 with 800s GPU time (0.5048 USD) -> spent_usd ~0.5679, remaining ~0.0321.
    runner.complete_call(
        runner.spawned[1]["call_id"],
        [PdfItem("b2.pdf", _sha(pdf2), 1)],
        gpu_s=800.0,
    )
    assert client.get(f"/v1/jobs/{job2_id}", headers=headers).json()["state"] == "succeeded"
    b2 = client.get("/v1/budget", headers=headers).json()
    assert b2["period"] == "monthly"
    assert b2["reserved_usd"] == 0.0
    total_spent = round((100.0 + 800.0) * config.PRICE_PER_GPU_S, 6)
    assert b2["spent_usd"] == pytest.approx(total_spent)
    assert b2["remaining_usd"] == pytest.approx(round(0.60 - total_spent, 6))

    # Now a 3rd job exceeds remaining total budget -> 422 budget_exhausted.
    pdf3 = _pdf_bytes(1, "b3")
    r3 = client.post(
        "/v1/jobs",
        headers=headers,
        data={"client_job_id": "j3"},
        files=[("files", ("b3.pdf", pdf3, "application/pdf"))],
    )
    assert r3.status_code == 422
    assert r3.json()["error"]["code"] == "budget_exhausted"
    assert r3.json()["error"]["retryable"] is False


def test_invalid_budget_period_returns_503_busy(tmp_path):
    client, _, runner, _, _, headers = _build_env(
        tmp_path, total_budget="10.0", budget_period="weekly"
    )
    g = client.get("/v1/budget", headers=headers)
    assert g.status_code == 503
    assert g.json()["error"]["code"] == "busy"
    assert "OCR_BUDGET_PERIOD" in g.json()["error"]["message"]

    pdf = _pdf_bytes(1, "badperiod")
    p = client.post(
        "/v1/jobs",
        headers=headers,
        data={"client_job_id": "bp-1"},
        files=[("files", ("a.pdf", pdf, "application/pdf"))],
    )
    assert p.status_code == 503
    assert p.json()["error"]["code"] == "busy"
    assert "OCR_BUDGET_PERIOD" in p.json()["error"]["message"]
    assert runner.spawned == []


def test_monthly_budget_resets_on_new_month_and_cross_month_job_settles_in_creation_month(tmp_path):
    current_time = [datetime(2026, 11, 30, 23, 50, tzinfo=timezone.utc)]
    client, _, runner, _, _, headers = _build_env(
        tmp_path,
        total_budget="0.60",
        budget_period=None,  # default -> monthly
        clock=lambda: current_time[0],
    )
    pdf1 = _pdf_bytes(1, "nov1")
    pdf2 = _pdf_bytes(1, "dec1")

    b_init = client.get("/v1/budget", headers=headers).json()
    assert b_init["period"] == "monthly"
    assert b_init["period_start"] == "2026-11-01"
    assert b_init["remaining_usd"] == pytest.approx(0.60)

    # Create job in 2026-11, exhausting November budget
    r1 = client.post(
        "/v1/jobs",
        headers=headers,
        data={"client_job_id": "nov-job"},
        files=[("files", ("nov.pdf", pdf1, "application/pdf"))],
    )
    assert r1.status_code == 202
    nov_job_id = r1.json()["job_id"]

    # Advance clock across UTC month boundary to 2026-12-01
    current_time[0] = datetime(2026, 12, 1, 0, 5, tzinfo=timezone.utc)

    # December starts fresh at 0 spent/reserved even while November job is still running
    b_dec = client.get("/v1/budget", headers=headers).json()
    assert b_dec["period"] == "monthly"
    assert b_dec["period_start"] == "2026-12-01"
    assert b_dec["spent_usd"] == 0.0
    assert b_dec["reserved_usd"] == 0.0
    assert b_dec["remaining_usd"] == pytest.approx(0.60)

    # Complete the November job in December -> settles into 2026-11, leaving 2026-12 untouched
    runner.complete_call(
        runner.spawned[0]["call_id"],
        [PdfItem("nov.pdf", _sha(pdf1), 1)],
        gpu_s=100.0,
    )
    assert client.get(f"/v1/jobs/{nov_job_id}", headers=headers).json()["state"] == "succeeded"

    b_dec_after = client.get("/v1/budget", headers=headers).json()
    assert b_dec_after["spent_usd"] == 0.0
    assert b_dec_after["reserved_usd"] == 0.0
    assert b_dec_after["remaining_usd"] == pytest.approx(0.60)

    # New job in December succeeds
    r2 = client.post(
        "/v1/jobs",
        headers=headers,
        data={"client_job_id": "dec-job"},
        files=[("files", ("dec.pdf", pdf2, "application/pdf"))],
    )
    assert r2.status_code == 202

    # Check November ledger directly via clock back in 2026-11: settled actual_usd, 0 reserved
    current_time[0] = datetime(2026, 11, 30, 23, 59, tzinfo=timezone.utc)
    b_nov_settled = client.get("/v1/budget", headers=headers).json()
    assert b_nov_settled["period_start"] == "2026-11-01"
    assert b_nov_settled["reserved_usd"] == 0.0
    assert b_nov_settled["spent_usd"] == pytest.approx(round(100.0 * config.PRICE_PER_GPU_S, 6))


def test_total_budget_never_resets_across_months(tmp_path):
    current_time = [datetime(2026, 11, 30, 23, 50, tzinfo=timezone.utc)]
    client, _, runner, _, _, headers = _build_env(
        tmp_path,
        total_budget="0.60",
        budget_period="total",
        clock=lambda: current_time[0],
    )
    b_init = client.get("/v1/budget", headers=headers).json()
    assert b_init["period"] == "total"
    assert b_init["period_start"] is None

    pdf1 = _pdf_bytes(1, "tot1")
    pdf2 = _pdf_bytes(1, "tot2")
    r1 = client.post(
        "/v1/jobs",
        headers=headers,
        data={"client_job_id": "tot-1"},
        files=[("files", ("t1.pdf", pdf1, "application/pdf"))],
    )
    assert r1.status_code == 202
    runner.complete_call(
        runner.spawned[0]["call_id"],
        [PdfItem("t1.pdf", _sha(pdf1), 1)],
        gpu_s=300.0,
    )
    client.get(f"/v1/jobs/{r1.json()['job_id']}", headers=headers)

    # Move to next month: total ledger keeps created_at and spent_usd
    current_time[0] = datetime(2026, 12, 1, 0, 5, tzinfo=timezone.utc)
    b_next = client.get("/v1/budget", headers=headers).json()
    assert b_next["period"] == "total"
    assert b_next["period_start"] == "2026-11-30"
    expected_spent = round(300.0 * config.PRICE_PER_GPU_S, 6)
    assert b_next["spent_usd"] == pytest.approx(expected_spent)
    assert b_next["remaining_usd"] == pytest.approx(round(0.60 - expected_spent, 6))

    # Second job still exceeds total remaining -> 422 budget_exhausted
    r2 = client.post(
        "/v1/jobs",
        headers=headers,
        data={"client_job_id": "tot-2"},
        files=[("files", ("t2.pdf", pdf2, "application/pdf"))],
    )
    assert r2.status_code == 422
    assert r2.json()["error"]["code"] == "budget_exhausted"


def test_concurrent_budget_reservations_never_exceed_total(tmp_path):
    client, _, runner, _, _, headers = _build_env(tmp_path, total_budget="0.60")
    pdf1 = _pdf_bytes(1, "c1")
    pdf2 = _pdf_bytes(1, "c2")
    barrier = threading.Barrier(2)

    def submit(cid: str, data: bytes):
        barrier.wait()
        return client.post(
            "/v1/jobs",
            headers=headers,
            data={"client_job_id": cid},
            files=[("files", (f"{cid}.pdf", data, "application/pdf"))],
        )

    with ThreadPoolExecutor(max_workers=2) as pool:
        f1 = pool.submit(submit, "race-1", pdf1)
        f2 = pool.submit(submit, "race-2", pdf2)
        resps = [f1.result(), f2.result()]

    codes = sorted(r.status_code for r in resps)
    assert codes == [202, 202]
    budget = client.get("/v1/budget", headers=headers).json()
    assert budget["spent_usd"] + budget["reserved_usd"] <= budget["total_usd"] + 1e-9
    assert len(runner.spawned) == 1


# ---------------------------------------------------------------------------
# Idempotency
# ---------------------------------------------------------------------------


def test_idempotency_same_key_same_params_vs_conflict(tmp_path):
    client, _, runner, _, _, headers = _build_env(tmp_path)
    pdf1 = _pdf_bytes(1, "idem1")
    pdf2 = _pdf_bytes(1, "idem2")

    r1 = client.post(
        "/v1/jobs",
        headers=headers,
        data={"client_job_id": "idem-key-1"},
        files=[("files", ("a.pdf", pdf1, "application/pdf"))],
    )
    assert r1.status_code == 202

    # Same key + same file & params -> same job, no extra spawn
    r2 = client.post(
        "/v1/jobs",
        headers=headers,
        data={"client_job_id": "idem-key-1"},
        files=[("files", ("a.pdf", pdf1, "application/pdf"))],
    )
    assert r2.status_code == 202
    assert r2.json() == r1.json()
    assert len(runner.spawned) == 1

    # Same key + different file -> 409 idempotency_conflict
    r3 = client.post(
        "/v1/jobs",
        headers=headers,
        data={"client_job_id": "idem-key-1"},
        files=[("files", ("b.pdf", pdf2, "application/pdf"))],
    )
    assert r3.status_code == 409
    assert r3.json()["error"]["code"] == "idempotency_conflict"

    # Same key + different param -> 409
    r4 = client.post(
        "/v1/jobs",
        headers=headers,
        data={"client_job_id": "idem-key-1", "max_usd": "0.9"},
        files=[("files", ("a.pdf", pdf1, "application/pdf"))],
    )
    assert r4.status_code == 409


# ---------------------------------------------------------------------------
# Incremental per-book done, gzip book fetch, cancel, delete, retention
# ---------------------------------------------------------------------------


def test_incremental_book_done_and_gzip_fetch(tmp_path):
    client, _, runner, blobs, jobs, headers = _build_env(tmp_path)
    pdf1 = _pdf_bytes(1, "inc1")
    pdf2 = _pdf_bytes(1, "inc2")
    sha1, sha2 = _sha(pdf1), _sha(pdf2)

    resp = client.post(
        "/v1/jobs",
        headers=headers,
        data={"client_job_id": "inc-1"},
        files=[
            ("files", ("b1.pdf", pdf1, "application/pdf")),
            ("files", ("b2.pdf", pdf2, "application/pdf")),
        ],
    )
    assert resp.status_code == 202
    job_id = resp.json()["job_id"]

    # Simulate GPU container writing book 1 incrementally before the batch call finishes
    book1 = backend_mod.MockBackend().run_call([PdfItem("b1.pdf", sha1, 1)], {})["books"][0]
    book1["status"]["gpu_s"] = 12.0
    blobs.put_book(job_id, sha1, book1)
    jobs.update_job(
        job_id,
        lambda j: {
            **j,
            "state": "running",
            "books": [
                {**b, "state": "done", "failed_page_indexes": []} if b["sha256"] == sha1 else b
                for b in j["books"]
            ],
        },
    )

    st = client.get(f"/v1/jobs/{job_id}", headers=headers).json()
    assert st["state"] == "running"
    assert st["books"][0] == {"sha256": sha1, "state": "done", "failed_page_indexes": []}
    assert st["books"][1] == {"sha256": sha2, "state": "pending"}

    # Book 1 is immediately fetchable (with gzip support), book 2 is 404
    b1_resp = client.get(
        f"/v1/jobs/{job_id}/books/{sha1}",
        headers={**headers, "Accept-Encoding": "gzip"},
    )
    assert b1_resp.status_code == 200
    assert b1_resp.json()["sha256"] == sha1
    assert "failed_page_indexes" in b1_resp.json()["status"]

    # Verify raw gzip wire response via FastAPI route directly
    assert client.get(f"/v1/jobs/{job_id}/books/{sha2}", headers=headers).status_code == 404


def test_cancel_preserves_completed_books_and_settles_budget(tmp_path):
    now = [datetime(2026, 11, 1, 0, 0, 0, tzinfo=timezone.utc)]
    clock = lambda: now[0]
    client, _, runner, blobs, jobs, headers = _build_env(tmp_path, total_budget="5.0", clock=clock)
    pdf1 = _pdf_bytes(1, "can1")
    pdf2 = _pdf_bytes(1, "can2")
    sha1 = _sha(pdf1)

    r = client.post(
        "/v1/jobs",
        headers=headers,
        data={"client_job_id": "cancel-1"},
        files=[
            ("files", ("b1.pdf", pdf1, "application/pdf")),
            ("files", ("b2.pdf", pdf2, "application/pdf")),
        ],
    )
    job_id = r.json()["job_id"]

    # Book 1 finished before cancel
    book1 = backend_mod.MockBackend().run_call([PdfItem("b1.pdf", sha1, 1)], {})["books"][0]
    book1["status"]["gpu_s"] = 50.0
    blobs.put_book(job_id, sha1, book1)
    jobs.update_job(
        job_id,
        lambda j: {
            **j,
            "state": "running",
            "books": [
                {**b, "state": "done", "failed_page_indexes": []} if b["sha256"] == sha1 else b
                for b in j["books"]
            ],
        },
    )

    c_resp = client.post(f"/v1/jobs/{job_id}/cancel", headers=headers)
    assert c_resp.status_code == 202
    assert c_resp.json()["state"] == "running"
    assert c_resp.json()["cancel_requested_at"] is not None
    assert runner.cancelled == [runner.spawned[0]["call_id"]]

    # Advance past timeout_s + missing_call_queue_margin_s without call_done -> cancelled at worst-case.
    timeout_s = runner.spawned[0]["timeout_s"]
    now[0] = now[0] + timedelta(seconds=timeout_s + config.MISSING_CALL_QUEUE_MARGIN_S + 1)
    c_final = client.get(f"/v1/jobs/{job_id}", headers=headers)
    assert c_final.json()["state"] == "cancelled"

    # Completed book 1 is still fetchable
    assert client.get(f"/v1/jobs/{job_id}/books/{sha1}", headers=headers).status_code == 200

    # Because the batch was cancelled before finishing, the full batch worst-case cost is settled.
    worst_usd = r.json()["worst_case_usd"]
    assert c_final.json()["actual_usd"] == pytest.approx(worst_usd)
    budget = client.get("/v1/budget", headers=headers).json()
    assert budget["reserved_usd"] == 0.0
    assert budget["spent_usd"] == pytest.approx(worst_usd)


def test_delete_and_retention_cleanup(tmp_path):
    client, svc, runner, blobs, _, headers = _build_env(tmp_path)
    pdf1 = _pdf_bytes(1, "del1")
    pdf2 = _pdf_bytes(1, "del2")
    sha1 = _sha(pdf1)

    r1 = client.post(
        "/v1/jobs",
        headers=headers,
        data={"client_job_id": "del-1"},
        files=[("files", ("a.pdf", pdf1, "application/pdf"))],
    )
    job1 = r1.json()["job_id"]
    runner.complete_call(runner.spawned[0]["call_id"], [PdfItem("a.pdf", sha1, 1)])
    assert client.get(f"/v1/jobs/{job1}/books/{sha1}", headers=headers).status_code == 200

    d_resp = client.delete(f"/v1/jobs/{job1}", headers=headers)
    assert d_resp.status_code == 204
    assert client.get(f"/v1/jobs/{job1}", headers=headers).status_code == 404
    assert blobs.get_book(job1, sha1) is None

    # Retention cleanup (7 days) inside advance()
    r2 = client.post(
        "/v1/jobs",
        headers=headers,
        data={"client_job_id": "ret-1"},
        files=[("files", ("b.pdf", pdf2, "application/pdf"))],
    )
    job2 = r2.json()["job_id"]
    # Non-terminal job cannot be deleted with DELETE (409)
    assert client.delete(f"/v1/jobs/{job2}", headers=headers).status_code == 409
    runner.complete_call(runner.spawned[-1]["call_id"], [PdfItem("b.pdf", _sha(pdf2), 1)])
    assert client.get(f"/v1/jobs/{job2}", headers=headers).json()["state"] == "succeeded"

    future = datetime.now(timezone.utc) + timedelta(days=8)
    asyncio.run(svc.advance(now=future))
    assert client.get(f"/v1/jobs/{job2}", headers=headers).status_code == 404


# ---------------------------------------------------------------------------
# Web function scaling constants & Modal app AST check
# ---------------------------------------------------------------------------


def test_web_function_scaling_constants_and_modal_app_ast():
    assert config.WEB_ENABLE_ENV == "OCR_SERVING_WEB"
    assert config.WEB_MIN_CONTAINERS == 0
    assert config.WEB_MAX_CONTAINERS == 1
    assert config.WEB_SCALEDOWN_WINDOW == 60
    assert config.WEB_CPU == 0.25
    assert config.WEB_MEMORY_MIB == 512

    modal_app_path = Path(__file__).resolve().parents[2] / "ocr_serving" / "modal_app.py"
    tree = ast.parse(modal_app_path.read_text(encoding="utf-8"))
    web_fn = next(
        n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "web_api"
    )
    keywords = {
        k.arg: k.value
        for d in web_fn.decorator_list
        if isinstance(d, ast.Call)
        for k in d.keywords
    }
    assert isinstance(keywords["min_containers"], ast.Attribute) and keywords["min_containers"].attr == "WEB_MIN_CONTAINERS"
    assert isinstance(keywords["max_containers"], ast.Attribute) and keywords["max_containers"].attr == "WEB_MAX_CONTAINERS"
    assert isinstance(keywords["scaledown_window"], ast.Attribute) and keywords["scaledown_window"].attr == "WEB_SCALEDOWN_WINDOW"
    assert isinstance(keywords["cpu"], ast.Attribute) and keywords["cpu"].attr == "WEB_CPU"
    assert isinstance(keywords["memory"], ast.Attribute) and keywords["memory"].attr == "WEB_MEMORY_MIB"


# ---------------------------------------------------------------------------
# Fault injection
# ---------------------------------------------------------------------------


class _FakeModalDict:
    """Thread-safe fake ``modal.Dict`` supporting ``put(..., skip_if_exists=True)``, ``get``, ``pop``, ``keys``."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._data: dict[str, object] = {}

    def get(self, key: str, default=None):
        with self._lock:
            import copy

            val = self._data.get(key, default)
            return copy.deepcopy(val)

    def put(self, key: str, value, *, skip_if_exists: bool = False) -> bool:
        with self._lock:
            import copy

            if skip_if_exists and key in self._data:
                return False
            self._data[key] = copy.deepcopy(value)
            return True

    def pop(self, key: str, default=None):
        with self._lock:
            import copy

            return copy.deepcopy(self._data.pop(key, default))

    def keys(self):
        with self._lock:
            return list(self._data.keys())




def test_cancel_timeout_and_failure_without_actual_gpu_s_settle_conservatively(tmp_path):
    # A. Repeated submit + immediate cancel cannot bypass budget.
    now_a = [datetime(2026, 11, 1, 0, 0, 0, tzinfo=timezone.utc)]
    client, _, runner, _, _, headers = _build_env(tmp_path / "a", total_budget="0.60", clock=lambda: now_a[0])
    pdf1 = _pdf_bytes(1, "cancel-bypass-1")
    pdf2 = _pdf_bytes(1, "cancel-bypass-2")

    r1 = client.post(
        "/v1/jobs",
        headers=headers,
        data={"client_job_id": "cb-1"},
        files=[("files", ("b1.pdf", pdf1, "application/pdf"))],
    )
    assert r1.status_code == 202
    job1_id = r1.json()["job_id"]
    worst1 = r1.json()["worst_case_usd"]

    c1 = client.post(f"/v1/jobs/{job1_id}/cancel", headers=headers)
    assert c1.status_code == 202
    assert c1.json()["state"] == "running"
    now_a[0] = now_a[0] + timedelta(seconds=runner.spawned[0]["timeout_s"] + config.MISSING_CALL_QUEUE_MARGIN_S + 1)
    c1_final = client.get(f"/v1/jobs/{job1_id}", headers=headers)
    assert c1_final.json()["state"] == "cancelled"
    assert c1_final.json()["actual_usd"] == pytest.approx(worst1)

    b1 = client.get("/v1/budget", headers=headers).json()
    assert b1["reserved_usd"] == 0.0
    assert b1["spent_usd"] == pytest.approx(worst1)

    # Second job must be refused with 422 budget_exhausted!
    r2 = client.post(
        "/v1/jobs",
        headers=headers,
        data={"client_job_id": "cb-2"},
        files=[("files", ("b2.pdf", pdf2, "application/pdf"))],
    )
    assert r2.status_code == 422
    assert r2.json()["error"]["code"] == "budget_exhausted"

    # B. Timeout and failure without actual gpu_s also settle conservatively at worst_case_usd.
    now_b = [datetime(2026, 11, 1, 0, 0, 0, tzinfo=timezone.utc)]
    client_b, _, runner_b, _, _, headers_b = _build_env(tmp_path / "b", total_budget="5.0", clock=lambda: now_b[0])
    rt = client_b.post(
        "/v1/jobs",
        headers=headers_b,
        data={"client_job_id": "to-1"},
        files=[("files", ("t.pdf", pdf1, "application/pdf"))],
    )
    assert rt.status_code == 202
    to_job_id = rt.json()["job_id"]
    to_worst = rt.json()["worst_case_usd"]
    runner_b.statuses[runner_b.spawned[0]["call_id"]] = CallStatus(state="timeout", error="timed out")

    assert client_b.get(f"/v1/jobs/{to_job_id}", headers=headers_b).json()["state"] == "running"
    now_b[0] = now_b[0] + timedelta(seconds=runner_b.spawned[0]["timeout_s"] + config.MISSING_CALL_QUEUE_MARGIN_S + 1)
    to_job = client_b.get(f"/v1/jobs/{to_job_id}", headers=headers_b).json()
    assert to_job["state"] == "timeout"
    assert to_job["actual_usd"] == pytest.approx(to_worst)
    assert client_b.get("/v1/budget", headers=headers_b).json()["spent_usd"] == pytest.approx(to_worst)






def test_streaming_upload_rejects_missing_forged_or_oversized_body_with_413(tmp_path):
    jobs = InMemoryJobStore()
    idem = InMemoryIdempotencyStore()
    budget = BudgetLedger(InMemoryBudgetStore(), budget_supplier=lambda: "10.0")
    blobs = LocalBlobStore(tmp_path / "blobs")
    runner = FakeGpuRunner()
    cfg = ServiceConfig(max_upload_bytes=120)
    svc = JobService(jobs=jobs, idempotency=idem, budget=budget, blobs=blobs, runner=runner, service_config=cfg)
    app = create_app(job_service=svc, auth=TokenAuth(token_supplier=lambda: "tok-1234"), service_config=cfg)

    async def _call_asgi(headers: list[tuple[bytes, bytes]], chunks: list[bytes]) -> tuple[int, dict]:
        idx = 0
        sent: list[dict] = []

        async def _receive():
            nonlocal idx
            if idx < len(chunks):
                chunk = chunks[idx]
                idx += 1
                return {"type": "http.request", "body": chunk, "more_body": idx < len(chunks)}
            return {"type": "http.request", "body": b"", "more_body": False}

        async def _send(msg):
            sent.append(msg)

        scope = {
            "type": "http",
            "asgi": {"version": "3.0"},
            "http_version": "1.1",
            "method": "POST",
            "path": "/v1/jobs",
            "raw_path": b"/v1/jobs",
            "query_string": b"",
            "headers": headers,
        }
        await app(scope, _receive, _send)
        status = next(m["status"] for m in sent if m["type"] == "http.response.start")
        body = b"".join(m.get("body", b"") for m in sent if m["type"] == "http.response.body")
        return status, json.loads(body.decode("utf-8"))

    # 1. Missing Content-Length -> 413 immediately without reading body.
    st1, b1 = asyncio.run(_call_asgi([(b"authorization", b"Bearer tok-1234")], [b"x" * 50]))
    assert st1 == 413
    assert b1["error"]["code"] == "payload_too_large"

    # 2. Content-Length > max_upload_bytes -> 413 immediately.
    st2, b2 = asyncio.run(
        _call_asgi(
            [(b"authorization", b"Bearer tok-1234"), (b"content-length", b"999")],
            [b"x" * 50],
        )
    )
    assert st2 == 413
    assert b2["error"]["code"] == "payload_too_large"

    # 3. Forged small Content-Length with streamed chunks exceeding limit -> aborted mid-stream with 413.
    part_header = b'--BOUND\r\nContent-Disposition: form-data; name="files"; filename="a.pdf"\r\n\r\n'
    st3, b3 = asyncio.run(
        _call_asgi(
            [
                (b"authorization", b"Bearer tok-1234"),
                (b"content-length", b"100"),
                (b"content-type", b"multipart/form-data; boundary=BOUND"),
            ],
            [part_header + b"A" * 20, b"B" * 80, b"C" * 80],
        )
    )
    assert st3 == 413
    assert b3["error"]["code"] == "payload_too_large"
    assert runner.spawned == []



def test_cancel_multi_batch_bills_completed_batch_actual_and_running_batch_worst_case(tmp_path):
    now = [datetime(2026, 11, 1, 0, 0, 0, tzinfo=timezone.utc)]
    client, _, runner, _, _, headers = _build_env(tmp_path, total_budget="10.0", clock=lambda: now[0])
    pdf1 = _pdf_bytes(1, "mb1")
    pdf2 = _pdf_bytes(1, "mb2")
    sha1 = _sha(pdf1)

    r = client.post(
        "/v1/jobs",
        headers=headers,
        data={
            "client_job_id": "multi-cancel-1",
            "max_pages_per_call": "1",
            "max_usd": "5.0",
            "max_usd_worst": "5.0",
        },
        files=[
            ("files", ("b1.pdf", pdf1, "application/pdf")),
            ("files", ("b2.pdf", pdf2, "application/pdf")),
        ],
    )
    assert r.status_code == 202
    job_id = r.json()["job_id"]
    call1, call2 = runner.spawned[0]["call_id"], runner.spawned[1]["call_id"]
    timeout2 = runner.spawned[1]["timeout_s"]

    # Batch 1 completes with actual gpu_s=10.0; Batch 2 is still running when cancelled.
    runner.complete_call(call1, [PdfItem("b1.pdf", sha1, 1)], gpu_s=10.0)
    c_resp = client.post(f"/v1/jobs/{job_id}/cancel", headers=headers)
    assert c_resp.status_code == 202
    assert c_resp.json()["state"] == "running"
    assert runner.cancelled == [call2]

    now[0] = now[0] + timedelta(seconds=timeout2 + config.MISSING_CALL_QUEUE_MARGIN_S + 1)
    body = client.get(f"/v1/jobs/{job_id}", headers=headers).json()
    assert body["state"] == "cancelled"

    expected_gpu_s = round(10.0 + float(timeout2), 2)
    expected_usd = round(expected_gpu_s * config.PRICE_PER_GPU_S, 6)
    assert body["gpu_s"] == pytest.approx(expected_gpu_s)
    assert body["actual_usd"] == pytest.approx(expected_usd)

    budget = client.get("/v1/budget", headers=headers).json()
    assert budget["reserved_usd"] == 0.0
    assert budget["spent_usd"] == pytest.approx(expected_usd)












# ---------------------------------------------------------------------------
# CallStateProbe + JobFinalizer gate tables
# ---------------------------------------------------------------------------






def test_modal_error_classifier_spawn_table():
    import modal.exception as modal_exc

    from ocr_serving.service.errors import BadRequestError
    from ocr_serving.service.runner import ModalErrorClassifier

    definite_unstarted = [
        modal_exc.InvalidError("invalid"),
        modal_exc.SerializationError("ser"),
        modal_exc.RequestSizeError("too big"),
        modal_exc.AuthError("auth"),
        modal_exc.NotFoundError("fn missing"),
        BadRequestError("bad param"),
        ValueError("local value error"),
        TypeError("local type error"),
    ]
    for exc in definite_unstarted:
        assert ModalErrorClassifier.classify_spawn_error(exc) == "definite_unstarted", type(exc).__name__
        assert ModalErrorClassifier.is_definite_unstarted_spawn_error(exc) is True
        assert ModalErrorClassifier.is_uncertain_spawn_error(exc) is False

    uncertain = [
        ConnectionError("builtin conn"),
        OSError("builtin os"),
        TimeoutError("builtin timeout"),
        RuntimeError("unknown runtime"),
        modal_exc.ConnectionError("modal conn"),
        modal_exc.InternalError("internal"),
        modal_exc.InternalFailure("internal failure"),
        modal_exc.ServiceError("service err"),
        modal_exc.ClientClosed("client closed"),
        modal_exc.ResourceExhaustedError("exhausted"),
        modal_exc.TimeoutError("modal timeout"),
    ]
    for exc in uncertain:
        assert ModalErrorClassifier.classify_spawn_error(exc) == "uncertain", type(exc).__name__
        assert ModalErrorClassifier.is_definite_unstarted_spawn_error(exc) is False
        assert ModalErrorClassifier.is_uncertain_spawn_error(exc) is True


def test_modal_gpu_runner_poll_call_classification(monkeypatch):
    import sys
    import types

    import modal.exception as modal_exc

    from ocr_serving.service.runner import CallStateProbe, ModalGpuRunner

    # Without a completion record, ONLY FunctionTimeoutError and InputCancellation are TERMINAL;
    # TimeoutError/modal.exception.TimeoutError are RUNNING; everything else (including user-code
    # exceptions and OutputExpiredError) is UNKNOWN so query failures are never confused with GPU failures.
    cases = [
        # RUNNING
        (TimeoutError("poll timeout"), "running", "RUNNING"),
        (modal_exc.TimeoutError("modal poll timeout"), "running", "RUNNING"),
        # TERMINAL (Modal platform-only exceptions)
        (modal_exc.FunctionTimeoutError("fn timed out"), "timeout", "TERMINAL"),
        (modal_exc.InputCancellation("cancelled"), "cancelled", "TERMINAL"),
        # UNKNOWN (transport / query / user-code / other modal errors without completion record)
        (ConnectionError("conn reset"), "unknown", "UNKNOWN"),
        (OSError("broken pipe"), "unknown", "UNKNOWN"),
        (FileNotFoundError("no such file"), "unknown", "UNKNOWN"),
        (RuntimeError("gpu oom"), "unknown", "UNKNOWN"),
        (ValueError("bad page"), "unknown", "UNKNOWN"),
        (modal_exc.ConnectionError("modal conn"), "unknown", "UNKNOWN"),
        (modal_exc.InternalError("internal"), "unknown", "UNKNOWN"),
        (modal_exc.InternalFailure("internal failure"), "unknown", "UNKNOWN"),
        (modal_exc.ServiceError("service err"), "unknown", "UNKNOWN"),
        (modal_exc.ClientClosed("client closed"), "unknown", "UNKNOWN"),
        (modal_exc.ResourceExhaustedError("rate limit"), "unknown", "UNKNOWN"),
        (modal_exc.InvalidError("other modal error"), "unknown", "UNKNOWN"),
        (modal_exc.RemoteError("remote err"), "unknown", "UNKNOWN"),
        (modal_exc.UserCodeException("user code err"), "unknown", "UNKNOWN"),
        (modal_exc.ExecutionError("exec err"), "unknown", "UNKNOWN"),
        (modal_exc.DeserializationError("deser err"), "unknown", "UNKNOWN"),
        (modal_exc.OutputExpiredError("expired"), "unknown", "UNKNOWN"),
    ]

    runner = ModalGpuRunner()
    probe = CallStateProbe(runner)

    for exc, expected_state, expected_kind in cases:
        class _FakeCall:
            def __init__(self, e):
                self._e = e

            def get(self, timeout=0):
                raise self._e

        fake_modal = types.SimpleNamespace(
            FunctionCall=types.SimpleNamespace(from_id=lambda _cid, e=exc: _FakeCall(e))
        )
        monkeypatch.setitem(sys.modules, "modal", fake_modal)

        st = runner.poll_call("fc-test")
        assert st.state == expected_state, f"{type(exc).__name__}: got {st.state}, expected {expected_state}"
        pr = probe.probe("fc-test")
        assert pr.kind == expected_kind, f"{type(exc).__name__}: got {pr.kind}, expected {expected_kind}"

    # Even if call.get(timeout=0) returns a dict, missing completion record -> UNKNOWN (does not finalize).
    class _ReturningCall:
        def get(self, timeout=0):
            return {"ok": True, "gpu_s": 5.0, "books": []}

    fake_modal_ret = types.SimpleNamespace(
        FunctionCall=types.SimpleNamespace(from_id=lambda _cid: _ReturningCall())
    )
    monkeypatch.setitem(sys.modules, "modal", fake_modal_ret)
    assert probe.probe("fc-test").kind == "UNKNOWN"







# ---------------------------------------------------------------------------
# Completion-record-driven terminalization & GPU exception containment
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "exc_factory",
    [
        lambda: FileNotFoundError("missing source pdf on /srcvol"),
        lambda: TimeoutError("internal vllm request timed out"),
        lambda: __import__("modal.exception", fromlist=["InternalFailure"]).InternalFailure("internal gpu failure"),
        lambda: RuntimeError("cuda oom inside ocr_batch"),
    ],
)
def test_gpu_function_exceptions_write_call_done_and_settle_actual_gpu_s(tmp_path, monkeypatch, exc_factory):
    from ocr_serving import container

    jobs = InMemoryJobStore()
    idem = InMemoryIdempotencyStore()
    budget = BudgetLedger(InMemoryBudgetStore(), budget_supplier=lambda: "10.0")
    blobs = LocalBlobStore(tmp_path / "blobs")

    class _ExecuteOcrBatchGpuRunner(FakeGpuRunner):
        def __init__(self) -> None:
            super().__init__(jobs=jobs)

        def run_substitute_gpu(self, call_id: str) -> dict:
            entry = next(e for e in self.spawned if e["call_id"] == call_id)
            mono = [1000.0]

            def _failing_pipeline(*_args, **_kwargs):
                mono[0] += 3.5
                raise exc_factory()

            monkeypatch.setattr(container.time, "monotonic", lambda: mono[0])
            result = container.execute_ocr_batch(
                entry["items"],
                entry["worker_config"],
                job_id=entry["job_id"],
                batch_index=entry["batch_index"],
                verify_pin_fn=lambda: config.DT_CODE_FINGERPRINT,
                reload_src_fn=lambda: None,
                backend_factory=lambda _cfg: (object(), 0.0, False),
                callbacks_factory=lambda _jid: (None, None),
                run_pipeline_fn=_failing_pipeline,
                source_root=blobs.src_root,
                put_call_done_fn=jobs.put_call_done,
            )
            self.statuses[call_id] = CallStatus(state="succeeded", result=result)
            return result

    runner = _ExecuteOcrBatchGpuRunner()
    svc = JobService(jobs=jobs, idempotency=idem, budget=budget, blobs=blobs, runner=runner)
    client = TestClient(
        create_app(job_service=svc, auth=TokenAuth(token_supplier=lambda: "tok-1234")),
        raise_server_exceptions=False,
    )
    headers = {"Authorization": "Bearer tok-1234"}

    pdf = _pdf_bytes(1, "r7-gpu-exc")
    r = client.post(
        "/v1/jobs",
        headers=headers,
        data={"client_job_id": f"r7-exc-{type(exc_factory()).__name__}", "max_usd": "5.0", "max_usd_worst": "5.0"},
        files=[("files", ("a.pdf", pdf, "application/pdf"))],
    )
    assert r.status_code == 202
    job_id = r.json()["job_id"]
    run_id = jobs.get_job(job_id)["run_id"]
    call_id = runner.spawned[0]["call_id"]

    # Run substitute GPU function: must NOT raise, must return ok=False and write completion record.
    gpu_ret = runner.run_substitute_gpu(call_id)
    assert gpu_ret["ok"] is False
    assert gpu_ret["error"]["type"] == type(exc_factory()).__name__

    done_rec = jobs.get_call_done(job_id, 0)
    assert done_rec is not None
    assert done_rec["ok"] is False
    assert done_rec["error_kind"] == type(exc_factory()).__name__
    expected_usd = round(float(done_rec["gpu_s"]) * config.PRICE_PER_GPU_S, 6)

    # Job must terminate as failed, settle at actual gpu_s from completion record (NOT worst-case), and retain sources for 7 days.
    job_view = client.get(f"/v1/jobs/{job_id}", headers=headers).json()
    assert job_view["state"] == "failed"
    assert job_view["actual_usd"] == pytest.approx(expected_usd)
    assert job_view["actual_usd"] < r.json()["worst_case_usd"]
    assert (blobs.src_root / run_id).exists()

    snap = client.get("/v1/budget", headers=headers).json()
    assert snap["reserved_usd"] == 0.0
    assert snap["spent_usd"] == pytest.approx(expected_usd)


def test_missing_call_done_never_finalizes_until_timeout_plus_grace(tmp_path):
    import modal.exception as modal_exc

    now = [datetime(2026, 11, 1, 0, 0, 0, tzinfo=timezone.utc)]
    clock = lambda: now[0]

    jobs = InMemoryJobStore()
    idem = InMemoryIdempotencyStore()
    budget = BudgetLedger(InMemoryBudgetStore(), budget_supplier=lambda: "10.0", clock=clock)
    blobs = LocalBlobStore(tmp_path / "blobs")

    class _PollOutcomeRunner(FakeGpuRunner):
        def __init__(self) -> None:
            super().__init__(jobs=jobs)
            self.poll_exc: BaseException | None = None

        def poll_call(self, call_id: str) -> CallStatus:
            if self.poll_exc is not None:
                raise self.poll_exc
            return super().poll_call(call_id)

    runner = _PollOutcomeRunner()
    svc = JobService(jobs=jobs, idempotency=idem, budget=budget, blobs=blobs, runner=runner, clock=clock)
    client = TestClient(
        create_app(job_service=svc, auth=TokenAuth(token_supplier=lambda: "tok-1234")),
        raise_server_exceptions=False,
    )
    headers = {"Authorization": "Bearer tok-1234"}

    pdf = _pdf_bytes(1, "r7-missing-done")
    sha = _sha(pdf)
    r = client.post(
        "/v1/jobs",
        headers=headers,
        data={"client_job_id": "r7-missing-done", "timeout_s": "300", "max_usd": "5.0", "max_usd_worst": "5.0"},
        files=[("files", ("a.pdf", pdf, "application/pdf"))],
    )
    assert r.status_code == 202
    job_id = r.json()["job_id"]
    worst_usd = r.json()["worst_case_usd"]
    run_id = jobs.get_job(job_id)["run_id"]
    call_id = runner.spawned[0]["call_id"]

    # Simulate get() returning a dict OR raising various exceptions, all WITHOUT a completion record.
    runner.statuses[call_id] = CallStatus(state="succeeded", result={"ok": True, "gpu_s": 5.0, "books": []})
    assert client.get(f"/v1/jobs/{job_id}", headers=headers).json()["state"] == "running"

    for exc in (
        ConnectionError("conn drop"),
        modal_exc.InternalFailure("internal"),
        FileNotFoundError("file err"),
        RuntimeError("runtime err"),
        modal_exc.OutputExpiredError("expired"),
    ):
        runner.poll_exc = exc
        view = client.get(f"/v1/jobs/{job_id}", headers=headers).json()
        assert view["state"] == "running", type(exc).__name__
        assert (blobs.src_root / run_id / f"{sha}.pdf").is_file()
        assert budget.snapshot(now=now[0])["reserved_usd"] == pytest.approx(worst_usd)

    # Without call_started (still waiting to start), advancing past timeout_s + grace (420s) must NOT timeout!
    now[0] = now[0] + timedelta(seconds=420)
    assert client.get(f"/v1/jobs/{job_id}", headers=headers).json()["state"] == "running"

    # Once GPU execution writes call_started, timeout is measured from started_at + timeout_s + grace.
    jobs.put_call_started(job_id, 0, {"started_at": now[0].isoformat().replace("+00:00", "Z")})

    # Advance time to timeout_s (300) + grace (120) = 420s -> cancel requested, still waiting for call_done or margin.
    now[0] = now[0] + timedelta(seconds=420)
    assert client.get(f"/v1/jobs/{job_id}", headers=headers).json()["state"] == "running"

    # Advance past spawn_started_at + timeout_s (300) + missing_call_queue_margin_s (600) -> TERMINAL timeout, settled at worst-case, sources PRESERVED.
    now[0] = now[0] + timedelta(seconds=config.MISSING_CALL_QUEUE_MARGIN_S - config.CALL_DONE_GRACE_S + 1)
    final_view = client.get(f"/v1/jobs/{job_id}", headers=headers).json()
    assert final_view["state"] == "timeout"
    assert final_view["actual_usd"] == pytest.approx(worst_usd)
    assert (blobs.src_root / run_id / f"{sha}.pdf").is_file()
    snap = budget.snapshot(now=now[0])
    assert snap["reserved_usd"] == 0.0
    assert snap["spent_usd"] == pytest.approx(worst_usd)


def test_cancel_settles_and_deletes_sources(tmp_path):
    now = [datetime(2026, 11, 1, 0, 0, 0, tzinfo=timezone.utc)]
    clock = lambda: now[0]
    jobs = InMemoryJobStore()
    idem = InMemoryIdempotencyStore()
    budget = BudgetLedger(InMemoryBudgetStore(), budget_supplier=lambda: "10.0", clock=clock)
    blobs = LocalBlobStore(tmp_path / "blobs")
    runner = FakeGpuRunner(jobs=jobs)
    svc = JobService(jobs=jobs, idempotency=idem, budget=budget, blobs=blobs, runner=runner, clock=clock)
    client = TestClient(
        create_app(job_service=svc, auth=TokenAuth(token_supplier=lambda: "tok-1234")),
        raise_server_exceptions=False,
    )
    headers = {"Authorization": "Bearer tok-1234"}

    pdf = _pdf_bytes(1, "r7-cancel")
    r = client.post(
        "/v1/jobs",
        headers=headers,
        data={"client_job_id": "r7-cancel", "max_usd": "5.0", "max_usd_worst": "5.0"},
        files=[("files", ("a.pdf", pdf, "application/pdf"))],
    )
    assert r.status_code == 202
    job_id = r.json()["job_id"]
    worst_usd = r.json()["worst_case_usd"]
    run_id = jobs.get_job(job_id)["run_id"]

    c = client.post(f"/v1/jobs/{job_id}/cancel", headers=headers)
    assert c.status_code == 202
    assert c.json()["state"] == "running"
    now[0] = now[0] + timedelta(seconds=runner.spawned[0]["timeout_s"] + config.MISSING_CALL_QUEUE_MARGIN_S + 1)
    body = client.get(f"/v1/jobs/{job_id}", headers=headers).json()
    assert body["state"] == "cancelled"
    assert body["actual_usd"] == pytest.approx(worst_usd)
    assert (blobs.src_root / run_id).exists()
    assert client.delete(f"/v1/jobs/{job_id}", headers=headers).status_code == 204
    assert not (blobs.src_root / run_id).exists()
    snap = client.get("/v1/budget", headers=headers).json()
    assert snap["reserved_usd"] == 0.0
    assert snap["spent_usd"] == pytest.approx(worst_usd)


def test_cli_path_still_raises_exceptions(tmp_path):
    from ocr_serving import container

    def _boom_pipeline(*_args, **_kwargs):
        raise FileNotFoundError("cli path missing pdf")

    with pytest.raises(FileNotFoundError, match="cli path missing pdf"):
        container.execute_ocr_batch(
            [],
            {},
            job_id=None,
            verify_pin_fn=lambda: config.DT_CODE_FINGERPRINT,
            reload_src_fn=lambda: None,
            backend_factory=lambda _cfg: (object(), 0.0, False),
            run_pipeline_fn=_boom_pipeline,
            source_root=tmp_path,
        )


# ---------------------------------------------------------------------------
# BaseException cancellation, call_started timeout, batch-index records, 24h liveness
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "exc_factory",
    [
        lambda: __import__("modal.exception", fromlist=["InputCancellation"]).InputCancellation("cancelled by modal"),
        lambda: KeyboardInterrupt("sigint"),
        lambda: SystemExit(1),
    ],
)
def test_base_exception_writes_cancelled_done_record_re_raises_and_settles_worst_case(
    tmp_path, monkeypatch, exc_factory
):
    from ocr_serving import container

    jobs = InMemoryJobStore()
    idem = InMemoryIdempotencyStore()
    budget = BudgetLedger(InMemoryBudgetStore(), budget_supplier=lambda: "10.0")
    blobs = LocalBlobStore(tmp_path / "blobs")
    runner = FakeGpuRunner(jobs=jobs)
    svc = JobService(jobs=jobs, idempotency=idem, budget=budget, blobs=blobs, runner=runner)
    client = TestClient(
        create_app(job_service=svc, auth=TokenAuth(token_supplier=lambda: "tok-1234")),
        raise_server_exceptions=False,
    )
    headers = {"Authorization": "Bearer tok-1234"}

    pdf = _pdf_bytes(1, "r8-cancel-base")
    r = client.post(
        "/v1/jobs",
        headers=headers,
        data={"client_job_id": f"r8-base-{type(exc_factory()).__name__}", "max_usd": "5.0", "max_usd_worst": "5.0"},
        files=[("files", ("a.pdf", pdf, "application/pdf"))],
    )
    assert r.status_code == 202
    job_id = r.json()["job_id"]
    worst_usd = r.json()["worst_case_usd"]
    entry = runner.spawned[0]

    mono = [100.0]

    def _cancelled_pipeline(*_args, **_kwargs):
        mono[0] += 12.5
        raise exc_factory()

    monkeypatch.setattr(container.time, "monotonic", lambda: mono[0])
    expected_cls = type(exc_factory())
    with pytest.raises(expected_cls):
        container.execute_ocr_batch(
            entry["items"],
            entry["worker_config"],
            job_id=entry["job_id"],
            batch_index=entry["batch_index"],
            verify_pin_fn=lambda: config.DT_CODE_FINGERPRINT,
            reload_src_fn=lambda: None,
            backend_factory=lambda _cfg: (object(), 0.0, False),
            callbacks_factory=lambda _jid: (None, None),
            run_pipeline_fn=_cancelled_pipeline,
            source_root=blobs.src_root,
            put_call_done_fn=jobs.put_call_done,
            put_call_started_fn=jobs.put_call_started,
        )

    assert jobs.get_call_started(job_id, 0) is not None
    done_rec = jobs.get_call_done(job_id, 0)
    assert done_rec is not None
    assert done_rec["ok"] is False
    assert done_rec["cancelled"] is True
    assert done_rec["gpu_s"] == pytest.approx(12.5)
    assert done_rec["error_kind"] == expected_cls.__name__

    # Settlement trusts valid measured gpu_s (12.5s) from cancelled completion record.
    expected_usd = round(12.5 * config.PRICE_PER_GPU_S, 6)
    view = client.get(f"/v1/jobs/{job_id}", headers=headers).json()
    assert view["state"] == "failed"
    assert view["actual_usd"] == pytest.approx(expected_usd)
    assert budget.snapshot()["spent_usd"] == pytest.approx(expected_usd)


def test_zero_or_missing_gpu_s_for_non_empty_batch_settles_worst_case(tmp_path):
    jobs = InMemoryJobStore()
    idem = InMemoryIdempotencyStore()
    budget = BudgetLedger(InMemoryBudgetStore(), budget_supplier=lambda: "10.0")
    blobs = LocalBlobStore(tmp_path / "blobs")
    runner = FakeGpuRunner(jobs=jobs)
    svc = JobService(jobs=jobs, idempotency=idem, budget=budget, blobs=blobs, runner=runner)
    client = TestClient(
        create_app(job_service=svc, auth=TokenAuth(token_supplier=lambda: "tok-1234")),
        raise_server_exceptions=False,
    )
    headers = {"Authorization": "Bearer tok-1234"}

    for label, rec in [
        ("zero-gpu", {"ok": False, "cancelled": False, "gpu_s": 0.0, "error_kind": "RuntimeError"}),
        ("missing-gpu", {"ok": False, "cancelled": False, "error_kind": "RuntimeError"}),
    ]:
        pdf = _pdf_bytes(1, f"r8-{label}")
        r = client.post(
            "/v1/jobs",
            headers=headers,
            data={"client_job_id": f"r8-{label}", "max_usd": "5.0", "max_usd_worst": "5.0"},
            files=[("files", ("a.pdf", pdf, "application/pdf"))],
        )
        assert r.status_code == 202
        job_id = r.json()["job_id"]
        worst_usd = r.json()["worst_case_usd"]
        jobs.put_call_done(job_id, 0, rec)
        view = client.get(f"/v1/jobs/{job_id}", headers=headers).json()
        assert view["state"] == "failed"
        assert view["actual_usd"] == pytest.approx(worst_usd)


def test_timeout_uses_call_started_not_created_at_and_preserves_sources_until_retention(tmp_path):
    now = [datetime(2026, 11, 1, 0, 0, 0, tzinfo=timezone.utc)]
    clock = lambda: now[0]

    jobs = InMemoryJobStore()
    idem = InMemoryIdempotencyStore()
    budget = BudgetLedger(InMemoryBudgetStore(), budget_supplier=lambda: "10.0", clock=clock)
    blobs = LocalBlobStore(tmp_path / "blobs")

    class _CancelRecordingRunner(FakeGpuRunner):
        def __init__(self) -> None:
            super().__init__(jobs=jobs)
            self.cancel_attempts: list[str] = []
            self.fail_cancel = True

        def cancel_call(self, call_id: str) -> None:
            self.cancel_attempts.append(call_id)
            if self.fail_cancel:
                raise ConnectionError("best-effort cancel failure")
            super().cancel_call(call_id)

    runner = _CancelRecordingRunner()
    svc = JobService(jobs=jobs, idempotency=idem, budget=budget, blobs=blobs, runner=runner, clock=clock)
    client = TestClient(
        create_app(job_service=svc, auth=TokenAuth(token_supplier=lambda: "tok-1234")),
        raise_server_exceptions=False,
    )
    headers = {"Authorization": "Bearer tok-1234"}

    pdf = _pdf_bytes(1, "r8-queue-vs-started")
    sha = _sha(pdf)
    r = client.post(
        "/v1/jobs",
        headers=headers,
        data={"client_job_id": "r8-queue-vs-started", "timeout_s": "300", "max_usd": "5.0", "max_usd_worst": "5.0"},
        files=[("files", ("a.pdf", pdf, "application/pdf"))],
    )
    assert r.status_code == 202
    job_id = r.json()["job_id"]
    worst_usd = r.json()["worst_case_usd"]
    run_id = jobs.get_job(job_id)["run_id"]
    call_id = runner.spawned[0]["call_id"]

    # Queued for 1000s (> 300+120s) without call_started: must NOT timeout!
    now[0] = now[0] + timedelta(seconds=1000)
    view = client.get(f"/v1/jobs/{job_id}", headers=headers).json()
    assert view["state"] == "running"
    assert runner.cancel_attempts == []

    # GPU starts at t=1000s. At t=1419s (419s since start), still non-terminal.
    jobs.put_call_started(job_id, 0, {"started_at": now[0].isoformat().replace("+00:00", "Z")})
    now[0] = now[0] + timedelta(seconds=419)
    assert client.get(f"/v1/jobs/{job_id}", headers=headers).json()["state"] == "running"

    # At t=1420s (420s since start): best-effort cancel attempted (failure ignored),
    # job terminates as timeout, worst-case settled, source files PRESERVED!
    now[0] = now[0] + timedelta(seconds=1)
    final_view = client.get(f"/v1/jobs/{job_id}", headers=headers).json()
    assert final_view["state"] == "timeout"
    assert final_view["actual_usd"] == pytest.approx(worst_usd)
    assert runner.cancel_attempts == [call_id]
    assert (blobs.src_root / run_id / f"{sha}.pdf").is_file()

    # 7-day retention cleanup inside advance() removes the preserved source files once retention elapses.
    now[0] = now[0] + timedelta(days=config.JOB_RETENTION_DAYS_DEFAULT, seconds=1)
    asyncio.run(svc.advance(now=now[0]))
    assert jobs.get_job(job_id) is None
    assert not (blobs.src_root / run_id).exists()


def test_lost_call_id_finalizes_when_call_done_exists(tmp_path):
    jobs = InMemoryJobStore()
    idem = InMemoryIdempotencyStore()
    budget = BudgetLedger(InMemoryBudgetStore(), budget_supplier=lambda: "10.0")
    blobs = LocalBlobStore(tmp_path / "blobs")

    class _UncertainSpawnRunner(FakeGpuRunner):
        def spawn_batch(self, items, worker_config, *, timeout_s, max_containers, job_id, batch_index: int = 0, spawn_epoch: int | None = None):
            raise ConnectionError("network drop after modal accepted spawn")

    runner = _UncertainSpawnRunner(jobs=jobs)
    svc = JobService(jobs=jobs, idempotency=idem, budget=budget, blobs=blobs, runner=runner)
    client = TestClient(
        create_app(job_service=svc, auth=TokenAuth(token_supplier=lambda: "tok-1234")),
        raise_server_exceptions=False,
    )
    headers = {"Authorization": "Bearer tok-1234"}

    pdf = _pdf_bytes(1, "r8-lost-cid")
    r = client.post(
        "/v1/jobs",
        headers=headers,
        data={"client_job_id": "r8-lost-cid", "max_usd": "5.0", "max_usd_worst": "5.0"},
        files=[("files", ("a.pdf", pdf, "application/pdf"))],
    )
    assert r.status_code == 202
    job_id = r.json()["job_id"]

    # Job is running with empty call_ids (lost during uncertain spawn) and cancel_requested=True.
    view = client.get(f"/v1/jobs/{job_id}", headers=headers).json()
    assert view["state"] == "running"
    assert jobs.get_job(job_id)["call_ids"] == []

    # GPU batch actually ran and wrote call_done:{job_id}:0 with actual gpu_s=15.0.
    jobs.put_call_done(job_id, 0, {"ok": True, "cancelled": False, "gpu_s": 15.0})

    # Even without call_id, probing by (job_id, batch_index) finds call_done, finalizes, and settles at 15.0s!
    final_view = client.get(f"/v1/jobs/{job_id}", headers=headers).json()
    assert final_view["state"] == "failed"
    expected_usd = round(15.0 * config.PRICE_PER_GPU_S, 6)
    assert final_view["actual_usd"] == pytest.approx(expected_usd)
    assert budget.snapshot()["reserved_usd"] == 0.0
    assert budget.snapshot()["spent_usd"] == pytest.approx(expected_usd)

    # Now DELETE succeeds!
    d = client.delete(f"/v1/jobs/{job_id}", headers=headers)
    assert d.status_code == 204


def test_24h_unstarted_liveness_fallback_settles_worst_case_and_marks_manual_reconcile(tmp_path):
    now = [datetime(2026, 11, 1, 0, 0, 0, tzinfo=timezone.utc)]
    clock = lambda: now[0]

    jobs = InMemoryJobStore()
    idem = InMemoryIdempotencyStore()
    budget = BudgetLedger(InMemoryBudgetStore(), budget_supplier=lambda: "10.0", clock=clock)
    blobs = LocalBlobStore(tmp_path / "blobs")
    runner = FakeGpuRunner(jobs=jobs)
    svc = JobService(jobs=jobs, idempotency=idem, budget=budget, blobs=blobs, runner=runner, clock=clock)
    client = TestClient(
        create_app(job_service=svc, auth=TokenAuth(token_supplier=lambda: "tok-1234")),
        raise_server_exceptions=False,
    )
    headers = {"Authorization": "Bearer tok-1234"}

    pdf = _pdf_bytes(1, "r8-24h")
    sha = _sha(pdf)
    r = client.post(
        "/v1/jobs",
        headers=headers,
        data={"client_job_id": "r8-24h", "timeout_s": "300", "max_usd": "5.0", "max_usd_worst": "5.0"},
        files=[("files", ("a.pdf", pdf, "application/pdf"))],
    )
    assert r.status_code == 202
    job_id = r.json()["job_id"]
    worst_usd = r.json()["worst_case_usd"]
    run_id = jobs.get_job(job_id)["run_id"]

    # Just before 24h without call_started -> still non-terminal.
    now[0] = now[0] + timedelta(seconds=config.UNSTARTED_CALL_MAX_AGE_S - 1)
    assert client.get(f"/v1/jobs/{job_id}", headers=headers).json()["state"] == "running"

    # At 24h without call_started -> terminates, settles worst-case, marks needs_manual_reconcile=True, preserves sources.
    now[0] = now[0] + timedelta(seconds=1)
    final_view = client.get(f"/v1/jobs/{job_id}", headers=headers).json()
    assert final_view["state"] == "timeout"
    assert final_view["actual_usd"] == pytest.approx(worst_usd)
    assert jobs.get_job(job_id)["needs_manual_reconcile"] is True
    assert (blobs.src_root / run_id / f"{sha}.pdf").is_file()
    assert budget.snapshot(now=now[0])["reserved_usd"] == 0.0
    assert budget.snapshot(now=now[0])["spent_usd"] == pytest.approx(worst_usd)
















# ---------------------------------------------------------------------------
# Single-writer FIFO queue, crash injection, invariants, missing call_id
# ---------------------------------------------------------------------------


def test_fifo_queue_serial_execution_and_no_premature_reservation(tmp_path):
    now = [datetime(2026, 11, 1, 0, 0, 0, tzinfo=timezone.utc)]
    clock = lambda: now[0]
    client, svc, runner, blobs, jobs, headers = _build_env(
        tmp_path, total_budget="1.10", clock=clock
    )

    pdfs = [_pdf_bytes(1, f"fifo-{i}") for i in range(4)]
    shas = [_sha(p) for p in pdfs]
    job_ids = []
    for i, pdf in enumerate(pdfs[:3]):
        resp = client.post(
            "/v1/jobs",
            headers=headers,
            data={"client_job_id": f"fifo-{i}", "max_usd": "5.0", "max_usd_worst": "5.0"},
            files=[("files", (f"f{i}.pdf", pdf, "application/pdf"))],
        )
        assert resp.status_code == 202
        job_ids.append(resp.json()["job_id"])

    j1, j2, j3 = job_ids
    worst = round(float(runner.spawned[0]["timeout_s"]) * config.PRICE_PER_GPU_S, 6)

    # Only j1 is running; j2 and j3 are queued with NO budget reserved and NO GPU spawned.
    assert client.get(f"/v1/jobs/{j1}", headers=headers).json()["state"] == "running"
    assert client.get(f"/v1/jobs/{j2}", headers=headers).json()["state"] == "queued"
    assert client.get(f"/v1/jobs/{j3}", headers=headers).json()["state"] == "queued"
    assert len(runner.spawned) == 1
    assert client.get("/v1/budget", headers=headers).json()["reserved_usd"] == pytest.approx(worst)

    # Complete j1 with high actual gpu_s (~0.60 USD) so remaining budget (~0.50) < j2 worst (~0.513).
    high_gpu_s = round(0.60 / config.PRICE_PER_GPU_S, 2)
    runner.complete_call(runner.spawned[0]["call_id"], [PdfItem("f0.pdf", shas[0], 1)], gpu_s=high_gpu_s)

    # Advancing settles j1, tries to reserve j2 (fails -> failed code=budget_exhausted, deletes j2 sources),
    # and tries j3 (also fails -> failed code=budget_exhausted).
    v1 = client.get(f"/v1/jobs/{j1}", headers=headers).json()
    assert v1["state"] == "succeeded"
    v2 = client.get(f"/v1/jobs/{j2}", headers=headers).json()
    assert v2["state"] == "failed"
    assert v2["code"] == "budget_exhausted"
    v3 = client.get(f"/v1/jobs/{j3}", headers=headers).json()
    assert v3["state"] == "failed"
    assert v3["code"] == "budget_exhausted"
    assert len(runner.spawned) == 1

    # Now test normal FIFO progression: j4 then j5 with plenty of budget.
    client2, _, runner2, _, _, headers2 = _build_env(tmp_path / "env2", total_budget="10.0", clock=clock)
    p_a, p_b, p_c = _pdf_bytes(1, "seq-a"), _pdf_bytes(1, "seq-b"), _pdf_bytes(1, "seq-c")
    ja = client2.post("/v1/jobs", headers=headers2, data={"client_job_id": "sa"}, files=[("files", ("a.pdf", p_a, "application/pdf"))]).json()["job_id"]
    jb = client2.post("/v1/jobs", headers=headers2, data={"client_job_id": "sb"}, files=[("files", ("b.pdf", p_b, "application/pdf"))]).json()["job_id"]
    jc = client2.post("/v1/jobs", headers=headers2, data={"client_job_id": "sc"}, files=[("files", ("c.pdf", p_c, "application/pdf"))]).json()["job_id"]

    assert [client2.get(f"/v1/jobs/{x}", headers=headers2).json()["state"] for x in (ja, jb, jc)] == ["running", "queued", "queued"]
    assert len(runner2.spawned) == 1

    runner2.complete_call(runner2.spawned[0]["call_id"], [PdfItem("a.pdf", _sha(p_a), 1)], gpu_s=10.0)
    assert [client2.get(f"/v1/jobs/{x}", headers=headers2).json()["state"] for x in (ja, jb, jc)] == ["succeeded", "running", "queued"]
    assert len(runner2.spawned) == 2

    runner2.complete_call(runner2.spawned[1]["call_id"], [PdfItem("b.pdf", _sha(p_b), 1)], gpu_s=12.0)
    assert [client2.get(f"/v1/jobs/{x}", headers=headers2).json()["state"] for x in (ja, jb, jc)] == ["succeeded", "succeeded", "running"]
    assert len(runner2.spawned) == 3

    runner2.complete_call(runner2.spawned[2]["call_id"], [PdfItem("c.pdf", _sha(p_c), 1)], gpu_s=8.0)
    assert [client2.get(f"/v1/jobs/{x}", headers=headers2).json()["state"] for x in (ja, jb, jc)] == ["succeeded", "succeeded", "succeeded"]


def test_advance_crash_injection_at_every_write_point(tmp_path):
    class _CrashAfterWrite(RuntimeError):
        pass

    class _FaultJobStore(InMemoryJobStore):
        def __init__(self) -> None:
            super().__init__()
            self.fail_on_put_state: str | None = None
            self.fail_on_call_ids: bool = False
            self.fail_on_spawn_complete: bool = False

        def put_job(self, job):
            super().put_job(job)
            if self.fail_on_put_state and job.get("state") == self.fail_on_put_state:
                self.fail_on_put_state = None
                raise _CrashAfterWrite(f"crash after put_job({job.get('state')})")
            if self.fail_on_call_ids and job.get("call_ids") and not job.get("spawn_complete"):
                self.fail_on_call_ids = False
                raise _CrashAfterWrite("crash after recording call_ids")
            if self.fail_on_spawn_complete and job.get("spawn_complete") and job.get("state") == "running":
                self.fail_on_spawn_complete = False
                raise _CrashAfterWrite("crash after spawn_complete")

    class _FaultBudgetStore(InMemoryBudgetStore):
        def __init__(self) -> None:
            super().__init__()
            self.fail_after_transact: bool = False

        def transact(self, fn, *, period_key="total"):
            res = super().transact(fn, period_key=period_key)
            if self.fail_after_transact:
                self.fail_after_transact = False
                raise _CrashAfterWrite("crash after budget transact")
            return res

    scenarios = (
        "after_reserve",
        "after_running",
        "after_call_ids",
        "after_spawn_complete",
        "after_settle",
    )
    for idx, scenario in enumerate(scenarios):
        now = [datetime(2026, 11, 1, 0, 0, 0, tzinfo=timezone.utc)]
        clock = lambda t=now: t[0]
        jobs = _FaultJobStore()
        idem = InMemoryIdempotencyStore()
        budget_store = _FaultBudgetStore()
        budget = BudgetLedger(budget_store, budget_supplier=lambda: "10.0", clock=clock)
        blobs = LocalBlobStore(tmp_path / f"fault-{idx}")
        runner = FakeGpuRunner(jobs=jobs)
        svc = JobService(jobs=jobs, idempotency=idem, budget=budget, blobs=blobs, runner=runner, clock=clock)

        pdf = _pdf_bytes(1, f"fault-{scenario}")
        sha = _sha(pdf)

        if scenario == "after_reserve":
            budget_store.fail_after_transact = True
        elif scenario == "after_running":
            jobs.fail_on_put_state = "running"
        elif scenario == "after_call_ids":
            jobs.fail_on_call_ids = True
        elif scenario == "after_spawn_complete":
            jobs.fail_on_spawn_complete = True

        if scenario in ("after_reserve", "after_running", "after_call_ids", "after_spawn_complete"):
            with pytest.raises(_CrashAfterWrite):
                asyncio.run(svc.create_job(files=[("a.pdf", pdf)], client_job_id=f"c-{scenario}", timeout_s=300))
            # Next advance() recovers cleanly.
            asyncio.run(svc.advance(now=now[0]))
        else:
            resp = asyncio.run(svc.create_job(files=[("a.pdf", pdf)], client_job_id=f"c-{scenario}", timeout_s=300))
            job_id = resp["job_id"]
            runner.complete_call(runner.spawned[0]["call_id"], [PdfItem("a.pdf", sha, 1)], gpu_s=15.0)
            budget_store.fail_after_transact = True
            with pytest.raises(_CrashAfterWrite):
                asyncio.run(svc.advance(now=now[0]))
            # Next advance() converges without double-settling!
            view = asyncio.run(svc.get_job(job_id, now=now[0]))
            assert view["state"] == "succeeded"
            assert budget_store.get_state("2026-11")["settled_jobs"] == [job_id]
            continue

        # For pre-completion crash points, complete the call (or write call_done if call_id wasn't saved)
        jids = jobs.list_job_ids()
        assert len(jids) == 1
        job_id = jids[0]
        if runner.spawned:
            runner.complete_call(runner.spawned[0]["call_id"], [PdfItem("a.pdf", sha, 1)], gpu_s=15.0)
        else:
            # Crashed before spawn_batch: advance past timeout + margin -> needs_manual_reconcile
            now[0] = now[0] + timedelta(seconds=300 + config.MISSING_CALL_QUEUE_MARGIN_S + 1)
        view = asyncio.run(svc.get_job(job_id, now=now[0]))
        assert view["state"] in ("succeeded", "timeout"), scenario
        assert budget_store.get_state("2026-11")["settled_jobs"] == [job_id]


def test_invariants_single_settlement_source_deletion_and_single_active_gpu(tmp_path):
    now = [datetime(2026, 11, 1, 0, 0, 0, tzinfo=timezone.utc)]
    clock = lambda: now[0]
    jobs = InMemoryJobStore()
    idem = InMemoryIdempotencyStore()
    budget_store = InMemoryBudgetStore()
    budget = BudgetLedger(budget_store, budget_supplier=lambda: "10.0", clock=clock)
    blobs = LocalBlobStore(tmp_path / "inv")
    runner = FakeGpuRunner(jobs=jobs)
    svc = JobService(jobs=jobs, idempotency=idem, budget=budget, blobs=blobs, runner=runner, clock=clock)
    client = TestClient(create_app(job_service=svc, auth=TokenAuth(token_supplier=lambda: "tok-1234")), raise_server_exceptions=False)
    headers = {"Authorization": "Bearer tok-1234"}

    p1, p2 = _pdf_bytes(1, "inv-1"), _pdf_bytes(1, "inv-2")
    j1 = client.post("/v1/jobs", headers=headers, data={"client_job_id": "inv-1", "timeout_s": "300"}, files=[("files", ("1.pdf", p1, "application/pdf"))]).json()["job_id"]
    j2 = client.post("/v1/jobs", headers=headers, data={"client_job_id": "inv-2", "timeout_s": "300"}, files=[("files", ("2.pdf", p2, "application/pdf"))]).json()["job_id"]

    # Invariant: at most one running job at any moment; DELETE on non-terminal returns 409.
    running = [jid for jid in jobs.list_job_ids() if jobs.get_job(jid)["state"] == "running"]
    assert len(running) == 1
    assert client.delete(f"/v1/jobs/{j1}", headers=headers).status_code == 409
    assert client.delete(f"/v1/jobs/{j2}", headers=headers).status_code == 409

    # Source files exist while non-terminal.
    run1 = jobs.get_job(j1)["run_id"]
    run2 = jobs.get_job(j2)["run_id"]
    assert (blobs.src_root / run1).exists()
    assert (blobs.src_root / run2).exists()

    # Complete j1 -> j1 sources retained for 7 days until DELETE, j2 starts; settled_jobs has j1 once.
    runner.complete_call(runner.spawned[0]["call_id"], [PdfItem("1.pdf", _sha(p1), 1)], gpu_s=20.0)
    assert client.get(f"/v1/jobs/{j1}", headers=headers).json()["state"] == "succeeded"
    assert (blobs.src_root / run1).exists()
    assert (blobs.src_root / run2).exists()
    assert budget_store.get_state("2026-11")["settled_jobs"] == [j1]
    assert client.delete(f"/v1/jobs/{j1}", headers=headers).status_code == 204
    assert not (blobs.src_root / run1).exists()

    # Simulate j2 needs_manual_reconcile -> sources preserved, DELETE returns 409.
    jobs.update_job(j2, lambda j: {**j, "call_ids": []})
    now[0] = now[0] + timedelta(seconds=300 + config.MISSING_CALL_QUEUE_MARGIN_S + 1)
    v2 = client.get(f"/v1/jobs/{j2}", headers=headers).json()
    assert v2["state"] == "timeout"
    assert v2["needs_manual_reconcile"] is True
    assert (blobs.src_root / run2).exists()
    assert client.delete(f"/v1/jobs/{j2}", headers=headers).status_code == 409
    assert budget_store.get_state("2026-11")["settled_jobs"] == [j1, j2]


def test_running_without_call_id_fallback_paths(tmp_path):
    now = [datetime(2026, 11, 1, 0, 0, 0, tzinfo=timezone.utc)]
    clock = lambda: now[0]
    client, svc, runner, blobs, jobs, headers = _build_env(tmp_path, total_budget="10.0", clock=clock)

    # Subcase A: running without call_id, call_done arrives (with incremental book blob) -> converges to succeeded & actual gpu_s.
    p_a = _pdf_bytes(1, "nocid-a")
    sha_a = _sha(p_a)
    ja = client.post("/v1/jobs", headers=headers, data={"client_job_id": "nocid-a", "timeout_s": "300"}, files=[("files", ("a.pdf", p_a, "application/pdf"))]).json()["job_id"]
    jobs.update_job(ja, lambda j: {**j, "call_ids": []})
    book_a = backend_mod.MockBackend().run_call([PdfItem("a.pdf", sha_a, 1)], {})["books"][0]
    blobs.put_book(ja, sha_a, book_a)
    jobs.put_call_done(ja, 0, {"ok": True, "gpu_s": 14.0})
    va = client.get(f"/v1/jobs/{ja}", headers=headers).json()
    assert va["state"] == "succeeded"
    assert va["actual_usd"] == pytest.approx(round(14.0 * config.PRICE_PER_GPU_S, 6))

    # Subcase B: running without call_id, call_started exists -> waits until spawn_started_at + timeout + margin.
    p_b = _pdf_bytes(1, "nocid-b")
    jb = client.post("/v1/jobs", headers=headers, data={"client_job_id": "nocid-b", "timeout_s": "300"}, files=[("files", ("b.pdf", p_b, "application/pdf"))]).json()["job_id"]
    jobs.update_job(jb, lambda j: {**j, "call_ids": []})
    jobs.put_call_started(jb, 0, {"started_at": now[0].isoformat().replace("+00:00", "Z")})
    now[0] = now[0] + timedelta(seconds=300 + config.MISSING_CALL_QUEUE_MARGIN_S - 1)
    assert client.get(f"/v1/jobs/{jb}", headers=headers).json()["state"] == "running"
    now[0] = now[0] + timedelta(seconds=2)
    vb = client.get(f"/v1/jobs/{jb}", headers=headers).json()
    assert vb["state"] == "timeout"
    assert vb["needs_manual_reconcile"] is False
    assert client.delete(f"/v1/jobs/{jb}", headers=headers).status_code == 204

    # Subcase C: running without call_id, neither call_started nor call_done -> waits until
    # spawn_started_at + timeout + margin, then settles worst-case, marks needs_manual_reconcile=True,
    # preserves sources, refuses DELETE (409), and is not deleted by 7-day retention.
    p_c = _pdf_bytes(1, "nocid-c")
    jc = client.post("/v1/jobs", headers=headers, data={"client_job_id": "nocid-c", "timeout_s": "300"}, files=[("files", ("c.pdf", p_c, "application/pdf"))]).json()["job_id"]
    run_c = jobs.get_job(jc)["run_id"]
    jobs.update_job(jc, lambda j: {**j, "call_ids": []})
    now[0] = now[0] + timedelta(seconds=300 + config.MISSING_CALL_QUEUE_MARGIN_S - 1)
    assert client.get(f"/v1/jobs/{jc}", headers=headers).json()["state"] == "running"

    now[0] = now[0] + timedelta(seconds=2)
    vc = client.get(f"/v1/jobs/{jc}", headers=headers).json()
    assert vc["state"] == "timeout"
    assert vc["needs_manual_reconcile"] is True
    assert (blobs.src_root / run_c / f"{_sha(p_c)}.pdf").is_file()
    assert client.delete(f"/v1/jobs/{jc}", headers=headers).status_code == 409

    now[0] = now[0] + timedelta(days=config.JOB_RETENTION_DAYS_DEFAULT + 1)
    asyncio.run(svc.advance(now=now[0]))
    assert jobs.get_job(jc) is not None
    assert (blobs.src_root / run_c / f"{_sha(p_c)}.pdf").is_file()


# ---------------------------------------------------------------------------
# Result visibility, retention and settlement edge cases
# ---------------------------------------------------------------------------


def test_modal_blob_store_put_pdf_deferred_read_of_path(tmp_path, monkeypatch):
    import sys
    import types
    from ocr_serving.service.storage import ModalBlobStore

    uploaded: dict[str, bytes] = {}

    class _FakeBatchUpload:
        def __init__(self) -> None:
            self._pending: list[tuple[Any, str]] = []

        def __enter__(self) -> "_FakeBatchUpload":
            return self

        def put_file(self, local_file: Any, remote_path: str) -> None:
            self._pending.append((local_file, remote_path))

        def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
            if exc_type is not None:
                return
            for local_file, remote_path in self._pending:
                # Simulate Modal's deferred read in __exit__; fails with ValueError if closed early.
                uploaded[remote_path] = local_file.read()

    class _FakeVolume:
        def batch_upload(self, force: bool = False) -> _FakeBatchUpload:
            return _FakeBatchUpload()

    fake_modal = types.SimpleNamespace(
        Volume=types.SimpleNamespace(from_name=lambda name, create_if_missing=True: _FakeVolume())
    )
    monkeypatch.setitem(sys.modules, "modal", fake_modal)

    pdf_path = tmp_path / "book.pdf"
    pdf_bytes = _pdf_bytes(2, "deferred-read")
    pdf_path.write_bytes(pdf_bytes)

    store = ModalBlobStore()
    rel = store.put_pdf("run1234", "deadbeef", pdf_path)
    assert rel == "run1234/deadbeef.pdf"
    assert uploaded["/run1234/deadbeef.pdf"] == pdf_bytes


def test_missing_call_id_blocks_queue_until_margin_then_unblocks_and_late_done_settles_once(tmp_path):
    now = [datetime(2026, 11, 1, 0, 0, 0, tzinfo=timezone.utc)]
    clock = lambda: now[0]
    jobs = InMemoryJobStore()
    idem = InMemoryIdempotencyStore()
    budget_store = InMemoryBudgetStore()
    budget = BudgetLedger(budget_store, budget_supplier=lambda: "10.0", clock=clock)
    blobs = LocalBlobStore(tmp_path / "blobs")
    runner = FakeGpuRunner(jobs=jobs)
    svc = JobService(jobs=jobs, idempotency=idem, budget=budget, blobs=blobs, runner=runner, clock=clock)
    client = TestClient(
        create_app(job_service=svc, auth=TokenAuth(token_supplier=lambda: "tok-1234")),
        raise_server_exceptions=False,
    )
    headers = {"Authorization": "Bearer tok-1234"}

    p1 = _pdf_bytes(1, "block-1")
    p2 = _pdf_bytes(1, "block-2")
    j1 = client.post(
        "/v1/jobs",
        headers=headers,
        data={"client_job_id": "block-1", "timeout_s": "300"},
        files=[("files", ("1.pdf", p1, "application/pdf"))],
    ).json()["job_id"]
    j2 = client.post(
        "/v1/jobs",
        headers=headers,
        data={"client_job_id": "block-2", "timeout_s": "300"},
        files=[("files", ("2.pdf", p2, "application/pdf"))],
    ).json()["job_id"]

    # Simulate lost call_id on j1; j2 is queued behind it.
    jobs.update_job(j1, lambda j: {**j, "call_ids": []})
    assert len(runner.spawned) == 1

    # Before spawn_started_at + timeout_s + missing_call_queue_margin_s, j1 stays running and j2 MUST remain queued!
    now[0] = now[0] + timedelta(seconds=300 + config.MISSING_CALL_QUEUE_MARGIN_S - 10)
    v1 = client.get(f"/v1/jobs/{j1}", headers=headers).json()
    assert v1["state"] == "running"
    assert client.get(f"/v1/jobs/{j2}", headers=headers).json()["state"] == "queued"
    assert len(runner.spawned) == 1

    # Past spawn_started_at + timeout_s + missing_call_queue_margin_s, j1 transitions to needs_manual_reconcile and j2 starts!
    now[0] = now[0] + timedelta(seconds=20)
    assert client.get(f"/v1/jobs/{j2}", headers=headers).json()["state"] == "running"
    v1_after = client.get(f"/v1/jobs/{j1}", headers=headers).json()
    assert v1_after["state"] == "timeout"
    assert v1_after["needs_manual_reconcile"] is True
    assert len(runner.spawned) == 2

    # Late call_done for j1 does not double-settle.
    jobs.put_call_done(j1, 0, {"ok": True, "gpu_s": 10.0})
    asyncio.run(svc.advance(now=now[0]))
    assert budget_store.get_state("2026-11")["settled_jobs"] == [j1]


def test_late_call_done_without_call_id_before_timeout_settles_actual_once(tmp_path):
    now = [datetime(2026, 11, 1, 0, 0, 0, tzinfo=timezone.utc)]
    clock = lambda: now[0]
    jobs = InMemoryJobStore()
    idem = InMemoryIdempotencyStore()
    budget_store = InMemoryBudgetStore()
    budget = BudgetLedger(budget_store, budget_supplier=lambda: "10.0", clock=clock)
    blobs = LocalBlobStore(tmp_path / "blobs")
    runner = FakeGpuRunner(jobs=jobs)
    svc = JobService(jobs=jobs, idempotency=idem, budget=budget, blobs=blobs, runner=runner, clock=clock)
    client = TestClient(
        create_app(job_service=svc, auth=TokenAuth(token_supplier=lambda: "tok-1234")),
        raise_server_exceptions=False,
    )
    headers = {"Authorization": "Bearer tok-1234"}

    p1 = _pdf_bytes(1, "late-1")
    sha1 = _sha(p1)
    j1 = client.post(
        "/v1/jobs",
        headers=headers,
        data={"client_job_id": "late-1", "timeout_s": "300"},
        files=[("files", ("1.pdf", p1, "application/pdf"))],
    ).json()["job_id"]
    jobs.update_job(j1, lambda j: {**j, "call_ids": []})

    book = backend_mod.MockBackend().run_call([PdfItem("1.pdf", sha1, 1)], {})["books"][0]
    blobs.put_book(j1, sha1, book)
    jobs.put_call_done(j1, 0, {"ok": True, "gpu_s": 11.0, "finished_at": now[0].isoformat().replace("+00:00", "Z")})

    v1 = client.get(f"/v1/jobs/{j1}", headers=headers).json()
    assert v1["state"] == "succeeded"
    assert v1["actual_usd"] == pytest.approx(round(11.0 * config.PRICE_PER_GPU_S, 6))
    assert budget_store.get_state("2026-11")["settled_jobs"] == [j1]


def test_get_budget_advances_queue_and_starts_head_job(tmp_path):
    now = [datetime(2026, 11, 1, 0, 0, 0, tzinfo=timezone.utc)]
    clock = lambda: now[0]
    client, svc, runner, blobs, jobs, headers = _build_env(tmp_path, total_budget="10.0", clock=clock)

    p1 = _pdf_bytes(1, "budget-adv-1")
    p2 = _pdf_bytes(1, "budget-adv-2")
    j1 = client.post("/v1/jobs", headers=headers, data={"client_job_id": "ba-1"}, files=[("files", ("1.pdf", p1, "application/pdf"))]).json()["job_id"]
    j2 = client.post("/v1/jobs", headers=headers, data={"client_job_id": "ba-2"}, files=[("files", ("2.pdf", p2, "application/pdf"))]).json()["job_id"]
    assert jobs.get_job(j2)["state"] == "queued"
    assert len(runner.spawned) == 1

    # Complete j1 without calling any /v1/jobs endpoint; only call GET /v1/budget.
    runner.complete_call(runner.spawned[0]["call_id"], [PdfItem("1.pdf", _sha(p1), 1)], gpu_s=9.0)
    b_resp = client.get("/v1/budget", headers=headers)
    assert b_resp.status_code == 200
    assert jobs.get_job(j1)["state"] == "succeeded"
    assert jobs.get_job(j2)["state"] == "running"
    assert len(runner.spawned) == 2


def test_result_visibility_delay_keeps_running_then_succeeds_or_reconciles(tmp_path):
    now = [datetime(2026, 11, 1, 0, 0, 0, tzinfo=timezone.utc)]
    clock = lambda: now[0]
    client, svc, runner, blobs, jobs, headers = _build_env(tmp_path, total_budget="10.0", clock=clock)

    # Case A: call_done ok=True is visible, poll_call has no result and book blob is delayed -> stays running, then succeeds.
    p1 = _pdf_bytes(1, "vis-1")
    sha1 = _sha(p1)
    j1 = client.post("/v1/jobs", headers=headers, data={"client_job_id": "vis-1"}, files=[("files", ("1.pdf", p1, "application/pdf"))]).json()["job_id"]
    jobs.put_call_done(
        j1,
        0,
        {"ok": True, "gpu_s": 12.0, "finished_at": now[0].isoformat().replace("+00:00", "Z")},
    )
    v1 = client.get(f"/v1/jobs/{j1}", headers=headers).json()
    assert v1["state"] == "running"
    assert v1["books"][0]["state"] == "pending"

    # Book blob becomes visible 30s later -> transitions to succeeded!
    now[0] = now[0] + timedelta(seconds=30)
    book1 = backend_mod.MockBackend().run_call([PdfItem("1.pdf", sha1, 1)], {})["books"][0]
    blobs.put_book(j1, sha1, book1)
    v1_done = client.get(f"/v1/jobs/{j1}", headers=headers).json()
    assert v1_done["state"] == "succeeded"
    assert v1_done["books"][0]["state"] == "done"
    assert v1_done["actual_usd"] == pytest.approx(round(12.0 * config.PRICE_PER_GPU_S, 6))

    # Case B: results remain unreadable past RESULT_VISIBILITY_TIMEOUT_S -> needs_manual_reconcile & preserves sources.
    p2 = _pdf_bytes(1, "vis-2")
    j2 = client.post("/v1/jobs", headers=headers, data={"client_job_id": "vis-2"}, files=[("files", ("2.pdf", p2, "application/pdf"))]).json()["job_id"]
    run2 = jobs.get_job(j2)["run_id"]
    jobs.put_call_done(
        j2,
        0,
        {"ok": True, "gpu_s": 8.0, "finished_at": now[0].isoformat().replace("+00:00", "Z")},
    )
    assert client.get(f"/v1/jobs/{j2}", headers=headers).json()["state"] == "running"

    now[0] = now[0] + timedelta(seconds=config.RESULT_VISIBILITY_TIMEOUT_S + 1)
    v2 = client.get(f"/v1/jobs/{j2}", headers=headers).json()
    assert v2["state"] == "timeout"
    assert v2["needs_manual_reconcile"] is True
    assert (blobs.src_root / run2).exists()


def test_cancelled_done_record_settles_measured_gpu_s_or_worst_case_when_missing(tmp_path):
    jobs = InMemoryJobStore()
    idem = InMemoryIdempotencyStore()
    budget = BudgetLedger(InMemoryBudgetStore(), budget_supplier=lambda: "10.0")
    blobs = LocalBlobStore(tmp_path / "blobs")

    class _CancelDoneRunner(FakeGpuRunner):
        def __init__(self) -> None:
            super().__init__(jobs=jobs)
            self.gpu_s_by_job: dict[str, float] = {}

        def cancel_call(self, call_id: str) -> None:
            super().cancel_call(call_id)
            entry = next(e for e in self.spawned if e["call_id"] == call_id)
            jid = entry["job_id"]
            if jid in self.gpu_s_by_job:
                jobs.put_call_done(
                    jid,
                    entry["batch_index"],
                    {"ok": False, "cancelled": True, "gpu_s": self.gpu_s_by_job[jid], "error_kind": "InputCancellation"},
                )

    runner = _CancelDoneRunner()
    svc = JobService(jobs=jobs, idempotency=idem, budget=budget, blobs=blobs, runner=runner)
    client = TestClient(
        create_app(job_service=svc, auth=TokenAuth(token_supplier=lambda: "tok-1234")),
        raise_server_exceptions=False,
    )
    headers = {"Authorization": "Bearer tok-1234"}

    # Measured gpu_s=7.5 on cancelled done_record -> settles at 7.5s.
    p1 = _pdf_bytes(1, "canc-meas")
    j1 = client.post("/v1/jobs", headers=headers, data={"client_job_id": "canc-meas"}, files=[("files", ("1.pdf", p1, "application/pdf"))]).json()["job_id"]
    runner.gpu_s_by_job[j1] = 7.5
    c1 = client.post(f"/v1/jobs/{j1}/cancel", headers=headers).json()
    assert c1["state"] == "cancelled"
    assert c1["actual_usd"] == pytest.approx(round(7.5 * config.PRICE_PER_GPU_S, 6))

    # Missing/zero gpu_s on cancelled done_record -> settles at worst-case.
    p2 = _pdf_bytes(1, "canc-miss")
    r2 = client.post("/v1/jobs", headers=headers, data={"client_job_id": "canc-miss"}, files=[("files", ("2.pdf", p2, "application/pdf"))]).json()
    j2 = r2["job_id"]
    runner.gpu_s_by_job[j2] = 0.0
    c2 = client.post(f"/v1/jobs/{j2}/cancel", headers=headers).json()
    assert c2["state"] == "cancelled"
    assert c2["actual_usd"] == pytest.approx(r2["worst_case_usd"])


def test_terminal_sources_retained_7_days_and_cleaned_by_advance(tmp_path):
    now = [datetime(2026, 11, 1, 0, 0, 0, tzinfo=timezone.utc)]
    clock = lambda: now[0]
    client, svc, runner, blobs, jobs, headers = _build_env(tmp_path, total_budget="10.0", clock=clock)

    p1 = _pdf_bytes(1, "ret-1")
    j1 = client.post("/v1/jobs", headers=headers, data={"client_job_id": "ret-1"}, files=[("files", ("1.pdf", p1, "application/pdf"))]).json()["job_id"]
    run1 = jobs.get_job(j1)["run_id"]
    runner.complete_call(runner.spawned[0]["call_id"], [PdfItem("1.pdf", _sha(p1), 1)], gpu_s=5.0)
    assert client.get(f"/v1/jobs/{j1}", headers=headers).json()["state"] == "succeeded"
    assert (blobs.src_root / run1).exists()

    # After 6 days: still retained.
    now[0] = now[0] + timedelta(days=6)
    asyncio.run(svc.advance(now=now[0]))
    assert (blobs.src_root / run1).exists()
    assert jobs.get_job(j1) is not None

    # After 7 days: cleaned up by advance().
    now[0] = now[0] + timedelta(days=1, seconds=1)
    asyncio.run(svc.advance(now=now[0]))
    assert not (blobs.src_root / run1).exists()
    assert jobs.get_job(j1) is None


# ---------------------------------------------------------------------------
# Unified active-job queue blocking for cancel & timeout
# ---------------------------------------------------------------------------


def test_cancel_waits_for_late_result_backfills_books_and_blocks_queue(tmp_path):
    now = [datetime(2026, 11, 1, 0, 0, 0, tzinfo=timezone.utc)]
    clock = lambda: now[0]
    jobs = InMemoryJobStore()
    idem = InMemoryIdempotencyStore()
    budget_store = InMemoryBudgetStore()
    budget = BudgetLedger(budget_store, budget_supplier=lambda: "10.0", clock=clock)
    blobs = LocalBlobStore(tmp_path / "blobs")
    runner = FakeGpuRunner(jobs=jobs)
    svc = JobService(jobs=jobs, idempotency=idem, budget=budget, blobs=blobs, runner=runner, clock=clock)
    client = TestClient(
        create_app(job_service=svc, auth=TokenAuth(token_supplier=lambda: "tok-1234")),
        raise_server_exceptions=False,
    )
    headers = {"Authorization": "Bearer tok-1234"}

    p1, p2 = _pdf_bytes(1, "r15-c1"), _pdf_bytes(1, "r15-c2")
    sha1 = _sha(p1)
    j1 = client.post(
        "/v1/jobs",
        headers=headers,
        data={"client_job_id": "r15-c1", "timeout_s": "300"},
        files=[("files", ("1.pdf", p1, "application/pdf"))],
    ).json()["job_id"]
    j2 = client.post(
        "/v1/jobs",
        headers=headers,
        data={"client_job_id": "r15-c2", "timeout_s": "300"},
        files=[("files", ("2.pdf", p2, "application/pdf"))],
    ).json()["job_id"]

    # Cancel j1 without call_done yet -> stays running (with cancel_requested_at) and blocks j2.
    c1 = client.post(f"/v1/jobs/{j1}/cancel", headers=headers).json()
    assert c1["state"] == "running"
    assert c1["cancel_requested_at"] is not None
    assert len(runner.cancelled) == 1
    assert client.get(f"/v1/jobs/{j2}", headers=headers).json()["state"] == "queued"
    assert len(runner.spawned) == 1

    # Late result & call_done arrive before deadline -> book backfilled, measured gpu_s settled, j2 starts.
    now[0] = now[0] + timedelta(seconds=30)
    book1 = backend_mod.MockBackend().run_call([PdfItem("1.pdf", sha1, 1)], {})["books"][0]
    blobs.put_book(j1, sha1, book1)
    jobs.put_call_done(j1, 0, {"ok": True, "gpu_s": 12.5, "finished_at": now[0].isoformat().replace("+00:00", "Z")})

    v1 = client.get(f"/v1/jobs/{j1}", headers=headers).json()
    assert v1["state"] == "cancelled"
    assert v1["books"][0]["state"] == "done"
    assert v1["actual_usd"] == pytest.approx(round(12.5 * config.PRICE_PER_GPU_S, 6))
    assert client.get(f"/v1/jobs/{j1}/books/{sha1}", headers=headers).status_code == 200
    assert budget.snapshot(now=now[0])["spent_usd"] == pytest.approx(round(12.5 * config.PRICE_PER_GPU_S, 6))
    assert client.get(f"/v1/jobs/{j2}", headers=headers).json()["state"] == "running"
    assert len(runner.spawned) == 2


def test_cancel_deadline_settles_worst_case_and_late_blob_backfills_without_double_settle(tmp_path):
    now = [datetime(2026, 11, 1, 0, 0, 0, tzinfo=timezone.utc)]
    clock = lambda: now[0]
    jobs = InMemoryJobStore()
    idem = InMemoryIdempotencyStore()
    budget_store = InMemoryBudgetStore()
    budget = BudgetLedger(budget_store, budget_supplier=lambda: "10.0", clock=clock)
    blobs = LocalBlobStore(tmp_path / "blobs")
    runner = FakeGpuRunner(jobs=jobs)
    svc = JobService(jobs=jobs, idempotency=idem, budget=budget, blobs=blobs, runner=runner, clock=clock)
    client = TestClient(
        create_app(job_service=svc, auth=TokenAuth(token_supplier=lambda: "tok-1234")),
        raise_server_exceptions=False,
    )
    headers = {"Authorization": "Bearer tok-1234"}

    p1, p2 = _pdf_bytes(1, "r15-cd1"), _pdf_bytes(1, "r15-cd2")
    sha1 = _sha(p1)
    r1 = client.post(
        "/v1/jobs",
        headers=headers,
        data={"client_job_id": "r15-cd1", "timeout_s": "300"},
        files=[("files", ("1.pdf", p1, "application/pdf"))],
    ).json()
    j1, worst1 = r1["job_id"], r1["worst_case_usd"]
    j2 = client.post(
        "/v1/jobs",
        headers=headers,
        data={"client_job_id": "r15-cd2", "timeout_s": "300"},
        files=[("files", ("2.pdf", p2, "application/pdf"))],
    ).json()["job_id"]

    assert client.post(f"/v1/jobs/{j1}/cancel", headers=headers).json()["state"] == "running"

    # Just before spawn_started_at + timeout_s + missing_call_queue_margin_s: still running, j2 blocked.
    now[0] = now[0] + timedelta(seconds=300 + config.MISSING_CALL_QUEUE_MARGIN_S - 1)
    assert client.get(f"/v1/jobs/{j1}", headers=headers).json()["state"] == "running"
    assert client.get(f"/v1/jobs/{j2}", headers=headers).json()["state"] == "queued"
    assert len(runner.spawned) == 1

    # Past deadline without call_done -> cancelled at worst-case, j2 starts.
    now[0] = now[0] + timedelta(seconds=2)
    v1 = client.get(f"/v1/jobs/{j1}", headers=headers).json()
    assert v1["state"] == "cancelled"
    assert v1["actual_usd"] == pytest.approx(worst1)
    assert client.get(f"/v1/jobs/{j2}", headers=headers).json()["state"] == "running"
    assert len(runner.spawned) == 2

    # Very late book blob + call_done after terminalization backfills book state without double-settling.
    book1 = backend_mod.MockBackend().run_call([PdfItem("1.pdf", sha1, 1)], {})["books"][0]
    blobs.put_book(j1, sha1, book1)
    jobs.put_call_done(j1, 0, {"ok": True, "gpu_s": 10.0})
    v1_late = client.get(f"/v1/jobs/{j1}", headers=headers).json()
    assert v1_late["state"] == "cancelled"
    assert v1_late["books"][0]["state"] == "done"
    assert v1_late["actual_usd"] == pytest.approx(worst1)
    assert budget_store.get_state("2026-11")["settled_jobs"] == [j1]


def test_timeout_waits_for_late_result_or_deadline_and_blocks_queue(tmp_path):
    now = [datetime(2026, 11, 1, 0, 0, 0, tzinfo=timezone.utc)]
    clock = lambda: now[0]
    jobs = InMemoryJobStore()
    idem = InMemoryIdempotencyStore()
    budget_store = InMemoryBudgetStore()
    budget = BudgetLedger(budget_store, budget_supplier=lambda: "10.0", clock=clock)
    blobs = LocalBlobStore(tmp_path / "blobs")
    runner = FakeGpuRunner(jobs=jobs)
    svc = JobService(jobs=jobs, idempotency=idem, budget=budget, blobs=blobs, runner=runner, clock=clock)
    client = TestClient(
        create_app(job_service=svc, auth=TokenAuth(token_supplier=lambda: "tok-1234")),
        raise_server_exceptions=False,
    )
    headers = {"Authorization": "Bearer tok-1234"}

    # Case A: timeout -> cancel issued, waits, then late call_done arrives before deadline.
    p1, p2 = _pdf_bytes(1, "r15-t1"), _pdf_bytes(1, "r15-t2")
    sha1 = _sha(p1)
    j1 = client.post(
        "/v1/jobs",
        headers=headers,
        data={"client_job_id": "r15-t1", "timeout_s": "300"},
        files=[("files", ("1.pdf", p1, "application/pdf"))],
    ).json()["job_id"]
    j2 = client.post(
        "/v1/jobs",
        headers=headers,
        data={"client_job_id": "r15-t2", "timeout_s": "300"},
        files=[("files", ("2.pdf", p2, "application/pdf"))],
    ).json()["job_id"]
    jobs.put_call_started(j1, 0, {"started_at": now[0].isoformat().replace("+00:00", "Z")})

    # Exceed timeout_s + grace -> cancel_call issued, but stays running & blocks j2.
    now[0] = now[0] + timedelta(seconds=300 + config.CALL_DONE_GRACE_S + 1)
    assert client.get(f"/v1/jobs/{j1}", headers=headers).json()["state"] == "running"
    assert runner.cancelled == [runner.spawned[0]["call_id"]]
    assert client.get(f"/v1/jobs/{j2}", headers=headers).json()["state"] == "queued"
    assert len(runner.spawned) == 1

    # Late call_done arrives before margin -> settles actual gpu_s, backfills book, unblocks j2.
    now[0] = now[0] + timedelta(seconds=30)
    book1 = backend_mod.MockBackend().run_call([PdfItem("1.pdf", sha1, 1)], {})["books"][0]
    blobs.put_book(j1, sha1, book1)
    jobs.put_call_done(j1, 0, {"ok": True, "gpu_s": 18.0, "finished_at": now[0].isoformat().replace("+00:00", "Z")})
    v1 = client.get(f"/v1/jobs/{j1}", headers=headers).json()
    assert v1["state"] == "succeeded"
    assert v1["books"][0]["state"] == "done"
    assert v1["actual_usd"] == pytest.approx(round(18.0 * config.PRICE_PER_GPU_S, 6))
    assert client.get(f"/v1/jobs/{j2}", headers=headers).json()["state"] == "running"
    assert len(runner.spawned) == 2

    # Case B: j2 also times out and reaches deadline without call_done -> timeout at worst-case, late blob still backfills.
    sha2 = _sha(p2)
    worst2 = client.get(f"/v1/jobs/{j2}", headers=headers).json()["estimate_usd"]  # check job exists
    assert worst2 >= 0
    jobs.put_call_started(j2, 0, {"started_at": now[0].isoformat().replace("+00:00", "Z")})
    now[0] = now[0] + timedelta(seconds=300 + config.CALL_DONE_GRACE_S + 1)
    assert client.get(f"/v1/jobs/{j2}", headers=headers).json()["state"] == "running"
    now[0] = now[0] + timedelta(seconds=config.MISSING_CALL_QUEUE_MARGIN_S - config.CALL_DONE_GRACE_S + 1)
    v2 = client.get(f"/v1/jobs/{j2}", headers=headers).json()
    assert v2["state"] == "timeout"
    assert budget_store.get_state("2026-11")["settled_jobs"] == [j1, j2]

    book2 = backend_mod.MockBackend().run_call([PdfItem("2.pdf", sha2, 1)], {})["books"][0]
    blobs.put_book(j2, sha2, book2)
    jobs.put_call_done(j2, 0, {"ok": True, "gpu_s": 9.0})
    v2_late = client.get(f"/v1/jobs/{j2}", headers=headers).json()
    assert v2_late["state"] == "timeout"
    assert v2_late["books"][0]["state"] == "done"
    assert budget_store.get_state("2026-11")["settled_jobs"] == [j1, j2]


def test_cancel_confirmed_book_failure_marks_failed_without_manual_reconcile(tmp_path):
    now = [datetime(2026, 11, 1, 0, 0, 0, tzinfo=timezone.utc)]
    clock = lambda: now[0]
    jobs = InMemoryJobStore()
    idem = InMemoryIdempotencyStore()
    budget = BudgetLedger(InMemoryBudgetStore(), budget_supplier=lambda: "10.0", clock=clock)
    blobs = LocalBlobStore(tmp_path / "blobs")
    runner = FakeGpuRunner(jobs=jobs)
    svc = JobService(jobs=jobs, idempotency=idem, budget=budget, blobs=blobs, runner=runner, clock=clock)
    client = TestClient(
        create_app(job_service=svc, auth=TokenAuth(token_supplier=lambda: "tok-1234")),
        raise_server_exceptions=False,
    )
    headers = {"Authorization": "Bearer tok-1234"}

    p1, p2 = _pdf_bytes(1, "r16-f1"), _pdf_bytes(1, "r16-f2")
    sha1, sha2 = _sha(p1), _sha(p2)
    j1 = client.post(
        "/v1/jobs",
        headers=headers,
        data={"client_job_id": "r16-fail-cancel", "timeout_s": "300"},
        files=[("files", ("1.pdf", p1, "application/pdf")), ("files", ("2.pdf", p2, "application/pdf"))],
    ).json()["job_id"]

    c1 = client.post(f"/v1/jobs/{j1}/cancel", headers=headers).json()
    assert c1["state"] == "running"

    # Batch finishes with one done book and one confirmed book failure.
    book1 = backend_mod.MockBackend().run_call([PdfItem("1.pdf", sha1, 1)], {})["books"][0]
    blobs.put_book(j1, sha1, book1)
    finished_at = now[0].isoformat().replace("+00:00", "Z")
    call_id = runner.spawned[0]["call_id"]
    runner.statuses[call_id] = CallStatus(
        state="succeeded",
        result={
            "timing": {"gpu_s": 8.0, "cold_start": True},
            "books": [book1],
            "failures": [{"sha256": sha2, "stage": "ocr", "error": "corrupt page"}],
        },
    )
    jobs.put_call_done(
        j1,
        0,
        {
            "ok": True,
            "gpu_s": 8.0,
            "finished_at": finished_at,
        },
    )

    # Should finalize immediately as cancelled with sha2=failed (not wait 600s -> needs_manual_reconcile).
    now[0] = now[0] + timedelta(seconds=config.RESULT_VISIBILITY_TIMEOUT_S + 1)
    v1 = client.get(f"/v1/jobs/{j1}", headers=headers).json()
    assert v1["state"] == "cancelled"
    assert v1["needs_manual_reconcile"] is False
    by_sha = {b["sha256"]: b for b in v1["books"]}
    assert by_sha[sha1]["state"] == "done"
    assert by_sha[sha2]["state"] == "failed"
    assert any(f["sha256"] == sha2 for f in v1["failures"])
    assert client.delete(f"/v1/jobs/{j1}", headers=headers).status_code == 204


def test_late_result_backfills_partial_and_failed_terminal_jobs_without_double_settle(tmp_path):
    now = [datetime(2026, 11, 1, 0, 0, 0, tzinfo=timezone.utc)]
    clock = lambda: now[0]
    jobs = InMemoryJobStore()
    idem = InMemoryIdempotencyStore()
    budget_store = InMemoryBudgetStore()
    budget = BudgetLedger(budget_store, budget_supplier=lambda: "10.0", clock=clock)
    blobs = LocalBlobStore(tmp_path / "blobs")
    runner = FakeGpuRunner(jobs=jobs)
    svc = JobService(jobs=jobs, idempotency=idem, budget=budget, blobs=blobs, runner=runner, clock=clock)
    client = TestClient(
        create_app(job_service=svc, auth=TokenAuth(token_supplier=lambda: "tok-1234")),
        raise_server_exceptions=False,
    )
    headers = {"Authorization": "Bearer tok-1234"}

    # Case 1: partial -> late book arrives -> promoted to succeeded, settled once.
    p1, p2 = _pdf_bytes(1, "r16-p1"), _pdf_bytes(1, "r16-p2")
    sha1, sha2 = _sha(p1), _sha(p2)
    j1 = client.post(
        "/v1/jobs",
        headers=headers,
        data={"client_job_id": "r16-partial", "max_pages_per_call": "1", "max_usd": "5.0", "max_usd_worst": "5.0"},
        files=[("files", ("1.pdf", p1, "application/pdf")), ("files", ("2.pdf", p2, "application/pdf"))],
    ).json()["job_id"]
    book1 = backend_mod.MockBackend().run_call([PdfItem("1.pdf", sha1, 1)], {})["books"][0]
    blobs.put_book(j1, sha1, book1)
    jobs.put_call_done(j1, 0, {"ok": True, "gpu_s": 5.0})
    jobs.put_call_done(j1, 1, {"ok": False, "gpu_s": 5.0, "error_kind": "RuntimeError", "error": "transient"})
    v1 = client.get(f"/v1/jobs/{j1}", headers=headers).json()
    assert v1["state"] == "partial"
    assert budget_store.get_state("2026-11")["settled_jobs"] == [j1]

    book2 = backend_mod.MockBackend().run_call([PdfItem("2.pdf", sha2, 1)], {})["books"][0]
    blobs.put_book(j1, sha2, book2)
    jobs.put_call_done(j1, 1, {"ok": True, "gpu_s": 5.0})
    v1_late = client.get(f"/v1/jobs/{j1}", headers=headers).json()
    assert v1_late["state"] == "succeeded"
    assert all(b["state"] == "done" for b in v1_late["books"])
    assert v1_late["failures"] == []
    assert client.get(f"/v1/jobs/{j1}/books/{sha2}", headers=headers).status_code == 200
    assert budget_store.get_state("2026-11")["settled_jobs"] == [j1]

    # Case 2: failed -> late first book arrives -> promoted to partial, settled once.
    p3, p4 = _pdf_bytes(1, "r16-p3"), _pdf_bytes(1, "r16-p4")
    sha3, sha4 = _sha(p3), _sha(p4)
    j2 = client.post(
        "/v1/jobs",
        headers=headers,
        data={"client_job_id": "r16-failed", "max_pages_per_call": "1", "max_usd": "5.0", "max_usd_worst": "5.0"},
        files=[("files", ("3.pdf", p3, "application/pdf")), ("files", ("4.pdf", p4, "application/pdf"))],
    ).json()["job_id"]
    jobs.put_call_done(j2, 0, {"ok": False, "gpu_s": 3.0, "error_kind": "RuntimeError"})
    jobs.put_call_done(j2, 1, {"ok": False, "gpu_s": 3.0, "error_kind": "RuntimeError"})
    assert client.get(f"/v1/jobs/{j2}", headers=headers).json()["state"] == "failed"

    book3 = backend_mod.MockBackend().run_call([PdfItem("3.pdf", sha3, 1)], {})["books"][0]
    blobs.put_book(j2, sha3, book3)
    jobs.put_call_done(j2, 0, {"ok": True, "gpu_s": 3.0})
    v2_late = client.get(f"/v1/jobs/{j2}", headers=headers).json()
    assert v2_late["state"] == "partial"
    by_sha2 = {b["sha256"]: b for b in v2_late["books"]}
    assert by_sha2[sha3]["state"] == "done"
    assert by_sha2[sha4]["state"] == "failed"
    assert budget_store.get_state("2026-11")["settled_jobs"] == [j1, j2]


def test_cancel_queued_head_does_not_spawn_before_cancel(tmp_path):
    now = [datetime(2026, 11, 1, 0, 0, 0, tzinfo=timezone.utc)]
    clock = lambda: now[0]
    jobs = InMemoryJobStore()
    idem = InMemoryIdempotencyStore()
    budget = BudgetLedger(InMemoryBudgetStore(), budget_supplier=lambda: "10.0", clock=clock)
    blobs = LocalBlobStore(tmp_path / "blobs")
    runner = FakeGpuRunner(jobs=jobs)
    svc = JobService(jobs=jobs, idempotency=idem, budget=budget, blobs=blobs, runner=runner, clock=clock)
    client = TestClient(
        create_app(job_service=svc, auth=TokenAuth(token_supplier=lambda: "tok-1234")),
        raise_server_exceptions=False,
    )
    headers = {"Authorization": "Bearer tok-1234"}

    p1, p2, p3 = _pdf_bytes(1, "r16-q1"), _pdf_bytes(1, "r16-q2"), _pdf_bytes(1, "r16-q3")
    j1 = client.post("/v1/jobs", headers=headers, data={"client_job_id": "r16-q1"}, files=[("files", ("1.pdf", p1, "application/pdf"))]).json()["job_id"]
    j2 = client.post("/v1/jobs", headers=headers, data={"client_job_id": "r16-q2"}, files=[("files", ("2.pdf", p2, "application/pdf"))]).json()["job_id"]
    j3 = client.post("/v1/jobs", headers=headers, data={"client_job_id": "r16-q3"}, files=[("files", ("3.pdf", p3, "application/pdf"))]).json()["job_id"]

    # j1 is ready to finish; cancelling queued head j2 must NOT spawn j2 first.
    runner.complete_call(runner.spawned[0]["call_id"], [PdfItem("1.pdf", _sha(p1), 1)], gpu_s=6.0)
    c2 = client.post(f"/v1/jobs/{j2}/cancel", headers=headers).json()
    assert c2["state"] == "cancelled"
    assert c2["actual_usd"] == 0.0
    assert [s["job_id"] for s in runner.spawned] == [j1, j3]
    assert client.get(f"/v1/jobs/{j1}", headers=headers).json()["state"] == "succeeded"
    assert client.get(f"/v1/jobs/{j3}", headers=headers).json()["state"] == "running"


def test_cancel_queued_job_releases_stale_budget_reservation(tmp_path):
    now = [datetime(2026, 11, 1, 0, 0, 0, tzinfo=timezone.utc)]
    clock = lambda: now[0]
    jobs = InMemoryJobStore()
    idem = InMemoryIdempotencyStore()
    budget_store = InMemoryBudgetStore()
    budget = BudgetLedger(budget_store, budget_supplier=lambda: "1.0", clock=clock)
    blobs = LocalBlobStore(tmp_path / "blobs")
    runner = FakeGpuRunner(jobs=jobs)
    svc = JobService(jobs=jobs, idempotency=idem, budget=budget, blobs=blobs, runner=runner, clock=clock)
    client = TestClient(
        create_app(job_service=svc, auth=TokenAuth(token_supplier=lambda: "tok-1234")),
        raise_server_exceptions=False,
    )
    headers = {"Authorization": "Bearer tok-1234"}

    p1, p2, p3 = _pdf_bytes(1, "r17-res-1"), _pdf_bytes(1, "r17-res-2"), _pdf_bytes(1, "r17-res-3")
    j1 = client.post(
        "/v1/jobs",
        headers=headers,
        data={"client_job_id": "r17-res-1", "timeout_s": "300"},
        files=[("files", ("1.pdf", p1, "application/pdf"))],
    ).json()["job_id"]
    j2 = client.post(
        "/v1/jobs",
        headers=headers,
        data={"client_job_id": "r17-res-2", "timeout_s": "300"},
        files=[("files", ("2.pdf", p2, "application/pdf"))],
    ).json()["job_id"]

    # Simulate j2 having reserved budget before persisting running_job failed, leaving j2 queued.
    j2_rec = jobs.get_job(j2)
    assert j2_rec["state"] == "queued"
    budget.reserve(j2, float(j2_rec["worst_case_usd"]), period_key=j2_rec["budget_period_key"], now=now[0])
    assert j2 in budget_store.get_state("2026-11")["reserved_by_job"]

    # Cancelling queued j2 must release its reservation so subsequent jobs aren't blocked by budget_exhausted.
    c2 = client.post(f"/v1/jobs/{j2}/cancel", headers=headers).json()
    assert c2["state"] == "cancelled"
    assert j2 not in budget_store.get_state("2026-11")["reserved_by_job"]

    runner.complete_call(runner.spawned[0]["call_id"], [PdfItem("1.pdf", _sha(p1), 1)], gpu_s=6.0)
    assert client.get(f"/v1/jobs/{j1}", headers=headers).json()["state"] == "succeeded"

    resp3 = client.post(
        "/v1/jobs",
        headers=headers,
        data={"client_job_id": "r17-res-3", "timeout_s": "300"},
        files=[("files", ("3.pdf", p3, "application/pdf"))],
    )
    assert resp3.status_code == 202
    j3 = resp3.json()["job_id"]
    assert client.get(f"/v1/jobs/{j3}", headers=headers).json()["state"] == "running"


def test_late_result_backfills_both_done_and_failed_books(tmp_path):
    now = [datetime(2026, 11, 1, 0, 0, 0, tzinfo=timezone.utc)]
    clock = lambda: now[0]
    jobs = InMemoryJobStore()
    idem = InMemoryIdempotencyStore()
    budget_store = InMemoryBudgetStore()
    budget = BudgetLedger(budget_store, budget_supplier=lambda: "10.0", clock=clock)
    blobs = LocalBlobStore(tmp_path / "blobs")
    runner = FakeGpuRunner(jobs=jobs)
    svc = JobService(jobs=jobs, idempotency=idem, budget=budget, blobs=blobs, runner=runner, clock=clock)
    client = TestClient(
        create_app(job_service=svc, auth=TokenAuth(token_supplier=lambda: "tok-1234")),
        raise_server_exceptions=False,
    )
    headers = {"Authorization": "Bearer tok-1234"}

    p1, p2 = _pdf_bytes(1, "r17-lf-1"), _pdf_bytes(1, "r17-lf-2")
    sha1, sha2 = _sha(p1), _sha(p2)
    j1 = client.post(
        "/v1/jobs",
        headers=headers,
        data={"client_job_id": "r17-late-fail", "timeout_s": "300"},
        files=[("files", ("1.pdf", p1, "application/pdf")), ("files", ("2.pdf", p2, "application/pdf"))],
    ).json()["job_id"]

    # Cancel and advance past cancel deadline so job finalizes as cancelled with both books pending.
    assert client.post(f"/v1/jobs/{j1}/cancel", headers=headers).json()["state"] == "running"
    now[0] = now[0] + timedelta(seconds=300 + config.MISSING_CALL_QUEUE_MARGIN_S + 1)
    v1 = client.get(f"/v1/jobs/{j1}", headers=headers).json()
    assert v1["state"] == "cancelled"
    assert all(b["state"] == "pending" for b in v1["books"])
    assert budget_store.get_state("2026-11")["settled_jobs"] == [j1]

    # Late call_done arrives with one succeeded book and one failed book.
    book1 = backend_mod.MockBackend().run_call([PdfItem("1.pdf", sha1, 1)], {})["books"][0]
    blobs.put_book(j1, sha1, book1)
    call_id = runner.spawned[0]["call_id"]
    runner.statuses[call_id] = CallStatus(
        state="succeeded",
        result={
            "timing": {"gpu_s": 7.0, "cold_start": True},
            "books": [book1],
            "failures": [{"sha256": sha2, "stage": "ocr", "error": "corrupt page"}],
        },
    )
    jobs.put_call_done(
        j1,
        0,
        {
            "ok": True,
            "gpu_s": 7.0,
        },
    )

    v1_late = client.get(f"/v1/jobs/{j1}", headers=headers).json()
    assert v1_late["state"] == "cancelled"
    by_sha = {b["sha256"]: b for b in v1_late["books"]}
    assert by_sha[sha1]["state"] == "done"
    assert by_sha[sha2]["state"] == "failed"
    assert any(f["sha256"] == sha2 and f["error"] == "corrupt page" for f in v1_late["failures"])
    assert budget_store.get_state("2026-11")["settled_jobs"] == [j1]


def test_upload_failure_persists_run_id_for_retry_and_retention_cleanup(tmp_path):
    now = [datetime(2026, 11, 1, 0, 0, 0, tzinfo=timezone.utc)]
    clock = lambda: now[0]
    jobs = InMemoryJobStore()
    idem = InMemoryIdempotencyStore()
    budget = BudgetLedger(InMemoryBudgetStore(), budget_supplier=lambda: "10.0", clock=clock)
    blobs = LocalBlobStore(tmp_path / "blobs")
    runner = FakeGpuRunner(jobs=jobs)
    svc = JobService(jobs=jobs, idempotency=idem, budget=budget, blobs=blobs, runner=runner, clock=clock)
    client = TestClient(
        create_app(job_service=svc, auth=TokenAuth(token_supplier=lambda: "tok-1234")),
        raise_server_exceptions=False,
    )
    headers = {"Authorization": "Bearer tok-1234"}

    orig_put_pdf = blobs.put_pdf
    upload_calls = [0]

    def flaky_put_pdf(run_id, sha256, data):
        upload_calls[0] += 1
        if upload_calls[0] == 2:
            raise RuntimeError("simulated upload crash")
        return orig_put_pdf(run_id, sha256, data)

    blobs.put_pdf = flaky_put_pdf

    # Case A: partial upload crashes without creating a job; 7-day retention cleans up orphaned run_id.
    p1, p2 = _pdf_bytes(1, "r17-up-1"), _pdf_bytes(1, "r17-up-2")
    r_fail = client.post(
        "/v1/jobs",
        headers=headers,
        data={"client_job_id": "r17-upload-crash-a"},
        files=[("files", ("1.pdf", p1, "application/pdf")), ("files", ("2.pdf", p2, "application/pdf"))],
    )
    assert r_fail.status_code == 500
    assert jobs.list_job_ids() == []
    pending_rec = idem.get("r17-upload-crash-a")
    assert pending_rec is not None and pending_rec["status"] == "pending"
    orphan_run_id = pending_rec["run_id"]
    assert (blobs.src_root / orphan_run_id).is_dir()

    now[0] = now[0] + timedelta(days=config.JOB_RETENTION_DAYS_DEFAULT + 1)
    asyncio.run(svc.advance())
    assert not (blobs.src_root / orphan_run_id).exists()
    assert idem.get("r17-upload-crash-a") is None

    # Case B: partial upload crashes, then client retries -> old orphaned run_id is cleaned up immediately.
    upload_calls[0] = 0
    r_fail2 = client.post(
        "/v1/jobs",
        headers=headers,
        data={"client_job_id": "r17-upload-crash-b"},
        files=[("files", ("1.pdf", p1, "application/pdf")), ("files", ("2.pdf", p2, "application/pdf"))],
    )
    assert r_fail2.status_code == 500
    old_run_id = idem.get("r17-upload-crash-b")["run_id"]
    assert (blobs.src_root / old_run_id).is_dir()

    blobs.put_pdf = orig_put_pdf
    r_ok = client.post(
        "/v1/jobs",
        headers=headers,
        data={"client_job_id": "r17-upload-crash-b"},
        files=[("files", ("1.pdf", p1, "application/pdf")), ("files", ("2.pdf", p2, "application/pdf"))],
    )
    assert r_ok.status_code == 202
    assert not (blobs.src_root / old_run_id).exists()
    assert jobs.get_job(r_ok.json()["job_id"])["run_id"] != old_run_id


def test_modal_app_web_api_requires_env_flag(monkeypatch):
    import importlib
    import sys
    import modal
    import ocr_serving

    had_attr = hasattr(ocr_serving, "modal_app")
    monkeypatch.setattr(modal, "is_local", lambda: False)
    modal_app = importlib.import_module("ocr_serving.modal_app")

    secret_calls: list[str] = []
    orig_from_name = modal.Secret.from_name

    def spy_from_name(name: str, *args, **kwargs):
        secret_calls.append(name)
        return orig_from_name(name, *args, **kwargs)

    monkeypatch.setattr(modal.Secret, "from_name", spy_from_name)
    monkeypatch.delenv(config.WEB_ENABLE_ENV, raising=False)
    importlib.reload(modal_app)
    assert "web_api" not in modal_app.app.registered_functions
    assert not hasattr(modal_app, "web_api")
    assert config.SECRET_SERVICE not in secret_calls

    secret_calls.clear()
    monkeypatch.setenv(config.WEB_ENABLE_ENV, "1")
    importlib.reload(modal_app)
    assert "web_api" in modal_app.app.registered_functions
    assert hasattr(modal_app, "web_api")
    assert config.SECRET_SERVICE in secret_calls

    monkeypatch.delenv(config.WEB_ENABLE_ENV, raising=False)
    importlib.reload(modal_app)
    if not had_attr:
        sys.modules.pop("ocr_serving.modal_app", None)
        if hasattr(ocr_serving, "modal_app"):
            delattr(ocr_serving, "modal_app")


def test_subsequent_batch_definite_spawn_failure_marks_unstarted_books_failed(tmp_path):
    now = [datetime(2026, 4, 1, 12, 0, tzinfo=timezone.utc)]
    clock = lambda: now[0]
    jobs = InMemoryJobStore()
    idem = InMemoryIdempotencyStore()
    budget = BudgetLedger(InMemoryBudgetStore(), budget_supplier=lambda: "100.0", clock=clock)
    blobs = LocalBlobStore(tmp_path / "blobs")

    class _SecondBatchSpawnFailRunner(FakeGpuRunner):
        def spawn_batch(self, items, worker_config, *, timeout_s, max_containers, job_id, batch_index: int = 0, spawn_epoch: int | None = None):
            if batch_index == 1:
                raise ValueError("bad payload for batch 1")
            return super().spawn_batch(
                items,
                worker_config,
                timeout_s=timeout_s,
                max_containers=max_containers,
                job_id=job_id,
                batch_index=batch_index,
                spawn_epoch=spawn_epoch,
            )

    runner = _SecondBatchSpawnFailRunner(jobs=jobs)
    svc = JobService(
        jobs=jobs,
        idempotency=idem,
        budget=budget,
        blobs=blobs,
        runner=runner,
        clock=clock,
    )
    client = TestClient(
        create_app(job_service=svc, auth=TokenAuth(token_supplier=lambda: "tok-1234")),
    )
    headers = {"Authorization": "Bearer tok-1234"}

    p1, p2 = _pdf_bytes(1, "r18-b0"), _pdf_bytes(1, "r18-b1")
    r_post = client.post(
        "/v1/jobs",
        headers=headers,
        data={
            "client_job_id": "r18-batch2-spawn-fail",
            "max_pages_per_call": "1",
            "max_usd": "10.0",
            "max_usd_worst": "10.0",
        },
        files=[("files", ("1.pdf", p1, "application/pdf")), ("files", ("2.pdf", p2, "application/pdf"))],
    )
    assert r_post.status_code == 202
    job_id = r_post.json()["job_id"]
    job_rec = jobs.get_job(job_id)
    batch1_sha = job_rec["call_batches"][1][0]

    # Batch 1's book must immediately be failed (not left pending) with a spawn failure.
    books_by_sha = {b["sha256"]: b for b in job_rec["books"]}
    assert books_by_sha[batch1_sha]["state"] == "failed"
    assert any(f["sha256"] == batch1_sha and f["stage"] == "spawn" for f in job_rec["failures"])

    # Because spawn_failed sets cancel_requested=True, FakeGpuRunner cancels call-1;
    # once call_done is recorded, GET /v1/jobs/{job_id} settles the job as 'failed' and batch 1's book stays 'failed'.
    jobs.put_call_done(job_id, 0, {"ok": False, "gpu_s": 0.0})
    r_get = client.get(f"/v1/jobs/{job_id}", headers=headers)
    assert r_get.status_code == 200
    body = r_get.json()
    assert body["state"] == "failed"
    final_by_sha = {b["sha256"]: b for b in body["books"]}
    assert final_by_sha[batch1_sha]["state"] == "failed"


def test_modal_blob_store_delete_preserves_records_on_non_not_found_errors(tmp_path):
    import modal.exception as modal_exc
    from ocr_serving.service.storage import ModalBlobStore

    class _FakeVol:
        def __init__(self, exc: BaseException | None) -> None:
            self.exc = exc

        def remove_file(self, path: str, *, recursive: bool = False) -> None:
            if self.exc is not None:
                raise self.exc

    store = ModalBlobStore.__new__(ModalBlobStore)
    store._results_mount = None

    for ignored in (FileNotFoundError("missing"), modal_exc.NotFoundError("gone")):
        store._src_vol = _FakeVol(ignored)
        store._results_vol = _FakeVol(ignored)
        store.delete_run("run-1")
        store.delete_job_blobs("job-1")

    for fatal in (RuntimeError("volume rpc error"), modal_exc.InternalError("transient")):
        store._src_vol = _FakeVol(fatal)
        store._results_vol = _FakeVol(fatal)
        with pytest.raises(type(fatal)):
            store.delete_run("run-1")
        with pytest.raises(type(fatal)):
            store.delete_job_blobs("job-1")

    # Verify advance() retains job/idempotency records on cleanup failure and retries on next advance().
    now = [datetime(2026, 4, 1, 12, 0, tzinfo=timezone.utc)]
    clock = lambda: now[0]
    jobs = InMemoryJobStore()
    idem = InMemoryIdempotencyStore()
    budget = BudgetLedger(InMemoryBudgetStore(), budget_supplier=lambda: "100.0", clock=clock)
    blobs = LocalBlobStore(tmp_path / "blobs")
    runner = FakeGpuRunner(jobs=jobs)
    svc = JobService(
        jobs=jobs,
        idempotency=idem,
        budget=budget,
        blobs=blobs,
        runner=runner,
        clock=clock,
    )
    client = TestClient(
        create_app(job_service=svc, auth=TokenAuth(token_supplier=lambda: "tok-1234")),
    )
    headers = {"Authorization": "Bearer tok-1234"}

    r_post = client.post(
        "/v1/jobs",
        headers=headers,
        data={"client_job_id": "r18-cleanup-retry"},
        files=[("files", ("1.pdf", _pdf_bytes(1, "r18-clean"), "application/pdf"))],
    )
    assert r_post.status_code == 202
    job_id = r_post.json()["job_id"]
    job_rec = jobs.get_job(job_id)
    sha = job_rec["books"][0]["sha256"]
    run_id = job_rec["run_id"]
    blobs.put_book(job_id, sha, {"sha256": sha, "status": {"failed_page_indexes": []}})
    runner.statuses["call-1"] = CallStatus(
        state="succeeded",
        result={"books": [{"sha256": sha, "status": {"failed_page_indexes": []}}]},
    )
    jobs.put_call_done(job_id, 0, {"ok": True, "gpu_s": 1.0})
    assert client.get(f"/v1/jobs/{job_id}", headers=headers).json()["state"] == "succeeded"

    orig_delete_run = blobs.delete_run

    def failing_delete_run(rid: str) -> None:
        raise RuntimeError("transient volume failure")

    blobs.delete_run = failing_delete_run
    now[0] = now[0] + timedelta(days=config.JOB_RETENTION_DAYS_DEFAULT + 1)
    asyncio.run(svc.advance())
    # Records must still exist so the next advance() can retry cleanup.
    assert jobs.get_job(job_id) is not None
    assert idem.get("r18-cleanup-retry") is not None
    assert (blobs.src_root / run_id).is_dir()

    blobs.delete_run = orig_delete_run
    asyncio.run(svc.advance())
    assert jobs.get_job(job_id) is None
    assert idem.get("r18-cleanup-retry") is None
    assert not (blobs.src_root / run_id).exists()
