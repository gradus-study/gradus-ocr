"""In-container pipeline. Never imports modal. Runs the pipeline of ``ocr_serving.rescan``: runner, repair and
OvisOcr3Converter.

Flow per call: verify the code fingerprint, round 0 (``runner.run`` with the backend's default sampling),
deterministic repair (``repair_work``), round 1 whole-page rerun of the pages still failing (temperature 0,
repetition penalty 1.1, ``retry_failed``, retry cap respected), conversion to v2 page records, element checks per page
(``contract.ocr_page_problems``, the error rules of DeepTutor's ConsistencyGate: a failing page is emptied and
listed in ``failed_page_indexes``), the document check (``contract.ocr_pages_problems``; failing it fails the book),
result assembly. The full gate (with the vendor-file checks) runs server side in DeepTutor before storing
(``merge.validate_server_side``), and DeepTutor re-checks every engine's pages per page before merging.
"""

from __future__ import annotations

import json
from pathlib import Path
import time
from typing import Any, Callable

from . import config

ENGINE = "ovisocr3"


def verify_pin() -> str:
    """``code_fingerprint()`` of ``ocr_serving.rescan`` must equal ``config.DT_CODE_FINGERPRINT``; returns it.

    Also installs the DeepTutor module-path shim (``ocr_serving.dtshim``) that the fingerprinted
    ``assemble_file`` imports ``validate_ocr_pages`` from, and checks the model identification."""
    from . import dtshim
    from .rescan import runner

    dtshim.install()
    fingerprint = runner.code_fingerprint()
    if fingerprint != config.DT_CODE_FINGERPRINT:
        raise RuntimeError("pipeline code fingerprint differs from the pinned value")
    if config.OVIS_OCR_CONFIG["model_revision"] != config.MODEL_REVISION:
        raise RuntimeError("OVIS_OCR_CONFIG model revision differs from config.MODEL_REVISION")
    if not runner._engine_version().endswith(f"{config.MODEL_ID}@{config.MODEL_REVISION}"):
        raise RuntimeError("runner._engine_version() does not name config.MODEL_ID@MODEL_REVISION")
    return fingerprint


def apply_sampling(backend: Any, repetition_penalty: float | None, temperature: float | None) -> None:
    """Switch the structured-prompt sampling of an InprocVllmBackend without restarting the engine."""
    backend.repetition_penalty = repetition_penalty
    backend.temperature = temperature
    if getattr(backend, "started", False) and hasattr(backend, "sampling"):
        import vllm

        from .rescan.backend import PROMPT_STRUCTURED

        structured: dict[str, Any] = {"max_tokens": backend.max_new_tokens, "temperature": 0.0}
        if backend.repetition_penalty is not None:
            structured["repetition_penalty"] = backend.repetition_penalty
        if getattr(backend, "frequency_penalty", None) is not None:
            structured["frequency_penalty"] = backend.frequency_penalty
        if backend.temperature is not None:
            structured["temperature"] = backend.temperature
        if getattr(backend, "seed", None) is not None:
            structured["seed"] = backend.seed
        backend.sampling[PROMPT_STRUCTURED] = vllm.SamplingParams(**structured)


def _read_raws(book_dir: Path) -> dict[int, dict[str, Any]]:
    out: dict[int, dict[str, Any]] = {}
    for path in sorted((book_dir / "raw").glob("p*.json")):
        raw = json.loads(path.read_text(encoding="utf-8"))
        out[int(raw["page_index"])] = raw
    return out


def _raws_complete(book_dir: Path) -> bool:
    """plan.json exists and every OCR page of the plan has a raw file with a status."""
    try:
        plan = json.loads((book_dir / "plan.json").read_text(encoding="utf-8"))
        raws = _read_raws(book_dir)
    except (OSError, ValueError, KeyError):
        return False
    return all(p["page_index"] in raws and "status" in raws[p["page_index"]]
               for p in plan if p.get("action") == "ocr")


def _failed_pages(raws: dict[int, dict[str, Any]]) -> set[int]:
    return {i for i, raw in raws.items() if raw.get("status") != "ok"}


def _file_report(report: dict[str, Any] | None, sha: str) -> dict[str, Any]:
    for entry in (report or {}).get("files") or []:
        if entry.get("sha256") == sha:
            return entry
    return {}


def run_pipeline(
    items: list[dict[str, Any]], cfg: dict[str, Any], backend: Any, *, source_root: Path, work_dir: Path,
    fingerprint: str, init_s: float = 0.0, cold_start: bool = False, began: float | None = None,
    sampling_hook: Callable[[Any, float | None, float | None], None] = apply_sampling,
    on_book_done: Callable[[dict[str, Any]], None] | None = None,
    on_book_failed: Callable[[dict[str, str]], None] | None = None,
) -> dict[str, Any]:
    import pymupdf

    from . import dtshim
    from .contract import ocr_page_problems, ocr_pages_problems
    from .rescan import runner
    from .rescan.planner import DEFAULT_DPI
    from .rescan.repair import repair_work
    from .rescan.vendors import OvisOcr3Converter, VendorArchive

    dtshim.install()  # assemble_file imports validate_ocr_pages by its DeepTutor module path
    began = time.monotonic() if began is None else began
    source_root, work_dir = Path(source_root), Path(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    batch_size = int(cfg.get("batch_size", 512))
    entries = [{"sha256": it["sha256"], "source_path": it["source_path"], "kind": "pdf_full_ocr",
                "page_count": it["page_count"], "upload_refs": []} for it in items]

    def write_manifest(name: str, chosen: list[dict[str, Any]]) -> Path:
        path = work_dir / name
        path.write_text(json.dumps({"schema": "rescan_manifest", "version": 1, "entries": chosen,
                                    "unresolved": [], "unmatched_tlf": []}), encoding="utf-8")
        return path

    failures: list[dict[str, str]] = []

    def record_failure(sha: str, stage: str, error: str) -> None:
        entry = {"sha256": sha, "stage": stage, "error": error}
        failures.append(entry)
        if on_book_failed is not None:
            on_book_failed(entry)

    # round 0: backend default sampling
    report0 = runner.run(write_manifest("manifest0.json", entries), work_dir / "books", backend,
                         source_root=source_root, batch_size=batch_size, assemble_workers=0)
    books_dir = work_dir / "books"
    if report0.get("stopped"):
        for it in items:
            record_failure(it["sha256"], "ocr", "backend stopped")
        return _assemble(items, [], failures, fingerprint, init_s, cold_start, began)
    live: list[dict[str, Any]] = []
    warnings: dict[str, list[str]] = {}
    for entry in entries:
        sha = entry["sha256"]
        rep = _file_report(report0, sha)
        if rep and not rep.get("error"):
            live.append(entry)
        elif rep and _raws_complete(books_dir / sha[:16]):
            # the v1 assembly step of the runner failed, but every page has its OCR raw: keep the book
            warnings.setdefault(sha, []).append(f"assembly: {str(rep['error'])[:200]}")
            live.append(entry)
        else:
            record_failure(sha, "ocr", str((rep or {}).get("error") or "no report")[:300])

    # deterministic repair, per book (counts and timings only)
    repair_s: dict[str, float] = {}
    repaired: dict[str, set[int]] = {}
    failed_before: dict[str, set[int]] = {}
    for entry in live:
        sha = entry["sha256"]
        t = time.monotonic()
        repair_work(books_dir, only=sha[:16])
        repair_s[sha] = time.monotonic() - t
        raws = _read_raws(books_dir / sha[:16])
        repaired[sha] = {i for i, raw in raws.items() if raw.get("status") == "ok" and raw.get("repair")}
        failed_before[sha] = _failed_pages(raws)

    # round 1: whole-page rerun of what is still failing (retry cap respected, no ignore_retry_cap)
    report1: dict[str, Any] | None = None
    rerun_entries = [e for e in live if failed_before[e["sha256"]]]
    if rerun_entries:
        sampling_hook(backend, config.RERUN_REPETITION_PENALTY, config.RERUN_TEMPERATURE)
        try:
            report1 = runner.run(write_manifest("manifest1.json", rerun_entries), books_dir, backend,
                                 source_root=source_root, batch_size=batch_size, retry_failed=True,
                                 assemble_workers=0)
        finally:
            sampling_hook(backend, None, None)
        for entry in rerun_entries:
            rep1 = _file_report(report1, entry["sha256"])
            if rep1.get("error"):
                warnings.setdefault(entry["sha256"], []).append(f"rerun assembly: {str(rep1['error'])[:200]}")
        if report1.get("stopped"):
            for entry in rerun_entries:
                record_failure(entry["sha256"], "rerun", "backend stopped")
            live = [e for e in live if e not in rerun_entries]

    converter = OvisOcr3Converter()
    books: list[dict[str, Any]] = []
    for entry in live:
        sha = entry["sha256"]
        book_dir = books_dir / sha[:16]
        try:
            plan = json.loads((book_dir / "plan.json").read_text(encoding="utf-8"))
            raws = _read_raws(book_dir)
            pages: list[dict[str, Any]] = []
            vendor: list[dict[str, Any]] = []
            with pymupdf.open(source_root / entry["source_path"]) as doc:
                for plan_item in plan:
                    index = plan_item["page_index"]
                    rect = doc[index].rect
                    width = round(rect.width * DEFAULT_DPI / 72.0)
                    height = round(rect.height * DEFAULT_DPI / 72.0)
                    converted = converter.convert_page(raws[index], plan_item, width, height)
                    record = dict(converted.record)
                    record["vendor_raw"] = VendorArchive.rel_path(index, ENGINE)
                    pages.append(record)
                    vendor.append({"page_index": index, "relpath": record["vendor_raw"],
                                   "payload": converted.payload})
            doc_v2 = {"schema": "ocr_pages", "version": 2, "engine": "ovisocr",
                      "engine_version": runner._engine_version(), "pages": pages}
            failed_now = _failed_pages(raws)
            # per page: a page failing the element rules becomes an empty failed page (raw archived),
            # so DeepTutor's chain sends only that page to the next engine; only a document-level problem
            # fails the whole book
            for record in pages:
                page_problems = ocr_page_problems(record)
                if page_problems:
                    record["elements"] = []
                    failed_now.add(int(record["page_index"]))
                    warnings.setdefault(sha, []).append(
                        f"validate: page {record['page_index']} emptied: {'; '.join(page_problems)}"[:300])
            problems = ocr_pages_problems(doc_v2, page_count=len(plan))
            if problems:
                record_failure(sha, "validate", "; ".join(problems)[:300])
                continue
            rerun_pages = failed_before[sha]
            r0, r1 = _file_report(report0, sha), _file_report(report1, sha)
            ocr_s, rerun_s = float(r0.get("backend_seconds") or 0.0), float(r1.get("backend_seconds") or 0.0)
            book = {
                "sha256": sha, "page_count": len(plan), "ocr_pages": doc_v2,
                "vendor_raw": vendor,
                "status": {
                    "pages": len(pages), "ok_pages": len(pages) - len(failed_now),
                    "repaired_pages": len(repaired[sha]), "rerun_pages": len(rerun_pages),
                    "failed_pages": len(failed_now), "manual_pages": 0,
                    "retries_total": sum(int(r.get("retries") or 0) for r in raws.values()),
                    "timings_s": {"ocr": round(ocr_s, 2), "repair": round(repair_s[sha], 2),
                                  "rerun": round(rerun_s, 2),
                                  "assemble": round(float(r0.get("assemble_seconds") or 0.0)
                                                    + float(r1.get("assemble_seconds") or 0.0), 2)},
                    "gpu_s": round(ocr_s + rerun_s, 2),
                    "repaired_page_indexes": sorted(repaired[sha]),
                    "rerun_page_indexes": sorted(rerun_pages),
                    "failed_page_indexes": sorted(failed_now),
                    "warnings": warnings.get(sha, []),
                },
            }
            books.append(book)
            if on_book_done is not None:
                on_book_done(book)
        except Exception as exc:  # noqa: BLE001 - one bad book must not lose the others
            record_failure(sha, "convert", f"{type(exc).__name__}: {exc}"[:300])
    return _assemble(items, books, failures, fingerprint, init_s, cold_start, began)


def _assemble(items: list[dict[str, Any]], books: list[dict[str, Any]], failures: list[dict[str, str]],
              fingerprint: str, init_s: float, cold_start: bool, began: float) -> dict[str, Any]:
    container_s = time.monotonic() - began
    order = {it["sha256"]: n for n, it in enumerate(items)}
    books.sort(key=lambda b: order[b["sha256"]])
    return {
        "schema": "ocr_serving_batch", "version": 1, "gpu": config.GPU_TYPE, "dt_commit": config.DT_COMMIT,
        "dt_code_fingerprint": fingerprint,
        "timing": {"container_s": round(container_s, 2), "gpu_s": round(container_s, 2),
                   "init_s": round(init_s, 2), "cold_start": bool(cold_start)},
        "books": books, "failures": failures,
    }


def execute_ocr_batch(
    items: list[dict[str, Any]],
    cfg: dict[str, Any],
    *,
    job_id: str | None = None,
    batch_index: int | None = None,
    verify_pin_fn: Callable[[], str] = verify_pin,
    reload_src_fn: Callable[[], None] | None = None,
    backend_factory: Callable[[dict[str, Any]], tuple[Any, float, bool]],
    callbacks_factory: Callable[[str | None], tuple[Any, Any]] | None = None,
    run_pipeline_fn: Callable[..., dict[str, Any]] = run_pipeline,
    source_root: Path = Path("/srcvol"),
    put_call_done_fn: Callable[[str, int, dict[str, Any]], Any] | None = None,
    put_call_started_fn: Callable[[str, int, dict[str, Any]], Any] | None = None,
) -> dict[str, Any]:
    """Execute one ``ocr_batch`` call.

    CLI path (``job_id`` is ``None``/empty): preserves original exception-raising behavior.
    HTTP job path (``job_id`` non-empty): catches ``Exception`` and returns a structured result
    without raising, catches ``BaseException`` (e.g. ``InputCancellation``) to record
    ``cancelled: true`` with wall-clock ``gpu_s`` before re-raising, and records
    ``call_started:{job_id}:{batch_index}`` / ``call_done:{job_id}:{batch_index}``.
    """
    from datetime import datetime, timezone
    import math
    import shutil
    import tempfile

    if not job_id:
        began = time.monotonic()
        fingerprint = verify_pin_fn()
        if reload_src_fn is not None:
            reload_src_fn()
        backend, init_s, cold = backend_factory(cfg)
        work = Path(tempfile.mkdtemp(prefix="ocr_work_"))
        try:
            return run_pipeline_fn(
                items,
                cfg,
                backend,
                source_root=source_root,
                work_dir=work,
                fingerprint=fingerprint,
                init_s=init_s,
                cold_start=cold,
                began=began,
            )
        finally:
            shutil.rmtree(work, ignore_errors=True)

    began = time.monotonic()
    eff_batch_idx = 0 if batch_index is None else int(batch_index)
    if put_call_started_fn is not None:
        try:
            started_at = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
            put_call_started_fn(job_id, eff_batch_idx, {"started_at": started_at})
        except Exception as exc:  # noqa: BLE001 - start record failure must not abort GPU execution
            print("call_started write failed:", type(exc).__name__)
    work_dir: Path | None = None
    ok = False
    cancelled = False
    error_kind: str | None = None
    error_payload: dict[str, str] | None = None
    gpu_s = 0.0
    try:
        fingerprint = verify_pin_fn()
        if reload_src_fn is not None:
            reload_src_fn()
        backend, init_s, cold = backend_factory(cfg)
        on_book_done, on_book_failed = (
            callbacks_factory(job_id) if callbacks_factory is not None else (None, None)
        )
        work_dir = Path(tempfile.mkdtemp(prefix="ocr_work_"))
        pipeline_result = run_pipeline_fn(
            items,
            cfg,
            backend,
            source_root=source_root,
            work_dir=work_dir,
            fingerprint=fingerprint,
            init_s=init_s,
            cold_start=cold,
            began=began,
            on_book_done=on_book_done,
            on_book_failed=on_book_failed,
        )
        ok = True
        raw_gpu = (pipeline_result.get("timing") or {}).get("gpu_s")
        if isinstance(raw_gpu, (int, float)) and not isinstance(raw_gpu, bool) and math.isfinite(float(raw_gpu)):
            gpu_s = round(max(0.0, float(raw_gpu)), 2)
        else:
            gpu_s = round(max(0.0, time.monotonic() - began), 2)
        return {**pipeline_result, "ok": True, "error": None, "gpu_s": gpu_s}
    except Exception as exc:  # noqa: BLE001 - HTTP job path returns structured result and records completion
        ok = False
        error_kind = type(exc).__name__
        error_payload = {"type": error_kind, "message": str(exc)[:300]}
        gpu_s = round(max(0.0, time.monotonic() - began), 2)
        return {"ok": False, "error": error_payload, "gpu_s": gpu_s, "books": [], "failures": []}
    except BaseException as exc:
        ok = False
        cancelled = True
        error_kind = type(exc).__name__
        error_payload = {"type": error_kind, "message": str(exc)[:300]}
        raise
    finally:
        if work_dir is not None:
            shutil.rmtree(work_dir, ignore_errors=True)
        if not ok:
            gpu_s = round(max(0.0, time.monotonic() - began), 2)
        finished_at = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
        done_record = {
            "gpu_s": gpu_s,
            "ok": ok,
            "cancelled": cancelled,
            "error_kind": error_kind,
            "error": error_payload,
            "finished_at": finished_at,
        }
        if put_call_done_fn is not None:
            try:
                put_call_done_fn(job_id, eff_batch_idx, done_record)
            except Exception as exc:  # noqa: BLE001 - timeout+grace guarantees termination if write fails
                print("call_done write failed:", type(exc).__name__)
