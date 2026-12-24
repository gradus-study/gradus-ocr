"""Backend protocol, the offline mock and the guarded runner."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Protocol

from . import config
from .contract import VENDOR_ENGINE, validate_batch_result
from .plan import PdfItem, batch_pdfs, check_unique, estimate, guard


class Backend(Protocol):
    def run_call(self, items: Sequence[PdfItem], sources: Mapping[str, Path]) -> dict: ...


def _relpath(page_index: int) -> str:
    return f"raw/vendor/p{page_index:04d}.{VENDOR_ENGINE}.json"


class MockBackend:
    """Deterministic synthetic output that satisfies the contract. Never reads the PDFs, never touches
    the network, never imports modal."""

    def __init__(self) -> None:
        self.calls: list[list[PdfItem]] = []

    def run_call(self, items: Sequence[PdfItem], sources: Mapping[str, Path]) -> dict:
        check_unique(items)
        self.calls.append(list(items))
        books: list[dict] = []
        for item in items:
            pages, raws = [], []
            for index in range(item.page_count):
                rel = _relpath(index)
                pages.append({
                    "page_index": index, "engine": VENDOR_ENGINE, "source": "ocr", "bbox_space": "norm1000",
                    "vendor_raw": rel,
                    "elements": [{"category": "text", "content": f"SYNTH page {index + 1}",
                                  "bbox": [100.0, 100.0, 900.0, 200.0]}],
                    "audit": {"retries": 0, "repair_method": "none", "sampling": {}},
                })
                raws.append({"page_index": index, "relpath": rel, "payload": {
                    "engine": VENDOR_ENGINE,
                    "meta": {"model_id": config.MODEL_ID, "model_revision": config.MODEL_REVISION, "mock": True},
                    "response": {"synthetic": True, "page_index": index}}})
            books.append({
                "sha256": item.sha256, "name": item.name, "page_count": item.page_count,
                "ocr_pages": {"schema": "ocr_pages", "version": 2, "engine": "ovisocr",
                              "engine_version": "mock", "pages": pages},
                "vendor_raw": raws,
                "status": {"pages": item.page_count, "ok_pages": item.page_count, "repaired_pages": 0,
                           "rerun_pages": 0, "failed_pages": 0, "manual_pages": 0, "retries_total": 0,
                           "timings_s": {"ocr": 0.0, "repair": 0.0, "rerun": 0.0, "assemble": 0.0},
                           "gpu_s": 0.0, "repaired_page_indexes": [], "rerun_page_indexes": [],
                           "failed_page_indexes": [], "warnings": []},
            })
        return {"schema": "ocr_serving_batch", "version": 1, "gpu": config.GPU_TYPE,
                "dt_commit": config.DT_COMMIT, "dt_code_fingerprint": config.DT_CODE_FINGERPRINT,
                "timing": {"container_s": 0.0, "gpu_s": 0.0, "init_s": 0.0, "cold_start": False},
                "books": books, "failures": []}


def run_guarded(items: Sequence[PdfItem], sources: Mapping[str, Path], backend: Backend, *,
                max_pages_per_call: int, max_usd: float, cold_start: bool = True,
                max_workers: int = 1) -> list[dict]:
    """Batch, estimate, guard (a refusal happens before any backend call), then run and validate each call.

    ``max_workers > 1`` runs batches concurrently (the Modal CLI uses it for ``--max-containers``); the
    results keep batch order."""
    check_unique(items)
    calls = batch_pdfs(items, max_pages_per_call)
    guard(estimate(calls, cold_start=cold_start), max_usd)

    def one(call: list[PdfItem]) -> dict:
        result = backend.run_call(call, sources)
        problems = validate_batch_result(result, expected=call)
        if problems:
            raise ValueError("batch result violates the contract: " + "; ".join(problems[:5]))
        return result

    if max_workers <= 1 or len(calls) <= 1:
        return [one(call) for call in calls]
    with ThreadPoolExecutor(max_workers=min(max_workers, config.MAX_CONTAINERS_CAP)) as pool:
        return list(pool.map(one, calls))


def run_calls(calls: Sequence[Sequence[PdfItem]], sources: Mapping[str, Path], backend: Backend, *,
              max_workers: int = 1, on_raw: Callable[[int, object], None] | None = None) -> list[dict]:
    """Run every call; never lets one failure hide another call's (paid) output.

    Each raw result goes to ``on_raw(call_no, raw)`` (quarantine) before it is validated. Returns one outcome
    per call: ``{"call", "items", "result": dict | None, "error": str | None, "failures": [...]}``. A result
    that fails whole-result validation is re-checked book by book; valid books are kept and the rest are
    reported in ``failures`` (stage ``contract``)."""
    from . import config
    from .contract import check_fingerprint

    def one(number: int, call: Sequence[PdfItem]) -> dict:
        outcome: dict = {"call": number, "items": list(call), "result": None, "error": None, "failures": []}
        try:
            raw = backend.run_call(call, sources)
        except Exception as exc:  # noqa: BLE001 - the call is lost, the others continue
            outcome["error"] = f"{type(exc).__name__}: {exc}"[:400]
            return outcome
        if on_raw is not None:
            try:
                on_raw(number, raw)
            except Exception as exc:  # noqa: BLE001
                outcome["error"] = f"quarantine write failed: {type(exc).__name__}"
                outcome["result"] = None
                return outcome
        if not isinstance(raw, dict):
            outcome["error"] = "result is not an object"
            return outcome
        fp = check_fingerprint(raw, config.DT_CODE_FINGERPRINT)
        if fp:
            outcome["error"] = "; ".join(fp)
            return outcome
        if not validate_batch_result(raw, expected=call):
            outcome["result"] = raw
            return outcome
        kept: list[dict] = []
        for item in call:
            sub = dict(raw, books=[b for b in raw.get("books", []) if isinstance(b, dict) and b.get("sha256") == item.sha256],
                       failures=[f for f in raw.get("failures", []) if isinstance(f, dict) and f.get("sha256") == item.sha256])
            problems = validate_batch_result(sub, expected=[item])
            if problems:
                outcome["failures"].append({"sha256": item.sha256, "stage": "contract", "error": "; ".join(problems)[:300]})
            else:
                kept.append(sub)
        if kept:
            outcome["result"] = dict(raw, books=[b for s in kept for b in s["books"]],
                                     failures=[f for s in kept for f in s["failures"]])
        else:
            outcome["error"] = "no book passed validation"
        return outcome

    numbered = list(enumerate(calls))
    if max_workers <= 1 or len(numbered) <= 1:
        return [one(n, c) for n, c in numbered]
    with ThreadPoolExecutor(max_workers=min(max_workers, config.MAX_CONTAINERS_CAP)) as pool:
        return list(pool.map(lambda nc: one(*nc), numbered))
