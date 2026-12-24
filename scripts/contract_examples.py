"""Synthetic example payloads of the gradus-ocr contracts (MIT-licensed project file).

Everything here is SYNTH: invented ids and strings, no book text. The batch examples pass
``contract.validate_batch_result`` with ``EXPECTED_ITEMS`` / ``EXPECTED_FAILURE_ITEMS``; the tests check that
together with the JSON Schema. ``build_examples()`` returns ``{"<schema>/<role>.<case>.json": payload}``.
"""

from __future__ import annotations

import json
from typing import Any

from ocr_serving import config
from ocr_serving.contract import VENDOR_ENGINE
from ocr_serving.plan import PdfItem
from ocr_serving.rescan.manifest import KIND_FULL_OCR, KIND_MARKDOWN, KIND_TEXT_LAYER_FIRST
from ocr_serving.rescan.vendors.archive import VendorArchive

SHA_A = "a" * 64
SHA_B = "b" * 64
SHA_C = "c" * 64
FINGERPRINT = "f" * 64

EXPECTED_ITEMS = [PdfItem(name="synth-book-a.pdf", sha256=SHA_A, page_count=2)]
EXPECTED_FAILURE_ITEMS = [*EXPECTED_ITEMS, PdfItem(name="synth-book-b.pdf", sha256=SHA_B, page_count=1)]


def _pages() -> list[dict[str, Any]]:
    common = {"image_width": 1240, "image_height": 1754, "bbox_space": "norm1000", "source": "ocr",
              "engine": VENDOR_ENGINE}
    audit = {"retries": 0, "repair_method": "none", "sampling": {}}
    return [
        {**common, "page_index": 0, "vendor_raw": VendorArchive.rel_path(0, VENDOR_ENGINE), "audit": dict(audit),
         "elements": [
             {"category": "doc_title", "content": "SYNTH Title", "bbox": [100.0, 80.0, 900.0, 140.0]},
             {"category": "text", "content": "SYNTH paragraph.", "bbox": [100.0, 160.0, 900.0, 300.0]},
             {"category": "display_formula", "content": "$$x^{2}$$", "bbox": [300.0, 320.0, 700.0, 380.0]},
         ]},
        {**common, "page_index": 1, "vendor_raw": VendorArchive.rel_path(1, VENDOR_ENGINE), "audit": dict(audit),
         "elements": [
             {"category": "image", "content": "", "bbox": [150.0, 100.0, 850.0, 600.0]},
             {"category": "figure_title", "content": "SYNTH Figure 1", "bbox": [150.0, 610.0, 850.0, 660.0]},
         ]},
    ]


def ocr_pages_document() -> dict[str, Any]:
    return {"schema": "ocr_pages", "version": 2, "engine": "ovisocr", "engine_version": "synth-1", "pages": _pages()}


def _vendor_raw(index: int) -> dict[str, Any]:
    return {"page_index": index, "relpath": VendorArchive.rel_path(index, VENDOR_ENGINE),
            "payload": {"engine": VENDOR_ENGINE, "meta": {"model_id": "synth-model", "rotation": 0, "split": "none"},
                        "raw": {"status": "ok"}}}


def _book_a() -> dict[str, Any]:
    return {
        "sha256": SHA_A, "page_count": 2, "ocr_pages": ocr_pages_document(),
        "vendor_raw": [_vendor_raw(0), _vendor_raw(1)],
        "status": {"pages": 2, "ok_pages": 2, "repaired_pages": 0, "rerun_pages": 0, "failed_pages": 0,
                   "manual_pages": 0, "retries_total": 0,
                   "timings_s": {"ocr": 1.0, "repair": 0.1, "rerun": 0.0, "assemble": 0.1}, "gpu_s": 1.0,
                   "repaired_page_indexes": [], "rerun_page_indexes": [], "failed_page_indexes": [],
                   "warnings": []},
    }


def _envelope(books: list[dict[str, Any]], failures: list[dict[str, str]]) -> dict[str, Any]:
    return {"schema": "ocr_serving_batch", "version": 1, "gpu": config.GPU_TYPE, "dt_commit": config.DT_COMMIT,
            "dt_code_fingerprint": FINGERPRINT,
            "timing": {"container_s": 12.5, "gpu_s": 12.5, "init_s": 3.0, "cold_start": True},
            "books": books, "failures": failures}


def _ref(file_id: str, filename: str, key: str = "upload_refs") -> dict[str, Any]:
    return {"kb": "SYNTH-KB", "file_id": file_id, "filename": filename, "status": "LOCAL_PDF",
            "origin": "source_dir", "source_choice": "as_is"}


def _entry(sha: str, path: str, kind: str, pages: int | None, refs_key: str) -> dict[str, Any]:
    return {"sha256": sha, "source_path": path, "page_count": pages, "kind": kind,
            "tlf": "A" if kind == KIND_TEXT_LAYER_FIRST else None, "origin": "source_dir",
            "source_choice": "as_is", refs_key: [_ref("synth-id-1", path.rsplit("/", 1)[-1])],
            "reason": "not in tlf_A/tlf_B" if kind == KIND_FULL_OCR else "SYNTH reason"}


def manifest_document(refs_key: str = "upload_refs") -> dict[str, Any]:
    return {
        "schema": "rescan_manifest", "version": 1,
        "entries": [
            _entry(SHA_A, "books/synth-book-a.pdf", KIND_FULL_OCR, 2, refs_key),
            _entry(SHA_B, "books/synth-book-b.pdf", KIND_TEXT_LAYER_FIRST, 1, refs_key),
            _entry(SHA_C, "notes/synth-notes.md", KIND_MARKDOWN, None, refs_key),
        ],
        "unresolved": [{**_ref("synth-id-9", "synth-missing.pdf"), "reason": "source file not found"}],
        "unmatched_tlf": ["synth-never-matched.pdf"],
    }


def _jobs_examples() -> dict[str, Any]:
    return {
        "ocr_jobs.v1/create.accepted.json": {
            "job_id": "SYNTH-0123456789abcdef0123456789ab",
            "estimate_usd": 0.171,
            "worst_case_usd": 0.513,
            "books": [{"sha256": SHA_A, "page_count": 2}, {"sha256": SHA_B, "page_count": 1}],
        },
        "ocr_jobs.v1/job.running.json": {
            "job_id": "SYNTH-0123456789abcdef0123456789ab",
            "state": "running",
            "books": [
                {"sha256": SHA_A, "state": "done", "failed_page_indexes": []},
                {"sha256": SHA_B, "state": "pending"},
            ],
            "failures": [],
            "estimate_usd": 0.171,
            "actual_usd": 0.054,
            "gpu_s": 85.5,
            "cold_start": True,
            "over_cap": False,
            "created_at": "2026-11-28T00:00:00Z",
            "updated_at": "2026-11-28T00:01:25Z",
        },
        "ocr_jobs.v1/budget.ok.json": {
            "period": "monthly",
            "period_start": "2026-11-01",
            "total_usd": 10.0,
            "spent_usd": 1.25,
            "reserved_usd": 0.513,
            "remaining_usd": 8.237,
            "note": "SYNTH",
        },
        "ocr_jobs.v1/error.cost_refused.json": {
            "error": {
                "code": "cost_refused",
                "message": "SYNTH estimated cost exceeds max_usd",
                "retryable": True,
            },
            "estimate_usd": 0.85,
            "worst_case_usd": 1.89,
        },
    }


def build_examples() -> dict[str, Any]:
    failure = _envelope([_book_a()], [{"sha256": SHA_B, "stage": "convert", "error": "SYNTH: RuntimeError"}])
    return {
        "ocr_serving_batch.v1/result.ok.json": _envelope([_book_a()], []),
        "ocr_serving_batch.v1/result.partial_failure.json": failure,
        "ocr_pages.v2/document.ok.json": ocr_pages_document(),
        "rescan_manifest.v1/manifest.ok.json": manifest_document(),
        "rescan_manifest.v1/manifest.legacy_owui_refs.json": manifest_document("owui_refs"),
        **_jobs_examples(),
    }


def render_example(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
