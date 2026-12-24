"""JSON Schema (draft 2020-12) documents of gradus-ocr's cross-repository contracts (MIT-licensed project file).

The schemas are built here from the same constants the validators use, so a change to a constant (schema
version, categories, vendor keys, status counters, manifest kinds, ...) changes the exported schema.
``scripts/export_contracts.py`` writes them to ``contracts/``; its ``--check`` mode fails CI on drift.

* ``ocr_serving_batch.v1``: result of a batch call (``contract.validate_batch_result``).
* ``ocr_pages.v2``: the page document inside a book (``contract.ocr_pages_problems``).
* ``rescan_manifest.v1``: the manifest of ``rescan.manifest.build_manifest``.

JSON Schema cannot express every rule (``x0 <= x1`` of a box, the pinned ``gpu`` / ``dt_commit`` values, the
consistency of status counters with page lists, ``vendor_raw`` entries matching pages, formula
idempotence). Those stay in the Python validators; the schema is the structural part and is a necessary,
not sufficient, condition. Importing this module needs no ``jsonschema``.
"""

from __future__ import annotations

import json
from typing import Any

from . import contract
from .dtshim.deeptutor.services.rag.tm_blocks.page_elements import (
    BBOX_SPACE_V2,
    CATEGORIES,
    PAGE_SOURCES,
    VENDOR_KEYS,
    VENDOR_RAW_RE,
)
from .rescan import manifest as _manifest
from .rescan import upload_refs as _upload_refs

DRAFT = "https://json-schema.org/draft/2020-12/schema"
OCR_PAGES_VERSION = contract.OCR_PAGES_VERSION
OCR_PAGES_SCHEMA = contract.OCR_PAGES_SCHEMA
OCR_PAGES_DOC_ENGINE = contract.OCR_PAGES_DOC_ENGINE

#: file name (without ``.json``) -> builder; the names are the contract identifiers.
SCHEMA_NAMES = ("ocr_serving_batch.v1", "ocr_pages.v2", "rescan_manifest.v1", "ocr_jobs.v1")

_SHA256 = {"type": "string", "pattern": "^[0-9a-f]{64}$"}
_COUNT = {"type": "integer", "minimum": 0}
_NULLABLE_STRING = {"type": ["string", "null"]}


def _json_pattern(regex: str) -> str:
    """A Python pattern ending in ``\\Z`` as an anchored ECMA-262 / JSON Schema pattern."""
    return "^" + regex.replace("\\Z", "$")


def _page_defs() -> dict[str, Any]:
    box = {
        "type": "array", "minItems": 4, "maxItems": 4,
        "items": {"type": "number", "minimum": 0, "maximum": 1000},
        "description": "norm1000 [x0, y0, x1, y1]; x0 <= x1 and y0 <= y1 are checked by the validator.",
    }
    element = {
        "type": "object",
        "required": ["category"],
        "properties": {
            "category": {"enum": sorted(CATEGORIES)},
            "content": {"type": "string", "description": "May be empty only for visual categories."},
            "bbox": box,
            "source": {"enum": list(PAGE_SOURCES)},
            "structure_issue": {"type": "string"},
        },
        "propertyNames": {"not": {"enum": sorted(VENDOR_KEYS)}},
        "additionalProperties": True,
    }
    audit = {
        "type": "object",
        "properties": {
            "retries": {"type": "integer"},
            "sampling": {"type": "object"},
            "repair_method": {"type": "string"},
            "replaced_text_sha256": {"type": "string"},
        },
        "additionalProperties": True,
    }
    page = {
        "type": "object",
        "required": ["page_index", "elements"],
        "properties": {
            "page_index": {"type": "integer", "minimum": 0, "description": "0-based, unique within the document."},
            "image_width": {"type": "integer", "minimum": 1},
            "image_height": {"type": "integer", "minimum": 1},
            "bbox_space": {"const": BBOX_SPACE_V2},
            "source": {"enum": list(PAGE_SOURCES)},
            "engine": {"type": "string", "minLength": 1},
            "vendor_raw": {"type": "string", "pattern": _json_pattern(VENDOR_RAW_RE.pattern)},
            "elements": {"type": "array", "items": {"$ref": "#/$defs/element"}},
            "audit": {"$ref": "#/$defs/audit"},
        },
        "additionalProperties": True,
    }
    return {"box": box, "element": element, "audit": audit, "page": page}


def _ocr_pages_body(engine: dict[str, Any]) -> dict[str, Any]:
    return {
        "type": "object",
        "required": ["schema", "version", "engine", "pages"],
        "properties": {
            "schema": {"const": OCR_PAGES_SCHEMA},
            "version": {"const": OCR_PAGES_VERSION},
            "engine": engine,
            "engine_version": {"type": "string", "description": "Read by gradus when present."},
            "pages": {"type": "array", "items": {"$ref": "#/$defs/page"}},
        },
        "additionalProperties": True,
    }


def ocr_pages_schema() -> dict[str, Any]:
    """``ocr_pages`` version 2 (vendor-neutral page elements; the document engine is any non-empty string)."""
    defs = _page_defs()
    defs.pop("box")
    schema = _ocr_pages_body({"type": "string", "minLength": 1})
    return {
        "$schema": DRAFT, "title": "ocr_pages v2",
        "description": "Page elements of one book; boxes are norm1000. ocr_serving writes engine 'ovisocr'.",
        **schema, "$defs": defs,
    }


def batch_schema() -> dict[str, Any]:
    """``ocr_serving_batch`` version 1."""
    defs = _page_defs()
    defs.pop("box")
    status = {
        "type": "object",
        "required": [*contract.STATUS_COUNTS, "failed_page_indexes"],
        "properties": {
            **{key: dict(_COUNT) for key in contract.STATUS_COUNTS},
            "timings_s": {"type": "object", "additionalProperties": {"type": "number"}},
            "gpu_s": {"type": "number"},
            "repaired_page_indexes": {"type": "array", "items": dict(_COUNT)},
            "rerun_page_indexes": {"type": "array", "items": dict(_COUNT)},
            "failed_page_indexes": {"type": "array", "items": dict(_COUNT)},
            "warnings": {"type": "array", "items": {"type": "string"}},
        },
        "additionalProperties": True,
    }
    vendor_raw = {
        "type": "object",
        "required": ["page_index", "relpath", "payload"],
        "properties": {
            "page_index": dict(_COUNT),
            "relpath": {"type": "string", "pattern": _json_pattern(VENDOR_RAW_RE.pattern)},
            "payload": {
                "type": "object", "required": ["engine"],
                "properties": {"engine": {"const": contract.VENDOR_ENGINE}},
                "additionalProperties": True,
            },
        },
        "additionalProperties": False,
    }
    book = {
        "type": "object",
        "required": ["sha256", "page_count", "ocr_pages", "vendor_raw", "status"],
        "properties": {
            "sha256": _SHA256,
            "name": {"type": "string"},
            "page_count": dict(_COUNT),
            "ocr_pages": {"$ref": "#/$defs/ocr_pages"},
            "vendor_raw": {"type": "array", "items": {"$ref": "#/$defs/vendor_raw"}},
            "status": {"$ref": "#/$defs/status"},
        },
        "additionalProperties": True,
    }
    failure = {
        "type": "object", "required": ["sha256", "stage", "error"],
        "properties": {"sha256": _SHA256, "stage": {"type": "string"}, "error": {"type": "string"}},
        "additionalProperties": True,
    }
    timing = {
        "type": "object",
        "properties": {
            "container_s": {"type": "number"}, "gpu_s": {"type": "number"},
            "init_s": {"type": "number"}, "cold_start": {"type": "boolean"},
        },
        "additionalProperties": True,
    }
    ocr_doc = _ocr_pages_body({"const": OCR_PAGES_DOC_ENGINE})
    return {
        "$schema": DRAFT, "title": "ocr_serving_batch v1",
        "description": (
            "Result of one gradus-ocr batch call. Every requested book appears exactly once in books or failures "
            "(checked by validate_batch_result, as are the pinned gpu / dt_commit and the page counters)."
        ),
        "type": "object",
        "required": ["schema", "version", "gpu", "dt_commit", "dt_code_fingerprint", "books", "failures"],
        "properties": {
            "schema": {"const": contract.SCHEMA},
            "version": {"const": contract.SCHEMA_VERSION},
            "gpu": {"type": "string", "description": "Pinned by the validator (config.GPU_TYPE)."},
            "dt_commit": {"type": "string", "pattern": "^[0-9a-f]{40}$",
                          "description": "Pinned by the validator (config.DT_COMMIT)."},
            "dt_code_fingerprint": _SHA256,
            "timing": timing,
            "books": {"type": "array", "items": {"$ref": "#/$defs/book"}},
            "failures": {"type": "array", "items": {"$ref": "#/$defs/failure"}},
        },
        "additionalProperties": True,
        "$defs": {**defs, "ocr_pages": ocr_doc, "vendor_raw": vendor_raw, "status": status, "book": book,
                  "failure": failure},
    }


def manifest_schema() -> dict[str, Any]:
    """``rescan_manifest`` version 1; entries carry ``upload_refs`` (legacy ``owui_refs`` is read-compatible)."""
    ref = {
        "type": "object",
        "properties": {
            "kb": {"type": ["string", "integer", "null"]},
            "file_id": dict(_NULLABLE_STRING),
            "filename": dict(_NULLABLE_STRING),
            "status": {"type": "string"},
            "origin": dict(_NULLABLE_STRING),
            "source_choice": dict(_NULLABLE_STRING),
        },
        "additionalProperties": True,
    }
    refs = {"type": "array", "items": {"$ref": "#/$defs/ref"}}
    entry = {
        "type": "object",
        "required": ["sha256", "source_path", "kind", "page_count"],
        "properties": {
            "sha256": _SHA256,
            "source_path": {"type": "string", "minLength": 1,
                            "description": "Relative to the source root unless absolute (posix separators)."},
            "page_count": {"type": ["integer", "null"], "minimum": 0,
                           "description": "null for kinds without a PDF page count (markdown, text, skip)."},
            "kind": {"enum": [_manifest.KIND_FULL_OCR, _manifest.KIND_TEXT_LAYER_FIRST, _manifest.KIND_MARKDOWN,
                              _manifest.KIND_TEXT, _manifest.KIND_SKIP]},
            "tlf": {"type": ["string", "null"]},
            "origin": dict(_NULLABLE_STRING),
            "source_choice": dict(_NULLABLE_STRING),
            _upload_refs.KEY: {**refs, "description": "Upload references of the file; the writer always sets this."},
            _upload_refs.LEGACY_KEY: {**refs, "deprecated": True,
                                      "description": "Pre-rename spelling of upload_refs: read-only compatibility."},
            "reason": {"type": "string"},
        },
        "anyOf": [{"required": [_upload_refs.KEY]}, {"required": [_upload_refs.LEGACY_KEY]}],
        "additionalProperties": True,
    }
    unresolved = {
        "type": "object", "required": ["reason"],
        "properties": {**ref["properties"], "reason": {"type": "string"}},
        "additionalProperties": True,
    }
    return {
        "$schema": DRAFT, "title": "rescan_manifest v1",
        "description": "Rescan inventory turned into unique-by-sha256 processing entries (rescan.manifest).",
        "type": "object",
        "required": ["schema", "version", "entries"],
        "properties": {
            "schema": {"const": _manifest.SCHEMA},
            "version": {"const": _manifest.VERSION},
            "entries": {"type": "array", "items": {"$ref": "#/$defs/entry"}},
            "unresolved": {"type": "array", "items": {"$ref": "#/$defs/unresolved"}},
            "unmatched_tlf": {"type": "array", "items": {"type": "string"}},
        },
        "additionalProperties": True,
        "$defs": {"ref": ref, "entry": entry, "unresolved": unresolved},
    }


def jobs_schema() -> dict[str, Any]:
    """``ocr_jobs`` version 1: HTTP job API payloads (create 202, job status, budget, error)."""
    book_summary = {
        "type": "object",
        "required": ["sha256", "page_count"],
        "properties": {"sha256": _SHA256, "page_count": {"type": "integer", "minimum": 1}},
        "additionalProperties": False,
    }
    book_status = {
        "type": "object",
        "required": ["sha256", "state"],
        "properties": {
            "sha256": _SHA256,
            "state": {"enum": ["pending", "done", "failed"]},
            "failed_page_indexes": {"type": "array", "items": dict(_COUNT)},
        },
        "additionalProperties": True,
    }
    failure = {
        "type": "object",
        "required": ["sha256", "stage", "error"],
        "properties": {"sha256": _SHA256, "stage": {"type": "string"}, "error": {"type": "string"}},
        "additionalProperties": True,
    }
    create_job_response = {
        "type": "object",
        "required": ["job_id", "estimate_usd", "worst_case_usd", "books"],
        "properties": {
            "job_id": {"type": "string", "minLength": 1},
            "estimate_usd": {"type": "number", "minimum": 0},
            "worst_case_usd": {"type": "number", "minimum": 0},
            "books": {"type": "array", "items": {"$ref": "#/$defs/book_summary"}},
        },
        "additionalProperties": False,
    }
    job_status = {
        "type": "object",
        "required": [
            "job_id", "state", "books", "failures", "estimate_usd", "actual_usd",
            "gpu_s", "cold_start", "over_cap", "created_at", "updated_at",
        ],
        "properties": {
            "job_id": {"type": "string", "minLength": 1},
            "state": {
                "enum": [
                    "creating", "queued", "running", "cancelling",
                    "succeeded", "partial", "failed", "cancelled", "timeout",
                ]
            },
            "code": {"type": "string"},
            "books": {"type": "array", "items": {"$ref": "#/$defs/book_status"}},
            "failures": {"type": "array", "items": {"$ref": "#/$defs/failure"}},
            "estimate_usd": {"type": "number", "minimum": 0},
            "actual_usd": {"type": "number", "minimum": 0},
            "gpu_s": {"type": "number", "minimum": 0},
            "cold_start": {"type": "boolean"},
            "over_cap": {"type": "boolean"},
            "needs_manual_reconcile": {"type": "boolean"},
            "stop_unconfirmed": {"type": "boolean"},
            "cancel_requested_at": {"type": ["string", "null"], "format": "date-time"},
            "created_at": {"type": "string", "format": "date-time"},
            "updated_at": {"type": "string", "format": "date-time"},
        },
        "additionalProperties": True,
    }
    budget = {
        "type": "object",
        "required": ["period", "period_start", "total_usd", "spent_usd", "reserved_usd", "remaining_usd"],
        "properties": {
            "period": {"enum": ["monthly", "total"]},
            "period_start": {"type": ["string", "null"], "format": "date"},
            "total_usd": {"type": "number", "minimum": 0},
            "spent_usd": {"type": "number", "minimum": 0},
            "reserved_usd": {"type": "number", "minimum": 0},
            "remaining_usd": {"type": "number", "minimum": 0},
        },
        "additionalProperties": True,
    }
    error_detail = {
        "type": "object",
        "required": ["code", "message", "retryable"],
        "properties": {
            "code": {
                "enum": [
                    "unauthorized", "bad_request", "payload_too_large", "cost_refused",
                    "budget_exhausted", "not_found", "idempotency_conflict", "conflict",
                    "busy", "rate_limited", "internal",
                ]
            },
            "message": {"type": "string"},
            "retryable": {"type": "boolean"},
        },
        "additionalProperties": True,
    }
    error_response = {
        "type": "object",
        "required": ["error"],
        "properties": {
            "error": {"$ref": "#/$defs/error_detail"},
            "estimate_usd": {"type": "number", "minimum": 0},
            "worst_case_usd": {"type": "number", "minimum": 0},
        },
        "additionalProperties": True,
    }
    return {
        "$schema": DRAFT,
        "title": "ocr_jobs v1",
        "description": "HTTP OCR job API payloads: POST /v1/jobs (202), GET /v1/jobs/{job_id}, GET /v1/budget, and errors.",
        "oneOf": [
            {"$ref": "#/$defs/create_job_response"},
            {"$ref": "#/$defs/job_status"},
            {"$ref": "#/$defs/budget"},
            {"$ref": "#/$defs/error_response"},
        ],
        "$defs": {
            "book_summary": book_summary,
            "book_status": book_status,
            "failure": failure,
            "create_job_response": create_job_response,
            "job_status": job_status,
            "budget": budget,
            "error_detail": error_detail,
            "error_response": error_response,
        },
    }


def build_schema_documents() -> dict[str, dict[str, Any]]:
    """``{"<name>.json": schema}`` for every contract file."""
    builders = {"ocr_serving_batch.v1": batch_schema, "ocr_pages.v2": ocr_pages_schema,
                "rescan_manifest.v1": manifest_schema, "ocr_jobs.v1": jobs_schema}
    return {f"{name}.json": builders[name]() for name in SCHEMA_NAMES}


def render_schema(document: dict[str, Any]) -> str:
    """The exact text of a schema file."""
    return json.dumps(document, ensure_ascii=False, indent=2, sort_keys=True) + "\n"


__all__ = ["SCHEMA_NAMES", "batch_schema", "build_schema_documents", "jobs_schema", "manifest_schema",
           "ocr_pages_schema", "render_schema"]
