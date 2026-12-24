"""Output contract of a batch call.

Result shape::

    {"schema": "ocr_serving_batch", "version": 1, "gpu": "L40S", "dt_commit", "dt_code_fingerprint",
     "timing": {...}, "books": [{"sha256", "name", "page_count", "ocr_pages": <v2 doc>,
                                  "vendor_raw": [{"page_index", "relpath", "payload"}], "status": {...}}],
     "failures": [{"sha256", "stage", "error"}]}
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
import json
import os
from pathlib import Path
import re
import uuid
from typing import Any

from . import config
from .dtshim.deeptutor.services.rag.tm_blocks.latex_norm import ALL_RULES, LatexNormalizer
from .dtshim.deeptutor.services.rag.tm_blocks.ocr_adapters import FormulaDelimiters, validate_ocr_pages
from .dtshim.deeptutor.services.rag.tm_blocks.page_elements import (
    CATEGORIES,
    VENDOR_KEYS,
    VENDOR_RAW_RE,
    VISUAL_CATEGORIES,
    bbox_problem,
    vendor_raw_relpath,
)
from .plan import PdfItem

SCHEMA = "ocr_serving_batch"
SCHEMA_VERSION = 1
VENDOR_ENGINE = "ovisocr3"
#: the embedded ``ocr_pages`` document (``contract_schemas`` exports the same values)
OCR_PAGES_SCHEMA = "ocr_pages"
OCR_PAGES_VERSION = 2
OCR_PAGES_DOC_ENGINE = "ovisocr"

_COMMIT_RE = re.compile(r"[0-9a-f]{40}\Z")
_FINGERPRINT_RE = re.compile(r"[0-9a-f]{64}\Z")
STATUS_COUNTS = ("pages", "ok_pages", "repaired_pages", "rerun_pages", "failed_pages", "manual_pages",
                  "retries_total")
REPO_ROOT = Path(__file__).resolve().parents[1]
OUTPUTS_DIR = REPO_ROOT / "outputs"


def validate_pin(commit: str) -> list[str]:
    if not isinstance(commit, str) or not _COMMIT_RE.match(commit):
        return ["dt_commit must be a full 40-character lowercase hex commit hash"]
    return []


def check_fingerprint(result: dict, expected: str) -> list[str]:
    value = result.get("dt_code_fingerprint") if isinstance(result, dict) else None
    if not isinstance(value, str) or not _FINGERPRINT_RE.match(value):
        return ["dt_code_fingerprint missing or not 64 lowercase hex characters"]
    if not isinstance(expected, str) or value != expected:
        return ["dt_code_fingerprint differs from the expected value"]
    return []


_NORMALIZER = LatexNormalizer()
_DELIMITERS = FormulaDelimiters()
#: ``ConsistencyGate._MATH_RULES``
_MATH_RULES = frozenset(ALL_RULES) - {"bare_latex"}


def _formula_problem(content: str) -> tuple[str, str] | None:
    """``ConsistencyGate._formula``'s error-level checks: ``formula_empty``, ``latex_norm_unstable``."""
    latex = _DELIMITERS.strip(content)
    if not latex:
        return "formula_empty", "display_formula without LaTeX"
    once, _ = _NORMALIZER.normalize(latex, set(_MATH_RULES))
    twice, _ = _NORMALIZER.normalize(once, set(_MATH_RULES))
    if once != twice:
        return "latex_norm_unstable", "normalize_latex is not idempotent"
    return None


def ocr_pages_problems(doc: Any, *, page_count: int | None) -> list[str]:
    """Error-level problems of a v2 ``ocr_pages`` document as ``"<code> page=<i> #<n> <detail>"`` (empty: ok).

    ``validate_ocr_pages`` (schema, version, engine ``ovisocr``, page records, norm1000 boxes, page indexes), then
    the element rules of DeepTutor's ``ConsistencyGate(strict=True)`` with its codes and details: ``vendor_leak``,
    ``category``, ``empty_content`` (blank content outside ``VISUAL_CATEGORIES``), ``bbox_shape`` / ``bbox_range``,
    and for ``display_formula`` ``formula_empty`` / ``latex_norm_unstable``. Uses ocr_serving's own copies
    (``dtshim``). Not run here: the vendor-file checks (they need the stored files) and the
    gate's warnings; DeepTutor runs the full gate server side before storing."""
    try:
        validate_ocr_pages(doc, engine=OCR_PAGES_DOC_ENGINE, page_count=page_count)
    except ValueError as exc:
        return [f"schema: {exc}"[:240]]
    problems: list[str] = []
    for page in doc["pages"]:
        problems.extend(ocr_page_problems(page))
    return problems


def ocr_page_problems(page: dict) -> list[str]:
    """The element rules of :func:`ocr_pages_problems` for one page record (already schema-checked)."""
    problems: list[str] = []
    index = page.get("page_index")

    def add(number: int, code: str, detail: str) -> None:
        problems.append(f"{code} page={index} #{number} {detail}"[:240])

    for number, element in enumerate(page.get("elements") or []):
        leaked = sorted(VENDOR_KEYS & set(element))
        if leaked:
            add(number, "vendor_leak", f"vendor keys in element: {leaked}")
        category = element.get("category")
        if not isinstance(category, str):
            add(number, "category", f"category is not a string: {type(category).__name__}")
            category = None
        elif category not in CATEGORIES:
            add(number, "category", f"unknown category {category!r}")
        content = element.get("content")
        content = content if isinstance(content, str) else ""
        if not content.strip() and category not in VISUAL_CATEGORIES:
            add(number, "empty_content", f"empty content for {category!r}")
        if element.get("bbox") is not None:
            bad = bbox_problem(element["bbox"])
            if bad:
                add(number, bad[0], bad[1])
        if category == "display_formula":
            bad = _formula_problem(content)
            if bad:
                add(number, bad[0], bad[1])
    return problems


def _is_count(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def _check_book(book: Any, expect: dict[str, PdfItem]) -> list[str]:
    if not isinstance(book, dict):
        return ["book entry is not an object"]
    sha = book.get("sha256")
    tag = f"book {str(sha)[:16]}"
    problems: list[str] = []
    item = expect.get(sha) if isinstance(sha, str) else None
    page_count = book.get("page_count")
    if not _is_count(page_count):
        return [f"{tag}: page_count missing"]
    if item is not None and item.page_count != page_count:
        problems.append(f"{tag}: page_count {page_count} differs from the input ({item.page_count})")
    doc = book.get("ocr_pages")
    if not isinstance(doc, dict):
        return problems + [f"{tag}: ocr_pages missing"]
    if (doc.get("schema") != OCR_PAGES_SCHEMA or doc.get("version") != OCR_PAGES_VERSION
            or doc.get("engine") != OCR_PAGES_DOC_ENGINE):
        problems.append(f"{tag}: ocr_pages must be schema 'ocr_pages', version 2, engine 'ovisocr'")
    try:
        for problem in ocr_pages_problems(doc, page_count=page_count):
            problems.append(f"{tag}: {problem}"[:240])
    except Exception as exc:  # noqa: BLE001 - a malformed document must be rejected, not crash the caller
        problems.append(f"{tag}: ocr_pages rejected ({type(exc).__name__})")
        return problems
    pages = doc.get("pages")
    if not isinstance(pages, list):
        return problems + [f"{tag}: ocr_pages.pages is not a list"]
    raw_items = book.get("vendor_raw")
    by_index: dict[int, dict] = {}
    if not isinstance(raw_items, list):
        problems.append(f"{tag}: vendor_raw list missing")
        raw_items = []
    for entry in raw_items:
        if not isinstance(entry, dict) or type(entry.get("page_index")) is not int:
            problems.append(f"{tag}: malformed vendor_raw entry")
            continue
        index = entry["page_index"]
        if index in by_index:
            problems.append(f"{tag}: duplicate vendor_raw for page {index}")
        by_index[index] = entry
        if entry.get("relpath") != vendor_raw_relpath(index, VENDOR_ENGINE):
            problems.append(f"{tag}: vendor_raw relpath of page {index} is not the canonical path")
        payload = entry.get("payload")
        if not isinstance(payload, dict) or payload.get("engine") != VENDOR_ENGINE:
            problems.append(f"{tag}: vendor_raw payload of page {index} must be an object with engine 'ovisocr3'")
    covered: set[int] = set()
    for page in pages:
        if not isinstance(page, dict):
            continue
        if page.get("source", "ocr") != "ocr" or page.get("engine") != VENDOR_ENGINE:
            continue
        index = page.get("page_index")
        ref = page.get("vendor_raw")
        entry = by_index.get(index)
        if not isinstance(ref, str) or entry is None:
            problems.append(f"{tag}: page {index} has no matching vendor_raw")
            continue
        covered.add(index)
        if ref != entry.get("relpath"):
            problems.append(f"{tag}: page {index} vendor_raw differs from the archived relpath")
    for index in by_index:
        if index not in covered:
            problems.append(f"{tag}: vendor_raw entry for page {index} matches no ocr page")
    status = book.get("status")
    if not isinstance(status, dict):
        problems.append(f"{tag}: status missing")
    else:
        for key in STATUS_COUNTS:
            if not _is_count(status.get(key)):
                problems.append(f"{tag}: status.{key} must be a non-negative int")
        if all(_is_count(status.get(k)) for k in ("pages", "ok_pages", "failed_pages", "manual_pages")):
            if status["pages"] != len(pages):
                problems.append(f"{tag}: status.pages {status['pages']} != {len(pages)} pages in ocr_pages")
            if status["ok_pages"] + status["failed_pages"] + status["manual_pages"] != status["pages"]:
                problems.append(f"{tag}: status counts do not add up")
        indexes = status.get("failed_page_indexes")
        if not isinstance(indexes, list) or not all(_is_count(i) for i in indexes):
            problems.append(f"{tag}: status.failed_page_indexes must be a list of page indexes")
    return problems


def validate_batch_result(result: dict, *, expected: Sequence[PdfItem]) -> list[str]:
    if not isinstance(result, dict):
        return ["result is not an object"]
    problems: list[str] = []
    if result.get("schema") != SCHEMA:
        problems.append(f"schema must be {SCHEMA!r}")
    if result.get("version") != SCHEMA_VERSION:
        problems.append(f"version must be {SCHEMA_VERSION}")
    if result.get("gpu") != config.GPU_TYPE:
        problems.append(f"gpu must be {config.GPU_TYPE!r}")
    if result.get("dt_commit") != config.DT_COMMIT:
        problems.append("dt_commit differs from the pinned commit")
    value = result.get("dt_code_fingerprint")
    if not isinstance(value, str) or not _FINGERPRINT_RE.match(value):
        problems.append("dt_code_fingerprint missing or malformed")
    books = result.get("books")
    failures = result.get("failures")
    if not isinstance(books, list) or not isinstance(failures, list):
        return problems + ["books and failures must be lists"]
    expect = {item.sha256: item for item in expected}
    seen: Counter[str] = Counter()
    for entry in books:
        if isinstance(entry, dict) and isinstance(entry.get("sha256"), str):
            seen[entry["sha256"]] += 1
    for entry in failures:
        if not isinstance(entry, dict):
            problems.append("failure entry is not an object")
            continue
        for key in ("sha256", "stage", "error"):
            if not isinstance(entry.get(key), str):
                problems.append(f"failure entry lacks a string {key!r}")
        if isinstance(entry.get("sha256"), str):
            seen[entry["sha256"]] += 1
    for sha, item in expect.items():
        if seen[sha] != 1:
            problems.append(f"{item.name}: appears {seen[sha]} times in books/failures (expected once)")
    for sha in seen:
        if sha not in expect:
            problems.append(f"unexpected book {sha[:16]}")
    for book in books:
        problems.extend(_check_book(book, expect))
    return problems


def _inside(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
        return True
    except ValueError:
        return False


def check_destination(dest: Path) -> Path:
    """Refuse destinations inside the repository, except its git-ignored ``outputs/`` directory."""
    resolved = Path(dest).expanduser().resolve()
    if _inside(resolved, REPO_ROOT) and not _inside(resolved, OUTPUTS_DIR):
        raise ValueError("refusing to write inside the repository (only outputs/ is allowed)")
    return resolved


def _atomic_write_json(target: Path, payload: Any) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(f".{target.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp")
    try:
        temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
        os.replace(temporary, target)
    finally:
        temporary.unlink(missing_ok=True)


def materialize(result: dict, dest: Path) -> dict[str, Path]:
    """Write each book's vendor payloads to ``dest/<sha16>/<relpath>``; return ``{sha256: dest/<sha16>}``."""
    root = check_destination(dest)
    out: dict[str, Path] = {}
    for book in result["books"]:
        entry_dir = root / book["sha256"][:16]
        for entry in book.get("vendor_raw") or []:
            payload = entry["payload"]
            if payload.get("engine") != VENDOR_ENGINE:
                raise ValueError("vendor payload engine must be 'ovisocr3'")
            relpath = entry["relpath"]
            if not VENDOR_RAW_RE.match(relpath):
                raise ValueError("vendor relpath does not match the archive layout")
            _atomic_write_json(entry_dir / relpath, payload)
        entry_dir.mkdir(parents=True, exist_ok=True)
        out[book["sha256"]] = entry_dir
    return out
