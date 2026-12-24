"""Re-scan runner: manifest -> plan -> OCR -> ``ocr_pages.json`` -> parse-cache import.

MIT-licensed project file. Development machine only. One run, one backend (one container),
one cross-book batch queue: a producer thread plans and renders pages ahead of the GPU and
fills batches across files; the main thread calls the backend and writes raw results; finished
files are assembled (inline, or in a worker process) and imported. Work directory::

    <work>/report.json, report.md, rescan_<timestamp>.log
    <work>/<sha16>/plan.json, book_rotation.json (only with probing), raw/pNNNN.json,
                   pages/ (temporary PNGs), ocr_pages.json, done.json
"""

from __future__ import annotations

from collections.abc import Callable
from concurrent.futures import Future, ProcessPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime
import hashlib
import inspect
import json
import logging
import math
import multiprocessing
import os
from pathlib import Path
import queue
import re
import shutil
import threading
import time
from typing import Any
import uuid

import pymupdf

from . import glyphremap, upload_refs
from .backend import PROMPT_MARKDOWN, PROMPT_STRUCTURED, FakeBackend, OcrBackend, RawResult
from .coderestore import BookFonts, book_fonts, page_rawdict, restore_code
from .geometry import ROTATIONS, unrotate_bbox
from .layerclass import book_classes
from .layerfix import BookFix
from .mathfix import SKIP_CATEGORIES, restore_math_escapes
from .planner import DEFAULT_DPI, KIND_FULL_OCR, KIND_TEXT_LAYER_FIRST, map_split_bbox, plan_pages
from .render import render_item, render_page_pixmap
from .structcheck import TARGETS as STRUCT_TARGETS
from .structcheck import book_summary, check_page, content_sha, page_rules
from .textlayer import iter_text_layer_pages

logger = logging.getLogger("scripts.rescan")

ENGINE = "ovisocr"
PDF_KINDS = (KIND_FULL_OCR, KIND_TEXT_LAYER_FIRST)
#: Bump when planner/text-layer/assembly rules change: finished books are re-assembled.
RULES_VERSION = "13e4-r1"
FAKE_MARKER = "FAKE_RUN"
#: The breaker never trips on a result set smaller than this (a retry subset or a tiny batch).
BREAKER_MIN_IMAGES = 8
#: Batches the producer renders ahead of the GPU.
RENDER_AHEAD = 2
#: More than this share of errored results in a batch trips the circuit breaker.
BREAKER_ERROR_SHARE = 0.5
#: Pages sampled for the (optional) rotation probe of a scanned book.
PROBE_PAGES = 3
#: Candidate pages inspected (per probe slot) while looking for a non-blank page.
PROBE_SCAN_LIMIT = 25
#: A non-zero rotation must beat the unrotated score by this share, else the book stays at 0.
#: OvisOCR3 reads sideways and upside-down pages almost as well as upright ones, so small
#: score differences are noise (M0 sample books: wrong rotations scored within 3 percent).
PROBE_MARGIN = 0.10
#: A render with less than this share of non-white pixels counts as blank.
BLANK_INK_RATIO = 0.002
_FENCE = re.compile(r"^```[a-zA-Z]*\s*|\s*```$")
_BACKEND_LOCK = threading.RLock()  # backend.run and backend.restart never overlap (probe vs main thread)
_MUPDF = threading.Lock()  # PyMuPDF is not thread-safe: producer and inline assembly take turns


class BackendFailure(RuntimeError):
    """The backend stays broken after a restart: the run stops."""


# ------------------------------------------------------------------- helpers


def sha16(sha256: str) -> str:
    return sha256[:16]


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp")  # unique per writer
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
    os.replace(tmp, path)


def _sha_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def parse_structured(text: str) -> list[dict[str, Any]] | None:
    """Parse a ``document_structured`` answer; ``None`` when it is not a valid element list."""
    cleaned = _FENCE.sub("", (text or "").strip())
    try:
        data = json.loads(cleaned)
    except ValueError:
        return None
    if not isinstance(data, list):
        return None
    for item in data:
        if not isinstance(item, dict) or not isinstance(item.get("category"), str):
            return None
        content = item.get("content")
        if content is not None and not isinstance(content, str):
            return None
        bbox = item.get("bbox")
        if bbox is not None and not (
            isinstance(bbox, list) and len(bbox) == 4
            and all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) for v in bbox)
        ):
            return None
    return data


def probe_score(text: str) -> float:
    """Orientation score: share of ordinary characters (letters, digits, CJK, space,
    ASCII punctuation) times the stripped output length."""
    body = text.strip()
    if not body:
        return 0.0
    valid = sum(1 for c in body if c.isalnum() or c.isspace() or (c.isascii() and c.isprintable()))
    return valid / len(body) * len(body)


def _blank(pix: pymupdf.Pixmap) -> bool:
    samples = pix.samples
    step = max(1, len(samples) // 20000)
    sampled = samples[::step]
    ink = sum(1 for b in sampled if b < 235)
    return ink / max(1, len(sampled)) < BLANK_INK_RATIO


def _mostly_errors(results: list[RawResult], total: int | None = None) -> bool:
    """More than half of ``total`` images (default: this result set) errored.

    A result set smaller than BREAKER_MIN_IMAGES never counts: a handful of poison pages must
    not stop a multi-day run.
    """
    total = len(results) if total is None else total
    if total < BREAKER_MIN_IMAGES:
        return False
    return sum(1 for r in results if r.error) > BREAKER_ERROR_SHARE * total


def call_backend(
    backend: OcrBackend, images: list[Path], prompt: str, *, judge_errors: bool = True
) -> list[RawResult]:
    """``backend.run`` with the circuit breaker, serialised behind a lock.

    A raised error, or (with ``judge_errors``) more than half of a batch of at least
    BREAKER_MIN_IMAGES images carrying worker errors, restarts the backend once (when it can
    restart) and retries the batch; a second failure raises ``BackendFailure``. Retry subsets
    are called with ``judge_errors=False``: their errors are judged against the original batch,
    which was already accepted, so a page that errors again is just marked failed.
    """
    with _BACKEND_LOCK:
        def attempt() -> tuple[list[RawResult] | None, Exception | None]:
            try:
                return backend.run(images, prompt), None
            except Exception as exc:  # noqa: BLE001 - any backend failure counts
                return None, exc

        def bad(res: list[RawResult] | None) -> bool:
            return res is None or (judge_errors and _mostly_errors(res))

        results, exc = attempt()
        if not bad(results):
            return results  # type: ignore[return-value]
        restart = getattr(backend, "restart", None)
        if restart is None:
            if results is None:
                raise BackendFailure(f"backend failed: {exc!r}") from exc
            return results
        logger.warning("backend batch failed (%s); restarting the container once", exc or "worker errors")
        try:
            restart()
        except Exception as restart_exc:  # noqa: BLE001
            raise BackendFailure(f"backend restart failed: {restart_exc!r}") from restart_exc
        results, exc = attempt()
        if bad(results):
            raise BackendFailure(f"backend still failing after a restart: {exc!r}")
        return results  # type: ignore[return-value]


# ------------------------------------------------------------------ rotation


def probe_rotation(
    pdf_path: Path, plan: list[dict[str, Any]], book_dir: Path, backend: OcrBackend
) -> tuple[int, dict[str, Any]]:
    """Whole-book rotation of a scanned book (cached in ``book_rotation.json``).

    Off by default (``run(probe_rotation=False)``): ``page.rotation`` already makes
    scanned books upright. Probe time is not part of ``seconds_per_page``.
    """
    cache = book_dir / "book_rotation.json"
    if cache.is_file():
        data = json.loads(cache.read_text(encoding="utf-8"))
        return int(data["rotation"]), data
    began = time.monotonic()
    scans = [p["page_index"] for p in plan if p["action"] == "ocr" and p["scan"]]
    chosen: list[int] = []
    probe_dir = book_dir / "probe"
    images: list[Path] = []
    labels: list[tuple[int, int]] = []
    with _MUPDF, pymupdf.open(pdf_path) as doc:
        for slot in range(PROBE_PAGES):
            if not scans:
                break
            start = int(len(scans) * (slot + 0.5) / PROBE_PAGES)
            for step in range(min(PROBE_SCAN_LIMIT, len(scans))):
                index = scans[(start + step) % len(scans)]
                if index in chosen:
                    continue
                if _blank(render_page_pixmap(doc[index], 0, dpi=40)):
                    continue
                chosen.append(index)
                break
        probe_dir.mkdir(parents=True, exist_ok=True)
        for index in chosen:
            for rotation in ROTATIONS:
                path = probe_dir / f"probe_p{index:04d}_r{rotation}.png"
                render_page_pixmap(doc[index], rotation, dpi=DEFAULT_DPI).save(path)
                images.append(path)
                labels.append((index, rotation))
    scores = {str(r): 0.0 for r in ROTATIONS}
    if images:
        results = call_backend(backend, images, PROMPT_MARKDOWN)
        for (index, rotation), result in zip(labels, results):
            if not result.error:
                scores[str(rotation)] += probe_score(result.text)
    best = max(ROTATIONS, key=lambda r: (scores[str(r)], r == 0, -r))
    if best and scores[str(best)] < scores["0"] * (1.0 + PROBE_MARGIN):
        best = 0
    data = {"rotation": best, "scores": scores, "pages": chosen, "seconds": round(time.monotonic() - began, 2)}
    _write_json(cache, data)
    shutil.rmtree(probe_dir, ignore_errors=True)
    return best, data


# ----------------------------------------------------------------- raw / plan


def _halves(item: dict[str, Any]) -> list[str]:
    return ["left", "right"] if item["split"] == "vertical" else ["full"]


def _raw_path(book_dir: Path, page_index: int) -> Path:
    return book_dir / "raw" / f"p{page_index:04d}.json"


_FINGERPRINT_MODULES = ("textlayer", "planner", "geometry", "render", "mathfix", "layerclass", "coderestore",
                        "layerfix", "structcheck", "glyphremap")
#: crop re-recognition results written by ``rescan structfix`` (consumed at assembly)
STRUCTFIX_RESULTS = Path("raw") / "vendor" / "structfix" / "results.json"


def code_fingerprint() -> str:
    """Hash of the source that shapes the output: text layer, planner, geometry, render and the
    assembly parts of this module. A change invalidates every ``done.json``."""
    import importlib

    digest = hashlib.sha256()
    for name in _FINGERPRINT_MODULES:
        module = importlib.import_module(f"{__package__}.{name}")
        digest.update(inspect.getsource(module).encode())
    for func in (assemble_file, _ocr_page_record, _restore_code_page, _layerfix_extract, _layerfix_page,
                 _layerfix_finish, _structcheck_rules, _structcheck_page, _structcheck_finish, _structfix_results,
                 _structfix_sha, _accepted_marks, _structfix_backfill,
                 _ocr_fingerprint, _target_boxes, _remap_keys, _remap_view, _remap_learn, _remap_recheck,
                 parse_structured, _halves):
        digest.update(inspect.getsource(func).encode())
    return digest.hexdigest()


def _plan_sha(plan: list[dict[str, Any]]) -> str:
    return _sha_bytes(json.dumps(plan, sort_keys=True).encode())


def _raw_fingerprint(book_dir: Path, structfix_sha: str | None = None) -> str:
    """Hash of the raw pages and the stored structfix results. ``structfix_sha``: the results as read by the
    assembly (a file rewritten while a book was assembling then mismatches and the book is assembled again)."""
    rows = []
    for path in sorted((book_dir / "raw").glob("p*.json")):
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except ValueError:
            rows.append(f"{path.name}:corrupt")
            continue
        halves = raw.get("halves") or {}
        text_sha = _sha_bytes("\x00".join(str(halves[h].get("text")) for h in sorted(halves)).encode())[:16]
        rows.append(f"{path.name}:{raw.get('status')}:{raw.get('rotation')}:{raw.get('split')}:"
                    f"{bool(raw.get('retryable'))}:{text_sha}")
    structfix = book_dir / STRUCTFIX_RESULTS
    if structfix_sha is None and structfix.is_file():  # new structfix candidates re-assemble the book
        structfix_sha = _structfix_sha(structfix.read_bytes())
    if structfix_sha:
        rows.append(f"structfix:{structfix_sha}")
    return _sha_bytes("\n".join(rows).encode())


#: --retry-failed / --retry-repaired / retryable pages are re-OCR'd at most this many times (raw["retries"]).
RETRY_CAP = 2


def _wants_retry(raw: dict[str, Any], retry_failed: bool, retry_repaired: bool, ignore_cap: bool) -> bool:
    if raw.get("status") == "ok":
        wanted = retry_repaired and bool((raw.get("repair") or {}).get("lossy"))
    else:
        wanted = bool(raw.get("retryable")) or retry_failed
    return wanted and (ignore_cap or int(raw.get("retries") or 0) < RETRY_CAP)


def _needs_ocr(book_dir: Path, item: dict[str, Any], retry_failed: bool, retry_repaired: bool = False,
               ignore_cap: bool = False) -> bool:
    path = _raw_path(book_dir, item["page_index"])
    if not path.is_file():
        return True
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except ValueError:
        return True
    if raw.get("rotation") != item["rotation"] or raw.get("split") != item["split"]:
        return True  # raw result was made for another plan
    return _wants_retry(raw, retry_failed, retry_repaired, ignore_cap)


def _ocr_page_record(item: dict[str, Any], raw: dict[str, Any], width: int, height: int) -> dict[str, Any]:
    elements: list[dict[str, Any]] = []
    restored = 0
    for half in _halves(item):
        parsed = parse_structured(raw["halves"][half]["text"]) or []
        for element in parsed:
            content, n = element.get("content") or "", 0
            if element["category"] not in SKIP_CATEGORIES:
                content, n = restore_math_escapes(content)
            restored += n
            out: dict[str, Any] = {"category": element["category"], "content": content}
            if isinstance(element.get("structure_issue"), str):
                out["structure_issue"] = element["structure_issue"]  # e.g. matrix_flattened, passed through
            bbox = element.get("bbox")
            if bbox is not None:
                box = [float(v) for v in bbox]
                if half != "full":
                    box = map_split_bbox(box, half)
                box = unrotate_bbox(box, int(item["rotation"]))
                out["bbox"] = [round(min(max(v, 0.0), 1000.0), 1) for v in box]
            elements.append(out)
    record = {
        "page_index": item["page_index"], "image_width": width, "image_height": height,
        "bbox_space": "norm1000", "source": "ocr", "elements": elements,
    }
    if isinstance(raw.get("engine"), str) and raw["engine"]:
        record["engine"] = raw["engine"]  # provenance of a fallback engine (e.g. paddleocr-vl-1.6)
    if restored:
        record["math_escapes_restored"] = restored  # audit: LaTeX commands rebuilt from JSON control characters
    return record


def _restore_code_page(record: dict[str, Any], page: pymupdf.Page, fonts: BookFonts | None, error: str | None,
                       data: dict[str, Any] | None = None) -> None:
    """On a born-digital page, OCR elements lying on code regions of the text layer take the layer text.

    ``fonts`` is ``None`` (with ``error`` set) when the book's font analysis failed: the page keeps its OCR and
    records the error."""
    if fonts is None:
        record["code_restore_error"] = error or "book fonts unavailable"
        return
    try:
        result = restore_code(page, record["elements"], fonts, data)
    except Exception as exc:  # noqa: BLE001 - a restore bug must not lose the page
        record["code_restore_error"] = f"{type(exc).__name__}: {exc}"[:200]
        return
    if result.replaced or result.regions or result.skipped:
        record["code_restored"] = result.replaced  # audit: elements replaced from the text layer (content_ocr keeps the OCR text)
        record["code_regions"] = result.regions
    if result.skipped:
        record["code_skipped"] = result.skipped  # audit: elements kept as OCR because they read as pseudocode


def _layerfix_extract(record: dict[str, Any], page: pymupdf.Page,
                      data: dict[str, Any] | None) -> tuple[list[Any], list[str]] | None:
    """The page's layer glyphs (PyMuPDF work, under the lock). An error leaves the page's OCR as it is."""
    try:
        return BookFix.extract(page, data if data is not None else page_rawdict(page))
    except Exception as exc:  # noqa: BLE001 - a layerfix bug must not lose the page or the book
        record["layerfix_error"] = f"{type(exc).__name__}: {exc}"[:200]
        return None


def _layerfix_page(fix: BookFix, record: dict[str, Any], layer: tuple[list[Any], list[str]] | None) -> None:
    """Layer fix pass 1 on a born-digital page (after code restore; pure Python, outside the lock)."""
    if layer is None:
        return
    try:
        fix.analyze(record, *layer)
    except Exception as exc:  # noqa: BLE001 - a layerfix bug must not lose the page or the book
        record["layerfix_error"] = f"{type(exc).__name__}: {exc}"[:200]


def _layerfix_finish(fix: BookFix, report: dict[str, Any]) -> None:
    """Layer fix pass 2: book-level decisions and edits; the book summary goes into the report."""
    try:
        report["layerfix"] = fix.finish()
    except Exception as exc:  # noqa: BLE001
        report["layerfix"] = {"error": f"{type(exc).__name__}: {exc}"[:200]}


#: the durable "repaired before" marker that assembly stamps on a structfix item when it applies one
#: of its candidates, and the results-level flag of the one-time backfill from the previous assembly. Both are
#: assembly bookkeeping: the raw fingerprint ignores them (writing them never re-assembles a book).
ACCEPTED_MARK = "accepted_by"
BACKFILL_MARK = "accepted_backfilled"


def _structfix_sha(blob: bytes) -> str:
    """sha of the structfix results without the assembly's own markers (bytes sha when the file is broken)."""
    try:
        data = json.loads(blob.decode("utf-8"))
        data.pop(BACKFILL_MARK, None)
        for item in (data.get("items") or {}).values():
            item.pop(ACCEPTED_MARK, None)
        return _sha_bytes(json.dumps(data, sort_keys=True, ensure_ascii=False).encode())
    except (ValueError, AttributeError, TypeError):
        return _sha_bytes(blob)


def _structfix_results(book_dir: Path) -> tuple[dict[int, dict[str, Any]], str | None, str | None,
                                                dict[str, Any] | None]:
    """Stored structfix items per page (``{page: {element index: item}}``), the read error (a broken file is
    ignored and recorded), the sha of what was read (for the raw fingerprint) and the parsed file (the items are
    the same objects)."""
    path = book_dir / STRUCTFIX_RESULTS
    if not path.is_file():
        return {}, None, None, None
    blob = path.read_bytes()
    sha = _structfix_sha(blob)
    try:
        data = json.loads(blob.decode("utf-8"))
        out: dict[int, dict[str, Any]] = {}
        for item in data["items"].values():
            out.setdefault(int(item["page"]), {})[str(int(item["element"]))] = item
        return out, None, sha, data
    except (ValueError, KeyError, TypeError, AttributeError) as exc:
        return {}, f"{type(exc).__name__}: {exc}"[:200], sha, None


def _accepted_marks(pages: list[dict[str, Any]], structfixes: dict[int, dict[str, Any]], overwrite: bool) -> int:
    """Stamp ``accepted_by`` on the stored item of every element whose structfix candidate is applied in ``pages``
    (an assembled ``ocr_pages``). ``overwrite``: False only adds missing marks (the backfill). Returns the count of
    items changed."""
    changed = 0
    for rec in pages:
        items = structfixes.get(rec.get("page_index"), {})
        if not items:
            continue
        for n, e in enumerate(rec.get("elements") or []):
            fx = e.get("structfix") or {}
            item = items.get(str(n))
            if not fx.get("accepted") or item is None:
                continue
            if item.get("content_sha") != content_sha(e.get("content_ocr") or ""):
                continue
            mark = {"variant": fx.get("variant"), "round": fx.get("round")}
            if item.get(ACCEPTED_MARK) == mark or (not overwrite and ACCEPTED_MARK in item):
                continue
            item[ACCEPTED_MARK] = mark
            changed += 1
    return changed


def _structfix_backfill(book_dir: Path, structfixes: dict[int, dict[str, Any]], data: dict[str, Any] | None) -> bool:
    """One-time migration: marks from the previous assembly's ``ocr_pages.json`` (an element counts as repaired
    before only if that assembly actually applied a candidate). True when the results need to be written."""
    if data is None or data.get(BACKFILL_MARK) or not structfixes:
        return False
    data[BACKFILL_MARK] = True
    try:
        previous = json.loads((book_dir / "ocr_pages.json").read_text(encoding="utf-8"))["pages"]
    except (OSError, ValueError, KeyError, TypeError):
        return True
    _accepted_marks(previous, structfixes, overwrite=False)
    return True


def _structfix_write(book_dir: Path, data: dict[str, Any]) -> None:
    path = book_dir / STRUCTFIX_RESULTS
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=1, sort_keys=True), encoding="utf-8")
    tmp.replace(path)


def _structcheck_rules(record: dict[str, Any], page: pymupdf.Page) -> tuple[bool, list[Any] | None]:
    """The page's thin rules (PyMuPDF work, under the lock). ``(False, None)`` when the page has no
    target or the extraction failed (recorded); ``(True, None)`` when the cost guard tripped."""
    if not any(e.get("category") in STRUCT_TARGETS and e.get("bbox") is not None for e in record["elements"]):
        return False, None
    try:
        return True, page_rules(page)
    except Exception as exc:  # noqa: BLE001 - a structcheck bug must not lose the page or the book
        record["structure_check_error"] = f"{type(exc).__name__}: {exc}"[:200]
        return False, None


def _structcheck_page(record: dict[str, Any], layer: tuple[list[Any], list[str]] | None,
                      rules: tuple[bool, list[Any] | None], fixes: dict[str, Any] | None) -> None:
    """Structure check on a born-digital page (after layerfix pass 1; pure Python, outside the lock): classify the
    targets and apply stored structfix candidates that pass the gate."""
    wanted, bars = rules
    if not wanted:
        return
    try:
        check_page(record, layer[0] if layer is not None else None, bars, fixes)
    except Exception as exc:  # noqa: BLE001 - a structcheck bug must not lose the page or the book
        record["structure_check_error"] = f"{type(exc).__name__}: {exc}"[:200]


def _structcheck_finish(pages: list[dict[str, Any]], page_count: int, report: dict[str, Any],
                        fixes_error: str | None) -> None:
    """Book summary (``report["structure"]``) and the record-only height heuristic on other pages."""
    try:
        report["structure"] = book_summary(pages, page_count)
    except Exception as exc:  # noqa: BLE001
        report["structure"] = {"error": f"{type(exc).__name__}: {exc}"[:200]}
    if fixes_error:
        report["structure"]["structfix_error"] = fixes_error


def _ocr_fingerprint(raws: dict[int, dict[str, Any]]) -> str:
    """Hash of the OCR text the glyph remap learns from (part of its cache key)."""
    rows = []
    for index in sorted(raws):
        raw = raws[index]
        halves = raw.get("halves") or {}
        text = "\x00".join(str((halves[h] or {}).get("text")) for h in sorted(halves))
        rows.append(f"{index}:{raw.get('status')}:{raw.get('rotation')}:{raw.get('split')}:{_sha_bytes(text.encode())}")
    return _sha_bytes("\n".join(rows).encode())


def expected_remap_key(entry: dict[str, Any], book_dir: Path) -> str:
    """The glyph remap cache key an assembly of this book would use now (for the offline structfix warning)."""
    plan = json.loads((Path(book_dir) / "plan.json").read_text(encoding="utf-8"))
    raws = {p["page_index"]: json.loads(_raw_path(Path(book_dir), p["page_index"]).read_text(encoding="utf-8"))
            for p in plan if p["action"] == "ocr" and _raw_path(Path(book_dir), p["page_index"]).is_file()}
    return glyphremap.cache_key(entry["sha256"], RULES_VERSION, code_fingerprint(), _ocr_fingerprint(raws))


def _target_boxes(record: dict[str, Any]) -> list[list[float]]:
    return [[float(v) for v in e["bbox"]] for e in record["elements"]
            if e.get("category") in STRUCT_TARGETS and e.get("bbox") is not None]


def _remap_keys(index: int, record: dict[str, Any], page: pymupdf.Page, data: dict[str, Any] | None,
                layer: tuple[list[Any], list[str]] | None, rules: tuple[bool, list[Any] | None],
                remap: glyphremap.BookRemap | None, collector: glyphremap.Collector | None) -> Any:
    """Glyph remap, PyMuPDF part (under the lock): the page's glyph keys when the structure view (cached remap) or
    the remap learning needs them. A failure of the view is recorded on the page; a failure of the learning
    disables it for the book (``collector.error``)."""
    if layer is None or data is None:
        return None
    if remap is not None:
        if not (rules[0] and remap.needs(layer[0], _target_boxes(record))):
            return None
        try:
            return glyphremap.page_keys(page, data)
        except Exception as exc:  # noqa: BLE001 - the page is checked against its original layer
            record["structure_check_remap_error"] = f"{type(exc).__name__}: {exc}"[:200]
            return None
    if collector is not None and collector.error is None:
        try:
            if collector.page_needs_keys(index, layer[0]):
                return glyphremap.page_keys(page, data)
        except Exception as exc:  # noqa: BLE001
            collector.error = f"{type(exc).__name__}: {exc}"[:200]
    return None


def _remap_view(index: int, record: dict[str, Any], layer: tuple[list[Any], list[str]] | None, keyed: Any,
                rules: tuple[bool, list[Any] | None], remap: glyphremap.BookRemap | None,
                collector: glyphremap.Collector | None,
                recheck: dict[int, Any]) -> tuple[list[Any], list[str]] | None:
    """Glyph remap (outside the lock): the layer the structure check reads. With a cached remap, the remapped view of
    the glyphs (``layerfix`` keeps the originals); while learning, the original layer (the page is checked again
    after the book pass if its targets touch a remapped font) and the page's evidence goes to the collector."""
    if layer is None:
        return None
    if remap is not None:
        if keyed is None:
            return layer
        try:
            view, changed = remap.view(layer[0], keyed[0])
        except Exception as exc:  # noqa: BLE001
            record["structure_check_remap_error"] = f"{type(exc).__name__}: {exc}"[:200]
            return layer
        if changed:
            record["structure_check_remapped"] = changed
        return view, layer[1]
    if collector is None:
        return layer
    if rules[0]:
        boxes = _target_boxes(record)
        fids = {g.fid for g in layer[0]
                if any(b[0] - 2 <= g.cx <= b[2] + 2 and b[1] - 2 <= g.cy <= b[3] + 2 for b in boxes)}
        snapshot = {n: dict(e) for n, e in enumerate(record["elements"]) if e.get("category") in STRUCT_TARGETS}
        recheck[index] = (frozenset(fids), snapshot, rules)
    if keyed is not None and collector.error is None:
        try:
            collector.observe(index, record["elements"], layer[0], keyed)
        except Exception as exc:  # noqa: BLE001
            collector.error = f"{type(exc).__name__}: {exc}"[:200]
    return layer


def _pre_check_elements(record: dict[str, Any], snapshot: dict[int, dict[str, Any]] | None) -> list[dict[str, Any]]:
    elements = list(record["elements"])
    for n, e in (snapshot or {}).items():
        elements[n] = e
    return elements


def _remap_learn(collector: glyphremap.Collector, fix: BookFix, doc: pymupdf.Document,
                 records: dict[int, dict[str, Any]], recheck: dict[int, Any]) -> glyphremap.BookRemap:
    """Glyph remap, end of the book pass: the pages whose fonts turned unhealthy only later, method B inputs, the rounds."""
    health = {fid: fix.font_health(fid) for fid in fix.font_glyphs}
    unhealthy = {fid for fid, reason in health.items() if reason in glyphremap.UNHEALTHY}
    for index, only in sorted(collector.missed_pages(unhealthy).items()):
        with _MUPDF:
            page = doc[index]
            data = page_rawdict(page)
            glyphs = BookFix.extract(page, data)[0]
            keyed = glyphremap.page_keys(page, data)
            page = data = None
        snapshot = recheck.get(index, (None, None, None))[1]
        collector.observe(index, _pre_check_elements(records[index], snapshot), glyphs, keyed, only=only)
    plain, t3 = collector.program_xrefs(unhealthy)
    programs, type3 = glyphremap.read_programs(doc, plain, t3, _MUPDF)
    return collector.learn(health, programs, type3)


def _remap_recheck(index: int, record: dict[str, Any], doc: pymupdf.Document, remap: glyphremap.BookRemap,
                   item: Any, fixes: dict[str, Any] | None) -> bool:
    """Glyph remap: check a page again against the remapped view, from its pre-check state (as a cache hit would).
    False when the page's targets touch no remapped font."""
    fids, snapshot, rules = item
    if not fids & remap.fids:
        return False
    try:
        with _MUPDF:
            page = doc[index]
            data = page_rawdict(page)
            layer = BookFix.extract(page, data)
            keyed = glyphremap.page_keys(page, data) if remap.needs(layer[0], _target_boxes(record)) else None
            page = data = None
    except Exception as exc:  # noqa: BLE001 - the page keeps its check against the original layer
        record["structure_check_remap_error"] = f"{type(exc).__name__}: {exc}"[:200]
        return False
    for n, e in snapshot.items():
        record["elements"][n] = e
    for k in ("structure_check_counts", "structure_check_error"):
        record.pop(k, None)
    view = _remap_view(index, record, layer, keyed, rules, remap, None, {})
    _structcheck_page(record, view, rules, fixes)
    return True


def _engine_version() -> str:
    # a constant equal to DeepTutor's ``get_parser("ovisocr")`` signature engine_version
    # (OvisOcrConfig model_id@model_revision); DeepTutor is not importable here. Not part of code_fingerprint.
    return "ovisocr3:ATH-MaaS/OvisOCR3@17f255e2c8ae6d18d5d5edb0a474bd4ed39aef90"


# ------------------------------------------------------------------ assembly


def assemble_file(
    entry: dict[str, Any], pdf_path: str, work_dir: str, base: dict[str, Any],
    cache_root: str | None, force_import: bool,
) -> dict[str, Any]:
    """Build, validate and import ``ocr_pages.json`` for a file whose OCR is complete.

    Module-level and picklable: it also runs in a worker process.
    """
    began = time.monotonic()
    pdf = Path(pdf_path)
    book_dir = Path(work_dir) / sha16(entry["sha256"])
    plan = json.loads((book_dir / "plan.json").read_text(encoding="utf-8"))
    report = dict(base)
    ocr_items = [p for p in plan if p["action"] == "ocr"]
    failed: list[dict[str, Any]] = []
    fallback_pages: list[int] = []
    raws: dict[int, dict[str, Any]] = {}
    for item in ocr_items:
        raw = json.loads(_raw_path(book_dir, item["page_index"]).read_text(encoding="utf-8"))
        raws[item["page_index"]] = raw
        if raw["status"] != "ok":
            fallback = "empty" if item["scan"] else "text_layer"
            failed.append({"page_index": item["page_index"], "reason": raw["reason"], "fallback": fallback})
            if fallback == "text_layer":
                fallback_pages.append(item["page_index"])
    failed_index = {f["page_index"]: f for f in failed}
    layer_classes: dict[int, str] = {}
    fonts: BookFonts | None = None
    fonts_error: str | None = None
    fonts_done = False
    layer_wanted = [p["page_index"] for p in plan if p["action"] == "text_layer"] + fallback_pages
    pages: list[dict[str, Any]] = []
    fix = BookFix()
    structfixes, structfix_error, structfix_sha, structfix_data = _structfix_results(book_dir)
    structfix_dirty = _structfix_backfill(book_dir, structfixes, structfix_data)
    # glyph remap of unhealthy fonts for the structure check (cached per book, else learned in this loop)
    remap: glyphremap.BookRemap | None = None
    collector: glyphremap.Collector | None = None
    recheck: dict[int, Any] = {}
    remap_info: dict[str, Any] = {}
    try:
        remap_key = glyphremap.cache_key(entry["sha256"], RULES_VERSION, code_fingerprint(), _ocr_fingerprint(raws))
        remap = glyphremap.load(book_dir, remap_key)
        remap_info["cache"] = "hit" if remap is not None else "miss"
        collector = glyphremap.Collector() if remap is None else None
    except Exception as exc:  # noqa: BLE001 - the book is checked against its original layer
        remap_info["error"] = f"{type(exc).__name__}: {exc}"[:200]
    with _MUPDF:
        # classify only the OCR pages that can be restored (all PyMuPDF calls run under the lock)
        restorable = [p["page_index"] for p in ocr_items if p["page_index"] not in failed_index]
        if restorable:
            layer_classes = book_classes(pdf, book_dir, entry["sha256"], restorable, page_count=len(plan))
        layer = {r["page_index"]: r for r in iter_text_layer_pages(pdf, layer_wanted)} if layer_wanted else {}
        doc = pymupdf.open(pdf)
    try:
        for item in plan:
            index = item["page_index"]
            if item["action"] == "text_layer" or failed_index.get(index, {}).get("fallback") == "text_layer":
                pages.append(layer[index])
                fix.add_corpus([e.get("content") or "" for e in layer[index].get("elements") or []])
                continue
            glyphs = keyed = None
            rules: tuple[bool, list[Any] | None] = (False, None)
            with _MUPDF:  # the PyMuPDF part of one page; the layerfix analysis runs after the lock is released
                rect = doc[index].rect
                width, height = round(rect.width * DEFAULT_DPI / 72.0), round(rect.height * DEFAULT_DPI / 72.0)
                if index in failed_index:  # scan page without a text layer: keep an empty record
                    record = {"page_index": index, "image_width": width, "image_height": height,
                              "bbox_space": "norm1000", "source": "ocr", "elements": []}
                else:
                    record = _ocr_page_record(item, raws[index], width, height)
                    layer_class = layer_classes.get(index, "none")
                    if layer_class != "none":
                        record["layer_class"] = layer_class
                    if layer_class == "born_digital" and record["elements"]:
                        if not fonts_done:
                            fonts_done = True
                            try:
                                fonts = book_fonts(doc)
                            except Exception as exc:  # noqa: BLE001 - the book is still assembled
                                fonts_error = f"book_fonts {type(exc).__name__}: {exc}"[:200]
                        page = doc[index]
                        try:
                            data = page_rawdict(page)  # one extraction for code restore and layerfix
                        except Exception:  # noqa: BLE001 - both steps fall back to their own handling
                            data = None
                        _restore_code_page(record, page, fonts, fonts_error, data)
                        glyphs = _layerfix_extract(record, page, data)
                        rules = _structcheck_rules(record, page)
                        keyed = _remap_keys(index, record, page, data, glyphs, rules, remap, collector)
                        page = data = None  # PyMuPDF objects are released under the lock
            _layerfix_page(fix, record, glyphs)
            if glyphs is not None:
                glyphs = _remap_view(index, record, glyphs, keyed, rules, remap, collector, recheck)
            _structcheck_page(record, glyphs, rules, structfixes.get(index))
            pages.append(record)
        if collector is not None:
            if collector.error is None:
                try:
                    remap = _remap_learn(collector, fix, doc, {r["page_index"]: r for r in pages}, recheck)
                    glyphremap.save(book_dir, remap_key, remap, RULES_VERSION)
                except Exception as exc:  # noqa: BLE001 - the in-loop checks (original layer) stand
                    remap = None
                    remap_info["error"] = f"{type(exc).__name__}: {exc}"[:200]
            else:
                remap_info["error"] = collector.error
            if remap is None:  # no stale cache that looks valid (offline structfix would read it)
                (book_dir / glyphremap.CACHE_NAME).unlink(missing_ok=True)
                logger.warning("glyph remap not learned for %s: %s", book_dir.name, remap_info.get("error"))
            collector = None
            if remap is not None:
                by_index = {r["page_index"]: r for r in pages}
                remap_info["rechecked_pages"] = sum(
                    _remap_recheck(index, by_index[index], doc, remap, item, structfixes.get(index))
                    for index, item in sorted(recheck.items()))
            recheck = {}
    finally:
        with _MUPDF:
            doc.close()
    _layerfix_finish(fix, report)
    if structfix_data is not None:  # durable marks of the repairs applied in this assembly
        structfix_dirty |= _accepted_marks(pages, structfixes, overwrite=True) > 0
        if structfix_dirty:
            _structfix_write(book_dir, structfix_data)
    if remap is not None:
        remap_info.update(remap.summary)
    remap_info["pages_remapped"] = sum(1 for r in pages if r.get("structure_check_remapped"))
    remap_info["glyphs_remapped"] = sum(int(r.get("structure_check_remapped") or 0) for r in pages)
    report["glyph_remap"] = remap_info
    _structcheck_finish(pages, len(plan), report, structfix_error)
    payload = {
        "schema": "ocr_pages", "version": 1, "engine": ENGINE, "engine_version": _engine_version(),
        "pages": pages,
    }
    from deeptutor.services.rag.tm_blocks.ocr_adapters import validate_ocr_pages

    validate_ocr_pages(payload, engine=ENGINE, page_count=len(plan))
    out_path = book_dir / "ocr_pages.json"
    _write_json(out_path, payload)
    report["failed_pages"] = failed
    report["ocr_pages_path"] = str(out_path)
    report["ocr_pages_sha256"] = _sha_bytes(out_path.read_bytes())
    report["source_sha256"] = entry["sha256"]
    report.update(imported=False, import_status=None, signature=None, cache_dir=None)
    if cache_root is not None:
        from scripts.import_ocr_cache import import_ocr_cache

        result = import_ocr_cache(pdf, out_path, Path(cache_root), force=force_import)
        report["import_status"] = result.get("status")
        report["imported"] = result.get("status") in ("imported", "already_exists")
        report["signature"] = result.get("signature")
        report["cache_dir"] = result.get("cache_dir")
        if result.get("status") == "failed":
            report["import_error"] = result.get("error")
    report["assemble_seconds"] = round(time.monotonic() - began, 2)
    done = {
        "rules_version": RULES_VERSION, "code_sha256": code_fingerprint(), "plan_sha256": _plan_sha(plan),
        "raw_fingerprint": _raw_fingerprint(book_dir, structfix_sha or ""),
        "ocr_pages_sha256": report["ocr_pages_sha256"],
        "cache_root": cache_root, "import_status": report["import_status"],
        "signature": report["signature"], "cache_dir": report["cache_dir"], "report": report,
    }
    _write_json(book_dir / "done.json", done)
    return report


def _done_report(book_dir: Path, plan: list[dict[str, Any]], cache_root: Path | None,
                 force_import: bool, retry_failed: bool, retry_repaired: bool = False,
                 ignore_retryable: bool = False, ignore_cap: bool = False) -> dict[str, Any] | None:
    """The stored report when ``done.json`` still describes this book, else ``None``.

    ``ignore_retryable`` (assemble-only) accepts a book whose raw pages are still retryable."""
    path = book_dir / "done.json"
    if force_import or not path.is_file():
        return None
    try:
        done = json.loads(path.read_text(encoding="utf-8"))
        pages_path = book_dir / "ocr_pages.json"
        if (
            done["rules_version"] != RULES_VERSION
            or done.get("code_sha256") != code_fingerprint()
            or done["plan_sha256"] != _plan_sha(plan)
            or not pages_path.is_file()
            or _sha_bytes(pages_path.read_bytes()) != done["ocr_pages_sha256"]
            or done["raw_fingerprint"] != _raw_fingerprint(book_dir)
        ):
            return None
        if cache_root is not None and (
            done["cache_root"] != str(cache_root) or done["import_status"] not in ("imported", "already_exists")
        ):
            return None
        report = dict(done["report"])
    except (KeyError, ValueError, OSError):
        return None
    if retry_failed and report.get("failed_pages"):
        return None
    if ignore_retryable:
        return report
    for raw_file in (book_dir / "raw").glob("p*.json"):
        raw = json.loads(raw_file.read_text(encoding="utf-8"))
        if _wants_retry(raw, False, retry_repaired, ignore_cap):
            return None
    return report


# ------------------------------------------------------------------ pipeline


@dataclass
class _Ctx:
    entry: dict[str, Any]
    pdf: Path
    book_dir: Path
    report: dict[str, Any]
    remaining: int = 0
    started: float = field(default_factory=time.monotonic)
    backend_seconds: float = 0.0


@dataclass
class _Unit:
    ctx: _Ctx
    item: dict[str, Any]
    paths: list[Path]


def _base_report(entry: dict[str, Any], plan: list[dict[str, Any]], rotation: int,
                 probe_seconds: float, dry_run: bool) -> dict[str, Any]:
    """The per-file report skeleton that ``assemble_file`` completes."""
    ocr_items = [p for p in plan if p["action"] == "ocr"]
    return {
        "sha256": entry["sha256"], "sha16": sha16(entry["sha256"]), "source_path": entry["source_path"],
        "kind": entry["kind"],
        "pages": len(plan), "ocr_pages": len(ocr_items), "text_layer_pages": len(plan) - len(ocr_items),
        "split_pages": sum(1 for p in plan if p["split"] == "vertical"), "book_rotation": rotation,
        "probe_seconds": round(probe_seconds, 2), "failed_pages": [], "imported": False,
        "import_status": None, "signature": None, "cache_dir": None, "source_sha256": entry["sha256"],
        "ocr_pages_sha256": None, "error": None, "skipped_done": False, "dry_run": dry_run,
        "ocr_pages_run": 0, "backend_seconds": 0.0,
    }


def _prepare(entry: dict[str, Any], source_root: Path, work_dir: Path, backend: OcrBackend, opts: dict[str, Any]):
    """Plan one file. Returns ``(ctx, pending items)`` or ``(None, finished report)``."""
    started = time.monotonic()
    key = sha16(entry["sha256"])
    book_dir = work_dir / key
    book_dir.mkdir(parents=True, exist_ok=True)
    pdf = Path(source_root) / entry["source_path"]
    kind = entry["kind"]
    with _MUPDF:
        plan = plan_pages(pdf, kind)
    rotation, probe_seconds = 0, 0.0
    if opts["probe_rotation"] and any(p["action"] == "ocr" and p["scan"] for p in plan):
        if (book_dir / "book_rotation.json").is_file() or not opts["dry_run"]:
            rotation, probe = probe_rotation(pdf, plan, book_dir, backend)
            probe_seconds = float(probe.get("seconds") or 0.0)
            if rotation:
                with _MUPDF:
                    plan = plan_pages(pdf, kind, book_rotation=rotation)
    _write_json(book_dir / "plan.json", plan)
    ocr_items = [p for p in plan if p["action"] == "ocr"]
    base = _base_report(entry, plan, rotation, probe_seconds, opts["dry_run"])
    if opts["dry_run"]:
        base["ocr_images"] = sum(len(_halves(p)) for p in ocr_items)
        base["seconds"] = round(time.monotonic() - started, 2)
        return None, base
    stored = _done_report(book_dir, plan, opts["cache_root"], opts["force_import"], opts["retry_failed"],
                         opts.get("retry_repaired", False),
                         ignore_cap=opts.get("ignore_retry_cap", False))
    if stored is not None:
        stored.update(skipped_done=True, seconds=round(time.monotonic() - started, 2), ocr_pages_run=0,
                      backend_seconds=0.0)
        return None, stored
    pending = [p for p in ocr_items if _needs_ocr(book_dir, p, opts["retry_failed"], opts.get("retry_repaired", False),
                                             opts.get("ignore_retry_cap", False))]
    shutil.rmtree(book_dir / "pages", ignore_errors=True)
    ctx = _Ctx(entry=entry, pdf=pdf, book_dir=book_dir, report=base, remaining=len(pending))
    return ctx, pending


def _produce(entries, source_root, work_dir, backend, opts, out: queue.Queue, stop: threading.Event) -> None:
    """Producer thread: plan, render ahead and fill cross-file batches."""
    batch: list[_Unit] = []
    weight = 0

    def put(message: tuple) -> bool:
        while not stop.is_set():
            try:
                out.put(message, timeout=0.5)
                return True
            except queue.Full:
                continue
        return False

    try:
        for entry in entries:
            if stop.is_set():
                return
            try:
                ctx, pending = _prepare(entry, source_root, work_dir, backend, opts)
            except BackendFailure:
                raise
            except Exception as exc:  # noqa: BLE001 - one bad file must not stop the run
                logger.exception("planning failed for %s", entry["source_path"])
                put(("error", entry, f"{type(exc).__name__}: {exc}"))
                continue
            if ctx is None:
                put(("report", pending))
                continue
            put(("file", ctx))
            if not pending:
                put(("ready", ctx))
                continue
            doc = None
            try:
                with _MUPDF:
                    doc = pymupdf.open(ctx.pdf)
                for item in pending:
                    with _MUPDF:
                        paths = render_item(doc, item, ctx.book_dir / "pages", dpi=DEFAULT_DPI)
                    batch.append(_Unit(ctx, item, paths))
                    weight += len(paths)
                    if weight >= opts["batch_size"]:
                        if not put(("batch", batch)):
                            return
                        batch, weight = [], 0
            except Exception as exc:  # noqa: BLE001
                logger.exception("rendering failed for %s", entry["source_path"])
                for unit in [u for u in batch if u.ctx is ctx]:  # not yet handed to the main thread
                    for path in unit.paths:
                        path.unlink(missing_ok=True)
                batch = [u for u in batch if u.ctx is not ctx]
                weight = sum(len(u.paths) for u in batch)
                put(("render_error", ctx, f"{type(exc).__name__}: {exc}"))
            finally:
                if doc is not None:
                    with _MUPDF:
                        doc.close()
        if batch:
            put(("batch", batch))
    except BackendFailure as exc:
        put(("stop", str(exc)))
        return
    finally:
        put(("end",))


def _process_batch(batch: list[_Unit], backend: OcrBackend) -> tuple[float, int]:
    """OCR one cross-file batch (retry-once for invalid images) and write the raw records."""
    sampling = sampling_info(backend)
    keys = [(u, half) for u in batch for half in _halves(u.item)]
    paths = {(id(u), half): u.paths[i] for u in batch for i, half in enumerate(_halves(u.item))}
    order = [paths[(id(u), half)] for u, half in keys]
    began = time.monotonic()
    results = {(id(u), half): r for (u, half), r in zip(keys, call_backend(backend, order, PROMPT_STRUCTURED))}
    attempts = {k: 1 for k in results}
    bad = [k for k, r in results.items() if r.error or parse_structured(r.text) is None]
    if bad:
        for key, result in zip(bad, call_backend(backend, [paths[k] for k in bad], PROMPT_STRUCTURED,
                                                  judge_errors=False)):
            results[key] = result
            attempts[key] = 2
    seconds = time.monotonic() - began
    tokens = 0
    per_page = seconds / max(1, len(batch))
    for unit in batch:
        index = unit.item["page_index"]
        halves: dict[str, Any] = {}
        reasons: list[str] = []
        retryable = False
        for half in _halves(unit.item):
            result = results[(id(unit), half)]
            valid = not result.error and parse_structured(result.text) is not None
            tokens += result.tokens or 0
            halves[half] = {"text": result.text, "tokens": result.tokens, "error": result.error,
                            "valid": valid, "attempts": attempts[(id(unit), half)]}
            if not valid:
                reasons.append(f"{half}: " + (result.error or "invalid_json"))
                retryable = retryable or bool(result.error)
        new_raw = {
            "page_index": index, "rotation": unit.item["rotation"], "split": unit.item["split"],
            "halves": halves, "status": "failed" if reasons else "ok", "reason": "; ".join(reasons),
            "retryable": retryable,
        }
        if sampling:
            new_raw["sampling"] = sampling  # only when not the defaults: default raw files stay byte-identical
        path = _raw_path(unit.ctx.book_dir, index)
        old = _read_raw(path, unit.item)
        if old is not None:  # a re-OCR of this page: count it (cap), keep what it replaces
            new_raw["retries"] = int(old.get("retries") or 0) + 1
            if not reasons and old.get("status") == "ok" and old.get("repair"):
                for half, old_half in (old.get("halves") or {}).items():
                    if half in halves:
                        halves[half]["text_salvaged"] = old_half.get("text")
            if reasons and old.get("status") == "ok" and old.get("repair"):
                old["retries"] = new_raw["retries"]  # the re-OCR failed again: keep the salvaged page
                new_raw = old
        _write_json(path, new_raw)
        unit.ctx.backend_seconds += per_page
        unit.ctx.remaining -= 1
        for path in unit.paths:
            path.unlink(missing_ok=True)
    return seconds, tokens


def _read_raw(path: Path, item: dict[str, Any]) -> dict[str, Any] | None:
    """The existing raw page of this plan item (same rotation/split), else ``None``."""
    try:
        old = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(old, dict) or old.get("rotation") != item["rotation"] or old.get("split") != item["split"]:
        return None
    return old


def sampling_info(backend: Any) -> dict[str, Any]:
    """Non-default sampling options of a backend (empty for the defaults and for the fake backend)."""
    out: dict[str, Any] = {}
    for name in ("repetition_penalty", "frequency_penalty", "temperature", "seed"):
        if getattr(backend, name, None) is not None:
            out[name] = getattr(backend, name)
    if getattr(backend, "max_new_tokens", 16384) != 16384:
        out["max_tokens"] = backend.max_new_tokens
    return out


def _totals(files: list[dict[str, Any]], wall: float) -> dict[str, Any]:
    run_pages = sum(f.get("ocr_pages_run", 0) for f in files)
    backend_s = sum(f.get("backend_seconds", 0.0) for f in files)
    return {
        "pages": sum(f.get("pages", 0) for f in files),
        "ocr_pages": sum(f.get("ocr_pages", 0) for f in files),
        "text_layer_pages": sum(f.get("text_layer_pages", 0) for f in files),
        "failed_pages": sum(len(f.get("failed_pages", [])) for f in files),
        "errors": sum(1 for f in files if f.get("error")),
        "skipped_done": sum(1 for f in files if f.get("skipped_done")),
        "ocr_pages_run": run_pages,
        "backend_seconds": round(backend_s, 2),
        "probe_seconds": round(sum(f.get("probe_seconds", 0.0) for f in files), 2),
        "seconds_per_page": round(backend_s / run_pages, 3) if run_pages else None,  # excludes probing
        "wall_seconds": round(wall, 2),
    }


def _summary(report: dict[str, Any]) -> str:
    t = report["totals"]
    lines = [
        "# Re-scan report", "",
        f"files: {len(report['files'])}  pages: {t['pages']}  ocr pages: {t['ocr_pages']}  "
        f"text-layer pages: {t['text_layer_pages']}  failed pages: {t['failed_pages']}  errors: {t['errors']}  "
        f"s/page (backend, no probe): {t['seconds_per_page']}",
    ]
    if report.get("stopped"):
        lines += ["", f"STOPPED: {report['stopped']}"]
    lines += ["", "| sha16 | kind | pages | ocr | text | split | failed | rotation | seconds | import | skipped | error |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for f in report["files"]:
        lines.append(
            f"| {f['sha16']} | {f['kind']} | {f.get('pages')} | {f.get('ocr_pages')} | {f.get('text_layer_pages')} | "
            f"{f.get('split_pages')} | {len(f.get('failed_pages', []))} | {f.get('book_rotation')} | "
            f"{f.get('seconds')} | {f.get('import_status')} | {f.get('skipped_done')} | {f.get('error') or ''} |"
        )
    if report["listed"]:
        lines += ["", "Not OCR'd (listed only):"]
        lines += [f"- {e['kind']}: {e['source_path']}" for e in report["listed"]]
    return "\n".join(lines) + "\n"


def run(
    manifest_path: Path, work_dir: Path, backend: OcrBackend, *, source_root: Path,
    only: str | None = None, limit: int | None = None, dry_run: bool = False,
    batch_size: int = 256, cache_root: Path | None = None, retry_failed: bool = False,
    probe_rotation: bool = False, force_import: bool = False, assemble_workers: int = 0,
    render_ahead: int = RENDER_AHEAD, progress: Callable[[str], None] | None = None,
    retry_repaired: bool = False, ignore_retry_cap: bool = False,
) -> dict[str, Any]:
    """Run the re-scan for the manifest's PDF entries and write ``<work>/report.json``.

    ``only`` selects entries whose sha256 starts with the given prefix; ``limit`` caps the
    number of PDF entries processed. ``cache_root`` enables the import step (default: off);
    ``force_import`` replaces existing cache entries. ``probe_rotation`` turns on the
    book-rotation probe (default off). ``assemble_workers > 0`` assembles in worker processes.
    A failing file records ``error`` and the run continues; a backend that stays broken after
    one restart stops the run (``report["stopped"]``).
    """
    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    work_dir = Path(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    marker = work_dir / FAKE_MARKER
    if not dry_run:
        if isinstance(backend, FakeBackend):
            if not marker.exists() and any(work_dir.glob("*/raw/p*.json")):
                raise RuntimeError(f"{work_dir} already holds real OCR results; a fake run would mix into them")
            marker.write_text("written by a fake-backend run; do not mix with real OCR results\n")
        elif marker.exists():
            raise RuntimeError(f"{work_dir} holds results of a fake-backend run ({FAKE_MARKER}); use a fresh work dir")
    entries = [e for e in manifest["entries"] if not only or e["sha256"].startswith(only)]
    pdfs = [e for e in entries if e["kind"] in PDF_KINDS]
    listed = [
        {"sha256": e["sha256"], "kind": e["kind"], "source_path": e["source_path"],
         "upload_refs": upload_refs.read(e, where=f"manifest entry {e['sha256'][:12]}")}
        for e in entries if e["kind"] not in PDF_KINDS
    ]
    if limit is not None:
        pdfs = pdfs[:limit]
    log_handler = logging.FileHandler(work_dir / f"rescan_{datetime.now():%Y%m%d_%H%M%S}.log", encoding="utf-8")
    log_handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    logger.addHandler(log_handler)
    logger.setLevel(logging.INFO)
    started = time.monotonic()
    files: list[dict[str, Any]] = []
    stopped: str | None = None
    opts = {
        "dry_run": dry_run, "probe_rotation": probe_rotation, "retry_failed": retry_failed,
        "force_import": force_import, "cache_root": Path(cache_root) if cache_root else None,
        "batch_size": batch_size, "retry_repaired": retry_repaired,
        "ignore_retry_cap": ignore_retry_cap,
    }

    def write_report() -> dict[str, Any]:
        report = {
            "schema": "rescan_report", "version": 1, "dry_run": dry_run, "files": files, "listed": listed,
            "unmatched_tlf": manifest.get("unmatched_tlf", []), "unresolved": len(manifest.get("unresolved", [])),
            "totals": _totals(files, time.monotonic() - started), "stopped": stopped,
            "sampling": sampling_info(backend),
        }
        _write_json(work_dir / "report.json", report)
        (work_dir / "report.md").write_text(_summary(report), encoding="utf-8")
        return report

    registered: dict[int, _Ctx] = {}
    finalized: set[int] = set()
    pool: ProcessPoolExecutor | None = None
    futures: list[tuple[_Ctx, Future]] = []
    if assemble_workers > 0 and not dry_run:
        pool = ProcessPoolExecutor(max_workers=assemble_workers, mp_context=multiprocessing.get_context("spawn"))

    def finalize(ctx: _Ctx) -> None:
        ctx.report["backend_seconds"] = round(ctx.backend_seconds, 2)
        finalized.add(id(ctx))
        shutil.rmtree(ctx.book_dir / "pages", ignore_errors=True)
        args = (ctx.entry, str(ctx.pdf), str(work_dir), ctx.report,
                str(opts["cache_root"]) if opts["cache_root"] else None, force_import)
        if pool is not None:
            futures.append((ctx, pool.submit(assemble_file, *args)))
            return
        try:
            rep = assemble_file(*args)
        except Exception as exc:  # noqa: BLE001
            logger.exception("assembly failed for %s", ctx.entry["source_path"])
            rep = dict(ctx.report, error=f"{type(exc).__name__}: {exc}")
        rep["seconds"] = round(time.monotonic() - ctx.started, 2)
        files.append(rep)
        write_report()
        logger.info("file done %s pages=%s failed=%s import=%s", rep["sha16"], rep["pages"],
                    len(rep["failed_pages"]), rep.get("import_status"))

    def collect(wait: bool) -> None:
        for ctx, future in list(futures):
            if wait or future.done():
                futures.remove((ctx, future))
                try:
                    rep = future.result()
                except Exception as exc:  # noqa: BLE001
                    rep = dict(ctx.report, error=f"{type(exc).__name__}: {exc}")
                rep["seconds"] = round(time.monotonic() - ctx.started, 2)
                files.append(rep)
                write_report()

    out: queue.Queue = queue.Queue(maxsize=max(1, render_ahead))
    stop = threading.Event()
    producer = threading.Thread(
        target=_produce, args=(pdfs, Path(source_root), work_dir, backend, opts, out, stop), daemon=True
    )
    producer.start()
    try:
        while True:
            message = out.get()
            kind = message[0]
            if kind == "end":
                break
            if kind == "stop":
                stopped = message[1]
                stop.set()
                break
            if kind == "report":
                files.append(message[1])
                write_report()
            elif kind == "error":
                entry = message[1]
                files.append({"sha256": entry["sha256"], "sha16": sha16(entry["sha256"]), "kind": entry["kind"],
                              "source_path": entry["source_path"], "pages": entry.get("page_count") or 0,
                              "ocr_pages": 0, "text_layer_pages": 0, "failed_pages": [], "imported": False,
                              "import_status": None, "error": message[2], "skipped_done": False})
                write_report()
            elif kind == "render_error":
                ctx = message[1]
                files.append(dict(ctx.report, error=message[2]))
                finalized.add(id(ctx))
                ctx.remaining = -10**9
                shutil.rmtree(ctx.book_dir / "pages", ignore_errors=True)  # earlier batches are done by now
                write_report()
            elif kind == "file":
                registered[id(message[1])] = message[1]
                if progress:
                    progress(f"{message[1].report['sha16']} {message[1].entry['source_path']}")
            elif kind == "ready":
                finalize(message[1])
            elif kind == "batch":
                units: list[_Unit] = message[1]
                try:
                    seconds, tokens = _process_batch(units, backend)
                except BackendFailure as exc:
                    stopped = str(exc)
                    stop.set()
                    break
                for ctx in {id(u.ctx): u.ctx for u in units}.values():
                    ctx.report["ocr_pages_run"] += sum(1 for u in units if u.ctx is ctx)
                pages = len(units)
                logger.info("batch pages=%d images=%d seconds=%.1f tokens=%d s/page=%.2f files=%s", pages,
                            sum(len(u.paths) for u in units), seconds, tokens, seconds / max(1, pages),
                            sorted({u.ctx.report["sha16"] for u in units}))
                for ctx in {id(u.ctx): u.ctx for u in units}.values():
                    if ctx.remaining == 0:
                        finalize(ctx)
                collect(False)
        stop.set()
        while producer.is_alive():  # unblock a producer waiting on a full queue
            try:
                out.get(timeout=0.2)
            except queue.Empty:
                pass
        producer.join()
        collect(True)
        for ctx in registered.values():
            if id(ctx) not in finalized:
                files.append(dict(ctx.report, error="not finished (run stopped)"))
        write_report()
    finally:
        stop.set()
        if pool is not None:
            pool.shutdown(wait=True)
        logger.removeHandler(log_handler)
        log_handler.close()
    return write_report()
