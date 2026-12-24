"""Assemble-only mode (MIT-licensed project file): never starts a model backend.

For every PDF entry of the manifest that has a work-dir book (``<sha16>/plan.json``), rebuild
``ocr_pages.json`` + ``done.json`` from the raw pages already on disk when ``done.json`` is missing or
stale. A book whose raw pages are missing (or were made for another plan) is reported, never OCR'd.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing
from pathlib import Path
from typing import Any

from .runner import PDF_KINDS, _base_report, _done_report, _halves, _raw_path, _write_json, assemble_file, sha16


def _missing_raw(book_dir: Path, plan: list[dict[str, Any]]) -> list[int]:
    """Plan pages to OCR whose raw page is absent, unreadable, or made for another plan."""
    missing = []
    for item in plan:
        if item["action"] != "ocr":
            continue
        try:
            raw = json.loads(_raw_path(book_dir, item["page_index"]).read_text(encoding="utf-8"))
            ok = (raw.get("rotation") == item["rotation"] and raw.get("split") == item["split"]
                  and all(h in (raw.get("halves") or {}) for h in _halves(item)) and "status" in raw)
        except (OSError, ValueError):
            ok = False
        if not ok:
            missing.append(item["page_index"])
    return missing


def assemble_only(
    manifest_path: Path, work_dir: Path, *, source_root: Path, only: str | None = None,
    cache_root: Path | None = None, force_import: bool = False, workers: int = 0,
    progress: Any = None,
) -> dict[str, Any]:
    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    work_dir = Path(work_dir)
    summary: dict[str, Any] = {"assembled": [], "up_to_date": [], "missing_raw": {}, "no_plan": [],
                               "errors": {}, "not_in_work": 0}
    jobs: list[tuple[dict[str, Any], tuple]] = []
    for entry in manifest["entries"]:
        if entry["kind"] not in PDF_KINDS or (only and not entry["sha256"].startswith(only)):
            continue
        key = sha16(entry["sha256"])
        book_dir = work_dir / key
        if not book_dir.is_dir():
            summary["not_in_work"] += 1
            continue
        try:
            plan = json.loads((book_dir / "plan.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            summary["no_plan"].append(key)
            continue
        missing = _missing_raw(book_dir, plan)
        if missing:
            summary["missing_raw"][key] = missing
            continue
        if _done_report(book_dir, plan, cache_root, force_import, False, ignore_retryable=True) is not None:
            summary["up_to_date"].append(key)
            continue
        rotation = 0
        if (book_dir / "book_rotation.json").is_file():
            rotation = int(json.loads((book_dir / "book_rotation.json").read_text(encoding="utf-8"))["rotation"])
        probe_seconds = 0.0
        try:  # keep the probe time of the earlier assembly (a rotation probe is not repeated here)
            old = json.loads((book_dir / "done.json").read_text(encoding="utf-8"))
            probe_seconds = float(old["report"].get("probe_seconds") or 0.0)
        except (OSError, ValueError, KeyError, TypeError):
            pass
        base = _base_report(entry, plan, rotation, probe_seconds, False)
        pdf = Path(source_root) / entry["source_path"]
        jobs.append((entry, (entry, str(pdf), str(work_dir), base, str(cache_root) if cache_root else None,
                             force_import)))

    def record(entry: dict[str, Any], rep: dict[str, Any] | None, exc: Exception | None) -> None:
        key = sha16(entry["sha256"])
        if exc is not None:
            summary["errors"][key] = f"{type(exc).__name__}: {exc}"
        else:
            summary["assembled"].append(key)
        if progress:
            progress(f"{key} {'ERROR ' + str(exc) if exc else 'assembled'}")

    if workers > 0 and jobs:
        with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn")) as pool:
            futures = [(entry, pool.submit(assemble_file, *args)) for entry, args in jobs]
            for entry, fut in futures:
                try:
                    record(entry, fut.result(), None)
                except Exception as exc:  # noqa: BLE001 - one bad book must not stop the rest
                    record(entry, None, exc)
    else:
        for entry, args in jobs:
            try:
                record(entry, assemble_file(*args), None)
            except Exception as exc:  # noqa: BLE001
                record(entry, None, exc)
    summary["counts"] = {k: (len(v) if not isinstance(v, int) else v) for k, v in summary.items()
                         if k != "counts"}
    _write_json(work_dir / "assemble_only_report.json", summary)
    return summary
