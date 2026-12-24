"""Manifest split and finished-book merge for parallel re-scan runs (MIT-licensed project file).

``split`` divides the books that still need work into sub-manifests, one per machine/card,
proportional to weights. ``merge`` copies finished books of a part's work dir back into the
main work dir. Neither touches the source work dir (split reads it only).
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import time
from typing import Any

from .planner import plan_pages
from .runner import PDF_KINDS, RULES_VERSION, _plan_sha, code_fingerprint, sha16

#: Book files copied by ``merge`` (``pages/`` holds temporary PNGs and is never copied).
BOOK_FILES = ("plan.json", "ocr_pages.json", "book_rotation.json", "done.json")


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
    os.replace(tmp, path)


def parse_parts(text: str) -> list[tuple[str, float]]:
    parts: list[tuple[str, float]] = []
    for chunk in text.split(","):
        name, sep, weight = chunk.strip().partition(":")
        if not name or not sep:
            raise ValueError(f"bad part {chunk!r}; expected name:weight")
        value = float(weight)
        if value <= 0:
            raise ValueError(f"weight must be positive: {chunk!r}")
        parts.append((name, value))
    if not parts or len({n for n, _ in parts}) != len(parts):
        raise ValueError("part names must be non-empty and unique")
    for name, _ in parts:
        if "/" in name or name.startswith("."):
            raise ValueError(f"bad part name {name!r}")
    return parts


#: A work dir whose log/report changed within this many seconds counts as a live run.
LIVE_WINDOW_S = 300.0


def book_state(book_dir: Path) -> str:
    """``done`` (has done.json), ``in_progress`` (partial raw output or rendered ``pages/``) or ``fresh``.

    ``plan.json`` alone (written by ``--dry-run`` and by planning) does not make a book started.
    """
    if (book_dir / "done.json").is_file():
        return "done"
    if (book_dir / "pages").exists() or any((book_dir / "raw").glob("p*.json")):
        return "in_progress"
    return "fresh"


def work_dir_looks_live(work_dir: Path, now: float | None = None) -> str | None:
    """The runner writes no lock file; a recent ``rescan_*.log`` or ``report.json`` means a run is active."""
    now = time.time() if now is None else now
    for path in [*Path(work_dir).glob("rescan_*.log"), Path(work_dir) / "report.json"]:
        try:
            if now - path.stat().st_mtime < LIVE_WINDOW_S:
                return path.name
        except OSError:
            continue
    return None


def ocr_page_count(entry: dict[str, Any], work_dir: Path, source_root: Path | None) -> int:
    """OCR pages of the planner's plan (the ``ocr_pages`` of ``run --dry-run``)."""
    plan_path = work_dir / sha16(entry["sha256"]) / "plan.json"
    plan = None
    if plan_path.is_file():
        try:
            plan = json.loads(plan_path.read_text(encoding="utf-8"))
        except ValueError:
            plan = None
    if plan is None:
        if source_root is None:
            raise ValueError(f"no plan.json for {entry['source_path']} and no --source-root to plan it")
        plan = plan_pages(Path(source_root) / entry["source_path"], entry["kind"])
    return sum(1 for item in plan if item["action"] == "ocr")


def split_manifest(
    manifest_path: Path, work_dir: Path, parts: list[tuple[str, float]], out_dir: Path,
    *, source_root: Path | None = None, keep_local: str | None = None, allow_live: bool = False,
) -> dict[str, Any]:
    """Write ``<out_dir>/<name>.manifest.json`` per part and ``<out_dir>/split_summary.json``.

    Remaining books are assigned longest-first to the part with the lowest (load + pages) /
    weight (ties: first part); each sub-manifest keeps the manifest order. Non-PDF entries are
    not written (they need no OCR); books done in ``work_dir`` are skipped. Books in progress
    (raw results or rendered ``pages/``) all go to the ``keep_local`` part (default: the first),
    whose run resumes them in the main work dir.

    Run it after the local run is stopped: it refuses a work dir with a recent log/report
    (``allow_live`` overrides, for a preview only).
    """
    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    work_dir, out_dir = Path(work_dir), Path(out_dir)
    keep_local = keep_local or parts[0][0]
    if keep_local not in {n for n, _ in parts}:
        raise ValueError(f"--keep-local {keep_local!r} is not one of the parts")
    live = work_dir_looks_live(work_dir)
    if live and not allow_live:
        raise RuntimeError(
            f"{work_dir} looks live ({live} changed in the last {int(LIVE_WINDOW_S)} s): stop the local run "
            "first, or pass --allow-live for a preview (books in flight may be misclassified)")
    skipped_done: list[str] = []
    skipped_progress: list[str] = []
    progress_items: list[tuple[int, dict[str, Any], int]] = []
    todo: list[tuple[int, dict[str, Any], int]] = []
    for index, entry in enumerate(manifest["entries"]):
        if entry["kind"] not in PDF_KINDS:
            continue
        state = book_state(work_dir / sha16(entry["sha256"]))
        if state == "done":
            skipped_done.append(entry["sha256"])
        elif state == "in_progress":
            skipped_progress.append(entry["sha256"])
            progress_items.append((index, entry, ocr_page_count(entry, work_dir, source_root)))
        else:
            todo.append((index, entry, ocr_page_count(entry, work_dir, source_root)))
    loads = [0] * len(parts)
    assigned: list[list[tuple[int, dict[str, Any], int]]] = [[] for _ in parts]
    local_index = [n for n, _ in parts].index(keep_local)
    assigned[local_index].extend(progress_items)
    loads[local_index] += sum(n for _, _, n in progress_items)
    for item in sorted(todo, key=lambda t: (-t[2], t[0])):
        best = min(range(len(parts)), key=lambda p: ((loads[p] + item[2]) / parts[p][1], p))
        loads[best] += item[2]
        assigned[best].append(item)
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_parts = []
    for (name, weight), items in zip(parts, assigned):
        items.sort(key=lambda t: t[0])
        sub = {"schema": manifest.get("schema"), "version": manifest.get("version"),
               "entries": [e for _, e, _ in items], "unresolved": [], "unmatched_tlf": []}
        path = out_dir / f"{name}.manifest.json"
        _write_json(path, sub)
        summary_parts.append({
            "name": name, "weight": weight, "manifest": str(path), "work_dir": str(out_dir / f"work_{name}"),
            "books": len(items), "ocr_pages": sum(n for _, _, n in items),
            "in_progress_books": [e["sha256"] for _, e, _ in items if e["sha256"] in set(skipped_progress)],
        })
    summary = {
        "schema": "rescan_split_summary", "version": 1, "source_manifest": str(manifest_path),
        "work_dir": str(work_dir), "parts": summary_parts,
        "skipped_done": len(skipped_done), "skipped_in_progress": len(skipped_progress),
        "in_progress_sha256": skipped_progress, "keep_local": keep_local,
        "remaining_books": len(todo) + len(progress_items),
        "remaining_ocr_pages": sum(n for _, _, n in todo + progress_items),
        "unresolved": manifest.get("unresolved", []), "unmatched_tlf": manifest.get("unmatched_tlf", []),
        "live_warning": live,
    }
    _write_json(out_dir / "split_summary.json", summary)
    return summary


# --------------------------------------------------------------------- merge


def verify_book(book_dir: Path) -> tuple[bool, str, list[str]]:
    """Check a finished book: files parse, page counts match the plan, hashes agree.

    Returns ``(ok, reason, warnings)``; a code/rules mismatch is a warning only (the raw
    results are still valid; ``run`` re-assembles the book).
    """
    warnings: list[str] = []
    try:
        done = json.loads((book_dir / "done.json").read_text(encoding="utf-8"))
        plan = json.loads((book_dir / "plan.json").read_text(encoding="utf-8"))
        pages_bytes = (book_dir / "ocr_pages.json").read_bytes()
        pages = json.loads(pages_bytes)
    except (OSError, ValueError) as exc:
        return False, f"unreadable: {exc}", warnings
    if not isinstance(plan, list) or not isinstance(pages, dict) or not isinstance(pages.get("pages"), list):
        return False, "malformed plan or ocr_pages", warnings
    if len(pages["pages"]) != len(plan):
        return False, f"page count {len(pages['pages'])} != plan {len(plan)}", warnings
    import hashlib

    if hashlib.sha256(pages_bytes).hexdigest() != done.get("ocr_pages_sha256"):
        return False, "ocr_pages.json does not match done.json", warnings
    if done.get("plan_sha256") != _plan_sha(plan):
        return False, "plan.json does not match done.json", warnings
    if not str(done.get("report", {}).get("source_sha256", "")).startswith(book_dir.name):
        return False, "done.json source_sha256 does not match the directory name", warnings
    raw_names = set()
    for path in sorted((book_dir / "raw").glob("p*.json")):
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return False, f"raw file does not parse: {path.name}", warnings
        if isinstance(raw, dict) and (raw.get("retryable") or raw.get("error")):
            return False, f"incomplete: raw file with error/retryable: {path.name}", warnings
        raw_names.add(path.name)
    missing = [f"p{p['page_index']:04d}.json" for p in plan if p["action"] == "ocr"
               and f"p{p['page_index']:04d}.json" not in raw_names]
    if missing:
        return False, f"missing raw results: {missing[:3]}", warnings
    if done.get("rules_version") != RULES_VERSION or done.get("code_sha256") != code_fingerprint():
        warnings.append("made by other code/rules; run will re-assemble from the raw results")
    return True, "ok", warnings


def _target_state(target: Path) -> str:
    if not target.exists():
        return "absent"
    state = book_state(target)
    return {"done": "done", "in_progress": "in_progress"}.get(state, "prepared")


def _copy_book(book: Path, staging: Path) -> None:
    shutil.rmtree(staging, ignore_errors=True)
    staging.mkdir(parents=True)
    if (book / "raw").is_dir():  # text-layer-only books have none
        shutil.copytree(book / "raw", staging / "raw")
    for name in BOOK_FILES:
        if name != "done.json" and (book / name).is_file():
            shutil.copy2(book / name, staging / name)
    shutil.copy2(book / "done.json", staging / "done.json")  # last: its presence marks the book done


def merge_work(source: Path, dest: Path, *, force: bool = False) -> dict[str, Any]:
    """Copy finished books of ``source`` into ``dest``.

    Report keys: copied, refused (target done, no ``force``), refused_in_progress (target has raw
    results or ``pages/``: never replaced, even with ``force``), invalid, incomplete, warnings.
    A target holding only prepare artefacts (``plan.json`` ...) is replaced. Replacement keeps the
    old directory aside until the new one is in place.
    """
    source, dest = Path(source), Path(dest)
    report: dict[str, Any] = {"copied": [], "refused": [], "refused_in_progress": [], "invalid": [],
                              "incomplete": [], "warnings": {}}
    for book in sorted(p for p in source.iterdir() if p.is_dir() and not p.name.startswith(".")):
        if not (book / "done.json").is_file():
            if (book / "plan.json").is_file() or (book / "raw").is_dir():
                report["incomplete"].append(book.name)
            continue
        staging, aside = dest / f".merge_{book.name}", dest / f".old_{book.name}"
        target = dest / book.name
        try:
            ok, reason, warnings = verify_book(book)
            if not ok:
                (report["incomplete"] if reason.startswith("incomplete") else report["invalid"]).append(
                    book.name if reason.startswith("incomplete") else {"book": book.name, "reason": reason})
                continue
            state = _target_state(target)
            if state == "in_progress":
                report["refused_in_progress"].append(book.name)
                continue
            if state == "done" and not force:
                report["refused"].append(book.name)
                continue
            dest.mkdir(parents=True, exist_ok=True)
            _copy_book(book, staging)
            if state != "absent":
                shutil.rmtree(aside, ignore_errors=True)
                os.replace(target, aside)
            try:
                os.replace(staging, target)
            except OSError:
                if aside.exists():
                    os.replace(aside, target)
                raise
            shutil.rmtree(aside, ignore_errors=True)
            report["copied"].append(book.name)
            if warnings:
                report["warnings"][book.name] = warnings
        except Exception as exc:  # noqa: BLE001 - one bad book must not abort the merge
            report["invalid"].append({"book": book.name, "reason": f"{type(exc).__name__}: {exc}"})
        finally:
            shutil.rmtree(staging, ignore_errors=True)
    return report
