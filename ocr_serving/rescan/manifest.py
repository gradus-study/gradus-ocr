"""Re-scan manifest builder (MIT-licensed project file).

Turns the rescan inventory (OWUI knowledge-base rows) plus the local source directory
into a de-duplicated, classified processing manifest.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path, PurePosixPath
from typing import Any

import pymupdf

from .stage import MAP_FILENAME, STAGED_DIRNAME, STATUS_ORIGINS

SCHEMA = "rescan_manifest"
VERSION = 1

KIND_FULL_OCR = "pdf_full_ocr"
KIND_TEXT_LAYER_FIRST = "pdf_text_layer_first"
KIND_MARKDOWN = "markdown"
KIND_TEXT = "text"
KIND_SKIP = "skip"

_KIND_RANK = {KIND_FULL_OCR: 0, KIND_TEXT_LAYER_FIRST: 1, KIND_MARKDOWN: 2, KIND_TEXT: 3, KIND_SKIP: 4}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _index_sources(source_root: Path) -> dict[str, list[Path]]:
    index: dict[str, list[Path]] = {}
    for dirpath, dirnames, filenames in os.walk(source_root):
        dirnames.sort()
        for name in sorted(filenames):
            index.setdefault(name, []).append(Path(dirpath) / name)
    return index


def _locate(row: dict[str, Any], index: dict[str, list[Path]]) -> Path | None:
    filename = str(row.get("filename") or "")
    file_id = str(row.get("file_id") or "")
    for name in (f"{file_id}_{filename}" if file_id else "", filename):
        if name and name in index:
            return index[name][0]
    return None


def _locate_pdf_by_basename(row: dict[str, Any], index: dict[str, list[Path]]) -> Path | None:
    name = _basename(str(row.get("pdf") or ""))
    for path in index.get(name, []):
        if path.suffix.lower() == ".pdf":
            return path
    return None


def _basename(value: str) -> str:
    return PurePosixPath(value.replace("\\", "/")).name


def _tlf_basenames(inventory: dict[str, Any]) -> dict[str, str]:
    names: dict[str, str] = {}
    for key, tag in (("tlf_B", "B"), ("tlf_A", "A")):
        section = inventory.get(key) or {}
        for path in section:
            names[_basename(str(path))] = tag
    return names


def _is_excluded(row: dict[str, Any]) -> bool:
    return str(row.get("status") or "") == "EXCLUDE"


def _classify(row: dict[str, Any], path: Path, tlf: dict[str, str]) -> tuple[str, str, str | None]:
    suffix = path.suffix.lower()
    if _is_excluded(row):
        return KIND_SKIP, "excluded", None
    if suffix == ".md":
        return KIND_MARKDOWN, "markdown, not OCR'd", None
    if suffix == ".txt":
        return KIND_TEXT, "text, not OCR'd", None
    if suffix != ".pdf":
        return KIND_SKIP, f"unsupported extension {suffix or '(none)'}", None
    filename = str(row.get("filename") or "")
    names = {_basename(filename), _basename(str(row.get("pdf") or "")), path.name} - {""}
    tag = next((tlf[n] for n in sorted(names) if n in tlf), None)
    if tag:
        return KIND_TEXT_LAYER_FIRST, "listed in tlf_A/tlf_B", tag
    return KIND_FULL_OCR, "not in tlf_A/tlf_B", None


def _load_map(source_root: Path, staging_map: Path | dict[str, Any] | None) -> dict[str, Any]:
    if isinstance(staging_map, dict):
        return staging_map.get("files", staging_map)
    path = Path(staging_map) if staging_map else source_root / STAGED_DIRNAME / MAP_FILENAME
    if path.is_file():
        return json.loads(path.read_text(encoding="utf-8")).get("files", {})
    return {}


def build_manifest(
    inventory_path: Path, source_root: Path, out_path: Path | None = None,
    staging_map: Path | dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build (and optionally write) the manifest.

    ``entries`` are unique by source sha256 and sorted by ``(sha256, source_path)``;
    rows whose source file is not found go to ``unresolved``. ``unmatched_tlf`` lists
    tlf_A/tlf_B basenames that matched no row's PDF. Rows with a ``pdf`` field and status
    LOCAL_PDF / MINERU_ORIGIN_PDF / DOWNLOADS resolve to their PDF (staging map first, then
    by basename in the source directory); their ``.md`` is never used.
    """
    inventory = json.loads(Path(inventory_path).read_text(encoding="utf-8"))
    source_root = Path(source_root)
    index = _index_sources(source_root)
    tlf = _tlf_basenames(inventory)
    staged = _load_map(source_root, staging_map)
    entries: dict[str, dict[str, Any]] = {}
    unresolved: list[dict[str, Any]] = []
    matched: set[str] = set()
    for row in inventory.get("rows", []):
        status = str(row.get("status") or "")
        ref = {"kb": row.get("kb"), "file_id": row.get("file_id"), "filename": row.get("filename"),
               "status": status, "origin": None, "source_choice": None}
        pdf_rule = status in STATUS_ORIGINS and bool(row.get("pdf"))
        path: Path | None = None
        mapped = staged.get(str(row.get("file_id"))) if pdf_rule else None
        if mapped is not None:
            candidate = source_root / mapped["staged_path"]
            path = candidate if candidate.is_file() else None
            ref["origin"], ref["source_choice"] = mapped.get("origin"), mapped.get("source_choice")
        elif pdf_rule:
            path = _locate_pdf_by_basename(row, index)
            ref["source_choice"] = "as_is"
        else:
            path = _locate(row, index)
        if path is None:
            reason = "pdf not staged" if pdf_rule else "source file not found"
            unresolved.append({**ref, "reason": reason})
            continue
        if ref["origin"] is None:
            rel0 = path.relative_to(source_root).as_posix()
            # "owui_upload" is a recorded origin value in existing manifests (and owui_uploads/ the
            # physical directory); only the field name was renamed, so the value stays.
            ref["origin"] = "owui_upload" if rel0.startswith("owui_uploads/") else "source_dir"
        kind, reason, tag = _classify(row, path, tlf)
        sha = _sha256(path)
        if path.suffix.lower() == ".pdf":
            matched.update({_basename(str(row.get("filename") or "")), _basename(str(row.get("pdf") or "")), path.name} & set(tlf))
        rel = path.relative_to(source_root).as_posix()
        page_count = None
        if kind in (KIND_FULL_OCR, KIND_TEXT_LAYER_FIRST):
            try:
                with pymupdf.open(path) as doc:
                    page_count = doc.page_count
            except Exception as exc:  # unreadable PDF
                kind, reason, tag = KIND_SKIP, f"unreadable PDF: {type(exc).__name__}", None
        entry = entries.get(sha)
        if entry is None:
            entries[sha] = {
                "sha256": sha, "source_path": rel, "page_count": page_count, "kind": kind,
                "tlf": tag, "origin": ref["origin"], "source_choice": ref["source_choice"],
                "upload_refs": [ref], "reason": reason,
            }
            continue
        entry["upload_refs"].append(ref)
        if _KIND_RANK[kind] < _KIND_RANK[entry["kind"]]:
            entry.update(kind=kind, reason=reason, tlf=tag)
        entry["source_path"] = min(entry["source_path"], rel)
    ordered = sorted(entries.values(), key=lambda e: (e["sha256"], e["source_path"]))
    for entry in ordered:
        entry["upload_refs"].sort(key=lambda r: (str(r["kb"]), str(r["file_id"]), str(r["filename"])))
    manifest = {
        "schema": SCHEMA,
        "version": VERSION,
        "entries": ordered,
        "unresolved": unresolved,
        "unmatched_tlf": sorted(set(tlf) - matched),
    }
    if out_path is not None:
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8")
    return manifest
