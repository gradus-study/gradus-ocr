"""Stage the PDFs behind LOCAL_PDF / MINERU_ORIGIN_PDF / DOWNLOADS inventory rows (MIT-licensed project file).

Copies each row's PDF (read-only source) into ``<source_root>/staged/<origin>/`` and writes
``staging_map.json`` (file_id -> staged relative path, sha256, origin, source_choice) that
``build_manifest`` honours first. MinerU ``*_origin.pdf`` files are PDFium re-saves without
bookmarks, so for MINERU_ORIGIN_PDF rows a true original with the same normalized stem and the
same page count is preferred when one exists under the configured roots.
"""

from __future__ import annotations

import difflib
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import unicodedata
from typing import Any

import pymupdf

SCHEMA = "staging_map"
VERSION = 1
STAGED_DIRNAME = "staged"
MAP_FILENAME = "staging_map.json"

#: inventory status -> staging origin directory
STATUS_ORIGINS = {"LOCAL_PDF": "local_pdf", "MINERU_ORIGIN_PDF": "mineru_origin", "DOWNLOADS": "downloads"}
#: Content check of a candidate original: pages compared, text similarity needed, and the
#: mean pixel difference (0..1) allowed between low-resolution first pages of image-only books.
VERIFY_PAGES = 3
TEXT_MATCH_RATIO = 0.85
IMAGE_MATCH_DIFF = 0.03
MAX_COMPARE_CHARS = 1500
#: where a downloaded file came from: a parenthesised group with a domain name in it, or a last `` -- `` segment
_SOURCE_TAG = re.compile(r"\([^()]*\w\.[a-z]{2,}\b[^()]*\)|\s--\s(?:(?!\s--\s).)*$", re.IGNORECASE)


def normalize_stem(name: str) -> str:
    """Comparable stem: no extension, ``_origin`` or source-site tags; NFKC; punctuation dropped."""
    stem = Path(name).name
    if stem.lower().endswith(".pdf"):
        stem = stem[:-4]
    stem = re.sub(r"_origin$", "", stem, flags=re.IGNORECASE)
    stem = _SOURCE_TAG.sub("", unicodedata.normalize("NFKC", stem))
    stem = unicodedata.normalize("NFKC", stem).lower()
    return re.sub(r"[\W_]+", "", stem)


MAX_NAME_BYTES = 255


def fit_name(name: str, sha: str, *, force_hash: bool = False) -> str:
    """A filename valid on Linux (<= 255 UTF-8 bytes). Over-long names are cut at a character
    boundary and get ``_<sha8>`` before the extension; ``force_hash`` adds the hash regardless."""
    path = Path(name)
    suffix, stem = path.suffix, path.stem
    if len(suffix.encode("utf-8")) > 16:
        suffix, stem = "", name
    if not force_hash and len(name.encode("utf-8")) <= MAX_NAME_BYTES:
        return name
    tag = f"_{sha[:8]}"
    budget = MAX_NAME_BYTES - len(suffix.encode("utf-8")) - len(tag.encode("utf-8"))
    stem = stem.encode("utf-8")[:budget].decode("utf-8", errors="ignore")
    return f"{stem}{tag}{suffix}"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _page_count(path: Path, cache: dict[Path, int | None]) -> int | None:
    if path not in cache:
        try:
            with pymupdf.open(path) as doc:
                cache[path] = doc.page_count
        except Exception:
            cache[path] = None
    return cache[path]


def _index_roots(roots: list[Path]) -> dict[str, list[Path]]:
    index: dict[str, list[Path]] = {}
    for root in roots:
        if not Path(root).is_dir():
            continue
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames.sort()
            for name in sorted(filenames):
                if name.lower().endswith(".pdf") and not name.lower().endswith("_origin.pdf"):
                    index.setdefault(normalize_stem(name), []).append(Path(dirpath) / name)
    return index


def _norm_text(page: pymupdf.Page) -> str:
    return re.sub(r"[\W_]+", "", unicodedata.normalize("NFKC", page.get_text())).lower()[:MAX_COMPARE_CHARS]


def _thumb(page: pymupdf.Page) -> tuple[int, int, bytes]:
    pix = page.get_pixmap(dpi=20, colorspace=pymupdf.csGRAY)
    return pix.width, pix.height, bytes(pix.samples)


def verify_same_content(a: Path, b: Path) -> bool:
    """Whether two PDFs of equal page count hold the same content (clear matches only).

    Compares the normalized text of VERIFY_PAGES evenly spaced pages (all must reach
    TEXT_MATCH_RATIO; a page with text on one side only is a mismatch). When none of the sampled
    pages has text on either side, the first pages' low-resolution images must match.
    """
    try:
        with pymupdf.open(a) as da, pymupdf.open(b) as db:
            count = da.page_count
            if count != db.page_count or count == 0:
                return False
            indices = sorted({round(count * (k + 1) / (VERIFY_PAGES + 1)) for k in range(VERIFY_PAGES)})
            indices = [min(i, count - 1) for i in indices]
            compared = 0
            for i in indices:
                ta, tb = _norm_text(da[i]), _norm_text(db[i])
                if not ta and not tb:
                    continue
                if not ta or not tb:
                    return False
                if difflib.SequenceMatcher(None, ta, tb, autojunk=False).ratio() < TEXT_MATCH_RATIO:
                    return False
                compared += 1
            if compared:
                return True
            wa, ha, sa = _thumb(da[0])
            wb, hb, sb = _thumb(db[0])
            if (wa, ha) != (wb, hb):
                return False
            diff = sum(abs(x - y) for x, y in zip(sa, sb)) / (255.0 * max(1, len(sa)))
            return diff <= IMAGE_MATCH_DIFF
    except Exception:
        return False


def find_original(
    origin_pdf: Path, index: dict[str, list[Path]], pages: dict[Path, int | None]
) -> tuple[Path | None, dict[str, Any]]:
    """A true original of a MinerU ``_origin.pdf``: same normalized stem and page count, and a
    content match. Returns ``(path or None, info)``; ``info["status"]`` is ``original``,
    ``no_candidate``, ``unverified`` (candidates exist, none matched) or ``ambiguous`` (several
    different files matched: the ``_origin`` file is kept)."""
    info: dict[str, Any] = {"candidates": 0, "verified": 0, "status": "no_candidate"}
    wanted = _page_count(origin_pdf, pages)
    if wanted is None:
        return None, info
    candidates = [
        c for c in index.get(normalize_stem(origin_pdf.name), [])
        if c.resolve() != origin_pdf.resolve() and _page_count(c, pages) == wanted
    ]
    info["candidates"] = len(candidates)
    if not candidates:
        return None, info
    verified = [c for c in candidates if verify_same_content(origin_pdf, c)]
    info["verified"] = len(verified)
    if not verified:
        info["status"] = "unverified"
        return None, info
    if len({_sha256(c) for c in verified}) > 1:
        info["status"] = "ambiguous"
        return None, info
    info["status"] = "original"
    return verified[0], info


def stage(
    inventory_path: Path,
    source_root: Path,
    *,
    roots: list[Path] | tuple[Path, ...] = (),
    dry_run: bool = False,
) -> dict[str, Any]:
    """Stage the rows' PDFs; return the staging map plus a summary.

    ``dry_run`` copies and writes nothing (the summary still has counts and byte totals).
    """
    inventory = json.loads(Path(inventory_path).read_text(encoding="utf-8"))
    source_root = Path(source_root)
    index = _index_roots([Path(r) for r in roots])
    pages: dict[Path, int | None] = {}
    hashes: dict[Path, str] = {}
    by_sha: dict[str, str] = {}
    used: dict[str, str] = {}
    files: dict[str, dict[str, Any]] = {}
    missing: list[dict[str, Any]] = []
    summary: dict[str, dict[str, int]] = {}
    sizes: dict[str, int] = {}
    originals = kept_origin = 0
    match_counts: dict[str, int] = {}
    for row in inventory.get("rows", []):
        origin = STATUS_ORIGINS.get(str(row.get("status") or ""))
        pdf_field = str(row.get("pdf") or "")
        if origin is None or not pdf_field:
            continue
        source = Path(pdf_field)
        if not source.is_file():
            missing.append({"file_id": row.get("file_id"), "filename": row.get("filename"), "pdf": pdf_field})
            continue
        choice = "as_is"
        match: dict[str, Any] | None = None
        if origin == "mineru_origin":
            original, match = find_original(source, index, pages)
            match_counts[match["status"]] = match_counts.get(match["status"], 0) + 1
            if original is not None:
                source, choice = original, "original"
                originals += 1
            else:
                choice = "mineru_origin"
                kept_origin += 1
        if source not in hashes:
            hashes[source] = _sha256(source)
        sha = hashes[source]
        if sha not in by_sha:
            rel = f"{STAGED_DIRNAME}/{origin}/{fit_name(source.name, sha)}"
            if rel in used and used[rel] != sha:
                rel = f"{STAGED_DIRNAME}/{origin}/{fit_name(source.name, sha, force_hash=True)}"
            by_sha[sha] = rel
            used[rel] = sha
            sizes[sha] = source.stat().st_size
            entry = summary.setdefault(origin, {"rows": 0, "unique_files": 0, "bytes": 0})
            entry["unique_files"] += 1
            entry["bytes"] += sizes[sha]
            if not dry_run:
                target = source_root / rel
                if not (target.is_file() and target.stat().st_size == sizes[sha] and _sha256(target) == sha):
                    target.parent.mkdir(parents=True, exist_ok=True)
                    # short fixed-length temp name; leftovers of an interrupted run are overwritten
                    tmp = target.with_name(f".stage-{sha[:16]}.tmp")
                    shutil.copyfile(source, tmp)
                    os.replace(tmp, target)
        summary.setdefault(origin, {"rows": 0, "unique_files": 0, "bytes": 0})["rows"] += 1
        files[str(row.get("file_id"))] = {
            "staged_path": by_sha[sha], "sha256": sha, "origin": origin, "source_choice": choice,
            "original_path": str(source), "inventory_pdf": pdf_field,
            "status": row.get("status"), "filename": row.get("filename"),
            "candidates": match["candidates"] if match else None,
            "match_status": match["status"] if match else None,
        }
    result = {
        "schema": SCHEMA, "version": VERSION, "dry_run": dry_run, "files": files,
        "missing": missing,
        "summary": {
            "rows_staged": len(files), "unique_files": len(by_sha), "bytes": sum(sizes.values()),
            "by_origin": summary, "originals_found": originals, "origin_kept": kept_origin,
            "origin_match_status": match_counts,
            "missing_rows": len(missing),
        },
    }
    if not dry_run:
        map_path = source_root / STAGED_DIRNAME / MAP_FILENAME
        map_path.parent.mkdir(parents=True, exist_ok=True)
        map_path.write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    return result
