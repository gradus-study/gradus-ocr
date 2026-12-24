"""PDF text-layer classification (MIT-licensed project file).

Only a born-digital text layer is ground truth for assembly-time corrections. Per page:

* ``none``          no text at all
* ``ocr_invisible`` >= 80 % of the characters are invisible (render mode 3, or opacity 0): an OCR layer
* ``image_overlay`` a full-page image (> 80 % of the page area) is painted OVER >= 50 % of the characters
                    (text lying under a scan image)
* ``born_digital``  everything else (visible text, also on top of a background image)

Deterministic and cheap (``get_texttrace`` + ``get_bboxlog``); ``book_classes`` caches the result per book.
"""

from __future__ import annotations

import hashlib
import inspect
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import pymupdf

CLASSES = ("born_digital", "ocr_invisible", "image_overlay", "none")
INVISIBLE_SHARE = 0.80
IMAGE_AREA_SHARE = 0.80
COVERED_SHARE = 0.50
CACHE_NAME = "layer_class.json"


def _is_invisible(span: dict[str, Any]) -> bool:
    return span.get("type") == 3 or (span.get("opacity") is not None and float(span["opacity"]) <= 0.0)


def _inside(inner: tuple[float, ...], outer: tuple[float, ...], slack: float = 2.0) -> bool:
    return (inner[0] >= outer[0] - slack and inner[1] >= outer[1] - slack
            and inner[2] <= outer[2] + slack and inner[3] <= outer[3] + slack)


def classify_page(page: pymupdf.Page) -> dict[str, Any]:
    """``{"class", "chars", "invisible_chars", "covered_chars"}`` for one page."""
    spans = page.get_texttrace()
    counts = [(s, sum(1 for c in s.get("chars", ()) if not chr(c[0]).isspace())) for s in spans]
    total = sum(n for _, n in counts)
    info = {"class": "none", "chars": total, "invisible_chars": 0, "covered_chars": 0}
    if total == 0:
        return info
    invisible = sum(n for s, n in counts if _is_invisible(s))
    info["invisible_chars"] = invisible
    if invisible >= INVISIBLE_SHARE * total:
        info["class"] = "ocr_invisible"
        return info
    # bboxlog / texttrace boxes are in the UNROTATED page frame: clip against the unrotated page rect
    frame = page.rect * page.derotation_matrix
    page_area = max(frame.width * frame.height, 1.0)
    images = [
        (i, tuple(b[1])) for i, b in enumerate(page.get_bboxlog())
        if b[0] == "fill-image" and _area(pymupdf.Rect(b[1]) & frame) > IMAGE_AREA_SHARE * page_area
    ]
    covered = 0
    if images:
        first = min(i for i, _ in images)
        for s, n in counts:
            if _is_invisible(s) or s.get("seqno", first + 1) > first:
                continue
            if any(s.get("seqno", 0) < i and _inside(tuple(s["bbox"]), box) for i, box in images):
                covered += n
    info["covered_chars"] = covered
    info["class"] = "image_overlay" if covered >= COVERED_SHARE * total else "born_digital"
    return info


def _area(rect: pymupdf.Rect) -> float:
    return 0.0 if rect.is_empty else rect.width * rect.height


def safe_class(page: pymupdf.Page) -> str:
    """Class of the page; a page that cannot be analysed counts as ``none`` (never as a fake layer)."""
    try:
        return classify_page(page)["class"]
    except Exception:  # noqa: BLE001 - unreadable page: no usable layer
        return "none"


def classify_pdf(pdf_path: Path | str, pages: list[int] | None = None) -> dict[int, dict[str, Any]]:
    """Per-page classification (all pages by default). A page that fails to parse counts as ``none``."""
    out: dict[int, dict[str, Any]] = {}
    with pymupdf.open(pdf_path) as doc:
        for index in (range(doc.page_count) if pages is None else sorted(set(pages))):
            if not 0 <= index < doc.page_count:
                continue
            try:
                out[index] = classify_page(doc[index])
            except Exception:  # noqa: BLE001 - unreadable page: no usable layer
                out[index] = {"class": "none", "chars": 0, "invisible_chars": 0, "covered_chars": 0}
    return out


def aggregate(per_page: dict[int, dict[str, Any]]) -> dict[str, Any]:
    """Book level: page counts per class and the dominant class among pages that have text."""
    counts = Counter(p["class"] if isinstance(p, dict) else p for p in per_page.values())
    texty = {k: v for k, v in counts.items() if k != "none"}
    dominant = max(texty, key=lambda k: (texty[k], k == "born_digital")) if texty else "none"
    return {"pages": len(per_page), "counts": {c: counts.get(c, 0) for c in CLASSES}, "dominant": dominant}


def classifier_key() -> str:
    """Hash of everything that decides a class: this module's source (code and thresholds) and the PyMuPDF
    binding. A change of either invalidates cached classes by itself, with no hand-bumped version."""
    digest = hashlib.sha256(inspect.getsource(sys.modules[__name__]).encode())
    digest.update(repr((INVISIBLE_SHARE, IMAGE_AREA_SHARE, COVERED_SHARE, pymupdf.VersionBind)).encode())
    return digest.hexdigest()[:16]


def book_classes(pdf_path: Path | str, book_dir: Path | str, sha256: str, pages: list[int] | None = None,
                 page_count: int | None = None) -> dict[int, str]:
    """``{page index: class}`` for ``pages`` (all pages by default), with a per-book cache.

    The cache (``layer_class.json`` in the book work dir) holds the classes computed so far and is valid
    only for the same classifier key, source sha256 and page count; anything else is dropped and
    recomputed. Only the missing requested pages are classified, so a book is never fully walked for
    a few pages. Callers hold the PyMuPDF lock.
    """
    cache = Path(book_dir) / CACHE_NAME
    key = classifier_key()
    known: dict[int, str] = {}
    with pymupdf.open(pdf_path) as doc:
        count = doc.page_count
        if page_count is not None and page_count != count:
            raise ValueError(f"page count {count} does not match the plan ({page_count})")
        try:
            data = json.loads(cache.read_text(encoding="utf-8"))
            if data.get("key") == key and data.get("sha256") == sha256 and data.get("page_count") == count:
                known = {int(k): str(v) for k, v in data["pages"].items()}
        except (OSError, ValueError, KeyError, AttributeError, TypeError):
            pass
        wanted = list(range(count)) if pages is None else sorted({i for i in pages if 0 <= i < count})
        missing = [i for i in wanted if i not in known]
        for index in missing:
            known[index] = safe_class(doc[index])
    if missing:
        try:
            tmp = cache.with_suffix(".tmp")
            tmp.write_text(json.dumps({"key": key, "sha256": sha256, "page_count": count,
                                       "pages": {str(i): c for i, c in sorted(known.items())}}), encoding="utf-8")
            tmp.replace(cache)
        except OSError:
            pass
    return {i: known[i] for i in wanted}
