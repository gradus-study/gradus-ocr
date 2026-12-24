"""Page element format v2: constants and structural validation.

``ocr_pages`` version 2 is the vendor-neutral page element format that the
OvisOCR3, PaddleOCR-VL and MinerU converters emit. Everything here is pure
Python and free of vendor shapes; the converters live in ``scripts/rescan/vendors``.

v2 differs from v1 in three ways: boxes are always ``norm1000`` (``pixel`` is
rejected), every OCR page names its engine and archived vendor response
(``vendor_raw``; checked by the consistency gate), and pages may carry an
``audit`` object.
"""

from __future__ import annotations

import math
import re
from typing import Any

#: PP-DocLayout classes plus the extensions ``code`` and ``seal``.
CATEGORIES: frozenset[str] = frozenset(
    {
        "header",
        "footer",
        "number",
        "header_image",
        "footer_image",
        "doc_title",
        "paragraph_title",
        "text",
        "content",
        "abstract",
        "reference",
        "reference_content",
        "vertical_text",
        "aside_text",
        "display_formula",
        "inline_formula",
        "formula_number",
        "figure_title",
        "table_title",
        "footnote",
        "vision_footnote",
        "image",
        "chart",
        "table",
        "algorithm",
        "seal",
        "code",
    }
)

#: Categories that may carry an empty ``content`` (the element is the picture).
VISUAL_CATEGORIES: frozenset[str] = frozenset(
    {"image", "chart", "header_image", "footer_image", "seal"}
)

#: Vendor engine ids of v2 pages (``manual`` is a separate, exempt value).
VENDOR_ENGINES: frozenset[str] = frozenset({"ovisocr3", "paddleocr-vl-1.6", "mineru-vlm"})
MANUAL_ENGINE = "manual"

BBOX_SPACE_V2 = "norm1000"
PAGE_SOURCES = ("ocr", "text_layer")

#: ASCII digits only and no trailing newline (``\Z``).
VENDOR_RAW_RE = re.compile(r"raw/vendor/p([0-9]{4,})\.([a-z0-9][a-z0-9.\-]*)\.json\Z")
ENGINE_SEGMENT_RE = re.compile(r"[a-z0-9][a-z0-9.\-]*\Z")

#: Keys of the vendors' own block shapes; they must not appear in v2 elements.
VENDOR_KEYS: frozenset[str] = frozenset(
    {
        "block_label",
        "block_bbox",
        "block_content",
        "block_id",
        "block_order",
        "block_polygon_points",
        "text_level",
        "page_idx",
        "type",
        "table_body",
        "code_body",
        "img_path",
        "list_items",
    }
)

AUDIT_FIELDS = {
    "retries": int,
    "sampling": dict,
    "repair_method": str,
    "replaced_text_sha256": str,
}


def vendor_raw_relpath(page_index: int, engine: str) -> str:
    """Relative path of a page's archived vendor response inside a cache entry."""
    if not isinstance(engine, str) or not ENGINE_SEGMENT_RE.match(engine):
        raise ValueError(f"engine is not a valid path segment: {engine!r}")
    if type(page_index) is not int or page_index < 0:
        raise ValueError(f"page_index must be a non-negative int: {page_index!r}")
    return f"raw/vendor/p{page_index:04d}.{engine}.json"


def clamp_norm1000(v: float) -> float:
    """Clamp a norm1000 coordinate to [0, 1000]."""
    return min(max(float(v), 0.0), 1000.0)


def norm1000_from_pixel(value: float, size: float) -> float:
    """A pixel coordinate of an image ``size`` pixels wide (or tall) in norm1000, clamped."""
    if not size or size <= 0:
        raise ValueError(f"image size must be positive: {size!r}")
    return clamp_norm1000(float(value) / float(size) * 1000.0)


def bbox_problem(bbox: Any) -> tuple[str, str] | None:
    """``(code, detail)`` for a bad norm1000 box (``bbox_shape``, ``bbox_range``), else ``None``."""
    if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
        return "bbox_shape", "bbox must be a list of 4 numbers"
    for value in bbox:
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            return "bbox_shape", "bbox values must be finite numbers"
    x0, y0, x1, y1 = (float(v) for v in bbox)
    if min(x0, y0, x1, y1) < 0 or max(x0, y0, x1, y1) > 1000 or x0 > x1 or y0 > y1:
        return "bbox_range", f"bbox out of range or reversed: {list(bbox)}"
    return None


class PageElementsValidator:
    """Structural rules of the v2 document (what ``validate_ocr_pages`` enforces for version 2).

    Category strictness, vendor files and LaTeX checks belong to the consistency gate.
    """

    def validate_page(self, record: Any) -> None:
        if not isinstance(record, dict):
            raise ValueError("ocr_pages page record must be an object")
        space = record.get("bbox_space")
        if space not in (None, "", BBOX_SPACE_V2):
            raise ValueError(f"v2 pages must use bbox_space 'norm1000', got {space!r}")
        if record.get("source") not in (None, *PAGE_SOURCES):
            raise ValueError(f"Unknown page source: {record.get('source')!r}")
        elements = record.get("elements")
        if not isinstance(elements, list):
            raise ValueError("ocr_pages page elements must be a list")
        for element in elements:
            if not isinstance(element, dict):
                raise ValueError("ocr_pages element must be an object")
            if element.get("source") not in (None, *PAGE_SOURCES):
                raise ValueError(f"Unknown element source: {element.get('source')!r}")
        audit = record.get("audit")
        if audit is not None:
            if not isinstance(audit, dict):
                raise ValueError("ocr_pages page audit must be an object")
            for key, kind in AUDIT_FIELDS.items():
                value = audit.get(key)
                if value is None:
                    continue
                if kind is int and isinstance(value, bool):
                    raise ValueError(f"audit.{key} must be an int")
                if not isinstance(value, kind):
                    raise ValueError(f"audit.{key} must be {kind.__name__}")


__all__ = [
    "AUDIT_FIELDS",
    "BBOX_SPACE_V2",
    "CATEGORIES",
    "MANUAL_ENGINE",
    "PageElementsValidator",
    "VENDOR_ENGINES",
    "VENDOR_KEYS",
    "VENDOR_RAW_RE",
    "VISUAL_CATEGORIES",
    "bbox_problem",
    "clamp_norm1000",
    "norm1000_from_pixel",
    "vendor_raw_relpath",
]
