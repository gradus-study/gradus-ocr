"""Page rendering for OCR (MIT-licensed project file)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pymupdf

#: Longest allowed image side in pixels (documented cap): larger pages render at a lower dpi
#: so one image never exceeds what the model's max_pixels (2880 x 2880) can use anyway.
MAX_SIDE_PX = 4000


def image_name(page_index: int, half: str = "full") -> str:
    """Stable PNG name: ``p0007.png`` or ``p0007_L.png`` / ``p0007_R.png``."""
    suffix = {"full": "", "left": "_L", "right": "_R"}[half]
    return f"p{page_index:04d}{suffix}.png"


def render_page_pixmap(
    page: pymupdf.Page, rotation: int = 0, *, dpi: int = 170
) -> pymupdf.Pixmap:
    """Render ``page`` at ``dpi`` and turn the image clockwise by ``rotation``."""
    zoom = dpi / 72.0
    rect = page.rect
    longest = max(rect.width, rect.height) * zoom
    if longest > MAX_SIDE_PX:
        zoom *= MAX_SIDE_PX / longest
    matrix = pymupdf.Matrix(zoom, zoom)
    if rotation:
        # Positive angles turn the rendered image clockwise.
        matrix = matrix.prerotate(rotation)
    return page.get_pixmap(matrix=matrix, alpha=False)


def _half(pix: pymupdf.Pixmap, half: str) -> pymupdf.Pixmap:
    mid = pix.width // 2
    clip = pymupdf.IRect(0, 0, mid, pix.height) if half == "left" else pymupdf.IRect(mid, 0, pix.width, pix.height)
    out = pymupdf.Pixmap(pix.colorspace, clip, pix.alpha)
    stride = pix.n
    src = memoryview(pix.samples)
    dst = out.samples_mv
    width = clip.width * stride
    for row in range(pix.height):
        start = row * pix.stride + clip.x0 * stride
        dst[row * out.stride: row * out.stride + width] = src[start: start + width]
    return out


def render_item(doc: pymupdf.Document, item: dict[str, Any], out_dir: Path, *, dpi: int = 170) -> list[Path]:
    """Render one ``ocr`` plan entry (two files for a split page: left, then right)."""
    index = int(item["page_index"])
    pix = render_page_pixmap(doc[index], int(item.get("rotation") or 0), dpi=dpi)
    out_dir.mkdir(parents=True, exist_ok=True)
    if item.get("split") == "vertical":
        paths = []
        for half in ("left", "right"):
            path = out_dir / image_name(index, half)
            _half(pix, half).save(path)
            paths.append(path)
        return paths
    path = out_dir / image_name(index)
    pix.save(path)
    return [path]


def render_pages(
    pdf_path: Path, plan: list[dict[str, Any]], out_dir: Path, *, dpi: int = 170
) -> list[Path]:
    """Render the ``ocr`` pages of ``plan`` to PNG files in ``out_dir``.

    Returns the written paths in plan order (left half before right half). Pages whose
    longest side would exceed MAX_SIDE_PX (4000 px, about 340 dpi on A4 at 170 dpi is far
    below it; posters and maps hit it) render at a reduced dpi.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    with pymupdf.open(pdf_path) as doc:
        for item in plan:
            if item.get("action") == "ocr":
                written.extend(render_item(doc, item, out_dir, dpi=dpi))
    return written
