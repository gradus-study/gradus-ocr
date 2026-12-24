"""Rotation helpers for norm1000 boxes (MIT-licensed project file).

An OCR image is the page render rotated clockwise by ``rotation`` degrees
(0, 90, 180 or 270). Boxes the model returns are normalised (0..1000) against that
rotated image; ``unrotate_bbox`` maps them back to the unrotated page render, which
is the frame of ``page.rect`` (PDF points scale linearly from it).
"""

from __future__ import annotations

from collections.abc import Sequence

ROTATIONS = (0, 90, 180, 270)


def _clean(bbox: Sequence[float]) -> list[float]:
    x0, y0, x1, y1 = (float(v) for v in bbox)
    return [min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1)]


def rotate_point(x: float, y: float, rotation: int, size: float = 1000.0) -> tuple[float, float]:
    """Map a point of the unrotated frame to the frame rotated clockwise by ``rotation``."""
    r = rotation % 360
    if r == 0:
        return x, y
    if r == 90:
        return size - y, x
    if r == 180:
        return size - x, size - y
    if r == 270:
        return y, size - x
    raise ValueError(f"rotation must be a multiple of 90: {rotation}")


def unrotate_point(x: float, y: float, rotation: int, size: float = 1000.0) -> tuple[float, float]:
    """Inverse of ``rotate_point``."""
    return rotate_point(x, y, (360 - rotation) % 360, size)


def _map_bbox(bbox: Sequence[float], fn) -> list[float]:
    x0, y0, x1, y1 = _clean(bbox)
    pts = [fn(x, y) for x, y in ((x0, y0), (x1, y0), (x0, y1), (x1, y1))]
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    return [min(xs), min(ys), max(xs), max(ys)]


def rotate_bbox(bbox: Sequence[float], rotation: int) -> list[float]:
    return _map_bbox(bbox, lambda x, y: rotate_point(x, y, rotation))


def unrotate_bbox(bbox: Sequence[float], rotation: int) -> list[float]:
    return _map_bbox(bbox, lambda x, y: unrotate_point(x, y, rotation))
