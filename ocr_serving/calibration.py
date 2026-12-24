"""Optional calibration file: measured init and per-page seconds of earlier runs (``--calibration PATH``).

``plan`` and ``run`` use the larger of the recent measured cold init and the default; nothing here reads
credentials or page text."""

from __future__ import annotations

import json
from pathlib import Path

from . import config
from .contract import _atomic_write_json, check_destination


def load(path: Path | None) -> list[dict]:
    if path is None:
        return []
    try:
        runs = json.loads(Path(path).read_text(encoding="utf-8")).get("runs", [])
    except (OSError, ValueError, AttributeError):
        return []
    return [r for r in runs if isinstance(r, dict)]


def recent_cold_init(path: Path | None) -> float | None:
    """Max measured cold fixed seconds (init plus call overhead) of the recent cold runs, else ``None``."""
    values = [float(r["container_s"]) - float(r.get("ocr_s", 0.0)) for r in load(path)[-config.CALIBRATION_RECENT:]
              if r.get("cold_start") and isinstance(r.get("container_s"), (int, float))]
    return max(values) if values else None


def record(path: Path, timing: dict, pages: int, ocr_s: float) -> None:
    """Append one run (container seconds, init, per-page seconds); keeps the last ``CALIBRATION_KEEP``."""
    target = check_destination(path)
    runs = load(target)
    runs.append({"cold_start": bool(timing.get("cold_start")), "init_s": float(timing.get("init_s") or 0.0),
                 "container_s": float(timing.get("container_s") or 0.0), "pages": int(pages),
                 "ocr_s": float(ocr_s), "per_page_s": round(ocr_s / pages, 4) if pages else None})
    _atomic_write_json(target, {"runs": runs[-config.CALIBRATION_KEEP:]})
