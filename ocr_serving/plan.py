"""Offline planning: PDF items, deterministic batching, cost estimate and guard. No modal, no network."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import hashlib
import math
import re
from pathlib import Path

from . import config


@dataclass(frozen=True)
class PdfItem:
    name: str
    sha256: str
    page_count: int


@dataclass(frozen=True)
class Estimate:
    gpu_seconds: float
    usd: float
    calls: int
    pages: int
    cold_start: bool


class CostRefused(Exception):
    """The estimate exceeds the per-call USD cap."""


def items_from_paths(paths: Sequence[Path]) -> list[PdfItem]:
    import pymupdf

    items: list[PdfItem] = []
    for path in paths:
        path = Path(path)
        try:
            data = path.read_bytes()
            with pymupdf.open(stream=data, filetype="pdf") as doc:
                pages = doc.page_count
        except Exception as exc:  # noqa: BLE001 - unreadable or not a PDF
            raise ValueError(f"cannot read PDF {path.name}: {type(exc).__name__}") from exc
        if pages <= 0:
            raise ValueError(f"PDF {path.name} has no pages")
        items.append(PdfItem(name=path.name, sha256=hashlib.sha256(data).hexdigest(), page_count=pages))
    return items


def batch_pdfs(items: Sequence[PdfItem], max_pages_per_call: int) -> list[list[PdfItem]]:
    """Greedy, order-preserving batches of at most ``max_pages_per_call`` pages. A PDF is never split."""
    if (type(max_pages_per_call) is not int
            or not 1 <= max_pages_per_call <= config.MAX_PAGES_PER_CALL_CAP):
        raise ValueError(f"max_pages_per_call must be an int in [1, {config.MAX_PAGES_PER_CALL_CAP}]")
    for item in items:
        if item.page_count > max_pages_per_call:
            raise ValueError(f"{item.name}: {item.page_count} pages exceed the per-call limit {max_pages_per_call}")
    batches: list[list[PdfItem]] = []
    current: list[PdfItem] = []
    used = 0
    for item in items:
        if current and used + item.page_count > max_pages_per_call:
            batches.append(current)
            current, used = [], 0
        current.append(item)
        used += item.page_count
    if current:
        batches.append(current)
    return batches


def estimate(calls: Sequence[Sequence[PdfItem]], *, cold_start: bool = True,
             cold_init_s: float | None = None) -> Estimate:
    """``cold_init_s``: a measured cold fixed time per call (calibration); the larger of it and the default
    ``FIXED_S_PER_CALL + COLD_EXTRA_S`` is used for cold calls."""
    cold_fixed = config.FIXED_S_PER_CALL + config.COLD_EXTRA_S
    if cold_init_s is not None and math.isfinite(cold_init_s):
        cold_fixed = max(cold_fixed, float(cold_init_s))
    seconds = 0.0
    pages_total = 0
    for call in calls:
        pages = sum(item.page_count for item in call)
        pages_total += pages
        seconds += ((cold_fixed if cold_start else config.FIXED_S_PER_CALL)
                    + pages * config.SECONDS_PER_PAGE * (1 + config.RERUN_MARGIN))
    return Estimate(gpu_seconds=seconds, usd=seconds * config.PRICE_PER_GPU_S, calls=len(calls),
                    pages=pages_total, cold_start=cold_start)


def check_max_usd(max_usd: float) -> float:
    if isinstance(max_usd, bool) or not isinstance(max_usd, (int, float)) or not math.isfinite(max_usd) \
            or max_usd <= 0:
        raise ValueError("max_usd must be a finite number > 0")
    return float(max_usd)


def guard(estimate: Estimate, max_usd: float) -> None:
    cap = check_max_usd(max_usd)
    if estimate.usd > cap:
        raise CostRefused(f"estimated ${estimate.usd:.4f} exceeds the cap ${cap:.4f}")


def check_unique(items: Sequence[PdfItem]) -> None:
    """Identical PDFs (same sha256) are refused: the output is keyed by sha256."""
    seen: set[str] = set()
    for item in items:
        if item.sha256 in seen:
            raise ValueError(f"duplicate PDF content: {item.name}")
        seen.add(item.sha256)


def call_seconds(call: Sequence[PdfItem], *, cold_start: bool = True) -> float:
    return estimate([call], cold_start=cold_start).gpu_seconds


def timeout_for(call: Sequence[PdfItem], *, cold_start: bool = True, override: int | None = None) -> int:
    """Per-call timeout derived from the estimate; ``override`` is capped by ``TIMEOUT_S_CAP``."""
    if override is not None:
        if type(override) is not int or override < 1:
            raise ValueError("timeout override must be a positive int")
        return min(override, config.TIMEOUT_S_CAP)
    derived = math.ceil(call_seconds(call, cold_start=cold_start) * config.TIMEOUT_MULTIPLIER)
    return min(config.TIMEOUT_S_CAP, max(config.TIMEOUT_MIN_S, derived))


def worst_case_usd(calls: Sequence[Sequence[PdfItem]], *, cold_start: bool = True,
                   override: int | None = None) -> float:
    return sum(timeout_for(c, cold_start=cold_start, override=override) for c in calls) * config.PRICE_PER_GPU_S


_RUN_ID = re.compile(config.RUN_ID_PATTERN + r"\Z")


def check_run_id(run_id: str) -> str:
    if not isinstance(run_id, str) or not _RUN_ID.match(run_id):
        raise ValueError("run id must be 16 lowercase hex characters")
    return run_id
