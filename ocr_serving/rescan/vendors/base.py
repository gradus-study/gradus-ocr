"""Converter base (MIT-licensed project file).

A converter turns one vendor's raw output into v2 page elements. The vendor's own shapes exist only inside
a converter; everything it returns is ``ConvertedPage(page_index, record, payload)``: the v2 page record
(norm1000 boxes in the unrotated ``page.rect`` frame, no ``vendor_raw`` yet) and the vendor payload for
``VendorArchive.write`` (the relative path it returns goes into ``record["vendor_raw"]``).
"""

from __future__ import annotations

from abc import ABC
import json
from typing import Any, NamedTuple

from ..geometry import rotate_bbox
from ..runner import parse_structured


class ConvertedPage(NamedTuple):
    page_index: int
    record: dict[str, Any]
    payload: dict[str, Any]


def round_box(box: list[float]) -> list[float]:
    """Clamp a norm1000 box to [0, 1000] and round to one decimal."""
    return [round(min(max(float(v), 0.0), 1000.0), 1) for v in box]


def check_structured(page_index: int, elements: list[dict[str, Any]]) -> None:
    """The elements must survive the runner's own parser (they are its raw page text)."""
    if parse_structured(json.dumps(elements, ensure_ascii=False)) is None:
        raise ValueError(f"page {page_index}: produced elements fail parse_structured")


class VendorConverter(ABC):
    """Base of the three converters; ``engine`` is the vendor engine id of v2 pages."""

    engine: str
    #: document-level ``ocr_pages`` engine (adapter and cache name)
    doc_engine: str
    #: ``repair.method`` of the runner raw page written by ``to_runner_raw``
    repair_method: str = "vendor_conversion"

    def to_runner_raw(
        self,
        record: dict[str, Any],
        plan_item: dict[str, Any],
        old_raw: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """The record as a runner raw page (``raw/pNNNN.json``) in the render frame of ``plan_item``.

        Page-frame boxes are rotated by ``plan_item["rotation"]`` so that ``runner._ocr_page_record``
        maps them back. Only ``split: none`` is defined (the runner's vertical halves need two answers)."""
        if plan_item.get("split", "none") != "none":
            raise ValueError("to_runner_raw supports only split 'none'")
        rotation = int(plan_item.get("rotation") or 0)
        elements: list[dict[str, Any]] = []
        for source in record.get("elements") or []:
            element: dict[str, Any] = {"category": source["category"], "content": source.get("content", "")}
            if isinstance(source.get("structure_issue"), str):
                element["structure_issue"] = source["structure_issue"]
            box = source.get("bbox")
            if box is not None:
                element["bbox"] = round_box(rotate_bbox(box, rotation) if rotation else list(box))
            elements.append(element)
        page_index = int(record["page_index"])
        check_structured(page_index, elements)
        half: dict[str, Any] = {
            "text": json.dumps(elements, ensure_ascii=False),
            "tokens": None,
            "error": None,
            "valid": True,
            "attempts": 1,
        }
        if old_raw:
            previous = (old_raw.get("halves") or {}).get("full") or {}
            half["text_salvaged"] = previous.get("text_original", previous.get("text"))
        engine = record.get("engine") or self.engine
        raw: dict[str, Any] = {
            "page_index": page_index,
            "rotation": rotation,
            "split": "none",
            "halves": {"full": half},
            "status": "ok",
            "reason": "",
            "retryable": False,
            "engine": engine,
            "repair": {
                "method": self.repair_method,
                "engine": engine,
                "original_error": (old_raw or {}).get("reason", ""),
                "elements_kept": len(elements),
                "elements_dropped": 0,
                "truncated": False,
                "lossy": False,
            },
        }
        if old_raw and old_raw.get("retries"):
            raw["retries"] = old_raw["retries"]
        return raw
