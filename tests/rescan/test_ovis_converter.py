"""OvisOCR3 converter regression tests (synthetic data only)."""

from __future__ import annotations

import json
from typing import Any

import pytest

from ocr_serving.rescan import runner
from ocr_serving.rescan.vendors import OvisOcr3Converter


def test_ovis_converter_does_not_relabel_fallback_pages():
    plan = {"page_index": 0, "rotation": 0, "split": "none"}
    body = json.dumps([{"category": "text", "content": "SYNTH", "bbox": [1, 1, 9, 9]}])
    raw = {
        "page_index": 0, "rotation": 0, "split": "none", "status": "ok", "engine": "paddleocr-vl-1.6",
        "halves": {"full": {"text": body, "valid": True, "attempts": 1}},
    }
    with pytest.raises(ValueError):
        OvisOcr3Converter().convert_page(raw, plan, 1000, 1000)
    raw["engine"] = "ovisocr3"
    assert OvisOcr3Converter().convert_page(raw, plan, 1000, 1000).record["engine"] == "ovisocr3"


def test_ovis_payload_identifies_the_model_from_ocr_serving_config():
    from ocr_serving import config

    plan = {"page_index": 0, "rotation": 0, "split": "none"}
    body = json.dumps([{"category": "text", "content": "SYNTH", "bbox": [1, 1, 9, 9]}])
    raw = {"page_index": 0, "rotation": 0, "split": "none", "status": "ok", "engine": "ovisocr3",
           "halves": {"full": {"text": body, "valid": True, "attempts": 1}}}
    meta = OvisOcr3Converter().convert_page(raw, plan, 1000, 1000).payload["meta"]
    for key in ("model_id", "model_revision", "prompt", "dpi", "runtime"):
        assert meta[key] == config.OVIS_OCR_CONFIG[key]


# Ovis converter versus the runner record, and the to-runner raw round trip

OVIS_W, OVIS_H = 1000, 1000
TOL = 0.1


def _ovis_raw(index: int, rotation: int, split: str) -> dict[str, Any]:
    body = [
        {"category": "text", "content": "SYNTH o1", "bbox": [100.0, 100.0, 900.0, 200.0]},
        {"category": "text", "content": "SYNTH o2", "bbox": [100.0, 300.0, 400.0, 350.0]},
    ]
    if split == "vertical":
        halves = {
            "left": {"text": json.dumps(body), "valid": True, "attempts": 1},
            "right": {"text": json.dumps(body[:1]), "valid": True, "attempts": 1},
        }
    else:
        halves = {"full": {"text": json.dumps(body), "valid": True, "attempts": 1}}
    return {"page_index": index, "rotation": rotation, "split": split, "halves": halves, "status": "ok", "retries": 0}


@pytest.mark.parametrize("rotation, split", [(0, "none"), (90, "none"), (180, "none"), (270, "none"), (0, "vertical")])
def test_ovis_converter_matches_runner_record(rotation, split):
    conv = OvisOcr3Converter()
    plan = {"page_index": 3, "rotation": rotation, "split": split, "action": "ocr", "reason": "gate", "scan": True}
    raw = _ovis_raw(3, rotation, split)
    expected = runner._ocr_page_record(plan, raw, OVIS_W, OVIS_H)
    page = conv.convert_page(raw, plan, OVIS_W, OVIS_H)
    assert page.record["elements"] == expected["elements"]
    assert page.record["engine"] == "ovisocr3"
    assert page.payload["engine"] == "ovisocr3"
    assert page.payload["response"] == raw


@pytest.mark.parametrize("rotation", [90, 270])
def test_to_runner_raw_round_trip_restores_page_frame_bbox(rotation):
    conv = OvisOcr3Converter()
    plan = {"page_index": 3, "rotation": rotation, "split": "none", "action": "ocr", "reason": "gate", "scan": True}
    page = conv.convert_page(_ovis_raw(3, rotation, "none"), plan, OVIS_W, OVIS_H)
    back = conv.to_runner_raw(page.record, plan, None)
    again = runner._ocr_page_record(plan, back, OVIS_W, OVIS_H)
    assert len(again["elements"]) == len(page.record["elements"])
    for mine, theirs in zip(page.record["elements"], again["elements"]):
        assert theirs["category"] == mine["category"]
        assert theirs["bbox"] == pytest.approx(mine["bbox"], abs=TOL)

