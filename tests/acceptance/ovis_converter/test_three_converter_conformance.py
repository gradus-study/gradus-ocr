"""Three-converter conformance: the same synthetic page through the Paddle, MinerU and OvisOCR3 converters must give the
same block sequence in DeepTutor's read side (ConsistencyGate, OvisOcrBlockAdapter). Needs a checkout of the
Gradus main repository on ``PYTHONPATH``; skipped without it. Offline, synthetic data only."""

from __future__ import annotations

import json
import re
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pymupdf
import pytest

OCR_ROOT = Path(__file__).resolve().parents[3]  # repository root

pytest.importorskip("deeptutor.services.rag.tm_blocks.consistency")
pytest.importorskip("scripts.rescan.vendors")

from deeptutor.services.rag.tm_blocks import AdapterSource, TmBlocksDocument  # noqa: E402
from deeptutor.services.rag.tm_blocks.consistency import ConsistencyGate  # noqa: E402
from deeptutor.services.rag.tm_blocks.ocr_adapters import OvisOcrBlockAdapter  # noqa: E402
from ocr_serving.rescan.geometry import rotate_bbox  # noqa: E402
from ocr_serving.rescan.vendors import OvisOcr3Converter, VendorArchive  # noqa: E402
from scripts.rescan.vendors import MinerUVlmConverter, PaddleVlConverter  # noqa: E402

SYNTH_PDF_PT = (400.0, 600.0)
OVIS_W, OVIS_H = 1000, 1000
MINERU_EXPECTED_DIFFERENCE = "SYNTH conformance title"  # MinerU has no doc_title: text_level 1 -> paragraph_title


def _gate(strict: bool = True) -> Any:
    return ConsistencyGate(strict=strict)


def v2_doc(pages: list[dict[str, Any]], engine: str = "ovisocr") -> dict[str, Any]:
    return {"schema": "ocr_pages", "version": 2, "engine": engine, "engine_version": "gate-fixture", "pages": pages}


def _source(pdf: Path, payload: dict[str, Any], asset_dir: Path, tag: str) -> AdapterSource:
    return AdapterSource(
        path=pdf,
        kb_dir=pdf.parent.parent,
        document_key=pdf.name,
        source_digest="b" * 64,
        parsed=SimpleNamespace(
            ocr_pages=payload,
            asset_dir=asset_dir,
            engine=payload["engine"],
            parser_signature=f"gate-{tag}",
        ),
    )


def _convert(adapter: Any, pdf: Path, payload: dict[str, Any], asset_dir: Path, tag: str = "x") -> TmBlocksDocument:
    return adapter.convert(_source(pdf, payload, asset_dir, tag))


@pytest.fixture
def pdf_path(tmp_path: Path) -> Path:
    """Two synthetic pages: 400x600 pt and A4. Text is the single word SYNTH plus a page label."""
    path = tmp_path / "raw" / "synthetic.pdf"
    path.parent.mkdir(parents=True)
    with pymupdf.open() as pdf:
        first = pdf.new_page(width=400, height=600)
        first.insert_text((40, 60), "SYNTH page one")
        second = pdf.new_page(width=595, height=842)
        second.insert_text((40, 60), "SYNTH page two")
        pdf.save(path)
    return path


@pytest.fixture
def asset_dir(tmp_path: Path) -> Path:
    path = tmp_path / "images"
    path.mkdir()
    return path


# conformance suite (three converters)

#: Synthetic conformance page (norm1000 bbox in the page frame). Expected difference listed in the test.
CONFORMANCE: list[tuple[str, str, list[float]]] = [
    ("doc_title", "SYNTH conformance title", [100, 40, 900, 80]),
    ("paragraph_title", "SYNTH section one", [100, 100, 600, 130]),
    ("text", "SYNTH inline $x$ in text.", [100, 150, 900, 200]),
    ("display_formula", "$$ x = 1 $$", [200, 220, 800, 260]),
    ("formula_number", "(1)", [820, 225, 900, 255]),
    ("figure_title", "SYNTH table caption", [100, 280, 900, 295]),
    ("table", "<table><tr><td>SYNTH</td></tr></table>", [100, 300, 900, 400]),
    ("image", "", [100, 420, 500, 600]),
    ("figure_title", "SYNTH figure caption", [100, 610, 500, 630]),
    ("header", "SYNTH header", [100, 10, 900, 30]),
    ("footer", "SYNTH footer", [100, 950, 900, 980]),
    ("number", "7", [880, 990, 920, 1000]),
    ("footnote", "SYNTH footnote", [100, 880, 900, 900]),
    ("algorithm", "total = 0\nfor i in range(3):\n    total += i\n    print(total)", [100, 650, 900, 720]),
]


def _paddle_block(label: str, content: str, bbox_px: list[float]) -> dict[str, Any]:
    return {"block_label": label, "block_content": content, "block_bbox": list(bbox_px)}


def _paddle_line(pages: list[list[dict[str, Any]]], *, width: int = 800, height: int = 1200, log_id: str = "L1") -> dict:
    results = [{"prunedResult": {"width": width, "height": height, "parsing_res_list": blocks}} for blocks in pages]
    return {
        "logId": log_id,
        "result": {
            "layoutParsingResults": results,
            "dataInfo": {"pages": [{"width": width, "height": height} for _ in pages]},
        },
    }


def _mineru_dir(root: Path, items: list[dict[str, Any]], *, pages: int = 1) -> Path:
    """Synthetic MinerU result directory: content_list, content_list_v2, model, layout (norm1000 items)."""
    root.mkdir(parents=True, exist_ok=True)
    (root / "gate_content_list.json").write_text(json.dumps(items), encoding="utf-8")
    (root / "gate_content_list_v2.json").write_text(json.dumps([{} for _ in range(pages)]), encoding="utf-8")
    (root / "gate_model.json").write_text(json.dumps([{} for _ in range(pages)]), encoding="utf-8")
    layout = {
        "_backend": "vlm",
        "pdf_info": [
            {"page_size": [400, 600], "para_blocks": [{"bbox": [40, 24, 360, 48]}]} for _ in range(pages)
        ],
    }
    (root / "layout.json").write_text(json.dumps(layout), encoding="utf-8")
    return root


def _paddle_for_conformance() -> dict[str, Any]:
    blocks = []
    for label, content, box in CONFORMANCE:
        px = [box[0] * 0.8, box[1] * 1.2, box[2] * 0.8, box[3] * 1.2]  # 800x1200 px for the 400x600 pt page
        blocks.append(_paddle_block(label, content, px))
    return _paddle_line([blocks])


def _mineru_for_conformance(root: Path) -> Path:
    items = [
        {"type": "text", "text": "SYNTH conformance title", "text_level": 1, "bbox": [100, 40, 900, 80], "page_idx": 0},
        {"type": "text", "text": "SYNTH section one", "text_level": 2, "bbox": [100, 100, 600, 130], "page_idx": 0},
        {"type": "text", "text": "SYNTH inline $x$ in text.", "bbox": [100, 150, 900, 200], "page_idx": 0},
        {"type": "equation", "text": "x = 1 \\tag{1}", "bbox": [200, 220, 800, 260], "page_idx": 0},
        {
            "type": "table",
            "table_caption": ["SYNTH table caption"],
            "table_body": "<table><tr><td>SYNTH</td></tr></table>",
            "bbox": [100, 300, 900, 400],
            "page_idx": 0,
        },
        {"type": "image", "image_caption": ["SYNTH figure caption"], "bbox": [100, 420, 500, 600], "page_idx": 0},
        {"type": "header", "text": "SYNTH header", "bbox": [100, 10, 900, 30], "page_idx": 0},
        {"type": "footer", "text": "SYNTH footer", "bbox": [100, 950, 900, 980], "page_idx": 0},
        {"type": "page_number", "text": "7", "bbox": [880, 990, 920, 1000], "page_idx": 0},
        {"type": "page_footnote", "text": "SYNTH footnote", "bbox": [100, 880, 900, 900], "page_idx": 0},
        {
            "type": "algorithm",
            "code_body": "total = 0\nfor i in range(3):\n    total += i\n    print(total)",
            "bbox": [100, 650, 900, 720],
            "page_idx": 0,
        },
    ]
    return _mineru_dir(root, items)


def _ovis_for_conformance(rotation: int = 0) -> dict[str, Any]:
    body = []
    for label, content, box in CONFORMANCE:
        bbox = rotate_bbox(box, rotation) if rotation else list(box)
        body.append({"category": label, "content": content, "bbox": [round(v, 1) for v in bbox]})
    return {
        "page_index": 0,
        "rotation": rotation,
        "split": "none",
        "halves": {"full": {"text": json.dumps(body, ensure_ascii=False), "valid": True, "attempts": 1}},
        "status": "ok",
        "retries": 0,
    }


def _block_seq(document: TmBlocksDocument) -> list[dict[str, Any]]:
    rows = []
    for page in document.pages:
        for block in page.blocks:
            rows.append(
                {
                    "kind": block.kind,
                    "heading_level": block.heading_level,
                    "text": re.sub(r"\s+", "", block.text),
                    "latex": re.sub(r"\s+", "", block.latex or ""),
                    "caption": list(block.caption),
                    "footnote": list(block.footnote),
                    "has_table": bool(block.table_html),
                    "bbox": block.bbox,
                }
            )
    return rows


def test_ovis_reference_conformance_three_converters(tmp_path: Path, pdf_path: Path, asset_dir: Path):
    entry_dir = tmp_path / "book"
    entry_dir.mkdir()
    archive = VendorArchive
    paddle_conv = PaddleVlConverter()
    mineru_conv = MinerUVlmConverter()
    ovis_conv = OvisOcr3Converter()
    plan = {"page_index": 0, "rotation": 0, "split": "none", "action": "ocr", "reason": "gate", "scan": True}

    p_page = paddle_conv.convert_job([_paddle_for_conformance()], page_map=[0], pdf_sizes_pt={0: SYNTH_PDF_PT})[0]
    m_page = mineru_conv.convert_dir(_mineru_for_conformance(tmp_path / "mineru"), page_map=[0])[0]
    o_page = ovis_conv.convert_page(_ovis_for_conformance(), plan, OVIS_W, OVIS_H)
    sequences = {}
    for name, page in (("paddle", p_page), ("mineru", m_page), ("ovis", o_page)):
        record = dict(page.record)
        record["vendor_raw"] = archive.write(entry_dir, 0, record["engine"], page.payload)
        doc = v2_doc([record], engine="ovisocr")
        report = _gate(strict=True).check(doc, page_count=1, entry_dir=entry_dir)
        assert report.ok, f"{name}: {[i.code for i in report.issues]}"
        document = _convert(OvisOcrBlockAdapter(), pdf_path, doc, asset_dir, name)
        sequences[name] = _block_seq(document)
    reference = sequences["ovis"]
    assert {row["kind"] for row in reference} >= {"heading", "text", "equation", "table", "image", "furniture", "code"}
    for name in ("paddle", "mineru"):
        seq = sequences[name]
        assert len(seq) == len(reference), name
        for mine, ref in zip(seq, reference):
            assert mine["kind"] == ref["kind"], name
            if mine["text"] != MINERU_EXPECTED_DIFFERENCE.replace(" ", ""):
                assert mine["heading_level"] == ref["heading_level"], name
            assert mine["text"] == ref["text"], name
            assert mine["latex"] == ref["latex"], name
            assert mine["caption"] == ref["caption"], name
            assert mine["footnote"] == ref["footnote"], name
            assert mine["has_table"] == ref["has_table"], name
            if ref["bbox"] is not None:
                assert mine["bbox"] == pytest.approx(ref["bbox"], abs=0.7), name
