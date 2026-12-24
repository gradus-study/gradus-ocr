"""Shared synthetic fixtures for the re-scan runner tests (MIT-licensed; synthetic data only)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pymupdf
import pytest


@pytest.fixture(autouse=True)
def isolated_home(tmp_path, monkeypatch):
    monkeypatch.setenv("DEEPTUTOR_HOME", str(tmp_path / "home"))


def draw_lines(page, lines, fontname="helv", x=60, y0=120, size=9, step=14):
    for i, line in enumerate(lines):
        page.insert_text((x, y0 + step * i), line, fontname=fontname, fontsize=size)


def prose(count=30, tag="SYNTH"):
    return [f"{tag} line {i:02d} plain English prose for the text layer, no formulas here." for i in range(count)]


def draw_image(page, rect=None):
    pix = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 60, 60), False)
    pix.clear_with(120)
    page.insert_image(rect or page.rect, pixmap=pix)


def write_inventory(tmp_path: Path, rows: list[dict[str, Any]], tlf_a=(), tlf_b=()) -> Path:
    payload = {
        "rows": rows,
        "tlf_A": {f"/prod/{n}": {} for n in tlf_a},
        "tlf_B": {f"/prod/{n}": {} for n in tlf_b},
    }
    path = tmp_path / "inventory.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def row(filename, file_id="f", kb="KB", status="LOCAL_PDF", ext=None, **extra):
    return {"kb": kb, "filename": filename, "file_id": file_id, "status": status,
            "ext": ext if ext is not None else Path(filename).suffix, **extra}
