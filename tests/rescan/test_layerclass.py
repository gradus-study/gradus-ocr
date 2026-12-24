"""Text-layer classification tests (MIT-licensed; synthetic data only)."""

from __future__ import annotations

import json

import pymupdf
import pytest

from ocr_serving.rescan import layerclass
from ocr_serving.rescan.layerclass import aggregate, book_classes, classify_page, classify_pdf

from .conftest import draw_lines, prose


def _full_image(page):
    pix = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 60, 60), False)
    pix.clear_with(120)
    page.insert_image(page.rect, pixmap=pix, keep_proportion=False)


def _pdf(tmp_path, builders, name="c.pdf"):
    path = tmp_path / name
    with pymupdf.open() as doc:
        for build in builders:
            build(doc)
        doc.save(path)
    return path


def born(doc):
    draw_lines(doc.new_page(), prose(10))


def invisible(doc):
    page = doc.new_page()
    for i, line in enumerate(prose(10)):
        page.insert_text((60, 120 + 14 * i), line, fontsize=9, render_mode=3)


def under_scan(doc):  # text first, then a full-page scan image painted over it
    page = doc.new_page()
    draw_lines(page, prose(10))
    _full_image(page)


def on_background(doc):  # background image first, visible text on top: still born-digital
    page = doc.new_page()
    _full_image(page)
    draw_lines(page, prose(10))


def blank(doc):
    doc.new_page()


def scan(doc):
    _full_image(doc.new_page())


def test_page_classes(tmp_path):
    path = _pdf(tmp_path, [born, invisible, under_scan, on_background, blank, scan])
    got = {i: p["class"] for i, p in classify_pdf(path).items()}
    assert got == {0: "born_digital", 1: "ocr_invisible", 2: "image_overlay", 3: "born_digital",
                   4: "none", 5: "none"}


def test_invisible_threshold_is_share_based(tmp_path):
    def mostly(doc):
        page = doc.new_page()
        draw_lines(page, prose(2))
        for i, line in enumerate(prose(8)):
            page.insert_text((60, 200 + 14 * i), line, fontsize=9, render_mode=3)

    def half(doc):
        page = doc.new_page()
        draw_lines(page, prose(5))
        for i, line in enumerate(prose(5)):
            page.insert_text((60, 200 + 14 * i), line, fontsize=9, render_mode=3)

    path = _pdf(tmp_path, [mostly, half])
    with pymupdf.open(path) as doc:
        assert classify_page(doc[0])["class"] == "ocr_invisible"  # 80 % invisible
        assert classify_page(doc[1])["class"] == "born_digital"  # 50 % invisible


def test_small_image_is_not_an_overlay(tmp_path):
    def small(doc):
        page = doc.new_page()
        draw_lines(page, prose(10))
        pix = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 10, 10), False)
        page.insert_image(pymupdf.Rect(300, 300, 400, 400), pixmap=pix)

    with pymupdf.open(_pdf(tmp_path, [small])) as doc:
        assert classify_page(doc[0])["class"] == "born_digital"


def test_book_aggregate_and_cache(tmp_path, monkeypatch):
    path = _pdf(tmp_path, [born, born, invisible, scan])
    data = book_classes(path, tmp_path, "abc")
    assert data == {0: "born_digital", 1: "born_digital", 2: "ocr_invisible", 3: "none"}
    assert aggregate(data)["counts"] == {"born_digital": 2, "ocr_invisible": 1, "image_overlay": 0, "none": 1}
    assert aggregate(data)["dominant"] == "born_digital" and aggregate({})["dominant"] == "none"
    assert (tmp_path / layerclass.CACHE_NAME).is_file()
    calls = []
    real = layerclass.safe_class
    monkeypatch.setattr(layerclass, "safe_class", lambda page: calls.append(page.number) or real(page))
    assert book_classes(path, tmp_path, "abc") == data and calls == []  # served from the cache
    assert book_classes(path, tmp_path, "other") == data and calls == [0, 1, 2, 3]  # other source: recomputed


def test_only_requested_pages_are_classified_and_the_cache_grows(tmp_path, monkeypatch):
    path = _pdf(tmp_path, [born, invisible, born, scan])
    calls = []
    real = layerclass.safe_class
    monkeypatch.setattr(layerclass, "safe_class", lambda page: calls.append(page.number) or real(page))
    assert book_classes(path, tmp_path, "s", [1]) == {1: "ocr_invisible"} and calls == [1]
    assert book_classes(path, tmp_path, "s", [1, 2]) == {1: "ocr_invisible", 2: "born_digital"} and calls == [1, 2]
    assert json.loads((tmp_path / layerclass.CACHE_NAME).read_text())["pages"] == {"1": "ocr_invisible", "2": "born_digital"}


def test_cache_key_follows_code_thresholds_binding_and_page_count(tmp_path, monkeypatch):
    path = _pdf(tmp_path, [born, invisible])
    book_classes(path, tmp_path, "s")
    calls = []
    real = layerclass.safe_class
    monkeypatch.setattr(layerclass, "safe_class", lambda page: calls.append(page.number) or real(page))
    book_classes(path, tmp_path, "s")
    assert calls == []
    monkeypatch.setattr(layerclass, "INVISIBLE_SHARE", 0.5)  # a threshold change alone invalidates the cache
    book_classes(path, tmp_path, "s")
    assert calls == [0, 1]
    calls.clear()
    book_classes(path, tmp_path, "s")
    assert calls == []
    monkeypatch.setattr(layerclass.pymupdf, "VersionBind", "0.0.0")
    book_classes(path, tmp_path, "s")
    assert calls == [0, 1]
    with pytest.raises(ValueError):
        book_classes(path, tmp_path, "s", page_count=5)


def test_rotated_pages_are_classified_in_the_unrotated_frame(tmp_path):
    for rotation in (0, 90, 180, 270):
        with pymupdf.open() as doc:
            page = doc.new_page(width=400, height=600)
            page.set_rotation(rotation)
            page.insert_text((50, 100), "hidden text under the scan", fontsize=11)
            pix = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 60, 60), False)
            pix.clear_with(120)
            page.insert_image(page.rect * page.derotation_matrix, pixmap=pix, keep_proportion=False)
            assert classify_page(doc[0])["class"] == "image_overlay", rotation
        with pymupdf.open() as doc:
            page = doc.new_page(width=400, height=600)
            page.set_rotation(rotation)
            page.insert_text((50, 100), "visible text " * 5, fontsize=11)
            assert classify_page(doc[0])["class"] == "born_digital", rotation


def test_cropbox_offset_does_not_break_the_overlay_test(tmp_path):
    with pymupdf.open() as doc:
        page = doc.new_page(width=400, height=600)
        page.insert_text((50, 100), "hidden text under the scan", fontsize=11)
        _full_image(page)
        page.set_cropbox(pymupdf.Rect(20, 30, 380, 570))
        assert classify_page(page)["class"] == "image_overlay"


def test_safe_class_treats_a_failing_page_as_none():
    class Boom:
        def get_texttrace(self):
            raise RuntimeError("broken page")

    assert layerclass.safe_class(Boom()) == "none"
