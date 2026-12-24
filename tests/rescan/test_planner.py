"""Planner, geometry and render tests (MIT-licensed; synthetic data only)."""

from __future__ import annotations

import pymupdf
import pytest

from ocr_serving.rescan import planner
from ocr_serving.rescan.geometry import rotate_bbox, unrotate_bbox
from ocr_serving.rescan.planner import map_split_bbox, plan_pages
from ocr_serving.rescan.render import image_name, render_page_pixmap, render_pages

from .conftest import draw_image, draw_lines, prose


def _pdf(path, builders):
    with pymupdf.open() as doc:
        for build in builders:
            build(doc)
        doc.save(path)
    return path


def _text(doc, w=595, h=842):
    draw_lines(doc.new_page(width=w, height=h), prose())


def _scan(doc, w=595, h=842):
    draw_image(doc.new_page(width=w, height=h))


def test_constants_are_pinned():
    assert (planner.MIN_TEXT_CHARS, planner.MATH_FONT_MIN_CHARS, planner.SPLIT_ASPECT) == (40, 3, 1.25)
    assert planner.DEFAULT_DPI == 170


def test_formula_symbol_density_page_goes_to_ocr(tmp_path):
    def sym(doc):
        page = doc.new_page()
        draw_lines(page, ["SYNTH ∫ ∑ ∂ ≤ ≥ ≈ ∞ ∈ ∀ ∃ equation here for gate"] * 20, fontname="china-s")

    pdf = _pdf(tmp_path / "a.pdf", [_text, sym])
    plan = plan_pages(pdf, "pdf_text_layer_first")
    assert [p["action"] for p in plan] == ["text_layer", "ocr"]
    assert plan[1]["reason"] in ("math_symbols", "math_font")


def test_symbol_font_bullets_do_not_flag_a_page(tmp_path):
    def bullets(doc):
        page = doc.new_page()
        draw_lines(page, prose(25))
        page.insert_text((40, 130), "\u00b7", fontname="symb", fontsize=9)

    plan = plan_pages(_pdf(tmp_path / "a.pdf", [bullets]), "pdf_text_layer_first")
    assert plan[0]["action"] == "text_layer"


def test_blank_page_stays_text_layer_and_bad_layer_goes_to_ocr(tmp_path, monkeypatch):
    def blank(doc):
        doc.new_page()

    def garbled(doc):
        draw_lines(doc.new_page(), prose())

    real = planner.page_stats

    def fake_stats(page):
        stats = real(page)
        if page.number == 1:
            stats["bad_chars"] = stats["chars"]  # every character U+FFFD / private use
        return stats

    monkeypatch.setattr(planner, "page_stats", fake_stats)
    plan = plan_pages(_pdf(tmp_path / "a.pdf", [blank, garbled, _scan]), "pdf_text_layer_first")
    assert [(p["action"], p["reason"]) for p in plan] == [
        ("text_layer", "blank"), ("ocr", "bad_text_layer"), ("ocr", "no_text_layer")]
    assert [p["scan"] for p in plan] == [True, True, True]


def test_split_only_for_scans_and_uses_rotated_aspect(tmp_path):
    def wide_text(doc):
        draw_lines(doc.new_page(width=842, height=595), prose())

    pdf = _pdf(tmp_path / "a.pdf", [lambda d: _scan(d, 842, 595), wide_text, lambda d: _scan(d, 595, 842)])
    plan = plan_pages(pdf, "pdf_full_ocr")
    assert [p["split"] for p in plan] == ["vertical", "none", "none"]
    # A landscape scan that the book rotation turns upright-portrait is not a spread.
    plan90 = plan_pages(pdf, "pdf_full_ocr", book_rotation=90)
    assert [p["split"] for p in plan90] == ["none", "none", "vertical"]
    assert plan90[0]["rotation"] == 90


def test_text_layer_rotation_from_line_direction_and_page_rotation(tmp_path):
    def up(doc):
        page = doc.new_page()
        for i in range(25):
            page.insert_text((80 + 14 * i, 800), f"SYNTH rotated line {i} more text to pass the limit", fontsize=9, rotate=90)

    def turned(doc):
        page = doc.new_page()
        draw_lines(page, prose())
        page.set_rotation(90)

    pdf = _pdf(tmp_path / "a.pdf", [_text, up, turned])
    plan = plan_pages(pdf, "pdf_full_ocr", book_rotation=180)
    assert plan[0]["rotation"] == 0
    assert plan[1]["rotation"] == 90   # text reads bottom to top: turn the image clockwise
    assert plan[2]["rotation"] == 270  # page displayed 90 clockwise: undo it


def test_bad_arguments(tmp_path):
    pdf = _pdf(tmp_path / "a.pdf", [_text])
    with pytest.raises(ValueError):
        plan_pages(pdf, "markdown")
    with pytest.raises(ValueError):
        plan_pages(pdf, "pdf_full_ocr", book_rotation=45)
    with pytest.raises(ValueError):
        map_split_bbox([0, 0, 1, 1], "top")


def test_split_bbox_midpoint_and_scale():
    assert map_split_bbox([200, 100, 600, 900], "left") == [100.0, 100.0, 300.0, 900.0]
    assert map_split_bbox([200, 100, 600, 900], "right") == [600.0, 100.0, 800.0, 900.0]


@pytest.mark.parametrize("rotation", [0, 90, 180, 270])
def test_unrotate_inverts_rotate(rotation):
    box = [100.0, 200.0, 300.0, 250.0]
    assert unrotate_bbox(rotate_bbox(box, rotation), rotation) == pytest.approx(box)


def test_render_rotation_matches_geometry_and_names(tmp_path):
    with pymupdf.open() as doc:
        page = doc.new_page(width=200, height=100)
        page.draw_rect(pymupdf.Rect(0, 0, 30, 30), fill=(1, 0, 0), color=None)
        pix = render_page_pixmap(page, 90, dpi=72)
        assert (pix.width, pix.height) == (100, 200)
        assert pix.pixel(pix.width - 4, 3)[:3] == (255, 0, 0)  # top-left moved to top-right
        doc.save(tmp_path / "a.pdf")
    plan = [{"page_index": 0, "action": "ocr", "rotation": 0, "split": "vertical", "reason": "", "scan": True}]
    paths = render_pages(tmp_path / "a.pdf", plan, tmp_path / "out", dpi=72)
    assert [p.name for p in paths] == [image_name(0, "left"), image_name(0, "right")] == ["p0000_L.png", "p0000_R.png"]
    left, right = (pymupdf.Pixmap(str(p)) for p in paths)
    assert (left.width, right.width) == (100, 100) and left.pixel(3, 3)[:3] == (255, 0, 0)
    assert right.pixel(3, 3)[:3] == (255, 255, 255)


def test_render_skips_text_layer_pages_and_caps_size(tmp_path):
    with pymupdf.open() as doc:
        doc.new_page(width=3000, height=3000)
        doc.new_page()
        doc.save(tmp_path / "a.pdf")
    plan = [
        {"page_index": 0, "action": "ocr", "rotation": 0, "split": "none", "reason": "", "scan": True},
        {"page_index": 1, "action": "text_layer", "rotation": 0, "split": "none", "reason": "", "scan": False},
    ]
    paths = render_pages(tmp_path / "a.pdf", plan, tmp_path / "out")
    assert [p.name for p in paths] == ["p0000.png"]
    assert max(pymupdf.Pixmap(str(paths[0])).width, pymupdf.Pixmap(str(paths[0])).height) <= 4000


# ------------------------------------------------------------------ robustness


def test_math_font_regex_covers_tx_px_euclid_and_drops_cmr():
    names = ["ABCDEF+TXMI", "rtxmi", "pxsy", "TXSYA", "Euclid-Math", "MathematicalPi-One", "CMMI10", "Mathematica1"]
    assert all(planner.MATH_FONT_RE.search(planner._font_key(n)) for n in names)
    assert not any(planner.MATH_FONT_RE.search(n) for n in ("CMR10", "CMBX12", "Helvetica", "Times-Roman"))
    assert planner.CODEPOINT_GATED_FONT_RE.search("STIXGeneral") and planner.CODEPOINT_GATED_FONT_RE.search("Symbol")


def test_math_code_points_include_math_alphanumerics_but_not_ohm_mu_minus():
    assert planner._is_math_char("\U0001d44e") and planner._is_math_char("α") and planner._is_math_char("∫")
    assert not any(planner._is_math_char(c) for c in ("Ω", "μ", "−", "a"))


def test_book_level_math_font_discovery_flags_pages_using_it(tmp_path):
    def sym(doc):
        page = doc.new_page()
        draw_lines(page, ["SYNTH ∫ ∑ ∂ ≤ ≥ ≈ ∞ ∈ ∀ ∃ equation gate line"] * 8, fontname="china-s")

    def tagged(doc):
        page = doc.new_page()
        draw_lines(page, prose(10))
        page.insert_text((60, 500), "SYNTH special notation here", fontname="cour", fontsize=9)

    builders = [sym] * 6 + [_text] * 30 + [tagged]
    # flagged pages (6 symbol pages) use only the CJK font; Courier is on 1 of 37 pages and not on flagged ones.
    plan = plan_pages(_pdf(tmp_path / "a.pdf", builders), "pdf_text_layer_first")
    assert plan[-1]["action"] == "text_layer"
    assert [p["reason"] for p in plan[:6]] == ["math_symbols"] * 6

    discovered = planner.discover_math_fonts(
        [__import__("collections").Counter({"X": 5, "Rare": 5}) for _ in range(6)]
        + [__import__("collections").Counter({"X": 5}) for _ in range(70)],
        flagged=list(range(6)),
    )
    assert discovered == {"Rare"}  # on all flagged pages, on 6/76 of the book; X is on everything


def test_short_pages_and_bookmark_targets_stay_text_layer(tmp_path):
    def short(doc):
        doc.new_page().insert_text((60, 100), "Part Two", fontname="helv", fontsize=20)

    def short_with_image(doc):
        page = doc.new_page()
        page.insert_text((60, 100), "Photo", fontname="helv", fontsize=20)
        draw_image(page, pymupdf.Rect(100, 200, 300, 300))

    def short_bookmarked(doc):
        page = doc.new_page()
        page.insert_text((60, 100), "Chapter", fontname="helv", fontsize=20)
        draw_image(page, pymupdf.Rect(100, 200, 300, 300))

    pdf = tmp_path / "a.pdf"
    with pymupdf.open() as doc:
        for build in (_text, short, short_with_image, short_bookmarked):
            build(doc)
        doc.set_toc([[1, "Chapter", 4]])
        doc.save(pdf)
    plan = plan_pages(pdf, "pdf_text_layer_first")
    assert [(p["action"], p["reason"]) for p in plan] == [
        ("text_layer", "text_layer"), ("text_layer", "short_text"),
        ("ocr", "no_text_layer"), ("text_layer", "short_text")]


def test_symbol_encoded_private_use_glyphs_count_but_bullets_do_not():
    assert planner._is_symbol_font_math("") and planner._is_symbol_font_math("")  # times, paren
    assert not planner._is_symbol_font_math("") and not planner._is_symbol_font_math("a")


# ---------------------------------------------------------- fake text layers


def _fake_layer_pdf(tmp_path):
    from .test_layerclass import _full_image, born, invisible, under_scan  # noqa: F401

    path = tmp_path / "fake.pdf"
    with pymupdf.open() as doc:
        for build in (born, invisible, under_scan):
            build(doc)
        doc.save(path)
    return path


def test_invisible_and_overlay_layers_are_not_usable(tmp_path):
    from ocr_serving.rescan.planner import KIND_FULL_OCR, KIND_TEXT_LAYER_FIRST, plan_pages

    path = _fake_layer_pdf(tmp_path)
    plan = plan_pages(path, KIND_TEXT_LAYER_FIRST)
    assert [(p["action"], p["reason"], p["scan"]) for p in plan] == [
        ("text_layer", "text_layer", False), ("ocr", "ocr_text_layer", True), ("ocr", "ocr_text_layer", True)]
    full = plan_pages(path, KIND_FULL_OCR)
    assert [(p["action"], p["reason"], p["scan"]) for p in full] == [
        ("ocr", "full_ocr", False), ("ocr", "ocr_text_layer", True), ("ocr", "ocr_text_layer", True)]


def test_fast_mode_eligibility(tmp_path, monkeypatch):
    from ocr_serving.rescan import planner

    path = _fake_layer_pdf(tmp_path)
    assert planner.fast_mode_eligible(path)[0] is False  # 3 pages: far below the page threshold
    monkeypatch.setattr(planner, "FAST_MODE_MIN_PAGES", 2)
    ok, stats = planner.fast_mode_eligible(path)
    assert ok is False and stats["usable_born_digital"] == 1 and stats["pages"] == 3
    monkeypatch.setattr(planner, "FAST_MODE_MIN_SHARE", 0.3)
    assert planner.fast_mode_eligible(path)[0] is True
    good = tmp_path / "good.pdf"
    with pymupdf.open() as doc:
        for _ in range(3):
            from .test_layerclass import born
            born(doc)
        doc.save(good)
    assert planner.fast_mode_eligible(good) == (True, {"pages": 3, "usable_born_digital": 3, "share": 1.0})


def test_failing_classification_is_not_a_fake_layer(tmp_path, monkeypatch):
    from ocr_serving.rescan import layerclass
    from ocr_serving.rescan.planner import KIND_TEXT_LAYER_FIRST, plan_pages

    monkeypatch.setattr(layerclass, "classify_page", lambda page: (_ for _ in ()).throw(RuntimeError("bad page")))
    plan = plan_pages(_fake_layer_pdf(tmp_path), KIND_TEXT_LAYER_FIRST)
    assert [p["action"] for p in plan] == ["text_layer"] * 3  # no abort, no page treated as fake


def test_fake_layer_keeps_text_rotation_and_never_splits(tmp_path):
    from ocr_serving.rescan.planner import KIND_FULL_OCR, plan_pages

    path = tmp_path / "wide.pdf"
    with pymupdf.open() as doc:
        for _ in range(2):
            page = doc.new_page(width=900, height=500)  # a spread-shaped page
            for i, line in enumerate(prose(10)):
                page.insert_text((60, 100 + 14 * i), line, fontsize=9, render_mode=3)
        doc.save(path)
    plan = plan_pages(path, KIND_FULL_OCR)
    assert [(p["reason"], p["split"], p["rotation"], p["scan"]) for p in plan] == [("ocr_text_layer", "none", 0, True)] * 2


def test_fast_mode_counts_short_pages_like_the_planner(tmp_path, monkeypatch):
    from ocr_serving.rescan import planner

    path = tmp_path / "short.pdf"
    with pymupdf.open() as doc:
        for i in range(4):
            page = doc.new_page()
            page.insert_text((60, 100), f"SYNTH title {i}", fontsize=14)  # 12 chars: short text-only page
        doc.save(path)
    monkeypatch.setattr(planner, "FAST_MODE_MIN_PAGES", 2)
    ok, stats = planner.fast_mode_eligible(path)
    assert ok is True and stats["usable_born_digital"] == 4
    plan = planner.plan_pages(path, planner.KIND_TEXT_LAYER_FIRST)
    assert [p["reason"] for p in plan] == ["short_text"] * 4
