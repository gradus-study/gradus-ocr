"""Text-layer element tests (MIT-licensed; synthetic data only)."""

from __future__ import annotations

import pymupdf

from ocr_serving.rescan import textlayer
from ocr_serving.rescan.textlayer import furniture_key, heading_matches, is_caption, join_lines, text_layer_elements

from .conftest import draw_image, draw_lines, prose


def _cats(rec):
    return [(e["category"], e["content"]) for e in rec["elements"]]


def test_constants_are_pinned():
    assert textlayer.HEADER_PAGE_SHARE == 0.30 and textlayer.BAND_FRACTION == 0.08
    assert textlayer.HEADING_SIZE_RATIO == 1.2 and textlayer.CAPTION_MAX_GAP_PT == 28.0


def test_join_lines_rules():
    assert join_lines(["con-", "tinues here", "end"]) == "continues here end"
    assert join_lines(["中文第一行", "第二行"]) == "中文第一行第二行"
    assert join_lines(["well-", "Known", "x"]) == "well- Known x"
    assert join_lines([" ", ""]) == ""


def test_furniture_key_collapses_digits():
    assert furniture_key("Page 12 of 300") == furniture_key("page 7 of 9") == "page # of #"


def test_footer_page_numbers_detected_and_body_stays_text(tmp_path):
    with pymupdf.open() as doc:
        for i in range(8):
            page = doc.new_page(width=595, height=842)
            draw_lines(page, prose(20))
            page.insert_text((290, 820), f"{i + 1}", fontname="helv", fontsize=9)
        doc.save(tmp_path / "a.pdf")
    rec = text_layer_elements(tmp_path / "a.pdf")
    for r in rec:
        cats = [e["category"] for e in r["elements"]]
        assert "footer" in cats and "header" not in cats
        assert all(e["source"] == "text_layer" for e in r["elements"])
        assert all(0 <= v <= 1000 for e in r["elements"] for v in e["bbox"])
    assert rec[0]["bbox_space"] == "norm1000" and rec[0]["image_width"] == round(595 * 170 / 72)


def test_headers_need_enough_pages(tmp_path):
    with pymupdf.open() as doc:
        for _ in range(2):
            page = doc.new_page()
            page.insert_text((60, 30), "SYNTH HEADER", fontname="helv", fontsize=9)
            draw_lines(page, prose(10))
        doc.save(tmp_path / "a.pdf")
    rec = text_layer_elements(tmp_path / "a.pdf")
    assert all(e["category"] != "header" for r in rec for e in r["elements"])


def test_pages_argument_limits_output(tmp_path):
    with pymupdf.open() as doc:
        for _ in range(5):
            draw_lines(doc.new_page(), prose(5))
        doc.save(tmp_path / "a.pdf")
    assert [r["page_index"] for r in text_layer_elements(tmp_path / "a.pdf", [3, 1, 99])] == [1, 3]


def test_bookmark_headings_split_a_block(tmp_path):
    with pymupdf.open() as doc:
        page = doc.new_page()
        page.insert_text((60, 80), "1.2 Basic Concepts", fontname="helv", fontsize=9)
        page.insert_text((60, 94), "Body sentence follows the heading directly here.", fontname="helv", fontsize=9)
        page2 = doc.new_page()
        page2.insert_text((60, 80), "Part One", fontname="helv", fontsize=9)
        draw_lines(page2, prose(5))
        doc.set_toc([[1, "Part One", 2], [2, "Basic Concepts", 1]])
        doc.save(tmp_path / "a.pdf")
    first, second = text_layer_elements(tmp_path / "a.pdf")
    assert ("paragraph_title", "1.2 Basic Concepts") in _cats(first)
    assert any(c == "text" and t.startswith("Body sentence") for c, t in _cats(first))
    assert second["elements"][0]["category"] == "doc_title"


def test_font_size_rule_without_bookmarks(tmp_path):
    with pymupdf.open() as doc:
        page = doc.new_page()
        page.insert_text((60, 70), "Chapter heading", fontname="helv", fontsize=18)
        draw_lines(page, prose(20), y0=110)
        page.insert_text((60, 500), "A long sentence in body size that ends with a full stop.", fontname="helv", fontsize=20)
        doc.save(tmp_path / "a.pdf")
    rec = text_layer_elements(tmp_path / "a.pdf")[0]
    cats = dict((t, c) for c, t in _cats(rec))
    assert cats["Chapter heading"] == "paragraph_title"
    assert cats["A long sentence in body size that ends with a full stop."] == "text"


def test_table_html_replaces_text_and_caption_is_linked(tmp_path):
    with pymupdf.open() as doc:
        page = doc.new_page()
        draw_lines(page, ["SYNTH intro paragraph before the table."], y0=60)
        x0, y0, cw, rh = 60, 100, 100, 24
        for r in range(4):
            page.draw_line((x0, y0 + r * rh), (x0 + 3 * cw, y0 + r * rh))
        for c in range(4):
            page.draw_line((x0 + c * cw, y0), (x0 + c * cw, y0 + 3 * rh))
        for r in range(3):
            for c in range(3):
                page.insert_text((x0 + c * cw + 6, y0 + r * rh + 16), f"c{r}{c}", fontname="helv", fontsize=9)
        page.insert_text((60, 190), "Table 3.1 SYNTH values", fontname="helv", fontsize=9)
        draw_image(page, pymupdf.Rect(60, 260, 260, 360))
        page.insert_text((60, 380), "图 2-3 示意图", fontname="china-s", fontsize=9)
        page.insert_text((60, 500), "Figure skating is a sport discussed in the surrounding prose text here.", fontname="helv", fontsize=9)
        doc.save(tmp_path / "a.pdf")
    rec = text_layer_elements(tmp_path / "a.pdf")[0]
    tables = [e for e in rec["elements"] if e["category"] == "table"]
    assert len(tables) == 1 and tables[0]["content"].startswith("<table>") and "<td>c11</td>" in tables[0]["content"]
    assert not any(e["content"] == "c11" for e in rec["elements"])
    captions = [e["content"] for e in rec["elements"] if e["category"] == "figure_title"]
    assert captions == ["Table 3.1 SYNTH values", "图 2-3 示意图"]
    assert [e["category"] for e in rec["elements"]].count("image") == 1
    prose_el = [e for e in rec["elements"] if e["content"].startswith("Figure skating")]
    assert prose_el and prose_el[0]["category"] == "text"


def test_caption_and_heading_helpers():
    assert is_caption("Fig. 4 Something") and is_caption("表 12-3 数据") and not is_caption("Figures of speech abound")
    assert heading_matches("1.2basicconcepts", "basicconcepts") and not heading_matches("x", "basicconcepts")


# ------------------------------------------------------------------ robustness


def _doc_with(tmp_path, builders, name="a.pdf"):
    with pymupdf.open() as doc:
        for build in builders:
            build(doc)
        doc.save(tmp_path / name)
    return tmp_path / name


def test_clean_text_strips_c1_controls_and_maps_private_use_bullets():
    assert textlayer.clean_text("a\x85b\x9fc\x01d") == "abcd"
    assert textlayer.clean_text(" item") == "• item"


def test_margin_line_numbers_are_dropped_but_isolated_numbers_stay(tmp_path):
    def code_page(doc):
        page = doc.new_page()
        for i in range(8):
            page.insert_text((40, 100 + 12 * i), str(i + 1), fontname="helv", fontsize=9)
            page.insert_text((80, 100 + 12 * i), f"int value{i} = compute{i}(argument);", fontname="helv", fontsize=9)

    def table_page(doc):
        page = doc.new_page()
        page.insert_text((40, 100), "5", fontname="helv", fontsize=9)
        page.insert_text((80, 100), "apples are here and there", fontname="helv", fontsize=9)

    first, second = text_layer_elements(_doc_with(tmp_path, [code_page, table_page]))
    text = " ".join(e["content"] for e in first["elements"])
    assert "int value0" in text and not any(t.isdigit() for t in text.split()[:3])
    assert "1 int" not in text and "5 int" not in text
    assert "5 apples" in " ".join(e["content"] for e in second["elements"])


def test_code_block_becomes_algorithm_with_indentation_and_listing_caption(tmp_path):
    def build(doc):
        page = doc.new_page()
        draw_lines(page, prose(15), y0=60)
        page.insert_text((60, 300), "int main(void) {", fontname="cour", fontsize=9)
        page.insert_text((60 + 4 * 5.4, 312), "return 0;", fontname="cour", fontsize=9)
        page.insert_text((60, 324), "}", fontname="cour", fontsize=9)
        page.insert_text((60, 345), "Listing 4.2 Minimal program", fontname="helv", fontsize=9)

    rec = text_layer_elements(_doc_with(tmp_path, [build]))[0]
    code = [e for e in rec["elements"] if e["category"] == "algorithm"]
    assert len(code) == 1
    assert code[0]["content"].split("\n") == ["int main(void) {", "    return 0;", "}"]
    assert [e["content"] for e in rec["elements"] if e["category"] == "figure_title"] == ["Listing 4.2 Minimal program"]
    assert textlayer.is_caption("Listing 12 Example")


def test_vector_figure_becomes_image_and_absorbs_labels(tmp_path):
    def build(doc):
        page = doc.new_page()
        draw_lines(page, prose(6), y0=60)
        for i in range(20):
            page.draw_rect(pymupdf.Rect(80 + 12 * i, 200 + 5 * i, 100 + 12 * i, 230 + 5 * i), color=(0, 0, 1))
        page.insert_text((120, 260), "label A", fontname="helv", fontsize=8)
        page.insert_text((60, 360), "Figure 1.1 Diagram", fontname="helv", fontsize=9)

    rec = text_layer_elements(_doc_with(tmp_path, [build]))[0]
    cats = [(e["category"], e["content"]) for e in rec["elements"]]
    assert [c for c, _ in cats].count("image") == 1
    assert not any(t == "label A" for _, t in cats)
    assert ("figure_title", "Figure 1.1 Diagram") in cats


def test_position_based_running_header_with_changing_text(tmp_path):
    def build(i):
        def make(doc):
            page = doc.new_page()
            page.insert_text((60, 30), f"Chapter {'ABCDEFGHIJ'[i]} {'zq' * (i + 2)} title", fontname="helv", fontsize=9)
            draw_lines(page, prose(10))
        return make

    recs = text_layer_elements(_doc_with(tmp_path, [build(i) for i in range(10)]))
    assert all(any(e["category"] == "header" and e["content"].startswith("Chapter") for e in r["elements"]) for r in recs)


def test_repeated_and_full_page_images_are_dropped_unique_images_stay(tmp_path):
    def build(i):
        def make(doc):
            page = doc.new_page()
            draw_lines(page, prose(5), y0=300)
            logo = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 40, 40), False)
            logo.clear_with(200)
            page.insert_image(pymupdf.Rect(20, 20, 80, 80), pixmap=logo)
            if i == 0:
                uniq = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 50, 50), False)
                uniq.clear_with(30)
                page.insert_image(pymupdf.Rect(100, 500, 250, 600), pixmap=uniq)
            if i == 1:
                big = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 50, 50), False)
                big.clear_with(90)
                page.insert_image(pymupdf.Rect(0, 0, 595, 842), pixmap=big, overlay=False, keep_proportion=False)
        return make

    recs = text_layer_elements(_doc_with(tmp_path, [build(i) for i in range(6)]))
    counts = [sum(e["category"] == "image" for e in r["elements"]) for r in recs]
    assert counts == [1, 0, 0, 0, 0, 0]


def test_tables_on_rotated_pages_are_found_in_displayed_coordinates(tmp_path):
    def build(rotation):
        def make(doc):
            page = doc.new_page()
            x0, y0, cw, rh = 60, 100, 100, 24
            for r in range(4):
                page.draw_line((x0, y0 + r * rh), (x0 + 3 * cw, y0 + r * rh))
            for c in range(4):
                page.draw_line((x0 + c * cw, y0), (x0 + c * cw, y0 + 3 * rh))
            for r in range(3):
                for c in range(3):
                    page.insert_text((x0 + c * cw + 6, y0 + r * rh + 16), f"c{r}{c}", fontname="helv", fontsize=9)
            page.set_rotation(rotation)
        return make

    for rotation in (0, 90, 270):
        rec = text_layer_elements(_doc_with(tmp_path, [build(rotation)], f"r{rotation}.pdf"))[0]
        tables = [e for e in rec["elements"] if e["category"] == "table"]
        assert len(tables) == 1 and "<td>c21</td>" in tables[0]["content"], rotation
        x0, y0, x1, y1 = tables[0]["bbox"]
        if rotation == 0:
            assert (x1 - x0) > (y1 - y0)
        else:
            assert (y1 - y0) > (x1 - x0)  # the table runs along the long displayed side


def test_table_cell_text_keeps_spaces_and_cjk(tmp_path):
    def build(doc):
        page = doc.new_page()
        x0, y0, cw, rh = 60, 100, 160, 24
        for r in range(3):
            page.draw_line((x0, y0 + r * rh), (x0 + 2 * cw, y0 + r * rh))
        for c in range(3):
            page.draw_line((x0 + c * cw, y0), (x0 + c * cw, y0 + 2 * rh))
        page.insert_text((x0 + 6, y0 + 16), "two words here", fontname="helv", fontsize=9)
        page.insert_text((x0 + cw + 6, y0 + 16), "中文单元格", fontname="china-s", fontsize=9)
        page.insert_text((x0 + 6, y0 + rh + 16), "b", fontname="helv", fontsize=9)
        page.insert_text((x0 + cw + 6, y0 + rh + 16), "d", fontname="helv", fontsize=9)

    rec = text_layer_elements(_doc_with(tmp_path, [build]))[0]
    html_text = next(e["content"] for e in rec["elements"] if e["category"] == "table")
    assert "<td>two words here</td>" in html_text and "<td>中文单元格</td>" in html_text


def test_numbered_heading_rule_and_font_rule_on_pages_without_bookmark(tmp_path):
    def build(doc):
        page = doc.new_page()
        page.insert_text((60, 70), "2.3 Clock Generation", fontname="hebo", fontsize=9)
        draw_lines(page, prose(20), y0=110)
        page.insert_text((60, 500), "3.1 means that the value is one of those used here.", fontname="helv", fontsize=9)
        page.insert_text((60, 600), "Large Title Without Number", fontname="helv", fontsize=18)
        page2 = doc.new_page()
        page2.insert_text((60, 70), "Bookmarked", fontname="helv", fontsize=9)
        doc.set_toc([[1, "Bookmarked", 2]])

    first, second = text_layer_elements(_doc_with(tmp_path, [build]))
    cats = {e["content"]: e["category"] for e in first["elements"]}
    assert cats["2.3 Clock Generation"] == "paragraph_title"
    assert cats["3.1 means that the value is one of those used here."] == "text"
    assert cats["Large Title Without Number"] == "paragraph_title"  # book has a TOC, this page has no entry
    assert second["elements"][0]["category"] == "doc_title"


def test_generic_subheadings_become_text_but_unique_and_bookmarked_headings_stay(tmp_path):
    def build(doc):
        for i in range(12):
            page = doc.new_page()
            page.insert_text((60, 70), "Examples", fontname="helv", fontsize=14)
            page.insert_text((60, 100), f"Unique Topic {'ABCDEFGHIJKL'[i]}{'xyz'[i % 3] * (i + 1)}", fontname="helv", fontsize=14)
            draw_lines(page, prose(15), y0=150)
        doc.set_toc([[1, "Bookmarked", 1]])
        doc[0].insert_text((60, 130), "Bookmarked", fontname="helv", fontsize=9)

    recs = text_layer_elements(_doc_with(tmp_path, [build]))
    for rec in recs[1:]:
        cats = {e["content"]: e["category"] for e in rec["elements"]}
        assert cats["Examples"] == "text"
        assert [c for t, c in cats.items() if t.startswith("Unique Topic")] == ["paragraph_title"]
    assert any(e["category"] == "doc_title" for e in recs[0]["elements"])
    assert textlayer.heading_key("See  Also 12") == textlayer.heading_key("see also 7")


def test_a_heading_seen_on_too_few_pages_is_not_generic(tmp_path):
    def build(doc):
        for i in range(12):
            page = doc.new_page()
            if i < 2:
                page.insert_text((60, 70), "Rare Heading", fontname="helv", fontsize=14)
            draw_lines(page, prose(15), y0=150)

    recs = text_layer_elements(_doc_with(tmp_path, [build]))
    assert recs[0]["elements"][0]["category"] == "paragraph_title"


def _line(text, y, x0=20.0):
    return (0, int(y), [{"text": text, "bbox": [x0, y, x0 + 8, y + 10]}], (x0, y, x0 + 8, y + 10))


def test_margin_number_accepts_only_ascii_digits():
    for bad in ("³", "①", "②", "٣", "１", "\x1d9x"):
        assert not textlayer._is_margin_number(bad), bad
    assert textlayer._is_margin_number("12") and textlayer._is_margin_number(" 7 ")


def test_margin_drops_survive_unicode_digit_spans():
    lines = [_line(t, 100 + 20 * i, x0=(250.0 if t in ("³", "①") else 20.0))
             for i, t in enumerate(["1", "2", "³", "3", "①", "4", "\x1d5"])]
    lines.append((9, 0, [{"text": "body text", "bbox": [200.0, 100.0, 300.0, 110.0]}], (200.0, 100.0, 300.0, 110.0)))
    drops = textlayer._margin_drops(lines)  # must not raise ValueError
    assert {d[0] for d in drops} == {0}  # ascii-digit lines (incl. one with a control-char prefix) dropped
    assert len(drops) == 5
