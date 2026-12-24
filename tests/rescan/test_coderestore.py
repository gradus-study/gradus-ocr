"""Code-region restore tests (MIT-licensed; synthetic data only)."""

from __future__ import annotations

import json

import pymupdf
import pytest

from ocr_serving.rescan import coderestore, runner
from ocr_serving.rescan.coderestore import BookFonts, book_fonts, find_code_regions, restore_code

from .conftest import draw_lines, prose
from .test_runner import _go, _scan, _setup

CODE = [
    "total = compute(alpha, beta);",
    "for (i = 0; i < n; i++) {",
    "    total += table[i];",
    "}",
    "result = finish(total);",
]
PROSE_LONG = [f"SYNTH sentence {i:02d} of ordinary English prose that wraps around the page." for i in range(20)]


def _page(code_font="cour", prose_font="helv", code_lines=CODE, body_lines=PROSE_LONG, indent=True):
    doc = pymupdf.open()
    page = doc.new_page()
    draw_lines(page, body_lines, fontname=prose_font, y0=80, size=10, step=13)
    y = 400
    for line in code_lines:
        shift = (len(line) - len(line.lstrip())) * 6 if indent else 0
        page.insert_text((72 + shift, y), line.lstrip(), fontname=code_font, fontsize=10)
        y += 12
    return doc, page


def _norm(rect, page):
    r = page.rect
    return [round(rect.x0 / r.width * 1000), round(rect.y0 / r.height * 1000),
            round(rect.x1 / r.width * 1000), round(rect.y1 / r.height * 1000)]


def _code_box(page):
    return _norm(pymupdf.Rect(60, 388, 400, 388 + 12 * len(CODE) + 4), page)


def _el(cat, content, bbox):
    return {"category": cat, "content": content, "bbox": bbox}


def test_courier_block_detected_with_indentation():
    doc, page = _page()
    regions = find_code_regions(page, book_fonts(doc))
    assert len(regions) == 1 and regions[0].evidence == "mono" and len(regions[0].lines) == len(CODE)
    text = regions[0].text.split("\n")
    assert text[0] == CODE[0] and text[2].startswith("    total") and text[3] == "}"


def test_uniform_advance_without_any_monospace_evidence(monkeypatch):
    doc, page = _page()
    body = book_fonts(doc)
    monkeypatch.setattr(coderestore, "USE_MONO_FLAG", False)
    monkeypatch.setattr(coderestore, "USE_MONO_NAME", False)
    monkeypatch.setattr(coderestore, "MONO_FONT_RE", __import__("re").compile(r"(?!x)x"))
    regions = find_code_regions(page, body)
    assert [r.evidence for r in regions] == ["uniform"]  # the glyph advances alone give it away


def test_non_mono_font_differing_from_body_with_code_tokens():
    # bold serif code in a Helvetica book: no mono name, proportional advances
    doc, page = _page(code_font="tibo")
    regions = find_code_regions(page, book_fonts(doc))
    assert len(regions) == 1 and regions[0].evidence == "font"
    assert regions[0].text.split("\n")[0] == CODE[0]


def test_prose_paragraph_is_not_code():
    doc, page = _page(code_lines=[])
    assert find_code_regions(page, book_fonts(doc)) == []
    # same prose set in a different proportional font: differs from the body but no code tokens
    doc, page = _page(code_font="tibo", code_lines=[f"SYNTH aside {i} about the topic and nothing else" for i in range(5)])
    assert find_code_regions(page, book_fonts(doc)) == []
    # prose in a monospace face on a single line without tokens: not a block either
    doc, page = _page(code_lines=["plain words only here"])
    assert find_code_regions(page, book_fonts(doc)) == []


def test_italic_math_font_with_equals_is_not_code():
    doc, page = _page(code_font="tiit", code_lines=["f(x) = g(x) + h(y);", "u(x) = v(x) - w(x);", "z = y(x);"])
    assert find_code_regions(page, book_fonts(doc)) == []


def test_display_formula_over_code_is_replaced_and_real_formula_untouched():
    doc, page = _page()
    body = book_fonts(doc)
    formula = _el("display_formula", r"$$x_{i} = \sum_k a_k$$", [100, 120, 400, 160])
    over_code = _el("display_formula", r"$$\text{total} = c$$", _code_box(page))
    elements = [formula, over_code]
    replaced = restore_code(page, elements, body)
    assert (replaced.replaced, replaced.regions) == (1, 1)
    assert formula["category"] == "display_formula" and "content_ocr" not in formula
    assert over_code["category"] == "code" and over_code["category_ocr"] == "display_formula"
    assert over_code["content_ocr"] == r"$$\text{total} = c$$"
    assert over_code["content"].split("\n")[:2] == CODE[:2]


def test_text_and_algorithm_replaced_table_only_when_inside_and_fence_dropped():
    doc, page = _page()
    body = book_fonts(doc)
    box = _code_box(page)
    fenced = _el("algorithm", "```python\n" + "\n".join(CODE) + "\n```", box)
    assert restore_code(page, [fenced], body)[:2] == (1, 1)
    assert fenced["category"] == "code" and "```" not in fenced["content"]
    assert fenced["content_ocr"].startswith("```python")
    big_table = _el("table", "<table></table>", [0, 100, 1000, 900])  # code covers only a part of it
    text = _el("text", "x", box)
    assert restore_code(page, [big_table, text], body)[0] == 1
    assert big_table["category"] == "table"
    small_table = _el("table", "<table></table>", box)
    assert restore_code(page, [small_table], body)[0] == 1 and small_table["category"] == "code"


def test_consecutive_split_elements_of_one_listing_become_one_code_element():
    doc, page = _page()
    fonts = book_fonts(doc)
    box = _code_box(page)
    mid = (box[1] + box[3]) // 2
    top = _el("text", "a", [box[0], box[1], box[2], mid])
    bottom = _el("text", "b", [box[0], mid, box[2], box[3]])
    prose_el = _el("text", "SYNTH prose", [100, 80, 800, 120])
    elements = [prose_el, top, bottom]
    result = restore_code(page, elements, fonts)
    assert result.replaced == 2 and elements == [prose_el, top]
    assert top["category"] == "code" and top["content"].split("\n") == [c.lstrip() if not c.startswith(" ") else c for c in CODE]
    assert top["content_ocr"] == "a\nb" and top["bbox"][3] >= box[3] - 1


def test_element_mostly_prose_with_a_little_code_is_kept():
    doc, page = _page()
    body = book_fonts(doc)
    huge = _el("text", "prose and code", [0, 50, 1000, 600])
    assert restore_code(page, [huge], body)[0] == 0 and huge["category"] == "text"


def test_token_score_prose_vs_code():
    assert coderestore.token_score("Y = abs(X)") >= 2
    assert coderestore.token_score("int main(void) {") >= 2
    assert coderestore.token_score("This is an ordinary sentence about nothing in particular.") == 0
    assert coderestore.token_score("这是一个普通的中文句子，没有任何代码。 x = 1") == 0


# ------------------------------------------------------------------ assembly


def _book(doc):
    page = doc.new_page(width=595, height=842)
    draw_lines(page, PROSE_LONG, y0=80, size=10, step=13)
    for i, line in enumerate(CODE):
        page.insert_text((72, 400 + 12 * i), line.lstrip(), fontname="cour", fontsize=10)


def _hidden_book(doc):  # same page content but only as an invisible OCR layer under a scan
    page = doc.new_page(width=595, height=842)
    for i, line in enumerate(PROSE_LONG):
        page.insert_text((60, 80 + 13 * i), line, fontsize=10, render_mode=3)
    for i, line in enumerate(CODE):
        page.insert_text((72, 400 + 12 * i), line.lstrip(), fontname="cour", fontsize=10, render_mode=3)


def _answer(page_height=842.0):
    top, bottom = 388 / page_height * 1000, (388 + 12 * len(CODE) + 4) / page_height * 1000
    return json.dumps([{"category": "display_formula", "content": "$$ ocr garbage $$",
                        "bbox": [100, round(top), 700, round(bottom)]}])


def test_assembly_restores_on_born_digital_only(tmp_path):
    src, entry = _setup(tmp_path, [_book, _hidden_book, _scan])
    _go(tmp_path, src, runner.FakeBackend(respond=lambda prompt, name: _answer()))
    book = tmp_path / "work" / entry["sha256"][:16]
    plan = json.loads((book / "plan.json").read_text())
    assert [p["action"] for p in plan] == ["ocr"] * 3
    pages = json.loads((book / "ocr_pages.json").read_text())["pages"]
    first = pages[0]
    assert first["layer_class"] == "born_digital" and first["code_restored"] == 1
    el = first["elements"][0]
    assert el["category"] == "code" and el["content"].split("\n")[0] == CODE[0]
    assert el["content_ocr"] == "$$ ocr garbage $$" and el["category_ocr"] == "display_formula"
    for other in pages[1:]:  # invisible OCR layer and pure scan: untouched
        assert "code_restored" not in other and other["elements"][0]["category"] == "display_formula"
    assert pages[1]["layer_class"] == "ocr_invisible" and "layer_class" not in pages[2]
    raw = json.loads((book / "raw" / "p0000.json").read_text())
    assert "ocr garbage" in raw["halves"]["full"]["text"]  # raw untouched


def test_rules_version_and_fingerprint_cover_the_new_modules():
    assert runner.RULES_VERSION == "13e4-r1"
    assert {"layerclass", "coderestore"} <= set(runner._FINGERPRINT_MODULES)


def test_formula_font_with_math_symbols_is_not_a_code_font():
    lines = [f"C{i} = W(1 + S{i}) \u00b1 a" for i in range(8)]
    doc, page = _page(code_font="tibo", code_lines=lines)
    fonts = book_fonts(doc)
    assert fonts.code == frozenset() and find_code_regions(page, fonts) == []


def test_structure_issue_and_raw_engine_survive_assembly(tmp_path):
    answer = json.dumps([{"category": "table", "content": "x", "bbox": [100, 100, 300, 200],
                          "structure_issue": "matrix_flattened"},
                         {"category": "text", "content": "y", "bbox": [100, 300, 300, 400]}])
    src, entry = _setup(tmp_path, [_scan, _scan])
    _go(tmp_path, src, runner.FakeBackend(respond=lambda prompt, name: answer))
    book = tmp_path / "work" / entry["sha256"][:16]
    raw_path = book / "raw" / "p0001.json"
    raw = json.loads(raw_path.read_text())
    raw["engine"] = "paddleocr-vl-1.6"
    raw_path.write_text(json.dumps(raw))
    pdf = tmp_path / "src" / "b.pdf"
    runner.assemble_file(entry, str(pdf), str(tmp_path / "work"), {}, None, False)
    pages = json.loads((book / "ocr_pages.json").read_text())["pages"]
    assert pages[0]["elements"][0]["structure_issue"] == "matrix_flattened"
    assert "structure_issue" not in pages[0]["elements"][1] and "engine" not in pages[0]
    assert pages[1]["engine"] == "paddleocr-vl-1.6"


def test_blank_line_between_code_lines_is_kept():
    doc = pymupdf.open()
    page = doc.new_page()
    draw_lines(page, PROSE_LONG, y0=80, size=10, step=13)
    for y, line in ((400, "a = f(1);"), (412, "b = g(2);"), (436, "c = h(3);"), (448, "d = k(4);")):
        page.insert_text((72, y), line, fontname="cour", fontsize=10)
    regions = find_code_regions(page, book_fonts(doc))
    assert len(regions) == 1 and regions[0].text.split("\n") == ["a = f(1);", "b = g(2);", "", "c = h(3);", "d = k(4);"]


# ------------------------------------------------------- rows, coverage, guards


def _mono_page(rows, prose=True, extra=None):  # noqa: F811 - the flag shadows the conftest helper
    """Courier ``rows`` = [(x, y, text)]; Helvetica prose above."""
    doc = pymupdf.open()
    page = doc.new_page()
    if prose:
        draw_lines(page, PROSE_LONG, y0=80, size=10, step=13)
    for x, y, text in rows:
        page.insert_text((x, y), text, fontname="cour", fontsize=10)
    return doc, page


def _box(page, y0, y1, x0=60, x1=500):
    return _norm(pymupdf.Rect(x0, y0, x1, y1), page)


def test_trailing_comment_fragment_stays_in_its_row():
    rows = [(72, 400, "total = compute(a, b);"), (330, 400, "// explain"),
            (72, 412, "result = finish(total);"), (330, 412, "// more")]
    doc, page = _mono_page(rows)
    regions = find_code_regions(page, book_fonts(doc))
    assert len(regions) == 1 and len(regions[0].lines) == 2
    first = regions[0].text.split("\n")[0]
    assert first.startswith("total = compute(a, b);") and first.endswith("// explain") and "  " in first
    el = _el("text", "x", _box(page, 388, 424))
    assert restore_code(page, [el], book_fonts(doc)).replaced == 1
    assert "// explain" in el["content"] and "// more" in el["content"]


def test_eight_lines_blank_lines_and_one_more_are_one_element():
    rows = [(72, 400 + 12 * i, f"v{i} = f({i});") for i in range(8)] + [(72, 400 + 12 * 8 + 36, "w = g(9);")]
    doc, page = _mono_page(rows)
    el = _el("text", "x", _box(page, 388, 400 + 12 * 8 + 36 + 4))
    result = restore_code(page, [el], book_fonts(doc))
    assert result.replaced == 1 and el["category"] == "code"
    lines = el["content"].split("\n")
    assert len(lines) >= 10 and lines[-1] == "w = g(9);" and lines[0] == "v0 = f(0);" and "" in lines


def test_intro_sentence_plus_listing_in_one_element_is_skipped():
    doc, page = _mono_page([(72, 400 + 12 * i, f"v{i} = f({i});") for i in range(4)])
    page.insert_text((72, 385), "SYNTH the following listing shows the call", fontname="helv", fontsize=10)
    el = _el("text", "SYNTH the following listing shows the call\nv0 = f(0);", _box(page, 374, 450))
    assert restore_code(page, [el], book_fonts(doc)).replaced == 0 and el["category"] == "text"
    tight = _el("text", "v0 = f(0);", _box(page, 391, 450))  # the box around the listing alone is replaced
    assert restore_code(page, [tight], book_fonts(doc)).replaced == 1


def test_monospace_body_book_never_turns_prose_into_code():
    doc = pymupdf.open()
    page = doc.new_page()
    draw_lines(page, PROSE_LONG, fontname="cour", y0=80, size=10, step=13)
    fonts = book_fonts(doc)
    assert fonts.mono_body and find_code_regions(page, fonts) == []
    el = _el("text", "SYNTH sentence", _box(page, 70, 300))
    assert restore_code(page, [el], fonts).replaced == 0 and el["category"] == "text"
    assert not coderestore.BookFonts(frozenset({"courier"}), frozenset(), False).mono_body
    # uniform advances off as well
    monkeypatched = BookFonts(fonts.body, fonts.code, True)
    assert find_code_regions(page, monkeypatched) == []


def _manual_line(text, font="CenturyX", total=None, **kw):
    from collections import Counter

    n = total or len(text.replace(" ", ""))
    return coderestore.Line(text, (0, 0, 100, 10), 0.0, 10.0, Counter({font: n}), total=n, **kw)


def test_cjk_prose_in_a_code_font_is_neither_code_nor_weak():
    fonts = BookFonts(frozenset({"yahei"}), frozenset({"centuryx"}))
    assert coderestore._kind(_manual_line("Y = abs(X)"), fonts) == "strong:font"
    assert coderestore._kind(_manual_line("c = actxcontrol(a,b) 使用名称值对组"), fonts) is None
    assert coderestore._kind(_manual_line("progid — 编程标识符"), fonts) is None
    assert coderestore._kind(_manual_line("x = f(y) % 这是注释内容"), fonts) in ("strong:font", "weak")  # CJK only after the comment marker
    assert coderestore._kind(_manual_line("1.5708"), fonts) == "weak"
    # a body-family line is never strong, even when it looks like code
    assert coderestore._kind(_manual_line("Y = abs(X)", font="Yahei"), fonts) is None


def test_pseudocode_veto_glyphs_math_fonts_and_ocr_latex():
    from collections import Counter

    rows = [_manual_line("I0 ← ROW(PIVOT)")]
    rows[0].evidence = "mono"
    assert coderestore._pseudocode(rows, {"category": "text", "content": ""})
    ok = [_manual_line("x = 1×3 + a ± b % ← comment")]
    ok[0].evidence = "mono"
    assert not coderestore._pseudocode(ok, {"category": "text", "content": ""})  # x, plus-minus, comment arrow
    italic = _manual_line("a = f(b) + c(d)")
    italic.math_chars, italic.evidence = italic.total, "font"
    assert coderestore._pseudocode([italic], {"category": "text", "content": ""})
    italic.evidence = "mono"  # the font rule is for non-monospace evidence only
    assert not coderestore._pseudocode([italic], {"category": "text", "content": ""})
    plain = _manual_line("a = f(b);")
    plain.evidence = "font"
    assert coderestore._pseudocode([plain], {"category": "algorithm", "content": r"$i \gets 1$"})
    assert not coderestore._pseudocode([plain], {"category": "algorithm", "content": "$ ls -l\ntotal 4"})
    assert not coderestore._pseudocode([plain], {"category": "display_formula", "content": r"$$ i \gets 1 $$"})


def test_pseudocode_veto_is_recorded_and_keeps_the_ocr_element():
    doc, page = _page()
    el = _el("algorithm", r"$i \gets 1$" + "\n" + "\n".join(CODE), _code_box(page))
    result = restore_code(page, [el], book_fonts(doc))
    assert (result.replaced, result.skipped) == (0, 1)
    assert el["category"] == "algorithm" and el["code_restore_skipped"] == "pseudocode" and "content_ocr" not in el


def test_formula_alnum_guard_ignores_control_words_and_unwraps_text():
    doc, page = _page()
    fonts = book_fonts(doc)
    wrapped = _el("display_formula", r"$$\text{total} = \text{compute}(\text{alpha}, \text{beta}) \quad \frac{a}{b}$$",
                  _code_box(page))
    assert restore_code(page, [wrapped], fonts).replaced == 1
    longer = _el("display_formula", r"$$\text{" + "word " * 60 + "}$$", _code_box(page))
    assert restore_code(page, [longer], fonts).replaced == 0
    assert coderestore._ocr_alnum(r"\frac{a}{b} \quad \text{while } x") == len("abwhilex")


def test_code_font_needs_tokens_mathematics_never_uses():
    # the formula font has `=` and calls but no `;`, braces, quotes, comments or keywords: not a code font
    formulas = [f"C{i} = W(1 + S{i}) + k(x)" for i in range(8)]
    doc, page = _page(code_font="tibo", code_lines=formulas)
    assert book_fonts(doc).code == frozenset() and find_code_regions(page, book_fonts(doc)) == []
    doc, page = _page(code_font="tibo", code_lines=[f"y{i} = abs(x{i});" for i in range(6)])
    assert book_fonts(doc).code == frozenset({"times"})


def test_one_line_syntax_region_in_a_code_font_survives():
    doc = pymupdf.open()
    first = doc.new_page()
    draw_lines(first, PROSE_LONG, y0=80, size=10, step=13)
    for i in range(6):
        first.insert_text((72, 400 + 12 * i), f"y{i} = abs(x{i});", fontname="tibo", fontsize=10)
    second = doc.new_page()
    draw_lines(second, PROSE_LONG, y0=80, size=10, step=13)
    second.insert_text((72, 300), "Y = abs(X);", fontname="tibo", fontsize=10)
    regions = find_code_regions(second, book_fonts(doc))
    assert len(regions) == 1 and regions[0].text == "Y = abs(X);"


def test_book_fonts_ignores_pages_with_a_fake_layer():
    doc = pymupdf.open()
    real = doc.new_page()
    draw_lines(real, PROSE_LONG, y0=80, size=10, step=13)
    fake = doc.new_page()
    for i in range(8):  # invisible OCR layer in another face that looks like code
        fake.insert_text((72, 100 + 12 * i), f"y{i} = abs(x{i});", fontname="tibo", fontsize=10, render_mode=3)
    for i in range(20):
        fake.insert_text((72, 300 + 12 * i), PROSE_LONG[i], fontname="cour", fontsize=10, render_mode=3)
    fonts = book_fonts(doc)
    assert fonts.code == frozenset() and not fonts.mono_body and fonts.body == frozenset({"helvetica"})


def test_family_strips_style_suffixes_only():
    fam = coderestore._family
    assert fam("ABCDEF+Times-Italic") == "times" and fam("Arial-BoldMT") == "arial"
    assert fam("CenturySchoolbook-Bold") == "centuryschoolbook" and fam("Helvetica-BoldOblique") == "helvetica"
    assert fam("CMITT10") == "cmitt10" and fam("Bitstream Vera Sans") == "bitstream vera sans"
    assert fam("LucidaConsole") == "lucidaconsole" and fam("Blacksmith") == "blacksmith"


def test_nbsp_becomes_a_space():
    doc, page = _mono_page([(72, 400, "a = f(1);  // c"), (72, 412, "b = g(2);")])
    text = find_code_regions(page, book_fonts(doc))[0].text
    assert " " not in text


# ------------------------------------------------------------------ assembly


def test_assembly_locks_classifies_only_ocr_pages_and_survives_font_errors(tmp_path, monkeypatch):
    seen = []
    real = runner.book_classes

    def spy(pdf, book_dir, sha, pages=None, page_count=None):
        seen.append((runner._MUPDF.locked(), list(pages or [])))
        return real(pdf, book_dir, sha, pages, page_count)

    monkeypatch.setattr(runner, "book_classes", spy)
    monkeypatch.setattr(runner, "book_fonts", lambda doc: (_ for _ in ()).throw(RuntimeError("boom")))
    src, entry = _setup(tmp_path, [_book, _hidden_book, _scan])
    _go(tmp_path, src, runner.FakeBackend(respond=lambda prompt, name: _answer()))
    assert seen and all(locked for locked, _ in seen) and seen[-1][1] == [0, 1, 2]
    pages = json.loads((tmp_path / "work" / entry["sha256"][:16] / "ocr_pages.json").read_text())["pages"]
    assert pages[0]["code_restore_error"].startswith("book_fonts RuntimeError")
    assert pages[0]["elements"][0]["category"] == "display_formula"  # the book is still assembled, OCR kept


def test_fingerprint_changes_with_the_new_modules(monkeypatch):
    base = runner.code_fingerprint()
    real = runner.inspect.getsource

    for name in ("coderestore", "layerclass"):
        monkeypatch.setattr(runner.inspect, "getsource",
                            lambda obj, n=name: real(obj) + "# changed" if getattr(obj, "__name__", "").endswith(n) else real(obj))
        assert runner.code_fingerprint() != base, name
    monkeypatch.undo()
    assert runner.code_fingerprint() == base
