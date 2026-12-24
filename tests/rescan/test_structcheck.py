"""structure check and structfix gate tests (MIT-licensed; synthetic data only, no book text)."""

from __future__ import annotations

import json
import shutil

import pymupdf
import pytest

from ocr_serving.rescan import runner, structcheck, structfix
from ocr_serving.rescan.layerfix import font_types, layer_glyphs
from ocr_serving.rescan.structcheck import (
    G,
    check,
    classify,
    latex_height,
    latex_struct,
    layer_structure,
    to_glyphs,
)

from .conftest import draw_lines, prose
from .test_runner import _go, _scan, _setup

W, H = 595.0, 842.0


def nx(x):
    return round(x / W * 1000, 1)


def ny(y):
    return round(y / H * 1000, 1)


# ----------------------------------------------------------------------------------------- synthetic glyphs


def glyph(c, x, oy, s=12.0, w=6.0, font="Helvetica", h=None):
    h = h if h is not None else 1.1 * s
    return G(c, x, oy - 0.85 * s, x + w, oy - 0.85 * s + h, oy, s, font)


def line(text, x, oy, s=12.0, step=7.0, font="Helvetica"):
    out = []
    for ch in text:
        if ch != " ":
            out.append(glyph(ch, x, oy, s, font=font))
        x += step
    return out


def grid(rows, cols, x0=100.0, y0=100.0, dx=20.0, dy=18.0, s=12.0, digit=lambda r, c: str((r + c) % 10)):
    return [glyph(digit(r, c), x0 + c * dx, y0 + r * dy, s) for r in range(rows) for c in range(cols)]


def bracket(c, x, top, bottom, s=12.0):
    return G(c, x, top, x + 4, bottom, (top + bottom) / 2, s, "Helvetica")


def box_of(gs, pad=2.0):
    return [min(g.x0 for g in gs) - pad, min(g.y0 for g in gs) - pad, max(g.x1 for g in gs) + pad,
            max(g.y1 for g in gs) + pad]


def classify_of(category, content, gs, bars=()):
    return check(category, content, gs, list(bars), box_of(gs))[0]


# ----------------------------------------------------------------------------------------- LaTeX side


def test_latex_struct_rows_stacks_envs_and_blocks():
    lx = latex_struct(r"$$ \begin{bmatrix} 1 & 2 \\ 3 & 4 \end{bmatrix} + \binom{n}{k} $$")
    assert lx["matrix_env"] and lx["rowseps"] == 1 and lx["stacks"] == 1 and lx["rows"] == 3
    assert latex_struct(r"$$ a \xrightarrow[x]{y} b $$")["ostacks"] == 1
    assert latex_struct("$$ a $$\n$$ b \\\\ c $$")["rows"] == 3  # two $$ blocks in one element
    assert latex_struct(r"$$ \begin{array}{c} \hline0 \end{array} $$")["rules"]  # \hline glued to a digit
    assert latex_struct(r"$$ \frac{a}{b} + c \over d $$")["fracs"] == 2
    assert latex_struct(r"$$ \lim_{x \to 0} f(x) $$")["limlines"] == 1
    assert latex_struct(r"$$ \alpha + \sin x $$")["alnum"] == 5


def test_latex_height_grows_with_structure():
    assert latex_height("$$ x + y $$") == 1.0
    assert latex_height(r"$$ \frac{a}{b} $$") > 2.0
    assert latex_height(r"$$ \begin{pmatrix} 1 \\ 2 \\ 3 \end{pmatrix} $$") > 3.0


# ----------------------------------------------------------------------------------------- layer side


def test_cases_with_centred_left_side_has_depth_two():
    gs = line("y=", 100, 109) + line("0, x<0", 140, 100) + line("1, x>0", 140, 118)
    assert layer_structure(gs, [], box_of(gs))["depth"] == 2
    assert classify_of("display_formula", r"$$ y = \begin{cases} 0, & x<0 \\ 1, & x>0 \end{cases} $$", gs) == "ok"


def test_staggered_column_blocks_count_the_maximum_not_the_sum():
    left = line("a=b", 100, 100) + line("c=d", 100, 118) + line("e=f", 100, 136)
    right = line("g=h", 300, 109) + line("i=j", 300, 127)
    assert layer_structure(left + right, [], box_of(left + right))["depth"] == 3


def test_limits_under_a_big_operator_are_not_rows():
    op = G("\u2211", 100, 90, 118, 120, 112, 12.0, "Helvetica")
    gs = [op] + line("x+y", 125, 110) + line("i=0", 100, 132, s=8.5) + line("n", 106, 86, s=8.5)
    assert layer_structure(gs, [], box_of(gs))["depth"] == 1
    gs85 = [op] + line("x+y", 125, 110) + line("i=0", 100, 132, s=10.2) + line("n", 106, 86, s=10.2)  # 85 % scripts
    assert layer_structure(gs85, [], box_of(gs85))["depth"] == 1


def test_classes_on_synthetic_layers():
    # a bracketed 3x3 grid against a one-line LaTeX
    gs = grid(3, 3) + [bracket("[", 90, 85, 150), bracket("]", 150, 85, 150)]
    assert classify_of("display_formula", "$$ [1, 2, 3, 4, 5, 6, 7, 8, 9] $$", gs) == "flattened_matrix"
    assert classify_of("display_formula", r"$$ \begin{bmatrix} 0&1&2\\1&2&3\\2&3&4 \end{bmatrix} $$", gs) == "ok"
    # three times the letters of the LaTeX
    long = line("abcdefghijklmnopqrstuvwxyzabcd", 100, 100)
    assert classify_of("display_formula", "$$ abcdefgh $$", long) == "truncated"
    # two lines against a one-line LaTeX
    two = line("a+b+c", 100, 100) + line("+d+e", 130, 120)
    assert classify_of("display_formula", "$$ a+b+c+d+e $$", two) == "lost_linebreak"
    # a fraction bar with stacked parts against a LaTeX without a fraction
    frac = line("x=", 100, 112) + line("a", 130, 100) + line("b", 130, 125)
    bar = (128.0, 104.5, 138.0, 105.0)
    assert layer_structure(frac, [bar], box_of(frac))["fractions"] == 1
    assert classify_of("display_formula", "$$ x = a/b $$", frac, [bar]) == "flattened_fraction"
    assert classify_of("display_formula", r"$$ x = \frac{a}{b} $$", frac, [bar]) == "ok"


def test_positive_controls_matrix_columns_and_flattened_table():
    """A wide 0/1 matrix whose OCR array kept 16 of 25 columns,
    and a 0/1 matrix the OCR set as a 2-row table."""
    gs = grid(8, 25, dx=20.0, digit=lambda r, c: str((r * c) % 2)) + [bracket("(", 90, 80, 240),
                                                                       bracket(")", 600, 80, 240)]
    rows = r" \\ ".join(" & ".join(str((r * c) % 2) for c in range(16)) for r in range(8))
    cls, ev = check("display_formula", r"$$ \left(\begin{array}{c}" + rows + r"\end{array}\right) $$", gs, [],
                    box_of(gs))
    assert cls == "truncated" and ev["why"] == "columns_missing"
    cell = " ".join("01" * 60)  # the OCR ran the matrix into two long rows
    table = f"<table><tr><td>{cell}</td></tr><tr><td>{cell}</td></tr></table>"
    tgs = grid(8, 27, dx=20.0, digit=lambda r, c: str((r + c) % 2))
    assert classify_of("table", table, tgs) == "flattened_matrix"


def test_unmapped_glyphs_are_unchecked_and_duplicates_count_once():
    bad = [glyph("\ue001", 100 + 7 * i, 100) for i in range(6)] + line("ab", 150, 100)
    assert classify_of("display_formula", "$$ ab $$", bad) == "unchecked"
    assert classify_of("display_formula", "$$ ab $$", line("a", 100, 100)) == "unchecked"  # too few glyphs

    class LG:  # a layerfix glyph
        def __init__(self, c, x, font="Helvetica"):
            self.c, self.box, self.oy, self.size, self.fid, self.font = c, (x, 90, x + 6, 103), 100.0, 12.0, font, font

    gs = to_glyphs([LG("a", 100), LG("a", 100.2), LG("b", 110), LG("D", 120, "ABCDEF+MT2SYT")])
    assert [g.c for g in gs] == ["a", "b", "\u25aa"]  # duplicate dropped; a MathType symbol letter is no letter


# ----------------------------------------------------------------------------------------- real PDF rules


def _page_with(draw):
    doc = pymupdf.open()
    page = doc.new_page(width=W, height=H)
    draw(page)
    return doc, page


def _layer(page, box_pt):
    gl, _ = layer_glyphs(page, page.get_text("rawdict", flags=pymupdf.TEXTFLAGS_TEXT), font_types(page))
    gs = to_glyphs(gl)
    x0, y0, x1, y1 = box_pt
    box = [nx(x0), ny(y0), nx(x1), ny(y1)]
    inside = [g for g in gs if box[0] <= g.cx <= box[2] and box[1] <= (g.y0 + g.y1) / 2 <= box[3]]
    return inside, structcheck.page_rules(page), box


def _fraction(page, y=300.0, x=300.0, num="a", den="b", width=12.0):
    page.insert_text((x - 30, y + 3.5), "x =", fontsize=10)
    page.insert_text((x + 3, y - 4), num, fontsize=10)
    page.draw_line((x, y), (x + width, y), width=0.5)
    page.insert_text((x + 3, y + 11), den, fontsize=10)


def test_fraction_bar_from_a_real_page():
    doc, page = _page_with(_fraction)
    gs, bars, box = _layer(page, (260, 280, 330, 320))
    assert layer_structure(gs, bars, box)["fractions"] == 1
    doc.close()


def test_rules_that_are_not_fraction_bars():
    def draw(page):
        page.insert_text((100, 200), "plain words underlined here", fontsize=10)  # underline inside a line
        page.draw_line((157, 202), (198, 202), width=0.5)
        page.insert_text((100, 213), "the next line of the same text block", fontsize=10)
        page.insert_text((300, 196), "PSPICE", fontsize=7)  # stacked words over a rule (a margin icon)
        page.draw_line((298, 198), (330, 198), width=0.5)
        page.insert_text((300, 206), "MULTISIM", fontsize=7)
        for i in range(6):  # a dashed rule between two digits
            page.draw_line((400 + 3 * i, 300), (401.5 + 3 * i, 300), width=0.5)
        page.insert_text((405, 296), "1", fontsize=10)
        page.insert_text((405, 311), "2", fontsize=10)
        page.draw_polyline([(447, 296), (450, 304), (454, 288)], width=0.5)  # a drawn radical sign
        page.draw_line((454, 288), (470, 288), width=0.5)
        page.insert_text((457, 292), "y", fontsize=8)
        page.insert_text((457, 303), "z", fontsize=10)
    doc, page = _page_with(draw)
    for box in ((95, 185, 340, 220), (395, 280, 420, 315), (440, 280, 480, 310)):
        gs, bars, nbox = _layer(page, box)
        assert layer_structure(gs, bars, nbox)["fractions"] == 0, box
    doc.close()


def test_cost_guard_marks_the_page_unchecked(monkeypatch):
    doc, page = _page_with(_fraction)
    monkeypatch.setattr(structcheck, "content_bytes", lambda page: structcheck.RULES_MAX_BYTES + 1)
    assert structcheck.page_rules(page) is None
    record = {"elements": [{"category": "display_formula", "content": "$$ x = a/b $$",
                            "bbox": [nx(260), ny(280), nx(330), ny(320)]}]}
    gl, _ = layer_glyphs(page, page.get_text("rawdict", flags=pymupdf.TEXTFLAGS_TEXT), font_types(page))
    structcheck.check_page(record, gl, None)
    assert record["elements"][0]["structure_check"]["class"] == "unchecked_cost"
    assert record["structure_check_counts"] == {"unchecked_cost": 1}
    doc.close()


# ----------------------------------------------------------------------------------------- compile checks


def test_sanity_check_and_html_check():
    assert structcheck.sanity_check(r"\frac{a}{b} + \begin{pmatrix} 1 \\ 2 \end{pmatrix}")["ok"]
    assert not structcheck.sanity_check(r"\frac{a}{b")["ok"]
    assert not structcheck.sanity_check(r"\left( a")["ok"]
    assert not structcheck.sanity_check(r"\begin{pmatrix} 1 \end{bmatrix}")["ok"]
    assert not structcheck.sanity_check(r"\mbox{x} \boldmath")["ok"]  # unknown command
    assert structcheck.html_check("<table><tr><td>1</td></tr></table>")["ok"]
    assert not structcheck.html_check("<table><tr><td>1</td></table>")["ok"]


@pytest.mark.skipif(shutil.which("pdflatex") is None, reason="pdflatex not installed")
def test_pdflatex_check(tmp_path):
    assert structcheck.pdflatex_check(r"\frac{a}{b}", str(tmp_path))["ok"]
    bad = structcheck.pdflatex_check(r"\frac{a}{b} \undefinedmacro", str(tmp_path))
    assert not bad["ok"] and bad["method"] == "pdflatex"


# ----------------------------------------------------------------------------------------- gate


GOOD = r"\begin{bmatrix} 0&1&2\\1&2&3\\2&3&4 \end{bmatrix}"
FLAT = "[0,1,2,1,2,3,2,3,4]"
OK = {"method": "pdflatex", "ok": True}


def cand(variant, latex=GOOD, kind="formula", compile_=OK, **kw):
    spec = structfix.VARIANTS[variant]
    return {"round": spec["round"], "variant": variant, "family": spec["family"], "engine": spec["engine"],
            "latex": latex, "kind": kind, "compile": compile_, **kw}


def _matrix_case():
    gs = grid(3, 3) + [bracket("[", 90, 85, 150), bracket("]", 150, 85, 150)]
    return gs, box_of(gs)


def test_gate_preference_and_rejections():
    gs, box = _matrix_case()

    def run(*cands):
        return structcheck.gate("display_formula", [(c, gs, [], box) for c in cands])

    best, verdicts = run(cand("ovis_formula"), cand("mineru"))
    assert best == 1 and all(v["pass"] for v in verdicts)  # MinerU wins over Ovis formula
    best, _ = run(cand("ovis_structured"), cand("ovis_formula_rp"), cand("ovis_formula"))
    assert best == 2  # Ovis formula over Ovis structured; the earlier round over the later one
    best, _ = run(cand("mineru_wide"), cand("ovis_formula"))
    assert best == 0  # MinerU (round 2) still beats Ovis formula (round 1)
    best, verdicts = run(cand("mineru", FLAT), cand("ovis_formula", compile_={"method": "pdflatex", "ok": False}),
                         cand("ovis_structured", "", kind="none"))
    assert best is None  # nothing passes: the original stays
    assert [v["reason"].split(" ")[0] for v in verdicts] == ["structure", "compile", "kind"]


def _page_record(content="$$ [0,1,2,1,2,3,2,3,4] $$", extra=()):
    gs, box = _matrix_case()

    class LG:
        def __init__(self, g):
            self.c, self.box, self.oy, self.size = g.c, (g.x0, g.y0, g.x1, g.y1), g.oy, g.s
            self.fid = self.font = g.font

    record = {"page_index": 4, "elements": [{"category": "text", "content": "words", "bbox": [0, 0, 50, 20]},
                                            {"category": "display_formula", "content": content, "bbox": box},
                                            *extra]}
    return record, [LG(g) for g in gs]


def _item(record, n, *cands):
    return {"page": 4, "element": n, "content_sha": structcheck.content_sha(record["elements"][n]["content"]),
            "candidates": list(cands)}


def test_check_page_applies_a_stored_candidate_and_keeps_the_original():
    record, gl = _page_record()
    structcheck.check_page(record, gl, [], {"1": _item(record, 1, cand("ovis_formula", FLAT), cand("mineru"))})
    e = record["elements"][1]
    assert e["structure_check"]["class"] == "ok" and e["structure_check"]["before"] == "flattened_matrix"
    assert e["content"] == f"$$\n{GOOD}\n$$" and e["content_ocr"].startswith("$$ [0,1,2")
    sf = e["structfix"]
    assert sf["accepted"] and sf["engine"] == "mineru" and sf["variant"] == "mineru" and sf["rounds"] == 1
    assert [v["pass"] for v in sf["verdicts"]] == [False, True] and "crop" not in e  # resolved: crop dropped
    assert "structure_check" not in record["elements"][0]  # prose is never touched


def test_check_page_after_two_failed_rounds_keeps_the_original():
    record, gl = _page_record()
    item = _item(record, 1, cand("mineru", FLAT), cand("ovis_formula", FLAT), cand("ovis_structured", FLAT))
    structcheck.check_page(record, gl, [], {"1": item})
    e = record["elements"][1]
    assert e["structfix"]["accepted"] is False and e["structfix"]["rounds"] == 2
    assert e["content"].startswith("$$ [0,1,2") and "content_ocr" not in e and "crop" in e
    record, gl = _page_record()
    stale = dict(_item(record, 1, cand("mineru")), content_sha="0" * 16)
    structcheck.check_page(record, gl, [], {"1": stale})
    assert "structfix" not in record["elements"][1]  # a candidate for other OCR text is ignored


def _marked(item, variant, rnd=1):
    item["accepted_by"] = {"variant": variant, "round": rnd}
    return item


def test_sticky_repair_only_for_elements_repaired_before():
    # the original now checks ok (e.g. a remapped layer view); "repaired before" is the durable
    # accepted_by mark that assembly stamps, never a stored gate verdict (a regate may flip those)
    passed = {"pass": True, "class": "ok"}
    # repaired before: the previously accepted candidate stays, though MinerU ranks first
    record, gl = _page_record(content=f"$$ {GOOD} $$")
    item = _marked(_item(record, 1, cand("mineru"), cand("ovis_formula")), "ovis_formula")
    structcheck.check_page(record, gl, [], {"1": item})
    e = record["elements"][1]
    assert e["structfix"]["accepted"] and e["structfix"]["variant"] == "ovis_formula"
    assert e["structure_check"]["before"] == "ok" and e["content"] == f"$$\n{GOOD}\n$$" and "crop" not in e
    # the old candidate no longer passes: the best other passing one
    record, gl = _page_record(content=f"$$ {GOOD} $$")
    item = _marked(_item(record, 1, cand("mineru"), cand("ovis_formula", FLAT)), "ovis_formula")
    structcheck.check_page(record, gl, [], {"1": item})
    assert record["elements"][1]["structfix"]["variant"] == "mineru"
    # never repaired: untouched even when a candidate passes now and its stored gate says pass (after a regate)
    record, gl = _page_record(content=f"$$ {GOOD} $$")
    structcheck.check_page(record, gl, [], {"1": _item(record, 1, cand("mineru", gate=passed))})
    e = record["elements"][1]
    assert "structfix" not in e and "crop" not in e and e["content"] == f"$$ {GOOD} $$"
    # repaired before, but no candidate passes now: untouched (the OCR original is kept)
    record, gl = _page_record(content=f"$$ {GOOD} $$")
    structcheck.check_page(record, gl, [], {"1": _marked(_item(record, 1, cand("mineru", FLAT)), "mineru")})
    assert "structfix" not in record["elements"][1]


def test_severe_element_with_a_mark_still_picks_by_rank():
    # severe: every passing candidate competes by rank (the mark only matters for non-severe originals)
    record, gl = _page_record()
    item = _marked(_item(record, 1, cand("mineru"), cand("ovis_formula")), "ovis_formula")
    structcheck.check_page(record, gl, [], {"1": item})
    e = record["elements"][1]
    assert e["structure_check"]["before"] == "flattened_matrix" and e["structfix"]["variant"] == "mineru"


def test_marked_merged_candidate_is_reapplied_to_a_non_severe_original():
    gs, box = _matrix_case()
    left = [g for g in gs if g.x0 < 125]
    right = [g for g in gs if g.x0 >= 125]
    left_ok = r"$$ \begin{bmatrix}0&1\\1&2\\2&3\end{bmatrix} $$"  # the cut half checks ok on its own
    record, gl = _page_record(left_ok, extra=[{"category": "display_formula", "content": "$$ 2] 3 4] $$",
                                               "bbox": box_of(right)}])
    record["elements"][1]["bbox"] = box_of(left)
    merged = [{"element": 2, "content_sha": structcheck.content_sha("$$ 2] 3 4] $$")}]
    item = _marked(_item(record, 1, cand("mineru_wide", merged=merged)), "mineru_wide", 2)
    structcheck.check_page(record, gl, [], {"1": item})
    e, other = record["elements"][1], record["elements"][2]
    assert e["structure_check"]["before"] == "ok"
    assert e["structfix"]["accepted"] and e["structfix"]["variant"] == "mineru_wide"
    assert other["absorbed_into"] == 1 and other["content"] == ""


def _ok_answer(prompt, name):
    els = json.loads(_answer(prompt, name))
    els[2]["content"] = "$$ x = \\frac{a}{b} $$"  # the fraction, read correctly: checks ok
    return json.dumps(els)


def test_regate_flip_never_repairs_an_element_that_was_never_repaired(tmp_path):
    # Opus H1: a regate under a new view may flip a stored gate to pass; assembly must not treat that as a repair
    src, entry = _setup(tmp_path, [_book])
    _go(tmp_path, src, runner.FakeBackend(respond=_ok_answer))
    base = tmp_path / "work" / entry["sha256"][:16]
    pages, _ = _book_pages(tmp_path, entry)
    el = pages[0]["elements"][2]
    assert el["structure_check"]["class"] == "ok"
    data = {"version": structfix.RESULTS_VERSION, "items": {"0:2": {
        "page": 0, "element": 2, "category": "display_formula", "bbox": el["bbox"], "class": "flattened_fraction",
        "content_sha": structcheck.content_sha(el["content"]),
        "candidates": [cand("ovis_formula", r"x = \frac{a}{b}", gate={"pass": False, "reason": "old view"})]}}}
    structfix.save_results(base, data)
    assert structfix.regate(entry, base, src) == 1  # the live gate now passes: the stored verdict flips
    assert structfix.load_results(base)["items"]["0:2"]["candidates"][0]["gate"]["pass"]
    _go(tmp_path, src, runner.FakeBackend(respond=_ok_answer))
    pages, _ = _book_pages(tmp_path, entry)
    el = pages[0]["elements"][2]
    assert el["content"] == "$$ x = \\frac{a}{b} $$" and "structfix" not in el and "content_ocr" not in el
    assert "accepted_by" not in structfix.load_results(base)["items"]["0:2"]


def test_assembly_marks_applied_repairs_without_reassembling(tmp_path):
    src, entry = _setup(tmp_path, [_book])
    _go(tmp_path, src, runner.FakeBackend(respond=_answer))
    base = tmp_path / "work" / entry["sha256"][:16]
    items = structfix.collect(base)
    data = {"version": structfix.RESULTS_VERSION, "items": {}}
    for it in items:
        latex = GOOD if it["element"] == 1 else r"x = \frac{a}{b}"
        data["items"][it["key"]] = {**{k: it[k] for k in ("page", "element", "category", "bbox", "class",
                                                            "content_sha")},
                                    "candidates": [cand("ovis_formula", latex)]}
    structfix.save_results(base, data)
    _go(tmp_path, src, runner.FakeBackend(respond=_answer))
    stored = structfix.load_results(base)["items"]
    assert {k: v.get("accepted_by") for k, v in stored.items()} == {
        "0:1": {"variant": "ovis_formula", "round": 1}, "0:2": {"variant": "ovis_formula", "round": 1}}
    done = json.loads((base / "done.json").read_text())
    calls = []
    _go(tmp_path, src, runner.FakeBackend(respond=lambda p, n: calls.append(n) or _answer(p, n)))
    assert json.loads((base / "done.json").read_text()) == done  # the marks never trigger a re-assembly


def test_backfill_marks_only_repairs_the_previous_assembly_applied(tmp_path):
    items = {0: {"1": {"content_sha": structcheck.content_sha("orig a")}, "2": {"content_sha": structcheck.content_sha("orig b")}}}
    previous = [{"page_index": 0, "elements": [
        {"category": "text"},
        {"content": "fixed", "content_ocr": "orig a", "structfix": {"accepted": True, "variant": "mineru", "round": 1}},
        {"content": "orig b", "structfix": {"accepted": False, "rounds": 2}}]}]
    assert runner._accepted_marks(previous, items, overwrite=False) == 1
    assert items[0]["1"]["accepted_by"] == {"variant": "mineru", "round": 1} and "accepted_by" not in items[0]["2"]


def test_full_size_scripts_are_not_rows_but_stacks_after_a_relation_are():
    # T_TR and sin^2 set at the base size by an equation editor: one row
    gs = line("aT", 100, 200) + [glyph("T", 114, 205.5), glyph("R", 120, 205.5)] + line("=b", 130, 200)
    assert classify_of("display_formula", "$$ aT_{TR} = b $$", gs) == "ok"
    gs = line("sin", 100, 200) + [glyph("2", 121, 194)] + line("x+y", 130, 200)
    assert classify_of("display_formula", "$$ \\sin^2 x + y $$", gs) == "ok"
    # y = (ab over c) with no bar in the layer: a stack after a relation stays two rows (Opus probe)
    gs = [glyph("y", 100, 200), glyph("=", 108, 200), glyph("a", 116, 193), glyph("b", 123, 193), glyph("c", 118, 207)]
    assert classify_of("display_formula", r"$$\begin{aligned} y &= abc \end{aligned}$$", gs) == "lost_rows"
    # a numerator / denominator mirror after a letter is no script either
    gs = [glyph("y", 100, 200), glyph("a", 108, 193), glyph("b", 115, 193), glyph("c", 108, 207), glyph("d", 115, 207)]
    assert structcheck.layer_structure(gs, [], box_of(gs))["depth"] >= 2


def test_unmapped_glyph_on_the_numerator_line_does_not_reject_the_bar():
    # an unmapped right-parenthesis piece sits on the numerator's baseline next to the bar
    gs = line("ab", 100, 200) + [glyph("n", 137, 192), glyph("-", 137, 200, w=5), glyph("-", 139, 200, w=5),
                                 glyph("2", 137, 210), glyph("", 143.5, 192, w=5)]
    assert structcheck.layer_structure(gs, [], box_of(gs))["fractions"] == 1


def test_bar_built_from_overlapping_hyphens_is_a_fraction():
    # an equation editor's fraction bar: two overlapping hyphens between a numerator and a denominator, next to
    # privately encoded parenthesis pieces (neither a radical sign nor an arrowhead)
    gs = line("exp", 100, 200) + [glyph("j", 125, 200), glyph("\uf0e6", 131, 197, w=5, h=13),
                                  glyph("\uf0e8", 131, 206, w=5, h=13),
                                  glyph("n", 137, 192), glyph("-", 137, 200, w=5), glyph("-", 139, 200, w=5),
                                  glyph("2", 137, 210), glyph("\uf0f6", 145, 197, w=5, h=13),
                                  glyph("\uf0f8", 145, 206, w=5, h=13)]
    lay = structcheck.layer_structure(gs, [], box_of(gs))
    assert lay["fractions"] == 1 and lay["depth"] <= 1
    # an unmapped radical sign (a single glyph) still marks its vinculum: no fraction
    rad = [glyph("\uf0d6", 130, 205, w=7, h=20), glyph("-", 137, 195, w=5), glyph("-", 139, 195, w=5),
           glyph("3", 137, 205)]
    assert structcheck.layer_structure(rad, [], box_of(rad))["fractions"] == 0
    # a minus further left on a nearby baseline never joins the bar's run (runs grow left to right)
    left = [glyph("-", 60, 200.3, w=5)] + gs
    assert structcheck.layer_structure(left, [], box_of(left))["fractions"] == 1
    apart = line("a", 100, 200) + [glyph("-", 120, 200, w=5), glyph("-", 128, 200, w=5)]  # not overlapping
    assert structcheck.layer_structure(apart, [], box_of(apart))["fractions"] == 0


def test_two_line_margin_label_is_not_a_formula_row():
    gs = line("P=e+x", 100, 200) + line("Probability", 300, 200) + line("distribution", 300, 214)
    lay = structcheck.layer_structure(gs, [], box_of(gs))
    assert lay["side_alnum"] > 0 and lay["depth"] == 1


def test_cjk_text_row_with_unmapped_gaps_counts_as_latex_text():
    tw = "若点和在同一条线上或点和分别是两条线段的端点且到原点的距离相等"
    assert structcheck._text_row("是条线段的端点到原点的离相等", tw)
    assert not structcheck._text_row("是条线段的端点到原点的离相等", "完全不同的一段文字内容")
    assert not structcheck._text_row("abcxyz", "abc def xyz")  # Latin rows: exact substring only


def test_merged_crop_candidate_absorbs_the_cut_neighbour():
    gs, box = _matrix_case()
    left = [g for g in gs if g.x0 < 125]  # the OCR cut the matrix into two display formulas
    right = [g for g in gs if g.x0 >= 125]
    record, gl = _page_record("$$ [0,1 1,2 2,3 $$", extra=[{"category": "display_formula", "content": "$$ 2] 3 4] $$",
                                                             "bbox": box_of(right)}])
    record["elements"][1]["bbox"] = box_of(left)
    merged = [{"element": 2, "content_sha": structcheck.content_sha("$$ 2] 3 4] $$")}]
    item = _item(record, 1, cand("mineru", FLAT), cand("mineru_wide", GOOD, merged=merged))
    structcheck.check_page(record, gl, [], {"1": item})
    a, b = record["elements"][1], record["elements"][2]
    assert a["structfix"]["variant"] == "mineru_wide" and a["content"] == f"$$\n{GOOD}\n$$"
    assert b["content"] == "" and b["content_ocr"] == "$$ 2] 3 4] $$" and b["absorbed_into"] == 1
    assert b["structure_check"]["class"] == "absorbed"
    # a neighbour that changed since the crop: the merged candidate is stale
    record, gl = _page_record("$$ x $$", extra=[{"category": "display_formula", "content": "$$ other $$",
                                                  "bbox": box_of(right)}])
    record["elements"][1]["bbox"] = box_of(left)
    structcheck.check_page(record, gl, [], {"1": _item(record, 1, cand("mineru_wide", GOOD, merged=merged))})
    assert record["elements"][2]["content"] == "$$ other $$"


def test_book_summary_counts_severe_pages_before_and_after_fix():
    fixed, gl = _page_record()
    structcheck.check_page(fixed, gl, [], {"1": _item(fixed, 1, cand("ovis_formula"))})
    pages = []
    for i in range(3):
        rec, gl = _page_record()
        rec["page_index"] = i
        structcheck.check_page(rec, gl, [])
        pages.append(rec)
    for rec in pages + [fixed]:
        rec.update(source="ocr", layer_class="born_digital")
    s = structcheck.book_summary(pages + [fixed], page_count=100)
    assert s["severe_pages"] == 4 and s["severe_pages_after_fix"] == 3 and s["replaced"] == {"ovis": 1}
    assert s["share_after_fix"] == 0.03 and s["floored_share"] == 0.03 and s["over_threshold"]["raw"]
    s2 = structcheck.book_summary(pages[:2] + [fixed], page_count=50)
    assert s2["share_after_fix"] == 0.04 and s2["floored_share"] == 0.0  # 2 pages < the floor of 3
    assert s2["over_threshold"] == {"raw": True, "floored": False}
    assert structcheck.SEVERE_PAGE_FLOOR == 3


def test_scan_pages_only_record_the_height_heuristic():
    pages = [{"page_index": i, "source": "ocr", "elements": [
        {"category": "formula_number", "content": "(1)", "bbox": [900, 100, 950, 112]},
        {"category": "display_formula", "content": "$$ x $$", "bbox": [300, 100, 600, 112 + (60 if i == 0 else 0)]},
        {"category": "text", "content": "prose", "bbox": [100, 200, 900, 260]}]} for i in range(6)]
    s = structcheck.book_summary(pages, page_count=6)
    tall = pages[0]["elements"][1]["structure_check"]
    assert tall["class"] == "unchecked" and tall["height_suspect"] and s["height_suspect_pages"] == 1
    assert s["severe_pages"] == 0 and s["formulas_checked"] == 0  # never counted
    assert all("crop" not in e and "structure_check" not in e for p in pages for e in p["elements"]
               if e["category"] == "text")


# ----------------------------------------------------------------------------------------- runner integration


def _book(doc):
    page = doc.new_page(width=W, height=H)
    draw_lines(page, prose(20), y0=80, size=10, step=13)
    for r in range(3):  # a bracketed 3x3 numeric matrix
        for c in range(3):
            page.insert_text((250 + 30 * c, 430 + 16 * r), str((r + c) % 10), fontsize=10)
    page.insert_text((236, 462), "[", fontsize=40)
    page.insert_text((318, 462), "]", fontsize=40)
    _fraction(page, y=560.0)


MATRIX_BOX = [nx(230), ny(410), nx(335), ny(470)]
FRACTION_BOX = [nx(265), ny(545), nx(320), ny(575)]


def _answer(prompt, name):
    els = [{"category": "text", "content": "SYNTH prose", "bbox": [90, 80, 900, 380]},
           {"category": "display_formula", "content": "$$ [0, 1, 2, 1, 2, 3, 2, 3, 4] $$", "bbox": MATRIX_BOX},
           {"category": "display_formula", "content": "$$ x = a/b $$", "bbox": FRACTION_BOX}]
    return json.dumps(els)


def _book_pages(tmp_path, entry):
    base = tmp_path / "work" / entry["sha256"][:16]
    return json.loads((base / "ocr_pages.json").read_text())["pages"], json.loads((base / "done.json").read_text())


def test_assembly_records_classes_crops_and_the_book_summary(tmp_path):
    src, entry = _setup(tmp_path, [_book, _scan])
    _go(tmp_path, src, runner.FakeBackend(respond=_answer))
    pages, done = _book_pages(tmp_path, entry)
    els = pages[0]["elements"]
    assert els[1]["structure_check"]["class"] == "flattened_matrix"
    assert els[2]["structure_check"]["class"] == "flattened_fraction"
    assert els[1]["crop"]["bbox"][0] < MATRIX_BOX[0] and "structure_check" not in els[0]
    assert pages[0]["structure_check_counts"] == {"flattened_fraction": 1, "flattened_matrix": 1}
    assert all(e["structure_check"]["class"] == "unchecked" for e in pages[1]["elements"]
               if e["category"] == "display_formula")  # the scan page: never checked against a layer
    st = done["report"]["structure"]
    assert st["severe_pages"] == 1 and st["severe_page_share"] == 0.5 and st["severe_pages_after_fix"] == 1
    assert done["rules_version"] == "13e4-r1"


def test_structfix_results_change_the_fingerprint_and_are_applied(tmp_path):
    src, entry = _setup(tmp_path, [_book])
    _go(tmp_path, src, runner.FakeBackend(respond=_answer))
    base = tmp_path / "work" / entry["sha256"][:16]
    before = runner._raw_fingerprint(base)
    items = structfix.collect(base)
    assert sorted(i["key"] for i in items) == ["0:1", "0:2"]
    data = {"version": structfix.RESULTS_VERSION, "items": {}}
    for it in items:
        latex = GOOD if it["element"] == 1 else r"x = \frac{a}{b}"
        data["items"][it["key"]] = {"page": it["page"], "element": it["element"], "content_sha": it["content_sha"],
                                    "candidates": [cand("ovis_formula", latex)]}
    structfix.save_results(base, data)
    assert runner._raw_fingerprint(base) != before
    calls = []
    backend = runner.FakeBackend(respond=lambda p, n: calls.append(n) or _answer(p, n))
    _go(tmp_path, src, backend)
    pages, done = _book_pages(tmp_path, entry)
    assert not calls  # re-assembled from the stored raw pages, no OCR
    els = pages[0]["elements"]
    assert els[1]["structfix"]["engine"] == "ovis" and els[1]["structure_check"]["class"] == "ok"
    assert els[2]["content"] == "$$\nx = \\frac{a}{b}\n$$" and els[2]["content_ocr"] == "$$ x = a/b $$"
    st = done["report"]["structure"]
    assert st["severe_pages"] == 1 and st["severe_pages_after_fix"] == 0 and st["replaced"] == {"ovis": 2}
    # collect() still reports the original severe elements (from content_ocr), with the same keys
    assert {i["content_sha"] for i in structfix.collect(base)} == {i["content_sha"] for i in items}


def test_structcheck_errors_never_lose_the_page(tmp_path, monkeypatch):
    monkeypatch.setattr(runner, "check_page", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("boom")))
    monkeypatch.setattr(runner, "book_summary", lambda *a, **k: (_ for _ in ()).throw(ValueError("bad")))
    src, entry = _setup(tmp_path, [_book])
    _go(tmp_path, src, runner.FakeBackend(respond=_answer))
    pages, done = _book_pages(tmp_path, entry)
    assert pages[0]["structure_check_error"].startswith("RuntimeError")
    assert pages[0]["elements"][1]["content"] == "$$ [0, 1, 2, 1, 2, 3, 2, 3, 4] $$"
    assert done["report"]["structure"]["error"].startswith("ValueError")


def test_broken_structfix_file_is_reported_not_fatal(tmp_path):
    src, entry = _setup(tmp_path, [_book])
    base = tmp_path / "work" / entry["sha256"][:16]
    _go(tmp_path, src, runner.FakeBackend(respond=_answer))
    path = base / runner.STRUCTFIX_RESULTS
    path.parent.mkdir(parents=True)
    path.write_text("{not json")
    _go(tmp_path, src, runner.FakeBackend(respond=_answer))
    _, done = _book_pages(tmp_path, entry)
    assert done["report"]["structure"]["structfix_error"].startswith("JSONDecodeError")


def test_rules_version_and_fingerprint_cover_structcheck():
    assert runner.RULES_VERSION == "13e4-r1" and "structcheck" in runner._FINGERPRINT_MODULES


def test_structcheck_runs_outside_the_lock_and_rules_under_it(tmp_path, monkeypatch):
    seen = {}
    real_rules, real_check = runner.page_rules, runner.check_page

    def rules(page):
        seen["rules_locked"] = runner._MUPDF.locked()
        return real_rules(page)

    def check_(*a, **k):
        seen["check_locked"] = runner._MUPDF.locked()
        return real_check(*a, **k)

    monkeypatch.setattr(runner, "page_rules", rules)
    monkeypatch.setattr(runner, "check_page", check_)
    src, _ = _setup(tmp_path, [_book])
    _go(tmp_path, src, runner.FakeBackend(respond=_answer))
    assert seen == {"rules_locked": True, "check_locked": False}


# ----------------------------------------------------------------------------------------- structfix helpers


def test_structfix_parsing_helpers():
    assert structfix.strip_dollars("$$ a $$ $$ b $$") == r"a \\ b"
    assert structfix.strip_dollars(r"\[ x^2 \]") == "x^2"
    assert structfix.pick([("equation", "$$ x $$"), ("text", "t")], False) == ("x", "formula")
    assert structfix.pick([("table", "<table></table>")], True) == ("<table></table>", "table")
    assert structfix.pick([("text", "words")], False) == ("words", "text")
    assert structfix.parse_structured('[{"category": "display_formula", "content": "$$x$$"}, {"category": "te') == [
        ("display_formula", "$$x$$")]
    assert structfix.looped({"text": "ab", "finish": "length"}) and structfix.looped({"text": "x = 1, " * 9})
    assert not structfix.looped({"text": r"\frac{a}{b}", "finish": "stop"})
    assert structfix.compile_check("", "none", False)["ok"] is False
    assert structfix.compile_check(r"\frac{a}{b}", "formula", False) == {"method": "sanity", "ok": True}
    assert structfix.modal_estimate(140) < 0.2


def test_plan_round_rules():
    both = ("mineru", "ovis")
    assert structfix.plan_round(None, 1, both) == ["mineru", "ovis_formula"]
    assert structfix.plan_round(None, 2, both) == []  # round 2 needs a complete round 1
    fail = {"gate": {"pass": False}}
    r1 = {"candidates": [cand("mineru", FLAT, **fail), cand("ovis_formula", FLAT, **fail)]}
    assert structfix.plan_round(r1, 1, both) == []  # idempotent
    assert structfix.plan_round(r1, 2, both) == ["mineru_wide", "ovis_structured"]
    loop = {"candidates": [cand("mineru", FLAT, **fail), cand("ovis_formula", FLAT, looped=True, **fail)]}
    assert structfix.plan_round(loop, 2, both) == ["mineru_wide", "ovis_structured", "ovis_formula_rp"]
    passed = {"candidates": [cand("mineru", gate={"pass": True}), cand("ovis_formula", FLAT, **fail)]}
    assert structfix.plan_round(passed, 2, both) == []  # a round-1 pass ends it
    done = {"candidates": r1["candidates"] + [cand("mineru_wide", FLAT, **fail), cand("ovis_structured", FLAT, **fail)]}
    assert structfix.plan_round(done, 2, both) == [] and structfix.plan_round(done, 2, both, force=True)
    assert structfix.plan_round(None, 1, ("mineru",)) == ["mineru"]


def test_structfix_dry_run_counts_without_calling_engines(tmp_path, monkeypatch):
    src, entry = _setup(tmp_path, [_book])
    _go(tmp_path, src, runner.FakeBackend(respond=_answer))
    monkeypatch.setattr(structfix, "mineru_batch", lambda *a, **k: pytest.fail("called MinerU"))
    out = structfix.structfix(tmp_path / "m.json", tmp_path / "work", src, dry_run=True)
    assert out["severe_items"] == 2 and out["rounds"][1]["ovis_images"] == 2 and out["rounds"][1]["mineru_images"] == 2


def _fake_engines(monkeypatch, mineru_by_round, ovis_text):
    monkeypatch.setenv("MINERU_API_KEY", "test-key")
    monkeypatch.setattr(structfix.shutil, "which", lambda name: None)  # the sanity check, deterministic in CI
    calls = {"mineru": [], "ovis": []}

    def fake_mineru(pdf_bytes, name, key, archive_dir, **kw):
        assert key == "test-key"
        with pymupdf.open(stream=pdf_bytes) as doc:
            n = doc.page_count
        rnd = int(name.split("_r")[1].split("_")[0])
        calls["mineru"].append((rnd, n))
        return {"ok": True, "batch_id": f"b{rnd}", "seconds": 1.0,
                "pages": {i: [("equation", f"$${mineru_by_round[rnd]}$$")] for i in range(n)}}

    def fake_ovis(jobs, prompts, modal_python, scratch):
        calls["ovis"].append(sorted(j["prompt"] + (":rp" if j["repetition_penalty"] else "") for j in jobs))
        return {"ok": True, "res": {j["key"]: {"text": ovis_text(j), "tokens": 9, "finish": "stop"} for j in jobs}}

    monkeypatch.setattr(structfix, "mineru_batch", fake_mineru)
    monkeypatch.setattr(structfix, "ovis_modal", fake_ovis)
    return calls


def test_structfix_two_rounds_archive_candidates_and_are_idempotent(tmp_path, monkeypatch):
    src, entry = _setup(tmp_path, [_book])
    _go(tmp_path, src, runner.FakeBackend(respond=_answer))
    prompts = tmp_path / "prompts"
    prompts.mkdir()
    for f in structfix.PROMPT_FILES.values():
        (prompts / f).write_text("synthetic prompt")
    # round 1: nothing passes (flat matrix, a fraction still written a/b); round 2: MinerU on the wide crop passes
    calls = _fake_engines(monkeypatch, {1: "x = a/b", 2: r"x = \frac{a}{b}"},
                          lambda j: "$$ x = a/b $$" if j["prompt"] == "formula" else '[{"category": "text"}]')
    kw = dict(modal_python=tmp_path / "py", ovis_prompts=prompts)
    out = structfix.structfix(tmp_path / "m.json", tmp_path / "work", src, **kw)
    assert out["rounds"][1]["items"] == 2 and out["rounds"][2]["items"] == 2
    assert calls["mineru"] == [(1, 2), (2, 2)] and calls["ovis"] == [["formula", "formula"],
                                                                      ["structured", "structured"]]
    data = structfix.load_results(tmp_path / "work" / entry["sha256"][:16])
    frac = data["items"]["0:2"]
    by = {c["variant"]: c for c in frac["candidates"]}
    assert set(by) == {"mineru", "ovis_formula", "mineru_wide", "ovis_structured"} and frac["rounds"] == 2
    assert by["mineru_wide"]["gate"]["pass"] and not by["mineru"]["gate"]["pass"]
    assert by["mineru_wide"]["crop"]["pad"] == 0.10 and by["ovis_structured"]["crop"]["dpi"] == 300
    assert by["ovis_structured"]["kind"] == "none" and "compile" in by["mineru"]
    assert "test-key" not in json.dumps(data)
    assert out["rounds"][2]["tally"]["r2:mineru_wide:pass"] == 1
    # a re-run finds nothing to do in either round
    again = structfix.structfix(tmp_path / "m.json", tmp_path / "work", src, **kw)
    assert again["rounds"][1]["items"] == 0 and again["rounds"][2]["items"] == 0
    # assembly applies the round-2 MinerU candidate for the fraction; the matrix keeps its OCR text
    _go(tmp_path, src, runner.FakeBackend(respond=_answer))
    pages, done = _book_pages(tmp_path, entry)
    els = pages[0]["elements"]
    assert els[2]["structfix"]["variant"] == "mineru_wide" and els[2]["content"] == "$$\nx = \\frac{a}{b}\n$$"
    assert els[1]["structfix"] == {"accepted": False, "rounds": 2, "verdicts": els[1]["structfix"]["verdicts"]}
    assert done["report"]["structure"]["severe_pages_after_fix"] == 1


def test_structfix_rounds_option_and_loop_retry(tmp_path, monkeypatch):
    src, entry = _setup(tmp_path, [_book])
    _go(tmp_path, src, runner.FakeBackend(respond=_answer))
    prompts = tmp_path / "prompts"
    prompts.mkdir()
    for f in structfix.PROMPT_FILES.values():
        (prompts / f).write_text("synthetic prompt")
    calls = _fake_engines(monkeypatch, {1: "x = a/b", 2: "x = a/b"},
                          lambda j: "x = 1, " * 12 if j["prompt"] == "formula" else "[]")
    kw = dict(modal_python=tmp_path / "py", ovis_prompts=prompts)
    out = structfix.structfix(tmp_path / "m.json", tmp_path / "work", src, rounds=1, **kw)
    assert 2 not in out["rounds"] and calls["mineru"] == [(1, 2)]
    structfix.structfix(tmp_path / "m.json", tmp_path / "work", src, rounds=2, **kw)
    assert calls["ovis"][-1] == ["formula:rp", "formula:rp", "structured", "structured"]  # looped round-1 outputs
    with pytest.raises(RuntimeError):
        structfix.structfix(tmp_path / "m.json", tmp_path / "work", src, rounds=3, **kw)


def test_gate_keeps_the_original_content_and_rejects_prose():
    gs, box = _matrix_case()
    original = r"$$ A = \alpha + \beta_1 x + \gamma y + \delta $$"
    lost = cand("mineru", GOOD)  # fits the layer but drops the OCR text it should repair
    v = structcheck.candidate_verdict("display_formula", gs, [], box, lost, original)
    assert v == {"pass": False, "reason": "content lost"}
    prose = cand("mineru", GOOD + r" \text{edge any path and the vertices are short here}")
    v = structcheck.candidate_verdict("display_formula", gs + gs + gs, [], box, prose, "$$ [0,1,2,1,2,3,2,3,4] $$")
    assert v == {"pass": False, "reason": "prose"}  # 9 added words
    eight = cand("mineru", GOOD + r" \text{edge any path and the vertices are short}")
    v = structcheck.candidate_verdict("display_formula", gs + gs + gs, [], box, eight, "$$ [0,1,2,1,2,3,2,3,4] $$")
    assert v.get("reason") != "prose"  # exactly 8 added words pass this guard
    keep = structcheck.candidate_verdict("display_formula", gs, [], box, cand("mineru", GOOD), "$$ [0,1,2,1,2,3] $$")
    assert keep["pass"]


def test_regate_refreshes_stored_verdicts(tmp_path, monkeypatch):
    src, entry = _setup(tmp_path, [_book])
    _go(tmp_path, src, runner.FakeBackend(respond=_answer))
    base = tmp_path / "work" / entry["sha256"][:16]
    it = next(i for i in structfix.collect(base) if i["element"] == 2)
    stale = dict(cand("mineru", r"x = \frac{a}{b}"), gate={"pass": False, "reason": "old rule"})
    structfix.save_results(base, {"version": structfix.RESULTS_VERSION, "items": {it["key"]: {
        **{k: it[k] for k in ("page", "element", "category", "bbox", "class", "content_sha")},
        "candidates": [stale]}}})
    assert structfix.regate(entry, base, src) == 1
    assert structfix.load_results(base)["items"][it["key"]]["candidates"][0]["gate"]["pass"]
    assert structfix.regate(entry, base, src) == 0  # idempotent


def test_relation_guard_counts_arrows_relations_and_arrow_conditions():
    rel = structcheck.relations
    assert rel(r"a \to b \xrightarrow{x} c \ce{A -> B}") == (3, 3)
    assert rel(r"\sum_{i=1}^{n} x_i = y \le z") == (0, 2)  # limits are not relations
    assert rel(r"F=\begin{cases}0,&t<t_1\\1,&t\geqslant t_{1}\end{cases}") == rel(
        r"F = \left\{\begin{array}{l} { 0, t < t _ { 1 } } \\ { 1, t \ge t _ { 1 } } \end{array}\right.")
    scheme = (r"A + B \xrightarrow{\text{(very fast)}} C \\ D + E \xrightarrow[\text{(slow)}]{H_2O, boil} F")
    assert [dict(c) for c in structcheck.arrow_labels(scheme)] == [{"very": 1, "fast": 1}, {"slow": 1},
                                                                  {"h": 1, "2": 1, "o": 1, "boil": 1}]
    assert structcheck.relation_lost(scheme, r"A + B \xrightarrow{\text{(very fast)}} C") == "arrows"
    assert structcheck.relation_lost(scheme, scheme.replace("boil", "")) == "arrow labels"
    assert structcheck.relation_lost("a = b = c = d", "a = b") == "relations"
    assert structcheck.relation_lost("a = b = c", "a = b") is None  # one relation may go (a merged step)
    assert structcheck.relation_lost(scheme, scheme) is None


def test_gate_rejects_a_candidate_that_loses_a_reaction_arrow():
    gs, box = _matrix_case()
    original = r"$$ [0,1,2] \xrightarrow{a} [1,2,3] \xrightarrow[b]{c} [2,3,4] $$"
    v = structcheck.candidate_verdict("display_formula", gs, [], box,
                                      cand("mineru", GOOD + r" \xrightarrow{a} x"), original)
    assert v == {"pass": False, "reason": "relation_lost (arrows)"}
    tables = structcheck.candidate_verdict("table", gs, [], box, cand("mineru", "<table><tr><td>1</td></tr></table>",
                                                                        kind="table", compile_={"ok": True}), "a → b")
    assert not tables["reason"].startswith("relation_lost")  # tables are not relation-checked



# ----------------------------------------------------------------------------------------- result files, view changes and odd input


def test_table_candidates_must_be_one_clean_table_from_a_table_variant():
    tgs = grid(2, 2)
    box = box_of(tgs)
    html = "<table><tr><td>0</td><td>1</td></tr><tr><td>1</td><td>2</td></tr></table>"
    ok = {"method": "html", "ok": True}
    verdict = lambda c: structcheck.candidate_verdict("table", tgs, [], box, c, html)  # noqa: E731
    assert verdict(cand("mineru", html, kind="table", compile_=ok))["pass"]
    junk = html + r' \begin{array}{c} x \end{array} {\"category\": \"text\"}'
    assert verdict(cand("mineru", junk, kind="table", compile_=ok))["reason"] == "table residue"
    broken = "<table><tr><td>0</td><td>1</tr></table>"
    assert verdict(cand("mineru", broken, kind="table", compile_=ok))["reason"] == "table residue"
    assert verdict(cand("ovis_formula_rp", html, kind="table", compile_=ok))["reason"] == "not eligible"
    assert verdict(cand("ovis_structured", html, kind="table", compile_=ok))["pass"]


def test_loops_and_overgeneration_are_rejected():
    gs, box = _matrix_case()
    v = structcheck.candidate_verdict("display_formula", gs, [], box, cand("ovis_formula", looped=True), FLAT)
    assert v["reason"] == "looped"
    v = structcheck.candidate_verdict("display_formula", gs, [], box, cand("mineru", finish="length"), FLAT)
    assert v["reason"] == "looped"
    many = r"\begin{bmatrix} " + r" \\ ".join(" & ".join("123456" for _ in range(3)) for _ in range(3)) + r" \end{bmatrix}"
    v = structcheck.candidate_verdict("display_formula", gs, [], box, cand("mineru", many), FLAT)
    assert v["reason"] == "overgeneration"  # 54 digits for 9 layer glyphs
    # without layer glyphs the original is the reference
    assert structcheck.candidate_verdict("display_formula", [], [], box, cand("mineru", many), FLAT)[
        "reason"] == "overgeneration"


def test_unsafe_and_malformed_candidates():
    gs, box = _matrix_case()
    v = structcheck.candidate_verdict("display_formula", gs, [], box, cand("mineru", GOOD + r"\input{x}"), FLAT)
    assert v["reason"] == "unsafe"
    assert structcheck.sanity_check(r"\def\x{1}")["error"] == "unsafe"
    assert structcheck.pdflatex_check(r"\catcode`\x=0", "/nonexistent")["error"] == "unsafe"  # never compiled
    v = structcheck.candidate_verdict("display_formula", gs, [], box, cand("mineru", ["not", "a", "string"]), FLAT)
    assert v["reason"] == "malformed"


def test_keep_share_tokens_normalise_text_synonyms_and_environments():
    t = structcheck.tokens_of
    assert t(r"\mathrm{S t e r n}-\mathrm{Volmer}") >= {"stern", "volmer"}
    assert t(r"\begin{aligned} a &\leq b \cdots \end{aligned}") == t(r"a \le b \ldots")
    assert t(r"\dfrac{a}{b} \varPi") == t(r"\frac{a}{b} \Pi")
    assert "aligned" not in t(r"\begin{aligned} x \end{aligned}") and "\\quad" not in t(r"x \quad y")
    assert "caption" not in "".join(t("<table><caption>Long title</caption><tr><td>1</td></tr></table>"))
    gs, box = _matrix_case()  # two tokens are enough for the 50 % rule now
    v = structcheck.candidate_verdict("display_formula", gs, [], box, cand("mineru", GOOD), "$$ q + r $$")
    assert v["reason"] == "content lost"


def test_relation_vocabulary_variants_scripts_and_delimiters():
    rel = structcheck.relations
    assert rel(r"A \leftrightarrow B")[0] == rel(r"A \Longleftrightarrow B")[0] == rel("A ⟷ B")[0] == 1
    assert structcheck.relation_lost(r"A \leftrightarrow B \leftrightarrow C",
                                     r"A \Longleftrightarrow B \Longleftrightarrow C") is None
    assert rel(r"\lim_{x \to 0} f(x)") == (0, 0)  # an arrow inside limits is no relation
    assert rel(r"\lim_{x_{n} \to {a_{k}}} f") == (0, 0)  # nested braces in scripts
    assert rel(r"\left< u, v \right> \ne 0") == (0, 1)  # angle delimiters are no relations
    assert rel(r"\ce{A + {B} -> C} \approx \equiv x \in \subseteq") == (1, 5)
    labels = r"A \xrightarrow[\text{slow}]{H_2O, boil} B"
    swapped = r"A \xrightarrow[boil, H_2O]{\text{slow}} B"
    assert structcheck.relation_lost(labels, swapped) is None  # order-independent label match
    assert structcheck.relation_lost(labels, r"A \xrightarrow{\text{slow}} B \text{ H2O boil}") == "arrow labels"
    assert [dict(c) for c in structcheck.arrow_labels(r"A \xrightleftharpoons[k_2]{k_1} B")] == [
        {"k": 1, "2": 1}, {"k": 1, "1": 1}]


def test_prose_rows_of_a_loose_box_are_cleaned_before_the_check():
    body = ("Times", 12.0)
    formula = line("x=abcdefghijklmnopqrst", 100, 100, step=6.0, font="CMMI10")
    clipped = line("thefollowingproseline", 100, 130, font="Times")  # the box cuts a body-text line
    outside = line("continues", 260, 130, font="Times")  # the same baseline goes on past the box edge
    gs = formula + clipped + outside
    box = [95.0, 85.0, 255.0, 140.0]
    idx = [i for i, g in enumerate(gs) if box[0] <= g.cx <= box[2]]
    kept, removed = structcheck.clean_glyphs(gs, idx, box, body)
    assert "".join(g.c for g in kept) == "x=abcdefghijklmnopqrst" and removed == ["thefollowingproseline"]
    # a candidate transcribing the clipped prose as a text row is rejected
    v = structcheck.candidate_verdict("display_formula", kept, [], box,
                                      cand("mineru", r"x = abcdefghijklmnopqrst \\ \text{following prose}"),
                                      "$$ x = abcdefghijklmnopqrst $$", removed)
    assert v["reason"] == "clipped prose"
    v = structcheck.candidate_verdict("display_formula", kept, [], box,
                                      cand("mineru", r"x=abcdefghijklmnopqrst \\ \text{one two} \\ \text{six ten}"),
                                      "$$ x=abcdefghijklmnopqrst $$")
    assert v["reason"] == "text rows"


def test_katex_safe_wraps_top_level_alignment():
    assert structcheck.katex_safe("a &= b \\\\ c &= d") == r"\begin{aligned} a &= b \\ c &= d \end{aligned}"
    assert structcheck.katex_safe("a \\\\ b").startswith(r"\begin{gathered}")
    inside = r"\begin{pmatrix} 1 & 2 \\ 3 & 4 \end{pmatrix}"
    assert structcheck.katex_safe(inside) == inside
    assert structfix.normalize_candidate("$$ a $$ $$ b $$", "formula") == r"\begin{gathered} a \\ b \end{gathered}"


def test_check_page_isolates_a_malformed_candidate():
    record, gl = _page_record()
    record["elements"].append(dict(record["elements"][1]))
    bad = {"page": 4, "element": 1, "content_sha": structcheck.content_sha(record["elements"][1]["content"]),
           "candidates": [{"round": "x", "latex": GOOD}]}  # int("x") fails inside the element
    structcheck.check_page(record, gl, [], {"1": bad})
    assert record["elements"][1]["structure_check_error"].startswith("ValueError")
    other = record["elements"][2]
    assert "structure_check" in other and "structure_check_error" not in other  # the other element proceeds


def test_manual_flags_stay_severe_and_are_not_repaired():
    record, gl = _page_record()
    record["elements"][1]["structure_issue"] = "matrix_flattened"
    structcheck.check_page(record, gl, [], {"1": _item(record, 1, cand("mineru"))})
    e = record["elements"][1]
    assert "structfix" not in e and "crop" in e and structcheck.element_severe(e)


def test_book_summary_records_the_default_mode():
    rec, gl = _page_record()
    structcheck.check_page(rec, gl, [])
    rec.update(source="ocr", layer_class="born_digital")
    pages = [dict(rec, page_index=i) for i in range(3)]
    assert structcheck.book_summary(pages, page_count=10)["default_mode"] == "original"
    assert structcheck.book_summary(pages[:2], page_count=10)["default_mode"] == "reflow"  # under the floor


def test_raw_fingerprint_uses_the_structfix_bytes_the_assembly_read(tmp_path):
    (tmp_path / "raw" / "vendor" / "structfix").mkdir(parents=True)
    path = tmp_path / runner.STRUCTFIX_RESULTS
    path.write_text('{"version": 2, "items": {}}')
    _, _, read_sha, _ = runner._structfix_results(tmp_path)
    at_read = runner._raw_fingerprint(tmp_path, read_sha)
    path.write_text('{"version": 2, "items": {"0:1": {}}}')  # rewritten while the book was assembling
    assert runner._raw_fingerprint(tmp_path) != at_read  # so done.json no longer matches: re-assembly
    assert runner._raw_fingerprint(tmp_path, "") == runner._raw_fingerprint(tmp_path / "none")


def test_second_structfix_run_leaves_results_byte_identical(tmp_path, monkeypatch):
    src, entry = _setup(tmp_path, [_book])
    _go(tmp_path, src, runner.FakeBackend(respond=_answer))
    prompts = tmp_path / "prompts"
    prompts.mkdir()
    for f in structfix.PROMPT_FILES.values():
        (prompts / f).write_text("synthetic prompt")
    _fake_engines(monkeypatch, {1: "x = a/b", 2: r"x = \frac{a}{b}"}, lambda j: "$$ x = a/b \\\\ y $$")
    kw = dict(modal_python=tmp_path / "py", ovis_prompts=prompts)
    structfix.structfix(tmp_path / "m.json", tmp_path / "work", src, **kw)
    path = tmp_path / "work" / entry["sha256"][:16] / runner.STRUCTFIX_RESULTS
    first = path.read_bytes()
    _go(tmp_path, src, runner.FakeBackend(respond=_answer))  # assembly applies a candidate (content_ocr state)
    marked = json.loads(path.read_text())
    assert marked["accepted_backfilled"] and any("accepted_by" in it for it in marked["items"].values())
    assert runner._structfix_sha(path.read_bytes()) == runner._structfix_sha(first)  # bookkeeping only
    second = path.read_bytes()
    structfix.structfix(tmp_path / "m.json", tmp_path / "work", src, **kw)
    assert path.read_bytes() == second  # the marks survive a structfix run (and a regate)


def test_matrix_header_labels_are_not_prose():
    body = ("Times", 12.0)
    header = []
    for k, lab in enumerate(["ab", "ac", "ba", "bc", "cab", "cbd", "cbe"]):
        header += line(lab, 100 + 40 * k, 100, font="Times")
    gs = header + grid(3, 7, x0=100, y0=120, dx=40)
    box = [95.0, 85.0, 400.0, 170.0]
    kept, removed = structcheck.clean_glyphs(gs, list(range(len(gs))), box, body)
    assert removed == [] and len(kept) == len(gs)


def test_annotation_guard_keeps_text_labels():
    original = r"x \ge y \quad \text{(by definition of level and the find path)}"
    dropped = r"x \ge y \quad \text{(by definition of level)}"
    assert structcheck.annotation_lost(original, dropped)  # 4 of 8 words
    assert not structcheck.annotation_lost(original, original.replace("definition", "defnition"))  # a typo
    assert not structcheck.annotation_lost(r"C = 2 \mathrm{fF} + 3 \mathrm{fF}", "C = 2 fF + 3 fF")  # units
    assert not structcheck.annotation_lost(r"a \text{for all}", "a")  # fewer than 3 words: no guard
    assert structcheck.annotation_lost(r"\mathrm{S t e r n} - \mathrm{Volmer}\ \text{equation}", "x")
    gs, box = _matrix_case()
    v = structcheck.candidate_verdict("display_formula", gs, [], box, cand("mineru", GOOD),
                                      r"$$ [0,1,2,1,2,3,2,3,4] \text{the transition matrix here} $$")
    assert v["reason"] == "annotation_lost"
