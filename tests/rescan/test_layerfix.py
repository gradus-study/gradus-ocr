"""Layer correction tests (MIT-licensed; synthetic data only, no book text)."""

from __future__ import annotations

import json
from pathlib import Path
import re

import pymupdf
import pytest

from ocr_serving.rescan import layerfix, runner
from ocr_serving.rescan.layerfix import BookFix, Glyph, fold, font_roles, to_latex, tokenize

from .conftest import draw_lines, prose
from .test_runner import _go, _scan, _setup

FILLER = "the quick brown fox jumps over the lazy dog while seven wizards quietly judge boxes"
TAIL = " and so the rest of this sentence goes on for a while"
CJK_FILLER = "这是一个用于测试的普通句子我们在这里写一些常见的汉字以便统计字体的健康程度"


# --------------------------------------------------------------------------- glyph fixtures


def glyph_line(segments, line, y=100.0, x0=20.0, w=6.0, h=10.0, sup=False, type3=False):
    """Synthetic layer glyphs for one line: ``segments`` are (text, font[, flags[, {fid, sup, type3}]])."""
    out, x = [], x0
    for seg in segments:
        text, font = seg[0], seg[1]
        flags = seg[2] if len(seg) > 2 else 0
        extra = seg[3] if len(seg) > 3 else {}
        roles = font_roles(font, flags)
        for c in text:
            if c == " ":
                x += w
                continue
            out.append(Glyph(c, fold(c), (x, y, x + w, y + h), font, roles, extra.get("sup", sup), line,
                             extra.get("type3", type3), extra.get("fid")))
            x += w
    if out:
        out[-1].eol = True
    return out


class Book:
    """A BookFix fed with synthetic elements (one element per line)."""

    def __init__(self):
        self.fix = BookFix()
        self.record = {"page_index": 0, "elements": []}
        self.line = 0

    def add(self, segments, content, category="text", tail=True, tail_font=None, **kw):
        if tail:  # long enough for the element similarity gate with one edit
            segments, content = list(segments) + [(TAIL, tail_font or segments[-1][1])], content + TAIL
        self.line += 1
        glyphs = glyph_line(segments, self.line, y=10.0 * self.line, **kw)
        element = {"category": category, "content": content,
                   "bbox": [glyphs[0].box[0] - 1, glyphs[0].box[1] - 1, glyphs[-1].box[2] + 1, glyphs[-1].box[3] + 1]}
        self.record["elements"].append(element)
        self.fix.layer_stats(glyphs, ["".join(s[0] for s in segments)])
        self.fix.analyze_element(self.record, element, glyphs, list(range(len(glyphs))))
        return element

    def add_lines(self, lines, content, category="text"):
        """One element over several layer lines (``content`` holds the OCR line breaks)."""
        glyphs = []
        for segments in lines:
            self.line += 1
            glyphs += glyph_line(segments, self.line, y=12.0 * self.line)
        element = {"category": category, "content": content,
                   "bbox": [min(g.box[0] for g in glyphs) - 1, glyphs[0].box[1] - 1,
                            max(g.box[2] for g in glyphs) + 1, glyphs[-1].box[3] + 1]}
        self.record["elements"].append(element)
        self.fix.layer_stats(glyphs, ["".join(s[0] for s in segs) for segs in lines])
        self.fix.analyze_element(self.record, element, glyphs, list(range(len(glyphs))))
        return element

    def healthy(self, font, times=2, text=FILLER):
        for _ in range(times):
            self.add([(text, font)], text, tail=False)

    def finish(self):
        return self.fix.finish()


def c(el):
    return el["content"].removesuffix(TAIL)


def co(el):
    return el["content_ocr"].removesuffix(TAIL)


# --------------------------------------------------------------------------- units


def test_tokenizer_spans_styles_and_segments():
    units, unknown, segs = tokenize(r"Let $\mathbf{x}_i \leq \frac{1}{2}$ be **bold**, 5\% and *it*")
    assert segs == 1 and unknown == []
    text = "".join(u.base for u in units)
    assert text == "Letxi≤12bebold,5%andit"
    x = next(u for u in units if u.base == "x")
    assert x.math and x.styles == {"math_bold"} and x.raw == "x"
    leq = next(u for u in units if u.base == "≤")
    assert leq.raw == r"\leq"
    assert {u.base for u in units if "bold" in u.styles} == set("bold")
    assert {u.base for u in units if "italic" in u.styles} == set("it")


def test_folding_table():
    assert fold("ﬁ") == "fi" and fold("⼈") == "人" and fold("∆") == "Δ" and fold("．") == "."
    assert fold("𝑥") == "x" and fold("−") == "-" and fold("é") == "e" and fold("´") == ""
    assert fold("。") == "." and fold("•") == ""


def test_inverse_latex_round_trip():
    for name, ch in layerfix.SYMBOLS.items():
        latex = to_latex(fold(ch)) if len(fold(ch)) == 1 else None
        if latex and latex.startswith("\\"):
            assert fold(layerfix.SYMBOLS[latex[1:]]) == fold(ch), name
    assert to_latex("α") == r"\alpha" and to_latex("B") == "B" and to_latex("→") == r"\to"


def test_font_roles():
    assert "math_italic" in font_roles("CMMI10", 0)
    assert {"bold", "italic"} <= font_roles("Times-BoldItalic", 0)
    assert "cal" in font_roles("CMSY10", 0) and "bb" in font_roles("MSBM10", 0)
    assert "bb" not in font_roles("txmia", 0)
    assert layerfix.codepoint_style("ℓ") is None and layerfix.codepoint_style("𝒞") == "cal"


# --------------------------------------------------------------------------- type 3 / type 4


def test_prose_substitution_fixed_and_recorded():
    b = Book()
    b.healthy("Courier")
    el = b.add([("the flag O_CLOEXEC is set here", "Courier")], "the flag 0_CLOEXEC is set here")
    b.healthy("Courier")
    summary = b.finish()
    assert c(el) == "the flag O_CLOEXEC is set here"
    assert co(el) == "the flag 0_CLOEXEC is set here"
    assert el["layerfix"] == [{"type": "t3_char", "ocr": "0", "layer": "O", "offset": 9, "font": "Courier"}]
    assert b.record["layerfix_applied"] == 1 and summary["applied"] == 1


def test_display_formula_table_and_code_untouched():
    b = Book()
    b.healthy("Times-Roman")
    for cat in ("display_formula", "table", "algorithm", "code"):
        el = b.add([("value 9 here and there", "Times-Roman")], "value 2 here and there", category=cat)
        assert c(el) == "value 2 here and there"
    b.finish()
    assert all("layerfix" not in e for e in b.record["elements"])


def test_inline_math_token_substitution():
    b = Book()
    b.healthy("Times-Italic")
    el = b.add([("define w = e", "Times-Italic"), ("j", "Times-Italic"), ("t over time", "Times-Italic")],
               "define $w = e^{i t}$ over time")
    b.finish()
    assert c(el) == "define $w = e^{j t}$ over time"


def test_inline_math_greek_command_replaced_by_latex():
    b = Book()
    b.healthy("Minion")
    el = b.add([("the rate β is high indeed", "Minion")], r"the rate $\alpha$ is high indeed")
    b.finish()
    assert c(el) == r"the rate $\beta$ is high indeed"


def test_cjk_substitution_and_corpus_known_form():
    b = Book()
    b.healthy("FZSS", text=CJK_FILLER)
    el = b.add([("墙面出现局部塌陷和明显裂缝的情况", "FZSS")], "墙面出现局部塌缩和明显裂缝的情况")
    b.finish()
    assert c(el) == "墙面出现局部塌陷和明显裂缝的情况"
    assert el["layerfix"][0]["type"] == "t4_cjk"


@pytest.mark.parametrize("policy", ["skip", "apply"])
def test_book_typo_policy(monkeypatch, policy):
    monkeypatch.setattr(layerfix, "BOOK_TYPO_POLICY", policy)
    b = Book()
    b.healthy("Arial")
    b.fix.add_corpus(["pixels and more pixels"])  # the OCR form is attested, the layer form is not
    el = b.add([("a mix of tixels in each sample", "Arial")], "a mix of pixels in each sample")
    b.finish()
    if policy == "skip":
        assert c(el) == "a mix of pixels in each sample"
        assert el["layerfix_flags"]["book_typo_kept_ocr"] == 1
    else:
        assert c(el) == "a mix of tixels in each sample" and el["layerfix"][0]["book_typo"] is True


def test_latin_edit_next_to_cjk_uses_the_word_rule():
    b = Book()
    b.healthy("FZSSK", text=CJK_FILLER)
    b.healthy("FZSSK")
    el = b.add([("一些样品 abC2GI 等的辅助作用", "FZSSK")], "一些样品 abC2Gl 等的辅助作用")
    b.finish()
    assert c(el) == "一些样品 abC2GI 等的辅助作用"


def test_identifier_is_never_a_book_typo():
    b = Book()
    b.healthy("Courier")
    b.fix.layer_stats([], ["address 0x80491c"])
    el = b.add([("address 0x8049a1c in memory", "Courier")], "address 0x8049alc in memory")
    b.finish()
    assert c(el) == "address 0x8049a1c in memory"


def test_case_cross_class_symbol_and_small_caps_are_flags():
    b = Book()
    for f in ("Garamond", "Minion", "TimesSC"):
        b.healthy(f)
    case = b.add([("aligned QWORDs to host", "Garamond")], "aligned QWORDS to host")
    cross = b.add([("the rate ν is set", "Minion")], "the rate V is set")
    caps = b.add([("of the d sugar form", "TimesSC")], "of the D sugar form")
    sym = b.add([("first a = b then go", "Minion")], "first a # b then go")
    b.finish()
    assert c(case) == "aligned QWORDS to host" and case["layerfix_flags"]["t3_case"] == 1
    assert cross["layerfix_flags"]["t3_crossclass"] == 1
    assert caps["layerfix_flags"]["t3_case"] == 1
    assert sym["layerfix_flags"]["t3_symbol"] == 1
    assert all("layerfix" not in e for e in (case, cross, caps, sym))


def test_omission_and_insertion_are_flags_only():
    b = Book()
    b.healthy("Helvetica")
    el = b.add([("we saw the big dog run", "Helvetica")], "we saw the dog run")
    el2 = b.add([("we saw the dog run", "Helvetica")], "we saw the big dog run")
    b.finish()
    assert c(el) == "we saw the dog run" and el["layerfix_flags"] == {"indel_missing": 1}
    assert el2["layerfix_flags"] == {"indel_extra": 1}


def test_end_of_line_hyphen_is_not_a_flag():
    b = Book()
    b.healthy("Helvetica")
    el = b.add([("a long line of plain words that ends in the middle of infor-", "Helvetica")],
               "a long line of plain words that ends in the middle of infor", tail=False)  # dehyphenated in OCR
    b.finish()
    assert "layerfix_flags" not in el


# --------------------------------------------------------------------------- font health


def test_broken_tounicode_font_is_rejected_and_listed():
    b = Book()
    b.healthy("Helvetica")
    for _ in range(12):  # Greek set in a font whose ToUnicode yields Latin letters
        b.add([("with a = 1 and b = 2 given", "Grk2k")], r"with $\alpha = 1$ and $\beta = 2$ given",
              tail_font="TailSans")
    summary = b.finish()
    assert ["Grk2k", "substitutions"] in summary["fonts_untrusted"]
    assert summary["applied"] == 0
    assert all(r"\alpha" in c(e) for e in b.record["elements"][2:])


def test_unmapped_glyph_font_type3_and_insane_replacement():
    b = Book()
    b.healthy("Helvetica")
    b.healthy("MathPi", times=3)
    bad = b.add([("so R1 \x02 500 here", "MathPi")], "so R1 = 500 here")
    b.add([("noise \x03\x04 again here", "MathPi")], "noise == again here")
    t3 = b.add([("the value 9 here now", "T3Font")], "the value 2 here now", type3=True)
    summary = b.finish()
    assert c(bad) == "so R1 = 500 here" and c(t3) == "the value 2 here now"
    assert ["MathPi", "unmapped_glyphs"] in summary["fonts_untrusted"]
    assert ["T3Font", "type3"] in summary["fonts_untrusted"]


def test_too_few_glyphs_blocks_character_edits():
    b = Book()
    el = b.add([("eq 9 ok", "Rare")], "eq 2 ok")
    b.finish()
    assert c(el) == "eq 2 ok"


def _confusion_book(font_noise: bool, text="flag O_CLOEXEC on", ocr="flag 0_CLOEXEC on"):
    b = Book()
    b.healthy("Mono", times=3)
    # the OCR repeats the same confusion: the glyph "O" of this font disagrees most of the time
    for _ in range(3):
        b.add([("set O_NONBLOCK now", "Mono")], "set 0_NONBLOCK now")
    if font_noise:  # many non-confusion substitutions: the font itself is unhealthy
        for _ in range(40):  # one or two substitutions per long line keep each element above the gate
            b.add([("zeta kappa sigma tau", "Mono")], "zeta kqppa sigmq tau", tail_font="TailSans")
    return b, b.add([(text, "Mono")], ocr)


def test_confusion_pair_passes_in_healthy_font_with_consistent_context():
    b, el = _confusion_book(False)
    assert not b.fix.glyph_healthy("Mono", "O")  # only the confusion-pair exception lets the edit through
    b.finish()
    assert c(el) == "flag O_CLOEXEC on"


def test_confusion_same_pair_rejected_in_unhealthy_font():
    b, el = _confusion_book(True)
    b.finish()
    assert c(el) == "flag 0_CLOEXEC on"


def test_confusion_inconsistent_context_rejected():
    b, el = _confusion_book(False, text="press O now", ocr="press 0 now")
    b.finish()
    assert c(el) == "press 0 now"


# --------------------------------------------------------------------------- type 2


def test_italic_variable_wrapped_and_math_font_variable():
    b = Book()
    b.healthy("Times-Roman")
    el = b.add([("verify that this ", "Times-Roman"), ("d", "Times-Italic"), (" satisfies it", "Times-Roman")],
               "verify that this d satisfies it")
    el2 = b.add([("如果 ", "SimSun"), ("E", "CMMI10"), (" 是集合", "SimSun")], "如果 E 是集合")
    el3 = b.add([("the angle ", "Times-Roman"), ("θ", "CMMI10"), (" is small", "Times-Roman")], "the angle θ is small")
    b.finish()
    assert c(el) == "verify that this $d$ satisfies it"
    assert el["layerfix"][0]["type"] == "t2_variable"
    assert c(el2) == "如果 $E$ 是集合"
    assert c(el3) == r"the angle $\theta$ is small"


def test_variable_run_merges_operators():
    b = Book()
    el = b.add([("both ", "Times-Roman"), ("x", "Times-Italic"), (" = ", "Times-Roman"), ("a", "Times-Italic"),
                (" or ", "Times-Roman"), ("y", "Times-Italic"), (" = 1", "Times-Roman")], "both x = a or y = 1")
    b.finish()
    assert c(el) == "both $x = a$ or $y = 1$"


def test_variable_flags_run_boundary_initial_word_letter_and_titles():
    b = Book()
    run = b.add([("an odd grid of size n", "Times-Italic")], "an odd grid of size n")
    label = b.add([("part (", "Times-Roman"), ("a", "Times-Italic"), (") here", "Times-Roman")], "part (a) here")
    init = b.add([("said ", "Times-Roman"), ("R", "Times-Italic"), (". Smith", "Times-Roman")], "said R. Smith")
    word = b.add([("is ", "Times-Roman"), ("a", "Times-Italic"), (" test", "Times-Roman")], "is a test")
    title = b.add([("Case ", "Times-Roman"), ("n", "Times-Italic"), (" odd", "Times-Roman")], "Case n odd",
                  category="paragraph_title")
    b.finish()
    assert run["layerfix_flags"]["t2_in_run"] >= 1
    assert label["layerfix_flags"]["t2_boundary"] == 1
    assert init["layerfix_flags"]["t2_initial"] == 1
    assert word["layerfix_flags"]["t2_word_letter"] == 1
    assert all("layerfix" not in e for e in (run, label, init, word, title))


def test_stray_dollar_blocks_wrapping():
    b = Book()
    el = b.add([("costs 5 so ", "Times-Roman"), ("x", "Times-Italic"), (" pays", "Times-Roman")], r"costs $5 so x pays")
    b.finish()
    assert c(el) == r"costs $5 so x pays"


# --------------------------------------------------------------------------- type 1


def test_math_bold_cal_and_existing_style():
    b = Book()
    el = b.add([("signal vector ", "Times-Roman"), ("w", "Times-BoldItalic"), (" by", "Times-Roman")],
               "signal vector $w$ by")
    greek = b.add([("the means ", "CMR10"), ("μ", "CMMIB10"), ("k of the", "CMR10")], r"the means $\mu_k$ of the")
    cal = b.add([("random code ", "CMR10"), ("C", "CMSY10"), (" is", "CMR10")], "random code $C$ is")
    styled = b.add([("the field ", "CMR10"), ("E", "EUSB10"), (" here", "CMR10")], r"the field $\mathbf{E}$ here")
    upright = b.add([("the matrix ", "Century"), ("A", "Century-Bold"), (" here", "Century")], "the matrix $A$ here")
    ell = b.add([("the norm ", "CMR10"), ("ℓ", "CMMI10"), (" here", "CMR10")], r"the norm $\ell$ here")
    b.finish()
    assert c(el) == r"signal vector $\mathbf{w}$ by"
    assert c(greek) == r"the means $\boldsymbol{\mu}_k$ of the"
    assert c(cal) == r"random code $\mathcal{C}$ is"
    assert c(styled) == r"the field $\mathbf{E}$ here" and styled["layerfix_flags"]["t1_ocr_has_style"] == 1
    assert c(upright) == "the matrix $A$ here" and upright["layerfix_flags"]["t1_bold_upright"] == 1
    assert c(ell) == r"the norm $\ell$ here"


def test_ocr_blackboard_is_never_removed():
    b = Book()
    el = b.add([("for x in R we", "CMR10")], r"for $x \in \mathbb{R}$ we")
    b.finish()
    assert c(el) == r"for $x \in \mathbb{R}$ we"


def _emph_book(segments, content, font_text="Times-Bold"):
    b = Book()
    b.healthy("Times-Roman")
    b.healthy(font_text)
    return b, b.add(segments, content)


def test_emphasis_runs_become_markdown():
    b, el = _emph_book([("see the ", "Times-Roman"), ("main result", "Times-Bold"), (", below", "Times-Roman")],
                       "see the main result, below")
    b, it = b, b.add([("a ", "Times-Roman"), ("weak form", "Times-Italic"), (" here", "Times-Roman")], "a weak form here")
    b.healthy("Times-Italic")
    code = b.add([("call ", "Times-Roman"), ("open_fd(x)", "Courier"), (" now", "Times-Roman")], "call open_fd(x) now")
    b.healthy("Courier")
    star = b.add([("the ", "Times-Roman"), ("x_max and a*b", "Times-Bold"), (" value", "Times-Roman")],
                 "the x_max and a*b value")
    under = b.add([("the ", "Times-Roman"), ("x_max value", "Times-Bold"), (" is", "Times-Roman")],
                  "the x_max value is")
    fn = b.add([("use ", "Times-Roman"), ("full(A)", "Times-Bold"), (" here", "Times-Roman")], "use full(A) here")
    half = b.add([("use ", "Times-Roman"), ("full(A", "Times-Bold"), (") here", "Times-Roman")], "use full(A) here")
    b.finish()
    assert c(fn) == "use **full(A)** here"
    assert c(half) == "use full(A) here" and half["layerfix_flags"]["emph_unsafe"] == 1
    assert c(el) == "see the **main result**, below"
    assert el["layerfix"] == [{"type": "emphasis", "ocr": "main result", "layer": "main result", "offset": 8,
                               "font": "Times-Bold", "style": "bold"}]
    assert c(it) == "a *weak form* here"
    assert c(code) == "call `open_fd(x)` now"
    work = layerfix._Work({}, {"content": "type a`b now"})
    edits = b.fix._emphasis(work, {"start": 5, "end": 8, "kind": "mono", "fids": ["Courier"], "cover": 0.2})
    assert [e["new"] for e in edits] == ["``", "``"]  # a longer fence around a literal backtick
    assert c(star) == "the x_max and a*b value" and star["layerfix_flags"]["emph_unsafe"] == 1
    assert c(under) == r"the **x\_max value** is"


def test_emphasis_skips_untrusted_font_whole_element_ocr_style_titles_and_intraword():
    b = Book()
    b.healthy("Times-Roman")
    rare = b.add([("see the ", "Times-Roman"), ("main result", "RareBold"), (" here", "Times-Roman")],
                 "see the main result here")
    b.healthy("Times-Bold")
    whole = b.add([("Theorem one holds for all cases", "Times-Bold")], "Theorem one holds for all cases", tail=False)
    styled = b.add([("see the ", "Times-Roman"), ("main result", "Times-Bold"), (" here", "Times-Roman")],
                   "see the **main result** here")
    title = b.add([("Intro ", "Times-Roman"), ("main part", "Times-Bold")], "Intro main part",
                  category="paragraph_title")
    intra = b.add([("pre", "Times-Roman"), ("fixed", "Times-Bold"), (" words", "Times-Roman")], "prefixed words")
    b.finish()
    assert c(rare) == "see the main result here" and rare["layerfix_flags"]["emph_untrusted"] == 1
    assert whole["content"] == "Theorem one holds for all cases" and whole["layerfix_flags"]["emph_whole"] == 1
    assert c(styled) == "see the **main result** here"
    assert c(title) == "Intro main part"
    assert c(intra) == "prefixed words" and intra["layerfix_flags"]["emph_intraword"] == 1


def test_emphasis_never_inside_math_and_composes_with_other_edits():
    b = Book()
    b.healthy("Times-Roman")
    b.healthy("Times-Bold")
    el = b.add([("so ", "Times-Roman"), ("x", "Times-Italic"), (" has the ", "Times-Roman"),
                ("main result", "Times-Bold"), (" now", "Times-Roman")], "so x has the main result now")
    m = b.add([("for ", "Times-Roman"), ("ab and cd", "Times-Bold"), (" ok", "Times-Roman")], r"for $ab$ and $cd$ ok")
    b.finish()
    assert c(el) == "so $x$ has the **main result** now"
    assert c(m) == r"for $ab$ **and** $cd$ ok"  # the math segments are never marked up


def test_emphasis_off_keeps_spans_only(monkeypatch):
    monkeypatch.setattr(layerfix, "EMPHASIS_TO_MARKDOWN", False)
    b, el = _emph_book([("so ", "Times-Roman"), ("x", "Times-Italic"), (" has the ", "Times-Roman"),
                        ("main result", "Times-Bold"), (" now", "Times-Roman")], "so x has the main result now")
    b.finish()
    assert c(el) == "so $x$ has the main result now" and el["layerfix_flags"]["emph_bold"] == 1
    s, e, kind = el["layerfix_emphasis"][0]
    assert el["content"][s:e] == "main result" and kind == "bold"


def test_q3_default_keeps_the_ocr_form():
    assert layerfix.BOOK_TYPO_POLICY == "skip" and layerfix.EMPHASIS_TO_MARKDOWN is True


# --------------------------------------------------------------------------- LaTeX safety


def test_validator_reverts_a_broken_edit():
    b = Book()
    el = b.add([("plain words only here", "Times-Roman")], "plain words only here")
    work = layerfix._Work(b.record, el)
    n = layerfix._apply(work, [{"type": "t2_variable", "start": 0, "end": 5, "new": "$plain{", "ocr": "plain",
                                "layer": "plain", "font": "x", "wraps": 1}])
    assert not n and c(el) == "plain words only here" and work.flags["validator_drop"] == 1


def test_latex_safety_property_over_mixed_fixtures():
    b = Book()
    b.healthy("Times-Roman")
    b.healthy("Times-Italic")
    rows = [
        ([("let ", "Times-Roman"), ("v", "Times-BoldItalic"), (" and ", "Times-Roman"), ("n", "Times-Italic"),
          (" be given", "Times-Roman")], r"let $v$ and n be given"),
        ([("then w = e", "Times-Italic"), ("j", "Times-Italic"), ("t holds", "Times-Italic")], r"then $w = e^{i t}$ holds"),
        ([("with ", "Times-Roman"), ("x", "Times-Italic"), (" = ", "Times-Roman"), ("y", "Times-Italic"),
          (" and 9 more", "Times-Roman")], r"with x = y and 2 more"),
    ]
    els = [b.add(seg, content) for seg, content in rows]
    b.finish()
    allowed = {"mathbf", "boldsymbol", "mathcal", "mathbb", "mathfrak"} | set(layerfix.SYMBOLS)
    changed = 0
    for el in els:
        if "content_ocr" not in el:
            continue
        changed += 1
        old, new = co(el), c(el)
        assert layerfix._balance(old) == layerfix._balance(new)
        assert set(re.findall(r"\\([A-Za-z]+)", new)) - set(re.findall(r"\\([A-Za-z]+)", old)) <= allowed
        assert len(layerfix.SEGMENT.findall(new)) >= len(layerfix.SEGMENT.findall(old))
    assert changed == 3


# --------------------------------------------------------------------------- golden cases

# Typical OCR misreadings as (OCR token, layer token, font, math), on synthetic context.
GOLDEN_CHAR = [
    ("0", "O", "TheSansMonoCondensed-Plain", False), ("2", "9", "TimesNewRomanPSMT", False),
    ("1", "l", "NimbusMonL-Regu", False), ("l", "1", "URWPalladioL-Roma", False), ("1", "I", "FZSSK", False),
    ("r", "e", "TimesNewRoman", False), ("i", "j", "TimesLTStd-Italic", True), ("j", "J", "MinionPro-Regular", True),
    ("d", "c", "MinionPro-Regular", True), ("b", "B", "MinionPro-Regular", True), ("D", "V", "Times-Italic", True),
    ("V", "M", "Times-Italic", True), ("s", "S", "Berkeley-BookItalic", True),
]
GOLDEN_CJK = [("缩", "陷"), ("剂", "药")]
GOLDEN_VAR = [("d", "Times-Italic"), ("b", "TimesTen-Italic"), ("h", "MinionPro-It"), ("f", "Times-Italic"),
              ("N", "DejaVuSerifCondensed,Italic"), ("E", "CMMI10"), ("y", "CMMI10"), ("V", "TeXGyrePagellaMath"),
              ("i", "CMMI10"), ("P", "CMMI10")]
GOLDEN_BOLD = [("w", "w", "RMTMIB"), (r"\mu", "μ", "CMMIB10"), (r"\phi", "φ", "CMMIB10"),
               ("H", "H", "Times-BoldItalic"), ("B", "B", "LMMathItalic10-Bold"), ("h", "h", "LucidaNewMath-AltDemiItalic")]


@pytest.mark.parametrize("ocr,layer,font,math", GOLDEN_CHAR)
def test_golden_character_edits(ocr, layer, font, math):
    b = Book()
    b.healthy(font, times=6)
    if math:
        el = b.add([("where the term qv", font), (layer, font), (" holds true", font)],
                   "where the term $q_{v%s}$ holds true" % ocr)
        want = "where the term $q_{v%s}$ holds true" % layer
    else:
        el = b.add([("where the word ab%scd holds" % layer, font)], "where the word ab%scd holds" % ocr)
        want = "where the word ab%scd holds" % layer
    b.finish()
    assert c(el) == want


@pytest.mark.parametrize("ocr,layer", GOLDEN_CJK)
def test_golden_cjk_edits(ocr, layer):
    b = Book()
    b.healthy("FZSSK", text=CJK_FILLER)
    el = b.add([("我们看到这个%s现象非常明显" % layer, "FZSSK")], "我们看到这个%s现象非常明显" % ocr)
    b.finish()
    assert c(el) == "我们看到这个%s现象非常明显" % layer


@pytest.mark.parametrize("letter,font", GOLDEN_VAR)
def test_golden_variables(letter, font):
    b = Book()
    el = b.add([("so that ", "Times-Roman"), (letter, font), (" holds here", "Times-Roman")], f"so that {letter} holds here")
    b.finish()
    assert c(el) == f"so that ${letter}$ holds here"


@pytest.mark.parametrize("ocr,layer,font", GOLDEN_BOLD)
def test_golden_math_bold(ocr, layer, font):
    b = Book()
    el = b.add([("the vector ", "Times-Roman"), (layer, font), (" moves", "Times-Roman")], f"the vector ${ocr}$ moves")
    b.finish()
    wrap = r"\boldsymbol{%s}" if ocr.startswith("\\") else r"\mathbf{%s}"
    assert c(el) == "the vector $%s$ moves" % (wrap % ocr)


# --------------------------------------------------------------------------- assembly (real PDFs)

PROSE = prose(40, tag="LAYERFIX")


def _born(doc):
    page = doc.new_page(width=595, height=842)
    draw_lines(page, PROSE[:30], y0=80, size=10, step=13)
    page.insert_text((60, 500), "the flag O_CLOEXEC is set on the descriptor here", fontsize=10)


def _hidden(doc):
    page = doc.new_page(width=595, height=842)
    for i, line in enumerate(PROSE[:30]):
        page.insert_text((60, 80 + 13 * i), line, fontsize=10, render_mode=3)
    page.insert_text((60, 500), "the flag O_CLOEXEC is set on the descriptor here", fontsize=10, render_mode=3)


def _answer(prompt, name):
    els = [{"category": "text", "content": PROSE[i], "bbox": [90, round((80 + 13 * i - 10) / 842 * 1000), 900,
                                                               round((80 + 13 * i + 3) / 842 * 1000)]}
           for i in range(30)]
    els.append({"category": "text", "content": "the flag 0_CLOEXEC is set on the descriptor here",
                "bbox": [90, round(489 / 842 * 1000), 900, round(504 / 842 * 1000)]})
    return json.dumps(els)


def _pages(tmp_path, entry):
    return json.loads((tmp_path / "work" / entry["sha256"][:16] / "ocr_pages.json").read_text())["pages"]


def test_assembly_fixes_born_digital_only(tmp_path):
    src, entry = _setup(tmp_path, [_born, _hidden, _scan])
    _go(tmp_path, src, runner.FakeBackend(respond=_answer))
    pages = _pages(tmp_path, entry)
    fixed = pages[0]["elements"][-1]
    assert c(fixed) == "the flag O_CLOEXEC is set on the descriptor here"
    assert co(fixed) == "the flag 0_CLOEXEC is set on the descriptor here"
    assert pages[0]["layerfix_applied"] == 1
    for other in pages[1:]:  # ocr_invisible and none: untouched
        assert other["elements"][-1]["content"] == "the flag 0_CLOEXEC is set on the descriptor here"
        assert "layerfix_applied" not in other and "layerfix_flagged" not in other
    done = json.loads((tmp_path / "work" / entry["sha256"][:16] / "done.json").read_text())
    assert done["rules_version"] == "13e4-r1" and done["report"]["layerfix"]["applied"] == 1


def test_pure_scan_book_keeps_ocr_content(tmp_path):
    src, entry = _setup(tmp_path, [_scan, _scan])
    _go(tmp_path, src, runner.FakeBackend(respond=_answer))
    for page in _pages(tmp_path, entry):
        assert page["elements"][-1]["content"] == "the flag 0_CLOEXEC is set on the descriptor here"
        assert not any(k.startswith("layerfix") for k in page)
        assert not any(k.startswith("layerfix") or k == "content_ocr" for e in page["elements"] for k in e)


def test_layerfix_errors_never_abort_the_book(tmp_path, monkeypatch):
    monkeypatch.setattr(BookFix, "_analyze_element", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("boom")))
    src, entry = _setup(tmp_path, [_born])
    _go(tmp_path, src, runner.FakeBackend(respond=_answer))
    page = _pages(tmp_path, entry)[0]
    assert page["layerfix_error"].startswith("RuntimeError")
    assert page["elements"][-1]["content"] == "the flag 0_CLOEXEC is set on the descriptor here"


def test_finish_error_is_reported(tmp_path, monkeypatch):
    monkeypatch.setattr(BookFix, "finish", lambda self: (_ for _ in ()).throw(ValueError("bad")))
    src, entry = _setup(tmp_path, [_born])
    _go(tmp_path, src, runner.FakeBackend(respond=_answer))
    done = json.loads((tmp_path / "work" / entry["sha256"][:16] / "done.json").read_text())
    assert done["report"]["layerfix"]["error"].startswith("ValueError")


def test_rawdict_is_shared_between_code_restore_and_layerfix(tmp_path, monkeypatch):
    seen = {}
    real_restore, real_extract, real_analyze = runner.restore_code, BookFix.extract, BookFix.analyze

    def restore(page, elements, fonts, data=None):
        seen["restore"] = data
        return real_restore(page, elements, fonts, data)

    def extract(page, data):
        seen["layerfix"] = data
        seen["extract_locked"] = runner._MUPDF.locked()
        return real_extract(page, data)

    def analyze(self, record, glyphs, texts):
        seen["analyze_locked"] = runner._MUPDF.locked()
        return real_analyze(self, record, glyphs, texts)

    def finish(self, real=BookFix.finish):
        seen["finish_locked"] = runner._MUPDF.locked()
        return real(self)

    monkeypatch.setattr(runner, "restore_code", restore)
    monkeypatch.setattr(BookFix, "extract", staticmethod(extract))
    monkeypatch.setattr(BookFix, "analyze", analyze)
    monkeypatch.setattr(BookFix, "finish", finish)
    src, entry = _setup(tmp_path, [_born])
    _go(tmp_path, src, runner.FakeBackend(respond=_answer))
    assert seen["restore"] is not None and seen["restore"] is seen["layerfix"]
    assert seen["extract_locked"] and not seen["analyze_locked"] and not seen["finish_locked"]


def test_rules_version_and_fingerprint_cover_layerfix(monkeypatch):
    assert runner.RULES_VERSION == "13e4-r1" and "layerfix" in runner._FINGERPRINT_MODULES
    base = runner.code_fingerprint()
    real = runner.inspect.getsource
    monkeypatch.setattr(runner.inspect, "getsource",
                        lambda obj: real(obj) + "# changed" if getattr(obj, "__name__", "").endswith("layerfix")
                        else real(obj))
    assert runner.code_fingerprint() != base


def test_page_glyph_extraction_matches_rawdict(tmp_path):
    with pymupdf.open() as doc:
        page = doc.new_page(width=300, height=200)
        page.insert_text((20, 50), "ab cd", fontname="tiit", fontsize=12)
        data = page.get_text("rawdict", flags=pymupdf.TEXTFLAGS_TEXT)
        glyphs, texts = layerfix.layer_glyphs(page, data, layerfix.font_types(page))
    assert [g.c for g in glyphs] == list("abcd") and texts == ["ab cd"]
    assert "italic" in glyphs[0].roles and glyphs[-1].eol and 0 < glyphs[0].box[0] < 1000


def test_type3_font_detected_by_rawdict_name():
    with pymupdf.open() as doc:
        page = doc.new_page(width=300, height=200)
        span = {"font": "Type3 (12 0 R)", "flags": 0, "size": 10,
                "chars": [{"c": "a", "bbox": (10, 10, 16, 20)}, {"c": "b", "bbox": (16, 10, 22, 20)}]}
        data = {"blocks": [{"type": 0, "lines": [{"dir": (1.0, 0.0), "spans": [span]}]}]}
        glyphs, _ = layerfix.layer_glyphs(page, data, {})
    assert all(g.type3 for g in glyphs)


# =========================================================================== edge cases

try:  # CommonMark rendering of our Markdown (optional test dependency)
    from markdown_it import MarkdownIt

    _MD = MarkdownIt("commonmark")
except ImportError:  # pragma: no cover
    _MD = None


def _render(text):
    if _MD is None:
        pytest.skip("markdown_it not importable")
    return _MD.render(text)


# book typos: only when the OCR form is attested and the layer form is not


def test_book_typo_needs_an_attested_ocr_form():
    b = Book()
    b.healthy("Times-Roman")
    rare = b.add([("the method of Hamilton applies", "Times-Roman")], "the method of Hamiltcn applies")
    b.finish()
    assert c(rare) == "the method of Hamilton applies"  # OCR form unattested: a real misread, fixed


def test_book_typo_skips_when_ocr_form_attested_twice():
    b = Book()
    b.healthy("Times-Roman")
    b.fix.add_corpus(["the pixels here", "more pixels there"])
    el = b.add([("a mix of tixels in each sample", "Times-Roman")], "a mix of pixels in each sample")
    once = Book()
    once.healthy("Times-Roman")
    once.fix.add_corpus(["the pixels here"])  # attested once only: not enough
    el2 = once.add([("a mix of tixels in each sample", "Times-Roman")], "a mix of pixels in each sample")
    b.finish()
    once.finish()
    assert c(el) == "a mix of pixels in each sample" and el["layerfix_flags"]["book_typo_kept_ocr"] == 1
    assert c(el2) == "a mix of tixels in each sample"


def test_cjk_book_typo_needs_the_ocr_pair_attested():
    def run(corpus):
        b = Book()
        b.healthy("FZSS", text=CJK_FILLER)
        b.fix.add_corpus(corpus)
        el = b.add([("样品中的合成萄干粉含量较高并且稳定", "FZSS")], "样品中的合成葡干粉含量较高并且稳定")
        b.finish()
        return el

    assert c(run([])) == "样品中的合成萄干粉含量较高并且稳定"  # OCR pair unattested: applied
    kept = run(["葡干", "葡干粉"])
    assert c(kept) == "样品中的合成葡干粉含量较高并且稳定" and kept["layerfix_flags"]["book_typo_kept_ocr"] == 1


def _text_layer_book(doc):
    page = doc.new_page(width=595, height=842)
    draw_lines(page, prose(30, tag="CORPUS") + ["pixels and pixels and pixels"], y0=80, size=10, step=13)


def test_text_layer_pages_feed_the_corpus(tmp_path, monkeypatch):
    seen = []
    real = BookFix.add_corpus

    def add(self, texts):
        seen.extend(texts)
        return real(self, texts)

    monkeypatch.setattr(BookFix, "add_corpus", add)
    src, entry = _setup(tmp_path, [_text_layer_book], tlf=("b.pdf",))
    _go(tmp_path, src, runner.FakeBackend(respond=_answer))
    plan = json.loads((tmp_path / "work" / entry["sha256"][:16] / "plan.json").read_text())
    if plan[0]["action"] != "text_layer":
        pytest.skip("planner did not choose the text layer for this fixture")
    assert any("pixels and pixels" in t for t in seen)


# emphasis never crosses a line; no opener in front of a block marker


def test_emphasis_never_crosses_lines_or_block_markers():
    b = Book()
    b.healthy("Times-Roman", times=3)
    b.healthy("Times-Bold", times=3)
    lst = b.add_lines([[("intro text ", "Times-Roman"), ("Foo", "Times-Bold")],
                       [("- ", "Times-Roman"), ("Bar", "Times-Bold"), (" and more plain words here", "Times-Roman")]],
                      "intro text Foo\n- Bar and more plain words here")
    head = b.add_lines([[("plain words then ", "Times-Roman"), ("Foo", "Times-Bold")],
                        [("# ", "Times-Roman"), ("Bar", "Times-Bold"), (" and more plain words", "Times-Roman")]],
                       "plain words then Foo\n# Bar and more plain words")
    num = b.add_lines([[("1. foo", "Times-Bold")], [("2. bar", "Times-Bold")],
                       [("and a long plain line of ordinary words here", "Times-Roman")]],
                      "1. foo\n2. bar\nand a long plain line of ordinary words here")
    rule = b.add_lines([[("some words ", "Times-Roman"), ("Foo", "Times-Bold")], [("---", "Times-Bold")],
                        [("Bar", "Times-Bold"), (" and plain words after it", "Times-Roman")]],
                       "some words Foo\n---\nBar and plain words after it")
    code = b.add_lines([[("lead ", "Times-Roman"), ("first item", "Courier")],
                        [("- ", "Times-Roman"), ("second item", "Courier"), (" and words", "Times-Roman")]],
                       "lead first item\n- second item and words")
    b.healthy("Courier", times=3)
    b.finish()
    for el in (lst, head, num, rule, code):
        assert all("\n" not in el["content"][m.start():m.end()]
                   for m in re.finditer(r"\*\*[^*]*\*\*|`[^`]*`", el["content"])), el["content"]
    assert lst["content"] == "intro text **Foo**\n- **Bar** and more plain words here"
    html = _render(lst["content"])
    assert "<strong>Foo</strong>" in html and "<li><strong>Bar</strong>" in html
    assert "**" not in _render(head["content"]).replace("<strong>", "")
    assert num["content"].startswith("1. foo\n2. bar")  # an opener in front of "1." would break the list
    assert num["layerfix_flags"]["emph_unsafe"] >= 1
    assert "**" not in _render(rule["content"])  # markers pair inside each line (the OCR text is a setext heading)
    assert code["content"] == "lead `first item`\n- `second item` and words"


# closers before openers; markdown pairing check


def test_marker_order_closer_before_opener_at_one_offset():
    b = Book()
    b.healthy("Times-Roman", times=3)
    b.healthy("Times-Bold", times=3)
    b.healthy("Courier", times=3)
    el = b.add([("call ", "Times-Roman"), ("ab", "Courier"), (" then ", "Times-Roman"), ("Syntax", "Times-Bold"),
                ("(printf)", "Courier"), (" here", "Times-Roman")], "call ab then Syntax(printf) here")
    b.finish()
    assert c(el) == "call `ab` then **Syntax**`(printf)` here"
    assert "<strong>Syntax</strong><code>(printf)</code>" in _render(c(el))


def test_markdown_line_check():
    assert layerfix._md_line_ok("a **b** and `c*d` and *e*")
    assert not layerfix._md_line_ok("a **b and `c**` d")
    assert not layerfix._md_line_ok("a `b")
    assert layerfix._md_line_ok("- item **b** with $a*b$")
    old, new = "x ab y", "x **ab y"
    assert not layerfix._markdown_ok(old, new, [{"start": 2, "end": 2, "marker": "open"}])


# per-edit validation keeps the good edits


def test_greedy_validation_keeps_valid_edits():
    b = Book()
    el = b.add([("plain words only here", "Times-Roman")], "plain words only here", tail=False)
    work = layerfix._Work(b.record, el)
    good = {"type": "t2_variable", "start": 17, "end": 21, "new": "$here$", "ocr": "here", "layer": "here",
            "font": "x", "wraps": 1}
    bad = {"type": "t2_variable", "start": 0, "end": 5, "new": "$plain{", "ocr": "plain", "layer": "plain",
           "font": "x", "wraps": 1}
    kinds = layerfix._apply(work, [bad, good])
    assert kinds == {"t2_variable": 1} and c(el) == "plain words only $here$"
    assert work.flags["validator_drop"] == 1


# bounded alignment


def test_alignment_cost_is_bounded():
    import time

    a = "".join("abcdefghij"[(i * 7) % 10] for i in range(1500))
    b2 = "".join("abcdefghijo"[(i * 3) % 11] for i in range(1500))
    fix = BookFix()
    glyphs = glyph_line([(b2, "Reek")], 1)
    el = {"category": "text", "content": a, "bbox": [0, 0, 1000, 1000]}
    t = time.process_time()
    fix.analyze_element({"elements": [el]}, el, glyphs, list(range(len(glyphs))))
    assert time.process_time() - t < 0.5 and not fix.works


# glyphs of non-eligible elements stay with them


def test_formula_glyphs_are_not_absorbed_by_the_paragraph():
    fix = BookFix()
    glyphs = (glyph_line([("plain words of the paragraph go here", "Times-Roman")], 1, y=10)
              + glyph_line([("x = y + z", "CMMI10")], 2, y=22)
              + glyph_line([("and the paragraph ends just here", "Times-Roman")], 3, y=34))
    text = {"category": "text", "content": "plain words of the paragraph go here\nand the paragraph ends just here",
            "bbox": [0, 5, 400, 50]}
    formula = {"category": "display_formula", "content": "$$x = y + z$$", "bbox": [10, 20, 100, 34]}
    record = {"elements": [text, formula]}
    fix.analyze(record, glyphs, [])
    fix.finish()
    assert "layerfix_flags" not in text  # no spurious omission flags from the formula's glyphs


# CJK emphasis renders in CommonMark


def test_cjk_emphasis_inside_running_text_renders():
    b = Book()
    b.healthy("FZSS", text=CJK_FILLER)
    b.healthy("FZHei", text=CJK_FILLER)
    el = b.add([("这是", "FZSS"), ("重点内容", "FZHei-Bold"), ("我们继续写下去", "FZSS")], "这是重点内容我们继续写下去")
    quoted = b.add([("这是“", "FZSS"), ("重点", "FZHei-Bold"), ("”内容说明", "FZSS")], "这是“重点”内容说明")
    paren = b.add([("看", "FZSS"), ("中文（注）", "FZHei-Bold", 0), ("好的说明", "FZSS")], "看中文（注）好的说明")
    b.healthy("FZHei-Bold", text=CJK_FILLER)
    b.finish()
    assert c(el) == "这是**重点内容**我们继续写下去"
    assert "<strong>重点内容</strong>" in _render(c(el))
    assert c(quoted) == "这是“**重点**”内容说明" and "<strong>重点</strong>" in _render(c(quoted))
    assert "**" not in c(paren) or "<strong>" in _render(c(paren))


# determinism, _select overlap, links, t2 in code spans / URLs


def test_determinism_across_hash_seeds(tmp_path):
    import os
    import subprocess
    import sys

    script = tmp_path / "det.py"
    script.write_text(
        "import json, sys\n"
        "sys.path[:0] = [%r, %r]\n"
        "from ocr_serving import dtshim; dtshim.install()\n"
        "from rescan.test_layerfix import Book, CJK_FILLER\n"
        "b = Book(); b.healthy('Times-Roman'); b.healthy('Times-Bold')\n"
        "b.add([('so ', 'Times-Roman'), ('x', 'Times-Italic'), (' has the ', 'Times-Roman'),"
        " ('main result', 'Times-Bold'), (' now', 'Times-Roman')], 'so x has the main result now')\n"
        "b.add([('the flag O_CLOEXEC is set', 'Times-Roman')], 'the flag 0_CLOEXEC is set')\n"
        # a regular ``tests`` package elsewhere on the path (the Gradus main repository's) would shadow the
        # namespace package ``tests`` here, so the test package is imported as ``rescan`` from its parent
        "print(json.dumps([b.record, b.finish()], sort_keys=True))\n" % tuple(str(p) for p in Path(__file__).resolve().parents[1:3]))
    outs = []
    for seed in ("1", "2"):
        env = dict(os.environ, PYTHONHASHSEED=seed)
        outs.append(subprocess.run([sys.executable, str(script)], capture_output=True, text=True, env=env,
                                   check=True).stdout)
    assert outs[0] == outs[1] and outs[0]


def test_select_drops_overlaps_and_whole_emphasis_groups():
    work = layerfix._Work({}, {"content": "abcdef"})
    edits = [{"start": 1, "end": 3, "new": "X"},
             {"start": 2, "end": 2, "new": "**", "group": 7, "marker": "open"},
             {"start": 5, "end": 5, "new": "**", "group": 7, "marker": "close"},
             {"start": 4, "end": 5, "new": "Y"}]
    kept = layerfix._select(work, edits)
    assert [e["new"] for e in kept] == ["X", "Y"] and work.flags["overlap"] >= 1


def test_emphasis_next_to_an_ocr_link():
    b = Book()
    b.healthy("Times-Roman", times=3)
    b.healthy("Times-Bold", times=3)
    el = b.add([("see [", "Times-Roman"), ("the docs", "Times-Bold"), ("](http://x.org) now", "Times-Roman")],
               "see [the docs](http://x.org) now")
    b.finish()
    assert c(el) == "see [**the docs**](http://x.org) now"
    assert '<a href="http://x.org"><strong>the docs</strong></a>' in _render(c(el))


def test_t2_inside_ocr_code_span_or_url_is_left_alone():
    b = Book()
    code = b.add([("use ", "Times-Roman"), ("x", "Times-Italic"), (" here", "Times-Roman")], "use `x` here")
    url = b.add([("at http://a.b/", "Times-Roman"), ("x", "Times-Italic"), (" now", "Times-Roman")],
                "at http://a.b/x now")
    b.finish()
    assert c(code) == "use `x` here" and c(url) == "at http://a.b/x now"


# abbreviations, labels, initials


@pytest.mark.parametrize("segments,content", [
    ([("that is, ", "Times-Roman"), ("i.e.", "CMTI10"), (" the rest", "Times-Roman")], "that is, i.e. the rest"),
    ([("as in ", "Times-Roman"), ("e.g.", "Times-Italic"), (" this", "Times-Roman")], "as in e.g. this"),
    ([("from ", "Times-Roman"), ("M.I.T.", "Times-Italic"), (" press", "Times-Roman")], "from M.I.T. press"),
    ([("the ", "Times-Roman"), ("E. coli", "Times-Italic"), (" cells", "Times-Roman")], "the E. coli cells"),
    ([("E", "Times-Italic"), (". ", "Times-Roman"), ("coli", "Times-Italic"), (" cells", "Times-Roman")],
     "E. coli cells"),
    ([("b", "Times-Italic"), (". Determine the value", "Times-Roman")], "b. Determine the value"),
    ([("b", "Times-Italic"), (") Determine the value", "Times-Roman")], "b) Determine the value"),
])
def test_t2_leaves_abbreviations_labels_and_initials(segments, content):
    b = Book()
    el = b.add(segments, content)
    b.finish()
    assert "$" not in el["content"], el["content"]


def test_t2_closing_parenthesis_and_period():
    b = Book()
    par = b.add([("(where ", "Times-Roman"), ("x", "Times-Italic"), (") holds", "Times-Roman")], "(where x) holds")
    end = b.add([("the value of ", "Times-Roman"), ("x", "Times-Italic"), (".", "Times-Roman")], "the value of x.",
                tail=False)
    b.finish()
    assert c(par) == "(where $x$) holds" and end["content"] == "the value of $x$."


# titles, bold context, evidence regex, blackboard


def test_t1_skips_titles_bold_lines_and_upright_semibold():
    b = Book()
    title = b.add([("Output Resistance ", "Officina-Bold"), ("R", "Officina-BoldItalic")], "Output Resistance $R$",
                  category="paragraph_title")
    line = b.add([("Output Resistance ", "Officina-Bold"), ("R", "Officina-BoldItalic"),
                  (" of the amplifier stage", "Officina-Bold")], "Output Resistance $R$ of the amplifier stage")
    semi = b.add([("the matrix ", "Minion"), ("A", "MinionPro-Semibold"), (" here", "Minion")], "the matrix $A$ here")
    bb = b.add([("for all ", "CMR10"), ("R", "bbold10"), (" values", "CMR10")], "for all $R$ values")
    b.finish()
    assert c(title) == "Output Resistance $R$" and title["layerfix_flags"]["t1_title"] == 1
    assert c(line) == "Output Resistance $R$ of the amplifier stage" and line["layerfix_flags"]["t1_bold_context"]
    assert c(semi) == "the matrix $A$ here" and semi["layerfix_flags"]["t1_bold_upright"] == 1
    assert "bold" not in font_roles("bbold10", 0) and "bold" not in font_roles("Blackboard", 0)
    assert c(bb) == r"for all $\mathbb{R}$ values"
    assert not layerfix._MATH_BOLD_EVIDENCE.search("MicrosoftYaHei-Bold")
    assert not layerfix._MATH_BOLD_EVIDENCE.search("MinionPro-Semibold")


# numbers in variable runs


def test_variable_run_numbers():
    b = Book()
    k = b.add([("so ", "Times-Roman"), ("x", "Times-Italic"), (" = 10,000 units", "Times-Roman")],
              "so x = 10,000 units")
    frac = b.add([("so ", "Times-Roman"), ("x", "Times-Italic"), (" = 1/2 here", "Times-Roman")],
                 "so x = 1/2 here")
    pct = b.add([("so ", "Times-Roman"), ("x", "Times-Italic"), (" = 50% here", "Times-Roman")],
                "so x = 50% here")
    b.finish()
    assert c(k) == "so $x = 10,000$ units"
    assert c(frac) == "so $x$ = 1/2 here" and c(pct) == "so $x$ = 50% here"


# subsets keyed separately


def test_font_health_is_keyed_by_subset():
    b = Book()
    good, bad = {"fid": "AAAAAA+Garamond"}, {"fid": "BBBBBB+Garamond"}
    for _ in range(6):
        b.add([(FILLER, "Garamond", 0, good)], FILLER, tail=False)
    for _ in range(20):  # this subset maps "c" to "e": a systematic substitution
        b.add([("the eat sat on the mat with a eup", "Garamond", 0, bad)], "the cat sat on the mat with a cup",
              tail_font="TailSans")
    assert b.fix.font_health("AAAAAA+Garamond") is None
    assert b.fix.font_health("BBBBBB+Garamond") == "substitutions"
    b.finish()
    assert all("cat" in e["content"] for e in b.record["elements"][6:])


# no edit at an element edge


def test_no_character_edit_at_the_element_edges():
    b = Book()
    b.healthy("Times-Roman")
    first = b.add([("9 items are listed in the following table here", "Times-Roman")],
                  "2 items are listed in the following table here", tail=False)
    b.finish()
    assert first["content"].startswith("2 items")


# Greek variants and superscripts


def test_t2_greek_variant_and_superscript():
    b = Book()
    phi = b.add([("the angle ", "Times-Roman"), ("ϕ", "CMMI10"), (" is small", "Times-Roman")], "the angle ϕ is small")
    sup = b.add([("a note", "Times-Roman"), (" ", "Times-Roman"), ("a", "Times-Italic", 0, {"sup": True}),
                 (" here", "Times-Roman")], "a note a here")
    b.finish()
    assert c(phi) == r"the angle $\phi$ is small"
    assert c(sup) == "a note a here"
    assert layerfix._latexify("µ") == r"\mu"


# layer gates


def test_t2_needs_a_trusted_layer_font():
    b = Book()
    t3 = b.add([("so ", "Times-Roman"), ("x", "T3Italic", 2, {"type3": True}), (" here", "Times-Roman")],
               "so x here")
    b.add([("so ", "Times-Roman"), ("\x02\x03", "BadItalic", 2), (" here", "Times-Roman")], "so == here")
    bad = b.add([("so ", "Times-Roman"), ("y", "BadItalic", 2), (" here", "Times-Roman")], "so y here")
    b.finish()
    assert c(t3) == "so x here" and c(bad) == "so y here"
    assert t3["layerfix_flags"]["layer_untrusted"] == 1


# a failing page leaves nothing queued


def test_failing_page_drops_its_queued_works(monkeypatch):
    fix = BookFix()
    calls = {"n": 0}
    real = BookFix._analyze_element

    def flaky(self, *a, **k):
        calls["n"] += 1
        if calls["n"] == 2:
            raise RuntimeError("boom")
        return real(self, *a, **k)

    monkeypatch.setattr(BookFix, "_analyze_element", flaky)
    g1 = glyph_line([("so ", "Times-Roman"), ("x", "Times-Italic"), (" here and there", "Times-Roman")], 1, y=10)
    g2 = glyph_line([("more words of text", "Times-Roman")], 2, y=40)
    e1 = {"category": "text", "content": "so x here and there", "bbox": [0, 5, 500, 25]}
    e2 = {"category": "text", "content": "more words of text", "bbox": [0, 35, 500, 55]}
    with pytest.raises(RuntimeError):
        fix.analyze({"elements": [e1, e2]}, g1 + g2, [])
    assert fix.works == []


# index pages


def test_index_pages_get_no_emphasis_but_keep_character_fixes():
    b = Book()
    b.healthy("Times-Roman", times=3)
    b.healthy("Times-Bold", times=3)
    b.record["elements"].append({"category": "paragraph_title", "content": "Index", "bbox": [0, 0, 1, 1]})
    fix = b.fix
    glyphs = glyph_line([("boolean, ", "Times-Roman"), ("21", "Times-Bold"), (", 36 and the flag O_CLOEXEC is set",
                                                                             "Times-Roman")], 99, y=900)
    el = {"category": "text", "content": "boolean, 21, 36 and the flag 0_CLOEXEC is set", "bbox": [0, 890, 1000, 920]}
    b.record["elements"].append(el)
    fix.analyze_element(b.record, el, glyphs, list(range(len(glyphs))), index=layerfix.is_index_page(b.record))
    summary = fix.finish()
    assert el["content"] == "boolean, 21, 36 and the flag O_CLOEXEC is set"
    assert el["layerfix_flags"]["emph_index"] == 1
    assert summary["pages_char_math"] == 1


def test_index_page_detection_by_density():
    lines = "\n".join(f"term {i}, {i * 3}, {i * 7}" for i in range(12))
    assert layerfix.is_index_page({"elements": [{"category": "text", "content": lines}]})
    assert not layerfix.is_index_page({"elements": [{"category": "text", "content": FILLER}]})
    assert layerfix.is_index_page({"elements": [{"category": "paragraph_title", "content": "## 名词索引"}]})


# page tallies


def test_summary_separates_emphasis_only_pages():
    fix = BookFix()
    pages = []
    for k, (seg, content) in enumerate([
        ([("see the ", "Times-Roman"), ("main result", "Times-Bold"), (" below and more words", "Times-Roman")],
         "see the main result below and more words"),
        ([("verify that this ", "Times-Roman"), ("d", "Times-Italic"), (" satisfies it fully", "Times-Roman")],
         "verify that this d satisfies it fully"),
    ]):
        record = {"page_index": k, "elements": []}
        for _ in range(3):
            g = glyph_line([(FILLER, "Times-Bold")], 1)
            e = {"category": "text", "content": FILLER, "bbox": [0, 0, 1000, 1000]}
            fix.layer_stats(g, [])
            fix.analyze_element(record, e, g, list(range(len(g))))
            g = glyph_line([(FILLER, "Times-Roman")], 1)
            fix.layer_stats(g, [])
            fix.analyze_element(record, e, g, list(range(len(g))))
        g = glyph_line(seg, 2)
        e = {"category": "text", "content": content, "bbox": [0, 0, 1000, 1000]}
        record["elements"].append(e)
        fix.analyze_element(record, e, g, list(range(len(g))))
        pages.append(record)
    summary = fix.finish()
    assert summary["pages_changed"] == 2 and summary["pages_emphasis_only"] == 1 and summary["pages_char_math"] == 1
    assert pages[0]["layerfix_emphasis"] == 1


def test_long_paragraph_is_aligned_through_anchors():
    words = ("alpha beta gamma delta epsilon zeta theta kappa lambda sigma omega river stone cloud forest "
             "window garden market silver copper").split()
    text = " ".join(words[(i * 7) % len(words)] + str(i % 10) for i in range(260))
    assert len(text) ** 2 > layerfix.MAX_ALIGN_PRODUCT
    b = Book()
    b.healthy("Times-Roman", times=3)
    k = next(i for i in range(900, 1000) if text[i].islower() and text[i - 1].islower() and text[i + 1].islower())
    wrong = "q" if text[k] != "q" else "z"
    ocr = text[:k] + wrong + text[k + 1:]
    el = b.add([(text, "Times-Roman")], ocr, tail=False)
    assert layerfix.align(ocr.replace(" ", ""), text.replace(" ", "")) is not None
    b.finish()
    assert el["content"] == text and el["layerfix"][0]["type"] == "t3_char"


def test_italic_run_of_variables_is_not_emphasis():
    b = Book()
    b.healthy("Times-Roman", times=3)
    b.healthy("Times-Italic", times=3)
    el = b.add([("vanishes unless ", "Times-Roman"), ("j = l", "Times-Italic"), (".", "Times-Roman")],
               "vanishes unless j = l.")
    b.finish()
    assert c(el) == "vanishes unless $j = l$."


def test_character_edit_needs_a_clean_neighbourhood():
    b = Book()
    b.healthy("Times-Roman", times=8)
    # the layer around the edit is scrambled (reading order): a look-alike substitution must not pass
    ocr = FILLER + " activities such that " + FILLER
    el = b.add([(FILLER + " acxtiyvitzies much that " + FILLER, "Times-Roman")], ocr, tail=False)
    ok = b.add([(FILLER + " activities much that " + FILLER, "Times-Roman")], ocr, tail=False)
    b.finish()
    assert el["content"] == ocr  # three other differences right next to the edit
    assert ok["content"] != ocr  # the same edit with a clean neighbourhood


def test_styled_math_token_is_not_substituted():
    b = Book()
    b.healthy("LucidaMath", times=3)
    el = b.add([("if these are y", "LucidaMath"), ("1, and so on", "LucidaMath")],
               r"if these are $\mathcal{Y}_1$, and so on")
    b.finish()
    assert c(el) == r"if these are $\mathcal{Y}_1$, and so on"
