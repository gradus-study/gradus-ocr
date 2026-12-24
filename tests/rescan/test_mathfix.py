"""Math escape restore tests (MIT-licensed; synthetic data only)."""

from __future__ import annotations

import json

from ocr_serving.rescan import runner
from ocr_serving.rescan.mathfix import restore_math_escapes as fix

from .test_runner import _go, _scan, _setup


def test_restores_eaten_commands_inside_math():
    raw = json.loads(r'"$a \ne b \neq c$ and $$\nu + \theta \times \frac{1}{2} \beta \bar x \right) \rho \tau$$"')
    out, n = fix(raw)
    assert out == r"$a \ne b \neq c$ and $$\nu + \theta \times \frac{1}{2} \beta \bar x \right) \rho \tau$$"
    assert n == 11
    got = "\\(\nabla f \\not\\in A\\) \\[x \ni y\\]"  # \( NEWLINE+abla ... \) \[ ... NEWLINE+i y \]
    assert fix(got) == (r"\(\nabla f \not\in A\) \[x \ni y\]", 2)


def test_text_outside_math_and_unknown_words_untouched():
    text = json.loads(r'"line one\nnew line\tTab and \ntext, then $x\nz$ and $\nnu$"')
    assert fix(text) == (text, 0)  # outside math, unknown words, longer letter runs (nnu, newline->'z')


def test_genuine_newlines_in_display_math_untouched():
    rows = "$$\\begin{aligned}\nea &= b \\\\\ne^x &= c \\\\\n  nu\n\\end{aligned}$$"
    assert fix(rows) == (rows, 0)
    assert fix("$$a = b\n\nc$$") == ("$$a = b\n\nc$$", 0)
    assert fix("$$x \\\\\ne y$$")[1] == 0  # after a row break `\\`
    assert fix("$$x\ne y$$") == ("$$x\\ne y$$", 1)


def test_boundary_requires_full_command_word():
    assert fix("$a\theta$") == ("$a\\theta$", 1)  # TAB + "heta"
    assert fix("$a\thetas$")[1] == 0 and fix("$a\the$")[1] == 0
    assert fix("$a\x08oldsymbol{x}$") == ("$a\\boldsymbol{x}$", 1)
    assert fix("$a\x0crac{1}{2}$") == ("$a\\frac{1}{2}$", 1)
    assert fix("$a\rho$") == ("$a\\rho$", 1)  # CR + "ho"
    assert fix("$a\nu b$") == ("$a\\nu b$", 1)  # NEWLINE + "u b"


def test_assembly_applies_and_records_count_without_touching_raw(tmp_path):
    content = json.loads(r'"$a \ne b$ and $\theta$"')
    answer = json.dumps([{"category": "text", "content": content, "bbox": [100, 100, 300, 200]}])
    src, entry = _setup(tmp_path, [_scan] * 2)
    _go(tmp_path, src, runner.FakeBackend(respond=lambda prompt, name: answer))
    book = tmp_path / "work" / entry["sha256"][:16]
    pages = json.loads((book / "ocr_pages.json").read_text())["pages"]
    assert [p["math_escapes_restored"] for p in pages] == [2, 2]
    assert pages[0]["elements"][0]["content"] == r"$a \ne b$ and $\theta$"
    raw = json.loads((book / "raw" / "p0000.json").read_text())
    assert raw["halves"]["full"]["text"] == answer  # raw untouched


def test_multiline_display_style_newline_after_opener_is_layout():
    for text in ("$$\ne^x = 1\n$$", "$$\nu = v\n$$", "\\[\ni + 1\n\\]", "$$\n  i = 1\n$$"):
        assert fix(text) == (text, 0), text
    # same opener but a one-line display or inline math: the newline is an eaten command
    assert fix("$$\nu = v$$") == ("$$\\nu = v$$", 1)
    assert fix("$\nu$") == ("$\\nu$", 1)
    assert fix("$$a\nb\n$$") == ("$$a\nb\n$$", 0)


def test_review_probes_layout_segments_keep_short_words():
    for text in ("$$\nx=1\ne\n$$", "$$\nx=1\nu = 2\n$$", "$$\nx = 1\ne = 2\n$$", "$$ a = b\ne^{x}\n$$",
                 "$\\begin{array}{c}\ne\\end{array}$", "$$\\begin{aligned}\ne &= 1\n\\end{aligned}$$"):
        assert fix(text) == (text, 0), text
    # long unambiguous commands are still restored inside a layout-style segment
    assert fix("$$\nx\\neq y\n$$")[1] == 0  # already correct text: backslash present, nothing to do
    assert fix("$$\na\neq b\n$$") == ("$$\na\\neq b\n$$", 1)
    assert fix("$$\n\\nabla\n$$")[1] == 0


def test_review_probes_inline_and_currency():
    assert fix("$x=1,\nu=2$") == ("$x=1,\\nu=2$", 1)  # only newline of the segment is the candidate
    assert fix("cost $5.\nu is it. also $7") == ("cost $5.\nu is it. also $7", 0)
    assert fix("价格是$3\neq 便宜$") == ("价格是$3\neq 便宜$", 0)
    assert fix("pay \\$5\neq and \\$6") == ("pay \\$5\neq and \\$6", 0)  # escaped dollars never delimit
    two = "$a$ text\n$b\nu c$"
    assert fix(two) == ("$a$ text\n$b\\nu c$", 1)
    assert fix("$a\n\nb\ne$") == ("$a\n\nb\ne$", 0)  # a blank line cannot be inside inline math


def test_review_whitelist_additions():
    for body, word in (("\x08oxed{x}", "boxed"), ("\x08oxtimes", "boxtimes"), ("\x08igcirc", "bigcirc"),
                       ("\rightleftharpoons", "rightleftharpoons"), ("\textcolor{red}{x}", "textcolor"),
                       ("\triangledown", "triangledown"), ("\tt", "tt"), ("\nLeftrightarrow", "nLeftrightarrow")):
        out, n = fix(f"$a {body} b$")
        assert n == 1 and f"\\{word}" in out, word


def test_skip_categories_code_and_table(tmp_path):
    answer = json.dumps([
        {"category": "text", "content": "$a\x08ar$"}, {"category": "table", "content": "$a\x08ar$"},
        {"category": "algorithm", "content": "$a\x08ar$"}, {"category": "code", "content": "$a\x08ar$"}])
    src, entry = _setup(tmp_path, [_scan])
    _go(tmp_path, src, runner.FakeBackend(respond=lambda prompt, name: answer))
    page = json.loads((tmp_path / "work" / entry["sha256"][:16] / "ocr_pages.json").read_text())["pages"][0]
    assert [e["content"] for e in page["elements"]] == ["$a\\bar$"] + ["$a\x08ar$"] * 3
    assert page["math_escapes_restored"] == 1
