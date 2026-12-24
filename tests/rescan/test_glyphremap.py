"""Glyph remap of unhealthy text-layer fonts for the structure check (MIT-licensed; synthetic data only).

Every PDF is built here: fonts come from fontTools' FontBuilder (box glyphs with chosen names), simple-font
dictionaries with chosen /Differences and optional /ToUnicode maps, Type3 fonts with rectangle CharProcs."""

from __future__ import annotations

import io
import json
from typing import Any

from fontTools.fontBuilder import FontBuilder
from fontTools.misc.eexec import encrypt
from fontTools.pens.t2CharStringPen import T2CharStringPen
from fontTools.pens.ttGlyphPen import TTGlyphPen
import pymupdf
import pytest

from ocr_serving.rescan import glyphremap as GR
from ocr_serving.rescan import layerfix as LF
from ocr_serving.rescan import runner

from .test_runner import _go, _setup

W, H = 595.0, 842.0


# ----------------------------------------------------------------------------------------------- PDF builder


def _box(pen, k):
    w = 120 + 37 * (k % 9)  # distinct outlines per glyph
    pen.moveTo((40, 0))
    pen.lineTo((40 + w, 0))
    pen.lineTo((40 + w, 300 + 20 * (k % 13)))
    pen.lineTo((40, 300 + 20 * (k % 13)))
    pen.closePath()


def tt_program(names: list[str]) -> bytes:
    fb = FontBuilder(1000, isTTF=True)
    order = [".notdef"] + names
    fb.setupGlyphOrder(order)
    fb.setupCharacterMap({})
    glyphs = {}
    for k, n in enumerate(order):
        pen = TTGlyphPen(None)
        _box(pen, k)
        glyphs[n] = pen.glyph()
    fb.setupGlyf(glyphs)
    fb.setupHorizontalMetrics({n: (500, 40) for n in order})
    fb.setupHorizontalHeader(ascent=800, descent=-200)
    fb.setupNameTable({"familyName": "Synth", "styleName": "Regular"})
    fb.setupOS2()
    fb.setupPost(keepGlyphNames=True)
    out = io.BytesIO()
    fb.save(out)
    return out.getvalue()


def cff_program(names: list[str]) -> bytes:
    from fontTools.ttLib import TTFont

    fb = FontBuilder(1000, isTTF=False)
    order = [".notdef"] + names
    fb.setupGlyphOrder(order)
    fb.setupCharacterMap({})
    cs = {}
    for k, n in enumerate(order):
        pen = T2CharStringPen(500, None)
        _box(pen, k)
        cs[n] = pen.getCharString()
    fb.setupCFF("SynthCFF", {"FullName": "SynthCFF"}, cs, {})
    fb.setupHorizontalMetrics({n: (500, 40) for n in order})
    fb.setupHorizontalHeader(ascent=800, descent=-200)
    fb.setupNameTable({"familyName": "SynthCFF", "styleName": "Regular"})
    fb.setupOS2()
    fb.setupPost()
    buf = io.BytesIO()
    fb.save(buf)
    font = TTFont(io.BytesIO(buf.getvalue()))
    out = io.BytesIO()
    font["CFF "].cff.compile(out, font)
    return out.getvalue()


def tounicode(pairs: dict[int, str]) -> bytes:
    body = "\n".join(f"<{c:02X}> <{''.join(f'{ord(u):04X}' for u in t)}>" for c, t in sorted(pairs.items()))
    return ("/CIDInit /ProcSet findresource begin 12 dict begin begincmap /CIDSystemInfo << /Registry (Adobe) "
            "/Ordering (UCS) /Supplement 0 >> def /CMapName /Adobe-Identity-UCS def /CMapType 2 def "
            "1 begincodespacerange <00> <FF> endcodespacerange "
            f"{len(pairs)} beginbfchar\n{body}\nendbfchar endcmap CMapName currentdict /CMapName exch "
            "defineresource pop end end").encode()


class Page:
    """One synthetic page: Helvetica (``F0``) plus embedded fonts; ``line`` draws runs and returns its OCR box."""

    def __init__(self, doc: pymupdf.Document):
        self.doc = doc
        self.page = doc.new_page(width=W, height=H)
        self.fonts = {"F0": "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>"}
        self.ops: list[str] = []
        self.xrefs: dict[str, int] = {}

    def _obj(self, s: str) -> int:
        x = self.doc.get_new_xref()
        self.doc.update_object(x, s)
        return x

    def _stream(self, d: str, data: bytes) -> int:
        x = self._obj(d)
        self.doc.update_stream(x, data)
        return x

    def simple(self, res: str, base: str, names: list[str], kind: str = "tt", tu: dict[int, str] | None = None) -> None:
        """Codes 1..n draw ``names`` (the program's gids 1..n)."""
        prog = tt_program(names) if kind == "tt" else cff_program(names)
        ff = self._stream("<<>>", prog) if kind == "tt" else self._stream("<< /Subtype /Type1C >>", prog)
        diff = "[1 " + " ".join("/" + n for n in names) + "]"
        widths = " ".join("500" for _ in names)
        fkey = "/FontFile2" if kind == "tt" else "/FontFile3"
        sub = "/TrueType" if kind == "tt" else "/Type1"
        tus = f" /ToUnicode {self._stream('<<>>', tounicode(tu))} 0 R" if tu else ""
        self.xrefs[res] = self._obj(
            f"<< /Type /Font /Subtype {sub} /BaseFont /{base} /FirstChar 1 /LastChar {len(names)} /Widths [{widths}] "
            f"/Encoding << /Type /Encoding /Differences {diff} >>{tus} /FontDescriptor << /Type /FontDescriptor "
            f"/FontName /{base} /Flags 4 /FontBBox [0 -200 1000 800] /ItalicAngle 0 /Ascent 800 /Descent -200 "
            f"/CapHeight 600 /StemV 80 {fkey} {ff} 0 R >> >>")
        self.fonts[res] = f"{self.xrefs[res]} 0 R"

    def type3(self, res: str, names: list[str], shapes: list[int] | None = None) -> None:
        """Codes 0..n-1 draw ``names``; ``shapes`` picks the rectangle of each glyph (same shape = same bitmap)."""
        shapes = shapes or list(range(len(names)))
        procs = {n: self._stream("<<>>", f"500 0 0 0 {60 + 40 * s} 600 d1\n0 0 {60 + 40 * s} {300 + 20 * s} re f"
                                 .encode()) for n, s in zip(names, shapes)}
        cp = " ".join(f"/{n} {x} 0 R" for n, x in procs.items())
        diff = "[0 " + " ".join("/" + n for n in names) + "]"
        widths = " ".join("500" for _ in names)
        self.xrefs[res] = self._obj(
            f"<< /Type /Font /Subtype /Type3 /FontBBox [0 0 500 600] /FontMatrix [0.001 0 0 0.001 0 0] "
            f"/CharProcs << {cp} >> /Encoding << /Type /Encoding /Differences {diff} >> /FirstChar 0 "
            f"/LastChar {len(names) - 1} /Widths [{widths}] /Resources << >> >>")
        self.fonts[res] = f"{self.xrefs[res]} 0 R"

    def line(self, y: float, runs: list[tuple[str, Any]], size: float = 10.0, x: float = 60.0) -> list[float]:
        ops = [f"BT 1 0 0 1 {x} {H - y} Tm"]
        for res, text in runs:
            if res == "F0":
                esc = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
                ops.append(f"/F0 {size} Tf ({esc}) Tj")
            else:
                ops.append(f"/{res} {size} Tf <{''.join(f'{c:02X}' for c in text)}> Tj")
        ops.append("ET")
        self.ops.append(" ".join(ops))
        return [round(v, 1) for v in (40 / W * 1000, (y - size - 2) / H * 1000, 980, (y + 3) / H * 1000)]

    def finish(self) -> None:
        fonts = " ".join(f"/{k} {v}" for k, v in self.fonts.items())
        self.doc.xref_set_key(self.page.xref, "Resources", f"<< /Font << {fonts} >> >>")
        c = self._stream("<<>>", "\n".join(self.ops).encode("latin-1"))
        self.doc.xref_set_key(self.page.xref, "Contents", f"{c} 0 R")


PROSE = "the synthetic layer line number {:02d} carries plain words for the alignment of the glyphs"


def _book(tmp_path, build, name="b.pdf"):
    """``build(doc) -> list of OCR elements of page 0``; returns (src, entry, elements)."""
    holder = {}

    def builder(doc):
        holder["els"] = build(doc)

    src, entry = _setup(tmp_path, [builder], name=name)
    return src, entry, holder["els"]


def _assemble(tmp_path, src, els):
    _go(tmp_path, src, runner.FakeBackend(respond=lambda prompt, name: json.dumps(els)))


def _out(tmp_path, entry):
    base = tmp_path / "work" / entry["sha256"][:16]
    pages = json.loads((base / "ocr_pages.json").read_text())["pages"]
    done = json.loads((base / "done.json").read_text())
    cache = json.loads((base / GR.CACHE_NAME).read_text()) if (base / GR.CACHE_NAME).is_file() else None
    return pages, done, cache


def _table(cache):
    return {tuple(r[0]): r for r in cache["map"]}


# ----------------------------------------------------------------------------------------------- scenarios

MATH = {"H11001": "+", "H11005": "=", "H11011": "×"}
REL = {"C1": "÷", "C2": "±"}


def _unmapped_fonts(doc):
    """A TrueType and a CFF (Type1) font with private glyph names and no ToUnicode: the layer has control codes."""
    p = Page(doc)
    p.simple("F2", "AAAAAA+SynthTT", list(MATH), "tt")
    p.simple("F3", "AAAAAB+SynthCFF", list(REL), "cff")
    els = []
    for i in range(14):
        y = 80 + 18 * i
        box = p.line(y, [("F0", f"a{i} "), ("F2", [1]), ("F0", f" b{i} "), ("F2", [2]), ("F0", f" c{i} "),
                         ("F2", [3]), ("F0", f" d{i} "), ("F3", [1]), ("F0", f" e{i} "), ("F3", [2]),
                         ("F0", f" {PROSE.format(i)[:40]}")])
        els.append({"category": "text", "bbox": box,
                    "content": f"a{i} + b{i} = c{i} × d{i} ÷ e{i} ± {PROSE.format(i)[:40]}"})
    y = 420
    box = p.line(y, [("F0", "x "), ("F2", [1]), ("F0", " y "), ("F2", [2]), ("F0", " z "), ("F2", [3]),
                     ("F0", " w")], size=12, x=200)
    els.append({"category": "display_formula", "bbox": [round(190 / W * 1000, 1), box[1], 600, box[3]],
                "content": "$$ x + y = z \\times w $$"})
    p.finish()
    return els


def _xref(doc_path, base):
    with pymupdf.open(doc_path) as doc:
        return {f[3]: f[0] for f in doc[0].get_fonts(full=True)}[base]


def test_truetype_and_type1_without_tounicode_are_learned_and_checked(tmp_path):
    src, entry, els = _book(tmp_path, _unmapped_fonts)
    _assemble(tmp_path, src, els)
    pages, done, cache = _out(tmp_path, entry)
    tt, cff = _xref(src / "b.pdf", "AAAAAA+SynthTT"), _xref(src / "b.pdf", "AAAAAB+SynthCFF")
    table = _table(cache)
    assert {k: table[k][1] for k in table} == {("x", tt, 1): "+", ("x", tt, 2): "=", ("x", tt, 3): "×",
                                               ("x", cff, 1): "÷", ("x", cff, 2): "±"}
    assert {r[2] for r in table.values()} == {"A"}  # private names: method A alone
    assert cache["fonts"]["SynthTT"]["health"] == "unmapped_glyphs"
    formula = pages[0]["elements"][-1]
    assert formula["structure_check"]["class"] == "ok"  # checkable through the remapped view
    assert pages[0]["structure_check_remapped"] >= 3
    gr = done["report"]["glyph_remap"]
    assert gr["cache"] == "miss" and gr["remapped_fonts"] == 2 and gr["pages_remapped"] == 1
    assert done["rules_version"] == "13e4-r1"


def _strip_structure(pages):
    out = json.loads(json.dumps(pages))
    for p in out:
        for k in [k for k in p if k.startswith("structure_check")]:
            del p[k]
        for e in p["elements"]:
            for k in ("structure_check", "crop", "structfix"):
                e.pop(k, None)
    return out


def _no_remap(monkeypatch):
    def boom(self, *a, **k):
        raise RuntimeError("remap disabled for the test")

    monkeypatch.setattr(GR.Collector, "learn", boom)


def test_text_output_is_invariant_and_unmapped_formula_becomes_checkable(tmp_path, monkeypatch):
    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir()
    b.mkdir()
    src, entry, els = _book(a, _unmapped_fonts)
    _assemble(a, src, els)
    with_remap, _, _ = _out(a, entry)
    with monkeypatch.context() as m:
        _no_remap(m)
        src_b, entry_b, _ = _book(b, _unmapped_fonts)
        _assemble(b, src_b, els)
    without, done_b, cache_b = _out(b, entry_b)
    assert cache_b is None and done_b["report"]["glyph_remap"]["error"].startswith("RuntimeError")
    # code restore, layerfix (edits, flags, emphasis) and every content: byte-identical
    assert json.dumps(_strip_structure(with_remap), sort_keys=True) == json.dumps(_strip_structure(without),
                                                                                  sort_keys=True)
    before = without[0]["elements"][-1]["structure_check"]
    assert before["class"] == "unchecked" and before["evidence"]["why"] == "unmapped"
    assert with_remap[0]["elements"][-1]["structure_check"]["class"] == "ok"


def test_cache_hit_and_miss_are_byte_identical_and_deterministic(tmp_path):
    src, entry, els = _book(tmp_path, _unmapped_fonts)
    base = tmp_path / "work" / entry["sha256"][:16]
    _assemble(tmp_path, src, els)
    miss = (base / "ocr_pages.json").read_bytes()
    cache1 = (base / GR.CACHE_NAME).read_bytes()
    (base / "done.json").unlink()  # force re-assembly from the stored raw pages
    _assemble(tmp_path, src, els)
    _, done, _ = _out(tmp_path, entry)
    assert done["report"]["glyph_remap"]["cache"] == "hit"
    assert (base / "ocr_pages.json").read_bytes() == miss
    assert (base / GR.CACHE_NAME).read_bytes() == cache1
    # a stale key is ignored: learned again, same bytes
    data = json.loads(cache1)
    data["key"] = "stale"
    (base / GR.CACHE_NAME).write_text(json.dumps(data))
    (base / "done.json").unlink()
    _assemble(tmp_path, src, els)
    _, done, _ = _out(tmp_path, entry)
    assert done["report"]["glyph_remap"]["cache"] == "miss"
    assert (base / "ocr_pages.json").read_bytes() == miss and (base / GR.CACHE_NAME).read_bytes() == cache1
    # an independent run (another work dir) gives the same bytes
    other = tmp_path / "again"
    other.mkdir()
    src2, entry2, _ = _book(other, _unmapped_fonts)
    _assemble(other, src2, els)
    assert (other / "work" / entry2["sha256"][:16] / "ocr_pages.json").read_bytes() == miss


def test_ocr_text_change_invalidates_the_cache(tmp_path):
    src, entry, els = _book(tmp_path, _unmapped_fonts)
    base = tmp_path / "work" / entry["sha256"][:16]
    _assemble(tmp_path, src, els)
    key1 = json.loads((base / GR.CACHE_NAME).read_text())["key"]
    raw = base / "raw" / "p0000.json"
    data = json.loads(raw.read_text())
    for h in data["halves"].values():
        h["text"] = h["text"].replace("a0 +", "a0  +")
    raw.write_text(json.dumps(data))
    _assemble(tmp_path, src, els)
    _, done, _ = _out(tmp_path, entry)
    assert done["report"]["glyph_remap"]["cache"] == "miss"
    assert json.loads((base / GR.CACHE_NAME).read_text())["key"] != key1


DIGITS = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"]


def _shifted(doc):
    """Lay-style: a Times-Roman subset with standard names whose ToUnicode is shifted (into private use: MuPDF
    ignores control-code targets)."""
    p = Page(doc)
    p.simple("F2", "AAAAAC+Times-Roman", DIGITS, "tt", tu={c + 1: chr(0xE013 + c) for c in range(10)})
    els = []
    for i in range(20):
        y = 80 + 18 * i
        digits = [(i + k) % 10 for k in range(6)]
        runs: list[tuple[str, Any]] = [("F0", f"value {i} is")]
        for k, d in enumerate(digits):
            runs += [("F0", f" w{k} "), ("F2", [d + 1])]
        box = p.line(y, runs + [("F0", f" {PROSE.format(i)[:30]}")])
        text = "".join(f" w{k} {d}" for k, d in enumerate(digits))
        els.append({"category": "text", "bbox": box, "content": f"value {i} is{text} {PROSE.format(i)[:30]}"})
    p.finish()
    return els


def test_shifted_tounicode_standard_names_learned_by_a_and_b(tmp_path):
    src, entry, els = _book(tmp_path, _shifted)
    _assemble(tmp_path, src, els)
    _, _, cache = _out(tmp_path, entry)
    xr = _xref(src / "b.pdf", "AAAAAC+Times-Roman")
    table = _table(cache)
    assert {k[2]: r[1] for k, r in table.items()} == {d + 1: str(d) for d in range(10)}
    assert {r[2] for r in table.values()} == {"AB"} and all(k[1] == xr for k in table)
    font = cache["fonts"]["Times-Roman"]
    assert font["names"] == "standard" and font["shared"] == 10 and font["agree"] == 10


PRIVATE = ["AE", "florin", "plus", "equal", "multiply", "divide"]
PRIVATE_TRUE = ["Ω", "|", "+", "=", "×", "÷"]


def _private(doc):
    """Optr2k-style: private names (AE draws an Omega, florin a bar) with a ToUnicode made from those names."""
    p = Page(doc)
    p.simple("F2", "AAAAAD+Optr2k", PRIVATE, "tt",
             tu={k + 1: v for k, v in enumerate(["Æ", "ƒ", "+", "=", "×", "÷"])})
    els = []
    for i in range(32):
        y = 40 + 24 * i if i < 32 else 0
        body = PROSE.format(i)
        box = p.line(y, [("F0", body[:44] + " "), ("F2", [1 + (i % 6), 1 + ((i + 3) % 6)]), ("F0", " " + body[44:])],
                     size=8)
        els.append({"category": "text", "bbox": box,
                    "content": f"{body[:44]} {PRIVATE_TRUE[i % 6]}{PRIVATE_TRUE[(i + 3) % 6]} {body[44:]}"})
    p.finish()
    return els


def test_private_names_a_wins_over_b(tmp_path):
    src, entry, els = _book(tmp_path, _private)
    _assemble(tmp_path, src, els)
    _, _, cache = _out(tmp_path, entry)
    font = cache["fonts"]["Optr2k"]
    assert font["health"] == "substitutions" and font["names"] == "private"
    table = _table(cache)
    xr = _xref(src / "b.pdf", "AAAAAD+Optr2k")
    assert table[("x", xr, 1)][1] == "Ω" and table[("x", xr, 2)][1] == "|"
    assert table[("x", xr, 1)][2] == "A" and table[("x", xr, 1)][5] == "AE"
    assert len(table) == 2  # the agreeing glyphs are identities


SYM = ["plus", "equal", "multiply", "divide", "plusminus", "minus", "slash", "bar", "equivalence", "approxequal",
       "element", "infinity", "periodcentered", "H11001"]
SYM_TRUE = ["+", "=", "×", "÷", "±", "−", "/", "|", "≡", "≈", "∈", "∞", "·", "∗"]


def _cmsy(doc):
    """CMSY-style: standard names; the ToUnicode lacks periodcentered (and a private glyph); the OCR reads the
    centred dot as a period (its \\cdots bias)."""
    p = Page(doc)
    tu = {k + 1: SYM_TRUE[k] for k in range(12)}
    tu.update({13: "\ue0b7", 14: "\ue001"})  # unmapped: private use
    p.simple("F2", "AAAAAE+CMSY10", SYM, "cff", tu=tu)
    els = []
    for i in range(14):
        y = 80 + 18 * i
        runs: list[tuple[str, Any]] = [("F0", f"r{i} ")]
        ocr = []
        for k in range(len(SYM)):
            runs += [("F2", [k + 1]), ("F0", f" q{k} ")]
            ocr.append(("." if SYM[k] == "periodcentered" else SYM_TRUE[k]) + f" q{k}")
        box = p.line(y, runs, size=8)
        els.append({"category": "text", "bbox": box, "content": f"r{i} " + " ".join(ocr)})
    p.finish()
    return els


def test_standard_names_b_wins_over_an_ocr_bias(tmp_path):
    src, entry, els = _book(tmp_path, _cmsy)
    _assemble(tmp_path, src, els)
    _, _, cache = _out(tmp_path, entry)
    font = cache["fonts"]["CMSY10"]
    assert font["names"] == "standard" and font["shared"] == 13 and font["agree"] == 12
    table = _table(cache)
    xr = _xref(src / "b.pdf", "AAAAAE+CMSY10")
    dot = table[("x", xr, SYM.index("periodcentered") + 1)]
    assert dot[1] == "·" and dot[2] == "B>A"  # A voted "." (OCR bias); B's standard name wins
    star = table[("x", xr, SYM.index("H11001") + 1)]
    assert star[1] == "*" and star[2] == "A"  # no name: A (a folded OCR target)


def _type3(doc):
    p = Page(doc)
    p.type3("F2", ["a", "b", "c", "d", "e", "f"])  # AGL names: MuPDF maps them, the layer is sane
    p.type3("F3", ["a0", "a1", "a2", "a3"], shapes=[6, 7, 8, 9])  # per-font ids: the layer gets char codes
    els = []
    for i in range(14):
        y = 80 + 18 * i
        runs: list[tuple[str, Any]] = [("F0", f"k{i} "), ("F2", [0, 1, 2, 3, 4, 5])]
        for k in range(4):
            runs += [("F0", f" m{k}{i} "), ("F3", [k])]
        box = p.line(y, runs + [("F0", f" {PROSE.format(i)[:30]}")])
        text = "".join(f" m{k}{i} {'WXYZ'[k]}" for k in range(4))
        els.append({"category": "text", "bbox": box, "content": f"k{i} abcdef{text} {PROSE.format(i)[:30]}"})
    p.finish()
    return els


def test_type3_agl_names_and_private_ids(tmp_path):
    src, entry, els = _book(tmp_path, _type3)
    _assemble(tmp_path, src, els)
    _, _, cache = _out(tmp_path, entry)
    t3 = {k: v for k, v in cache["fonts"].items() if v["health"] == "type3"}
    assert len(t3) == 2
    agl = [v for v in t3.values() if v["names"] == "standard"]
    ids = [v for v in t3.values() if v["names"] != "standard"]
    assert len(agl) == 1 and agl[0]["covered_occ"] == agl[0]["occ"] and not agl[0]["mapped"]
    assert ids[0]["covered_occ"] == ids[0]["occ"] and ids[0]["mapped"]
    assert sorted(r[1] for r in cache["map"]) == ["W", "X", "Y", "Z"]
    assert cache["summary"]["t3_name_pooling"] is False


def _two_times(doc):
    """Two subsets of one face on one page (same rawdict name), each with its own shifted map."""
    p = Page(doc)
    p.simple("F2", "AAAAAF+Times-Roman", DIGITS, "tt", tu={c + 1: chr(0xE001 + c) for c in range(10)})
    p.simple("F3", "AAAAAG+Times-Roman", DIGITS, "tt", tu={c + 1: chr(0xE00B + c) for c in range(10)})
    els = []
    for i in range(20):
        y = 80 + 18 * i
        runs: list[tuple[str, Any]] = [("F0", f"pair {i}")]
        text = ""
        for k in range(6):
            d1, d2 = (i + k) % 10, (i + 5 + k) % 10
            runs += [("F0", f" u{k} "), ("F2", [d1 + 1]), ("F0", f" v{k} "), ("F3", [d2 + 1])]
            text += f" u{k} {d1} v{k} {d2}"
        box = p.line(y, runs + [("F0", f" {PROSE.format(i)[:20]}")], size=7)
        els.append({"category": "text", "bbox": box, "content": f"pair {i}{text} {PROSE.format(i)[:20]}"})
    p.finish()
    return els


def test_two_same_name_fonts_on_one_page_keep_their_own_maps(tmp_path):
    src, entry, els = _book(tmp_path, _two_times)
    with pymupdf.open(src / "b.pdf") as doc:
        page = doc[0]
        from ocr_serving.rescan.coderestore import page_rawdict

        data = page_rawdict(page)
        keys, _ = GR.page_keys(page, data)
        assert len(keys) == len(LF.layer_glyphs(page, data, LF.font_types(page))[0])
        assert {k[0] for k in keys if k[0] != "x"} == {"n"}  # ambiguous name: (font, gid, char) keys
    _assemble(tmp_path, src, els)
    _, _, cache = _out(tmp_path, entry)
    table = _table(cache)
    first = {k[3]: r[1] for k, r in table.items() if k[0] == "n" and ord(k[3]) < 0xE00B}
    second = {k[3]: r[1] for k, r in table.items() if k[0] == "n" and ord(k[3]) >= 0xE00B}
    assert first == {chr(0xE001 + d): str(d) for d in range(10)}
    assert second == {chr(0xE00B + d): str(d) for d in range(10)}


GBK_NAMES = ["cjkB0A1", "cjkB0A2", "cjkB0A3", "cjkB0A4", "cjkB0A5"]  # 啊 阿 埃 挨 哎


def _founder(doc):
    p = Page(doc)
    p.simple("F2", "AAAAAH+fzShuSong", GBK_NAMES, "tt")
    els = []
    for i in range(12):
        y = 80 + 18 * i
        box = p.line(y, [("F0", f"n{i} "), ("F2", [1, 2, 3, 4]), ("F0", f" {PROSE.format(i)[:30]}")])
        # the OCR consistently reads the fourth glyph as another character: the decoder wins
        els.append({"category": "text", "bbox": box, "content": f"n{i} 啊阿埃唉 {PROSE.format(i)[:30]}"})
    box = p.line(400, [("F0", "once "), ("F2", [5])])  # one occurrence: no votes, decoded all the same
    els.append({"category": "text", "bbox": box, "content": "once 哎"})
    p.finish()
    return els


def test_founder_gbk_names_are_decoded_and_win(tmp_path):
    src, entry, els = _book(tmp_path, _founder)
    _assemble(tmp_path, src, els)
    _, _, cache = _out(tmp_path, entry)
    xr = _xref(src / "b.pdf", "AAAAAH+fzShuSong")
    table = _table(cache)
    assert {k[2]: r[1] for k, r in table.items()} == {1: "啊", 2: "阿", 3: "埃", 4: "挨", 5: "哎"}
    assert {r[2] for r in table.values()} == {"gbk"} and all(k[1] == xr for k in table)


def test_remap_learning_takes_the_lock_only_for_pymupdf(tmp_path, monkeypatch):
    seen = []
    real_keys, real_learn = GR.page_keys, GR.Collector.learn

    def keys(page, data):
        seen.append(("keys", runner._MUPDF.locked()))
        return real_keys(page, data)

    def learn(self, *a, **k):
        seen.append(("learn", runner._MUPDF.locked()))
        return real_learn(self, *a, **k)

    monkeypatch.setattr(GR, "page_keys", keys)
    monkeypatch.setattr(GR.Collector, "learn", learn)
    src, entry, els = _book(tmp_path, _unmapped_fonts)
    _assemble(tmp_path, src, els)
    assert ("keys", True) in seen and ("learn", False) in seen and ("keys", False) not in seen


def test_healthy_book_never_reads_texttrace(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(GR, "page_keys", lambda *a: calls.append(1) or ([], bytearray()))

    def build(doc):
        p = Page(doc)
        els = []
        for i in range(10):
            box = p.line(80 + 18 * i, [("F0", PROSE.format(i))])
            els.append({"category": "text", "bbox": box, "content": PROSE.format(i)})
        p.finish()
        return els

    src, entry, els = _book(tmp_path, build)
    _assemble(tmp_path, src, els)
    _, done, cache = _out(tmp_path, entry)
    assert not calls and cache["map"] == [] and done["report"]["glyph_remap"]["unhealthy_fonts"] == 0


def test_rules_version_and_fingerprint_cover_glyphremap():
    assert runner.RULES_VERSION == "13e4-r1" and "glyphremap" in runner._FINGERPRINT_MODULES


# ----------------------------------------------------------------------------------------------- units


def test_names_to_unicode():
    assert GR.name_to_unicode("periodcentered") == ("·", "tex")
    assert GR.name_to_unicode("alpha") == ("α", "agl")
    assert GR.name_to_unicode("parenleftbigg") == ("(", "size")
    assert GR.name_to_unicode("summationdisplay") == ("∑", "size")
    for piece in ("parenlefttp", "bracelefttp", "parenrightbt"):
        assert GR.name_to_unicode(piece)[1] == "piece", piece
    assert GR.name_to_unicode("parenleftbt") == ("(", "piece")  # its base delimiter: structure view only
    assert GR.name_to_unicode("braceex") == (None, "piece")
    assert GR.name_to_unicode("nobreakspace") == (" ", "space")
    assert GR.name_to_unicode("copyrightserif") == ("©", "agl") and GR.name_to_unicode("radicalex")[1] == "piece"
    assert GR.name_to_unicode("H11001") == (None, None) and GR.name_to_unicode("a0") == (None, None)
    assert GR.name_to_unicode("cjkCBD1") == ("搜", "gbk")
    assert GR.gbk_decode("cjkC4EA") == "年" and GR.gbk_decode("cjk0041") is None and GR.gbk_decode("cjkFFFF") is None


def test_multi_character_targets():
    units = LF.tokenize(r"$a \cdots b$ fi 表示")[0]
    a = "".join(u.base for u in units)
    tok = GR._tokens(units)
    i = a.index("...")
    assert GR._target_ok("...", tok, i, i + 3)  # one LaTeX token
    assert not GR._target_ok("..", tok, i, i + 2)  # part of a token
    j = a.index("fi")
    assert GR._target_ok("fi", tok, j, j + 2)  # f-ligature
    k = a.index("表示")
    assert not GR._target_ok("表示", tok, k, k + 2)  # never CJK
    assert GR._view_char("fi") == "ﬁ" and GR._view_char("...") == "⋯" and GR._view_char("ab") is None


def test_type3_name_pooling_is_chosen_per_book():
    consistent = {10 + f: ({c: "BCDEFGHI"[c] + "Q" for c in range(8)}, {c: f"h{c}" for c in range(8)})
                  for f in range(3)}
    assert GR._t3_name_pooling(consistent)
    coded = {10 + f: ({c: f"g{c:X}" for c in range(8)}, {c: f"h{c}" for c in range(8)}) for f in range(3)}
    assert not GR._t3_name_pooling(coded)  # names that only spell the code (Sklar-style)
    assert GR._code_derived(26, "g1A") and GR._code_derived(7, "a7") and not GR._code_derived(3, "B9")
    per_font = {10 + f: ({c: f"a{(c + f) % 8}" for c in range(8)}, {c: f"h{c}" for c in range(8)})
                for f in range(3)}
    assert not GR._t3_name_pooling(per_font)
    assert not GR._t3_name_pooling({1: ({0: "a"}, {0: "h"})})


def test_view_leaves_the_layer_glyphs_untouched():
    g = LF.Glyph("\x01", "\x01", (0, 0, 1, 1), "F", frozenset(), False, 1, False, "F", 1.0, 10.0)
    h = LF.Glyph("a", "a", (2, 0, 3, 1), "F", frozenset(), False, 1, False, "F", 1.0, 10.0)
    rm = GR.BookRemap({("x", 5, 1): "+", ("x", 5, 2): "a"}, {"F": {"mapped": True}}, {})
    view, n = rm.view([g, h], [("x", 5, 1), ("x", 5, 2)])
    assert n == 1 and view[0].c == "+" and view[0].base == "+" and view[1] is h and g.c == "\x01"
    with pytest.raises(ValueError):
        rm.view([g, h], [("x", 5, 1)])


def test_type1_charstrings_order_swaps_notdef_to_zero():
    body = b"dup /Private 8 dict dup begin /RD{string currentfile exch readstring pop}executeonly def end " \
           b"2 index /CharStrings 3 dict dup begin\n/alpha 3 RD xyz ND\n/.notdef 2 RD ab ND\n/H11001 1 RD q ND\nend"
    enc, _ = encrypt(b"\x00\x00\x00\x00" + body, 55665)
    pfa = b"%!PS-AdobeFont-1.0: Synth\ncurrentfile eexec\n" + enc.hex().encode() + b"\ncleartomark\n"
    assert GR._t1_charstring_names(pfa) == [".notdef", "alpha", "H11001"]
    seg = b"%!PS-AdobeFont-1.0: Synth\ncurrentfile eexec\n"
    pfb = b"\x80\x01" + len(seg).to_bytes(4, "little") + seg + b"\x80\x02" + len(enc).to_bytes(4, "little") + enc
    assert GR._t1_charstring_names(pfb) == [".notdef", "alpha", "H11001"]
    assert GR.parse_program("pfa", pfa)["names"] == {0: ".notdef", 1: "alpha", 2: "H11001"}


def test_program_parsers_on_synthetic_fonts():
    tt = GR.parse_program("ttf", tt_program(["H11001", "alpha"]))
    assert tt["names"] == {0: ".notdef", 1: "H11001", 2: "alpha"}
    cff = GR.parse_program("cff", cff_program(["H11001", "alpha"]))
    assert cff["names"] == {0: ".notdef", 1: "H11001", 2: "alpha"}
    assert GR.parse_program("n/a", None)["kind"] == "not_embedded"


def test_structfix_gate_reads_the_same_remapped_view(tmp_path):
    from ocr_serving.rescan import structfix

    src, entry, els = _book(tmp_path, _unmapped_fonts)
    _assemble(tmp_path, src, els)
    pages, _, _ = _out(tmp_path, entry)
    base = tmp_path / "work" / entry["sha256"][:16]
    remap = GR.load(base, rules=runner.RULES_VERSION)
    assert remap is not None and GR.load(base, rules="other") is None
    with pymupdf.open(src / "b.pdf") as doc:
        plain = structfix.PageContext(doc[0], pages[0])
        mapped = structfix.PageContext(doc[0], pages[0], remap)
    n = len(pages[0]["elements"]) - 1
    chars = lambda ctx: "".join(sorted(ctx.gs[i].c for i in ctx.per[n]))  # noqa: E731
    assert "+" not in chars(plain) and {"+", "=", "×"} <= set(chars(mapped))


def test_structfix_context_falls_back_when_the_keys_do_not_join(tmp_path, monkeypatch):
    from ocr_serving.rescan import structfix

    src, entry, els = _book(tmp_path, _unmapped_fonts)
    _assemble(tmp_path, src, els)
    pages, _, _ = _out(tmp_path, entry)
    remap = GR.load(tmp_path / "work" / entry["sha256"][:16], rules=runner.RULES_VERSION)
    monkeypatch.setattr(GR, "page_keys", lambda page, data: ([("x", 1, 1)], bytearray(1)))  # length mismatch
    with pymupdf.open(src / "b.pdf") as doc:
        ctx = structfix.PageContext(doc[0], pages[0], remap)
        plain = structfix.PageContext(doc[0], pages[0])
    assert ctx.remap_error.startswith("ValueError") and [g.c for g in ctx.gs] == [g.c for g in plain.gs]
    n = len(pages[0]["elements"]) - 1
    item = {"element": n, "category": "display_formula"}
    v = ctx.verdict(item, {"latex": "x + y = z \\times w", "kind": "formula", "compile": {"ok": True}})
    assert v["remap"] == remap.key and v["remap_error"].startswith("ValueError")


def _gbk_misread(doc):
    """Every decoded glyph is read as another character by the OCR (consistently): the decoder is in doubt."""
    p = Page(doc)
    p.simple("F2", "AAAAAI+fzShuSong", GBK_NAMES, "tt")
    els = []
    for i in range(12):
        box = p.line(80 + 18 * i, [("F0", f"n{i} "), ("F2", [1]), ("F0", " pa "), ("F2", [2]), ("F0", " pb "),
                                   ("F2", [3]), ("F0", " pc "), ("F2", [4]), ("F0", " pd "), ("F2", [5]),
                                   ("F0", f" {PROSE.format(i)[:30]}")])
        els.append({"category": "text", "bbox": box,
                    "content": f"n{i} 一 pa 二 pb 三 pc 四 pd 五 {PROSE.format(i)[:30]}"})
    p.finish()
    return els


def test_gbk_decoder_loses_when_a_disagrees_on_five_or_more_glyphs(tmp_path):
    src, entry, els = _book(tmp_path, _gbk_misread)
    _assemble(tmp_path, src, els)
    _, _, cache = _out(tmp_path, entry)
    font = cache["fonts"]["fzShuSong"]
    assert font["gbk_shared"] == 5 and font["gbk_agree"] == 0 and font["gbk_doubt"]
    assert sorted(r[1] for r in cache["map"]) == sorted("一二三四五") and {r[2] for r in cache["map"]} == {"A"}


def _t3_dice(doc):
    """Two Type3 text fonts share names and bitmaps (name pooling is chosen); a third Type3 font reuses the names
    for other bitmaps and never appears in the OCR text (a dice font): it must not take the pooled names."""
    p = Page(doc)
    names = ["Qa", "Qb", "Qc", "Qd", "Qe", "Qf"]
    p.type3("F2", names, shapes=[0, 1, 2, 3, 4, 5])
    p.type3("F3", names, shapes=[0, 1, 2, 3, 4, 5])
    p.type3("F4", names, shapes=[6, 7, 8, 9, 10, 11])
    els = []
    for i in range(14):
        res = "F2" if i % 2 else "F3"
        runs: list[tuple[str, Any]] = [("F0", f"k{i}")]
        for k in range(6):
            runs += [("F0", f" m{k}{i} "), (res, [k])]
        box = p.line(80 + 18 * i, runs + [("F0", f" {PROSE.format(i)[:20]}")])
        text = "".join(f" m{k}{i} {'UVWXYZ'[k]}" for k in range(6))
        els.append({"category": "text", "bbox": box, "content": f"k{i}{text} {PROSE.format(i)[:20]}"})
    p.line(600, [("F4", [0, 1, 2, 3, 4, 5])])  # outside every OCR element
    p.finish()
    return els


def test_type3_font_without_own_votes_does_not_take_pooled_names(tmp_path):
    src, entry, els = _book(tmp_path, _t3_dice)
    _assemble(tmp_path, src, els)
    _, _, cache = _out(tmp_path, entry)
    assert cache["summary"]["t3_name_pooling"] is True
    with pymupdf.open(src / "b.pdf") as doc:
        t3 = sorted(f[0] for f in doc[0].get_fonts(full=True) if f[2] == "Type3")
    dice = t3[-1]
    assert {r[1] for r in cache["map"] if r[0][1] != dice} == set("UVWXYZ")
    assert not [r for r in cache["map"] if r[0][1] == dice]


def test_learning_failure_leaves_no_cache_and_runs_agree(tmp_path, monkeypatch):
    src, entry, els = _book(tmp_path, _unmapped_fonts)
    base = tmp_path / "work" / entry["sha256"][:16]
    _assemble(tmp_path, src, els)
    assert (base / GR.CACHE_NAME).is_file()
    real = GR.Collector.learn

    def half(self, *a, **k):
        real(self, *a, **k)  # learning runs, then fails partway
        raise RuntimeError("boom")

    monkeypatch.setattr(GR.Collector, "learn", half)
    data = json.loads((base / GR.CACHE_NAME).read_text())
    data["key"] = "stale"
    (base / GR.CACHE_NAME).write_text(json.dumps(data))
    (base / "done.json").unlink()
    _assemble(tmp_path, src, els)
    first = (base / "ocr_pages.json").read_bytes()
    assert not (base / GR.CACHE_NAME).exists()  # the stale cache is removed, never left looking valid
    (base / "done.json").unlink()
    _assemble(tmp_path, src, els)
    assert (base / "ocr_pages.json").read_bytes() == first
    _, done, _ = _out(tmp_path, entry)
    assert done["report"]["glyph_remap"]["error"].startswith("RuntimeError")
