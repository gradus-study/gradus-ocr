"""Character-level correction of OCR elements from a born-digital text layer (MIT-licensed project file).

Only a ``born_digital`` text layer is ground truth; this step runs at assembly time, after code
restore, on OCR elements of born-digital pages only. Per book it works in two passes:

1. ``BookFix.extract`` takes the page's layer glyphs from the one ``rawdict`` extraction shared with ``coderestore``
   (the only PyMuPDF work, done under the caller's lock); ``BookFix.analyze`` aligns every eligible OCR element with
   the glyphs inside its box and records candidate edits plus the book's font health (pure Python).
2. ``BookFix.finish`` decides the edits with the book-level health, applies them right to left, validates LaTeX
   and Markdown and records everything (pure Python).

Edits (recorded in ``layerfix`` with the original text in ``content_ocr``):

* ``t1_math_style``  an inline-math letter set in a bold / calligraphic / blackboard math face gets
  ``\\mathbf`` / ``\\boldsymbol`` / ``\\mathcal`` / ``\\mathbb`` (never when the OCR already styled it, never in
  titles or on a line whose prose is bold too);
* ``t2_variable``    a single prose letter set in a math-italic face, or in an italic text face whose nearest
  letters are upright, becomes ``$x$`` (``x = a`` runs become one ``$x = a$``); labels, initials and
  abbreviations (``i.e.``, ``b.``, ``E. coli``) and superscript letters are left alone;
* ``t3_char``        Latin / digit / Greek substitutions in prose or of one inline-math token;
* ``t4_cjk``         CJK substitutions;
* ``emphasis``       prose bold / italic / monospace runs of the layer become ``**..**`` / ``*..*`` / backtick
  spans: healthy fonts only, never in math, never across a line, not where the OCR styled the text, not a
  whole-element face, not on book-index pages.

Gates. Character edits need a sane layer glyph, a healthy font (keyed by the full name with its subset tag: not
Type3, enough glyphs of the face, few substitutions, almost no unmapped glyphs), a healthy glyph (it rarely
disagrees with the OCR), the same character class on both sides and two aligned units of context on both sides.
t1 / t2 need a sane glyph whose font is neither Type3 nor emitting unmapped glyphs. A case-only change is a flag in
prose (small capitals, all-caps styling) but an edit inside math, where the case is the meaning (``n_j`` vs
``n_J``). Elements below 0.95 similarity are never touched, so short elements (titles, captions, list items) with
one misread character are rarely fixed: an accepted limitation. Everything else (italic runs, case-only prose,
cross-class, omissions/insertions) is only counted in ``layerfix_flags``. Display formulas, tables, algorithms and
code are never touched.
"""

from __future__ import annotations

import bisect
import re
import unicodedata
from collections import Counter
from difflib import SequenceMatcher
from typing import Any

import pymupdf

# ----------------------------------------------------------------------------- policy

#: Unmarked prose bold / italic / inline-code runs of the layer become Markdown
#: (``**..**``, ``*..*``, backtick spans). Off: the runs are only counted and kept as ``layerfix_emphasis`` spans.
EMPHASIS_TO_MARKDOWN = True
#: a run covering at least this share of the element's prose letters and digits is the element's own style
#: (a bold run-in heading line, an all-italic theorem): not marked up.
EMPHASIS_MAX_COVER = 0.90
EMPHASIS_MAX_ITALIC = 200  # characters; longer italic runs are left alone
#: The OCR's corrected form wins over a misprint: a character edit that would restore what reads as
#: a typo of the book itself (the layer form is found nowhere else in the book) is skipped and flagged
#: ``book_typo_kept_ocr``. "apply" would apply it.
BOOK_TYPO_POLICY = "skip"

ELEMENT_SIMILARITY = 0.95
CONTEXT = 2  # equal units on both sides of a character edit
LOCAL_WINDOW = 8  # OCR units on each side of a character edit: at most one other difference inside
MAX_EDIT_UNITS = 3
FONT_MIN_GLYPHS = 50
FONT_MAX_SUBSTITUTION = 0.05
FONT_MAX_INSANE_SHARE = 0.002
GLYPH_MAX_DISAGREE = 0.20
GLYPH_MIN_EVIDENCE = 3  # below this many alignments a glyph is judged by its font alone
MAX_ALIGN_PRODUCT = 1_000_000  # bounds one difflib call (len(a) * len(b))
MAX_ALIGN_BUDGET = 2_000_000  # bounds the sum over the calls of one element
MAX_RECORDED = 50
MAX_SPANS = 200
BOX_PAD = 4.0

ELIGIBLE = frozenset({"text", "paragraph_title", "doc_title", "figure_title", "table_title", "chart_title",
                      "footnote", "vision_footnote", "aside_text", "list", "reference_content", "abstract",
                      "content", "caption"})
TITLES = frozenset({"paragraph_title", "doc_title", "figure_title", "table_title", "chart_title"})
#: OCR confusions that may bypass the glyph-health check (font health still required).
CONFUSIONS = frozenset({frozenset({"l", "1"}), frozenset({"I", "l"}), frozenset({"O", "0"}),
                        frozenset({"rn", "m"}), frozenset({"cl", "d"})})

# ----------------------------------------------------------------------------- fonts

_SUBSET = re.compile(r"^[A-Z]{6}\+")
#: bold faces; the blackboard faces "bbold" / "Blackboard" are not bold.
_BOLD = re.compile(r"(?<![Bb])Bold|Black(?!board)|Heavy|Semibold|Demi|(?:^|[-,_])Bd\b|CMBX|CMB\d|CMMIB|CMBSY|BX\d|"
                   r"MIB\b", re.I)
_ITALIC = re.compile(r"Italic|Oblique|(?:^|[-,_])It\b|-Ital|CMTI|CMSL|Slanted|MI\d", re.I)
_MONO = re.compile(r"Courier|Consolas|Menlo|Lucida\s*Console|Source\s*Code|Inconsolata|Typewriter|CMTT|LMMono|"
                   r"Cousine|Monaco|LetterGothic|Mono(?!type)|SFTT", re.I)
_MATH_ITALIC = re.compile(r"CMMI|MTMI|LMMathItalic|txmi|pxmi|NewTXMI|rtxmi|zxxmi|Math-?Italic|MathematicalPi|"
                          r"MathJax_Math|STIXMath|Cambria-?Math|XITSMath|LatinModernMath|AsanaMath|STIXTwoMath|"
                          r"TeXGyre\w*Math|MinionMath|LucidaBright-?Math|LucidaNewMath-?(?:Alt)?(?:Demi)?Ital", re.I)
_MATH_SYM = re.compile(r"CMSY|CMEX|CMBSY|MSAM|MSBM|MTSY|MTEX|Symbol|Wingdings|Dingbats|txsy|pxsy|txex|"
                       r"Universal|MathematicalPi|LMMathSymbols|LMMathExtension|STIXSize|MT-?Extra|Mathematica|"
                       r"stmary|wasy|esint|Math", re.I)
_BB = re.compile(r"MSBM|BBold|bbm|Blackboard|DoubleStruck|dsrom|BBM\d", re.I)
_CAL = re.compile(r"EUSM|EUSB|RSFS|Script|Calligra|CMSY|CMBSY", re.I)
_FRAK = re.compile(r"EUFM|EUFB|Fraktur|yfrak", re.I)
_SMALLCAPS = re.compile(r"SC\b|SC\d|Smallcaps|SmCap|Caps|CMCSC", re.I)
#: a bold face that is a math (or math-italic) face: case-sensitive, no bare "MI" (Minion, MicrosoftYaHei).
_MATH_BOLD_EVIDENCE = re.compile(r"MIB\b|CMMIB|CMBX|BX\d|BoldItal|BoldIt\b|SemiboldIt|-BI\b|Math")
_LETTERLIKE_NOT_STYLE = frozenset("\u210f\u2113\u2118\u210e")  # hbar, ell, weierstrass p, planck h


def strip_font(name: str) -> str:
    return _SUBSET.sub("", name or "")


def font_roles(font: str, flags: int) -> frozenset[str]:
    roles = set()
    if flags & 16 or _BOLD.search(font):
        roles.add("bold")
    if flags & 2 or _ITALIC.search(font):
        roles.add("italic")
    if flags & 8 or _MONO.search(font):
        roles.add("mono")
    if _MATH_ITALIC.search(font):
        roles.add("math_italic")
    if _MATH_SYM.search(font):
        roles.add("math_sym")
    if _BB.search(font):
        roles.add("bb")
    if _CAL.search(font):
        roles.add("cal")
    if _FRAK.search(font):
        roles.add("frak")
    return frozenset(roles)


def codepoint_style(c: str) -> str | None:
    """Style carried by a Mathematical Alphanumeric / letterlike code point."""
    o = ord(c)
    if not (0x1D400 <= o <= 0x1D7FF or 0x2100 <= o <= 0x214F) or c in _LETTERLIKE_NOT_STYLE:
        return None
    try:
        name = unicodedata.name(c)
    except ValueError:
        return None
    if "DOUBLE-STRUCK" in name:
        return "bb"
    if "SCRIPT" in name:
        return "cal"
    if "FRAKTUR" in name or "BLACK-LETTER" in name:
        return "frak"
    if "BOLD" in name:
        return "math_bold"
    if "ITALIC" in name:
        return "math_italic"
    return None


# ----------------------------------------------------------------------------- folding

_FOLD = {
    "\u2212": "-", "\u2013": "-", "\u2014": "-", "\u2010": "-", "\u2011": "-", "\u2012": "-", "\u2015": "-",
    "\u00ad": "", "\u2018": "'", "\u2019": "'", "\u201a": "'", "\u2032": "'", "\u00b4": "'", "`": "'",
    "\u201c": '"', "\u201d": '"', "\u201e": '"', "\u2033": "''", "\u2217": "*", "\u22c5": "\u00b7",
    "\u2219": "\u00b7", "\u03f5": "\u03b5", "\u03d5": "\u03c6", "\u03d1": "\u03b8", "\u03d6": "\u03c0",
    "\u03f1": "\u03c1", "\u223c": "~", "\u2223": "|", "\u2236": ":", "\u2215": "/", "\u2044": "/",
    "\u2026": "...", "\u22ef": "...", "\u22ee": "", "\u2027": "\u00b7", "\u30fb": "\u00b7", "\uff65": "\u00b7",
    "\u200b": "", "\ufeff": "", "\u2a7d": "\u2264", "\u2a7e": "\u2265", "\u2266": "\u2264", "\u2267": "\u2265",
    "\u25e6": "", "\u25cb": "\u00b0", "\u2022": "", "\u25cf": "", "\u25aa": "", "\u25a0": "", "\u3002": ".",
    "\u2225": "\u2016", "\u2329": "\u27e8", "\u232a": "\u27e9", "\u3008": "\u27e8", "\u3009": "\u27e9",
    "\u2a2f": "\u00d7", "\u2206": "\u0394", "\u237a": "\u03b1", "\u2218": "\u00b0",
}
#: standalone accents (TeX fonts often set the accent as its own glyph): dropped
_SPACING_ACCENTS = frozenset("\u00b4\u02c6\u02dc\u00a8\u02d9\u00af\u02d8\u02c7\u02da\u00b8\u02db\u02dd")
_FOLD_CACHE: dict[str, str] = {}


def fold(c: str) -> str:
    """Comparison form of one character (may be '' or several characters); accents are dropped."""
    out = _FOLD_CACHE.get(c)
    if out is not None:
        return out
    if c in _SPACING_ACCENTS:
        out = ""
    else:
        parts = []
        for ch in unicodedata.normalize("NFKC", c):
            ch = _FOLD.get(ch, ch)
            for d in unicodedata.normalize("NFD", ch):
                if not unicodedata.combining(d) and not d.isspace():
                    parts.append(d)
        out = "".join(parts)
    if len(_FOLD_CACHE) < 100_000:
        _FOLD_CACHE[c] = out
    return out


_CJK = re.compile(r"[\u3400-\u9fff\uf900-\ufaff\u2e80-\u2fdf]")
_CJK_BASIC = re.compile(r"^[\u4e00-\u9fff]+$")


def is_insane(c: str) -> bool:
    """A glyph that no ToUnicode map produced: control, private use, replacement character."""
    o = ord(c)
    return o < 32 or 0x7F <= o < 0xA0 or 0xE000 <= o <= 0xF8FF or o >= 0xF0000 or c == "\ufffd"


def sane_replacement(text: str, cjk_context: bool) -> bool:
    """The layer text may replace OCR text: plausible, NFKC-stable code points of the context's script."""
    if not text:
        return False
    for ch in text:
        o = ord(ch)
        if is_insane(ch) or unicodedata.normalize("NFKC", ch) != ch:
            return False
        if cjk_context and not ch.isascii():
            if not _CJK_BASIC.match(ch) and not 0x370 <= o <= 0x3FF:
                return False
        elif not (ch.isascii() or 0xC0 <= o <= 0x24F or 0x370 <= o <= 0x3FF or 0x2190 <= o <= 0x22FF
                  or o in (0xB1, 0xD7, 0xF7, 0xB0)):
            return False
    return True


# ----------------------------------------------------------------------------- layer glyphs


class Glyph:
    """One layer glyph. ``font`` is the face without its subset tag (roles, records, minimum evidence); ``fid`` is
    the full name with the tag: subsets of one face may carry different ToUnicode maps, so health is keyed by it."""

    __slots__ = ("c", "base", "box", "font", "fid", "roles", "sup", "line", "type3", "eol", "cx", "cy", "oy", "size")

    def __init__(self, c, base, box, font, roles, sup, line, type3, fid=None, oy=None, size=None):
        self.c, self.base, self.box, self.font, self.roles = c, base, box, font, roles
        self.fid = fid or font
        # optional (used by structcheck): baseline y and font size, both in norm1000-y units of the displayed frame
        self.oy, self.size = oy, size
        self.sup, self.line, self.type3, self.eol = sup, line, type3, False
        self.cx, self.cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2


def font_types(page: pymupdf.Page) -> dict[str, str]:
    return {strip_font(f[3]): f[2] for f in page.get_fonts(full=True)}


def layer_glyphs(page: pymupdf.Page, data: dict[str, Any], types: dict[str, str]) -> tuple[list[Glyph], list[str]]:
    """Non-space glyphs of the horizontal lines (norm1000 boxes in the displayed frame) and the line texts."""
    m = page.rotation_matrix
    ma, mb, mc, md, me, mf = m.a, m.b, m.c, m.d, m.e, m.f
    identity = (ma, mb, mc, md, me, mf) == (1.0, 0.0, 0.0, 1.0, 0.0, 0.0)
    rect = page.rect
    rx, ry = rect.x0, rect.y0
    sx, sy = 1000.0 / max(rect.width, 1e-6), 1000.0 / max(rect.height, 1e-6)
    out: list[Glyph] = []
    texts: list[str] = []
    roles_cache: dict[tuple[str, int], frozenset] = {}
    lineno = 0
    for block in data.get("blocks", []):
        if block.get("type") != 0:
            continue
        for raw in block.get("lines", []):
            dx, dy = raw.get("dir", (1.0, 0.0))
            tx, ty = dx * ma + dy * mc, dx * mb + dy * md
            if tx <= 0 or abs(ty) > 0.05 * tx:
                continue
            lineno += 1
            first = len(out)
            text = []
            for span in raw.get("spans", []):
                fid = span.get("font", "") or ""
                font, flags = strip_font(fid), int(span.get("flags", 0))
                key = (font, flags)
                roles = roles_cache.get(key)
                if roles is None:
                    roles = roles_cache[key] = font_roles(font, flags)
                t3 = types.get(font) == "Type3" or font.startswith("Type3")
                sup = bool(flags & 1)
                size = float(span.get("size", 0.0)) * sy
                for ch in span.get("chars", []):
                    c = ch["c"]
                    text.append(c)
                    if c.isspace():
                        continue
                    x0, y0, x1, y1 = ch["bbox"]
                    if not identity:
                        xa, ya = ma * x0 + mc * y0 + me, mb * x0 + md * y0 + mf
                        xb, yb = ma * x1 + mc * y1 + me, mb * x1 + md * y1 + mf
                        x0, x1, y0, y1 = min(xa, xb), max(xa, xb), min(ya, yb), max(ya, yb)
                    box = ((x0 - rx) * sx, (y0 - ry) * sy, (x1 - rx) * sx, (y1 - ry) * sy)
                    ox, oy = ch.get("origin", (x0, y1))
                    if not identity:
                        oy = mb * ox + md * oy + mf
                    out.append(Glyph(c, fold(c), box, font, roles, sup, lineno, t3, fid, (oy - ry) * sy, size))
            if len(out) > first:
                out[-1].eol = True
            texts.append("".join(text))
    return out, texts


_BAND = 20.0


def assign(glyphs: list[Glyph], boxes: list[list[float]]) -> list[list[int]]:
    """Glyph indices per element: glyph centre inside the (padded) box; the smallest box wins."""
    per: list[list[int]] = [[] for _ in boxes]
    if not boxes:
        return per
    areas = [max(b[2] - b[0], 0) * max(b[3] - b[1], 0) for b in boxes]
    bands: dict[int, list[int]] = {}
    for i, b in enumerate(boxes):
        for k in range(int((b[1] - BOX_PAD) // _BAND), int((b[3] + BOX_PAD) // _BAND) + 1):
            bands.setdefault(k, []).append(i)
    for n, g in enumerate(glyphs):
        best = None
        cx, cy = g.cx, g.cy
        for i in bands.get(int(cy // _BAND), ()):
            b = boxes[i]
            if b[0] - BOX_PAD <= cx <= b[2] + BOX_PAD and b[1] - BOX_PAD <= cy <= b[3] + BOX_PAD:
                if best is None or areas[i] < areas[best]:
                    best = i
        if best is not None:
            per[best].append(n)
    return per


def reading_order(glyphs: list[Glyph], idx: list[int]) -> list[int]:
    """Rows (lines overlapping vertically by half) top to bottom, glyphs left to right inside merged rows."""
    lines: dict[int, list[int]] = {}
    for k in idx:
        lines.setdefault(glyphs[k].line, []).append(k)
    boxes = sorted((min(glyphs[k].box[1] for k in ks), max(glyphs[k].box[3] for k in ks),
                    min(glyphs[k].box[0] for k in ks), ln) for ln, ks in lines.items())
    rows: list[list[tuple]] = []
    for b in boxes:
        if rows:
            r = rows[-1]
            y0, y1 = min(x[0] for x in r), max(x[1] for x in r)
            if min(y1, b[1]) - max(y0, b[0]) > 0.5 * min(y1 - y0, b[1] - b[0]):
                r.append(b)
                continue
        rows.append([b])
    order: list[int] = []
    for r in rows:
        ks = [k for b in r for k in lines[b[3]]]
        if len(r) > 1:
            ks.sort(key=lambda k: glyphs[k].box[0])
        order.extend(ks)
    return order


# ----------------------------------------------------------------------------- OCR side

SEGMENT = re.compile(
    r"(?<!\\)\$\$.*?(?<!\\)\$\$"
    r"|(?<![\\$])\$(?!\$)(?:[^$\n]|\n(?=[A-Za-z]))+?(?<![\\$])\$(?!\$)"
    r"|\\\(.*?\\\)|\\\[.*?\\\]",
    re.S,
)

_GREEK_NAMES = ("alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu nu xi omicron pi rho sigma "
                "tau upsilon phi chi psi omega").split()
GREEK = {n: unicodedata.lookup("GREEK SMALL LETTER " + ("LAMDA" if n == "lambda" else n.upper()))
         for n in _GREEK_NAMES}
for _n in "Gamma Delta Theta Lambda Xi Pi Sigma Upsilon Phi Psi Omega".split():
    GREEK[_n] = unicodedata.lookup("GREEK CAPITAL LETTER " + ("LAMDA" if _n == "Lambda" else _n.upper()))
GREEK.update(varepsilon="\u03b5", varphi="\u03c6", vartheta="\u03b8", varrho="\u03c1", varsigma="\u03c2",
             varpi="\u03c0", varkappa="\u03ba")
SYMBOLS = dict(GREEK)
SYMBOLS.update({
    "leq": "\u2264", "le": "\u2264", "geq": "\u2265", "ge": "\u2265", "neq": "\u2260", "ne": "\u2260",
    "leqslant": "\u2264", "geqslant": "\u2265", "times": "\u00d7", "cdot": "\u00b7", "pm": "\u00b1", "mp": "\u2213",
    "infty": "\u221e", "sum": "\u2211", "prod": "\u220f", "int": "\u222b", "oint": "\u222e", "in": "\u2208",
    "notin": "\u2209", "ni": "\u220b", "subset": "\u2282", "supset": "\u2283", "subseteq": "\u2286",
    "supseteq": "\u2287", "cup": "\u222a", "cap": "\u2229", "bigcup": "\u222a", "bigcap": "\u2229",
    "rightarrow": "\u2192", "to": "\u2192", "leftarrow": "\u2190", "gets": "\u2190", "Rightarrow": "\u21d2",
    "Leftarrow": "\u21d0", "Leftrightarrow": "\u21d4", "leftrightarrow": "\u2194", "iff": "\u21d4",
    "implies": "\u21d2", "mapsto": "\u21a6", "uparrow": "\u2191", "downarrow": "\u2193",
    "longrightarrow": "\u2192", "Longrightarrow": "\u21d2", "partial": "\u2202", "nabla": "\u2207",
    "forall": "\u2200", "exists": "\u2203", "emptyset": "\u2205", "varnothing": "\u2205", "approx": "\u2248",
    "equiv": "\u2261", "sim": "~", "simeq": "\u2243", "cong": "\u2245", "prime": "'", "ldots": "...",
    "cdots": "...", "dots": "...", "vdots": "", "ddots": "", "circ": "\u00b0", "ell": "\u2113",
    "langle": "\u27e8", "rangle": "\u27e9", "mid": "|", "vert": "|", "lvert": "|", "rvert": "|",
    "Vert": "\u2016", "lVert": "\u2016", "rVert": "\u2016", "lfloor": "\u230a", "rfloor": "\u230b",
    "lceil": "\u2308", "rceil": "\u2309", "neg": "\u00ac", "lnot": "\u00ac", "wedge": "\u2227", "land": "\u2227",
    "vee": "\u2228", "lor": "\u2228", "oplus": "\u2295", "otimes": "\u2297", "odot": "\u2299", "star": "\u22c6",
    "ast": "*", "div": "\u00f7", "propto": "\u221d", "perp": "\u22a5", "angle": "\u2220", "hbar": "\u210f",
    "Re": "\u211c", "Im": "\u2111", "aleph": "\u2135", "bullet": "", "dagger": "\u2020", "ddagger": "\u2021",
    "setminus": "\u2216", "backslash": "\\", "ll": "\u226a", "gg": "\u226b", "top": "\u22a4", "bot": "\u22a5",
    "vdash": "\u22a2", "models": "\u22a8", "triangle": "\u25b3", "Box": "\u25a1", "square": "\u25a1",
    "lbrace": "{", "rbrace": "}", "colon": ":", "S": "\u00a7", "P": "\u00b6", "checkmark": "\u2713",
    "degree": "\u00b0", "sqcup": "\u2294", "sqcap": "\u2293", "preceq": "\u2aaf", "succeq": "\u2ab0",
    "prec": "\u227a", "succ": "\u227b", "lesssim": "\u2272", "gtrsim": "\u2273", "nmid": "\u2224",
    "parallel": "\u2016", "bigoplus": "\u2295", "bigotimes": "\u2297", "uplus": "\u228e", "wp": "\u2118",
    "imath": "\u0131", "jmath": "\u0237", "therefore": "\u2234", "because": "\u2235", "hookrightarrow": "\u21aa",
    "triangleq": "\u225c", "doteq": "\u2250", "asymp": "\u224d", "diamond": "\u22c4", "surd": "\u221a",
    "nexists": "\u2204", "leqq": "\u2264", "geqq": "\u2265", "nleq": "\u2270", "ngeq": "\u2271",
    "subsetneq": "\u228a", "supsetneq": "\u228b", "textbackslash": "\\", "textasciitilde": "~",
    "textdegree": "\u00b0", "textmu": "\u03bc", "upmu": "\u03bc", "AA": "\u00c5", "textcelsius": "\u2103",
    "ohm": "\u03a9", "cdotp": "\u00b7", "lt": "<", "gt": ">", "blacksquare": "\u25a0", "qed": "\u220e",
})
#: commands whose argument group carries a style
STYLE_CMD = {"mathbf": "math_bold", "boldsymbol": "math_bold", "bm": "math_bold", "pmb": "math_bold",
             "mathbb": "bb", "Bbb": "bb", "mathcal": "cal", "mathscr": "cal", "mathfrak": "frak",
             "textbf": "bold", "mathrm": "upright", "textrm": "upright", "rm": "upright", "text": "text",
             "mbox": "text", "hbox": "text", "textit": "italic", "mathit": "math_italic", "emph": "italic",
             "mathsf": "sans", "textsf": "sans", "mathtt": "mono", "texttt": "mono", "operatorname": "upright",
             "textnormal": "upright", "textup": "upright", "bf": "math_bold", "it": "italic", "cal": "cal",
             "symbf": "math_bold", "symbb": "bb", "symcal": "cal", "symup": "upright", "mathup": "upright",
             "symit": "math_italic"}
SWITCH = frozenset({"bf", "it", "rm", "cal"})
SKIP_ARG = frozenset({"begin", "end", "label", "tag", "ref", "eqref", "color", "textcolor", "hspace", "vspace",
                      "rule", "raisebox", "phantom", "hphantom", "vphantom", "cite", "href", "url", "multicolumn",
                      "setlength"})
DROP = frozenset({
    "frac", "dfrac", "tfrac", "cfrac", "binom", "dbinom", "tbinom", "left", "right", "big", "Big", "bigg", "Bigg",
    "bigl", "bigr", "Bigl", "Bigr", "biggl", "biggr", "Biggl", "Biggr", "middle", "quad", "qquad", "hat",
    "widehat", "bar", "overline", "underline", "vec", "tilde", "widetilde", "dot", "ddot", "acute", "grave",
    "breve", "check", "mathring", "overrightarrow", "overleftarrow", "underbrace", "overbrace", "limits",
    "nolimits", "displaystyle", "textstyle", "scriptstyle", "scriptscriptstyle", "mathop", "mathrel", "mathbin",
    "mathord", "stackrel", "overset", "underset", "atop", "over", "choose", "not", "sqrt", "cancel", "boxed",
    "fbox", "substack", "nonumber", "notag", "hfill", "relax", "ensuremath", "mathstrut", "strut", "smash",
    "newline", "xrightarrow", "xleftarrow", "displaylimits", "pmod", "bmod", "mod", "enspace", "thinspace",
    "negthinspace", "hline", "toprule", "midrule", "bottomrule", "textsuperscript", "textsubscript", "rlap",
    "llap", "mathclap", "noindent", "par", "small", "large", "tiny", "footnotesize", "normalsize", "scriptsize",
    "centering"})
FUNC = frozenset({"sin", "cos", "tan", "cot", "sec", "csc", "log", "ln", "exp", "lim", "max", "min", "sup", "inf",
                  "det", "dim", "ker", "deg", "arg", "gcd", "lcm", "Pr", "tanh", "sinh", "cosh", "coth", "arcsin",
                  "arccos", "arctan", "liminf", "limsup", "hom", "lg", "Var", "Cov", "sgn", "tr", "rank", "diag",
                  "Tr", "erf"})
#: one-character Unicode -> LaTeX command (only commands this module knows)
INVERSE = {}
for _k, _v in SYMBOLS.items():
    if len(_v) == 1 and _k.isalpha() and len(_k) > 1 and _v not in INVERSE and not _v.isascii():
        INVERSE[_v] = _k
INVERSE.update({"\u2264": "le", "\u2265": "ge", "\u2260": "ne", "\u03b5": "varepsilon", "\u03c6": "varphi",
                "\u2192": "to", "\u00b0": "circ", "\u03d5": "phi", "\u03f5": "epsilon", "\u03d1": "vartheta",
                "\u03d6": "varpi", "\u03f1": "varrho", "\u00b5": "mu", "\u03c2": "varsigma"})


class Unit:
    __slots__ = ("base", "start", "end", "math", "styles", "raw")

    def __init__(self, base, start, end, math, styles, raw):
        self.base, self.start, self.end, self.math, self.styles, self.raw = base, start, end, math, styles, raw


def _emit(out: list[Unit], text: str, start: int, end: int, math: bool, styles: frozenset, raw: str) -> None:
    for ch in text:
        for b in fold(ch):
            out.append(Unit(b, start, end, math, styles, raw))


def _tokenize_math(s: str, off: int, out: list[Unit], unknown: list[str]) -> None:
    i, n = 0, len(s)
    stack: list[frozenset] = [frozenset()]
    pending: str | None = None
    skip_groups = 0
    while i < n:
        c = s[i]
        cur = stack[-1]
        if c == "\\":
            m = re.match(r"\\([A-Za-z]+)\*?", s[i:])
            if m:
                cmd, j = m.group(1), i + m.end()
                if cmd in STYLE_CMD:
                    if cmd in SWITCH:
                        stack[-1] = cur | {STYLE_CMD[cmd]}
                    else:
                        pending = STYLE_CMD[cmd]
                elif cmd in SKIP_ARG:
                    skip_groups = 2 if cmd in ("multicolumn",) else 1
                    if cmd == "begin" and re.match(r"\{(?:array|tabular)\}", s[j:]):
                        skip_groups = 2
                elif cmd in SYMBOLS:
                    _emit(out, SYMBOLS[cmd], off + i, off + j, True, cur | ({pending} if pending else set()), s[i:j])
                    pending = None
                elif cmd in FUNC:
                    _emit(out, cmd, off + i, off + j, True, cur | {"upright"}, s[i:j])
                elif cmd not in DROP:
                    unknown.append(cmd)
                i = j
                continue
            if i + 1 < n:
                d = s[i + 1]
                if d in "{}%#&_$|":
                    _emit(out, "\u2016" if d == "|" else d, off + i, off + i + 2, True, cur, s[i:i + 2])
                i += 2
                continue
            i += 1
            continue
        if c == "{":
            if skip_groups:
                depth, j = 1, i + 1
                while j < n and depth:
                    depth += {"{": 1, "}": -1}.get(s[j], 0)
                    j += 1
                skip_groups -= 1
                i = j
                continue
            stack.append(cur | ({pending} if pending else set()))
            pending = None
            i += 1
            continue
        if c == "}":
            if len(stack) > 1:
                stack.pop()
            i += 1
            continue
        if c in "^_&~" or c.isspace():
            i += 1
            continue
        _emit(out, c, off + i, off + i + 1, True, cur | ({pending} if pending else set()), c)
        pending = None
        i += 1


_TAG = re.compile(r"<[^<>]{0,200}>")
#: ``*italic*`` (not inside an ASCII word; next to CJK text it is allowed, as in CommonMark)
_ITAL = re.compile(r"(?<![A-Za-z0-9_*])\*(?=[^\s*])[^*\n]{1,200}?(?<=[^\s*])\*(?![A-Za-z0-9_*])")
_ENTITY = {"&lt;": "<", "&gt;": ">", "&amp;": "&", "&nbsp;": " ", "&quot;": '"'}


def _tokenize_prose(s: str, off: int, out: list[Unit], styles: set) -> None:
    i, n = 0, len(s)
    ital = {p for m in _ITAL.finditer(s) for p in (m.start(), m.end() - 1)}
    while i < n:
        c = s[i]
        if c == "<":
            m = _TAG.match(s, i)
            if m:
                tag = m.group(0).lower()
                if tag in ("<b>", "<strong>"):
                    styles.add("bold")
                elif tag in ("</b>", "</strong>"):
                    styles.discard("bold")
                elif tag in ("<i>", "<em>"):
                    styles.add("italic")
                elif tag in ("</i>", "</em>"):
                    styles.discard("italic")
                i = m.end()
                continue
        if c == "&":
            m = re.match(r"&[a-z]+;", s[i:])
            if m and m.group(0) in _ENTITY:
                _emit(out, _ENTITY[m.group(0)], off + i, off + i + m.end(), False, frozenset(styles), m.group(0))
                i += m.end()
                continue
        if s.startswith("**", i):
            styles ^= {"bold"}
            i += 2
            continue
        if c == "*" and i in ital:
            styles ^= {"italic"}
            i += 1
            continue
        if c == "`":
            styles ^= {"mono"}
            i += 1
            continue
        if c in "*-+" and (i == 0 or s[i - 1] == "\n") and i + 1 < n and s[i + 1] == " ":
            i += 2  # markdown list marker
            continue
        if c == "#" and (i == 0 or s[i - 1] == "\n"):
            while i < n and s[i] == "#":
                i += 1
            continue
        if c == "\\" and i + 1 < n and not s[i + 1].isalpha():
            _emit(out, s[i + 1], off + i, off + i + 2, False, frozenset(styles), s[i:i + 2])
            i += 2
            continue
        _emit(out, c, off + i, off + i + 1, False, frozenset(styles), c)
        i += 1


def tokenize(content: str) -> tuple[list[Unit], list[str], int]:
    """OCR units (folded characters with source spans), unknown LaTeX commands, number of math segments."""
    out: list[Unit] = []
    unknown: list[str] = []
    pos = 0
    styles: set = set()
    count = 0
    for m in SEGMENT.finditer(content):
        _tokenize_prose(content[pos:m.start()], pos, out, styles)
        body = m.group(0)
        k = 2 if body[:2] in ("$$", "\\(", "\\[") else 1
        _tokenize_math(body[k:-k], m.start() + k, out, unknown)
        count += 1
        pos = m.end()
    _tokenize_prose(content[pos:], pos, out, styles)
    return out, unknown, count


def _stray_dollar(content: str) -> bool:
    return "$" in SEGMENT.sub("", content).replace("\\$", "")


def to_latex(ch: str) -> str | None:
    """LaTeX for one folded layer character inside math, or None."""
    if ch.isascii() and ch.isalnum():
        return ch
    name = INVERSE.get(ch)
    return "\\" + name if name else None


# ----------------------------------------------------------------------------- alignment


ANCHOR = 16  # characters of a unique common k-gram that anchors a long alignment


def _push(ops: list[tuple[str, int, int, int, int]], op: tuple[str, int, int, int, int]) -> None:
    if op[2] == op[1] and op[4] == op[3]:
        return
    if op[0] == "equal" and ops and ops[-1][0] == "equal" and ops[-1][2] == op[1] and ops[-1][4] == op[3]:
        ops[-1] = ("equal", ops[-1][1], op[2], ops[-1][3], op[4])
    else:
        ops.append(op)


def _matcher_ops(a: str, b: str, oa: int, ob: int, ops: list, budget: list[int]) -> bool:
    cost = len(a) * len(b)
    if cost > MAX_ALIGN_PRODUCT or cost > budget[0]:
        return False
    budget[0] -= cost
    if not a or not b:
        _push(ops, ("delete" if a else "insert", oa, oa + len(a), ob, ob + len(b)))
        return True
    for t, i1, i2, j1, j2 in SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
        _push(ops, (t, i1 + oa, i2 + oa, j1 + ob, j2 + ob))
    return True


def _anchors(a: str, b: str) -> list[tuple[int, int]]:
    """Monotone pairs of unique common k-grams (patience-diff anchors)."""
    k = ANCHOR
    in_a: dict[str, int] = {}
    for i in range(0, len(a) - k + 1):
        g = a[i:i + k]
        in_a[g] = -1 if g in in_a else i
    in_b: dict[str, int] = {}
    for j in range(0, len(b) - k + 1):
        g = b[j:j + k]
        in_b[g] = -1 if g in in_b else j
    pairs = sorted((i, in_b[g]) for g, i in in_a.items() if i >= 0 and in_b.get(g, -1) >= 0)
    # longest increasing subsequence on the b positions, without overlapping anchors
    tails: list[int] = []
    tail_idx: list[int] = []
    prev = [-1] * len(pairs)
    for n, (_, j) in enumerate(pairs):
        p = bisect.bisect_left(tails, j)
        if p == len(tails):
            tails.append(j)
            tail_idx.append(n)
        else:
            tails[p] = j
            tail_idx[p] = n
        prev[n] = tail_idx[p - 1] if p else -1
    chain: list[tuple[int, int]] = []
    n = tail_idx[-1] if tail_idx else -1
    while n >= 0:
        chain.append(pairs[n])
        n = prev[n]
    chain.reverse()
    out: list[tuple[int, int]] = []
    for i, j in chain:  # anchors must not overlap
        if not out or (i >= out[-1][0] + k and j >= out[-1][1] + k):
            out.append((i, j))
    return out


def align(a: str, b: str) -> list[tuple[str, int, int, int, int]] | None:
    """difflib opcodes. Identical strings and the common prefix / suffix skip the matcher; a long middle is cut at
    unique common k-grams so that no single matcher call exceeds ``MAX_ALIGN_PRODUCT``. None when it cannot be
    bounded."""
    if a == b:
        return [("equal", 0, len(a), 0, len(b))] if a else []
    n = min(len(a), len(b))
    p = 0
    while p < n and a[p] == b[p]:
        p += 1
    q = 0
    while q < n - p and a[-1 - q] == b[-1 - q]:
        q += 1
    ops: list[tuple[str, int, int, int, int]] = []
    _push(ops, ("equal", 0, p, 0, p))
    ma, mb = a[p:len(a) - q], b[p:len(b) - q]
    budget = [MAX_ALIGN_BUDGET]
    if len(ma) * len(mb) <= MAX_ALIGN_PRODUCT:
        _matcher_ops(ma, mb, p, p, ops, budget)
    else:
        ia = ib = 0
        for i, j in _anchors(ma, mb):
            if not _matcher_ops(ma[ia:i], mb[ib:j], p + ia, p + ib, ops, budget):
                return None
            _push(ops, ("equal", p + i, p + i + ANCHOR, p + j, p + j + ANCHOR))
            ia, ib = i + ANCHOR, j + ANCHOR
        if not _matcher_ops(ma[ia:], mb[ib:], p + ia, p + ib, ops, budget):
            return None
    _push(ops, ("equal", len(a) - q, len(a), len(b) - q, len(b)))
    return ops


def _similarity(ops, la: int, lb: int) -> float:
    matched = sum(i2 - i1 for t, i1, i2, _, _ in ops if t == "equal")
    return 2 * matched / max(la + lb, 1)


def _cls(x: str) -> str:
    if all(ch.isascii() and ch.isalnum() for ch in x):
        return "latin"
    if all(0x370 <= ord(ch) <= 0x3FF for ch in x):
        return "greek"
    if all(_CJK_BASIC.match(ch) for ch in x):
        return "cjk"
    return "other"


def _confusion(o: str, l: str) -> bool:
    return frozenset((o, l)) in CONFUSIONS


def _context_consistent(word: str, at: int, new: str) -> bool:
    """The layer result fits its token (an identifier / word for letters, a digit run for digits)."""
    rest = word[:at] + word[at + len(new):]
    if new.isdigit():
        core = rest[2:] if rest.lower().startswith("0x") else rest
        return bool(core) and all(c in "0123456789abcdefABCDEF" for c in core) and any(c.isdigit() for c in core)
    return any(c.isalpha() for c in rest)


# ----------------------------------------------------------------------------- book pass



#: index pages: emphasis there is page-number typography (bold / italic locators), not prose emphasis.
_INDEX_TITLE = re.compile(
    r"^[#\s]*(?:(?:subject|author|name|general|symbol)\s+)?index(?:\s+of\s+[\w ]+)?\s*$"
    r"|^[#\s]*(?:名词|中文|英文|汉英|英汉|术语|人名|主题|内容|名词术语)?索\s*引\s*$", re.I)
_INDEX_ENTRY = re.compile(r"[,，]\s*\d+(?:\s*[-–—]\s*\d+)?[a-z]?(?:\s*[,，]\s*\d+(?:\s*[-–—]\s*\d+)?[a-z]?)*\s*$")
INDEX_MIN_LINES = 8
INDEX_ENTRY_SHARE = 0.5
INDEX_MAX_ENTRY = 80


def is_index_page(record: dict[str, Any]) -> bool:
    """A book-index page: an index heading, or mostly short entries ending in page numbers."""
    lines: list[str] = []
    for e in record.get("elements") or []:
        content = e.get("content") if isinstance(e.get("content"), str) else ""
        if e.get("category") in TITLES and _INDEX_TITLE.match(content.strip()):
            return True
        if e.get("category") in ("text", "list", "content", "reference_content"):
            lines.extend(x.strip() for x in content.split("\n") if x.strip())
    if len(lines) < INDEX_MIN_LINES:
        return False
    entries = sum(1 for x in lines if len(x) <= INDEX_MAX_ENTRY and _INDEX_ENTRY.search(x))
    return entries >= INDEX_ENTRY_SHARE * len(lines)


class _Work:
    """One analysed element awaiting the book-level decision."""

    __slots__ = ("record", "element", "edits", "pending", "flags", "spans", "index")

    def __init__(self, record, element, index=False):
        self.record, self.element, self.index = record, element, index
        self.edits: list[dict[str, Any]] = []  # t1 / t2, built in pass 1, layer-gated in pass 2
        self.pending: list[dict[str, Any]] = []  # character edits and indels decided in pass 2
        self.flags: Counter = Counter()
        self.spans: list[dict[str, Any]] = []  # emphasis runs in the OCR content


def _font_of(fid: str) -> str:
    return strip_font(fid)


class BookFix:
    """Two-pass layer correction for one book.

    ``extract`` needs PyMuPDF (callers hold their PyMuPDF lock); ``analyze`` and ``finish`` are pure Python and run
    outside the lock."""

    def __init__(self) -> None:
        self.works: list[_Work] = []
        self.font_eq: Counter = Counter()  # by full font id (with the subset tag)
        self.font_sub: Counter = Counter()
        self.font_glyphs: Counter = Counter()
        self.font_insane: Counter = Counter()
        self.merged_eq: Counter = Counter()  # by face name: minimum evidence only
        self.type3: set[str] = set()
        self.glyph_eq: Counter = Counter()  # (font id, char)
        self.glyph_sub: Counter = Counter()
        self.glyph_seen: Counter = Counter()  # (face, char): minimum evidence only
        self.words: Counter = Counter()
        self.cjk_text: list[str] = []
        self.pages = 0
        self.index_pages = 0
        self._cjk_joined: str | None = None

    # ------------------------------------------------------------------ pass 1

    @staticmethod
    def extract(page: pymupdf.Page, data: dict[str, Any]) -> tuple[list[Glyph], list[str]]:
        """The page's layer glyphs and line texts (the only PyMuPDF work of this module)."""
        return layer_glyphs(page, data, font_types(page))

    def analyze_page(self, record: dict[str, Any], page: pymupdf.Page, data: dict[str, Any]) -> None:
        glyphs, texts = self.extract(page, data)
        self.analyze(record, glyphs, texts)

    def analyze(self, record: dict[str, Any], glyphs: list[Glyph], texts: list[str]) -> None:
        """Align the eligible elements of one born-digital page with its glyphs. If this raises, nothing queued
        for the page is kept."""
        start = len(self.works)
        try:
            self.layer_stats(glyphs, texts)
            self.pages += 1
            elements = [e for e in record.get("elements") or [] if e.get("bbox") is not None]
            if not elements or not glyphs:
                return
            index = is_index_page(record)
            self.index_pages += index
            # every element box competes for the glyphs (a formula or table next to a paragraph keeps its own)
            per = assign(glyphs, [[float(v) for v in e["bbox"]] for e in elements])
            for element, idx in zip(elements, per):
                if idx and _eligible(element):
                    self._analyze_element(record, element, glyphs, idx, index)
        except BaseException:
            del self.works[start:]
            raise

    def add_corpus(self, texts: list[str]) -> None:
        """Layer text for the book-typo check: born-digital OCR pages and the book's text-layer pages."""
        for t in texts:
            if not t:
                continue
            self.words.update(w.lower() for w in re.findall(r"[A-Za-z]{2,}", t))
            cjk = "".join(c for c in t if _CJK.match(c))
            if cjk:
                self.cjk_text.append(cjk)
        self._cjk_joined = None

    def layer_stats(self, glyphs: list[Glyph], texts: list[str]) -> None:
        """Font evidence that needs no OCR (glyph counts, unmapped glyphs, Type3) and the word corpus."""
        for g in glyphs:
            self.font_glyphs[g.fid] += 1
            if is_insane(g.c):
                self.font_insane[g.fid] += 1
            if g.type3:
                self.type3.add(g.fid)
        self.add_corpus(texts)

    def analyze_element(self, record, element, glyphs: list[Glyph], idx: list[int], index: bool = False) -> None:
        """Align one element with the layer glyphs ``idx`` (indices into ``glyphs``) and collect evidence."""
        if _eligible(element):
            self._analyze_element(record, element, glyphs, idx, index)

    def _analyze_element(self, record, element, glyphs: list[Glyph], idx: list[int], index: bool) -> None:
        content = element["content"]
        units, _, _ = tokenize(content)
        order = reading_order(glyphs, idx)
        lunits: list[str] = []
        lmap: list[int] = []
        for k in order:
            for ch in glyphs[k].base:
                lunits.append(ch)
                lmap.append(k)
        a = "".join(u.base for u in units)
        b = "".join(lunits)
        la, lb = len(a), len(b)
        if not la or not lb or 2 * min(la, lb) / (la + lb) < ELEMENT_SIMILARITY:
            return
        if a != b and SequenceMatcher(None, a, b, autojunk=False).quick_ratio() < ELEMENT_SIMILARITY:
            return  # an upper bound of the similarity, linear time
        ops = align(a, b)
        if ops is None or _similarity(ops, la, lb) < ELEMENT_SIMILARITY:
            return
        work = _Work(record, element, index)
        cat = element["category"]
        for t, i1, i2, j1, j2 in ops:  # health evidence
            if t == "equal":
                for j in range(j1, j2):
                    g = glyphs[lmap[j]]
                    self.font_eq[g.fid] += 1
                    self.merged_eq[g.font] += 1
                    self.glyph_eq[(g.fid, g.c)] += 1
                    self.glyph_seen[(g.font, g.c)] += 1
            elif t == "replace" and i2 - i1 <= MAX_EDIT_UNITS and j2 - j1 <= MAX_EDIT_UNITS:
                conf = _confusion(a[i1:i2], b[j1:j2])
                for j in range(j1, j2):
                    g = glyphs[lmap[j]]
                    self.glyph_sub[(g.fid, g.c)] += 1
                    self.glyph_seen[(g.font, g.c)] += 1
                    self.merged_eq[g.font] += 1
                    if not conf:
                        self.font_sub[g.fid] += 1
        pos = {k: n for n, k in enumerate(order)}
        self._styles(work, ops, units, glyphs, lmap, content, cat)
        self._variables(work, ops, units, glyphs, lmap, content, cat, order, pos)
        self._characters(work, ops, units, glyphs, lmap, a, b, content)
        if work.edits or work.pending or work.flags or work.spans:
            self.works.append(work)

    def _styles(self, work, ops, units, glyphs, lmap, content, cat) -> None:
        pairs = [(t, i, j) for t, i1, i2, j1, j2 in ops
                 if t == "equal" or (t == "replace" and i2 - i1 == j2 - j1)
                 for i, j in zip(range(i1, i2), range(j1, j2))]
        line_total: Counter = Counter()
        line_bold: Counter = Counter()
        for t, i, j in pairs:
            u, g = units[i], glyphs[lmap[j]]
            if t == "equal" and not u.math and u.base.isalnum():
                line_total[g.line] += 1
                line_bold[g.line] += "bold" in g.roles
        runs: dict[str, list[tuple[int, str]]] = {}
        punct: dict[str, set[int]] = {}  # styled non-alphanumeric units per face
        for t, i, j in pairs:
            u, g = units[i], glyphs[lmap[j]]
            cps = codepoint_style(g.c)
            if t != "equal":  # a misread character still carries its layer face for emphasis runs
                if not u.math and u.base.isalnum() and not u.styles and cat not in TITLES and not cps:
                    for kind in ("bold", "mono", "italic"):
                        if kind in g.roles and not g.roles & {"math_italic", "math_sym"}:
                            runs.setdefault(kind, []).append((i, g.fid))
                            break
                continue
            if not u.math and not u.base.isalnum():
                if not u.styles and u.end - u.start == 1:
                    for kind in ("bold", "mono", "italic"):
                        if kind in g.roles:
                            punct.setdefault(kind, set()).add(i)
                            break
                continue
            if u.math:
                self._math_style(work, u, g, cps, cat, line_total, line_bold)
            elif cat not in TITLES and u.base.isalnum():
                if cps or g.roles & {"math_italic", "math_sym"} or u.styles:
                    continue  # math glyphs, or the OCR already styled the text
                for kind in ("bold", "mono", "italic"):
                    if kind in g.roles:
                        runs.setdefault(kind, []).append((i, g.fid))
                        break
        if runs:
            self._runs(work, runs, punct, units, content)

    def _math_style(self, work, u, g, cps, cat, line_total, line_bold) -> None:
        if not u.base.isalpha() or g.c in _LETTERLIKE_NOT_STYLE:
            return
        style = None
        if cps == "math_bold" or "bold" in g.roles:
            style = "math_bold"
        elif "A" <= u.base <= "Z" and (cps == "bb" or "bb" in g.roles):
            style = "bb"
        elif "A" <= u.base <= "Z" and (cps == "cal" or "cal" in g.roles):
            style = "cal"
        elif "A" <= u.base <= "Z" and (cps == "frak" or "frak" in g.roles):
            style = "frak"
        if style is None:
            return
        if u.styles:
            work.flags["t1_ocr_has_style"] += 1
            return
        if cat in TITLES:
            work.flags["t1_title"] += 1
            return
        if style == "math_bold":
            if cps != "math_bold" and not _MATH_BOLD_EVIDENCE.search(g.font):
                work.flags["t1_bold_upright"] += 1
                return
            total = line_total.get(g.line, 0)
            if cps != "math_bold" and total >= 3 and line_bold.get(g.line, 0) >= 0.5 * total:
                work.flags["t1_bold_context"] += 1  # bold because the whole line is bold (a run-in heading)
                return
        raw = u.raw
        if not ((len(raw) == 1 and raw.isalpha()) or (raw.startswith("\\") and raw[1:] in GREEK)):
            work.flags["t1_math_complex"] += 1
            return
        if any(e["start"] == u.start for e in work.edits):
            return
        if style == "math_bold":
            new = ("\\boldsymbol{%s}" if raw.startswith("\\") or not raw.isascii() else "\\mathbf{%s}") % raw
        else:
            new = "\\math%s{%s}" % (style, raw)
        work.edits.append({"type": "t1_math_style", "start": u.start, "end": u.end, "new": new, "ocr": raw,
                           "layer": g.c, "font": g.font, "style": style, "gate": [(g.fid, g.c)]})

    def _runs(self, work, runs, punct, units, content) -> None:
        letters = sum(1 for u in units if not u.math and u.base.isalnum())
        for kind, items in runs.items():
            items.sort()
            groups: list[list[tuple[int, str]]] = []
            for i, fid in items:
                if groups:
                    last = groups[-1][-1][0]
                    gap = units[last + 1:i]
                    if i - last <= 4 and all(not u.math and not u.base.isalnum() for u in gap) \
                            and "\n" not in content[units[last].end:units[i].start] \
                            and not _crosses_math(content, units[last].end, units[i].start):
                        groups[-1].append((i, fid))
                        continue
                groups.append([(i, fid)])
            groups = [g for g in groups if len(g) >= 2]
            cover = sum(len(g) for g in groups) / max(letters, 1)  # the whole element in this face
            for grp in groups:
                first, last = grp[0][0], grp[-1][0]
                styled = punct.get(kind, set())
                if kind == "mono":  # code punctuation belongs inside the code span
                    while first - 1 in styled and units[first - 1].end == units[first].start:
                        first -= 1
                    while last + 1 in styled and units[last + 1].start == units[last].end:
                        last += 1
                else:  # take in the styled bracket that closes (or opens) one inside the run
                    for op, cl in ("()", "[]"):
                        text = content[units[first].start:units[last].end]
                        while text.count(op) > text.count(cl) and last + 1 in styled \
                                and units[last + 1].base == cl and units[last + 1].start == units[last].end:
                            last += 1
                            text = content[units[first].start:units[last].end]
                        while text.count(cl) > text.count(op) and first - 1 in styled \
                                and units[first - 1].base == op and units[first - 1].end == units[first].start:
                            first -= 1
                            text = content[units[first].start:units[last].end]
                span = {"start": units[first].start, "end": units[last].end, "kind": kind,
                        "fids": sorted({f for _, f in grp}), "cover": cover}
                if not EMPHASIS_TO_MARKDOWN:
                    work.flags["emph_" + kind] += 1
                if len(work.spans) < MAX_SPANS:
                    work.spans.append(span)

    def _variables(self, work, ops, units, glyphs, lmap, content, cat, order, pos) -> None:
        if cat in TITLES:
            return
        stray = None
        accepted: list[tuple[Unit, Glyph]] = []
        varlike: set[int] = set()
        for t, i1, i2, j1, j2 in ops:
            if t != "equal":
                continue
            for i, j in zip(range(i1, i2), range(j1, j2)):
                u = units[i]
                if u.math or u.end - u.start != 1 or not u.base.isalpha() or not (u.base.isascii() or
                                                                                   0x370 <= ord(u.base) <= 0x3FF):
                    continue
                prev = content[u.start - 1] if u.start else ""
                nxt = content[u.end] if u.end < len(content) else ""
                if (prev.isalnum() and not _CJK.match(prev)) or (nxt.isalnum() and not _CJK.match(nxt)):
                    continue
                k = lmap[j]
                g = glyphs[k]
                if g.sup:
                    continue  # a superscript letter (footnote mark), never a variable
                cps = codepoint_style(g.c)
                n = pos[k]
                near = [glyphs[order[m]] for m in (n - 1, n + 1) if 0 <= m < len(order)
                        and glyphs[order[m]].line == g.line and glyphs[order[m]].c.isalpha()]
                near += [x for x in (_word_alpha(glyphs, order, n, -1), _word_alpha(glyphs, order, n, 1)) if x]
                in_run = any("italic" in x.roles and "math_italic" not in x.roles for x in near)
                if cps == "math_italic" or "math_italic" in g.roles:
                    sub = "math_font"
                elif "italic" in g.roles and "math_sym" not in g.roles:
                    sub = "italic_run" if in_run else "italic"
                elif "math_sym" in g.roles and not u.base.isascii():
                    sub = "math_font"
                else:
                    continue
                varlike.add(u.start)
                left_ok = prev in ("", " ", "\n", " ", "　", "“", "‘") or bool(_CJK.match(prev))
                right_ok = _right_ok(content, u.end)
                line_start = content.rfind("\n", 0, u.start) + 1
                if sub == "italic_run":
                    work.flags["t2_in_run"] += 1
                elif not (left_ok and right_ok):
                    work.flags["t2_boundary"] += 1
                elif nxt in ".)" and not content[line_start:u.start].strip():
                    work.flags["t2_label"] += 1  # "b. Determine", "b) ..." at the start of a line
                elif u.styles:
                    work.flags["t2_ocr_marked"] += 1
                elif nxt == "." and u.base.isupper() and (
                        re.match(r"\. [A-Z]", content[u.end:u.end + 3])
                        or (re.match(r"\. [a-z]", content[u.end:u.end + 3])
                            and _italic_word_after(glyphs, order, n))):
                    work.flags["t2_initial"] += 1
                elif sub == "italic" and u.base in "aAI":
                    work.flags["t2_word_letter"] += 1
                elif not u.base.isascii() and u.base not in INVERSE:
                    work.flags["t2_unknown_symbol"] += 1
                else:
                    if stray is None:
                        stray = _stray_dollar(content)
                    if stray:
                        work.flags["t2_stray_dollar"] += 1
                    else:
                        accepted.append((u, g))
        consumed: set[int] = set()
        for u, g in accepted:
            if u.start in consumed:
                continue
            end = _run_end(content, u.start, varlike)
            if end is not None:
                span = content[u.start:end]
                body = _latexify(span)
                if body is None:
                    end = None
            if end is not None:
                for p in range(u.start, end):
                    if p in varlike:
                        consumed.add(p)
                work.edits.append({"type": "t2_variable", "start": u.start, "end": end, "new": "$" + body + "$",
                                   "ocr": span, "layer": span, "font": g.font, "wraps": 1, "gate": [(g.fid, g.c)]})
            else:
                consumed.add(u.start)
                work.edits.append({"type": "t2_variable", "start": u.start, "end": u.end,
                                   "new": "$" + _latexify(u.raw) + "$", "ocr": u.raw, "layer": g.c, "font": g.font,
                                   "wraps": 1, "gate": [(g.fid, g.c)]})

    def _characters(self, work, ops, units, glyphs, lmap, a, b, content) -> None:
        diffs = [i1 for t, i1, _, _, _ in ops if t != "equal"]
        for k, (t, i1, i2, j1, j2) in enumerate(ops):
            if t == "equal" or i2 - i1 > MAX_EDIT_UNITS or j2 - j1 > MAX_EDIT_UNITS:
                continue
            before = ops[k - 1] if k else None
            after = ops[k + 1] if k + 1 < len(ops) else None
            # aligned context on both sides, also at the element edges (where glyph assignment is least sure)
            if not (before and before[0] == "equal" and before[2] - before[1] >= CONTEXT
                    and after and after[0] == "equal" and after[2] - after[1] >= CONTEXT):
                continue
            # the neighbourhood aligns cleanly (a scrambled reading order produces look-alike substitutions)
            lo, hi = bisect.bisect_left(diffs, i1 - LOCAL_WINDOW), bisect.bisect_right(diffs, i2 + LOCAL_WINDOW)
            if hi - lo - 1 > 1:
                continue
            gs = [glyphs[lmap[j]] for j in range(j1, j2)]
            # a glyph expanding into several units (ligature) must be taken whole
            if gs and (j1 and lmap[j1 - 1] == lmap[j1] or j2 < len(lmap) and lmap[j2] == lmap[j2 - 1]):
                continue
            uniq: list[Glyph] = []
            for g in gs:
                if not uniq or uniq[-1] is not g:
                    uniq.append(g)
            o, l = a[i1:i2], b[j1:j2]
            us = units[i1:i2]
            cand = {"i1": i1, "i2": i2, "o": o, "l": l, "glyphs": [(g.fid, g.c, g.font) for g in uniq],
                    "raw": "".join(g.c for g in uniq), "type3": any(g.type3 for g in uniq),
                    "eol_hyphen": t == "insert" and l == "-" and gs[-1].eol,
                    "sup": all(g.sup for g in gs) if gs else False,
                    "cjk": bool(_CJK.search(a[max(0, i1 - 3):i2 + 3] + l)),
                    "math": any(u.math for u in us) if us else (units[i1 - 1].math if i1 else False),
                    "lctx": b[max(0, j1 - 1):j1], "rctx": b[j2:j2 + 1]}
            if t != "replace":
                cand["kind"] = "indel_missing" if t == "insert" else "indel_extra"
                work.pending.append(cand)
                continue
            if any(u.end - u.start != 1 for u in us) and not (len(us) == 1 and us[0].math):
                continue  # source span is not plain characters
            cand["start"], cand["end"] = us[0].start, us[-1].end
            if not cand["math"] and content[cand["start"]:cand["end"]] != "".join(u.raw for u in us):
                continue
            if cand["math"] and us and us[0].styles & {"cal", "bb", "frak", "math_bold", "bold"}:
                work.flags["t3_math_complex"] += 1  # a styled token (\\mathcal{Y}): the style may be the difference
                continue
            if cand["math"] and (len(us) != 1 or len(us[0].raw) > 1 and not (
                    us[0].raw.startswith("\\") and us[0].raw[1:] in SYMBOLS and len(fold(SYMBOLS[us[0].raw[1:]])) == 1)):
                work.flags["t3_math_complex"] += 1
                continue
            cand["kind"] = "char"
            cand["ocr_raw"] = us[0].raw if cand["math"] else content[cand["start"]:cand["end"]]
            work.pending.append(cand)

    # ------------------------------------------------------------------ pass 2

    def font_health(self, fid: str) -> str | None:
        """None when the font (full id, subset tag included) may correct the OCR, else the reason. The minimum
        evidence is counted over the face (all its subsets); the rates over the subset itself."""
        if fid in self.type3:
            return "type3"
        glyphs = self.font_glyphs.get(fid, 0)
        insane = self.font_insane.get(fid, 0)
        if insane >= 2 and insane > FONT_MAX_INSANE_SHARE * max(glyphs, 1):
            return "unmapped_glyphs"
        if self.merged_eq.get(_font_of(fid), 0) < FONT_MIN_GLYPHS:
            return "too_few_glyphs"
        eq, sub = self.font_eq.get(fid, 0), self.font_sub.get(fid, 0)
        if sub > FONT_MAX_SUBSTITUTION * max(eq + sub, 1):
            return "substitutions"
        return None

    def glyph_healthy(self, fid: str, c: str) -> bool:
        """The glyph rarely disagrees with the OCR (a systematic mis-mapping shows up as repeated disagreement)."""
        if self.glyph_seen.get((_font_of(fid), c), 0) < GLYPH_MIN_EVIDENCE:
            return True
        eq, sub = self.glyph_eq.get((fid, c), 0), self.glyph_sub.get((fid, c), 0)
        return sub <= GLYPH_MAX_DISAGREE * max(eq + sub, 1)

    def layer_gate(self, gate: list[tuple[str, str]]) -> bool:
        """t1 / t2: the glyph is sane and its font is neither Type3 nor emitting unmapped glyphs."""
        return all(not is_insane(c) and self.font_health(fid) not in ("type3", "unmapped_glyphs") for fid, c in gate)

    def untrusted_fonts(self) -> list[list[str]]:
        out = []
        for fid in sorted(set(self.font_glyphs)):
            reason = self.font_health(fid)
            if reason and reason != "too_few_glyphs":
                out.append([fid, reason])
        return out

    def _joined(self) -> str:
        if self._cjk_joined is None:
            self._cjk_joined = "\n".join(self.cjk_text)
        return self._cjk_joined

    def _book_typo(self, content: str, cand: dict[str, Any], new: str) -> bool:
        """The OCR form is attested elsewhere in the book's layer text while the layer form is not: the edit
        would restore a typo of the book that the OCR silently fixed. Latin uses words, CJK adjacent character
        pairs. Identifiers and numbers are never typos."""
        if _cls(new) == "cjk":
            text = self._joined()
            lc = cand["lctx"] if _CJK.match(cand["lctx"] or " ") else ""
            rc = cand["rctx"] if _CJK.match(cand["rctx"] or " ") else ""
            layer = [p for p in (lc + new if lc else "", new + rc if rc else "") if p]
            ocr = [p for p in (lc + cand["o"] if lc else "", cand["o"] + rc if rc else "") if p]
            return bool(layer) and min(text.count(p) for p in layer) <= 1 and max(text.count(p) for p in ocr) >= 2
        s, e = cand["start"], cand["end"]
        while s > 0 and content[s - 1].isalpha():
            s -= 1
        while e < len(content) and content[e].isalpha():
            e += 1
        if (s > 0 and (content[s - 1].isdigit() or content[s - 1] in "_\\")) or \
                (e < len(content) and (content[e].isdigit() or content[e] == "_")):
            return False  # identifier
        ocr_word = content[s:e]
        layer_word = content[s:cand["start"]] + new + content[cand["end"]:e]
        if len(ocr_word) < 3 or not ocr_word.isalpha() or not layer_word.isalpha():
            return False
        return self.words[ocr_word.lower()] >= 2 and self.words[layer_word.lower()] <= 1

    def _decide(self, work: _Work, cand: dict[str, Any]) -> dict[str, Any] | None:
        content = work.element["content"]
        fids = sorted({fid for fid, _, _ in cand["glyphs"]})
        if cand["kind"].startswith("indel"):
            if cand["eol_hyphen"] or cand["sup"] or cand["type3"]:
                return None
            if cand["l"] and not sane_replacement(cand["raw"], cand["cjk"]):
                return None
            if any(self.font_health(f) for f in fids):
                return None
            work.flags[cand["kind"]] += 1
            return None
        o, l, raw = cand["o"], cand["l"], cand["raw"]
        if cand["type3"] or not sane_replacement(raw, cand["cjk"]) or cand["sup"] and not cand["math"]:
            return None
        if any(self.font_health(f) for f in fids):
            work.flags["layer_untrusted"] += 1
            return None
        oc, lc = _cls(o), _cls(l)
        if oc != lc or oc == "other":
            work.flags["t3_symbol" if oc == "other" and lc == "other" else "t3_crossclass"] += 1
            return None
        faces = {font for _, _, font in cand["glyphs"]}
        # case-only changes are flags in prose (small capitals, all-caps styling); in math the case is the meaning
        if any(_SMALLCAPS.search(f) for f in faces) or (o.lower() == l.lower() and not cand["math"]):
            work.flags["t3_case"] += 1
            return None
        if oc == "cjk" and len(o) != len(l):
            return None
        new = raw if not cand["math"] else to_latex(l) if len(l) == 1 else None
        if new is None:
            work.flags["t3_math_complex"] += 1
            return None
        if not all(self.glyph_healthy(fid, c) for fid, c, _ in cand["glyphs"]):
            if not (_confusion(o, l) and not cand["math"] and self._q8_context(content, cand, new)):
                work.flags["layer_untrusted"] += 1
                return None
        if cand["math"] and new.startswith("\\") and cand["end"] < len(content) and content[cand["end"]].isalpha():
            new += " "
        edit = {"type": "t4_cjk" if oc == "cjk" else "t3_char", "start": cand["start"], "end": cand["end"],
                "new": new, "ocr": cand["ocr_raw"], "layer": raw, "font": sorted(faces)[0],
                "units": (cand["i1"], cand["i2"], l)}
        if not cand["math"] and self._book_typo(content, cand, raw):
            if BOOK_TYPO_POLICY != "apply":
                work.flags["book_typo_kept_ocr"] += 1
                return None
            edit["book_typo"] = True
        return edit

    def _q8_context(self, content: str, cand: dict[str, Any], new: str) -> bool:
        s, e = cand["start"], cand["end"]
        while s > 0 and (content[s - 1].isalnum() or content[s - 1] == "_"):
            s -= 1
        while e < len(content) and (content[e].isalnum() or content[e] == "_"):
            e += 1
        word = content[s:cand["start"]] + new + content[cand["end"]:e]
        return _context_consistent(word, cand["start"] - s, new)

    def _emphasis(self, work: _Work, span: dict[str, Any]) -> list[dict[str, Any]]:
        """Markdown edits for one emphasis run (zero-width opener / closer inserts plus ``_`` escapes), or []
        with a flag."""
        content = work.element["content"]
        s, e, kind = span["start"], span["end"], span["kind"]
        text = content[s:e]
        line_start = content.rfind("\n", 0, s) + 1
        reason = None
        if work.index:
            reason = "emph_index"
        elif any(self.font_health(f) for f in span["fids"]):
            reason = "emph_untrusted"
        elif span["cover"] >= EMPHASIS_MAX_COVER:
            reason = "emph_whole"
        elif "\n" in text:
            reason = "emph_newline"
        elif kind == "italic" and all(len(w) == 1 for w in re.findall(r"[^\W\d_]+", text)):
            reason = "emph_math_like"  # "j = l", "x, y": variables, not emphasis
        elif any(ch in text for ch in "$\\<>") or (kind != "mono" and ("*" in text or "`" in text)):
            reason = "emph_unsafe"
        elif not content[line_start:s].strip() and _BLOCK_MARKER.match(text):
            reason = "emph_unsafe"  # an opener in front of a list / heading / quote / rule marker
        elif kind != "mono" and not (_flank_ok(content[s - 1] if s else "", text[0])
                                     and _flank_ok(content[e] if e < len(content) else "", text[-1])):
            reason = "emph_intraword"
        elif kind == "italic" and len(text) > EMPHASIS_MAX_ITALIC:
            reason = "emph_unsafe"
        elif kind != "mono" and (text.count("(") != text.count(")") or text.count("[") != text.count("]")):
            reason = "emph_unsafe"  # a run that would split a bracket pair
        if reason:
            work.flags[reason] += 1
            return []
        if kind == "mono":
            run = max((len(m) for m in re.findall(r"`+", text)), default=0)
            fence = "`" * (run + 1)
            pad = " " if text.startswith("`") or text.endswith("`") else ""
            opening, closing = fence + pad, pad + fence
        else:
            opening = closing = "**" if kind == "bold" else "*"
        group = id(span)
        out = [{"type": "emphasis", "start": s, "end": s, "new": opening, "ocr": text[:80], "layer": text[:80],
                "font": _font_of(span["fids"][0]), "style": kind, "marker": "open"}]
        if kind != "mono":
            for k, ch in enumerate(text):
                if ch == "_":
                    out.append({"type": "emphasis", "start": s + k, "end": s + k + 1, "new": "\\_",
                                "ocr": ch, "layer": ch, "font": "", "silent": True})
        out.append({"type": "emphasis", "start": e, "end": e, "new": closing, "ocr": "", "layer": "", "font": "",
                    "silent": True, "marker": "close"})
        for x in out:
            x["group"] = group
        return out

    def finish(self) -> dict[str, Any]:
        """Decide and apply all edits; returns the book summary."""
        applied = flagged = 0
        per_page: dict[int, Counter] = {}
        for work in self.works:
            record = work.record
            kinds: Counter = Counter()
            try:
                edits = []
                for e in work.edits:
                    if self.layer_gate(e["gate"]):
                        edits.append(e)
                    else:
                        work.flags["layer_untrusted"] += 1
                for cand in work.pending:
                    edit = self._decide(work, cand)
                    if edit is not None:
                        edits.append(edit)
                if EMPHASIS_TO_MARKDOWN:
                    math_spans = [(e["start"], e["end"]) for e in edits if e["type"] in ("t1_math_style", "t2_variable")]
                    for span in work.spans:
                        if any(a < span["end"] and span["start"] < b for a, b in math_spans):
                            work.flags["emph_math_like"] += 1  # the run holds a variable that is wrapped
                            continue
                        edits.extend(self._emphasis(work, span))
                kinds = _apply(work, edits)
            except Exception as exc:  # noqa: BLE001 - a bug must not lose the element
                record["layerfix_error"] = f"{type(exc).__name__}: {exc}"[:200]
            if work.flags:
                work.element["layerfix_flags"] = dict(sorted(work.flags.items()))
                k = sum(work.flags.values())
                record["layerfix_flagged"] = record.get("layerfix_flagged", 0) + k
                flagged += k
            n = sum(kinds.values())
            if n:
                record["layerfix_applied"] = record.get("layerfix_applied", 0) + n
                if kinds["emphasis"]:
                    record["layerfix_emphasis"] = record.get("layerfix_emphasis", 0) + kinds["emphasis"]
                applied += n
                per_page.setdefault(id(record), Counter()).update(kinds)
        emphasis_only = sum(1 for c in per_page.values() if set(c) == {"emphasis"})
        return {"applied": applied, "flagged": flagged, "pages_changed": len(per_page),
                "pages_emphasis_only": emphasis_only, "pages_char_math": len(per_page) - emphasis_only,
                "index_pages": self.index_pages, "fonts_untrusted": self.untrusted_fonts()[:50]}


# ----------------------------------------------------------------------------- helpers

_OPS = "=<>≤≥≠+-−×·±"
_BLOCK_MARKER = re.compile(r"(?:[-+*#>]|\d+[.)])(?:\s|$)|(?:-{3,}|={3,}|_{3,})\s*$")
_RIGHT_PUNCT = frozenset(",;:?!”’，。；：、")
_WS_RIGHT = frozenset(("", " ", "\n", " ", "　"))


def _eligible(element: dict[str, Any]) -> bool:
    return element.get("category") in ELIGIBLE and not element.get("category_ocr") \
        and isinstance(element.get("content"), str) and bool(element["content"])


def _nearest_alpha(glyphs: list[Glyph], order: list[int], n: int, step: int) -> Glyph | None:
    """The nearest alphabetic glyph on the same line, skipping punctuation and digits."""
    line = glyphs[order[n]].line
    m = n + step
    while 0 <= m < len(order):
        g = glyphs[order[m]]
        if g.line != line:
            return None
        if g.c.isalpha():
            return g
        m += step
    return None


def _word_alpha(glyphs: list[Glyph], order: list[int], n: int, step: int) -> Glyph | None:
    """The nearest letter inside the same word (punctuation skipped, no space-sized gap): ``e`` for ``i`` in
    ``i.e.``."""
    prev = glyphs[order[n]]
    gap_max = 0.25 * max(prev.box[3] - prev.box[1], 1e-6)
    m = n + step
    while 0 <= m < len(order):
        g = glyphs[order[m]]
        gap = g.box[0] - prev.box[2] if step > 0 else prev.box[0] - g.box[2]
        if g.line != prev.line or gap > gap_max:
            return None
        if g.c.isalpha():
            return g
        prev = g
        m += step
    return None


def _italic_word_after(glyphs: list[Glyph], order: list[int], n: int) -> bool:
    g = _nearest_alpha(glyphs, order, n, 1)
    return g is not None and "italic" in g.roles and "math_italic" not in g.roles


def _right_ok(content: str, end: int) -> bool:
    """What may follow a wrapped variable: space, CJK, sentence punctuation; ``.`` and ``)`` only before space or
    the end (not ``i.e.``), ``)`` only when it closes a ``(`` of the same line."""
    nxt = content[end] if end < len(content) else ""
    if nxt in _WS_RIGHT or nxt in _RIGHT_PUNCT or _CJK.match(nxt or " "):
        return True
    if nxt in ".)":
        after = content[end + 1] if end + 1 < len(content) else ""
        if after not in _WS_RIGHT or re.match(r"\.\s*[A-Za-z]\.", content[end:end + 5]):
            return False
        if nxt == ")":
            line = content[content.rfind("\n", 0, end) + 1:end]
            return line.count("(") > line.count(")")
        return True
    return False


def _flank_ok(neighbour: str, edge: str) -> bool:
    """Emphasis delimiters next to a character: whitespace / punctuation is fine; a letter neighbour only when it is
    not ASCII (CJK text) and the span edge is itself a letter; ``*`` / ``_`` never."""
    if not neighbour or not neighbour.isalnum():
        return neighbour not in ("*", "_")
    return not neighbour.isascii() and edge.isalnum()


def _crosses_math(content: str, a: int, b: int) -> bool:
    return "$" in content[a:b] or "\\" in content[a:b]


def _run_end(content: str, start: int, varlike: set[int]) -> int | None:
    """End of an ``x = a`` run that starts at an accepted variable, or None (then only the letter is wrapped).

    Operands are single variable-like letters (``varlike``: bounded, italic / math-italic in the layer) and numbers
    (decimals, thousands groups); operators are ``= < > ≤ ≥ ≠ + - × · ±`` separated from words; the run must end
    before a space, a punctuation mark or a CJK character, and never inside a ``1/2``, ``3:4`` or ``5%``."""
    n = len(content)
    pos, last, ops, expect_operand = start + 1, None, 0, False
    while pos < n:
        c = content[pos]
        if c == " ":
            pos += 1
            continue
        if not expect_operand:
            if c in _OPS and not _is_hyphen(content, pos):
                ops += 1
                expect_operand = True
                pos += 1
                continue
            break
        if c.isdigit():
            e = pos
            while e < n:
                if content[e].isdigit():
                    e += 1
                elif content[e] == "." and e + 1 < n and content[e + 1].isdigit():
                    e += 1
                elif content[e] == "," and re.match(r",\d{3}(?!\d)", content[e:e + 5]):
                    e += 4
                else:
                    break
            if e < n and content[e] in "/:%":
                return None
            last, pos, expect_operand = e, e, False
            continue
        if pos in varlike:
            last, pos, expect_operand = pos + 1, pos + 1, False
            continue
        break
    if not ops or last is None:
        return None
    after = content[last] if last < n else ""
    if after and not (after.isspace() or after in ",;.?!)，。；：、" or _CJK.match(after)):
        return None
    return last


def _is_hyphen(content: str, pos: int) -> bool:
    """A '-' between two letters or digits is a hyphen, not an operator."""
    return content[pos] == "-" and 0 < pos < len(content) - 1 and content[pos - 1].isalnum() \
        and content[pos + 1].isalnum()


def _latexify(text: str) -> str | None:
    """Prose run to LaTeX; None when it holds a non-ASCII character without a known command."""
    out = []
    for ch in text:
        if ch == "−":
            out.append("-")
        elif ch.isascii():
            out.append(ch)
        elif ch in INVERSE:
            out.append("\\" + INVERSE[ch] + " ")
        else:
            return None
    return "".join(out).rstrip()


def _remap(pos: int, edits: list[dict[str, Any]]) -> int:
    shift = 0
    for e in edits:
        if e["end"] <= pos:
            shift += len(e["new"]) - (e["end"] - e["start"])
        elif e["start"] < pos:
            return e["start"] + shift + len(e["new"])
    return pos + shift


_RANK = {"close": 0, "open": 1}


def _order(e: dict[str, Any]) -> tuple[int, int, int]:
    """Source order; at one offset closers come before openers, zero-width inserts before replacements."""
    return e["start"], e["end"], _RANK.get(e.get("marker"), 2)


def _select(work: _Work, edits: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Non-overlapping edits in source order; an emphasis run (markers and escapes) is kept or dropped whole."""
    edits = sorted(edits, key=_order)
    while True:
        kept: list[dict[str, Any]] = []
        dropped_groups: set[int] = set()
        for e in edits:
            if kept and e["start"] < kept[-1]["end"]:
                work.flags["overlap"] += 1
                if "group" in e:
                    dropped_groups.add(e["group"])
                continue
            kept.append(e)
        if not dropped_groups:
            return kept
        edits = [e for e in edits if e.get("group") not in dropped_groups]


def _emphasis_spans(spans: list[dict[str, Any]], kept: list[dict[str, Any]]) -> list[list[Any]]:
    return [[_remap(sp["start"], kept), _remap(sp["end"], kept), sp["kind"]] for sp in spans]


def _render(old: str, kept: list[dict[str, Any]]) -> str:
    new = old
    for e in reversed(kept):
        new = new[:e["start"]] + e["new"] + new[e["end"]:]
    return new


def _apply(work: _Work, edits: list[dict[str, Any]]) -> Counter:
    """Apply non-overlapping edits and validate. An element that fails validation is rebuilt greedily, edit by edit
    (an emphasis run counts as one edit), keeping only the edits that validate. Returns applied edits per type."""
    element = work.element
    old = element["content"]
    legacy = bool(work.spans) and not EMPHASIS_TO_MARKDOWN
    kept = _select(work, edits)
    new = _render(old, kept) if kept else old
    if kept and not _valid(old, new, kept):
        units: list[list[dict[str, Any]]] = []
        groups: dict[int, list[dict[str, Any]]] = {}
        for e in kept:
            if "group" in e:
                if e["group"] not in groups:
                    groups[e["group"]] = []
                    units.append(groups[e["group"]])
                groups[e["group"]].append(e)
            else:
                units.append([e])
        accepted: list[dict[str, Any]] = []
        for unit in units:
            trial = sorted(accepted + unit, key=_order)
            if _valid(old, _render(old, trial), trial):
                accepted = trial
            else:
                work.flags["validator_drop"] += 1
        kept = accepted
        new = _render(old, kept) if kept else old
    if not kept:
        if legacy:
            element["layerfix_emphasis"] = _emphasis_spans(work.spans, [])
        return Counter()
    element["content_ocr"] = old
    element["content"] = new
    shown = [e for e in kept if not e.get("silent")]
    element["layerfix"] = [
        {k: v for k, v in (("type", e["type"]), ("ocr", e["ocr"]), ("layer", e["layer"]), ("offset", e["start"]),
                           ("font", e["font"]), ("style", e.get("style")), ("book_typo", e.get("book_typo")))
         if v is not None}
        for e in shown[:MAX_RECORDED]]
    if len(shown) > MAX_RECORDED:
        element["layerfix_truncated"] = len(shown)
    if legacy:
        element["layerfix_emphasis"] = _emphasis_spans(work.spans, kept)
    return Counter(e["type"] for e in shown)


def _balance(text: str) -> int:
    return len(re.findall(r"(?<!\\)\{", text)) - len(re.findall(r"(?<!\\)\}", text))


def _strip_code_spans(t: str) -> str | None:
    """The line with each backtick code span replaced by ``C``; None when a backtick run is unpaired."""
    out: list[str] = []
    i, n = 0, len(t)
    while i < n:
        if t[i] != "`":
            out.append(t[i])
            i += 1
            continue
        j = i
        while j < n and t[j] == "`":
            j += 1
        fence = j - i
        k = j
        found = -1
        while k < n:
            if t[k] == "`":
                m = k
                while m < n and t[m] == "`":
                    m += 1
                if m - k == fence:
                    found = k
                    break
                k = m
            else:
                k += 1
        if found < 0:
            return None
        out.append("C")
        i = found + fence
    return "".join(out)


def _md_line_ok(line: str) -> bool:
    """Emphasis delimiters of one line pair up outside math and code spans (an approximation of CommonMark)."""
    t = SEGMENT.sub("M", line)
    t = re.sub(r"\\.", "E", t)
    t = _strip_code_spans(t)
    if t is None:
        return False
    t = re.sub(r"^\s*(?:[-+*]|\d+[.)])\s+", "", t)
    t = re.sub(r"^\s*#+\s", "", t)
    if t.count("**") % 2:
        return False
    return t.replace("**", "").count("*") % 2 == 0


def _markdown_ok(old: str, new: str, edits: list[dict[str, Any]]) -> bool:
    """Inserted markers pair within their line, outside code spans: every changed line whose OCR text was sane
    stays sane, and a line that was not sane gets no markers."""
    old_lines, new_lines = old.split("\n"), new.split("\n")
    if len(old_lines) != len(new_lines):
        return False
    marked = {old.count("\n", 0, e["start"]) for e in edits if e.get("marker")}
    for i, (ol, nl) in enumerate(zip(old_lines, new_lines)):
        if ol == nl or _md_line_ok(nl):
            continue
        if i in marked or _md_line_ok(ol):
            return False
    return True


def _valid(old: str, new: str, edits: list[dict[str, Any]]) -> bool:
    """LaTeX and Markdown safety: segments, braces, known commands, paired emphasis markers, and the folded text
    changes only as intended."""
    ou, ounk, oseg = tokenize(old)
    nu, nunk, nseg = tokenize(new)
    if nseg != oseg + sum(e.get("wraps", 0) for e in edits):
        return False
    if _balance(new) != _balance(old) or not set(nunk) <= set(ounk):
        return False
    if any(is_insane(c) and c not in "\n\t" for c in new) and not any(is_insane(c) and c not in "\n\t" for c in old):
        return False
    if any(e.get("marker") for e in edits) and not _markdown_ok(old, new, edits):
        return False
    expected = [u.base for u in ou]
    for e in sorted((e for e in edits if "units" in e), key=lambda e: -e["units"][0]):
        i1, i2, l = e["units"]
        expected[i1:i2] = list(l)
    return "".join(u.base for u in nu) == "".join(expected)
