"""Code-region restore from a born-digital text layer (MIT-licensed project file).

OCR garbles code (indentation lost, symbols misread, listings read as formulas). When the page has a
born-digital text layer (see ``layerclass``), code regions are detected from the layer and the OCR
elements that sit on them take the layer text instead. Fonts names alone are NOT trusted (a manual may
set its code in a bold serif face); the evidence combined is

* monospace: font flag / name, or
* near-uniform glyph advances (proportional fonts do not have them),
* a "code font": a family that is not the book's prose font, not italic or a math font, and whose sampled
  lines carry tokens that mathematics never uses (``;`` at the end, braces, quoted strings, ``==``, ``//``
  or ``%`` comments, keywords), together with code-like tokens on the line itself,
* consecutive lines forming a block (vertical gap rule; fragments of one row are merged), and
* code-like tokens (assignments, calls, ``;``, braces, indexing, keywords).

An OCR element is replaced only when every layer line inside its box belongs to a code region (so no prose
is dropped) and it does not look like pseudocode (math glyphs, math/italic fonts, LaTeX in an OCR
``algorithm``), which is rendered as an algorithm block instead.

Everything is in the displayed-page frame (``page.rect``, ``rotation_matrix`` applied), the same frame the
runner's OCR boxes are mapped into (``geometry.unrotate_bbox``), normalised to 0..1000.
"""

from __future__ import annotations

import re
import statistics
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, NamedTuple

import pymupdf

from .textlayer import MONO_FONT_RE, clean_text

# ------------------------------------------------------------------ constants

MONO_FLAG = 8
ITALIC_FLAG = 2
#: Name evidence for monospace; "Monotype" is a foundry, not a monospace face.
MONO_NAME_RE = re.compile(
    r"Courier|Consolas|Menlo|Lucida\s*Console|Source\s*Code|Inconsolata|Typewriter|CMTT|LMMono|"
    r"Cousine|Monaco|LetterGothic|OCR-?B|Mono(?!type)|Fixed(?:sys)?\b",
    re.IGNORECASE,
)
USE_MONO_FLAG = True  # tests switch the flag/name evidence off to prove the uniform-advance path
USE_MONO_NAME = True
MATH_FONT_RE = re.compile(
    r"\b(?:CM(?:MI|SY|EX|MIB)\d*|MSAM|MSBM|MTMI|MTSY|MTEX)|Math|Symbol|STIX|Euclid|Wingdings|Dingbats|"
    r"Mathematica|TeX|MathJax|Cambria|Italic|Oblique|Ital\b",
    re.IGNORECASE,
)
_SUBSET = re.compile(r"^[A-Z]{6}\+")
#: A style suffix: whole tokens after a separator (``-Bold``, ``,Italic``, `` BoldMT``), never a substring of
#: a family name (CMITT10, Bitstream).
_STYLE = re.compile(
    r"(?:[-,_ ](?:Bold|Italic|Oblique|Regular|Roman|Light|Medium|Semibold|Black|It|Bd|Book|Condensed|Narrow)+"
    r"(?:MT|PS)?)+$",
    re.IGNORECASE,
)
_CJK = re.compile(r"[㐀-鿿　-〿＀-￯]")
_CJK_RUN = re.compile(r"[㐀-鿿]{2,}")
_COMMENT = re.compile(r"%|//|#|/\*")

MONO_SHARE = 0.80
FONT_SHARE = 0.80
UNIFORM_MIN_ADVANCES = 6
UNIFORM_SHARE = 0.92
UNIFORM_TOLERANCE = 0.03
FONT_PATH_MIN_TOKENS = 2  # a line in a code font needs this many code tokens
GAP_FACTOR = 1.5  # max gap between consecutive code lines, in font sizes
MAX_LINE_SIZE_RATIO = 1.5
ROW_OVERLAP = 0.5  # fragments overlapping this share vertically are one row
ROW_MAX_GAP_CHARS = 40
LINE_IN_ELEMENT = 0.5
TABLE_COVER = 0.9
#: layer lines inside an element that are not code may be at most this share of its layer alnum.
MAX_NON_CODE_SHARE = 0.10
#: a display_formula keeps this share of its (cleaned) OCR alnum in the layer text.
FORMULA_TEXT_RATIO = 0.6
ELIGIBLE = frozenset({"display_formula", "algorithm", "text", "code", "table"})
MAX_INDENT = 40
BODY_SAMPLE_PAGES = 30
BODY_MIN_LINE = 20

_ASSIGN = re.compile(r"^\W{0,3}[A-Za-z_][\w.]*(?:\([^)]*\)|\[[^\]]*\])?\s*(?:[-+*/|&]|\.\*)?=(?!=)\s*\S")
_OPERATOR = re.compile(r"==|!=|<=|>=|\+=|-=|\*=|/=|->|&&|\|\||::|>>|<<|\+\+|--|\.\*|\.\^|~=")
_CALL = re.compile(r"\b[A-Za-z_]\w*\([^()]*\)")
_TERM = re.compile(r"[;{}]\s*$|^\s*[{}]")
_KEYWORD = re.compile(
    r"^\s*(?:(?:for|while|if|else|elseif|end|endif|function|return|int|char|void|double|float|long|unsigned|"
    r"struct|typedef|static|const|switch|case|do|try|catch|import|from|def|class|print|printf|disp)\b"
    r"|#\s*(?:include|define)\b|>>|%|//|/\*)"
)
#: tokens that mathematics never uses (evidence for a code FONT, not just for a code line)
_NON_MATH = re.compile(
    r";\s*$|[{}]|\"[^\"\n]+\"|=\s*'[^'\n]*'|\(\s*'[^'\n]*'|==|!=|\+\+|->|(?:^|\s)//|(?:^|\s)%\s?\S|"
    r"(?:^|\s)#\s?\S|\.\.\.\s*$"
)
NARROW = set("iljtfI1.,;:'!| ")
WIDE = set("mwMWNOQGDH@")
#: pseudocode / math glyphs (x and the plus-minus sign are ordinary code output and are not here)
_MATH_GLYPHS = re.compile("[\u2190-\u21ff\u2200-\u22ff\u2308-\u230b\u2211\u220f\u221a\u00ac\u03b1-\u03c9\u0391-\u03a9]")
_MATH_SYMBOLS = _MATH_GLYPHS
#: LaTeX that only pseudocode / mathematics uses. Comparison operators (`\le`), Greek letters, `\text` and `$..$`
#: wrapping are not here: the OCR often typesets plain MATLAB or C code as math.
_OCR_MATH = re.compile(
    r"\\(?:leftarrow|gets|rightarrow|to|lfloor|rfloor|lceil|rceil|land|lor|neg|forall|exists|infty|in|notin)\b"
)
PSEUDO_MATH_FONT_SHARE = 0.10


# ----------------------------------------------------------------- font helpers


def _strip_name(font: str) -> str:
    return _SUBSET.sub("", font or "")


def _family(font: str) -> str:
    return _STYLE.sub("", _strip_name(font)).lower()


def is_mono_span(font: str, flags: int) -> bool:
    return bool((USE_MONO_FLAG and flags & MONO_FLAG) or (USE_MONO_NAME and (MONO_NAME_RE.search(font or "")
                or MONO_FONT_RE.search(font or ""))))


def _code_part(text: str) -> str:
    """The part of a line before a comment marker."""
    m = _COMMENT.search(text)
    return text[:m.start()] if m else text


def _cjk_prose(text: str) -> bool:
    """A CJK run of 2+ characters before any comment marker: prose, whatever the font."""
    return bool(_CJK_RUN.search(_code_part(text)))


def token_score(text: str) -> int:
    """How many kinds of code-like token the line has (0 for prose-looking or CJK-heavy lines)."""
    s = text.strip()
    if not s:
        return 0
    cjk = len(_CJK.findall(s))
    if cjk > 0.3 * len(s):
        return 0
    score = 0
    score += bool(_ASSIGN.search(s))
    score += bool(_OPERATOR.search(s))
    score += bool(_CALL.search(s))
    score += bool(_TERM.search(s))
    score += bool(re.search(r"\b[A-Za-z_]\w*\[[^\]]+\]", s))
    score += bool(_KEYWORD.match(s))
    return score


def strong_token(text: str) -> bool:
    """A token that mathematics never uses (``;`` at the end, braces, quotes, ``==``, comments, keywords)."""
    s = text.strip()
    return bool(s) and (bool(_NON_MATH.search(s)) or bool(_KEYWORD.match(s)))


# -------------------------------------------------------------------- line model


@dataclass
class Line:
    text: str
    box: tuple[float, float, float, float]  # displayed coordinates, points
    first_x: float  # x of the first non-space glyph
    size: float
    fonts: Counter = field(default_factory=Counter)  # font name -> non-space chars
    mono_chars: int = 0
    math_chars: int = 0  # characters set in math or italic faces
    total: int = 0
    advances: list[float] = field(default_factory=list)
    adv_chars: list[str] = field(default_factory=list)
    space_advances: list[float] = field(default_factory=list)
    members: list["Line"] = field(default_factory=list)  # the fragments of a merged row
    evidence: str = ""  # of the region the row belongs to

    @property
    def dom_font(self) -> str:
        return self.fonts.most_common(1)[0][0] if self.fonts else ""

    @property
    def dom_share(self) -> float:
        return self.fonts.most_common(1)[0][1] / self.total if self.total else 0.0

    @property
    def mono_share(self) -> float:
        return self.mono_chars / self.total if self.total else 0.0

    @property
    def uniform(self) -> bool:
        return _uniform(self.advances)

    @property
    def parts(self) -> list["Line"]:
        return self.members or [self]


def _uniform(advances: list[float]) -> bool:
    if len(advances) < UNIFORM_MIN_ADVANCES:
        return False
    med = statistics.median(advances)
    if med <= 0:
        return False
    near = sum(1 for a in advances if abs(a - med) <= UNIFORM_TOLERANCE * med)
    return near >= UNIFORM_SHARE * len(advances)


def page_rawdict(page: pymupdf.Page) -> dict[str, Any]:
    """The one ``rawdict`` extraction of a page, shared by code restore and ``layerfix``."""
    return page.get_text("rawdict", flags=pymupdf.TEXTFLAGS_TEXT)


def page_lines(page: pymupdf.Page, data: dict[str, Any] | None = None) -> list[Line]:
    """Horizontal text lines of the page with font and advance evidence (displayed coordinates).

    ``data`` is the page's ``page_rawdict`` when the caller already has it (it is only read)."""
    matrix = page.rotation_matrix
    if data is None:
        data = page_rawdict(page)
    out: list[Line] = []
    for block in data.get("blocks", []):
        if block.get("type") != 0:
            continue
        for raw in block.get("lines", []):
            dx, dy = raw.get("dir", (1.0, 0.0))
            tx, ty = dx * matrix.a + dy * matrix.c, dx * matrix.b + dy * matrix.d
            if tx <= 0 or abs(ty) > 0.05 * tx:
                continue  # vertical / upside-down text is not handled
            line = Line("", (0.0, 0.0, 0.0, 0.0), 0.0, 0.0)
            text: list[str] = []
            rects: list[pymupdf.Rect] = []
            first_x: float | None = None
            for span in raw.get("spans", []):
                font, flags = span.get("font", ""), int(span.get("flags", 0))
                mono = is_mono_span(font, flags)
                mathish = bool(MATH_FONT_RE.search(font or "")) or bool(flags & ITALIC_FLAG)
                prev: tuple[str, float] | None = None
                for ch in span.get("chars", []):
                    c = " " if ch["c"] == "\xa0" else ch["c"]
                    ox = (pymupdf.Point(ch["origin"]) * matrix).x
                    if prev is not None and ox > prev[1]:
                        if prev[0] == " ":
                            line.space_advances.append(ox - prev[1])
                        if not _CJK.match(prev[0]):
                            line.advances.append(ox - prev[1])
                            line.adv_chars.append(prev[0])
                    prev = (c, ox)
                    text.append(c)
                    if c.isspace():
                        continue
                    rect = pymupdf.Rect(ch["bbox"]) * matrix
                    rect.normalize()
                    rects.append(rect)
                    line.total += 1
                    line.fonts[_strip_name(font)] += 1
                    line.mono_chars += 1 if mono else 0
                    line.math_chars += 1 if mathish else 0
                    if first_x is None:
                        first_x = rect.x0
                line.size = max(line.size, float(span.get("size", 0.0)))
            if not rects:
                continue
            line.box = (min(r.x0 for r in rects), min(r.y0 for r in rects),
                        max(r.x1 for r in rects), max(r.y1 for r in rects))
            line.first_x = first_x if first_x is not None else line.box[0]
            line.text = clean_text("".join(text)).rstrip()
            if line.text.strip():
                out.append(line)
    return out


def _v_overlap(a: tuple[float, ...], b: tuple[float, ...]) -> float:
    """Vertical overlap of two boxes as a share of the smaller height."""
    h = min(a[3], b[3]) - max(a[1], b[1])
    return max(h, 0.0) / max(min(a[3] - a[1], b[3] - b[1]), 1e-9)


def merge_row(parts: list[Line]) -> Line:
    """One row from fragments at the same height (trailing comment, tab gap, line-number column): the gaps
    become runs of spaces measured in the row's character unit."""
    parts = sorted(parts, key=lambda l: l.box[0])
    if len(parts) == 1:
        return parts[0]
    spaces = [a for l in parts for a in l.space_advances]
    mono = sum(l.mono_chars for l in parts) >= 0.8 * max(sum(l.total for l in parts), 1)
    size = max(l.size for l in parts)
    unit = statistics.median(spaces) if spaces else (0.6 if mono else 0.5) * size
    text = parts[0].text
    for prev, nxt in zip(parts, parts[1:]):
        pad = max(1, int(round((nxt.box[0] - prev.box[2]) / unit))) if unit > 0 else 1
        text += " " * pad + nxt.text.strip()
    row = Line(text, (min(l.box[0] for l in parts), min(l.box[1] for l in parts),
                      max(l.box[2] for l in parts), max(l.box[3] for l in parts)), parts[0].first_x, size)
    for l in parts:
        row.fonts.update(l.fonts)
        row.mono_chars += l.mono_chars
        row.math_chars += l.math_chars
        row.total += l.total
        row.advances += l.advances
        row.adv_chars += l.adv_chars
        row.space_advances += l.space_advances
    row.members = [m for l in parts for m in l.parts]
    return row


# ----------------------------------------------------------- book-level fonts


def _prose_like(line: Line) -> bool:
    s = line.text.strip()
    if len(s) < BODY_MIN_LINE or token_score(s) > 0:
        return False
    letters = sum(1 for c in s if c.isalpha())
    return letters >= 0.6 * len(s)


class BookFonts(NamedTuple):
    body: frozenset[str]  # families of the prose
    code: frozenset[str]  # non-body, non-mono families that are used for code in this book
    mono_body: bool = False  # the prose itself is set in a monospace face: no code/prose contrast


CODE_FONT_MIN_LINES = 5
#: share of a family's sampled lines that carry a token mathematics never uses
CODE_FONT_TOKEN_SHARE = 0.10
CODE_FONT_MAX_MATH_SHARE = 0.10  # share of the family's lines with mathematical symbols
MONO_BODY_FACTOR = 4.0


def book_fonts(doc: pymupdf.Document) -> BookFonts:
    """Prose families and code families of the book, from sampled born-digital pages.

    Pages with a fake text layer (invisible OCR, text under a scan) are not sampled. A non-body family is a
    code font only when its lines carry tokens mathematics never uses and few carry math symbols: formulas
    set in a different face than the prose must not read as code."""
    from .layerclass import safe_class

    count = doc.page_count
    empty = BookFonts(frozenset(), frozenset())
    if count == 0:
        return empty
    step = max(1, count // BODY_SAMPLE_PAGES)
    prose_mono: Counter = Counter()
    prose_prop: Counter = Counter()
    lines_by_font: dict[str, list[Line]] = {}
    for index in range(0, count, step):
        page = doc[index]
        if safe_class(page) != "born_digital":
            continue
        try:
            lines = page_lines(page)
        except Exception:  # noqa: BLE001
            continue
        for line in lines:
            if line.dom_share < FONT_SHARE:
                continue
            family = _family(line.dom_font)
            if _prose_like(line):
                (prose_mono if line.mono_share >= MONO_SHARE else prose_prop)[family] += line.total
            lines_by_font.setdefault(family, []).append(line)
    if not prose_mono and not prose_prop:
        return empty
    mono_body = sum(prose_mono.values()) > MONO_BODY_FACTOR * max(sum(prose_prop.values()), 1)
    fam = prose_mono if mono_body else prose_prop
    top = fam.most_common(1)[0][1]
    body = frozenset(f for f, n in fam.items() if n >= 0.35 * top)
    code = set()
    if not mono_body:
        for family, lines in lines_by_font.items():
            if family in body or len(lines) < CODE_FONT_MIN_LINES:
                continue
            if MATH_FONT_RE.search(lines[0].dom_font) or sum(l.mono_chars for l in lines) > 0.5 * sum(l.total for l in lines):
                continue
            tokens = sum(1 for l in lines if strong_token(l.text))
            math = sum(1 for l in lines if _MATH_SYMBOLS.search(l.text))
            if tokens >= CODE_FONT_TOKEN_SHARE * len(lines) and math <= CODE_FONT_MAX_MATH_SHARE * len(lines):
                code.add(family)
    return BookFonts(body, frozenset(code), mono_body)


# ----------------------------------------------------------------------- regions


@dataclass
class Region:
    lines: list[Line]  # rows (fragments of one row merged)
    evidence: str  # mono | uniform | font
    box: tuple[float, float, float, float]

    @property
    def text(self) -> str:
        return region_text(self.lines)


def region_text(lines: list[Line]) -> str:
    """Layer text with line breaks and leading indentation (from the x position of the first glyph)."""
    left = min(l.first_x for l in lines)
    spaces = [a for l in lines for a in l.space_advances]
    mono = sum(l.mono_chars for l in lines) >= 0.8 * max(sum(l.total for l in lines), 1)
    size = statistics.median(l.size for l in lines)
    unit = statistics.median(spaces) if spaces else (0.6 if mono else 0.5) * size
    rows: list[str] = []
    pitch = statistics.median([b.box[1] - a.box[1] for a, b in zip(lines, lines[1:]) if b.box[1] > a.box[1]] or [0.0])
    prev: Line | None = None
    for l in lines:
        if prev is not None and pitch > 0 and l.box[1] - prev.box[1] > 1.6 * pitch:
            rows.append("")  # a blank source line between two code lines
        prev = l
        body = l.text.lstrip()
        own = len(l.text) - len(body)
        extra = max(0, min(MAX_INDENT, int(round((l.first_x - left) / unit)) if unit > 0 else 0))
        rows.append(" " * max(own, extra) + body)
    return "\n".join(rows)


def _differs(line: Line, fonts: BookFonts) -> bool:
    """The line is set in one of the book's code fonts (which differs from the prose font)."""
    return line.dom_share >= FONT_SHARE and _family(line.dom_font) in fonts.code


def _pooled_uniform(lines: list[Line]) -> bool:
    adv = [a for l in lines for a in l.advances]
    chars = {c for l in lines for c in l.adv_chars}
    return _uniform(adv) and bool(chars & NARROW) and bool(chars & WIDE)


def _kind(line: Line, fonts: BookFonts) -> str | None:
    """``strong:<evidence>`` for a code line, ``weak`` for a line that may extend a font-based region."""
    if line.dom_share >= FONT_SHARE and _family(line.dom_font) in fonts.body:
        return None  # set in the book's prose face: never code (also keeps a monospace book's prose out)
    if not fonts.mono_body and line.mono_share >= MONO_SHARE:
        return "strong:mono"
    if _cjk_prose(line.text):
        return None  # a CJK sentence in a code font: prose
    if (not fonts.mono_body and line.uniform and len(line.text.strip()) >= UNIFORM_MIN_ADVANCES + 1
            and not _CJK.search(line.text)):
        return "strong:uniform"
    differs = _differs(line, fonts)
    if differs and token_score(line.text) >= FONT_PATH_MIN_TOKENS:
        return "strong:font"
    if differs:
        return "weak"
    return None


def find_regions(lines: list[Line], fonts: BookFonts) -> list[Region]:
    cand = []
    for line in lines:
        kind = _kind(line, fonts)
        if kind:
            cand.append((line, kind))
    cand.sort(key=lambda t: (t[0].box[1], t[0].box[0]))
    groups: list[list[tuple[Line, str]]] = []
    for line, kind in cand:
        best, best_gap = None, None
        for g in groups:
            size = max(line.size, 1.0)
            fonts_in = {l.dom_font for l, k in g if k != "weak"}
            if kind == "weak" and line.dom_font not in fonts_in:
                continue
            # a fragment of a row already in the group (trailing comment, tab gap): same height, to the side
            mate = next((l for l, _ in g if _v_overlap(l.box, line.box) > ROW_OVERLAP
                         and (line.box[0] >= l.box[2] - 1 or line.box[2] <= l.box[0] + 1)
                         and min(abs(line.box[0] - l.box[2]), abs(l.box[0] - line.box[2])) <= ROW_MAX_GAP_CHARS * 0.5 * size),
                        None)
            if mate is not None:
                best, best_gap = g, -1e9
                break
            last = max((l for l, _ in g), key=lambda l: l.box[3])
            gap = line.box[1] - last.box[3]
            size = max(line.size, last.size, 1.0)
            if not -0.3 * size <= gap <= GAP_FACTOR * size:
                continue
            if min(line.box[2], max(x[0].box[2] for x in g)) - max(line.box[0], min(x[0].box[0] for x in g)) <= 0:
                continue
            if max(line.size, last.size) > MAX_LINE_SIZE_RATIO * max(min(line.size, last.size), 1.0):
                continue
            if best_gap is None or gap < best_gap:
                best, best_gap = g, gap
        if best is not None:
            best.append((line, kind))
        else:
            groups.append([(line, kind)])
    regions = []
    for g in groups:
        strong = [(l, k) for l, k in g if k != "weak"]
        if not strong:
            continue
        # fragments at one height become one row
        clusters: list[list[Line]] = []
        for l, _ in sorted(g, key=lambda t: (t[0].box[1], t[0].box[0])):
            for c in clusters:
                if _v_overlap((min(x.box[0] for x in c), min(x.box[1] for x in c),
                               max(x.box[2] for x in c), max(x.box[3] for x in c)), l.box) > ROW_OVERLAP:
                    c.append(l)
                    break
            else:
                clusters.append([l])
        rows = [merge_row(c) for c in clusters]
        kinds = Counter(k.split(":")[1] for _, k in strong)
        ev = kinds.most_common(1)[0][0]
        tokens = sum(1 for l in rows if token_score(l.text) >= 1)
        if ev == "mono":
            ok = len(rows) >= 2 or tokens >= 1
        elif ev == "uniform":
            ok = len(rows) >= 2 and _pooled_uniform(rows)
        else:
            ok = True
        if ok:
            box = (min(l.box[0] for l in rows), min(l.box[1] for l in rows),
                   max(l.box[2] for l in rows), max(l.box[3] for l in rows))
            for r in rows:
                r.evidence = ev
            regions.append(Region(rows, ev, box))
    return regions


def find_code_regions(page: pymupdf.Page, fonts: BookFonts) -> list[Region]:
    return find_regions(page_lines(page), fonts)


# -------------------------------------------------------------- element replacement


def _norm(box: tuple[float, float, float, float], rect: pymupdf.Rect) -> list[float]:
    w, h = max(rect.width, 1e-6), max(rect.height, 1e-6)
    return [(box[0] - rect.x0) / w * 1000.0, (box[1] - rect.y0) / h * 1000.0,
            (box[2] - rect.x0) / w * 1000.0, (box[3] - rect.y0) / h * 1000.0]


def _inter(a: list[float], b: list[float]) -> float:
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    return w * h if w > 0 and h > 0 else 0.0


def _cover(element: list[float], region: list[float]) -> float:
    """Share of the element's height inside the region, 0 when they hardly overlap horizontally."""
    wx = min(element[2], region[2]) - max(element[0], region[0])
    if wx <= 0.5 * max(min(element[2] - element[0], region[2] - region[0]), 1e-9):
        return 0.0
    hy = min(element[3], region[3]) - max(element[1], region[1])
    return max(hy, 0.0) / max(element[3] - element[1], 1e-9)


def _area(a: list[float]) -> float:
    return max(a[2] - a[0], 0.0) * max(a[3] - a[1], 0.0)


def _alnum(text: str) -> int:
    return sum(1 for c in text if c.isalnum())


_WRAP = re.compile(r"\\(?:text|mathrm|mathtt|textbf|textit|texttt|mathbf|mathit|operatorname)\s*\{([^{}]*)\}")


def _ocr_alnum(text: str) -> int:
    """Alphanumeric count of OCR LaTeX without control words (``\\frac``, ``\\quad``) and with ``\\text{..}``
    unwrapped."""
    t = _WRAP.sub(r"\1", text)
    t = re.sub(r"\\(?:begin|end)\s*\{[^{}]*\}", "", t)
    return _alnum(re.sub(r"\\[A-Za-z]+", "", t))


def _pseudocode(rows: list[Line], element: dict[str, Any]) -> bool:
    """The layer lines (or the OCR) read as pseudocode / mathematics, which is rendered as an algorithm."""
    if any(_MATH_GLYPHS.search(_code_part(r.text)) for r in rows):
        return True
    if all(r.evidence != "mono" for r in rows):
        total = sum(r.total for r in rows)
        if total and sum(r.math_chars for r in rows) >= PSEUDO_MATH_FONT_SHARE * total:
            return True
    return element.get("category") == "algorithm" and bool(_OCR_MATH.search(element.get("content") or ""))


class RestoreResult(NamedTuple):
    replaced: int  # OCR elements replaced
    regions: int  # code regions found on the page
    skipped: int  # elements left alone because they read as pseudocode


def restore_code(page: pymupdf.Page, elements: list[dict[str, Any]], fonts: BookFonts,
                 data: dict[str, Any] | None = None) -> RestoreResult:
    """Replace OCR elements lying on code regions of ``page`` in place.

    ``elements`` carry norm1000 boxes in the frame of ``page.rect``. A replaced element gets category
    ``code``, the layer text as content, and keeps the OCR text in ``content_ocr`` (plus ``category_ocr``).
    Consecutive replaced elements of one region become one code element. An element is replaced only if all
    layer lines inside its box belong to code regions (at most 10 % of its layer alnum may be anything else)
    and it does not read as pseudocode (then it gets ``code_restore_skipped: "pseudocode"``).
    """
    candidates = [(n, e) for n, e in enumerate(elements) if e.get("category") in ELIGIBLE and e.get("bbox") is not None]
    if not candidates:
        return RestoreResult(0, 0, 0)
    lines = page_lines(page, data)
    regions = find_regions(lines, fonts)
    if not regions:
        return RestoreResult(0, 0, 0)
    rect = page.rect
    in_region = {id(p) for r in regions for row in r.lines for p in row.parts}
    others = [l for l in lines if id(l) not in in_region]
    boxes = [[float(v) for v in e["bbox"]] for _, e in candidates]
    owned: dict[int, list[tuple[Line, int]]] = {}
    for ri, region in enumerate(regions):
        for row in region.lines:
            lbox = _norm(row.box, rect)
            best, best_cover, best_area = None, 0.0, 0.0
            for i, ebox in enumerate(boxes):
                cover = _inter(lbox, ebox) / max(_area(lbox), 1e-9)
                if cover >= LINE_IN_ELEMENT and (best is None or cover > best_cover + 1e-6
                                                 or (abs(cover - best_cover) <= 1e-6 and _area(ebox) < best_area)):
                    best, best_cover, best_area = i, cover, _area(ebox)
            if best is not None:
                owned.setdefault(best, []).append((row, ri))
    replaced = skipped = 0
    chosen: list[tuple[int, list[Line], set[int]]] = []  # (candidate index, rows, region indices)
    for i in sorted(owned):
        n, e = candidates[i]
        ebox = boxes[i]
        rows = [r for r, _ in owned[i]]
        layer = sum(_alnum(r.text) for r in rows)
        stray = sum(_alnum(l.text) for l in others if _inter(_norm(l.box, rect), ebox) / max(_area(_norm(l.box, rect)), 1e-9) >= LINE_IN_ELEMENT)
        if layer == 0 or stray > MAX_NON_CODE_SHARE * (layer + stray):
            continue  # prose or something else shares the element: keep the OCR
        if e["category"] == "table":
            union = _norm((min(r.box[0] for r in rows), min(r.box[1] for r in rows),
                           max(r.box[2] for r in rows), max(r.box[3] for r in rows)), rect)
            if _cover(ebox, union) < TABLE_COVER:
                continue
        if e["category"] == "display_formula" and layer < FORMULA_TEXT_RATIO * _ocr_alnum(e.get("content") or ""):
            continue  # the layer lines are only part of the formula the OCR read
        if _pseudocode(rows, e):
            e["code_restore_skipped"] = "pseudocode"
            skipped += 1
            continue
        chosen.append((i, rows, {ri for _, ri in owned[i]}))
    # consecutive chosen elements of one region are one listing
    groups: list[list[tuple[int, list[Line], set[int]]]] = []
    for item in chosen:
        if groups and candidates[groups[-1][-1][0]][0] + 1 == candidates[item[0]][0] \
                and groups[-1][-1][2] & item[2]:
            groups[-1].append(item)
        else:
            groups.append([item])
    drop: set[int] = set()
    for group in groups:
        n0, first = candidates[group[0][0]]
        rows = sorted({id(r): r for _, rs, _ in group for r in rs}.values(), key=lambda r: (r.box[1], r.box[0]))
        olds = [candidates[i][1].get("content") or "" for i, _, _ in group]
        first["category_ocr"] = first["category"]
        first["content_ocr"] = "\n".join(olds)
        first["category"] = "code"
        first["content"] = region_text(rows)
        if len(group) > 1:
            xs = [boxes[i] for i, _, _ in group]
            first["bbox"] = [round(min(b[0] for b in xs), 1), round(min(b[1] for b in xs), 1),
                             round(max(b[2] for b in xs), 1), round(max(b[3] for b in xs), 1)]
            drop.update(id(candidates[i][1]) for i, _, _ in group[1:])
        replaced += len(group)
    if drop:
        elements[:] = [e for e in elements if id(e) not in drop]
    return RestoreResult(replaced, len(regions), skipped)
