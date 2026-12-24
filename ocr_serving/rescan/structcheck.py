"""Structural check of OCR formulas against a born-digital text layer (MIT-licensed project file).

Runs at assembly time after layerfix, on ``display_formula`` and ``table`` elements of
born-digital OCR pages. The glyphs inside an element box (``layerfix`` glyphs with baseline ``oy`` and font
``size``) and the thin painted rules of the page (``get_bboxlog``) give the printed structure: rows (the stack
depth at one x position), a cell grid, fraction bars with stacked parts, and letter / glyph counts. The OCR LaTeX
(or table HTML) gives its own: row separators, environments, fractions, stacks and counts. Classes:

* ``ok``
* ``truncated``          the layer has many more letters / glyphs than the OCR (or more grid columns)
* ``flattened_matrix``   a bracketed grid whose rows the OCR lost, or a bracketed grid set on one line
* ``lost_rows``          more stacked rows than the OCR LaTeX can explain
* ``flattened_fraction`` a fraction bar with stacked parts and no fraction in the OCR
* ``lost_linebreak``     a one-line LaTeX for a display the book breaks over lines (minor: not counted)
* ``unchecked``          no usable layer (no / unmapped / Type3 glyphs); never falls back to the height heuristic
* ``unchecked_cost``     the page's vector content is too large to read its rules cheaply

Severe classes are the first four for display formulas and ``truncated`` for tables. A Paddle
``structure_issue`` (a manual flag, e.g. a table ``matrix_flattened``) counts as severe too, whatever the class;
it is never re-recognised, so it stays
severe and keeps its crop.

Before classifying, prose lines that a loose OCR box clipped are removed from the element's layer glyphs
(``clean_glyphs``: a row whose baseline run continues beyond the box, or a long letters-only run in the page's prose
face); the cleaned layer serves both the trigger and the gate.

Repair: ``structfix`` crop re-recognises severe formulas offline (at most two rounds of
MinerU / Ovis variants) and archives every candidate with its compile result in ``raw/vendor/structfix/results.json``.
Assembly consumes them deterministically: a candidate may replace the OCR content only if this check finds no severe
class against the same layer glyphs (a merged-crop candidate: against the union of the merged boxes) AND its compile
check passed, and it is clean and keeps the original's content (``candidate_verdict``: well-formed, no loop, no
over-generation, at least ``KEEP_SHARE`` of the original's distinct tokens, no added prose or text rows, no lost
arrow / relation / arrow condition). Among passing candidates MinerU wins, then Ovis formula, then Ovis structured, then the earlier round;
with none the original stays (``structfix {rounds, accepted: false}``). Severe elements get a ``crop`` reference (the
importer renders it for human readers) only while the original is kept; an accepted candidate drops it.
Sticky repair: an element that an earlier assembly repaired carries a durable ``accepted_by`` mark
on its stored item (stamped by assembly, never by the offline gate, so a regate cannot create it). When its original
now checks non-severe, the repair is kept only if a stored candidate still passes the full gate under the current
view: the previously accepted one first, else the best other passing one; with none passing the OCR original is
kept (a verified repair can be undone by a changed view). Nothing is re-run. A non-severe element without the mark
is never repaired. Stored gate verdicts are never trusted at assembly: every candidate is gated live.
Neighbours whose text a merged candidate absorbed get ``absorbed_into`` and lose their crop / structfix records.

Scanned / OCR-layer pages: a box-height heuristic is recorded (``height_suspect``) and never counted.

All boxes are norm1000 in the displayed frame (``page.rect``), the frame of ``ocr_pages.json``.
"""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections import Counter
from difflib import SequenceMatcher
import hashlib
import re
import statistics
from typing import Any
import unicodedata

import pymupdf

# ------------------------------------------------------------------------------------------------ policy

TARGETS = frozenset({"display_formula", "table"})
SEVERE = {"display_formula": frozenset({"truncated", "flattened_matrix", "lost_rows", "flattened_fraction"}),
          "table": frozenset({"truncated"})}
#: a candidate that the check puts in one of these classes may replace the OCR content
ACCEPTABLE = frozenset({"ok", "lost_linebreak"})
#: a book whose unresolved severe pages exceed this share defaults to the original PDF
SEVERE_SHARE_MAX = 0.02
#: the threshold applies only to books with at least this many severe
#: pages after the fix
SEVERE_PAGE_FLOOR = 3
#: cost guard: pages whose content streams (page + form XObjects) exceed this many bytes are not read for rules
#: (get_bboxlog grows with them: about 1.5 s for 33 MB of content)
RULES_MAX_BYTES = 8_000_000
#: element crop for readers and for structfix: padding share of the box (min 2 norm1000 units), render dpi
CROP_PAD = 0.03
CROP_DPI = 200
#: candidate preference (then the earlier round)
FAMILY_RANK = {"mineru": 0, "ovis_formula": 1, "ovis_structured": 2}
#: scan heuristic (record only): a box taller than this many expected lines
HEIGHT_ALPHA = 1.5
HEIGHT_BETA = 0.8


# ------------------------------------------------------------------------------------------------ layer input


class G:
    """One layer glyph for the structure check (norm1000; ``s`` = font size in norm1000-y units)."""

    __slots__ = ("c", "x0", "y0", "x1", "y1", "oy", "s", "font", "cx", "tall")

    def __init__(self, c, x0, y0, x1, y1, oy, s, font):
        self.c, self.x0, self.y0, self.x1, self.y1, self.oy, self.s, self.font = c, x0, y0, x1, y1, oy, s, font
        self.cx = (x0 + x1) / 2
        self.tall = False


def to_glyphs(layer_glyphs: list[Any]) -> list[G]:
    """``layerfix`` glyphs (with ``oy`` / ``size``) -> check glyphs. Letters of privately encoded symbol fonts are
    not letters; text painted twice (a bold or shadow effect) counts once."""
    out: list[G] = []
    seen: set[tuple] = set()
    symcache: dict[str, bool] = {}
    for g in layer_glyphs:
        if g.oy is None or g.size is None:
            continue
        c = g.c
        if c.isspace():
            continue
        font = g.fid or g.font or ""
        sym = symcache.get(font)
        if sym is None:
            sym = symcache[font] = bool(SYMFONT_RE.search(font))
        if sym and c.isalnum() and c.isascii():
            c = "▪"
        x0, y0, x1, y1 = g.box
        key = (c, round(x0 * 1.25), round(g.oy * 1.25))
        if key in seen:
            continue
        seen.add(key)
        out.append(G(c, x0, y0, x1, y1, g.oy, g.size, font))
    return out


def content_bytes(page: pymupdf.Page) -> int:
    """Size of the page's content streams plus its form XObjects (cheap: no stream is decoded)."""
    total = len(page.read_contents())
    doc = page.parent
    for xref, *_ in page.get_xobjects():
        try:
            length = doc.xref_get_key(xref, "Length")
            if length[0] == "int":
                total += int(length[1])
        except Exception:  # noqa: BLE001 - a broken xref only loses its size
            continue
    return total


def page_rules(page: pymupdf.Page, max_bytes: int = RULES_MAX_BYTES) -> list[tuple[float, float, float, float]] | None:
    """Thin horizontal rules of the page that may be fraction bars (norm1000, displayed frame); ``None`` when the
    page is too heavy to read (cost guard). Paths and 1-pixel image masks (MathType / Word bars) count; a rule
    meeting a vertical stroke (box, bracket, grid) or with a small path at one end (drawn radical, arrowhead) not."""
    if content_bytes(page) > max_bytes:
        return None
    m = page.rotation_matrix
    ident = (m.a, m.b, m.c, m.d, m.e, m.f) == (1.0, 0.0, 0.0, 1.0, 0.0, 0.0)
    rect = page.rect
    rx, ry = rect.x0, rect.y0
    sx, sy = 1000.0 / max(rect.width, 1e-6), 1000.0 / max(rect.height, 1e-6)
    verts: list[pymupdf.Rect] = []
    blobs: list[pymupdf.Rect] = []
    raw: list[pymupdf.Rect] = []
    for kind, bb in page.get_bboxlog():
        if not (kind.endswith("path") or kind in ("fill-imgmask", "fill-image")):
            continue
        r = pymupdf.Rect(bb)
        w, h = r.width, r.height
        if h < 1.3 and w > 2.0 and w > 3 * h:
            raw.append(r)
        elif w < 1.3 and h > 2.0 and h > 3 * w:
            verts.append(r + (-0.6, -0.6, 0.6, 0.6))
        elif w < 40 and h < 40:
            blobs.append(r + (-0.8, -0.8, 0.8, 0.8))
    bars = []
    for r in raw:
        if any(v.y0 <= r.y1 and v.y1 >= r.y0 and v.x1 >= r.x0 - 0.6 and v.x0 <= r.x1 + 0.6 for v in verts):
            continue
        ym = (r.y0 + r.y1) / 2
        if any(b.y0 <= ym <= b.y1 and (b.x0 <= r.x0 <= b.x1 or b.x0 <= r.x1 <= b.x1) for b in blobs):
            continue
        if not ident:
            r = r * m
        bars.append(((r.x0 - rx) * sx, (r.y0 - ry) * sy, (r.x1 - rx) * sx, (r.y1 - ry) * sy))
    return bars


def assign(glyphs: list[G], boxes: list[list[float] | None], pad: float = 1.0) -> list[list[int]]:
    """Glyph indices per element box: centre inside the padded box; the smallest box wins (as layerfix.assign)."""
    per: list[list[int]] = [[] for _ in boxes]
    live = [(i, b, max(b[2] - b[0], 0) * max(b[3] - b[1], 0)) for i, b in enumerate(boxes) if b is not None]
    for n, g in enumerate(glyphs):
        cx, cy = g.cx, (g.y0 + g.y1) / 2
        best = None
        for i, b, area in live:
            if b[0] - pad <= cx <= b[2] + pad and b[1] - pad <= cy <= b[3] + pad:
                if best is None or area < best[1]:
                    best = (i, area)
        if best is not None:
            per[best[0]].append(n)
    return per


# ------------------------------------------------------------------ LaTeX structure

MATRIX_ENVS = {"matrix", "pmatrix", "bmatrix", "Bmatrix", "vmatrix", "Vmatrix", "smallmatrix", "array", "tabular",
               "cases", "dcases", "rcases", "subarray"}
MULTI_ENVS = {"aligned", "align", "align*", "alignedat", "gathered", "gather", "gather*", "split", "eqnarray",
              "eqnarray*", "multline", "multline*", "flalign", "flalign*", "CD"}
FRAC_RE = re.compile(r"\\(?:[dtc]?frac|over(?![a-zA-Z])|genfrac|cfrac)")
STACK_RE = re.compile(r"\\(?:d?binom|choose|atop|brack|brace)(?![a-zA-Z])")
OSTACK_RE = re.compile(r"\\(?:x(?:right|left|leftright|Right|Left)(?:arrow|harpoons?|rightharpoons|leftharpoons)|"
                       r"xrightleftharpoons|xlongequal|overset|underset|stackrel|overbrace|underbrace|substack|"
                       r"overline|underline|overrightarrow|overleftarrow|widehat|sideset)")
LIMWORD_RE = re.compile(r"\\(?:lim|limsup|liminf|max|min|sup|inf|argmax|argmin|det)\s*(?:\\limits)?\s*_")
ROWSEP_RE = re.compile(r"\\\\|\\cr(?![a-zA-Z])|\\newline(?![a-zA-Z])")
ENV_RE = re.compile(r"\\begin\{([^}]*)\}")
GREEK = set("alpha beta gamma delta epsilon varepsilon zeta eta theta vartheta iota kappa varkappa lambda mu nu xi "
            "pi varpi rho varrho sigma varsigma tau upsilon phi varphi chi psi omega Gamma Delta Theta Lambda Xi Pi "
            "Sigma Upsilon Phi Psi Omega ell hbar imath jmath aleph beth wp Re Im eth digamma varGamma varDelta "
            "varTheta varLambda varXi varPi varSigma varUpsilon varPhi varPsi varOmega".split())
FUNCS = set("sin cos tan cot sec csc sinh cosh tanh coth arcsin arccos arctan log ln lg exp lim limsup liminf max "
            "min sup inf det dim ker deg arg gcd hom Pr mod bmod pmod tr rank sgn".split())
BIGOPS = set("sum prod coprod int iint iiint oint bigcup bigcap bigoplus bigotimes bigvee bigwedge bigsqcup "
             "bigodot biguplus lim limsup liminf max min sup inf".split())
_CJK_RE = re.compile(r"[\u3400-\u9fff\uf900-\ufaff]")
EQNUM_RE = re.compile(r"^[\(（\[]\s*[\dA-Za-z一-龥]+(?:[.\-–·][\dA-Za-z]+)*['′*]?\s*[\)）\]]$")


def strip_math(s: str) -> str:
    s = s.strip()
    for a, b in (("$$", "$$"), ("\\[", "\\]"), ("$", "$")):
        if s.startswith(a) and s.endswith(b) and len(s) >= len(a) + len(b):
            return s[len(a):len(s) - len(b)].strip()
    return s


def latex_alnum(s: str) -> int:
    n = 0
    s = re.sub(r"\\(?:begin|end)\{[^}]*\}(?:\{[^}]*\})?", " ", s)
    s = re.sub(r"\\tag\*?\{[^}]*\}", " ", s)
    s = re.sub(r"\\(?:[hv]space|rule|kern|mkern|hskip|vskip)\*?\{[^}]*\}", " ", s)
    s = re.sub(r"\\\\\[[^\]]*\]", " ", s)
    for m in re.finditer(r"\\([a-zA-Z]+)|\\.|(.)", s):
        cmd, ch = m.group(1), m.group(2)
        if cmd is not None:
            if cmd in GREEK:
                n += 1
            elif cmd in FUNCS:
                n += len(cmd)
        elif ch is not None and ch.isalnum():
            n += 1
    return n


def table_struct(content: str) -> dict[str, Any]:
    rows = re.findall(r"<tr[^>]*>(.*?)</tr>", content, re.S)
    cells = [len(re.findall(r"<t[dh][^>]*>", r)) for r in rows]
    lines = sum(1 + max([c.count("<br") for c in re.findall(r"<t[dh][^>]*>(.*?)</t[dh]>", r, re.S)] or [0]) for r in rows)
    text = re.sub(r"<[^>]+>", " ", content)
    lx = latex_struct(text)
    al = [ch for ch in text if ch.isalnum()]
    lx.update(numeric=sum(1 for ch in al if ch.isdigit()) / max(len(al), 1),
              nglyph=sum(1 for ch in text if not ch.isspace()), table=True, rows=max(lines, 1), matrix_env=True, max_amp=max(cells, default=1) - 1,
              alnum=sum(1 for ch in text if ch.isalnum()))
    return lx


STRUCT_CMDS = set("begin end frac dfrac tfrac cfrac left right big Big bigg Bigg bigl bigr Bigl Bigr biggl biggr "
                  "Biggl Biggr middle quad qquad text textrm textbf textit mathrm mathbf mathit mathcal mathbb "
                  "mathfrak mathsf mathtt mathscr boldsymbol bm operatorname displaystyle textstyle scriptstyle limits "
                  "nolimits hat bar vec dot ddot tilde widehat widetilde overline underline overbrace underbrace "
                  "sqrt mbox hbox label tag nonumber notag hline cline hspace vspace kern mkern hskip phantom "
                  "vphantom hphantom substack stackrel overset underset color boxed array tabular pmb binom dbinom "
                  "atop over choose genfrac mathop mathrel mathbin mathord rm bf it cal sf tt arraystretch".split())


def latex_glyphs(s: str) -> int:
    """Rough count of the glyphs the LaTeX renders (letters, digits, symbols, symbol commands)."""
    s = re.sub(r"\\(?:begin|end)\{[^}]*\}(?:\{[^}]*\})?", " ", s)
    n = 0
    for m in re.finditer(r"\\([a-zA-Z]+)|\\(.)|(.)", s):
        cmd, sym, ch = m.groups()
        if cmd is not None:
            if cmd in FUNCS:
                n += len(cmd)
            elif cmd not in STRUCT_CMDS:
                n += 1
        elif sym is not None:
            n += sym in "{}|%$#&_"
        elif ch is not None and not ch.isspace() and ch not in "{}^_&$~":
            n += 1
    return n


def latex_struct(content: str) -> dict[str, Any]:
    s = strip_math(content)
    envs = ENV_RE.findall(s)
    mat = [e for e in envs if e in MATRIX_ENVS]
    multi = [e for e in envs if e in MULTI_ENVS]
    rowseps = len(ROWSEP_RE.findall(s))
    stacks = len(STACK_RE.findall(s))
    fracs = len(FRAC_RE.findall(s))
    # rows of the largest matrix-like environment
    env_rows = 0
    for m in re.finditer(r"\\begin\{(" + "|".join(re.escape(e) for e in MATRIX_ENVS) + r")\}", s):
        body = _env_body(s, m.end(), m.group(1))
        env_rows = max(env_rows, len(ROWSEP_RE.findall(_strip_nested(body))) + 1)
    amp_rows = [r.count("&") for r in ROWSEP_RE.split(s)]
    tw = "".join(re.findall(r"\\(?:text|textrm|mathrm|mbox|hbox|textit|textbf|operatorname)\s*\{([^{}]*)\}", s))
    rules = bool(re.search(r"\\(?:hline|cline|boxed|fbox|framebox|overline|underline|hrule|rule|bar|hdashline)(?![a-zA-Z])", s))
    ostacks = len(OSTACK_RE.findall(s))
    blocks = s.count("$$") // 2  # several $$ blocks in one element: each starts a row
    limlines = sum(1 for line in ROWSEP_RE.split(s) if LIMWORD_RE.search(line))
    return {"rules": rules, "ostacks": ostacks, "limlines": limlines, "textwords": "".join(ch.lower() for ch in tw if ch.isalpha()), "n_env": len(mat) + len(multi), "envs": envs, "matrix_env": bool(mat), "multi_env": bool(multi), "rows": rowseps + 1 + stacks + blocks,
            "rowseps": rowseps, "stacks": stacks, "fracs": fracs, "env_rows": env_rows,
            "max_amp": max(amp_rows) if amp_rows else 0, "alnum": latex_alnum(s), "nglyph": latex_glyphs(s),
            "ellipsis": len(re.findall(r"\\[cvdl]?dots|\\ddots|\\cdots|…|⋯", s)),
            "slash": s.count("/"), "len": len(s)}


def _env_body(s: str, start: int, name: str) -> str:
    depth, i = 1, start
    pat = re.compile(r"\\(begin|end)\{" + re.escape(name) + r"\}")
    for m in pat.finditer(s, start):
        depth += 1 if m.group(1) == "begin" else -1
        if depth == 0:
            return s[start:m.start()]
        i = m.end()
    return s[start:]


def _strip_nested(body: str) -> str:
    """Remove nested environments (their rows are not rows of the outer one)."""
    out, depth, i = [], 0, 0
    for m in re.finditer(r"\\(begin|end)\{[^}]*\}", body):
        if depth == 0:
            out.append(body[i:m.start()])
        depth += 1 if m.group(1) == "begin" else -1
        depth = max(depth, 0)
        i = m.end()
    if depth == 0:
        out.append(body[i:])
    return "".join(out)


# ------------------------------------------------------------------ expected height of LaTeX (scan heuristic)

_TOK = re.compile(r"\\[a-zA-Z]+\*?|\\.|[{}^_&]|[^\s\\{}^_&]")


def _tokens(s: str) -> list[str]:
    return _TOK.findall(s)


class _P:
    def __init__(self, toks):
        self.t, self.i = toks, 0

    def peek(self):
        return self.t[self.i] if self.i < len(self.t) else None

    def next(self):
        tok = self.peek()
        self.i += 1
        return tok

    def arg(self) -> float:
        """Height of one argument (a group or one token)."""
        tok = self.peek()
        if tok is None:
            return 0.0
        if tok == "{":
            self.next()
            h = self.seq(stop="}")
            if self.peek() == "}":
                self.next()
            return h
        if tok == "[":  # optional arg: skip to ]
            pass
        return self.atom()

    def skip_opt(self):
        if self.peek() == "[":
            depth = 0
            while self.peek() is not None:
                t = self.next()
                if t == "[":
                    depth += 1
                elif t == "]":
                    depth -= 1
                    if depth == 0:
                        break

    def raw_group(self) -> str:
        if self.peek() != "{":
            return self.next() or ""
        self.next()
        depth, out = 1, []
        while self.peek() is not None:
            t = self.next()
            if t == "{":
                depth += 1
            elif t == "}":
                depth -= 1
                if depth == 0:
                    break
            out.append(t)
        return "".join(out)

    def atom(self) -> float:
        tok = self.next()
        if tok is None:
            return 0.0
        if tok == "{":
            h = self.seq(stop="}")
            if self.peek() == "}":
                self.next()
            return h
        if not tok.startswith("\\") or len(tok) == 2 and not tok[1].isalpha():
            return 1.0
        name = tok[1:].rstrip("*")
        if name in ("frac", "dfrac", "tfrac", "cfrac", "binom", "dbinom", "tbinom", "genfrac"):
            if name == "genfrac":
                for _ in range(4):
                    self.raw_group()
            a = self.arg()
            b = self.arg()
            return a + b + 0.2
        if name == "sqrt":
            self.skip_opt()
            return self.arg() + 0.15
        if name in ("overbrace", "underbrace"):
            return self.arg() + 0.5
        if name in ("overset", "underset", "stackrel"):
            self.arg()
            return self.arg() + 0.5
        if name in ("text", "mathrm", "textrm", "textbf", "textit", "operatorname", "mbox", "hbox", "label", "tag",
                    "mathbf", "mathit", "mathcal", "mathbb", "mathfrak", "mathsf", "mathtt", "boldsymbol", "bm",
                    "mathscr", "hat", "bar", "vec", "dot", "ddot", "tilde", "widehat", "widetilde", "overline",
                    "underline", "acute", "grave", "check", "breve", "mathring", "overrightarrow", "overleftarrow",
                    "pmb", "boxed", "displaystyle", "textstyle"):
            if name in ("displaystyle", "textstyle"):
                return 0.0
            h = self.arg()
            return h + (0.15 if name in ("hat", "bar", "vec", "widehat", "widetilde", "overline", "overrightarrow",
                                         "overleftarrow", "tilde") else 0.0)
        if name in ("left", "right", "bigl", "bigr", "Bigl", "Bigr", "biggl", "biggr", "Biggl", "Biggr", "big",
                    "Big", "bigg", "Bigg", "middle"):
            self.next()  # the delimiter
            return 0.0
        if name == "begin":
            env = self.raw_group()
            if env in ("array", "tabular", "subarray", "alignedat"):
                self.raw_group()
            return self.env(env)
        if name == "end":
            self.raw_group()
            return 0.0
        if name in BIGOPS:
            return 1.4  # limits handled by the script code in seq()
        return 1.0

    def env(self, env: str) -> float:
        rows: list[float] = []
        cur = 0.0
        while self.peek() is not None:
            t = self.peek()
            if t == "\\end":
                self.next()
                self.raw_group()
                break
            if t in ("\\\\", "\\cr"):
                self.next()
                self.skip_opt()
                rows.append(cur)
                cur = 0.0
                continue
            if t == "&":
                self.next()
                continue
            cur = max(cur, self.item())
        rows.append(cur)
        while rows and rows[-1] == 0.0 and len(rows) > 1:
            rows.pop()
        gap = 0.45 if env in MULTI_ENVS else 0.25
        small = 0.6 if env in ("smallmatrix", "subarray") else 1.0
        return small * (sum(max(r, 1.0) for r in rows) + gap * (len(rows) - 1))

    def item(self) -> float:
        tok = self.peek()
        big = tok is not None and tok.startswith("\\") and tok[1:].rstrip("*") in BIGOPS
        h = self.atom()
        sup = sub = 0.0
        while self.peek() in ("^", "_"):
            k = self.next()
            a = self.arg()
            if k == "^":
                sup = max(sup, a)
            else:
                sub = max(sub, a)
        if big:
            return h + 0.6 * sup + 0.6 * sub
        return h + (0.3 if sup else 0.0) + (0.3 if sub else 0.0) + 0.5 * max(sup + sub - 2.0, 0.0)

    def seq(self, stop: str | None = None) -> float:
        lines: list[float] = []
        cur = 0.0
        while self.peek() is not None and self.peek() != stop:
            t = self.peek()
            if t in ("\\\\", "\\cr", "\\newline"):
                self.next()
                self.skip_opt()
                lines.append(cur)
                cur = 0.0
                continue
            if t in ("&", "}"):
                self.next()
                continue
            if t in ("\\over", "\\atop", "\\choose"):
                self.next()
                rest = self.seq(stop)
                cur = cur + rest + 0.2
                continue
            cur = max(cur, self.item())
        lines.append(cur)
        return sum(max(x, 1.0) for x in lines) + 0.45 * (len(lines) - 1)


def latex_height(content: str) -> float:
    """Expected ink height of the formula in units of one text line (about 1 em)."""
    try:
        return max(_P(_tokens(strip_math(content))).seq(), 1.0)
    except RecursionError:
        return 1.0


# ------------------------------------------------------------------ (a) born-digital detector

BIGOP_CHARS = set("∑∏∐∫∬∭∮⋃⋂⨁⨂⨀⨄⋁⋀√")
LIMOP_CHARS = set("∑∏∐⋃⋂⨁⨂⨀⨄⋁⋀ΣΠ∫")
DELIM_CHARS = set("()[]{}|‖⟨⟩⌈⌉⌊⌋〈〉⟦⟧")
REL_CHARS = set("=+−-<>≤≥≈≡∼≃≅×÷±∓→←↔⇒⇐⇔∈∉⊂⊃⊆⊇∪∩∧∨¬∀∃∂∇∞≠·⋅∘⊕⊗")
CMEX_RE = re.compile(r"CMEX|Extension|MT_?\d?EX|MTEX|Euclid.?Extra|LMMathExtension|STIXSize|STIXIntegrals|MathExt", re.I)
SYMFONT_RE = re.compile(r"MT_?\d?SY|MTSY|MTMI(?=.*Extra)|Wingdings|Dingbats|Webdings", re.I)
LIMWORDS = ("lim", "max", "min", "sup", "inf", "arg", "det")
_CMEX_CACHE: dict[str, bool] = {}


def _cmex(font: str) -> bool:
    v = _CMEX_CACHE.get(font)
    if v is None:
        v = _CMEX_CACHE[font] = bool(CMEX_RE.search(font))
    return v


def _unmapped(c: str) -> bool:
    o = ord(c)
    # private use, replacement, controls, and letters of blocks no formula uses (Latin Extended-B, IPA):
    # placeholders of a broken ToUnicode map
    return (c == "�" or 0xE000 <= o <= 0xF8FF or o < 0x20 or 0x0180 <= o <= 0x02AF
            or unicodedata.category(c) in ("Co", "Cn", "Cc"))


def _special(g: G) -> bool:
    """Delimiters, big operators and extension pieces: they do not sit on a row baseline."""
    return g.tall or g.c in BIGOP_CHARS or g.c in DELIM_CHARS or _cmex(g.font)


def _rowable(g: G) -> bool:
    if _special(g):
        return False
    return g.c.isalnum() or g.c in REL_CHARS


def cluster_rows(gs: list[G], S: float, thr: float = 0.5) -> list[list[G]]:
    gs = sorted(gs, key=lambda g: g.oy)
    rows: list[list[G]] = []
    for g in gs:
        if rows and g.oy - rows[-1][-1].oy <= thr * S:
            rows[-1].append(g)
        else:
            rows.append([g])
    return rows


def split_cells(gs: list[G], S: float, gap: float = 0.85) -> list[list[G]]:
    gs = sorted(gs, key=lambda g: g.x0)
    cells: list[list[G]] = []
    right = None
    for g in gs:
        if cells and g.x0 - right <= gap * S:
            cells[-1].append(g)
            right = max(right, g.x1)
        else:
            cells.append([g])
            right = g.x1
    return cells


def _text(gs: list[G]) -> str:
    return "".join(g.c for g in sorted(gs, key=lambda g: g.x0))


def find_fractions(gs: list[G], bars, box, S: float, max_w: float | None = None, chain: float = 0.45):
    """Bars with glyphs stacked directly above and below them and no other text on those two baselines next to
    the bar (an underline or a rule between two text lines has the rest of the lines beside it).
    Returns (fractions, ids of the glyphs in the fractions)."""
    x0, y0, x1, y1 = box
    cand = []
    roots = [g for g in gs if g.c == "√"]
    # a radical sign in a privately encoded font: a non-letter glyph touching the bar's left end
    touch = [g for g in gs if not g.c.isalnum() and g.c not in "=+−-<>()[]{}|,.;:" and g.c not in REL_CHARS
             and not 0xFF00 <= ord(g.c) <= 0xFFEF]
    # pieces of an extensible delimiter (different glyphs stacked in one column: top, extension, bottom) are neither
    # a radical sign nor an arrowhead: a bar beside a big parenthesis built from pieces stays a fraction bar
    # (radical signs repeated in a matrix column are the same glyph)
    col: dict[int, list[G]] = {}  # bucketed by x0 (width 0.2 S): only neighbouring buckets can stack
    w = max(0.2 * S, 1e-6)
    for g in touch:
        col.setdefault(int(g.x0 // w), []).append(g)

    def _piece(g: G) -> bool:
        b = int(g.x0 // w)
        return any(h is not g and h.c != g.c and abs(h.x0 - g.x0) < 0.2 * S and abs(h.x1 - g.x1) < 0.2 * S
                   and (abs(h.y0 - g.y1) < 0.3 * S or abs(g.y0 - h.y1) < 0.3 * S
                        or 0 < min(g.y1, h.y1) - max(g.y0, h.y0) < 0.8 * min(g.y1 - g.y0, h.y1 - h.y0))
                   for k in (b - 1, b, b + 1) for h in col.get(k, ()))

    touch = [g for g in touch if not _piece(g)]
    seen = set()
    for b in bars:
        bx0, by0, bx1, by1 = b
        by = (by0 + by1) / 2
        if not (x0 - 6 <= bx0 and bx1 <= x1 + 6 and y0 - 6 <= by <= y1 + 6):
            continue
        if bx1 - bx0 < 0.35 * S or by1 - by0 > 0.2 * S:
            continue
        if any(abs(r.x1 - bx0) < 0.6 * S and r.y0 - 0.3 * S <= by <= r.y1 for r in roots):
            continue  # radical vinculum
        if any(abs(g.x1 - bx0) < 0.2 * S and g.y0 - 0.3 * S <= by <= g.y1 + 0.1 * S for g in touch):
            continue  # radical vinculum (sign without a Unicode mapping)
        if any(abs(g.x0 - bx1) < 0.2 * S and g.y0 <= by <= g.y1 for g in touch):
            continue  # an arrowhead glyph at the right end (an extensible arrow)
        k = (round(bx0), round(by), round(bx1))
        if k not in seen:
            seen.add(k)
            cand.append((bx0, by, bx1, b))
    if not cand:
        return [], set()
    # dashed rules: collinear pieces with small gaps
    dashed = set()
    for i, c1 in enumerate(cand):
        for j, c2 in enumerate(cand):
            if i != j and abs(c1[1] - c2[1]) < 0.15 * S and 0 <= c2[0] - c1[2] < 0.5 * S:
                dashed.update((i, j))
    cand = [c for i, c in enumerate(cand) if i not in dashed]
    if max_w is not None:
        cand = [c for c in cand if c[2] - c[0] <= max_w * S]
    near = [(i, g) for i, g in enumerate(gs)]
    fr, used = [], set()
    for bx0, by, bx1, b in cand:
        lo, hi = bx0 - 0.15 * S, bx1 + 0.15 * S
        num, den = [], []
        for i, g in near:
            if lo <= g.cx <= hi:
                if by - 1.5 * g.s <= g.oy <= by - 0.05 * g.s and g.y1 <= by + 0.35 * g.s:
                    num.append(i)
                elif by + 0.3 * g.s <= g.oy <= by + 2.0 * g.s and g.y0 >= by - 0.25 * g.s:
                    den.append(i)
        if not num or not den:
            continue
        ext = max(max(gs[i].x1 for i in num) - min(gs[i].x0 for i in num),
                  max(gs[i].x1 for i in den) - min(gs[i].x0 for i in den))
        if bx1 - bx0 > 1.6 * ext + 1.0 * S:
            continue  # a rule much wider than what it separates
        # the numerator / denominator line must not run on beyond the bar (a text line over an overline, or
        # an underlined word inside a line)
        bad = False
        for grp in (num, den):
            base = max(gs[i].oy for i in grp) if grp is num else min(gs[i].oy for i in grp)
            line = [gs[i] for i in grp if abs(gs[i].oy - base) <= 0.15 * S]
            if not line:
                continue
            gx0, gx1 = min(g.x0 for g in line), max(g.x1 for g in line)
            for g in gs:
                if _unmapped(g.c):
                    continue  # an unmapped glyph (a delimiter piece around the fraction) is not a text line
                if abs(g.oy - base) <= 0.15 * S and not g.c.isspace() and not lo <= g.cx <= hi and (
                        gx1 - 0.1 * S <= g.x0 <= gx1 + chain * S or gx0 - chain * S <= g.x1 <= gx0 + 0.1 * S):
                    bad = True
                    break
            if bad:
                break
        if bad:
            continue
        nt, dt = _text([gs[i] for i in num]), _text([gs[i] for i in den])
        if len(nt) >= 4 and len(dt) >= 4 and nt.isalpha() and dt.isalpha():
            continue  # stacked words (labels, a margin icon), not mathematics
        fr.append({"bar": [round(v, 1) for v in b], "num": _text([gs[i] for i in num])[:30],
                   "den": _text([gs[i] for i in den])[:30]})
        used.update(num)
        used.update(den)
    return fr, used


def _limits(vis: list[G], S: float) -> set[int]:
    """Glyphs set as limits above / below a big operator or under lim / max / min / sup / inf."""
    used: set[int] = set()
    ops = []
    for g in vis:
        h = g.y1 - g.y0
        if g.c in LIMOP_CHARS and (g.c not in "ΣΠ" or h >= 1.3 * S or g.s >= 1.3 * S) or (_cmex(g.font) and h >= 1.2 * S):
            ops.append((g.x0, g.y0, g.x1, g.y1))
    # lim-like words: consecutive glyphs on one baseline
    seq = sorted((g for g in vis if g.c.isalpha() and g.s >= 0.82 * S), key=lambda g: (round(g.oy / (0.3 * S)), g.x0))
    for i in range(len(seq) - 2):
        a, b, c = seq[i], seq[i + 1], seq[i + 2]
        if (a.c + b.c + c.c) in LIMWORDS and abs(a.oy - c.oy) < 0.2 * S and c.x0 - a.x1 < 1.5 * S:
            ops.append((a.x0, a.oy - 0.7 * S, c.x1, a.oy + 0.1 * S))
    if not ops:
        return used
    for n, g in enumerate(vis):
        cy = (g.y0 + g.y1) / 2
        for ox0, oy0, ox1, oy1 in ops:
            if ox0 - 0.8 * S <= g.cx <= ox1 + 0.8 * S and (oy1 - 0.15 * (oy1 - oy0) < cy <= oy1 + 1.6 * S
                                                          or oy0 - 1.6 * S <= cy < oy0 + 0.15 * (oy1 - oy0)):
                if g.s < 0.95 * S or g.c.isalnum() or g.c in REL_CHARS:
                    used.add(n)
                    break
    # a long limit runs on beyond the operator: chain small glyphs on the same baseline
    grew = True
    while grew:
        grew = False
        for n, g in enumerate(vis):
            if n in used or g.s >= 0.9 * S:
                continue
            for m in list(used):
                h = vis[m]
                if h.s < 0.9 * S and abs(h.oy - g.oy) < 0.15 * S and (0 <= g.x0 - h.x1 < 0.6 * S or 0 <= h.x0 - g.x1 < 0.6 * S):
                    used.add(n)
                    grew = True
                    break
    return used


def _depth(rows: list[list[G]], S: float) -> int:
    """The most rows found above one another at one x position (sweep over merged x intervals per row)."""
    ev = []
    for r in rows:
        iv: list[list[float]] = []
        for g in sorted(r, key=lambda g: g.x0):
            if iv and g.x0 - iv[-1][1] <= 1.0 * S:
                iv[-1][1] = max(iv[-1][1], g.x1)
            else:
                iv.append([g.x0, g.x1])
        for a, b in iv:
            ev.append((a - 0.1 * S, 1))
            ev.append((b + 0.1 * S, -1))
    ev.sort(key=lambda e: (e[0], -e[1]))
    cur = best = 0
    for _, d in ev:
        cur += d
        best = max(best, cur)
    return best


RULE_CHARS = set("-–—_─━‒―")


def layer_structure(gs: list[G], bars, box, max_w: float | None = None) -> dict[str, Any]:
    """``max_w``: widest fraction bar accepted, in units of the formula's font size (rules of a multi-row LaTeX)."""
    vis = [g for g in gs if not g.c.isspace()]
    info: dict[str, Any] = {"glyphs": len(vis)}
    if not vis:
        return info
    # tall glyphs (extensible delimiters, also in fonts with private encodings) are not row content
    for g in vis:
        g.tall = (g.y1 - g.y0) >= 1.5 * g.s > 0  # a glyph box much taller than its font size
    info["unmapped"] = sum(1 for g in vis if _unmapped(g.c))
    info["alnum"] = sum(1 for g in vis if g.c.isalnum())
    info["nglyph"] = sum(1 for g in vis if not _cmex(g.font))
    sizes = [round(g.s, 1) for g in vis if g.c.isalnum() and not _special(g)] or [round(g.s, 1) for g in vis]
    # dominant size: the largest size carrying a fair share of the letters and digits (scripts are smaller)
    cnt = Counter(sizes)
    big = [z for z, k in cnt.items() if k >= max(2, 0.12 * len(sizes))]
    S = max(big) if big else statistics.median(sizes)
    S = max(S, 1e-3)
    info["S"] = round(S, 2)
    # a fraction bar typed as a run of hyphens / dashes
    bars = list(bars)
    rule_ids: set[int] = set()
    runs = sorted((i for i, g in enumerate(vis) if g.c in RULE_CHARS), key=lambda i: (round(vis[i].oy), vis[i].x0))
    cur: list[int] = []
    for i in runs + [-1]:
        g = vis[i] if i >= 0 else None
        # (left to right only: a dash further left on a nearby baseline does not join the run)
        if cur and g is not None and abs(g.oy - vis[cur[-1]].oy) < 0.1 * S and g.x0 - vis[cur[-1]].x1 < 0.3 * S \
                and g.x0 > vis[cur[-1]].x0:
            cur.append(i)
            continue
        # four or more dashes in a row, or two or more that overlap (an equation editor's bar built from hyphens:
        # text never overlaps its hyphens)
        if len(cur) >= 4 or (len(cur) >= 2 and all(vis[cur[k]].x0 < vis[cur[k - 1]].x1 - 0.1 * S
                                                      for k in range(1, len(cur)))):
            a, b = vis[cur[0]], vis[cur[-1]]
            y = a.oy - 0.28 * a.s
            bars.append((a.x0, y - 0.2, b.x1, y + 0.2))
            rule_ids.update(cur)
        cur = [i] if i >= 0 else []
    fr, used = find_fractions(vis, bars, box, S, max_w)
    used |= rule_ids
    info["fractions"] = len(fr)
    info["fraction_ev"] = fr[:4]
    used |= _limits(vis, S)
    main = [g for i, g in enumerate(vis) if i not in used and _rowable(g) and g.s >= 0.82 * S]
    rows = cluster_rows(main, S)
    # side text: a wide-gap cluster at the right made of letters only (a margin label inside an OCR box)
    side = 0
    cl = split_cells(vis, S, gap=3.0)
    if len(cl) >= 2:
        last = cl[-1]
        letters = sum(1 for g in last if g.c.isalpha())
        if letters >= 6 and letters >= 0.8 * sum(1 for g in last if g.c.isalnum()) and len(cluster_rows(last, S)) <= 3:
            side = sum(1 for g in last if g.c.isalnum())
            side_ids = {id(g) for g in last}
            rows = [r for r in rows if not all(id(g) in side_ids for g in r)]  # its lines are not formula rows
    info["side_alnum"] = side
    # an equation number at the right end of a row (or alone on a row)
    eqn = None
    if rows:
        vis_by_y = sorted(vis, key=lambda g: g.oy)
        ys = [g.oy for g in vis_by_y]
        kept = []
        eq_ids: set[int] = set()
        for r in rows:
            lo, hi = r[0].oy, r[-1].oy
            band = [g for g in vis_by_y[bisect_left(ys, lo - 0.3 * S):bisect_right(ys, hi + 0.3 * S)] if g.s >= 0.82 * S]
            cells = split_cells(band, S, gap=1.0)
            if cells:
                t = _text(cells[-1])
                if len(t) <= 12 and EQNUM_RE.match(t):
                    eqn = t
                    cut = min(g.x0 for g in cells[-1]) - 0.1
                    r = [g for g in r if g.x0 < cut]
                    eq_ids.update(id(g) for g in cells[-1])
            if r:
                kept.append(r)
        rows = kept
    info["eqnum"] = eqn
    rows = [r for r in rows if any(g.c.isalnum() for g in r)]
    # full-size scripts (an equation editor sets T_TR or sin^2 at the base size): a short row whose glyphs each sit
    # right after a glyph of another row, a third to two thirds of a line higher or lower, is not a row
    if len(rows) >= 2:
        rows = [r for r in rows if not _script_row(r, [g for q in rows if q is not r for g in q], S)]
    # rows made only of script-size glyphs are limits / scripts, not rows (fonts with 85 % scripts pass 0.82 S)
    if len(rows) >= 2:
        rows = [r for r in rows if any(g.s >= 0.95 * S for g in r)]
    # a console label row "X =" above an undelimited matrix
    if len(rows) >= 2:
        top = sorted(rows[0], key=lambda g: g.x0)
        if len(top) <= 8 and top[-1].c == "=":
            rows = rows[1:]
    singles = [r for r in rows if len(r) == 1]
    if singles:
        col = Counter(round(r[0].cx / S) for r in singles)
        keep = {k for k, v in col.items() if v >= 3}
        rows = [r for r in rows if len(r) > 1 or round(r[0].cx / S) in keep or r[0].c in REL_CHARS]
    info["rows"] = len(rows)
    info["depth"] = _depth(rows, S)
    info["row_letters"] = ["".join(g.c.lower() for g in sorted(r, key=lambda g: g.x0) if g.c.isalpha())[:60]
                           for r in rows]
    info["row_text"] = [_text(r)[:24] for r in rows[:8]]
    grid = (0, 0)
    if len(rows) >= 2:
        eqx = eq_ids if rows else set()
        free = sorted((g for i, g in enumerate(vis) if i not in used and not _special(g) and id(g) not in eqx),
                      key=lambda g: g.oy)
        fy = [g.oy for g in free]
        bands = []
        for r in rows:
            lo, hi = min(g.oy for g in r), max(g.oy for g in r)
            bands.append(split_cells(free[bisect_left(fy, lo - 0.45 * S):bisect_right(fy, hi + 0.45 * S)], S))
        counts = [len(c) for c in bands]
        best = (0, 0)
        i = 0
        while i < len(bands):
            c = counts[i]
            if c < 2:
                i += 1
                continue
            j = i + 1
            while j < len(bands) and counts[j] == c and _aligned(bands[j - 1], bands[j], S):
                j += 1
            if j - i >= 2 and (j - i) * c > best[0] * best[1]:
                best = (j - i, c)
                cell_sizes = [len(cell) for b in bands[i:j] for cell in b]
                info["grid_cell"] = round(sum(cell_sizes) / len(cell_sizes), 1)
            i = max(j, i + 1)
        grid = best
    info["grid"] = list(grid)
    info["tall_delims"] = sum(1 for g in vis if (g.c in DELIM_CHARS or _cmex(g.font)) and (g.y1 - g.y0) >= 1.8 * S)
    return info


def _script_row(r: list[G], others: list[G], S: float) -> bool:
    if len(r) > 6:
        return False
    xs = sorted(r, key=lambda g: g.x0)
    runs: list[list[G]] = []
    for g in xs:  # runs of adjacent glyphs (``TR``)
        if runs and g.x0 - runs[-1][-1].x1 < 0.3 * S:
            runs[-1].append(g)
        else:
            runs.append([g])
    for run in runs:
        head = run[0]
        rx0, rx1 = run[0].x0, run[-1].x1
        ok = False
        for h in others:
            # the base is a letter, a digit or a closing delimiter (never a relation or an operator: ``y = ab/c``)
            if not (h.c.isalnum() or h.c in _SCRIPT_BASE_CLOSERS):
                continue
            d = head.oy - h.oy
            if not (-0.15 * S <= head.x0 - h.x1 < 0.4 * S and 0.25 * S <= abs(d) <= 0.65 * S):
                continue
            # a mirror run on the other side of the base line (a numerator over a denominator) is no script
            if any(abs((k.oy - h.oy) + d) <= 0.15 * S and k.x0 < rx1 and k.x1 > rx0 for k in others):
                continue
            ok = True
            break
        if not ok:
            return False
    return True


_SCRIPT_BASE_CLOSERS = frozenset(")]}|")


def _aligned(a: list[list[G]], b: list[list[G]], S: float) -> bool:
    for ca, cb in zip(a, b):
        ax0, ax1 = min(g.x0 for g in ca), max(g.x1 for g in ca)
        bx0, bx1 = min(g.x0 for g in cb), max(g.x1 for g in cb)
        if min(ax1, bx1) - max(ax0, bx0) < 0:
            return False
    return True


#: bounds of the fuzzy text-row match (row letters; the LaTeX text is cut at 40 times this)
TEXT_ROW_MAX = 60


def _text_row(t: str, tw: str) -> bool:
    """A layer row that is the LaTeX's ``\\text`` prose (a wrapped text line inside cases). A CJK row may miss
    characters whose glyphs stayed unmapped: then 80 % of its letters must match the text in runs of two or more."""
    if t in tw:
        return True
    if sum(1 for ch in t if _CJK_RE.match(ch)) < 0.5 * len(t):
        return False
    blocks = SequenceMatcher(None, t[:TEXT_ROW_MAX], tw[:4 * TEXT_ROW_MAX * 10], autojunk=False).get_matching_blocks()
    return sum(b.size for b in blocks if b.size >= 2) >= 0.8 * len(t)


TRUNC_RATIO = 1.6
TRUNC_ABS = 10


def classify(lay: dict[str, Any], lx: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    ev: dict[str, Any] = {}
    n = lay.get("glyphs", 0)
    if n < 3 or lay.get("alnum", 0) < 2:
        return "unchecked", {"why": "few_glyphs", "glyphs": n}
    if lay.get("unmapped", 0) > 0.2 * n:
        return "unchecked", {"why": "unmapped", "unmapped": lay["unmapped"], "glyphs": n}
    if lx["len"] == 0:
        return "unchecked", {"why": "empty_latex"}
    la, ta = lay["alnum"], lx["alnum"]
    side = lay.get("side_alnum", 0)
    ev.update(layer_alnum=la, latex_alnum=ta, layer_rows=lay["rows"], depth=lay["depth"], latex_rows=lx["rows"],
              grid=lay["grid"], layer_fracs=lay["fractions"], latex_fracs=lx["fracs"])
    r, c = lay["grid"]
    r = min(r, lay["depth"])
    lg, tg = lay.get("nglyph", n), lx.get("nglyph", ta)
    ev.update(layer_glyphs=lg, latex_glyphs=tg)
    if side:
        ev["side_alnum"] = side
    la_c, lg_c = la - side, lg - side
    if la_c >= TRUNC_RATIO * ta + TRUNC_ABS and lg_c >= 1.4 * tg + TRUNC_ABS:
        return "truncated", ev
    if r >= 2 and c > lx["max_amp"] + 3 and la_c >= 1.25 * ta + TRUNC_ABS and lg_c >= 1.15 * tg + TRUNC_ABS:
        ev["why"] = "columns_missing"
        return "truncated", ev
    if lx.get("table"):
        # tables: only a numeric grid that lost rows counts (text cells wrap over lines)
        if r >= 2 and c >= 2 and r > lx["rows"] + 1 and lx.get("numeric", 0) >= 0.6:
            return "flattened_matrix", ev
        return "ok", ev
    # rows the LaTeX can explain: its row separators and stacks, fractions whose bar the layer did not show,
    # and limits under lim / max / min written as words
    allow = lx["rows"] + max(lx["fracs"] - lay["fractions"], 0) + lx.get("limlines", 0)
    tw = lx.get("textwords") or ""
    text_rows = sum(1 for t in lay.get("row_letters", ()) if len(t) >= 3 and _text_row(t, tw))
    depth = max(lay["depth"] - text_rows, 1) if text_rows else lay["depth"]
    ev["depth_eff"] = depth
    single = lx["rowseps"] == 0 and not lx["envs"]
    if r >= 2 and c >= 2 and lx["stacks"] == 0:
        bracketed = lay.get("tall_delims", 0) >= 1
        if (bracketed or lx["matrix_env"]) and allow < r:
            return "flattened_matrix", ev  # a matrix / array that lost rows
        if bracketed and single and lay.get("grid_cell", 99) <= 4:
            return "flattened_matrix", ev  # a bracketed grid of short cells set on one line
    if depth >= 2 and allow < depth:
        if single:
            return "lost_linebreak", ev  # a single-line LaTeX for a display the book breaks over lines
        return "lost_rows", ev
    if lay["fractions"] >= 1 and lx["fracs"] == 0 and lx["stacks"] == 0 and not lx.get("rules") \
            and not lx.get("ostacks"):
        return "flattened_fraction", ev
    if lay["fractions"] > lx["fracs"] + 1:
        ev["note"] = "fraction_deficit"
    return "ok", ev




# ------------------------------------------------------------------------------------------------ element check


def content_sha(content: str) -> str:
    return hashlib.sha256((content or "").encode("utf-8")).hexdigest()[:16]


def crop_box(bbox: list[float], pad: float = CROP_PAD) -> list[float]:
    """The element box padded by ``pad`` of its size (min 2 units), clipped to the page (norm1000)."""
    x0, y0, x1, y1 = bbox
    px, py = max((x1 - x0) * pad, 2.0), max((y1 - y0) * pad, 2.0)
    return [round(max(x0 - px, 0.0), 1), round(max(y0 - py, 0.0), 1), round(min(x1 + px, 1000.0), 1),
            round(min(y1 + py, 1000.0), 1)]


def structure_of(category: str, content: str) -> dict[str, Any]:
    return table_struct(content) if category == "table" else latex_struct(content)


def _layer(gs: list[G], bars, box, lx: dict[str, Any]) -> dict[str, Any]:
    return layer_structure(gs, bars, box, max_w=6.0 if lx["rowseps"] or lx.get("table") else None)


def check(category: str, content: str, gs: list[G], bars, box) -> tuple[str, dict[str, Any]]:
    """Class and short evidence of one element (``gs``: the layer glyphs inside its box)."""
    lx = structure_of(category, content)
    cls, ev = classify(_layer(gs, bars, box, lx), lx)
    return cls, ev


def is_severe(category: str, cls: str) -> bool:
    return cls in SEVERE.get(category, ())


_EV_KEYS = ("why", "layer_alnum", "latex_alnum", "layer_glyphs", "latex_glyphs", "depth", "depth_eff", "latex_rows",
            "grid", "layer_fracs", "latex_fracs", "side_alnum", "glyphs", "unmapped", "note")


def _compact(ev: dict[str, Any]) -> dict[str, Any]:
    return {k: ev[k] for k in _EV_KEYS if k in ev}


# ------------------------------------------------------------------------------------------------ compile gate

PREAMBLE = (r"\documentclass[border=3pt,varwidth=40cm]{standalone}\usepackage{amsmath,amssymb,mathtools,bm,cancel}"
            r"\providecommand{\xlongequal}[2][]{\overset{#2}{=\joinrel=\joinrel=}}\providecommand{\hdashline}{\hline}"
            r"\providecommand{\lt}{<}\providecommand{\gt}{>}\providecommand{\dddot}[1]{\overset{...}{#1}}"
            r"\begin{document}")
_SOFT_ERRORS = ("Extra alignment tab", "Package amsmath Error: Extra", "Dimension too large", "Package array Error")
_TOP_ENVS = re.compile(r"\s*\\begin\{(align|gather|multline|equation|flalign|eqnarray)\*?\}")


def tex_bodies(latex: str) -> list[str]:
    """Document bodies tried in turn for a formula (a top-level environment stands alone)."""
    bodies = [r"\[ \displaystyle " + latex + r" \]", r"\[ \begin{aligned} " + latex + r" \end{aligned} \]"]
    return ([latex] + bodies) if _TOP_ENVS.match(latex) else bodies


def pdflatex_check(latex: str, workdir: str, timeout: float = 30.0) -> dict[str, Any]:
    """Compile the formula with pdflatex (standalone, amsmath). ``{"method": "pdflatex", "ok", "error"}``."""
    import os
    import subprocess

    if UNSAFE_RE.search(latex):
        return {"method": "pdflatex", "ok": False, "error": "unsafe"}
    last = "no body compiled"
    for n, body in enumerate(tex_bodies(latex)):
        src = os.path.join(workdir, f"f{n}.tex")
        with open(src, "w", encoding="utf-8") as fh:
            fh.write(PREAMBLE + body + r"\end{document}")
        pdf, log = src[:-4] + ".pdf", src[:-4] + ".log"
        try:
            subprocess.run(["pdflatex", "-interaction=batchmode", "-halt-on-error", "-no-shell-escape",
                            "-output-directory", workdir, src], capture_output=True, timeout=timeout, cwd=workdir)
        except subprocess.TimeoutExpired:
            last = "timeout"
            continue
        text = open(log, encoding="utf-8", errors="ignore").read() if os.path.exists(log) else ""
        hard = [m for m in re.findall(r"^! (.*)$", text, re.M) if not m.startswith(_SOFT_ERRORS)]
        if not hard and os.path.exists(pdf) and os.path.getsize(pdf) > 0:
            return {"method": "pdflatex", "ok": True}
        last = (hard[0] if hard else "no output")[:120]
    return {"method": "pdflatex", "ok": False, "error": last}


#: commands the sanity check accepts (amsmath / amssymb vocabulary the OCR engines emit)
KNOWN_COMMANDS = frozenset((
    "frac dfrac tfrac cfrac sqrt left right big Big bigg Bigg bigl bigr Bigl Bigr biggl biggr Biggl Biggr middle "
    "begin end text textrm textbf textit mathrm mathbf mathit mathcal mathbb mathfrak mathsf mathtt mathscr "
    "boldsymbol bm operatorname displaystyle textstyle scriptstyle limits nolimits hat bar vec dot ddot tilde "
    "widehat widetilde overline underline overbrace underbrace overset underset stackrel xrightarrow xleftarrow "
    "binom dbinom tbinom choose atop over quad qquad hspace vspace mbox hbox phantom tag label cdot cdots ldots "
    "vdots ddots dots times div pm mp le leq ge geq neq ne approx equiv sim simeq cong propto infty partial nabla "
    "sum prod coprod int iint iiint oint bigcup bigcap bigoplus bigotimes bigvee bigwedge cup cap in notin ni "
    "subset subseteq supset supseteq to rightarrow leftarrow Rightarrow Leftarrow leftrightarrow Leftrightarrow "
    "mapsto longrightarrow longleftarrow Longrightarrow implies iff forall exists neg lnot land lor wedge vee oplus "
    "otimes circ bullet star ast prime angle perp parallel mid nmid setminus emptyset varnothing ldots lim sup inf "
    "max min log ln exp sin cos tan cot sec csc arcsin arccos arctan sinh cosh tanh det dim ker deg arg gcd Pr mod "
    "bmod pmod lfloor rfloor lceil rceil langle rangle lbrace rbrace vert Vert lvert rvert lVert rVert hline cline "
    "boxed not uparrow downarrow updownarrow Uparrow Downarrow leqslant geqslant ll gg prec succ preceq succeq "
    "triangleq doteq colon ell hbar imath jmath aleph Re Im wp mathring check breve acute grave dagger ddagger "
    "backslash S P copyright pounds varepsilon vartheta varpi varrho varsigma varphi limsup liminf substack "
    "overrightarrow overleftarrow ast square triangle Box Diamond checkmark therefore because circ cdotp "
    "lt gt nolimits displaylimits normalsize small scriptsize footnotesize large Large color textcolor").split()) | {
    "alpha", "beta", "gamma", "delta", "epsilon", "zeta", "eta", "theta", "iota", "kappa", "lambda", "mu", "nu",
    "xi", "pi", "rho", "sigma", "tau", "upsilon", "phi", "chi", "psi", "omega", "Gamma", "Delta", "Theta",
    "Lambda", "Xi", "Pi", "Sigma", "Upsilon", "Phi", "Psi", "Omega", "varkappa"}
_ENVS_OK = frozenset({"matrix", "pmatrix", "bmatrix", "Bmatrix", "vmatrix", "Vmatrix", "smallmatrix", "array",
                      "cases", "dcases", "rcases", "aligned", "align", "align*", "alignedat", "gathered", "gather",
                      "gather*", "split", "equation", "equation*", "multline", "multline*", "subarray", "CD"})


def sanity_check(latex: str) -> dict[str, Any]:
    """Conservative LaTeX check when pdflatex is missing: balanced braces / \\left-\\right / environments, known
    commands only. ``{"method": "sanity", "ok", "error"}``."""
    if UNSAFE_RE.search(latex):
        return {"method": "sanity", "ok": False, "error": "unsafe"}
    s = re.sub(r"\\\\|\\[{}%$&#_ ,;:!|]", " ", latex)
    depth = 0
    for ch in s:
        depth += (ch == "{") - (ch == "}")
        if depth < 0:
            return {"method": "sanity", "ok": False, "error": "unbalanced }"}
    if depth:
        return {"method": "sanity", "ok": False, "error": "unbalanced {"}
    if len(re.findall(r"\\left(?![a-zA-Z])", s)) != len(re.findall(r"\\right(?![a-zA-Z])", s)):
        return {"method": "sanity", "ok": False, "error": "unbalanced \\left/\\right"}
    stack: list[str] = []
    for kind, name in re.findall(r"\\(begin|end)\{([^}]*)\}", s):
        if name not in _ENVS_OK:
            return {"method": "sanity", "ok": False, "error": f"environment {name}"}
        if kind == "begin":
            stack.append(name)
        elif not stack or stack.pop() != name:
            return {"method": "sanity", "ok": False, "error": f"unbalanced environment {name}"}
    if stack:
        return {"method": "sanity", "ok": False, "error": f"unclosed environment {stack[-1]}"}
    for cmd in re.findall(r"\\([a-zA-Z]+)", s):
        if cmd not in KNOWN_COMMANDS:
            return {"method": "sanity", "ok": False, "error": f"unknown command \\{cmd}"}
    return {"method": "sanity", "ok": True}


def html_check(html: str) -> dict[str, Any]:
    """A table candidate: one table with rows and cells, tags balanced."""
    low = html.lower()
    ok = (low.count("<table") == 1 and low.count("</table>") == 1 and low.count("<tr") >= 1
          and low.count("<tr") == low.count("</tr>") and low.count("<td") + low.count("<th") >= 1)
    return {"method": "html", "ok": ok} if ok else {"method": "html", "ok": False, "error": "malformed table"}


# ------------------------------------------------------------------------------------------------ gate


def _braced(s: str, i: int) -> tuple[str, int]:
    """The ``{...}`` group starting at ``s[i] == "{"`` and the index after it."""
    depth, j = 0, i
    while j < len(s):
        depth += (s[j] == "{") - (s[j] == "}")
        j += 1
        if depth == 0:
            break
    return s[i + 1:j - 1], j


# ------------------------------------------------------------------------------------------------ candidate guards

#: a candidate keeps at least this share of the OCR original's distinct tokens (originals with >= 2 tokens)
KEEP_SHARE = 0.5
KEEP_MIN_TOKENS = 2
#: a formula candidate with more than this many words beyond the original reads as prose (a box over a paragraph)
PROSE_EXTRA_WORDS = 8
#: over-generation bound: candidate letters / digits <= OVERGEN_RATIO * reference + OVERGEN_ABS
OVERGEN_RATIO = 1.4
OVERGEN_ABS = 10
#: a candidate adding this many \text runs that the original does not have reads as transcribed prose
TEXT_RUNS_ADDED = 2
#: TeX primitives a candidate may never contain (file / catcode access; refused before any compile)
UNSAFE_RE = re.compile(r"\\(?:input|include|openin|openout|write|read|csname|catcode|def)(?![a-zA-Z])")

_TEXT_CMDS = ("text", "textrm", "textbf", "textit", "mathrm", "mbox", "hbox", "operatorname", "mathit", "mathsf",
              "mathtt", "textsf", "texttt")
_DROP_CMDS = frozenset((
    "begin end left right big Big bigg Bigg bigl bigr Bigl Bigr biggl biggr Biggl Biggr middle quad qquad hspace "
    "vspace kern mkern hskip phantom vphantom hphantom displaystyle textstyle scriptstyle scriptscriptstyle limits "
    "nolimits mathbf mathit mathcal mathbb mathfrak mathsf mathtt mathscr boldsymbol bm pmb mathrm text textrm "
    "textbf textit mbox hbox operatorname hline cline tag nonumber notag label color textcolor small large Large "
    "normalsize scriptsize footnotesize arraystretch rm bf it cal sf tt mathop mathrel mathbin mathord").split())
_SYNONYM = {"cdots": "dots", "ldots": "dots", "dotsc": "dots", "dotsb": "dots", "dfrac": "frac", "tfrac": "frac",
            "cfrac": "frac", "leq": "le", "leqslant": "le", "leqq": "le", "geq": "ge", "geqslant": "ge", "geqq": "ge",
            "neq": "ne", "lt": "<", "gt": ">", "to": "rightarrow", "dbinom": "binom", "tbinom": "binom"}


def _group_spans(text: str, names: tuple[str, ...] | frozenset[str]) -> list[tuple[int, int, int, str]]:
    """``(start, content start, end, name)`` of ``\\name{...}`` groups (nested braces handled)."""
    out = []
    for m in re.finditer(r"\\([a-zA-Z]+)\*?\s*\{", text):
        if m.group(1) in names:
            body, end = _braced(text, m.end() - 1)
            out.append((m.start(), m.end(), end, m.group(1)))
    return out


def _strip_groups(text: str, names, keep: bool) -> str:
    """Remove ``\\name{...}`` groups (``keep``: keep their content)."""
    out, last = [], 0
    for start, cstart, end, _ in _group_spans(text, names):
        if start < last:
            continue
        out.append(text[last:start])
        if keep:
            out.append(" " + text[cstart:end - 1] + " ")
        last = end
    out.append(text[last:])
    return "".join(out)


def _strip_envs(text: str) -> str:
    """``\\begin{env}{colspec}`` / ``\\end{env}`` and table caption / tags removed."""
    text = re.sub(r"<caption>.*?</caption>", " ", text or "", flags=re.S | re.I)
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"\\begin\{[^}]*\}(?:\s*\{[^}]*\})?", " ", text)
    return re.sub(r"\\end\{[^}]*\}", " ", text)


def tokens_of(text: str) -> set[str]:
    """Distinct content tokens: words of text groups (``\\mathrm{S t e r n}`` -> ``stern``), single letters and
    digit runs elsewhere, and content commands after a synonym map; environment names, column specs, font and
    spacing commands are not content."""
    s = _strip_envs(text)
    out: set[str] = set()
    for _, cstart, end, _ in _group_spans(s, _TEXT_CMDS):
        inner = s[cstart:end - 1]
        joined = re.sub(r"(?<=\b[A-Za-z]) (?=[A-Za-z]\b)", "", inner)  # "S t e r n" -> "Stern"
        out.update(w.lower() for w in re.findall(r"[A-Za-z]{2,}", joined))
    rest = _strip_groups(s, _TEXT_CMDS, keep=False)
    for m in re.finditer(r"\\([a-zA-Z]+)|(\d+)|([A-Za-z])|([^\s\w\\{}^_&$])", rest):
        cmd, digits, letter, sym = m.groups()
        if cmd is not None:
            if cmd in _DROP_CMDS:
                continue
            cmd = _SYNONYM.get(cmd, cmd)
            out.add("\\" + (cmd[3:] if cmd.startswith("var") and cmd[3:4].isalpha() else cmd))
        elif digits is not None:
            out.add(digits)
        elif letter is not None:
            out.add(letter)
        elif sym in "=<>+-":
            out.add(sym)
    return out


def _words(text: str) -> int:
    body = re.sub(r"\\[a-zA-Z]+", " ", _strip_envs(text))
    return len(re.findall(r"[A-Za-z]{3,}", body))


def text_runs(text: str) -> list[str]:
    """Normalised letters of the ``\\text``-like runs with two words or more."""
    out = []
    for _, cstart, end, name in _group_spans(text or "", ("text", "textrm", "mbox", "textit", "textbf")):
        inner = text[cstart:end - 1]
        if len(re.findall(r"[A-Za-z]{2,}", inner)) >= 2:
            out.append("".join(ch for ch in inner.lower() if ch.isalpha()))
    return out


#: annotation guard: an original with at least this many text words must keep this share of them
ANNOTATION_MIN_WORDS = 3
ANNOTATION_KEEP = 0.75


def text_words(text: str) -> Counter:
    """Case-insensitive multiset of the words inside ``\\text``-like groups (``\\mathrm{S t e r n}`` -> stern)."""
    out: Counter = Counter()
    for _, cstart, end, _ in _group_spans(text or "", _TEXT_CMDS):
        inner = re.sub(r"(?<=\b[A-Za-z]) (?=[A-Za-z]\b)", "", text[cstart:end - 1])
        # words of three letters or more: unit symbols (fF, mm, dB) are not annotation text
        out.update(w.lower() for w in re.findall(r"[A-Za-z]{3,}", re.sub(r"\\[a-zA-Z]+", " ", inner)))
    return out


def annotation_lost(original: str, candidate: str) -> bool:
    """The candidate keeps fewer than ``ANNOTATION_KEEP`` of the original's text words (when it has at least
    ``ANNOTATION_MIN_WORDS``): an annotation or label the OCR read was dropped."""
    mine = text_words(original)
    total = sum(mine.values())
    if total < ANNOTATION_MIN_WORDS:
        return False
    from difflib import SequenceMatcher

    pool = list(text_words(candidate).elements())
    kept = 0
    for w in mine.elements():  # exact, else a near spelling of a long word (an OCR typo is not a lost word)
        hit = w if w in pool else next((c for c in pool if len(w) >= 5 and SequenceMatcher(None, w, c).ratio() >= 0.8),
                                       None)
        if hit is not None:
            pool.remove(hit)
            kept += 1
    return kept < ANNOTATION_KEEP * total


def alnum_of(category: str, text: str) -> int:
    return table_struct(text)["alnum"] if category == "table" else latex_struct(text)["alnum"]


def table_only(html: str) -> str | None:
    """The one well-formed ``<table>...</table>`` of a candidate with nothing but whitespace around it, else
    ``None`` (LaTeX, JSON or escaped residue next to a table is a junk answer)."""
    from html.parser import HTMLParser

    low = html.lower()
    if low.count("<table") != 1 or low.count("</table>") != 1:
        return None
    start, end = low.index("<table"), low.index("</table>") + len("</table>")
    if html[:start].strip() or html[end:].strip():
        return None
    table = html[start:end]

    class _P(HTMLParser):
        def __init__(self):
            super().__init__()
            self.stack: list[str] = []
            self.ok = True

        def handle_starttag(self, tag, attrs):
            if tag in ("table", "tr", "td", "th", "thead", "tbody", "tfoot"):
                self.stack.append(tag)

        def handle_endtag(self, tag):
            if tag in ("table", "tr", "td", "th", "thead", "tbody", "tfoot"):
                if not self.stack or self.stack.pop() != tag:
                    self.ok = False

    p = _P()
    try:
        p.feed(table)
        p.close()
    except Exception:  # noqa: BLE001 - unparsable markup
        return None
    if not p.ok or p.stack or "<tr" not in low or not re.search(r"<t[dh][\s>]", low):
        return None
    return table


# relations: arrow variants are one kind; relation symbols another
_ARROW_CMDS = ("to rightarrow longrightarrow Longrightarrow Rightarrow leftarrow longleftarrow Longleftarrow Leftarrow "
               "leftrightarrow longleftrightarrow Longleftrightarrow Leftrightarrow implies impliedby iff mapsto "
               "longmapsto hookrightarrow hookleftarrow nearrow searrow swarrow nwarrow rightleftharpoons "
               "leftrightharpoons rightharpoonup rightharpoondown leftharpoonup leftharpoondown xrightarrow "
               "xleftarrow xrightleftharpoons xleftrightarrow xLongrightarrow xRightarrow xLeftarrow "
               "xleftrightharpoons xmapsto").split()
_ARROW_RE = re.compile(r"\\(?:" + "|".join(sorted(_ARROW_CMDS, key=len, reverse=True)) + r")(?![a-zA-Z])"
                       r"|[\u2190-\u21ff\u27f5-\u27ff]")
_REL_CMDS = ("le leq leqq leqslant ge geq geqq geqslant lt gt ne neq approx equiv sim simeq cong in notin subset "
             "subseteq supset supseteq").split()
_REL_RE = re.compile(r"\\(?:" + "|".join(sorted(_REL_CMDS, key=len, reverse=True)) + r")(?![a-zA-Z])"
                     r"|(?<!\\)[=<>]|[\u2264\u2265\u2260\u2248\u2261]")
_XARROW = re.compile(r"\\x(?:right|left|rightleft|leftright|Right|Left|Longright|map)?(?:arrow|harpoons|to)s?\s*")


def _drop_scripts(text: str) -> str:
    """Sub- and superscripts (with nested braces) removed: limits like ``\\lim_{x\\to 0}`` carry no relation of
    the formula."""
    out, i = [], 0
    while i < len(text):
        ch = text[i]
        if ch in "^_":
            j = i + 1
            while j < len(text) and text[j] == " ":
                j += 1
            if j < len(text) and text[j] == "{":
                _, i = _braced(text, j)
                out.append(" ")
                continue
            if j < len(text) and text[j] == "\\":
                m = re.match(r"\\[a-zA-Z]+|\\.", text[j:])
                i = j + (m.end() if m else 1)
                out.append(" ")
                continue
            i = j + 1
            out.append(" ")
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def relations(text: str) -> tuple[int, int]:
    """``(arrows, relations)``: arrows (any arrow command or Unicode arrow, one per ``\\ce`` block) and all
    relations (arrows plus relation symbols), outside sub/superscripts, text arguments and ``\\left<`` /
    ``\\right>`` delimiters."""
    ce = len(_group_spans(text or "", ("ce",)))
    body = _strip_groups(text or "", ("ce",) + _TEXT_CMDS + ("tag",), keep=False)
    body = re.sub(r"\\(?:left|right|big|Big|bigg|Bigg)[lr]?\s*[<>]", " ", body)
    body = _drop_scripts(body)
    arrows = len(_ARROW_RE.findall(body)) + ce
    return arrows, arrows + len(_REL_RE.findall(body))


def arrow_labels(text: str) -> list[Counter]:
    """Token multisets of the texts above / below each extensible arrow (reaction conditions)."""
    out: list[Counter] = []
    for m in _XARROW.finditer(text or ""):
        i = m.end()
        if i < len(text) and text[i] == "[":
            depth, j = 0, i
            while j < len(text):
                depth += (text[j] == "[") - (text[j] == "]")
                if depth == 0:
                    break
                j += 1
            out.append(_label_tokens(text[i + 1:j]))
            i = j + 1
            while i < len(text) and text[i] == " ":
                i += 1
        if i < len(text) and text[i] == "{":
            out.append(_label_tokens(_braced(text, i)[0]))
    return [c for c in out if c]


def _label_tokens(text: str) -> Counter:
    s = re.sub(r"\\[a-zA-Z]+", " ", text)
    return Counter(t.lower() for t in re.findall(r"[A-Za-z]+|\d+", s))


def relation_lost(original: str, candidate: str) -> str | None:
    """Why a candidate lost a structural relation of the original (an arrow, more than one relation, or the
    conditions of an extensible arrow), else ``None``. Arrow variants count alike."""
    a0, r0 = relations(original)
    a1, r1 = relations(candidate)
    if a1 < a0:
        return "arrows"
    if r1 < r0 - 1:
        return "relations"
    theirs = arrow_labels(candidate)
    for label in arrow_labels(original):
        if not any(not (label - c) for c in theirs):
            return "arrow labels"
    return None


def candidate_verdict(category: str, gs: list[G], bars, box, cand: dict[str, Any],
                      original: str | None = None, removed: list[str] | None = None) -> dict[str, Any]:
    """Gate one stored candidate. It passes when:

    * it is well-formed: a string, no unsafe TeX, kind fits (a table: exactly one well-formed table and nothing
      else, from a table-capable variant), no loop / token cap, and its compile check passed;
    * it does not over-generate (letters / digits <= 1.4 x the layer's, or the original's without a layer, + 10);
    * it keeps the OCR original's content: >= ``KEEP_SHARE`` of its distinct tokens, no paragraph of prose
      (> ``PROSE_EXTRA_WORDS`` added words), no transcribed prose rows (``TEXT_RUNS_ADDED`` new text runs, or a
      text run from a prose line clipped by the box: ``removed``), no lost arrow / relation / arrow condition;
    * the structure check against the same (cleaned) layer glyphs finds no severe class (``ACCEPTABLE``)."""
    latex = cand.get("latex")
    if not isinstance(latex, str):
        return {"pass": False, "reason": "malformed"}
    text = latex.strip()
    kind = cand.get("kind")
    want = "table" if category == "table" else "formula"
    if not text or kind != want:
        return {"pass": False, "reason": f"kind {kind or 'empty'}"}
    if UNSAFE_RE.search(text):
        return {"pass": False, "reason": "unsafe"}
    if cand.get("looped") or cand.get("finish") == "length":
        return {"pass": False, "reason": "looped"}
    if category == "table":
        if str(cand.get("variant", "")).startswith("ovis_formula"):
            return {"pass": False, "reason": "not eligible"}
        table = table_only(text)
        if table is None:
            return {"pass": False, "reason": "table residue"}
        text = table
    comp = cand.get("compile") or {}
    if not comp.get("ok"):
        return {"pass": False, "reason": f"compile ({comp.get('method', 'none')})"}
    ref = sum(1 for g in gs if g.c.isalnum()) if gs else (alnum_of(category, original) if original else None)
    if ref is not None and alnum_of(category, text) > OVERGEN_RATIO * ref + OVERGEN_ABS:
        return {"pass": False, "reason": "overgeneration"}
    if original:
        mine = tokens_of(original)
        if len(mine) >= KEEP_MIN_TOKENS and len(mine & tokens_of(text)) < KEEP_SHARE * len(mine):
            return {"pass": False, "reason": "content lost"}
        if category != "table":
            if _words(text) > _words(original) + PROSE_EXTRA_WORDS:
                return {"pass": False, "reason": "prose"}
            have = text_runs(original)
            added = [r for r in text_runs(text) if not any(r in h or h in r for h in have)]
            if len(added) >= TEXT_RUNS_ADDED:
                return {"pass": False, "reason": "text rows"}
            for row in removed or ():
                if any(row[i:i + 8] in run for run in text_runs(text) for i in range(0, max(len(row) - 7, 0))):
                    return {"pass": False, "reason": "clipped prose"}
            lost = relation_lost(strip_math(original), text)
            if lost:
                return {"pass": False, "reason": f"relation_lost ({lost})"}
            if annotation_lost(original, text):
                return {"pass": False, "reason": "annotation_lost"}
    try:
        cls, _ = check(category, text, gs, bars, box)
    except Exception as exc:  # noqa: BLE001 - a candidate that breaks the check is rejected
        return {"pass": False, "reason": f"check {type(exc).__name__}"}
    if cls not in ACCEPTABLE:
        return {"pass": False, "reason": f"structure {cls}", "class": cls}
    return {"pass": True, "class": cls, "compile": comp.get("method")}


def candidate_rank(cand: dict[str, Any]) -> tuple[int, int, str]:
    """Preference: MinerU, then Ovis formula, then Ovis structured; then the earlier round."""
    return (FAMILY_RANK.get(cand.get("family", ""), 9), int(cand.get("round", 9)), str(cand.get("variant", "")))


def gate(category: str, options: list[tuple[dict[str, Any], list[G], Any, list[float]]],
         original: str | None = None, removed: list[str] | None = None) -> tuple[int | None, list]:
    """``options``: ``(candidate, glyphs, bars, box)`` (a merged-crop candidate brings the union of its boxes);
    ``original``: the OCR content; ``removed``: letters of the prose lines cleaned out of the box. Returns the
    index of the preferred passing candidate (``None``: keep the original) and one verdict each."""
    verdicts = [candidate_verdict(category, gs, bars, box, cand, original, removed)
                for cand, gs, bars, box in options]
    passing = [i for i, v in enumerate(verdicts) if v["pass"]]
    best = min(passing, key=lambda i: candidate_rank(options[i][0])) if passing else None
    return best, verdicts


def _wrap(category: str, text: str) -> str:
    if category == "table":
        return table_only(text) or text
    body = strip_math(text)
    return f"$$\n{body}\n$$"


def katex_safe(latex: str) -> str:
    """A formula body that renders as stored: a top-level ``&`` or ``\\\\`` (outside any environment) is wrapped
    in ``aligned`` (with ``&``) or ``gathered``."""
    depth, amp, rows, i = 0, False, False, 0
    for m in re.finditer(r"\\begin\{[^}]*\}|\\end\{[^}]*\}|\\\\|(?<!\\)&", latex):
        tok = m.group(0)
        if tok.startswith("\\begin"):
            depth += 1
        elif tok.startswith("\\end"):
            depth = max(depth - 1, 0)
        elif depth == 0:
            amp |= tok == "&"
            rows |= tok == "\\\\"
    if not (amp or rows):
        return latex
    env = "aligned" if amp else "gathered"
    return f"\\begin{{{env}}} {latex} \\end{{{env}}}"


# ------------------------------------------------------------------------------------------------ page / book


def body_font(gs: list[G]) -> tuple[str, float] | None:
    """The page's prose face: the most frequent (font, size) of its letters."""
    c = Counter((g.font, round(g.s, 1)) for g in gs if g.c.isalpha())
    return c.most_common(1)[0][0] if c else None


def clean_glyphs(gs: list[G], idx: list[int], box: list[float], body: tuple[str, float] | None,
                 by_row: dict[int, list[G]] | None = None) -> tuple[list[G], list[str]]:
    """The element's glyphs without prose lines that a loose OCR box clipped: a row whose baseline run continues
    beyond the box, or a long letters-only run in the page's prose face. Returns the kept glyphs and the letters
    of the removed rows."""
    mine = [gs[i] for i in idx]
    if not mine:
        return mine, []
    sizes = sorted(g.s for g in mine)
    S = max(sizes[len(sizes) // 2], 1e-3)
    rows = cluster_rows(mine, S, thr=0.3)
    keep: list[G] = []
    removed: list[str] = []
    for r in rows:
        oy = statistics.median(g.oy for g in r)
        x0, x1 = min(g.x0 for g in r), max(g.x1 for g in r)
        outside = [g for g in (by_row or {}).get(round(oy), gs if by_row is None else [])
                   if abs(g.oy - oy) < 0.3 * S and g.c.isalnum()
                   and (box[0] - 2.0 * S <= g.cx < box[0] - 0.5 or box[2] + 0.5 < g.cx <= box[2] + 2.0 * S)]
        letters = "".join(g.c for g in sorted(r, key=lambda g: g.x0) if g.c.isalpha())
        prose_face = body is not None and sum((g.font, round(g.s, 1)) == body for g in r) >= 0.9 * len(r)
        mathy = any(g.c in REL_CHARS or g.c in DELIM_CHARS for g in r)
        continues = len(outside) >= 2 and (x0 <= box[0] + 2.0 * S or x1 >= box[2] - 2.0 * S)
        # running text: one long run with word-sized gaps (cell labels of a matrix header are short, wide-spaced)
        run = longest = 0
        last = None
        for g in sorted(r, key=lambda g: g.x0):
            run = run + 1 if last is not None and g.x0 - last <= 0.6 * S and g.c.isalpha() else int(g.c.isalpha())
            longest = max(longest, run)
            last = g.x1
        if (continues or (prose_face and not mathy and longest >= 12)) and len(letters) >= 4:
            removed.append(letters.lower())
            continue
        keep.extend(r)
    if not keep:  # never clean a box down to nothing
        return mine, []
    return keep, removed


def _rows_index(gs: list[G]) -> dict[int, list[G]]:
    idx: dict[int, list[G]] = {}
    for g in gs:
        for k in (round(g.oy) - 1, round(g.oy), round(g.oy) + 1):
            idx.setdefault(k, []).append(g)
    return idx


def merged_view(elements: list[dict[str, Any]], per: list[list[int]], gs: list[G], n: int,
                merged: list[dict[str, Any]]) -> tuple[list[int], list[float]] | None:
    """Element indices and box of element ``n`` united with the recorded neighbours of a merged crop; ``None``
    when a neighbour is gone, is no display formula, or changed since the crop was made (its original text is
    compared: ``content_ocr`` once absorbed)."""
    idx = [n]
    for m in merged:
        k = m.get("element")
        if not isinstance(k, int) or not 0 <= k < len(elements) or k == n:
            return None
        e = elements[k]
        if e.get("category") != "display_formula" or e.get("bbox") is None:
            return None
        text = e.get("content_ocr") if e.get("absorbed_into") == n else e.get("content")
        if e.get("absorbed_into") not in (None, n) or content_sha(text or "") != m.get("content_sha"):
            return None
        idx.append(k)
    boxes = [elements[k]["bbox"] for k in idx]
    box = [min(b[0] for b in boxes), min(b[1] for b in boxes), max(b[2] for b in boxes), max(b[3] for b in boxes)]
    return idx, box


class PageGlyphs:
    """The page's check glyphs with per-element cleaned views (shared by assembly and the offline gate)."""

    def __init__(self, layer_glyphs: list[Any], elements: list[dict[str, Any]]):
        self.gs = to_glyphs(layer_glyphs)
        self.per = assign(self.gs, [e.get("bbox") for e in elements])
        self.body = body_font(self.gs)
        self.rows = _rows_index(self.gs)
        self._cache: dict[tuple, tuple[list[G], list[str]]] = {}

    def view(self, idx: list[int], box: list[float]) -> tuple[list[G], list[str]]:
        key = (tuple(idx), tuple(box))
        if key not in self._cache:
            flat = [i for k in idx for i in self.per[k]]
            self._cache[key] = clean_glyphs(self.gs, flat, box, self.body, self.rows)
        return self._cache[key]


def _check_element(e: dict[str, Any], n: int, elements: list[dict[str, Any]], pg: PageGlyphs, bars,
                   item: dict[str, Any] | None) -> None:
    cat = e["category"]
    content = e.get("content") or ""
    mine, removed = pg.view([n], e["bbox"])
    cls, ev = check(cat, content, mine, bars, e["bbox"])
    sc: dict[str, Any] = {"class": cls, "evidence": _compact(ev)}
    if removed:
        sc["evidence"]["prose_rows_removed"] = len(removed)
    e["structure_check"] = sc
    manual = isinstance(e.get("structure_issue"), str)
    severe = is_severe(cat, cls) or manual
    if severe:
        e["crop"] = {"bbox": crop_box(e["bbox"]), "dpi": CROP_DPI, "reason": "structure_check"}
    if manual or not isinstance(item, dict) or item.get("content_sha") != content_sha(content):
        return  # a manual Paddle flag is never re-recognised; a stale item is ignored
    cands = [c for c in item.get("candidates") or [] if isinstance(c, dict)]
    # sticky repair: only for an element that was repaired before (a stored candidate whose recorded gate passed)
    mark = item.get("accepted_by") if isinstance(item.get("accepted_by"), dict) else None
    prior = [c for c in cands if mark is not None and c.get("variant") == mark.get("variant")
             and c.get("round") == mark.get("round")]
    if not severe and mark is None:
        return
    options, skipped = [], []
    for cand in cands:
        if cand.get("merged"):
            view = merged_view(elements, pg.per, pg.gs, n, cand["merged"]) if cat == "display_formula" else None
            if view is None:
                skipped.append(cand)
                continue
            gs, _ = pg.view(view[0], view[1])
            options.append((cand, gs, bars, view[1]))
        else:
            options.append((cand, mine, bars, e["bbox"]))
    best, verdicts = gate(cat, options, content, removed)
    if not severe:
        # the previously accepted candidate first (when it still passes), else the best other passing one
        again = [i for i, (c, *_) in enumerate(options) if any(c is q for q in prior) and verdicts[i]["pass"]]
        if again:
            best = min(again, key=lambda i: candidate_rank(options[i][0]))
        if best is None:
            return  # a non-severe element keeps its OCR unless a stored candidate passes the gate
    fix: dict[str, Any] = {
        "accepted": best is not None, "rounds": max((int(c.get("round", 1)) for c in cands), default=0),
        "verdicts": [{"round": c.get("round"), "variant": c.get("variant"), **v}
                     for (c, *_), v in zip(options, verdicts, strict=True)]
                    + [{"round": c.get("round"), "variant": c.get("variant"), "pass": False,
                        "reason": "stale merge"} for c in skipped]}
    if best is not None:
        cand = options[best][0]
        fix.update(engine=cand.get("engine"), variant=cand.get("variant"), round=cand.get("round"))
        e["content_ocr"] = content
        e["content"] = _wrap(cat, cand["latex"].strip())
        new_cls, new_ev = check(cat, e["content"], options[best][1], bars, options[best][3])
        e["structure_check"] = {"class": new_cls, "evidence": _compact(new_ev), "before": cls}
        e.pop("crop", None)  # resolved: the reader gets the repaired text, no crop
        for m in cand.get("merged") or []:
            other = elements[m["element"]]
            other["content_ocr"] = other.get("content") or ""
            other["content"] = ""
            other["absorbed_into"] = n
            before = (other.get("structure_check") or {}).get("class")
            other["structure_check"] = {"class": "absorbed", "evidence": {"why": "merged_crop"},
                                        **({"before": before} if before else {})}
            other.pop("crop", None)
            other.pop("structfix", None)
    e["structfix"] = fix


def check_page(record: dict[str, Any], layer_glyphs: list[Any] | None, bars, fixes: dict[str, Any] | None = None) -> None:
    """Check the targets of one born-digital page in place (pure Python).

    ``layer_glyphs``: the page's ``layerfix`` glyphs, ``None`` when unavailable (class ``unchecked``); ``bars``:
    ``page_rules`` output, ``None`` when the cost guard tripped (class ``unchecked_cost``); ``fixes``: this page's
    stored structfix items keyed by element index (``{"content_sha", "candidates": [...]}``). A failure on one
    element is recorded on it (``structure_check_error``); the other elements proceed."""
    elements = record.get("elements") or []
    targets = [n for n, e in enumerate(elements) if e.get("category") in TARGETS and e.get("bbox") is not None]
    if not targets:
        return
    pg = PageGlyphs(layer_glyphs, elements) if layer_glyphs is not None else None
    for n in targets:
        e = elements[n]
        if e.get("absorbed_into") is not None:
            continue  # its text moved into a repaired neighbour (merged crop)
        if pg is None:
            e["structure_check"] = {"class": "unchecked", "evidence": {"why": "no_layer"}}
            continue
        if bars is None:
            e["structure_check"] = {"class": "unchecked_cost", "evidence": {"why": "rules_cost"}}
            continue
        try:
            _check_element(e, n, elements, pg, bars, (fixes or {}).get(str(n)))
        except Exception as exc:  # noqa: BLE001 - one bad element (or stored candidate) must not stop the page
            e["structure_check_error"] = f"{type(exc).__name__}: {exc}"[:200]
    counts = Counter(elements[n]["structure_check"]["class"] for n in targets if "structure_check" in elements[n])
    record["structure_check_counts"] = dict(sorted(counts.items()))


def element_severe(element: dict[str, Any], before: bool = False) -> bool:
    """Severe element: a severe class (``before``: as first checked) or a manual Paddle
    ``structure_issue`` (always severe: it is never re-recognised)."""
    if isinstance(element.get("structure_issue"), str):
        return True
    sc = element.get("structure_check") or {}
    cls = sc.get("before", sc.get("class")) if before else sc.get("class")
    return is_severe(element.get("category", ""), cls or "")


def height_check(bbox: list[float], unit: float, content: str) -> dict[str, Any]:
    lines = (bbox[3] - bbox[1]) / unit
    hexp = latex_height(content)
    return {"lines": round(lines, 2), "hexp": round(hexp, 2), "suspect": lines > HEIGHT_ALPHA * hexp + HEIGHT_BETA}


def _height_units(pages: list[dict[str, Any]]) -> tuple[dict[int, float], float | None]:
    page_fn: dict[int, float] = {}
    book_fn: list[float] = []
    singles: list[float] = []
    for rec in pages:
        if rec.get("source") != "ocr":
            continue
        fn = [e["bbox"][3] - e["bbox"][1] for e in rec.get("elements") or []
              if e.get("category") == "formula_number" and e.get("bbox")]
        if fn:
            page_fn[rec["page_index"]] = statistics.median(fn)
            book_fn += fn
        singles += [e["bbox"][3] - e["bbox"][1] for e in rec.get("elements") or []
                    if e.get("category") == "display_formula" and e.get("bbox")
                    and latex_height(e.get("content") or "") <= 1.0]
    single = statistics.median(singles) if len(singles) >= 5 else None
    fn_book = statistics.median(book_fn) if len(book_fn) >= 5 else None

    def ok(u: float | None) -> bool:
        return u is not None and u > 0 and (single is None or 0.6 * single <= u <= 1.6 * single)

    units = {i: u for i, u in page_fn.items() if ok(u)}
    default = fn_book if ok(fn_book) else single
    return units, default


def book_summary(pages: list[dict[str, Any]], page_count: int) -> dict[str, Any]:
    """Book-level record after the per-page checks; also runs the record-only height heuristic on the
    OCR pages without a born-digital layer (it never counts)."""
    units, default = _height_units(pages)
    by_class: Counter = Counter()
    severe_before: set[int] = set()
    severe_after: set[int] = set()
    replaced: Counter = Counter()
    suspect_pages: set[int] = set()
    checked = manual = 0
    for rec in pages:
        if rec.get("source") != "ocr":
            continue
        idx = rec["page_index"]
        born = rec.get("layer_class") == "born_digital"
        page_counts: Counter = Counter()
        for e in rec.get("elements") or []:
            if e.get("category") not in TARGETS or e.get("bbox") is None:
                continue
            if not born:
                unit = units.get(idx, default)
                if e.get("category") == "display_formula" and unit:
                    h = height_check(e["bbox"], unit, e.get("content") or "")
                    e["structure_check"] = {"class": "unchecked", "evidence": {"why": "no_born_digital_layer",
                                                                               "height": h}}
                    if h["suspect"]:
                        e["structure_check"]["height_suspect"] = True
                        suspect_pages.add(idx)
                elif "structure_check" not in e:
                    e["structure_check"] = {"class": "unchecked", "evidence": {"why": "no_born_digital_layer"}}
            sc = e.get("structure_check") or {}
            if not born:
                page_counts[sc.get("class", "unchecked")] += 1
            by_class[f"{e['category']}:{sc.get('class', 'unchecked')}"] += 1
            if sc.get("class") not in ("unchecked", "unchecked_cost", None):
                checked += 1
            manual += isinstance(e.get("structure_issue"), str)
            if element_severe(e, before=True):
                severe_before.add(idx)
            if element_severe(e):
                severe_after.add(idx)
            if (e.get("structfix") or {}).get("accepted"):
                replaced[e["structfix"]["engine"]] += 1
        if page_counts:
            rec["structure_check_counts"] = dict(sorted(page_counts.items()))
    n = max(page_count, 1)
    share_after = len(severe_after) / n
    floored = share_after if len(severe_after) >= SEVERE_PAGE_FLOOR else 0.0
    return {
        "formulas_checked": checked, "by_class": dict(sorted(by_class.items())), "manual_flags": manual,
        "severe_pages": len(severe_before), "severe_page_share": round(len(severe_before) / n, 5),
        "severe_pages_after_fix": len(severe_after), "share_after_fix": round(share_after, 5),
        "floored_share": round(floored, 5), "floor_pages": SEVERE_PAGE_FLOOR, "threshold": SEVERE_SHARE_MAX,
        "over_threshold": {"raw": share_after > SEVERE_SHARE_MAX, "floored": floored > SEVERE_SHARE_MAX},
        # the reader opens the original PDF by default when the floored share is over the threshold
        "default_mode": "original" if floored > SEVERE_SHARE_MAX else "reflow",
        "replaced": dict(sorted(replaced.items())), "height_suspect_pages": len(suspect_pages),
    }
