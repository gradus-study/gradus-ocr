"""Glyph-to-Unicode remap of unhealthy text-layer fonts, for the formula structure check only (MIT-licensed project
file).

Some born-digital fonts give no usable Unicode for their glyphs: Type3 bitmap fonts, fonts without a
ToUnicode map (control or private-use characters in the layer) and fonts whose map is shifted or built from private
glyph names (``substitutions``). ``structcheck`` then cannot read those formulas (``unchecked:unmapped``). Per book this
module learns a remap for the glyphs of such fonts and hands ``structcheck`` a *remapped view* of the layer glyphs.
It never changes text: code restore, ``layerfix`` (edits, emphasis, health) and every content string are computed
from the original layer exactly as before; only the structure check (and the structfix gate) read the view.

Glyph keys. A ``get_texttrace`` glyph id is joined to every ``rawdict`` character by (font, origin): ``("x", xref,
gid)`` when the font name is unique on the page (Type3: gid = char code), ``("n", font, gid, char)`` when the name is
ambiguous, ``("c", font, char)`` when no gid joins. Keys are pooled for voting: by ``(face, glyph name)`` when the font
program names the glyph, Type3 glyphs by their CharProc hash (or by their /Differences name when the book's names
are consistent: one name per bitmap across fonts).

Method A (alignment). Every OCR element (prose, titles, display formulas, tables) that touches an unhealthy font is
aligned with its layer glyphs (``layerfix.align``; similarity >= 0.5, or a positional pairing when every glyph is
unknown, or a banded wildcard alignment when most are). Votes come from equal runs, 1:1 replacements with two equal
units of context, and one glyph : up to three OCR units. Rounds repeat with the accepted (0.90 / 5) table applied
until the accepted set stops growing (at most 12 rounds); the final table is accepted at 0.95 / 10. Multi-character
targets count only when they are an f-ligature or one complete OCR token (a LaTeX command such as ``\\cdots``),
never with CJK; any other multi-character vote is a dissenting vote.

Method B (font program). ``extract_font`` + fontTools: CFF charset, Type1 CharStrings order (.notdef swapped to 0, as
FreeType does), TrueType post names (cmap inversion as a fallback), Type3 /Differences names; names go to Unicode
through the AGL plus TeX math names. Extension pieces (``parenlefttp``, the AGL PUA pieces) map to their base delimiter
in the structure view only (never text). Founder ``cjkXXXX`` names are GBK codes and are decoded (trusted: the decoder wins over A).

Arbitration per font: when A and B agree on >= 90 % of at least 5 shared keys the font's names are standard and B
wins every key it defines (an OCR bias such as ``·`` read as ``.`` loses); otherwise (private encodings such as
Optr2k) A wins and B is not used.

Cost. Learning runs in the assembly's page loop (only pages with a provisionally unhealthy font call
``get_texttrace``); the elements touching such fonts are kept as compact records, the later rounds run on them only.
The result is cached per book in ``glyph_remap.json`` (source sha256, rules version, PyMuPDF binding, code
fingerprint and OCR fingerprint); a cache hit costs one ``get_texttrace`` per page whose formula boxes hold a
remapped font.
"""

from __future__ import annotations

from array import array
from collections import Counter, defaultdict
import hashlib
import io
import json
from pathlib import Path
import re
from typing import Any

import pymupdf

from . import layerfix as LF

try:  # fontTools (dev extra): font programs and the AGL. Without it the remap is not learned (assembly records why)
    import fontTools
    from fontTools import agl as _AGL
    FONTTOOLS_VERSION: str | None = fontTools.version
except ImportError:  # pragma: no cover - the dev venv has it
    _AGL = None
    FONTTOOLS_VERSION = None

# ----------------------------------------------------------------------------------------------------- policy

CACHE_NAME = "glyph_remap.json"
CACHE_VERSION = 1
#: final acceptance of a method-A mapping: top target share / minimum votes
GATE_SHARE, GATE_VOTES = 0.95, 10
#: bootstrap acceptance between rounds
BOOT_SHARE, BOOT_VOTES = 0.90, 5
MAX_ROUNDS = 12
MIN_SIM = 0.5
#: per-font arbitration: shared keys (A accepted and B defined) and agreement for "standard names"
AB_MIN_SHARED, AB_MIN_AGREE = 5, 0.90
#: Type3 /Differences-name pooling: share of multi-font charproc hashes whose name is the same in every font
T3_NAME_CONSISTENCY, T3_NAME_MIN = 0.90, 5
#: ... unless at least this share of the names only spell their char code
#: a Type3 font takes name-pooled mappings only when its own glyphs got this many votes, this share agreeing
T3_CONFIRM_VOTES, T3_CONFIRM_SHARE = 3, 0.8
T3_CODE_NAMES = 0.30
UNHEALTHY = frozenset({"type3", "unmapped_glyphs", "substitutions"})
CATS = LF.ELIGIBLE | {"display_formula", "table"}
#: alignment size bounds of one element (wildcard DP)
MAX_WILD = 3000
LIGATURES = {"ff": "ﬀ", "fi": "ﬁ", "fl": "ﬂ", "ffi": "ﬃ", "ffl": "ﬄ"}
#: multi-character single-token targets that have a one-character form for the structure view
MULTI_VIEW = {"...": "⋯", "''": "″"}
_DISSENT = "\x00multi"  # a multi-character vote that may not become a target
GENERIC = re.compile(r"^(\.notdef|glyph\d+|gid\d+|g\d+|cid\d+|index\d+|space|uni0020|nbspace)$")
_T3NAME = re.compile(r"^Type3 \((\d+) 0 R\)$")
_GBK = re.compile(r"^cjk([0-9A-Fa-f]{4})$")
_HEX = re.compile(r"^[0-9A-Fa-f]+$")
#: glyph names of spaces: the view drops them (``structcheck`` skips whitespace)
SPACE_NAMES = frozenset({"space", "nbspace", "nobreakspace", "uni00A0", "uni0020", "uni2002", "uni2003", "uni2009"})


def _is_cjk(c: str) -> bool:
    return bool(LF._CJK.match(c))


# ----------------------------------------------------------------------------------------------------- glyph keys


def page_font_xrefs(page: pymupdf.Page) -> tuple[dict[str, set[int]], dict[int, str]]:
    """Font name (subset tag stripped, or ``res:<resource name>``) -> xrefs on the page, and xref -> font type."""
    by: dict[str, set[int]] = defaultdict(set)
    types: dict[int, str] = {}
    for f in page.get_fonts(full=True):
        xref, typ, base, rname = f[0], f[2], f[3], f[4]
        types[xref] = typ
        if base:
            by[LF.strip_font(base)].add(xref)
        if rname:
            by["res:" + rname].add(xref)
    return by, types


def page_keys(page: pymupdf.Page, data: dict[str, Any]) -> tuple[list[tuple], bytearray]:
    """Glyph keys aligned one to one with ``layerfix.layer_glyphs(page, data, ...)`` and their Type3 flags.

    PyMuPDF work (``get_texttrace``, ``get_fonts``): callers hold their PyMuPDF lock. ``data`` is only read."""
    tt: dict[tuple, int] = {}
    for sp in page.get_texttrace():
        f = sp["font"]
        for _u, gid, org, _bb in sp["chars"]:
            tt[(f, round(org[0], 2), round(org[1], 2))] = gid
    by, types = page_font_xrefs(page)
    m = page.rotation_matrix
    ma, mb, mc, md = m.a, m.b, m.c, m.d
    keys: list[tuple] = []
    t3s = bytearray()
    xcache: dict[str, tuple[int, bool]] = {}
    for block in data.get("blocks", []):
        if block.get("type") != 0:
            continue
        for raw in block.get("lines", []):
            dx, dy = raw.get("dir", (1.0, 0.0))
            tx, ty = dx * ma + dy * mc, dx * mb + dy * md
            if tx <= 0 or abs(ty) > 0.05 * tx:  # the filter of layerfix.layer_glyphs
                continue
            for span in raw.get("spans", []):
                fid = span.get("font", "") or ""
                hit = xcache.get(fid)
                if hit is None:
                    mt = _T3NAME.match(fid)
                    if mt:
                        xr = int(mt.group(1))
                    else:
                        s = by.get(LF.strip_font(fid)) or by.get("res:" + fid) or set()
                        xr = next(iter(s)) if len(s) == 1 else 0
                    t3 = (bool(xr) and types.get(xr) == "Type3") or fid.startswith("Type3")
                    hit = xcache[fid] = (xr, t3)
                xr, t3 = hit
                for ch in span.get("chars", []):
                    c = ch["c"]
                    if c.isspace():
                        continue
                    o = ch["origin"]
                    gid = tt.get((fid, round(o[0], 2), round(o[1], 2)))
                    if gid is None or gid < 0:
                        keys.append(("c", fid, c))
                    elif xr:
                        keys.append(("x", xr, gid))
                    else:
                        keys.append(("n", fid, gid, c))  # the name is ambiguous on the page: the char splits fonts
                    t3s.append(t3)
    return keys, t3s


# ----------------------------------------------------------------------------------------------------- method B

# TeX / math names missing from the AGL.
TEX = {
    "asteriskmath": "∗", "diamondmath": "⋄", "minusplus": "∓", "circlecopyrt": "◯",
    "openbullet": "◦", "equivasymptotic": "≍", "reflexsubset": "⊆", "reflexsuperset": "⊇",
    "precedesequal": "⪯", "followsequal": "⪰", "similarequal": "≃", "lessmuch": "≪",
    "greatermuch": "≫", "precedes": "≺", "follows": "≻", "arrownortheast": "↗",
    "arrowsoutheast": "↘", "arrownorthwest": "↖", "arrowsouthwest": "↙", "owner": "∋",
    "triangleinv": "▽", "negationslash": "/", "mapsto": "↦", "Rfractur": "ℜ", "Ifractur": "ℑ",
    "latticetop": "⊤", "unionmulti": "⊎", "turnstileleft": "⊢", "turnstileright": "⊣",
    "floorleft": "⌊", "floorright": "⌋", "ceilingleft": "⌈", "ceilingright": "⌉",
    "angbracketleft": "⟨", "angbracketright": "⟩", "bardbl": "‖", "arrowbothv": "↕",
    "arrowdblbothv": "⇕", "wreathproduct": "≀", "radical": "√", "coproduct": "∐",
    "unionsq": "⊔", "intersectionsq": "⊓", "subsetsqequal": "⊑", "supersetsqequal": "⊒",
    "epsilon1": "ε", "theta1": "ϑ", "pi1": "ϖ", "rho1": "ϱ", "sigma1": "ς",
    "phi1": "φ", "harpoonleftup": "↼", "harpoonleftdown": "↽", "harpoonrightup": "⇀",
    "harpoonrightdown": "⇁", "triangleright": "▷", "triangleleft": "◁", "star": "⋆",
    "partialdiff": "∂", "flat": "♭", "natural": "♮", "sharp": "♯", "dotlessj": "ȷ",
    "weierstrass": "℘", "slurbelow": "⌣", "slurabove": "⌢", "contintegral": "∮",
    "circledot": "⊙", "circleplus": "⊕", "circlemultiply": "⊗", "circleminus": "⊖",
    "circledivide": "⊘", "summation": "∑", "product": "∏", "logicaland": "∧",
    "logicalor": "∨", "union": "∪", "intersection": "∩", "integral": "∫", "element": "∈",
    "universal": "∀", "existential": "∃", "emptyset": "∅", "nabla": "∇", "infinity": "∞",
    "proportional": "∝", "perpendicular": "⊥", "arrowdblright": "⇒", "arrowdblleft": "⇐",
    "arrowdblboth": "⇔", "arrowright": "→", "arrowleft": "←", "arrowboth": "↔",
    "arrowup": "↑", "arrowdown": "↓", "arrowdblup": "⇑", "arrowdbldown": "⇓",
    "hatwide": "^", "tildewide": "~", "vector": "→", "tie": "⁀", "dotlessi": "ı",
    "Ifraktur": "ℑ", "Rfraktur": "ℜ", "aleph": "ℵ", "lscript": "ℓ", "prime": "′",
    "minute": "′", "second": "″", "angbracketleftbig": "⟨", "similar": "∼",
    "approxequal": "≈", "equivalence": "≡", "propersubset": "⊂", "propersuperset": "⊃",
    "lessequal": "≤", "greaterequal": "≥", "notequal": "≠", "multiply": "×",
    "divide": "÷", "periodcentered": "·", "plusminus": "±", "minus": "−",
    "bracketleft": "[", "bracketright": "]", "braceleft": "{", "braceright": "}", "parenleft": "(",
    "parenright": ")", "slash": "/", "nequal": "≠", "notelement": "∉", "backslash": "\\",
    "bar": "|", "angleleft": "⟨", "angleright": "⟩",
}
_SIZE = re.compile(r"^(.+?)(bigg|Bigg|big|Big|display|text|BIG|Big1|big1)$")
_PIECE = re.compile(r"^(.+?)(tp|bt|mid|ex|vertex|bottom|top|extens|exten)$")
#: extension pieces among the AGL's private-use names (radicalex, arrowvertex, arrowhorizex, parenlefttp ...)
_AGL_PUA_PIECES = frozenset(range(0xF8E5, 0xF8E8)) | frozenset(range(0xF8EB, 0xF900))
_SERIF = re.compile(r"^(copyright|registered|trademark)(serif|sans)$")


def gbk_decode(name: str) -> str | None:
    """Founder ``cjkXXXX``: XXXX is the GBK code of the glyph."""
    m = _GBK.match(name)
    if not m:
        return None
    raw = bytes.fromhex(m.group(1))
    if not 0x81 <= raw[0] <= 0xFE:
        return None
    try:
        u = raw.decode("gbk")
    except UnicodeDecodeError:
        return None
    return u if len(u) == 1 and not LF.is_insane(u) and not u.isspace() else None


def _require_agl() -> Any:
    if _AGL is None:
        raise RuntimeError("fontTools is not installed (dev extra): the glyph remap cannot be learned")
    return _AGL


def name_to_unicode(name: str | None) -> tuple[str | None, str | None]:
    """(text, kind) of a glyph name; kind ``gbk`` / ``tex`` / ``agl`` / ``size`` / ``space`` / ``piece`` (an
    extension piece: its base delimiter, or None) / None."""
    agl = _require_agl()
    if not name or name == ".notdef":
        return None, None
    if name in SPACE_NAMES:
        return " ", "space"
    g = gbk_decode(name)
    if g:
        return g, "gbk"
    base = name.split(".")[0] if not name.startswith(".") else name
    serif = _SERIF.match(base)
    if serif:
        base = serif.group(1)
    if base in TEX:
        return TEX[base], "tex"
    u = agl.toUnicode(base)
    if u and not any(0xE000 <= ord(ch) <= 0xF8FF for ch in u):
        return u, "agl"
    if u and any(ord(ch) in _AGL_PUA_PIECES for ch in u):
        return _piece_base(base), "piece"
    m = _SIZE.match(base)
    if m:
        v = TEX.get(m.group(1)) or agl.toUnicode(m.group(1))
        if v and not any(0xE000 <= ord(ch) <= 0xF8FF for ch in v):
            return v, "size"
    if _PIECE.match(base):
        v = _piece_base(base)
        if v:
            return v, "piece"
    return None, None


def _piece_base(base: str) -> str | None:
    """The delimiter an extension piece belongs to (``parenleftbt`` -> ``(``), or None (``braceex``)."""
    agl = _require_agl()
    mp = _PIECE.match(base)
    if not mp:
        return None
    v = TEX.get(mp.group(1)) or agl.toUnicode(mp.group(1))
    return v if v and len(v) == 1 and not 0xE000 <= ord(v) <= 0xF8FF else None


def _t1_charstring_names(buf: bytes) -> list[str]:
    """Glyph names of a Type1 program in CharStrings order (FreeType's glyph order, .notdef swapped to 0)."""
    from fontTools.misc.eexec import decrypt

    if buf[:1] == b"\x80":  # PFB segments
        parts, i = [], 0
        while i + 6 <= len(buf) and buf[i] == 0x80 and buf[i + 1] in (1, 2):
            n = int.from_bytes(buf[i + 2:i + 6], "little")
            parts.append((buf[i + 1], buf[i + 6:i + 6 + n]))
            i += 6 + n
        enc = b"".join(p for t, p in parts if t == 2)
    else:
        k = buf.find(b"eexec")
        if k < 0:
            raise ValueError("no eexec")
        enc = buf[k + 5:].lstrip(b"\r\n \t")
        if all(chr(c) in "0123456789abcdefABCDEF" for c in enc[:4]):  # hex (PFA)
            hx = re.sub(rb"[^0-9a-fA-F]", b"", enc.split(b"cleartomark")[0])
            enc = bytes.fromhex(hx[:len(hx) // 2 * 2].decode())
    dec, _ = decrypt(enc, 55665)
    dec = dec[4:]
    k = dec.find(b"/CharStrings")
    if k < 0:
        raise ValueError("no CharStrings")
    p = dec.find(b"begin", k) + 5
    names: list[str] = []
    pat = re.compile(rb"\s*/([^\s/\[\]{}()<>]+)\s+(\d+)\s+(\S+)\s")
    end = re.compile(rb"\s*(ND|\|-|noaccess def|def)")
    while True:
        mt = pat.match(dec, p)
        if not mt:
            break
        names.append(mt.group(1).decode("latin-1"))
        p = mt.end() + int(mt.group(2))
        e = end.match(dec, p)
        p = e.end() if e else p
    if ".notdef" in names and names[0] != ".notdef":
        i = names.index(".notdef")
        names[0], names[i] = names[i], names[0]
    return names


def parse_program(ext: str, buf: bytes | None) -> dict[str, Any]:
    """gid -> glyph name (``names``) and gid -> Unicode from a cmap (``uni``) of one embedded font program (pure)."""
    res: dict[str, Any] = {"kind": "none", "names": {}, "uni": {}}
    if not buf:
        res["kind"] = "not_embedded"
        return res
    if ext == "cff":
        from fontTools.cffLib import CFFFontSet

        cff = CFFFontSet()
        cff.decompile(io.BytesIO(buf), None)
        top = cff[cff.fontNames[0]]
        if hasattr(top, "ROS"):
            res["kind"] = "cff_cid"  # CID-keyed: names are cidNNNNN
            return res
        res["kind"] = "cff"
        res["names"] = dict(enumerate(top.charset))
    elif ext in ("pfa", "pfb"):
        res["kind"] = "type1"
        res["names"] = dict(enumerate(_t1_charstring_names(buf)))
    elif ext in ("ttf", "otf"):
        from fontTools.ttLib import TTFont

        f = TTFont(io.BytesIO(buf), lazy=True, fontNumber=0)
        order = f.getGlyphOrder()
        named = [n for n in order if not GENERIC.match(n) and n != ".notdef"]
        res["kind"] = ext
        if len(named) >= 0.3 * max(len(order), 1):
            res["names"] = dict(enumerate(order))
        try:
            g2i = {n: i for i, n in enumerate(order)}
            for t in f["cmap"].tables:
                if (t.platformID, t.platEncID) in ((3, 1), (3, 10), (0, 3), (0, 4), (0, 1)):
                    for cp, gn in sorted(t.cmap.items()):
                        gi = g2i.get(gn)
                        if gi is not None and not 0xE000 <= cp <= 0xF8FF and cp >= 32:
                            res["uni"].setdefault(gi, chr(cp))
                    break
        except Exception:  # noqa: BLE001 - a broken cmap only loses the fallback
            pass
    return res


def font_program(doc: pymupdf.Document, xref: int) -> tuple[str, bytes | None]:
    """(extension, program bytes) of an embedded font (PyMuPDF work: under the caller's lock)."""
    _name, ext, _typ, buf = doc.extract_font(xref)[:4]
    return ext, buf or None


def type3_raw(doc: pymupdf.Document, xref: int) -> tuple[dict[int, str], dict[int, bytes]]:
    """/Differences names and CharProc streams per char code of a Type3 font (PyMuPDF work: under the lock)."""
    enc = doc.xref_get_key(xref, "Encoding")
    if enc[0] == "xref":
        s = doc.xref_get_key(int(enc[1].split()[0]), "Differences")
    elif enc[0] == "dict":
        m = re.search(r"/Differences\s*(\[.*?\])", enc[1], re.S)
        s = ("array", m.group(1)) if m else ("null", "")
    else:
        s = ("null", "")
    names: dict[int, str] = {}
    if s[0] == "array":
        code = 0
        for tok in re.findall(r"/[^\s/\[\]]+|\d+", s[1]):
            if tok[0] == "/":
                names[code] = tok[1:]
                code += 1
            else:
                code = int(tok)
    cp = doc.xref_get_key(xref, "CharProcs")
    body = doc.xref_object(int(cp[1].split()[0])) if cp[0] == "xref" else cp[1] if cp[0] == "dict" else ""
    refs = dict(re.findall(r"/(\S+?)\s+(\d+) 0 R", body))
    procs: dict[int, bytes] = {}
    cache: dict[str, bytes] = {}
    for code, name in names.items():
        ref = refs.get(name)
        if ref is None:
            continue
        if ref not in cache:
            cache[ref] = doc.xref_stream(int(ref)) or b""
        procs[code] = cache[ref]
    return names, procs


def proc_hash(raw: bytes) -> str:
    """CharProc identity without its d0/d1 metrics line (the same bitmap at another advance is the same glyph)."""
    head = raw[:80]
    if b" d1\n" in head or b" d0\n" in head:
        raw = raw.split(b"\n", 1)[1]
    return hashlib.md5(raw).hexdigest()[:16]


# ----------------------------------------------------------------------------------------------------- method A


class _El:
    """One OCR element touching an unhealthy font: folded OCR string, per-character token marks (0 single unit,
    2 first unit of a multi-unit token, 3 continuation), glyph key ids in reading order, the glyphs' layer bases."""

    __slots__ = ("a", "tok", "keys", "bases", "sim0")

    def __init__(self, a: str, tok: bytes, keys: array, bases: tuple):
        self.a, self.tok, self.keys, self.bases = a, tok, keys, bases
        self.sim0 = None


def element_units(e: dict[str, Any]) -> list[Any]:
    content = e["content"]
    if e["category"] == "display_formula" and "$" not in content and "\\(" not in content and "\\[" not in content:
        content = "$$" + content + "$$"
    units, _, _ = LF.tokenize(content)
    return units


def _tokens(units: list[Any]) -> bytes:
    out = bytearray(len(units))
    n = len(units)
    for i, u in enumerate(units):
        same_prev = i > 0 and units[i - 1].start == u.start and units[i - 1].end == u.end
        same_next = i + 1 < n and units[i + 1].start == u.start and units[i + 1].end == u.end
        out[i] = 3 if same_prev else 2 if same_next else 0
    return bytes(out)


def _target_ok(tgt: str, tok: bytes, i1: int, i2: int) -> bool:
    """Multi-character targets: an f-ligature, or one complete OCR token; never CJK."""
    if len(tgt) <= 1:
        return True
    if any(_is_cjk(ch) for ch in tgt):
        return False
    if tgt in LIGATURES:
        return True
    return (tok[i1] == 2 and all(tok[i] == 3 for i in range(i1 + 1, i2))
            and (i2 >= len(tok) or tok[i2] != 3))


def wild_align(a: str, b: str, wild: list[bool]) -> list[tuple[int, int]]:
    """Banded global alignment; wildcard layer positions match any OCR character. Diagonal (i, j) pairs."""
    la, lb = len(a), len(b)
    w = max(12, abs(la - lb) + 8)
    neg = -1e18
    los: list[int] = []
    rows: list[list[float]] = []
    bps: list[bytearray] = []
    for j in range(lb + 1):
        c = round(j * la / lb) if lb else 0
        lo, hi = max(0, c - w), min(la, c + w)
        los.append(lo)
        row = [neg] * (hi - lo + 1)
        bp = bytearray(hi - lo + 1)
        if j == 0:
            for i in range(lo, hi + 1):
                row[i - lo] = -1.0 * i
                bp[i - lo] = 2
        else:
            plo, prow = los[j - 1], rows[j - 1]
            phi = plo + len(prow) - 1
            bj = b[j - 1]
            wj = wild[j - 1]
            for i in range(lo, hi + 1):
                best, arg = neg, 0
                if i >= 1 and plo <= i - 1 <= phi:  # diagonal
                    v = prow[i - 1 - plo] + (0.5 if wj else (2.0 if a[i - 1] == bj else -1.0))
                    best, arg = v, 0
                if plo <= i <= phi:  # layer character unmatched
                    v = prow[i - plo] - 1.0
                    if v > best:
                        best, arg = v, 1
                if i - 1 >= lo:  # OCR character unmatched
                    v = row[i - 1 - lo] - 1.0
                    if v > best:
                        best, arg = v, 2
                row[i - lo] = best
                bp[i - lo] = arg
        rows.append(row)
        bps.append(bp)
    if not los[lb] <= la <= los[lb] + len(rows[lb]) - 1:
        return []
    i, j = la, lb
    path: list[tuple[int, int]] = []
    while j > 0 or i > 0:
        if j == 0:
            i -= 1
            continue
        arg = bps[j][i - los[j]]
        if arg == 0:
            path.append((i - 1, j - 1))
            i, j = i - 1, j - 1
        elif arg == 1:
            j -= 1
        else:
            i -= 1
    path.reverse()
    return path


def _votes(els: list[_El], remap: dict[int, str], wildkey: bytearray) -> dict[int, Counter]:
    """key id -> Counter(target) from one alignment round. ``remap`` replaces glyph bases; ``wildkey[k]`` marks
    keys whose layer text is untrusted (Type3, unmapped / substitution fonts)."""
    votes: dict[int, Counter] = defaultdict(Counter)
    for el in els:
        a = el.a
        lunits: list[str] = []
        lmap: list[int] = []
        wildg: list[bool] = []
        nunk = 0
        for n, k in enumerate(el.keys):
            base = el.bases[n]
            b = remap.get(k)
            if b is None:
                b = base
                w = (bool(base) and LF.is_insane(base[0])) or bool(wildkey[k])
            else:
                w = False
            wildg.append(w)
            nunk += w
            for ch in b:
                lunits.append(ch)
                lmap.append(n)
        b = "".join(lunits)
        la, lb = len(a), len(b)
        if not la or not lb:
            continue
        parts: dict[int, list[tuple[int, int, int]]] = defaultdict(list)
        ops = LF.align(a, b) if 2 * min(la, lb) / (la + lb) >= MIN_SIM else None
        sim = LF._similarity(ops, la, lb) if ops else 0.0
        if el.sim0 is None:
            el.sim0 = sim
        ng = len(el.keys)
        if ops and sim >= MIN_SIM:
            for n, (t, i1, i2, j1, j2) in enumerate(ops):
                if t == "equal":
                    if i2 - i1 >= 3 or sim >= 0.9:
                        for i, j in zip(range(i1, i2), range(j1, j2)):
                            parts[lmap[j]].append((j, i, i + 1))
                    continue
                if t != "replace" or i2 - i1 > 3 or j2 - j1 > 3:
                    continue
                left = ops[n - 1] if n else None
                right = ops[n + 1] if n + 1 < len(ops) else None
                if not (left and left[0] == "equal" and left[2] - left[1] >= 2 and right and right[0] == "equal"
                        and right[2] - right[1] >= 2):
                    continue
                if i2 - i1 == j2 - j1:
                    for i, j in zip(range(i1, i2), range(j1, j2)):
                        parts[lmap[j]].append((j, i, i + 1))
                elif len({lmap[j] for j in range(j1, j2)}) == 1:  # one glyph <-> 1..3 OCR units
                    parts[lmap[j1]].append((j1, i1, i2))
                    for j in range(j1 + 1, j2):
                        parts[lmap[j]].append((j, i2, i2))
        elif la == lb and la >= 3 and nunk == ng:
            for j in range(lb):
                parts[lmap[j]].append((j, j, j + 1))
        elif nunk >= 0.3 * ng and lb <= MAX_WILD and la <= MAX_WILD and nunk < ng:
            wild = [wildg[g] for g in lmap]
            path = wild_align(a, b, wild)
            if not path:
                continue
            n = len(path)
            exact = [not wild[j] and a[i] == b[j] for i, j in path]
            diag = [q > 0 and path[q][0] == path[q - 1][0] + 1 and path[q][1] == path[q - 1][1] + 1 for q in range(n)]
            q = 0
            while q < n:
                if exact[q]:
                    q += 1
                    continue
                q1 = q
                while q1 < n and not exact[q1]:
                    q1 += 1
                # a run of 1..2 non-matching pairs, exact on both sides (2 each), consecutive on both strings
                if q1 - q <= 2 and q >= 2 and q1 + 2 <= n and all(exact[q - 2:q]) and all(exact[q1:q1 + 2]) \
                        and all(diag[q - 1:q1 + 2]):
                    for r in range(q, q1):
                        i, j = path[r]
                        parts[lmap[j]].append((j, i, i + 1))
                q = q1
            for q in range(n):  # exact pairs inside an exact run of at least 3 vote too
                if exact[q] and q >= 1 and q + 1 < n and exact[q - 1] and exact[q + 1]:
                    i, j = path[q]
                    parts[lmap[j]].append((j, i, i + 1))
        else:
            continue
        need = Counter(lmap)  # a glyph votes only when every one of its layer characters is aligned
        for g, ps in parts.items():
            if len(ps) != need[g]:
                continue
            ps.sort()
            i1, i2 = ps[0][1], max(p[2] for p in ps)
            tgt = "".join(a[x1:x2] for _, x1, x2 in ps)
            if not tgt:
                continue
            if len(tgt) > 1 and not (i2 - i1 == len(tgt) and _target_ok(tgt, el.tok, i1, i2)):
                tgt = _DISSENT
            votes[el.keys[g]][tgt] += 1
    return votes


def _accept(votes: dict[Any, Counter], share: float, nmin: int) -> dict[Any, tuple[str, int, float]]:
    out = {}
    for k, c in votes.items():
        n = sum(c.values())
        if n < nmin:
            continue
        t, m = c.most_common(1)[0]
        if t != _DISSENT and m >= share * n:
            out[k] = (t, n, m / n)
    return out


def _view_char(t: str) -> str | None:
    if len(t) == 1:
        return t
    return LIGATURES.get(t) or MULTI_VIEW.get(t)


# ----------------------------------------------------------------------------------------------------- the remap


class BookRemap:
    """The learned table of one book: glyph key -> character of the structure view, plus records."""

    def __init__(self, table: dict[tuple, str], fonts: dict[str, Any], summary: dict[str, Any],
                 rows: list[list[Any]] | None = None):
        self.table = table
        self.fonts = fonts
        self.summary = summary
        self.rows = rows or []
        self.fids = frozenset(f for f, r in fonts.items() if r.get("mapped"))
        #: after ``learn`` only (not cached): every trusted key with its character and method, identities included
        self.trusted: dict[tuple, tuple[str, str]] = {}
        #: the cache key this table was learned / loaded under (``None`` before it is saved)
        self.key: str | None = None

    # ------------------------------------------------------------------ view

    def needs(self, glyphs: list[Any], boxes: list[list[float]] | None = None) -> bool:
        """The page has glyphs of a remapped font (inside ``boxes`` when given, padded like ``structcheck``)."""
        if not self.fids:
            return False
        for g in glyphs:
            if g.fid in self.fids:
                if boxes is None:
                    return True
                for b in boxes:
                    if b[0] - 2 <= g.cx <= b[2] + 2 and b[1] - 2 <= g.cy <= b[3] + 2:
                        return True
        return False

    def view(self, glyphs: list[Any], keys: list[tuple]) -> tuple[list[Any], int]:
        """Copy of the glyph list with remapped characters (the originals are never modified) and the count."""
        if len(keys) != len(glyphs):
            raise ValueError(f"glyph keys do not join the layer ({len(keys)} != {len(glyphs)})")
        out = list(glyphs)
        changed = 0
        for i, (g, k) in enumerate(zip(glyphs, keys)):
            t = self.table.get(k)
            if t is None or t == g.c or (LF.fold(t) == g.base and not LF.is_insane(g.c)):
                continue
            ng = LF.Glyph(t, LF.fold(t), g.box, g.font, g.roles, g.sup, g.line, g.type3, g.fid, g.oy, g.size)
            ng.eol = g.eol
            out[i] = ng
            changed += 1
        return out, changed

    # ------------------------------------------------------------------ cache

    def to_json(self) -> dict[str, Any]:
        return {"fonts": self.fonts, "summary": self.summary, "map": self.rows}

    @classmethod
    def from_json(cls, data: dict[str, Any]) -> BookRemap:
        rows = data.get("map") or []
        table = {tuple(r[0]): r[1] for r in rows}
        out = cls(table, data.get("fonts") or {}, data.get("summary") or {}, rows)
        out.key = data.get("key")
        return out


def cache_key(sha256: str, rules: str, code: str, ocr: str) -> str:
    return hashlib.sha256("\n".join((str(CACHE_VERSION), sha256, rules, str(pymupdf.VersionBind),
                                     str(FONTTOOLS_VERSION), code, ocr)).encode()).hexdigest()


def load(book_dir: Path | str, key: str | None = None, rules: str | None = None) -> BookRemap | None:
    """The cached remap of a book when its key matches, else None. Without ``key`` (offline structfix, after the
    assembly wrote it) any key of the same ``rules`` version is accepted."""
    try:
        data = json.loads((Path(book_dir) / CACHE_NAME).read_text(encoding="utf-8"))
        if data.get("version") != CACHE_VERSION or (key is not None and data.get("key") != key) \
                or (rules is not None and data.get("rules") != rules):
            return None
        return BookRemap.from_json(data)
    except (OSError, ValueError, KeyError, TypeError, AttributeError, IndexError):
        return None


def save(book_dir: Path | str, key: str, remap: BookRemap, rules: str) -> None:
    path = Path(book_dir) / CACHE_NAME
    remap.key = key
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps({"version": CACHE_VERSION, "key": key, "rules": rules, **remap.to_json()},
                              ensure_ascii=False, sort_keys=True), encoding="utf-8")
    tmp.replace(path)


# ----------------------------------------------------------------------------------------------------- learning


class Collector:
    """Streams the born-digital pages of one book (in the assembly loop) and learns the remap at the end.

    Per page: ``page_needs_keys`` (pure, cheap; call it under the lock right after the layer extraction: it decides
    whether ``page_keys`` is needed) then ``observe`` (pure, outside the lock). A font is *provisionally* unhealthy
    from its first Type3 or unmapped glyph on; elements touching such fonts are kept. After the loop the book's font
    health is known: ``missed_pages`` lists pages whose fonts turned unhealthy only later (substitutions, or a first
    unmapped glyph further on); ``observe(..., only=...)`` adds them. ``learn`` then runs the rounds."""

    def __init__(self) -> None:
        self.kid: dict[tuple, int] = {}
        self.keys: list[tuple] = []
        self.kfid = array("i")
        self.kt3 = bytearray()
        self.kchars: list[Any] = []  # per key: the layer character, or a Counter when it varies
        self.occ = array("l")
        self.fid: dict[str, int] = {}
        self.fnames: list[str] = []
        self.prov: set[int] = set()
        self.missed: dict[int, frozenset[int]] = {}
        self.stored: set[tuple[int, int]] = set()
        self.keyed: set[int] = set()
        self.els: list[_El] = []
        self.pages = 0
        self.error: str | None = None  # set by the caller when a page step failed: learning is skipped

    def _fid(self, name: str) -> int:
        v = self.fid.get(name)
        if v is None:
            v = self.fid[name] = len(self.fnames)
            self.fnames.append(name)
        return v

    def page_needs_keys(self, index: int, glyphs: list[Any]) -> bool:
        here: set[int] = set()
        last = None
        lf = -1
        for g in glyphs:
            if g.fid != last:
                last, lf = g.fid, self._fid(g.fid)
            here.add(lf)
            if lf not in self.prov and (g.type3 or LF.is_insane(g.c)):
                self.prov.add(lf)
        self.pages += 1
        missed = here - self.prov
        if missed:
            self.missed[index] = frozenset(missed)
        return bool(here & self.prov)

    def _key(self, k: tuple, g: Any, t3: int, first: bool = True) -> int:
        v = self.kid.get(k)
        if v is None:
            v = self.kid[k] = len(self.keys)
            self.keys.append(k)
            self.kfid.append(self._fid(g.fid))
            self.kt3.append(t3)
            self.kchars.append(g.c)
            self.occ.append(0)
        elif first:  # a page keyed again (second pass) does not count its characters twice
            c = self.kchars[v]
            if isinstance(c, Counter):
                c[g.c] += 1
            elif c != g.c:
                self.kchars[v] = Counter({c: self.occ[v], g.c: 1})
        return v

    def observe(self, index: int, elements: list[dict[str, Any]], glyphs: list[Any], keyed: tuple[list[tuple], bytearray],
                only: frozenset[int] | None = None) -> None:
        """Keep the elements of one page that touch provisional fonts (``only``: these fonts, second pass)."""
        keys, t3s = keyed
        if len(keys) != len(glyphs):
            raise ValueError(f"glyph keys do not join the layer ({len(keys)} != {len(glyphs)})")
        first = index not in self.keyed
        self.keyed.add(index)
        kids = array("i")
        for g, k, t3 in zip(glyphs, keys, t3s):
            v = self._key(k, g, t3, first)
            kids.append(v)
            if first:
                self.occ[v] += 1
        want = self.prov if only is None else only
        kfid = self.kfid
        listed = [(n, e) for n, e in enumerate(elements) if e.get("bbox") is not None]
        per = LF.assign(glyphs, [[float(v) for v in e["bbox"]] for _, e in listed])
        for (n, e), idx in zip(listed, per):
            if not idx or (index, n) in self.stored or e.get("category") not in CATS or e.get("category_ocr") \
                    or not isinstance(e.get("content"), str) or not e["content"]:
                continue
            if not any(kfid[kids[i]] in want for i in idx):
                continue
            units = element_units(e)
            if not units:
                continue
            order = LF.reading_order(glyphs, idx)
            self.stored.add((index, n))
            self.els.append(_El("".join(u.base for u in units), _tokens(units),
                                array("i", (kids[i] for i in order)), tuple(glyphs[i].base for i in order)))

    def missed_pages(self, unhealthy: set[str]) -> dict[int, frozenset[int]]:
        bad = {self.fid[f] for f in unhealthy if f in self.fid}
        return {p: frozenset(m & bad) for p, m in self.missed.items() if m & bad}

    # ------------------------------------------------------------------ book level

    def program_xrefs(self, unhealthy: set[str]) -> tuple[list[int], list[int]]:
        """(non-Type3 xrefs, Type3 xrefs) of the unhealthy fonts' keys, for ``font_program`` / ``type3_raw``."""
        bad = {self.fid[f] for f in unhealthy if f in self.fid}
        plain, t3 = set(), set()
        for v, k in enumerate(self.keys):
            if k[0] == "x" and self.kfid[v] in bad:
                (t3 if self.kt3[v] else plain).add(k[1])
        return sorted(plain), sorted(t3)

    def _layer_char(self, v: int) -> str:
        c = self.kchars[v]
        return c.most_common(1)[0][0] if isinstance(c, Counter) else c

    def learn(self, health: dict[str, str | None], programs: dict[int, dict[str, Any]],
              type3: dict[int, tuple[dict[int, str], dict[int, str]]]) -> BookRemap:
        """Run method A, B and the arbitration. ``health``: font id -> ``BookFix.font_health``; ``programs``:
        xref -> ``parse_program`` result; ``type3``: xref -> (code -> name, code -> charproc hash)."""
        bad = {self.fid[f]: r for f, r in health.items() if r in UNHEALTHY and f in self.fid}
        nkeys = len(self.keys)
        badkey = bytearray(nkeys)
        wildkey = bytearray(nkeys)
        for v in range(nkeys):
            r = bad.get(self.kfid[v])
            if r is not None:
                badkey[v] = 1
                wildkey[v] = 1 if (self.kt3[v] or r in ("substitutions", "unmapped_glyphs")) else 0
            elif self.kt3[v]:
                wildkey[v] = 1
        els = [el for el in self.els if any(badkey[k] for k in el.keys)]
        # ---------------------------------------------------------------- method B per key
        bname: dict[int, str] = {}
        bval: dict[int, tuple[str, str]] = {}  # key -> (text, kind); pieces kept with text ""
        hashes: dict[int, str] = {}
        for v in range(nkeys):
            if not badkey[v]:
                continue
            k = self.keys[v]
            if k[0] != "x":
                continue
            xr, gid = k[1], k[2]
            if self.kt3[v]:
                names, procs = type3.get(xr, ({}, {}))
                nm = names.get(gid)
                if procs.get(gid):
                    hashes[v] = procs[gid]
                u, kind = name_to_unicode(nm) if nm else (None, None)
            else:
                pr = programs.get(xr) or {}
                nm = (pr.get("names") or {}).get(gid)
                u, kind = name_to_unicode(nm) if nm else (None, None)
                if u is None and kind is None and (pr.get("uni") or {}).get(gid):
                    u, kind = pr["uni"][gid], "cmap"
            if nm:
                bname[v] = nm
            if kind == "piece":
                bval[v] = (u or "", "piece")
            elif u:
                bval[v] = (u, kind)
        # ---------------------------------------------------------------- pooling
        t3_by_name = _t3_name_pooling(type3)
        pool: list[Any] = list(range(nkeys))
        for v in range(nkeys):
            if not badkey[v]:
                continue
            nm = bname.get(v)
            if self.kt3[v]:
                if t3_by_name and nm:
                    pool[v] = ("t3n", nm)
                elif v in hashes:
                    pool[v] = ("h", hashes[v])
            elif nm and not GENERIC.match(nm) and self.keys[v][0] == "x":
                pool[v] = ("nm", LF.strip_font(self.fnames[self.kfid[v]]), nm)

        def pooled(votes: dict[int, Counter]) -> dict[Any, Counter]:
            out: dict[Any, Counter] = defaultdict(Counter)
            for k, c in votes.items():
                out[pool[k]].update(c)
            return out

        # ---------------------------------------------------------------- method A rounds
        fixed = {v: LF.fold(t) for v, (t, kind) in bval.items() if kind == "gbk"}
        remap: dict[int, str] = dict(fixed)
        rounds = 0
        votes: dict[int, Counter] = {}
        for _ in range(MAX_ROUNDS):
            rounds += 1
            votes = _votes(els, remap, wildkey)
            boot = _accept(pooled(votes), BOOT_SHARE, BOOT_VOTES)
            new = dict(fixed)
            for v in range(nkeys):
                hit = boot.get(pool[v])
                if hit is not None and v not in fixed:
                    new[v] = hit[0]
            if set(new) <= set(remap):
                break
            remap = new
        accA = _accept(pooled(votes), GATE_SHARE, GATE_VOTES)
        # ---------------------------------------------------------------- arbitration per font
        shared: Counter = Counter()
        agree: Counter = Counter()
        for v in range(nkeys):
            if not badkey[v]:
                continue
            a = accA.get(pool[v])
            b = bval.get(v)
            if a is not None and b is not None and b[1] not in ("piece", "gbk", "space"):
                f = self.kfid[v]
                shared[f] += 1
                agree[f] += LF.fold(b[0]) == a[0]
        standard = {f for f in shared if shared[f] >= AB_MIN_SHARED and agree[f] >= AB_MIN_AGREE * shared[f]}
        # Type3 name pooling: a font takes the pooled names only when its own voted glyphs agree with them (a dice
        # font may reuse a text font's names for other bitmaps)
        own: Counter = Counter()
        own_agree: Counter = Counter()
        for v, c in votes.items():
            if self.kt3[v] and badkey[v] and self.keys[v][0] == "x" and isinstance(pool[v], tuple) \
                    and pool[v][0] == "t3n":
                a = accA.get(pool[v])
                own[self.keys[v][1]] += sum(c.values())
                own_agree[self.keys[v][1]] += c[a[0]] if a else 0
        t3_confirmed = {x for x, n in own.items() if n >= T3_CONFIRM_VOTES and own_agree[x] >= T3_CONFIRM_SHARE * n}
        # GBK sanity: where A covers at least 5 decoded glyphs of a font, the decoder must agree on 90 % of them
        gbk_shared: Counter = Counter()
        gbk_agree: Counter = Counter()
        for v, (t, kind) in bval.items():
            a = accA.get(pool[v])
            if kind == "gbk" and a is not None:
                gbk_shared[self.kfid[v]] += 1
                gbk_agree[self.kfid[v]] += LF.fold(t) == a[0]
        gbk_doubt = {f for f, n in gbk_shared.items() if n >= AB_MIN_SHARED and gbk_agree[f] < AB_MIN_AGREE * n}
        rows: list[list[Any]] = []
        table: dict[tuple, str] = {}
        trusted: dict[tuple, tuple[str, str]] = {}
        stats: dict[int, Counter] = defaultdict(Counter)
        for v in range(nkeys):
            f = self.kfid[v]
            if f not in bad:
                continue
            n = self.occ[v]
            layer = self._layer_char(v)
            insane = LF.is_insane(layer)
            st = stats[f]
            st["occ"] += n
            st["keys"] += 1
            st["insane_occ"] += n * insane
            b = bval.get(v)
            a = accA.get(pool[v])
            tgt = method = None
            if self.kt3[v] and t3_by_name and a is not None and isinstance(pool[v], tuple) \
                    and pool[v][0] == "t3n" and self.keys[v][1] not in t3_confirmed:
                a = None  # a name-pooled mapping in a Type3 font whose own glyphs never confirmed the names
            if b is not None and b[1] == "piece":
                # an extension piece: its base delimiter (the structure view only; never text)
                st["piece_occ"] += n
                if b[0]:
                    tgt, method = b[0], "piece"
                elif a is not None:
                    tgt, method = a[0], "A"
            elif b is not None and b[1] == "gbk" and f not in gbk_doubt:
                tgt, method = b[0], "gbk"
            elif b is not None and b[1] == "gbk":
                if a is not None:
                    tgt, method = a[0], "A"
            elif b is not None and f in standard:
                tgt, method = b[0], "B" if a is None else ("AB" if LF.fold(b[0]) == a[0] else "B>A")
            elif a is not None:
                # A's targets are folded OCR text: where B agrees, its exact character is kept (``∘`` not ``°``)
                tgt, method = (b[0], "AB") if b is not None and b[0].strip() and LF.fold(b[0]) == a[0] else (a[0], "A")
            if a is not None:
                st["A_acc_occ"] += n
            if b is not None and b[1] != "piece":
                st["B_def_occ"] += n
            if tgt is None:
                continue
            st["covered_occ"] += n
            st["insane_covered_occ"] += n * insane
            st[method + "_occ"] += n
            trusted[self.keys[v]] = (tgt, method)
            ch = _view_char(tgt)
            if ch is None or (not insane and (ch == layer or (ch.strip() and LF.fold(ch) == LF.fold(layer)))):
                continue  # identity (or a multi-character target with no one-character form)
            table[self.keys[v]] = ch
            rows.append([list(self.keys[v]), ch, method, a[1] if a else 0, round(a[2], 3) if a else None,
                         bname.get(v), self.fnames[f]])
            st["remapped_keys"] += 1
            st["remapped_occ"] += n
        fonts: dict[str, Any] = {}
        for f, r in sorted(bad.items(), key=lambda x: self.fnames[x[0]]):
            st = stats.get(f, Counter())
            fonts[self.fnames[f]] = {
                "health": r, "names": ("standard" if f in standard else "private" if shared[f] else "unpaired"),
                "shared": shared[f], "agree": agree[f], "mapped": bool(st.get("remapped_keys")),
                **({"gbk_shared": gbk_shared[f], "gbk_agree": gbk_agree[f], "gbk_doubt": f in gbk_doubt}
                   if gbk_shared[f] else {}),
                **{k: st[k] for k in sorted(st)}}
        occ = sum(s["occ"] for s in stats.values())
        cov = sum(s["covered_occ"] for s in stats.values())
        summary = {
            "unhealthy_fonts": len(bad), "remapped_fonts": sum(1 for x in fonts.values() if x["mapped"]),
            "remapped_keys": len(table), "occ": occ, "covered_occ": cov,
            "coverage": round(cov / occ, 4) if occ else None,
            "insane_occ": sum(s["insane_occ"] for s in stats.values()),
            "insane_covered_occ": sum(s["insane_covered_occ"] for s in stats.values()),
            "elements": len(els), "pages_keyed": len(self.keyed), "pages": self.pages, "rounds": rounds,
            "t3_name_pooling": t3_by_name, "standard_fonts": len(standard),
        }
        rows.sort(key=lambda r: (r[6], json.dumps(r[0])))
        out = BookRemap(table, fonts, summary, rows)
        out.trusted = trusted
        return out


def _code_derived(code: int, name: str) -> bool:
    """A glyph name that only spells its char code (``g1A`` at 0x1A, ``a7`` at 7): it carries no glyph identity."""
    for k in range(min(3, len(name) - 1) + 1):
        head, digits = name[:k], name[k:]
        if not (head.isalpha() or not head) or not 1 <= len(digits) <= 4 or not _HEX.match(digits):
            continue
        if int(digits, 16) == code or (digits.isdigit() and int(digits) == code):
            return True
    return False


def _t3_name_pooling(type3: dict[int, tuple[dict[int, str], dict[int, str]]]) -> bool:
    """Pool Type3 glyphs by /Differences name when the names identify glyphs: of the charproc hashes that occur
    in two or more fonts, at least ``T3_NAME_CONSISTENCY`` carry the same name in every font (at least
    ``T3_NAME_MIN`` such hashes), and the names are not just their char codes (most glyphs named ``g<hex code>`` or
    ``a<code>``: pooling those would merge different fonts' glyphs at one code)."""
    names_by_hash: dict[str, set[str]] = defaultdict(set)
    fonts_by_hash: dict[str, set[int]] = defaultdict(set)
    entries = derived = 0
    for xr, (names, procs) in type3.items():
        uses = Counter(names.get(code) for code in procs)
        for code, h in procs.items():
            nm = names.get(code)
            if nm:
                names_by_hash[h].add(nm)
                fonts_by_hash[h].add(xr)
                if uses[nm] == 1:  # a name used at several codes is a placeholder (``g0``): not counted
                    entries += 1
                    derived += _code_derived(code, nm)
    multi = [h for h, fs in fonts_by_hash.items() if len(fs) >= 2]
    if len(multi) < T3_NAME_MIN or derived >= T3_CODE_NAMES * entries:
        return False
    consistent = sum(1 for h in multi if len(names_by_hash[h]) == 1)
    return consistent >= T3_NAME_CONSISTENCY * len(multi)


def read_programs(doc: pymupdf.Document, plain: list[int], t3: list[int], lock: Any) -> tuple[
        dict[int, dict[str, Any]], dict[int, tuple[dict[int, str], dict[int, str]]]]:
    """Method-B inputs: PyMuPDF reads under ``lock`` (one font at a time), parsing and hashing outside it."""
    programs: dict[int, dict[str, Any]] = {}
    for xr in plain:
        try:
            with lock:
                ext, buf = font_program(doc, xr)
            programs[xr] = parse_program(ext, buf)
        except Exception as exc:  # noqa: BLE001 - an unparsable program only loses method B for that font
            programs[xr] = {"kind": "error", "error": f"{type(exc).__name__}: {exc}"[:120], "names": {}, "uni": {}}
    type3: dict[int, tuple[dict[int, str], dict[int, str]]] = {}
    for xr in t3:
        try:
            with lock:
                names, procs = type3_raw(doc, xr)
            type3[xr] = (names, {c: proc_hash(raw) for c, raw in procs.items()})
        except Exception:  # noqa: BLE001
            type3[xr] = ({}, {})
    return programs, type3
