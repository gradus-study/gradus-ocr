"""Deterministic page planning for the re-scan runner (MIT-licensed project file).

Decides per page whether it goes to OCR or is served from the PDF text layer, which
rotation the OCR image needs and whether a double-page scan is split. CPU only.
Threshold constants are module-level and pinned by tests.
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path
import re
from typing import Any

import pymupdf

from .geometry import ROTATIONS
from .layerclass import safe_class

KIND_FULL_OCR = "pdf_full_ocr"
KIND_TEXT_LAYER_FIRST = "pdf_text_layer_first"

#: Minimum extractable (non-space) characters for a page to count as having a text layer.
MIN_TEXT_CHARS = 40
#: Share of U+FFFD / private-use characters above which the text layer is unusable.
MAX_BAD_CHAR_RATIO = 0.02
#: Math-font characters (bullets and spaces excluded) needed to flag a formula page.
MATH_FONT_MIN_CHARS = 3
#: Math-symbol density (and absolute count) above which a page is a formula page.
MATH_SYMBOL_DENSITY = 0.02
MATH_SYMBOL_MIN_COUNT = 6
#: A short text-only page needs fewer vector paths than this to stay a text-layer page.
SHORT_PAGE_MAX_DRAWINGS = 4
#: Scanned pages at or above this width/height ratio (after rotation) are two-page spreads.
SPLIT_ASPECT = 1.25
#: Dots per inch of OCR renders (matches the ovisocr signature default).
DEFAULT_DPI = 170

#: Fonts that only ever typeset mathematics: any characters in them flag a formula page.
#: Subset prefixes (``ABCDEF+``) are stripped before matching, so ``^`` anchors work.
MATH_FONT_RE = re.compile(
    r"CMMI|CMSY|CMEX|CMBSY|MSAM|MSBM|MT\s*Extra|Cambria\s*Math|Asana|Latin\s*Modern\s*Math|LMMath|"
    r"MathematicalPi|MathTime|MTMI|MTSY|MTEX|EUFM|EUSM|Euclid|Mathematica|Math|"
    r"^r?tx(sy|mi|ex|ia)|^r?px(sy|mi|ex)",
    re.IGNORECASE,
)
#: Fonts that mix text and math (symbol/bullet fonts): only their math code points count.
CODEPOINT_GATED_FONT_RE = re.compile(r"STIX|XITS|Symbol", re.IGNORECASE)
_SUBSET_PREFIX = re.compile(r"^[A-Z]{6}\+")
#: Non-math characters in a Symbol/STIX font above this count flag the page too
#: (a lone bullet or unit sign does not; a page typeset in Symbol does).
GATED_BULK_CHARS = 20
#: Book-level math-font discovery: a font on at least this share of already-flagged pages ...
DISCOVER_FLAGGED_SHARE = 0.30
#: ... and on at most this share of all pages is a math font for the book.
DISCOVER_MAX_PAGE_SHARE = 0.10
#: Discovery needs at least this many flagged pages.
DISCOVER_MIN_FLAGGED = 5
_BULLETS = frozenset("\u2022\u00b7\u2023\u25e6\u25aa\u25a0\u25cf\u25cb\u25a1\u25c6\u25c7\u2219\uf0b7\uf0a7\uf0d8\uf076")
#: Math code points: operators (minus sign U+2212 excluded), supplemental operators,
#: mathematical alphanumerics, and Greek letters. Greek counts because Symbol/STIX typeset
#: variables with it; Omega (ohm sign) and mu (micro) are excluded since datasheet units
#: (kOhm, uF) would otherwise flag every page.
_MATH_RANGES = (
    (0x2200, 0x2211), (0x2213, 0x22FF), (0x2A00, 0x2AFF), (0x27C0, 0x27EF), (0x1D400, 0x1D7FF),
    (0x0391, 0x03A8), (0x03AA, 0x03BB), (0x03BD, 0x03C9), (0x2140, 0x214F),
)
_PUA = (0xE000, 0xF8FF)


def map_split_bbox(bbox: list[float], half: str) -> list[float]:
    """Map a norm1000 box of one page half back to the whole page (norm1000)."""
    if half not in ("left", "right"):
        raise ValueError(f"half must be 'left' or 'right': {half!r}")
    x0, y0, x1, y1 = (float(v) for v in bbox)
    offset = 0.0 if half == "left" else 500.0
    return [x0 * 0.5 + offset, y0, x1 * 0.5 + offset, y1]


def _is_symbol_font_math(ch: str) -> bool:
    """Math code point, or a Symbol-encoded private-use glyph (U+F020..U+F0FF, e.g. the
    multiplication sign or a parenthesis of a typeset equation) that is not a bullet."""
    return _is_math_char(ch) or (0xF020 <= ord(ch) <= 0xF0FF and ch not in _BULLETS)


def _is_math_char(ch: str) -> bool:
    code = ord(ch)
    return any(lo <= code <= hi for lo, hi in _MATH_RANGES)


def _font_key(font: str) -> str:
    return _SUBSET_PREFIX.sub("", font)


def page_stats(page: pymupdf.Page) -> dict[str, Any]:
    """Text-layer facts of one page (shared with the text-layer extractor tests)."""
    data = page.get_text("dict", flags=pymupdf.TEXTFLAGS_TEXT)
    chars = 0
    bad = 0
    math_font_chars = 0
    gated_other = 0
    math_symbols = 0
    fonts: Counter[str] = Counter()
    math_fonts: set[str] = set()
    directions: Counter[tuple[int, int]] = Counter()
    for block in data.get("blocks", []):
        if block.get("type") != 0:
            continue
        for line in block.get("lines", []):
            dx, dy = line.get("dir", (1.0, 0.0))
            line_chars = 0
            for span in line.get("spans", []):
                text = span.get("text", "")
                visible = [c for c in text if not c.isspace()]
                n = len(visible)
                if not n:
                    continue
                chars += n
                line_chars += n
                bad += sum(1 for c in visible if c == "\ufffd" or _PUA[0] <= ord(c) <= _PUA[1])
                symbols = sum(1 for c in visible if _is_math_char(c))
                math_symbols += symbols
                font = _font_key(span.get("font", ""))
                fonts[font] += n
                if MATH_FONT_RE.search(font):
                    math_fonts.add(font)
                    math_font_chars += sum(1 for c in visible if c not in _BULLETS)
                elif CODEPOINT_GATED_FONT_RE.search(font):
                    gated = sum(1 for c in visible if _is_symbol_font_math(c))
                    math_fonts.add(font)
                    math_font_chars += gated
                    gated_other += n - gated
            if line_chars:
                directions[(round(dx), round(dy))] += line_chars
    if gated_other >= GATED_BULK_CHARS:
        math_font_chars += gated_other  # a page set largely in Symbol/STIX is formulas, not bullets
    return {
        "chars": chars,
        "bad_chars": bad,
        "math_font_chars": math_font_chars,
        "math_symbols": math_symbols,
        "math_fonts": sorted(math_fonts),
        "fonts": fonts,
        "directions": directions,
    }


def text_correction(page: pymupdf.Page, directions: Counter[tuple[int, int]]) -> int:
    """Clockwise rotation (0/90/180/270) that makes the page's text upright.

    ``get_text`` reports line directions in the unrotated page frame; the rendered
    page additionally turns clockwise by ``page.rotation``.
    """
    if not directions:
        return 0
    (dx, dy), _ = sorted(directions.items(), key=lambda kv: (-kv[1], kv[0]))[0]
    turned = {(1, 0): 0, (0, 1): 90, (-1, 0): 180, (0, -1): 270}.get((dx, dy), 0)
    content = (page.rotation + turned) % 360
    return (360 - content) % 360


def _has_images(page: pymupdf.Page) -> bool:
    try:
        return bool(page.get_image_info())
    except Exception:
        return bool(page.get_images())


def _rotated_aspect(page: pymupdf.Page, rotation: int) -> float:
    rect = page.rect
    width, height = (rect.height, rect.width) if rotation in (90, 270) else (rect.width, rect.height)
    return width / height if height else 0.0


def _entry(index: int, action: str, rotation: int, split: str, reason: str, scan: bool) -> dict[str, Any]:
    return {
        "page_index": index,
        "action": action,
        "rotation": rotation,
        "split": split,
        "reason": reason,
        "scan": scan,
    }


def discover_math_fonts(
    page_fonts: list[Counter[str]], flagged: list[int]
) -> set[str]:
    """Fonts typical of the already-flagged pages but rare overall (book-level discovery)."""
    if len(flagged) < DISCOVER_MIN_FLAGGED or not page_fonts:
        return set()
    on_flagged: Counter[str] = Counter()
    overall: Counter[str] = Counter()
    for index, fonts in enumerate(page_fonts):
        overall.update(fonts.keys())
    for index in flagged:
        on_flagged.update(page_fonts[index].keys())
    found: set[str] = set()
    for font, count in on_flagged.items():
        if (
            count >= DISCOVER_FLAGGED_SHARE * len(flagged)
            and overall[font] <= DISCOVER_MAX_PAGE_SHARE * len(page_fonts)
            and not MATH_FONT_RE.search(font)
        ):
            found.add(font)
    return found


def _bookmark_pages(doc: pymupdf.Document) -> set[int]:
    try:
        return {page - 1 for _, _, page in doc.get_toc() if 1 <= page <= doc.page_count}
    except Exception:
        return set()


#: Layer classes (``layerclass``) that are not a real text layer.
FAKE_LAYER_CLASSES = frozenset({"ocr_invisible", "image_overlay"})
#: Fast mode is only offered for books with more pages than this ...
FAST_MODE_MIN_PAGES = 2000
#: ... and at least this share of pages with a born-digital usable text layer.
FAST_MODE_MIN_SHARE = 0.95


def _usable_flags(page: pymupdf.Page, index: int, stats: dict[str, Any], bookmarks: set[int]) -> tuple[bool, bool, bool]:
    """``(usable, short_ok, fake)`` of one page: shared by planning and the fast-mode rule so they agree.

    ``fake``: the text is an invisible OCR layer or lies under a full-page scan image. A page whose
    analysis fails counts as class ``none``, never as fake."""
    chars = stats["chars"]
    usable = chars >= MIN_TEXT_CHARS and stats["bad_chars"] <= MAX_BAD_CHAR_RATIO * chars
    layer = safe_class(page) if chars else "none"
    fake = layer in FAKE_LAYER_CLASSES
    stats["layer_class"] = layer
    if fake:
        usable = False
    short_ok = False
    if not usable and chars and not fake and stats["bad_chars"] <= MAX_BAD_CHAR_RATIO * chars:
        if index in bookmarks:
            short_ok = True  # bookmark target: keep the text so the heading matches
        elif not _has_images(page) and len(page.get_cdrawings()) < SHORT_PAGE_MAX_DRAWINGS:
            short_ok = True  # short text-only page (title, divider, last page)
    return usable, short_ok, fake


def fast_mode_eligible(pdf_path: Path) -> tuple[bool, dict[str, Any]]:
    """Fast-mode rule: more than 2000 pages and >= 95 % of them have a born-digital usable text layer
    (invisible OCR layers and text under a scan image count as not usable; short text-only pages count as
    usable exactly as in ``plan_pages``). Cheap: returns early for short books."""
    with pymupdf.open(pdf_path) as doc:
        stats: dict[str, Any] = {"pages": doc.page_count, "usable_born_digital": 0, "share": 0.0}
        if doc.page_count <= FAST_MODE_MIN_PAGES:
            return False, stats
        bookmarks = _bookmark_pages(doc)
        for index, page in enumerate(doc):
            st = page_stats(page)
            usable, short_ok, fake = _usable_flags(page, index, st, bookmarks)
            if (usable or short_ok) and not fake and st["layer_class"] == "born_digital":
                stats["usable_born_digital"] += 1
    stats["share"] = round(stats["usable_born_digital"] / stats["pages"], 4)
    return stats["usable_born_digital"] >= FAST_MODE_MIN_SHARE * stats["pages"], stats


def plan_pages(pdf_path: Path, kind: str, *, book_rotation: int = 0) -> list[dict[str, Any]]:
    """Plan every page of a PDF.

    Each entry: ``page_index``, ``action`` (``ocr`` | ``text_layer``), ``rotation``,
    ``split`` (``none`` | ``vertical``), ``reason`` and ``scan`` (no usable text layer).
    Pages with a text layer take their rotation from it; scan pages use ``book_rotation``.
    """
    if kind not in (KIND_FULL_OCR, KIND_TEXT_LAYER_FIRST):
        raise ValueError(f"unsupported kind: {kind!r}")
    if book_rotation not in ROTATIONS:
        raise ValueError(f"book_rotation must be one of {ROTATIONS}: {book_rotation!r}")
    plan: list[dict[str, Any]] = []
    with pymupdf.open(pdf_path) as doc:
        bookmarks = _bookmark_pages(doc) if kind == KIND_TEXT_LAYER_FIRST else set()
        pass_one: list[dict[str, Any]] = []
        for index in range(doc.page_count):
            page = doc[index]
            stats = page_stats(page)
            chars = stats["chars"]
            usable, short_ok, fake = _usable_flags(page, index, stats, bookmarks)
            stats["usable"] = usable or short_ok
            stats["fake_layer"] = fake
            stats["short"] = short_ok
            stats["has_images"] = None
            pass_one.append(stats)
        flagged = [
            i for i, st in enumerate(pass_one)
            if st["usable"] and (st["math_font_chars"] >= MATH_FONT_MIN_CHARS or _symbols_flag(st))
        ]
        book_fonts = (
            discover_math_fonts([st["fonts"] for st in pass_one], flagged)
            if kind == KIND_TEXT_LAYER_FIRST else set()
        )
        for index, stats in enumerate(pass_one):
            page = doc[index]
            chars = stats["chars"]
            usable = stats["usable"]
            rotation = text_correction(page, stats["directions"]) if usable else book_rotation
            if stats["fake_layer"] and stats["layer_class"] == "ocr_invisible":
                # an OCR layer's text direction is reliable: rotate the page by it
                rotation = text_correction(page, stats["directions"])
            if stats["fake_layer"]:
                action, reason = "ocr", "ocr_text_layer"
            elif kind == KIND_FULL_OCR:
                action, reason = "ocr", "full_ocr"
            elif not usable:
                if chars == 0 and not _has_images(page) and not page.get_cdrawings():
                    action, reason = "text_layer", "blank"
                else:
                    action, reason = "ocr", "no_text_layer" if chars < MIN_TEXT_CHARS else "bad_text_layer"
            elif stats["math_font_chars"] >= MATH_FONT_MIN_CHARS:
                action, reason = "ocr", "math_font"
            elif _symbols_flag(stats):
                action, reason = "ocr", "math_symbols"
            elif book_fonts and any(stats["fonts"].get(f, 0) >= MATH_FONT_MIN_CHARS for f in book_fonts):
                action, reason = "ocr", "math_font_book"
            else:
                action, reason = "text_layer", "short_text" if stats["short"] else "text_layer"
            split = "none"
            if (
                action == "ocr"
                and not usable
                and not stats["fake_layer"]  # never derive a split from a fake layer
                and _rotated_aspect(page, rotation) >= SPLIT_ASPECT
            ):
                split = "vertical"
            plan.append(_entry(index, action, rotation, split, reason, not usable))
    return plan


def _symbols_flag(stats: dict[str, Any]) -> bool:
    chars = stats["chars"]
    return bool(
        chars
        and stats["math_symbols"] >= MATH_SYMBOL_MIN_COUNT
        and stats["math_symbols"] / chars >= MATH_SYMBOL_DENSITY
    )
