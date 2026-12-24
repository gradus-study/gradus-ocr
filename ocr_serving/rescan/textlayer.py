"""PDF text layer to ``ocr_pages`` elements (MIT-licensed project file).

Produces, per page, elements shaped like OvisOCR3 output (category, content,
norm1000 bbox, ``source: "text_layer"``): text, image (raster and dense vector
figures), running header/footer, headings (PDF bookmarks, else font size and
numbered-heading rules), tables (``find_tables``, HTML), code blocks (``algorithm``)
and figure/table/listing captions. Rule constants are module-level and pinned by tests.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
import html
from pathlib import Path
import re
import statistics
from typing import Any

import pymupdf

from .geometry import rotate_bbox
from .planner import DEFAULT_DPI, page_stats, text_correction

#: Share of sampled pages whose top/bottom band must contain a line for it to be furniture.
HEADER_PAGE_SHARE = 0.30
#: Height share of the page (top and bottom) that counts as the header/footer band.
BAND_FRACTION = 0.08
#: Lines longer than this (characters) are never furniture.
MAX_FURNITURE_CHARS = 80
#: Furniture needs at least this many sampled pages.
MIN_PAGES_FOR_FURNITURE = 3
#: Pages sampled (evenly) to decide furniture, repeated images and the body font size.
SAMPLE_PAGES = 200
#: Position-based furniture: same band, font and size, top edge within this many points.
POSITION_TOLERANCE_PT = 2.0
#: A heading line is at least this much larger than the page's median body size.
HEADING_SIZE_RATIO = 1.2
MAX_HEADING_CHARS = 80
MAX_HEADING_LINES = 2
#: Numbered headings (``1.2 Title``): the line must be this much larger than body text or bold.
NUMBERED_SIZE_RATIO = 1.02
NUMBERED_HEADING_RE = re.compile(r"^\d+(\.\d+)+\.?\s+\S")
#: A font-rule heading whose text recurs on at least this share of pages (and on at least
#: GENERIC_HEADING_MIN_PAGES pages) is a generic sub-heading ("Examples", "See Also"): the adapter
#: has two heading levels only, so such headings would become detached sibling sections.
GENERIC_HEADING_SHARE = 0.01
GENERIC_HEADING_MIN_PAGES = 3
#: ... or at least this many pages regardless of the share.
GENERIC_HEADING_ABS_PAGES = 20
#: Pages with fewer body characters use the document-wide body size for the heading rules.
MIN_BODY_CHARS = 150
HEADING_END_PUNCT = tuple("。.;；,，:：!?！？")
#: Images smaller than this on either side (points) are ornaments, not figures.
MIN_IMAGE_SIDE_PT = 24.0
#: Images covering more than this share of the page (backgrounds, scans) are dropped.
MAX_IMAGE_PAGE_SHARE = 0.85
#: An image digest on at least this share of sampled pages is a repeated logo or rule.
REPEAT_IMAGE_SHARE = 0.30
#: ``find_tables`` is attempted only on pages with at least this many vector paths.
MIN_TABLE_DRAWINGS = 4
MIN_TABLE_ROWS = 2
MIN_TABLE_COLS = 2
MIN_TABLE_FILLED = 0.3
#: Vector figures: dense drawing clusters at least this large (points) with this many paths.
MIN_FIGURE_PATHS = 15
FIGURE_MIN_SIDE_PT = 60.0
#: A cluster that swallows more text than this (characters) is a framed text region, not a figure.
FIGURE_MAX_TEXT_CHARS = 500
#: Code blocks: at least this share of characters monospace, and at least this many characters.
CODE_MONO_SHARE = 0.80
CODE_MIN_CHARS = 12
MONO_FONT_RE = re.compile(
    r"Mono|Courier|Consolas|Menlo|Lucida\s*Console|Inconsolata|Typewriter|CMTT|LMMono|SourceCode|"
    r"Cousine|Monaco|LetterGothic|OCR-?B|UbuntuMono|DejaVuSansMono",
    re.IGNORECASE,
)
_MONO_FLAG = 8
_BOLD_FLAG = 16
#: Margin line numbers: at least this many increasing numeric spans on a page are dropped.
MARGIN_MIN_LINES = 3
MARGIN_MIN_GAP_PT = 10.0
MARGIN_MAX_DIGITS = 4
#: A caption sits within this vertical distance (points) of its image, table or listing.
CAPTION_MAX_GAP_PT = 28.0
MAX_CAPTION_CHARS = 160
CAPTION_RE = re.compile(
    r"^\s*(?:(?:图|表|Figure|Fig\.?|Table|Listing)\s*(?:[A-Z][\.\-]?)?\d+(?:[\.\-－—‐]\d+)*"
    r"|(?:图|表)\s*[一二三四五六七八九十]+)",
    re.IGNORECASE,
)
_CJK = re.compile(r"[㐀-鿿　-〿＀-￯]")
_NUM = re.compile(r"\d+")
_ASCII_DIGITS = re.compile(r"[0-9]+")
_WS = re.compile(r"\s+")
_CTRL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f­]")
#: Private-use bullets (Symbol/Wingdings) mapped to a real bullet.
BULLET_MAP = {c: "•" for c in ""}
_BULLET_TABLE = str.maketrans(BULLET_MAP)

BBox = tuple[float, float, float, float]


# ----------------------------------------------------------------- text blocks


def clean_text(text: str) -> str:
    """Drop control characters (incl. C1) and map private-use bullets to U+2022."""
    return _CTRL.sub("", text).translate(_BULLET_TABLE)


def _line_text(line: dict[str, Any]) -> str:
    return "".join(span.get("text", "") for span in line.get("spans", []))


def join_lines(lines: list[str]) -> str:
    """Join wrapped lines: no space between CJK edges, de-hyphenate ``foo-`` + ``bar``."""
    out = ""
    for raw in lines:
        text = clean_text(raw).strip()
        if not text:
            continue
        if not out:
            out = text
        elif out.endswith("-") and len(out) > 1 and out[-2].isalpha() and text[0].islower():
            out = out[:-1] + text
        elif _CJK.match(text[0]) or _CJK.match(out[-1]):
            out += text
        else:
            out += " " + text
    return out


class _Block:
    __slots__ = ("kind", "bbox", "lines", "line_boxes", "sizes", "bold", "category", "content",
                 "font", "size", "mono_chars", "total_chars", "raw_lines")

    def __init__(self, kind: str, bbox: BBox) -> None:
        self.kind = kind
        self.bbox = bbox
        self.lines: list[str] = []
        self.raw_lines: list[str] = []
        self.line_boxes: list[BBox] = []
        self.sizes: list[float] = []
        self.bold: list[bool] = []
        self.category = "text" if kind == "text" else kind
        self.content = ""
        self.font = ""
        self.size = 0.0
        self.mono_chars = 0
        self.total_chars = 0

    @property
    def text(self) -> str:
        return join_lines(self.lines)


@dataclass
class Furniture:
    """Document-level repeated elements found on sampled pages."""

    keys: set[tuple[str, str]] = field(default_factory=set)
    positions: dict[tuple[str, str, float], list[float]] = field(default_factory=dict)
    digests: set[bytes] = field(default_factory=set)
    generic_headings: set[str] = field(default_factory=set)


def _insert_by_position(blocks: list[_Block], extra: _Block) -> None:
    """Insert ``extra`` before the first block that starts lower on the page."""
    for i, block in enumerate(blocks):
        if block.bbox[1] > extra.bbox[1]:
            blocks.insert(i, extra)
            return
    blocks.append(extra)


def _is_margin_number(text: str) -> bool:
    body = text.strip()
    # ASCII digits only: str.isdigit() also accepts superscripts and circled digits, which int() rejects.
    return _ASCII_DIGITS.fullmatch(body) is not None and len(body) <= MARGIN_MAX_DIGITS


def _margin_drops(lines_data: list[tuple[int, int, list[dict[str, Any]], BBox]]) -> set[tuple[int, int, bool]]:
    """Increasing numeric margin spans (line numbers): ``(block, line, whole_line)`` to drop.

    A numeric span is a line number when it is separated from the text by a gap (same line)
    or sits outside the column of all other text on the page (own line); at least
    MARGIN_MIN_LINES of them must increase strictly down the page.
    """
    cands: list[tuple[int, tuple[int, int, bool], BBox]] = []
    others: list[BBox] = []
    for bi, li, spans, box in lines_data:
        visible = [s for s in spans if s.get("text", "").strip()]
        if len(visible) >= 2 and _is_margin_number(visible[0]["text"]):
            if visible[1]["bbox"][0] - visible[0]["bbox"][2] >= MARGIN_MIN_GAP_PT:
                cands.append((int(visible[0]["text"].strip()), (bi, li, False), box))
                continue
        elif len(visible) == 1 and _is_margin_number(visible[0]["text"]):
            cands.append((int(visible[0]["text"].strip()), (bi, li, True), box))
            continue
        if visible:
            others.append(box)
    if len(cands) < MARGIN_MIN_LINES or not others:
        return set()
    left = min(b[0] for b in others)
    right = max(b[2] for b in others)
    kept = [
        (n, key) for n, key, box in cands
        if not key[2] or box[2] <= left - 2.0 or box[0] >= right + 2.0
    ]
    if len(kept) < MARGIN_MIN_LINES:
        return set()
    numbers = [n for n, _ in kept]
    if any(b <= a for a, b in zip(numbers, numbers[1:])):
        return set()
    return {key for _, key in kept}


def _blocks(page: pymupdf.Page, furniture: Furniture | None = None, images: bool = True) -> list[_Block]:
    """Blocks in displayed-page coordinates (page rotation applied)."""
    matrix = page.rotation_matrix
    data = page.get_text("dict", flags=pymupdf.TEXTFLAGS_TEXT)
    raw_blocks = [b for b in data.get("blocks", []) if b.get("type") == 0]
    lines_data = [
        (bi, li, line.get("spans", []), tuple(line["bbox"]))
        for bi, raw in enumerate(raw_blocks) for li, line in enumerate(raw.get("lines", []))
    ]
    drops = _margin_drops(lines_data)
    out: list[_Block] = []
    for bi, raw in enumerate(raw_blocks):
        block = _Block("text", (0.0, 0.0, 0.0, 0.0))
        boxes: list[BBox] = []
        for li, line in enumerate(raw.get("lines", [])):
            spans = [s for s in line.get("spans", []) if s.get("text", "").strip()]
            if (bi, li, True) in drops:
                continue
            if (bi, li, False) in drops:
                spans = spans[1:]
            if not spans:
                continue
            text = "".join(s.get("text", "") for s in spans)
            if not text.strip():
                continue
            xs0 = min(s["bbox"][0] for s in spans)
            ys0 = min(s["bbox"][1] for s in spans)
            xs1 = max(s["bbox"][2] for s in spans)
            ys1 = max(s["bbox"][3] for s in spans)
            lrect = pymupdf.Rect(xs0, ys0, xs1, ys1) * matrix
            lrect.normalize()
            lbox = (lrect.x0, lrect.y0, lrect.x1, lrect.y1)
            block.lines.append(clean_text(text).strip())
            block.raw_lines.append(clean_text(text).rstrip())
            block.line_boxes.append(lbox)
            boxes.append(lbox)
            block.sizes.append(max(s.get("size", 0.0) for s in spans))
            block.bold.append(all(bool(s.get("flags", 0) & _BOLD_FLAG) or "bold" in s.get("font", "").lower()
                                  for s in spans))
            for s in spans:
                n = len(s.get("text", "").strip())
                block.total_chars += n
                if s.get("flags", 0) & _MONO_FLAG or MONO_FONT_RE.search(s.get("font", "")):
                    block.mono_chars += n
            if not block.font:
                block.font = spans[0].get("font", "")
                block.size = round(spans[0].get("size", 0.0), 1)
        if block.lines:
            block.bbox = _union(boxes)
            out.append(block)
    if images:
        for box in _image_boxes(page, furniture):
            _insert_by_position(out, _Block("image", box))
    return out


def _image_boxes(page: pymupdf.Page, furniture: Furniture | None) -> list[BBox]:
    matrix = page.rotation_matrix
    page_rect = page.rect
    boxes: list[BBox] = []
    for info in _image_infos(page):
        if furniture and info.get("digest") in furniture.digests:
            continue
        rect = pymupdf.Rect(info["bbox"]) * matrix
        rect.normalize()
        rect = rect & page_rect  # clip to the page
        if rect.is_empty or rect.width < MIN_IMAGE_SIDE_PT or rect.height < MIN_IMAGE_SIDE_PT:
            continue
        if rect.width * rect.height > MAX_IMAGE_PAGE_SHARE * page_rect.width * page_rect.height:
            continue
        boxes.append((rect.x0, rect.y0, rect.x1, rect.y1))
    return boxes


def _image_infos(page: pymupdf.Page) -> list[dict[str, Any]]:
    try:
        return page.get_image_info(hashes=True)
    except Exception:
        try:
            return page.get_image_info()
        except Exception:
            return []


def _norm_box(box: BBox, rect: pymupdf.Rect) -> list[float]:
    w, h = rect.width or 1.0, rect.height or 1.0
    vals = [
        (box[0] - rect.x0) / w * 1000.0, (box[1] - rect.y0) / h * 1000.0,
        (box[2] - rect.x0) / w * 1000.0, (box[3] - rect.y0) / h * 1000.0,
    ]
    return [round(min(max(v, 0.0), 1000.0), 1) for v in vals]


def _union(boxes: list[BBox]) -> BBox:
    return (min(b[0] for b in boxes), min(b[1] for b in boxes), max(b[2] for b in boxes), max(b[3] for b in boxes))


# ------------------------------------------------------------------- furniture


def furniture_key(text: str) -> str:
    """Normalised running-line key: digits collapse to ``#``, whitespace and case drop."""
    return _NUM.sub("#", _WS.sub(" ", text.strip())).lower()


def _band(box: BBox, rect: pymupdf.Rect) -> str | None:
    if rect.height <= 0:
        return None
    if box[3] <= rect.y0 + BAND_FRACTION * rect.height:
        return "header"
    if box[1] >= rect.y1 - BAND_FRACTION * rect.height:
        return "footer"
    return None


def _upright_box(box: BBox, rect: pymupdf.Rect, correction: int) -> BBox:
    """Box in the frame where the page text reads upright (for band tests)."""
    if not correction:
        return box
    n = rotate_bbox(_norm_box(box, rect), correction)
    w, h = (rect.height, rect.width) if correction in (90, 270) else (rect.width, rect.height)
    return (n[0] / 1000 * w, n[1] / 1000 * h, n[2] / 1000 * w, n[3] / 1000 * h)


def _upright_rect(rect: pymupdf.Rect, correction: int) -> pymupdf.Rect:
    return pymupdf.Rect(0, 0, rect.height, rect.width) if correction in (90, 270) else pymupdf.Rect(0, 0, rect.width, rect.height)


def _band_candidates(blocks: list[_Block], rect: pymupdf.Rect, correction: int) -> Iterator[tuple[str, _Block, BBox]]:
    upright = _upright_rect(rect, correction)
    for block in blocks:
        if block.kind != "text" or len(block.lines) > 2 or len(block.text) > MAX_FURNITURE_CHARS:
            continue
        ubox = _upright_box(block.bbox, rect, correction)
        band = _band(ubox, upright)
        if band:
            yield band, block, ubox


def _sample_indices(count: int, limit: int) -> list[int]:
    if count <= limit:
        return list(range(count))
    return sorted({round(i * (count - 1) / (limit - 1)) for i in range(limit)})


def detect_furniture(doc: pymupdf.Document) -> Furniture:
    """Repeated header/footer lines (by text key and by position) and repeated images."""
    indices = _sample_indices(doc.page_count, SAMPLE_PAGES)
    furniture = Furniture()
    if len(indices) < MIN_PAGES_FOR_FURNITURE:
        return furniture
    keys: Counter[tuple[str, str]] = Counter()
    pos: dict[tuple[str, str, float, int], list[float]] = {}
    digests: Counter[bytes] = Counter()
    for i in indices:
        page = doc[i]
        correction = text_correction(page, page_stats(page)["directions"])
        blocks = _blocks(page, images=False)
        seen_pos: set[tuple[str, str, float, int]] = set()
        page_keys: set[tuple[str, str]] = set()
        for band, block, ubox in _band_candidates(blocks, page.rect, correction):
            page_keys.add((band, furniture_key(block.text)))
            pkey = (band, block.font, block.size, int(ubox[1] // (2 * POSITION_TOLERANCE_PT)))
            if pkey not in seen_pos:
                seen_pos.add(pkey)
                pos.setdefault(pkey, []).append(ubox[1])
        keys.update(page_keys)
        digests.update({info["digest"] for info in _image_infos(page) if info.get("digest")})
    need = HEADER_PAGE_SHARE * len(indices)
    furniture.keys = {key for key, n in keys.items() if n >= need and key[1]}
    for (band, font, size, _), ys in pos.items():
        if len(ys) >= need:
            furniture.positions.setdefault((band, font, size), []).append(sum(ys) / len(ys))
    furniture.digests = {d for d, n in digests.items() if n >= REPEAT_IMAGE_SHARE * len(indices)}
    return furniture


def heading_key(text: str) -> str:
    """Normalised heading text for the generic-heading count: spaces, case and digits dropped."""
    return _NUM.sub("#", _compact(text))


def detect_generic_headings(
    doc: pymupdf.Document, toc: dict[int, list[tuple[int, str]]], body: float
) -> set[str]:
    """Heading texts that recur across the book (estimated from SAMPLE_PAGES evenly spaced pages).

    Only pages without a bookmark entry count: bookmark-matched headings are never generic.
    """
    indices = _sample_indices(doc.page_count, SAMPLE_PAGES)
    counts: Counter[str] = Counter()
    seen_pages = 0
    for i in indices:
        if toc.get(i):
            continue
        seen_pages += 1
        blocks = _apply_numbered_rule(_apply_font_rule(_blocks(doc[i], images=False), body), body)
        counts.update({heading_key(b.text) for b in blocks if b.kind == "text" and b.category == "paragraph_title"})
    if not seen_pages:
        return set()
    scale = doc.page_count / seen_pages
    threshold = min(max(GENERIC_HEADING_MIN_PAGES, GENERIC_HEADING_SHARE * doc.page_count), GENERIC_HEADING_ABS_PAGES)
    exact = len(indices) == doc.page_count
    return {
        key for key, n in counts.items()
        if key and (n >= threshold if exact else (n >= 2 and n * scale >= threshold))
    }


def _body_size(doc: pymupdf.Document) -> float:
    sizes: Counter[float] = Counter()
    for i in _sample_indices(doc.page_count, 40):
        for block in _blocks(doc[i], images=False):
            for text, size in zip(block.lines, block.sizes):
                sizes[round(size, 1)] += len(text.strip())
    return sizes.most_common(1)[0][0] if sizes else 0.0


# ------------------------------------------------------------------- headings


def _compact(text: str) -> str:
    return re.sub(r"[\s ]+", "", text).lower()


def heading_matches(acc: str, title: str) -> bool:
    """Whether accumulated block text ``acc`` is the bookmark ``title`` (both compacted)."""
    if not acc or not title:
        return False
    if acc == title:
        return True
    if len(title) >= 4 and title in acc and len(acc) <= len(title) + 12:
        return True
    return len(acc) >= 4 and acc in title and len(title) <= len(acc) + 12


def _match_leading_lines(block: _Block, title: str) -> int:
    acc = ""
    for count, line in enumerate(block.lines[:3], 1):
        acc += _compact(line)
        if heading_matches(acc, title):
            return count
    return 0


def _slice_block(block: _Block, lo: int, hi: int) -> _Block:
    part = _Block("text", _union(block.line_boxes[lo:hi]))
    part.lines, part.raw_lines = block.lines[lo:hi], block.raw_lines[lo:hi]
    part.line_boxes, part.sizes, part.bold = block.line_boxes[lo:hi], block.sizes[lo:hi], block.bold[lo:hi]
    part.font, part.size = block.font, block.size
    part.mono_chars, part.total_chars = block.mono_chars, block.total_chars
    return part


def _split_block(block: _Block, count: int, category: str) -> list[_Block]:
    head = _slice_block(block, 0, count)
    head.category = category
    parts = [head]
    if count < len(block.lines):
        parts.append(_slice_block(block, count, len(block.lines)))
    return parts


def _apply_bookmarks(blocks: list[_Block], toc_entries: list[tuple[int, str]]) -> list[_Block]:
    out = list(blocks)
    for level, title in toc_entries:
        want = _compact(title)
        for i, block in enumerate(out):
            if block.kind != "text" or block.category != "text":
                continue
            count = _match_leading_lines(block, want)
            if count:
                out[i:i + 1] = _split_block(block, count, "doc_title" if level == 1 else "paragraph_title")
                break
    return out


def _page_median(blocks: list[_Block], body: float) -> float:
    sizes: list[float] = []
    for block in blocks:
        if block.kind == "text" and block.category == "text":
            for text, size in zip(block.lines, block.sizes):
                sizes.extend([size] * len(text.strip()))
    return statistics.median(sizes) if len(sizes) >= MIN_BODY_CHARS else body


def _apply_font_rule(blocks: list[_Block], body: float) -> list[_Block]:
    median = _page_median(blocks, body)
    if not median:
        return blocks
    for block in blocks:
        if block.kind != "text" or block.category != "text":
            continue
        text = block.text
        if (
            len(block.lines) <= MAX_HEADING_LINES
            and len(text) <= MAX_HEADING_CHARS
            and min(block.sizes) >= HEADING_SIZE_RATIO * median
            and not text.endswith(HEADING_END_PUNCT)
        ):
            block.category = "paragraph_title"
    return blocks


def _apply_numbered_rule(blocks: list[_Block], body: float) -> list[_Block]:
    """``1.2 Title`` as the block's first line, set apart from body text by size or weight."""
    median = _page_median(blocks, body)
    if not median:
        return blocks
    out: list[_Block] = []
    for block in blocks:
        if block.kind == "text" and block.category == "text":
            first = block.lines[0]
            if (
                NUMBERED_HEADING_RE.match(first)
                and len(first) <= MAX_HEADING_CHARS
                and not first.endswith(HEADING_END_PUNCT)
                and (block.sizes[0] >= NUMBERED_SIZE_RATIO * median or block.bold[0])
                and (len(block.lines) == 1 or block.sizes[0] != block.sizes[1] or block.bold[0] != block.bold[1])
            ):
                out.extend(_split_block(block, 1, "paragraph_title"))
                continue
        out.append(block)
    return out


# ----------------------------------------------------------------------- code


def _is_mono(block: _Block) -> bool:
    return (
        block.kind == "text" and block.category == "text" and block.total_chars > 0
        and block.mono_chars >= CODE_MONO_SHARE * block.total_chars
    )


def _apply_code_rule(blocks: list[_Block]) -> list[_Block]:
    """Monospace blocks become ``algorithm``; adjacent monospace blocks merge into one listing."""
    out: list[_Block] = []
    group: list[_Block] = []

    def flush() -> None:
        nonlocal group
        if group and sum(b.total_chars for b in group) >= CODE_MIN_CHARS:
            left = min(b.bbox[0] for b in group)
            char_w = max(group[0].size, 1.0) * 0.6
            rows = []
            for block in group:
                for raw, box in zip(block.raw_lines, block.line_boxes):
                    indent = max(0, int(round((box[0] - left) / char_w)))
                    rows.append(" " * indent + raw.strip())
            merged = _Block("text", _union([b.bbox for b in group]))
            merged.lines = [r.strip() for r in rows]
            merged.total_chars = sum(b.total_chars for b in group)
            merged.mono_chars = sum(b.mono_chars for b in group)
            merged.font, merged.size = group[0].font, group[0].size
            merged.category = "algorithm"
            merged.content = "\n".join(rows)
            out.append(merged)
        else:
            out.extend(group)
        group = []

    for block in blocks:
        if _is_mono(block):
            if group and block.bbox[1] - group[-1].bbox[3] > 1.5 * max(group[-1].size, 1.0):
                flush()
            group.append(block)
        else:
            flush()
            out.append(block)
    flush()
    return out


# ------------------------------------------------------- tables, figures, captions


@contextmanager
def _unrotated(page: pymupdf.Page) -> Iterator[pymupdf.Matrix]:
    """Temporarily clear ``page.rotation`` (detectors work in the unrotated frame)."""
    rotation = page.rotation
    matrix = page.rotation_matrix
    if rotation:
        page.set_rotation(0)
    try:
        yield matrix
    finally:
        if rotation:
            page.set_rotation(rotation)


def _html_table(rows: list[list[Any]]) -> str:
    body = "".join(
        "<tr>" + "".join(f"<td>{html.escape(_WS.sub(' ', str(cell or '')).strip())}</td>" for cell in row) + "</tr>"
        for row in rows
    )
    return f"<table>{body}</table>"


def _cell_text(words: list[tuple[Any, ...]], cell: Any, fallback: Any) -> str:
    """Text of one table cell from the page's words (one extraction per page, not per cell)."""
    if cell:
        x0, y0, x1, y1 = cell
        inside = [w for w in words if x0 <= (w[0] + w[2]) / 2 <= x1 and y0 <= (w[1] + w[3]) / 2 <= y1]
        if inside:
            lines: dict[tuple[int, int], list[tuple[Any, ...]]] = {}
            for w in inside:
                lines.setdefault((w[5], w[6]), []).append(w)
            ordered = sorted(lines.values(), key=lambda ws: (round(min(w[1] for w in ws)), min(w[0] for w in ws)))
            return join_lines([join_lines([w[4] for w in sorted(ws, key=lambda w: w[0])]) for ws in ordered])
    return join_lines(str(fallback or "").split("\n"))


def _find_tables(page: pymupdf.Page, matrix: pymupdf.Matrix, drawings: list[Any]) -> list[tuple[BBox, str]]:
    if len(drawings) < MIN_TABLE_DRAWINGS:
        return []
    try:
        found = page.find_tables()
    except Exception:
        return []
    tables: list[tuple[BBox, str]] = []
    words = page.get_text("words") if found.tables else []
    for table in found.tables:
        try:
            extracted = table.extract()
            cell_rows = [row.cells for row in table.rows]
        except Exception:
            continue
        rows = [
            [_cell_text(words, cells[c] if c < len(cells) else None, values[c] if c < len(values) else "")
             for c in range(max(len(cells), len(values)))]
            for cells, values in zip(cell_rows, extracted)
        ]
        flat = [c for row in rows for c in row]
        if len(rows) < MIN_TABLE_ROWS or not rows or len(rows[0]) < MIN_TABLE_COLS or not flat:
            continue
        if sum(1 for c in flat if c.strip()) / len(flat) < MIN_TABLE_FILLED:
            continue
        rect = pymupdf.Rect(table.bbox) * matrix
        rect.normalize()
        tables.append(((rect.x0, rect.y0, rect.x1, rect.y1), _html_table(rows)))
    return tables


def _inside(inner: BBox, outer: BBox) -> bool:
    cx, cy = (inner[0] + inner[2]) / 2, (inner[1] + inner[3]) / 2
    return outer[0] <= cx <= outer[2] and outer[1] <= cy <= outer[3]


def _find_figures(
    page: pymupdf.Page, matrix: pymupdf.Matrix, drawings: list[Any], table_boxes: list[BBox]
) -> list[BBox]:
    """Dense vector-drawing clusters (diagrams, plots) as displayed-page boxes."""
    if len(drawings) < MIN_FIGURE_PATHS:
        return []
    try:
        full = page.get_drawings()
        clusters = page.cluster_drawings(drawings=full)
    except Exception:
        return []
    page_area = page.rect.width * page.rect.height
    boxes: list[BBox] = []
    for cluster in clusters:
        rect = pymupdf.Rect(cluster)
        if rect.width < FIGURE_MIN_SIDE_PT or rect.height < FIGURE_MIN_SIDE_PT:
            continue
        paths = sum(1 for d in full if pymupdf.Rect(d["rect"]).intersects(rect))
        if paths < MIN_FIGURE_PATHS:
            continue
        shown = rect * matrix
        shown.normalize()
        shown = shown & page.rect
        if shown.is_empty or shown.width * shown.height > MAX_IMAGE_PAGE_SHARE * page_area:
            continue
        box = (shown.x0, shown.y0, shown.x1, shown.y1)
        if any(_inside(box, t) or _inside(t, box) for t in table_boxes):
            continue
        boxes.append(box)
    return boxes


def _apply_figures(blocks: list[_Block], figures: list[BBox]) -> list[_Block]:
    for box in figures:
        inside = [b for b in blocks if _inside(b.bbox, box)]
        chars = sum(b.total_chars for b in inside if b.kind == "text")
        if chars > FIGURE_MAX_TEXT_CHARS:
            continue
        blocks = [b for b in blocks if b not in inside]
        _insert_by_position(blocks, _Block("image", box))
    return blocks


def is_caption(text: str) -> bool:
    return bool(CAPTION_RE.match(text)) and len(text) <= MAX_CAPTION_CHARS


def _mark_captions(blocks: list[_Block]) -> None:
    visuals = [b for b in blocks if b.category in ("image", "table", "algorithm")]
    for block in blocks:
        if block.kind != "text" or block.category != "text" or len(block.lines) > 3:
            continue
        if not is_caption(block.text):
            continue
        for visual in visuals:
            overlap = min(block.bbox[2], visual.bbox[2]) - max(block.bbox[0], visual.bbox[0])
            if overlap <= 0:
                continue
            below = block.bbox[1] - visual.bbox[3]
            above = visual.bbox[1] - block.bbox[3]
            if -2.0 <= below <= CAPTION_MAX_GAP_PT or -2.0 <= above <= CAPTION_MAX_GAP_PT:
                block.category = "figure_title"
                break


# --------------------------------------------------------------------- driver


def _toc_by_page(doc: pymupdf.Document) -> dict[int, list[tuple[int, str]]]:
    try:
        toc = doc.get_toc()
    except Exception:
        return {}
    by_page: dict[int, list[tuple[int, str]]] = {}
    for level, title, page in toc:
        if 1 <= page <= doc.page_count and str(title).strip():
            by_page.setdefault(page - 1, []).append((int(level), str(title)))
    return by_page


def _position_furniture(block: _Block, band: str, ubox: BBox, furniture: Furniture) -> bool:
    ys = furniture.positions.get((band, block.font, block.size))
    return bool(ys) and any(abs(ubox[1] - y) <= POSITION_TOLERANCE_PT for y in ys)


def page_elements(
    page: pymupdf.Page,
    furniture: Furniture,
    toc_entries: list[tuple[int, str]] | None,
    body_size: float,
) -> dict[str, Any]:
    rect = page.rect
    correction = text_correction(page, page_stats(page)["directions"])
    blocks = _blocks(page, furniture)
    # Running header/footer: same text pattern, or same band/font/size/position.
    for band, block, ubox in _band_candidates(blocks, rect, correction):
        if (band, furniture_key(block.text)) in furniture.keys or _position_furniture(block, band, ubox, furniture):
            block.category = band
    # Tables replace the text they cover; dense vector drawings become figures.
    with _unrotated(page) as matrix:
        drawings = page.get_cdrawings()
        tables = _find_tables(page, matrix, drawings)
        figures = _find_figures(page, matrix, drawings, [box for box, _ in tables])
    if tables:
        kept: list[_Block] = []
        placed = [False] * len(tables)
        for block in blocks:
            hit = next((i for i, (box, _) in enumerate(tables) if _inside(block.bbox, box)), None)
            if hit is None:
                kept.append(block)
                continue
            if not placed[hit]:
                table = _Block("table", tables[hit][0])
                table.content = tables[hit][1]
                kept.append(table)
                placed[hit] = True
        for i, (box, content) in enumerate(tables):
            if not placed[i]:
                table = _Block("table", box)
                table.content = content
                _insert_by_position(kept, table)
        blocks = kept
    if figures:
        blocks = _apply_figures(blocks, figures)
    # Headings: bookmarks where the page has any, else the font-size and numbered rules.
    if toc_entries:
        blocks = _apply_bookmarks(blocks, toc_entries)
    else:
        blocks = _apply_numbered_rule(_apply_font_rule(blocks, body_size), body_size)
        for block in blocks:
            if block.category == "paragraph_title" and heading_key(block.text) in furniture.generic_headings:
                block.category = "text"  # generic sub-heading: plain text
    blocks = _apply_code_rule(blocks)
    _mark_captions(blocks)
    elements: list[dict[str, Any]] = []
    for block in blocks:
        if block.kind == "text":
            content = block.content if block.category == "algorithm" else block.text
            if not content.strip():
                continue
        else:
            content = block.content if block.kind == "table" else ""
        elements.append(
            {
                "category": block.category,
                "content": content,
                "bbox": _norm_box(block.bbox, rect),
                "source": "text_layer",
            }
        )
    return {
        "page_index": page.number,
        "image_width": int(round(rect.width * DEFAULT_DPI / 72.0)),
        "image_height": int(round(rect.height * DEFAULT_DPI / 72.0)),
        "bbox_space": "norm1000",
        "source": "text_layer",
        "elements": elements,
    }


def iter_text_layer_pages(pdf_path: Path, pages: Iterable[int] | None = None) -> Iterator[dict[str, Any]]:
    """Yield one record per requested page (all pages by default), in page order."""
    with pymupdf.open(pdf_path) as doc:
        wanted = sorted(set(range(doc.page_count) if pages is None else pages))
        furniture = detect_furniture(doc)
        toc = _toc_by_page(doc)
        body = _body_size(doc)
        furniture.generic_headings = detect_generic_headings(doc, toc, body)
        for index in wanted:
            if 0 <= index < doc.page_count:
                yield page_elements(doc[index], furniture, toc.get(index), body)


def text_layer_elements(pdf_path: Path, pages: Iterable[int] | None = None) -> list[dict[str, Any]]:
    """Per-page ``ocr_pages`` records from the text layer (``pages`` limits the output)."""
    return list(iter_text_layer_pages(pdf_path, pages))
