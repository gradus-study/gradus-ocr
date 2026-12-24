"""Deterministic salvage of failed raw OCR pages (MIT-licensed project file).

A raw page with ``status == "failed"`` and ``reason`` ``"<half>: invalid_json"`` holds model text that
``parse_structured`` rejected. Two families (counted by ``classify``):

* closed but invalid JSON: lone backslashes (LaTeX), raw control characters, unescaped quotes in a
  content string, an unquoted content value, a missing comma between elements;
* truncated at max_tokens (the array never closes), usually a repetition loop.

``salvage_text`` splits the answer into top-level elements with a string-aware scanner, parses each one
leniently (``strict=False``, backslash repair, re-splitting of merged elements, rebuilding of a damaged
``content``), drops what cannot be parsed or validated, collapses runaway repetition of a truncated
answer, and validates the result with the runner's own ``parse_structured``. Nothing here calls a model.

A salvaged page becomes ``status "ok"`` with a ``repair`` record, and the original text stays in
``halves.<half>.text_original``. A page that cannot be salvaged stays failed but turns retryable.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import json
from pathlib import Path
import re
from typing import Any

from .runner import _FENCE, _write_json, parse_structured

#: A run of at least this many consecutive elements with equal (category, content) is a loop: keep one.
REPEAT_RUN_MIN = 5
_ESC = re.compile(r"\\(?:[\"\\/]|u[0-9a-fA-F]{4}|[bfnrt]|.)?", re.S)
_ELEMENT = re.compile(
    r'^\s*\{\s*(?:"bbox"\s*:\s*(\[[^\]]*\])\s*,\s*)?"category"\s*:\s*"([^"\\]*)"\s*,\s*"content"\s*:\s*(.*?)\s*\}\s*$',
    re.S,
)
_BOUNDARY = re.compile(r'\}\s*,?\s*\{(?=\s*"(?:bbox|category)"\s*:)')
_END = re.compile(r"\}\s*\]\s*$")
_UNESCAPED_QUOTE = re.compile(r'(?<!\\)"')


@dataclass
class Salvage:
    text: str
    method: str
    original_error: str
    kept: int
    dropped: int
    collapsed: int
    truncated: bool

    @property
    def lossy(self) -> bool:
        return self.truncated or self.dropped > 0 or self.collapsed > 0

    def record(self) -> dict[str, Any]:
        return {"method": self.method, "original_error": self.original_error, "elements_kept": self.kept,
                "elements_dropped": self.dropped, "repeats_collapsed": self.collapsed,
                "truncated": self.truncated, "lossy": self.lossy}


# ------------------------------------------------------------------ parsing


def _original_error(text: str) -> str:
    cleaned = _FENCE.sub("", (text or "").strip())
    try:
        data = json.loads(cleaned)
    except ValueError as exc:
        return f"{type(exc).__name__}: {exc}"
    return "invalid_structure" if parse_structured(text) is None and data is not None else "unknown"


def classify(text: str) -> str:
    """Error class of an unparseable answer (for counts and reports)."""
    cleaned = _FENCE.sub("", (text or "").strip())
    closed = _is_closed(cleaned, _scan(cleaned)[1])
    err = _original_error(text)
    if not closed:
        return "truncated"
    if "Invalid \\escape" in err:
        return "invalid_escape"
    if "control character" in err:
        return "control_char"
    if "Expecting ',' delimiter" in err:
        return "delimiter"
    if "Expecting value" in err:
        return "expecting_value"
    if err == "invalid_structure":
        return "invalid_structure"
    return "other"


def _scan(text: str) -> tuple[list[str], bool, str | None]:
    """Top-level ``{...}`` spans of the first array: ``(spans, array_closed, unterminated_tail_text)``.

    String-aware (a brace inside a string does not count). A stray unescaped quote can desynchronize it;
    ``_resplit`` then repairs merged spans.
    """
    i = text.find("[")
    if i < 0:
        return [], False, None
    spans: list[str] = []
    depth, start, in_str, esc = 0, None, False, False
    for j in range(i + 1, len(text)):
        c = text[j]
        if in_str:
            if esc:
                esc = False
            elif c == "\\":
                esc = True
            elif c == '"':
                in_str = False
        elif c == '"':
            in_str = True
        elif c in "{[":
            if c == "{" and depth == 0 and start is None:
                start = j
            depth += 1
        elif c in "}]":
            if depth == 0:
                if c == "]":
                    return spans, True, None
                continue
            depth -= 1
            if depth == 0 and start is not None:
                spans.append(text[start:j + 1])
                start = None
    return spans, False, (text[start:] if start is not None else None)


def _is_closed(cleaned: str, scanner_closed: bool) -> bool:
    """The answer ends with ``}]``: closed even if a stray quote fooled the scanner."""
    return scanner_closed or _END.search(cleaned) is not None


def fix_escapes(text: str) -> str:
    """Escape lone backslashes that are not valid JSON escapes (``\\alpha``, ``\\(``, ``\\u`` without 4 hex).

    Valid escapes (``\\n \\t \\f \\b \\r``) are never reinterpreted here: LaTeX commands they ate inside
    math are restored later, by ``mathfix`` in the assembly path (it is also applied to salvaged pages).
    """

    def repl(m: re.Match) -> str:
        tok = m.group(0)
        if tok in ('\\"', "\\\\", "\\/") or (tok[:2] == "\\u" and len(tok) == 6) or (len(tok) == 2 and tok[1] in "bfnrt"):
            return tok
        return "\\\\" + tok[1:]

    return _ESC.sub(repl, text)


def _valid(item: Any) -> bool:
    return isinstance(item, dict) and parse_structured(json.dumps([item], ensure_ascii=False)) is not None


def _rebuild_content(piece: str) -> dict[str, Any] | None:
    """Rebuild ``{bbox, category, content}`` when the content string is damaged (unescaped quote,
    unquoted value, raw newlines). Content is the last key, so everything up to the final brace is it."""
    m = _ELEMENT.match(piece)
    if not m:
        return None
    bbox_text, category, body = m.groups()
    if len(body) >= 2 and body[0] == '"' and body[-1] == '"':
        body = body[1:-1]
    elif body.startswith('"'):
        body = body[1:]
    body = fix_escapes(_UNESCAPED_QUOTE.sub('\\"', body))
    try:
        content = json.loads('"' + body + '"', strict=False)
        item: dict[str, Any] = {"category": category, "content": content}
        if bbox_text:
            item = {"bbox": json.loads(bbox_text), **item}
    except ValueError:
        return None
    return item


def _parse_piece(piece: str, rebuild: bool = True) -> tuple[dict[str, Any] | None, str]:
    """Parse one element span leniently; returns ``(item or None, repair method used)``."""
    for method, candidate in (("", piece), ("escape_fix", fix_escapes(piece))):
        try:
            item = json.loads(candidate, strict=False)
        except ValueError:
            continue
        return (item, method) if _valid(item) else (None, "")
    item = _rebuild_content(piece) if rebuild else None
    return (item, "content_rebuild") if item is not None and _valid(item) else (None, "")


def _resplit(span: str) -> list[str]:
    """Cut a span that swallowed several elements (quote desync) at ``}, {"bbox"|"category"`` joints."""
    cuts = [m for m in _BOUNDARY.finditer(span)]
    if not cuts:
        return [span]
    pieces, prev = [], 0
    for m in cuts:
        pieces.append(span[prev:m.start() + 1])
        prev = m.end() - 1
    pieces.append(span[prev:])
    return pieces


def _collapse(items: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], int]:
    """Collapse the loop that caused the truncation: the run of equal (category, content) elements that
    reaches the END of the answer, if it has at least REPEAT_RUN_MIN elements. Repeats in the middle stay."""
    if not items:
        return items, 0
    key = (items[-1].get("category"), items[-1].get("content"))
    start = len(items) - 1
    while start > 0 and (items[start - 1].get("category"), items[start - 1].get("content")) == key:
        start -= 1
    run = len(items) - start
    if run < REPEAT_RUN_MIN:
        return items, 0
    return items[:start + 1], run - 1


def salvage_text(text: str) -> Salvage | None:
    """Recover the valid elements of an unparseable structured answer, or ``None``."""
    error = _original_error(text)
    cleaned = _FENCE.sub("", (text or "").strip())
    spans, closed, tail = _scan(cleaned)
    truncated = not _is_closed(cleaned, closed)
    tail_index = len(spans) if tail else -1
    if tail:  # unterminated last span: a real cut, or a desync that swallowed later elements
        spans.append(re.sub(r"\s*\]\s*$", "", tail) if _END.search(tail) else tail)
    items: list[dict[str, Any]] = []
    dropped = 0
    methods: Counter[str] = Counter()
    for n, span in enumerate(spans):
        item, method = _parse_piece(span, rebuild=False)
        if item is not None:
            items.append(item)
            if method:
                methods[method] += 1
            continue
        pieces = _resplit(span)  # a merged span must be cut BEFORE any content rebuild
        for k, piece in enumerate(pieces):
            # a truncated answer's last piece is cut mid-element: never rebuild its content
            last_cut = truncated and n == tail_index and k == len(pieces) - 1
            sub, sub_method = _parse_piece(piece, rebuild=not last_cut)
            if sub is None:
                dropped += 1
                continue
            items.append(sub)
            if len(pieces) > 1:
                methods["resplit"] += 1
            if sub_method:
                methods[sub_method] += 1
    collapsed = 0
    if truncated:
        items, collapsed = _collapse(items)
        if collapsed:
            methods["collapse_repeats"] += 1
        methods["truncate"] += 1
    if not items:
        return None
    out = json.dumps(items, ensure_ascii=False)
    if parse_structured(out) is None:  # cannot happen (items validated one by one); stay safe
        return None
    if not methods:
        methods["lenient"] += 1
    return Salvage(out, "+".join(sorted(methods)), error, len(items), dropped, collapsed, truncated)


# --------------------------------------------------------------------- pages


def repair_raw(raw: dict[str, Any]) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    """Salvage one failed raw page. Returns ``(new_raw or None, info)``; the input is not modified.

    ``new_raw`` is ``None`` when the page is not a candidate (status ok, API error, unknown shape).
    ``info`` has ``salvaged``, ``classes`` (one per invalid half), and ``lossy``.
    """
    info: dict[str, Any] = {"salvaged": False, "classes": [], "lossy": False}
    if raw.get("status") != "failed":
        return None, info
    halves = raw.get("halves") or {}
    bad = [h for h, v in halves.items() if not v.get("valid")]
    if not bad or any(halves[h].get("error") for h in bad):
        return None, info
    new = json.loads(json.dumps(raw))
    results: dict[str, Salvage | None] = {}
    for h in bad:
        original = halves[h].get("text_original", halves[h]["text"])
        info["classes"].append(classify(original))
        results[h] = salvage_text(original)
    if all(results.values()):
        recs = []
        for h, res in results.items():
            half = new["halves"][h]
            half["text_original"] = halves[h].get("text_original", halves[h]["text"])
            half["text"], half["valid"] = res.text, True
            recs.append(res.record() | {"half": h})
        new["status"], new["reason"], new["retryable"] = "ok", "", False
        new["repair"] = {
            "method": "+".join(sorted({r["method"] for r in recs})), "original_error": recs[0]["original_error"],
            "elements_kept": sum(r["elements_kept"] for r in recs),
            "elements_dropped": sum(r["elements_dropped"] for r in recs),
            "repeats_collapsed": sum(r["repeats_collapsed"] for r in recs),
            "truncated": any(r["truncated"] for r in recs), "lossy": any(r["lossy"] for r in recs),
            "halves": recs,
        }
        info.update(salvaged=True, lossy=new["repair"]["lossy"])
        return new, info
    new["retryable"] = True
    new["repair"] = {"salvaged": False, "attempted": True,
                     "original_error": _original_error(halves[bad[0]].get("text_original", halves[bad[0]]["text"])),
                     "truncated": any(c == "truncated" for c in info["classes"])}
    return new, info


def repair_work(work_dir: Path, *, dry_run: bool = False, only: str | None = None) -> dict[str, Any]:
    """Run ``repair_raw`` over every failed raw page of a work dir (``only``: sha16 prefix).

    Must not run concurrently with ``run`` on the same work dir (a page that changed between our read and
    write is skipped, but there is no lock). ``dry_run`` writes nothing. Counts only; no page text goes into the report.
    """
    work_dir = Path(work_dir)
    classes: Counter[str] = Counter()
    outcome: Counter[tuple[str, str]] = Counter()
    totals: Counter[str] = Counter()
    books: Counter[str] = Counter()
    for book_dir in sorted(p for p in work_dir.iterdir() if p.is_dir() and (not only or p.name.startswith(only))):
        for path in sorted((book_dir / "raw").glob("p*.json")):
            try:
                before = path.read_bytes()
                raw = json.loads(before.decode("utf-8"))
            except (OSError, ValueError):
                totals["corrupt"] += 1
                continue
            new, info = repair_raw(raw)
            if raw.get("status") == "failed":
                totals["failed_pages"] += 1
            if new is None:
                if raw.get("status") == "failed":
                    totals["not_candidate"] += 1
                continue
            label = "+".join(sorted(set(info["classes"]))) or "none"
            classes[label] += 1
            if info["salvaged"]:
                totals["salvaged"] += 1
                totals["salvaged_lossy"] += int(info["lossy"])
                totals["salvaged_truncated"] += int(new["repair"]["truncated"])
                totals["elements_dropped"] += new["repair"]["elements_dropped"]
                totals["salvaged_closed_with_drops"] += int(
                    not new["repair"]["truncated"] and new["repair"]["elements_dropped"] > 0)
                outcome[(label, "salvaged")] += 1
                books[book_dir.name] += 1
            else:
                totals["unsalvageable"] += 1
                outcome[(label, "unsalvageable")] += 1
            if not dry_run:
                try:  # skip if a concurrent writer changed the page since we read it
                    if path.read_bytes() != before:
                        totals["skipped_changed"] += 1
                        continue
                except OSError:
                    continue
                _write_json(path, new)
    return {
        "dry_run": dry_run, "totals": dict(totals), "by_class": dict(classes),
        "by_class_outcome": {f"{k[0]}:{k[1]}": v for k, v in sorted(outcome.items())},
        "books_with_salvage": len(books),
    }
