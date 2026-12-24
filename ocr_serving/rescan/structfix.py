"""Offline crop re-recognition of severe structure-check formulas (MIT-licensed project file).

Assembly (``runner.assemble_file``) stays offline and deterministic; this step runs separately on
assembled books and only on born-digital pages (scanned books are never re-recognised). The trigger is a severe
class (``structcheck.SEVERE``); ``lost_linebreak``, ``unchecked`` and ``unchecked_cost`` never trigger. At most two
rounds (``run_round``):

* round 1, for every severe element: ``mineru`` (MinerU v4 ``vlm``) and ``ovis_formula`` (OvisOCR3, formula prompt,
  ``max_tokens`` 1024) on the element crop at 200 dpi with 3 % padding;
* round 2, only when no round-1 candidate passed the gate: ``mineru_wide`` (MinerU on a crop with 10 % padding,
  merged with adjacent display formulas that share the element's layer baselines: crops that cut the formula),
  ``ovis_structured`` (structured prompt, 300 dpi) and ``ovis_formula_rp`` (formula prompt, repetition penalty 1.1;
  only when the round-1 Ovis output looped or hit the token cap).

Every candidate is compile-checked (pdflatex when installed, else ``structcheck.sanity_check``; tables: HTML check),
gated offline exactly as assembly gates it (``structcheck.candidate_verdict``), and archived with its round, variant
and gate result in ``<book>/raw/vendor/structfix/results.json``. A changed file changes the book's raw fingerprint, so
the next ``assemble-only`` re-assembles the book and applies the preferred passing candidate (``structcheck.gate``).
Re-running is idempotent: a variant with a stored candidate is not re-run (unless ``--force``).

MinerU: one PDF of crop pages per batch, signed PUT through ``curl -H "Expect:"`` with retries. Ovis: Modal, through
a separate interpreter that has ``modal`` installed (``structfix_modal.py``). Keys are read at run time
(``MINERU_API_KEY`` from the environment or ``--env-file``) and never logged.
"""

from __future__ import annotations

import base64
import hashlib
import io
import json
import logging
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import time
from typing import Any, Callable
import urllib.request
import zipfile

import pymupdf

from . import glyphremap
from .coderestore import page_rawdict
from .layerfix import font_types, layer_glyphs
from .runner import RULES_VERSION, STRUCTFIX_RESULTS, expected_remap_key, sha16
from .structcheck import (
    TARGETS,
    PageGlyphs,
    candidate_verdict,
    crop_box,
    element_severe,
    html_check,
    katex_safe,
    merged_view,
    page_rules,
    pdflatex_check,
    sanity_check,
    strip_math,
)
from .structcheck import content_sha as _content_sha

logger = logging.getLogger("scripts.rescan")

MINERU_API = "https://mineru.net/api/v4"
MINERU_BATCH = 100  # crop pages per MinerU PDF
OVIS_CHUNK = 80
#: Modal cost model (measured on L40S): per call (cold start) and per image
MODAL_PER_CALL = 0.054
MODAL_PER_IMAGE = 0.000265
PAGE_MARGIN = 10.0  # points around a crop on its MinerU page
RESULTS_VERSION = 2
MAX_ROUNDS = 2
#: round-2 merge: an adjacent display formula within this gap (norm1000) that shares a layer baseline
MERGE_GAP = 15.0
FORMULA_LABELS = ("display_formula", "inline_formula", "formula", "equation", "interline_equation")
PROMPT_FILES = {"formula": "formula_recognition.txt", "structured": "document_structured.txt"}
VARIANTS: dict[str, dict[str, Any]] = {
    "mineru": {"round": 1, "family": "mineru", "engine": "mineru", "pad": 0.03, "dpi": 200},
    "ovis_formula": {"round": 1, "family": "ovis_formula", "engine": "ovis", "pad": 0.03, "dpi": 200,
                     "prompt": "formula", "max_tokens": 1024},
    "mineru_wide": {"round": 2, "family": "mineru", "engine": "mineru", "pad": 0.10, "dpi": 200, "merge": True},
    "ovis_structured": {"round": 2, "family": "ovis_structured", "engine": "ovis", "pad": 0.03, "dpi": 300,
                        "prompt": "structured", "max_tokens": 2048},
    "ovis_formula_rp": {"round": 2, "family": "ovis_formula", "engine": "ovis", "pad": 0.03, "dpi": 200,
                        "prompt": "formula", "max_tokens": 1024, "repetition_penalty": 1.1, "if_looped": True},
}


# ------------------------------------------------------------------------------------------------ collection


def collect(book_dir: Path) -> list[dict[str, Any]]:
    """Severe (pre-fix, by class) target elements of born-digital pages: ``{key, page, element, category, bbox,
    class, content_sha}``; the original OCR text is ``content_ocr`` when a candidate was already applied."""
    path = book_dir / "ocr_pages.json"
    if not path.is_file():
        return []
    payload = json.loads(path.read_text(encoding="utf-8"))
    out = []
    for rec in payload.get("pages") or []:
        if rec.get("source") != "ocr" or rec.get("layer_class") != "born_digital":
            continue
        for n, e in enumerate(rec.get("elements") or []):
            sc = e.get("structure_check") or {}
            if not sc or e.get("bbox") is None or e.get("absorbed_into") is not None:
                continue
            if isinstance(e.get("structure_issue"), str):
                continue  # a manual Paddle flag is counted severe and never re-recognised
            if not element_severe({"category": e.get("category"), "structure_check": sc}, before=True):
                continue
            original = e.get("content_ocr") if (e.get("structfix") or {}).get("accepted") else e.get("content")
            out.append({"key": f"{rec['page_index']}:{n}", "page": rec["page_index"], "element": n,
                        "category": e["category"], "bbox": e["bbox"], "class": sc.get("before", sc.get("class")),
                        "content_sha": _content_sha(original or "")})
    return out


def _clip(page: pymupdf.Page, box: list[float]) -> pymupdf.Rect:
    r = page.rect
    return pymupdf.Rect(r.x0 + box[0] * r.width / 1000, r.y0 + box[1] * r.height / 1000,
                        r.x0 + box[2] * r.width / 1000, r.y0 + box[3] * r.height / 1000) & r


def render_box(page: pymupdf.Page, box: list[float], dpi: int) -> tuple[bytes, tuple[float, float]]:
    """PNG of a norm1000 box (displayed frame) and its size in points."""
    disp = _clip(page, box)
    pix = page.get_pixmap(dpi=dpi, clip=disp * page.derotation_matrix)
    return pix.tobytes("png"), (disp.width, disp.height)


def render_crop(page: pymupdf.Page, bbox: list[float]) -> tuple[bytes, list[float], tuple[float, float]]:
    """The round-1 crop: 3 % padding at 200 dpi (kept for callers of the first version)."""
    box = crop_box(bbox)
    png, size = render_box(page, box, 200)
    return png, box, size


class PageContext:
    """Layer glyphs, rules and elements of one assembled page (for merges and the offline gate), in the page's
    pre-repair state: an accepted element is judged by its original OCR text and an absorbed neighbour gets its
    text back, so re-gating is idempotent. ``remap``: the book's glyph remap, so that the offline gate
    reads the same remapped view as assembly."""

    def __init__(self, page: pymupdf.Page, record: dict[str, Any], remap: glyphremap.BookRemap | None = None):
        data = page_rawdict(page)
        gl, _ = layer_glyphs(page, data, font_types(page))
        self.bars = page_rules(page)
        self.elements = [original_view(e) for e in record.get("elements") or []]
        boxes = [e["bbox"] for e in self.elements if e.get("category") in TARGETS and e.get("bbox") is not None]
        #: why the remapped view could not be built (the original glyphs are used, as at assembly)
        self.remap_error: str | None = None
        #: the remap cache key the view was built under (stamped on every gate record)
        self.remap_key = remap.key if remap is not None else None
        if remap is not None and remap.needs(gl, boxes):
            try:
                gl = remap.view(gl, glyphremap.page_keys(page, data)[0])[0]
            except Exception as exc:  # noqa: BLE001 - mirror of runner._remap_view: check the original layer
                self.remap_error = f"{type(exc).__name__}: {exc}"[:200]
        self.pg = PageGlyphs(gl, self.elements)
        self.gs, self.per = self.pg.gs, self.pg.per

    def size(self) -> float:
        sizes = sorted(g.s for g in self.gs if g.c.isalnum())
        return sizes[len(sizes) // 2] if sizes else 10.0

    def merges(self, n: int) -> list[dict[str, Any]]:
        """Adjacent display formulas within ``MERGE_GAP`` that share one of element ``n``'s layer baselines."""
        b = self.elements[n]["bbox"]
        mine = [self.gs[i].oy for i in self.per[n]]
        tol = 0.5 * self.size()
        out = []
        for m, e in enumerate(self.elements):
            if m == n or e.get("category") != "display_formula" or e.get("bbox") is None:
                continue
            c = e["bbox"]
            gap_x = max(c[0] - b[2], b[0] - c[2], 0.0)
            gap_y = max(c[1] - b[3], b[1] - c[3], 0.0)
            if gap_x > MERGE_GAP or gap_y > MERGE_GAP:
                continue
            theirs = [self.gs[i].oy for i in self.per[m]]
            if any(abs(y - z) < tol for y in mine for z in theirs):
                out.append({"element": m, "content_sha": _content_sha(e.get("content") or "")})
        return out

    def original(self, n: int) -> str:
        return self.elements[n].get("content") or ""

    def verdict(self, item: dict[str, Any], cand: dict[str, Any]) -> dict[str, Any]:
        """The gate verdict, stamped with the remap key it was computed under (assembly never trusts it: it gates
        every stored candidate live)."""
        out = self._verdict(item, cand)
        out["remap"] = self.remap_key
        if self.remap_error:
            out["remap_error"] = self.remap_error
        return out

    def _verdict(self, item: dict[str, Any], cand: dict[str, Any]) -> dict[str, Any]:
        n = item["element"]
        if self.bars is None:
            return {"pass": False, "reason": "unchecked_cost"}
        own, removed = self.pg.view([n], self.elements[n]["bbox"])
        if cand.get("merged"):
            view = merged_view(self.elements, self.per, self.gs, n, cand["merged"])
            if view is None:
                return {"pass": False, "reason": "stale merge"}
            gs, box = self.pg.view(view[0], view[1])[0], view[1]
        else:
            gs, box = own, self.elements[n]["bbox"]
        return candidate_verdict(item["category"], gs, self.bars, box, cand, self.original(n), removed)


def load_remap(entry: dict[str, Any], book_dir: Path) -> glyphremap.BookRemap | None:
    """The book's glyph remap for the offline gate. A WARNING when it is missing or was learned under another key
    than the current code and OCR would give (the gate then reads a view assembly will not use)."""
    remap = glyphremap.load(book_dir, rules=RULES_VERSION)
    try:
        want = expected_remap_key(entry, book_dir)
    except Exception as exc:  # noqa: BLE001
        want = None
        logger.warning("glyph remap key of %s not computable: %s", book_dir.name, exc)
    if remap is None:
        logger.warning("glyph_remap.json missing or unreadable for %s: the offline gate reads the original layer",
                       book_dir.name)
    elif want is not None and remap.key != want:
        logger.warning("glyph_remap.json of %s is stale (key %s, current %s): re-assemble before structfix",
                       book_dir.name, str(remap.key)[:12], want[:12])
    return remap


def original_view(e: dict[str, Any]) -> dict[str, Any]:
    """An element as the OCR produced it (before an accepted candidate or a merge absorbed it)."""
    if (e.get("structfix") or {}).get("accepted") or e.get("absorbed_into") is not None:
        e = {k: v for k, v in e.items() if k not in ("absorbed_into", "structfix")}
        e["content"] = e.get("content_ocr") or ""
        sc = e.get("structure_check") or {}
        if "before" in sc:
            e["structure_check"] = {"class": sc["before"], "evidence": sc.get("evidence", {})}
    return e


def normalize_candidate(latex: Any, kind: str) -> Any:
    """The body that is compiled and stored: a formula without math delimiters, wrapped in ``aligned`` /
    ``gathered`` when it has a top-level ``&`` / ``\\\\`` (KaTeX renders it as stored)."""
    if kind != "formula" or not isinstance(latex, str) or not latex.strip():
        return latex
    return katex_safe(strip_dollars(latex.strip()))


# ------------------------------------------------------------------------------------------------ parsing


def strip_dollars(text: str) -> str:
    s = (text or "").strip()
    blocks = re.findall(r"\$\$(.*?)\$\$", s, flags=re.S)
    if blocks:
        return " \\\\ ".join(b.strip() for b in blocks)
    return strip_math(s.strip("$ \n")) if s.startswith(("\\[", "$")) else s.strip("$ \n")


def pick(blocks: list[tuple[str, str]], is_table: bool) -> tuple[str, str]:
    """``(text, kind)`` from an engine's blocks of one crop: a table for a table element, else the formula(s)."""
    formulas = [c for label, c in blocks if label in FORMULA_LABELS and c.strip()]
    tables = [c for label, c in blocks if label == "table" and c.strip()]
    if is_table and tables:
        return " ".join(tables), "table"
    if formulas:
        return (" \\\\ ".join(strip_dollars(c) for c in formulas) if len(formulas) > 1
                else strip_dollars(formulas[0])), "formula"
    if tables:
        return " ".join(tables), "table"
    texts = [c for label, c in blocks if label in ("text", "title", "paragraph_title") and c.strip()]
    return (" ".join(texts), "text") if texts else ("", "none")


def parse_structured(text: str) -> list[tuple[str, str]] | None:
    """Blocks of an Ovis structured answer (lenient: a truncated JSON list still yields its complete elements)."""
    try:
        els = json.loads(re.sub(r"^```[a-zA-Z]*\s*|\s*```$", "", text.strip()))
    except ValueError:
        els = []
        for m in re.finditer(r'"category"\s*:\s*"([a-z_]+)"\s*,\s*"content"\s*:\s*"((?:[^"\\]|\\.)*)"', text):
            try:
                els.append({"category": m.group(1), "content": json.loads('"' + m.group(2) + '"')})
            except ValueError:
                continue
        if not els:
            return None
    if isinstance(els, dict):
        els = [els]
    return [(e.get("category", ""), e.get("content", "") or "") for e in els if isinstance(e, dict)]


_LOOP = re.compile(r"(.{6,40}?)\1{5,}", re.S)


def looped(raw: dict[str, Any]) -> bool:
    """An Ovis output that hit the token cap or repeats one chunk six times or more."""
    return raw.get("finish") == "length" or bool(_LOOP.search(raw.get("text") or ""))


def compile_check(text: str, kind: str, pdflatex: bool) -> dict[str, Any]:
    if kind == "table":
        return html_check(text)
    if kind != "formula" or not text.strip():
        return {"method": "none", "ok": False, "error": f"kind {kind}"}
    if pdflatex:
        with tempfile.TemporaryDirectory(prefix="structfix_tex_") as tmp:
            return pdflatex_check(text, tmp)
    return sanity_check(text)


# ------------------------------------------------------------------------------------------------ MinerU


def read_key(name: str, env_file: Path | None) -> str:
    value = os.environ.get(name, "")
    if not value and env_file is not None and env_file.is_file():
        for line in env_file.read_text(encoding="utf-8").splitlines():
            if line.startswith(name + "="):
                value = line.split("=", 1)[1].strip().strip('"').strip("'")
    return value


def crops_pdf(crops: list[tuple[bytes, tuple[float, float]]]) -> bytes:
    """One page per crop, the crop image at its printed size plus a margin."""
    doc = pymupdf.open()
    for png, (w, h) in crops:
        page = doc.new_page(width=w + 2 * PAGE_MARGIN, height=h + 2 * PAGE_MARGIN)
        page.insert_image(pymupdf.Rect(PAGE_MARGIN, PAGE_MARGIN, PAGE_MARGIN + w, PAGE_MARGIN + h), stream=png)
    data = doc.tobytes()
    doc.close()
    return data


def _api(method: str, url: str, key: str, body: Any = None) -> dict[str, Any]:
    req = urllib.request.Request(url, data=json.dumps(body).encode() if body is not None else None, method=method,
                                 headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"})
    return json.loads(urllib.request.urlopen(req, timeout=120).read())


def mineru_batch(pdf_bytes: bytes, name: str, key: str, archive_dir: Path, poll_s: float = 8.0,
                 timeout_s: float = 3000.0, put_tries: int = 15) -> dict[str, Any]:
    """Submit one crop PDF; ``{"ok", "batch_id", "seconds", "pages": {page_idx: [(label, text)]}, "error"}``.
    The result zip is archived as ``archive_dir/mineru_<batch_id>.zip``."""
    t0 = time.time()
    meta: dict[str, Any] = {"ok": False, "pages": {}}
    if os.path.exists("/etc/ssl/certs/ca-certificates.crt"):
        os.environ.setdefault("SSL_CERT_FILE", "/etc/ssl/certs/ca-certificates.crt")
    try:
        r = _api("POST", MINERU_API + "/file-urls/batch", key, {
            "files": [{"name": f"{name}.pdf", "data_id": name, "is_ocr": False}], "model_version": "vlm",
            "enable_formula": True, "enable_table": True, "language": "en"})
        if r.get("code") != 0:
            raise RuntimeError(f"submit: {r.get('msg')}")
        bid = r["data"]["batch_id"]
        meta["batch_id"] = bid
        with tempfile.NamedTemporaryFile(suffix=".pdf") as fh:
            fh.write(pdf_bytes)
            fh.flush()
            for _ in range(put_tries):
                p = subprocess.run(["curl", "-sS", "-o", "/dev/null", "-w", "%{http_code}", "-X", "PUT", "-H", "Expect:",
                                    "-T", fh.name, "--max-time", "900", r["data"]["file_urls"][0]],
                                   capture_output=True, text=True)
                if p.stdout.startswith("2"):
                    break
                time.sleep(3)
            else:
                raise RuntimeError(f"PUT {p.stdout}")
        while time.time() - t0 < timeout_s:
            time.sleep(poll_s)
            res = _api("GET", f"{MINERU_API}/extract-results/batch/{bid}", key)["data"]["extract_result"][0]
            if res["state"] == "failed":
                raise RuntimeError(f"failed {res.get('err_msg')}")
            if res["state"] == "done":
                break
        else:
            raise TimeoutError("poll")
        blob = urllib.request.urlopen(res["full_zip_url"], timeout=600).read()
        archive_dir.mkdir(parents=True, exist_ok=True)
        (archive_dir / f"mineru_{bid}.zip").write_bytes(blob)
        with zipfile.ZipFile(io.BytesIO(blob)) as zf:
            name_cl = next(n for n in zf.namelist() if n.endswith("_content_list.json"))
            content = json.loads(zf.read(name_cl))
        for e in content:
            t = e.get("type")
            label, text = None, ""
            if t == "equation":
                label, text = "equation", e.get("text", "")
            elif t == "table":
                label, text = "table", e.get("table_body", "") or e.get("text", "")
            elif t in ("text", "title"):
                label, text = t, e.get("text", "")
            if label:
                meta["pages"].setdefault(int(e.get("page_idx", 0)), []).append((label, text))
        meta["ok"] = True
    except Exception as exc:  # noqa: BLE001 - recorded, the other engine still runs
        meta["error"] = str(exc).replace(key, "***")[:300] if key else str(exc)[:300]
    meta["seconds"] = round(time.time() - t0, 1)
    return meta


# ------------------------------------------------------------------------------------------------ Ovis on Modal


def modal_estimate(n_images: int) -> float:
    calls = max(1, -(-n_images // OVIS_CHUNK))
    return round(calls * MODAL_PER_CALL + n_images * MODAL_PER_IMAGE, 3)


def ovis_modal(jobs: list[dict[str, Any]], prompts: dict[str, str], modal_python: Path,
               scratch: Path) -> dict[str, Any]:
    """Run ``structfix_modal.py`` in the interpreter that has ``modal``; ``{"ok", "res": {key: {...}}, "meta"}``.
    ``jobs``: ``{key, png, prompt, max_tokens, repetition_penalty}``."""
    scratch.mkdir(parents=True, exist_ok=True)
    inp, out = scratch / "ovis_jobs.json", scratch / "ovis_out.json"
    inp.write_text(json.dumps({"prompts": prompts, "chunk": OVIS_CHUNK, "jobs": [
        {**{k: v for k, v in j.items() if k != "png"}, "png": base64.b64encode(j["png"]).decode()} for j in jobs]}))
    out.unlink(missing_ok=True)
    script = Path(__file__).with_name("structfix_modal.py")
    try:
        proc = subprocess.run([os.path.abspath(modal_python), str(script), os.path.abspath(inp), os.path.abspath(out)],
                              capture_output=True, text=True, cwd=str(script.parent))
    except OSError as exc:
        inp.unlink(missing_ok=True)
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}"[:400], "res": {}}
    inp.unlink(missing_ok=True)
    if proc.returncode != 0 or not out.is_file():
        return {"ok": False, "error": (proc.stderr or proc.stdout)[-400:], "res": {}}
    data = json.loads(out.read_text())
    return {"ok": True, "res": data.get("res", {}), "meta": data.get("meta", {})}


# ------------------------------------------------------------------------------------------------ rounds


def load_results(book_dir: Path) -> dict[str, Any]:
    path = book_dir / STRUCTFIX_RESULTS
    if path.is_file():
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if data.get("version") == RESULTS_VERSION:
                return data
        except ValueError:
            pass
    return {"version": RESULTS_VERSION, "items": {}}


def save_results(book_dir: Path, data: dict[str, Any]) -> None:
    path = book_dir / STRUCTFIX_RESULTS
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=1, sort_keys=True), encoding="utf-8")
    tmp.replace(path)


def plan_round(stored: dict[str, Any] | None, rnd: int, engines: tuple[str, ...], force: bool = False) -> list[str]:
    """Variants of round ``rnd`` still to run for one item (``stored``: its archived record, or ``None``).
    Round 2 runs only after a complete round 1 in which no candidate passed the gate."""
    cands = {c["variant"]: c for c in (stored or {}).get("candidates") or [] if c.get("kind") != "error"}
    if rnd == 2:
        first = [v for v, spec in VARIANTS.items() if spec["round"] == 1 and spec["engine"] in engines]
        if any(v not in cands for v in first) or any((c.get("gate") or {}).get("pass") for c in cands.values()
                                                   if c.get("round") == 1):
            return []
    out = []
    for v, spec in VARIANTS.items():
        if spec["round"] != rnd or spec["engine"] not in engines:
            continue
        if spec.get("if_looped") and not (cands.get("ovis_formula") or {}).get("looped"):
            continue
        if force or v not in cands:
            out.append(v)
    return out


def run_round(rnd: int, todo: list[dict[str, Any]], source_root: Path, run_dir: Path, *,
              mineru_key: str | None, modal_python: Path | None, prompts: dict[str, str] | None,
              progress: Callable[[str], None] = print) -> dict[str, Any]:
    """Run one round. ``todo``: ``{entry, book_dir, item, stored, variants}``. Renders the crops, calls the
    engines, compile-checks and gates every candidate, and archives it in the book's results file."""
    pdflatex = shutil.which("pdflatex") is not None
    jobs: list[dict[str, Any]] = []
    by_book: dict[Path, list[dict[str, Any]]] = {}
    for t in todo:
        by_book.setdefault(t["book_dir"], []).append(t)
    contexts: dict[tuple[str, int], PageContext] = {}
    for book_dir, items in by_book.items():
        pages = {p["page_index"]: p for p in json.loads((book_dir / "ocr_pages.json").read_text())["pages"]}
        remap = load_remap(items[0]["entry"], book_dir)
        with pymupdf.open(Path(source_root) / items[0]["entry"]["source_path"]) as doc:
            for t in items:
                it = t["item"]
                page = doc[it["page"]]
                ctx = contexts.get((book_dir.name, it["page"]))
                if ctx is None:
                    ctx = contexts[(book_dir.name, it["page"])] = PageContext(page, pages[it["page"]], remap)
                for v in t["variants"]:
                    spec = VARIANTS[v]
                    merged = ctx.merges(it["element"]) if spec.get("merge") else []
                    boxes = [it["bbox"]] + [ctx.elements[m["element"]]["bbox"] for m in merged]
                    pads = [crop_box(b, spec["pad"]) for b in boxes]
                    box = [min(p[0] for p in pads), min(p[1] for p in pads), max(p[2] for p in pads),
                           max(p[3] for p in pads)]
                    png, size = render_box(page, box, spec["dpi"])
                    jobs.append({"t": t, "variant": v, "png": png, "size": size, "merged": merged,
                                 "crop": {"bbox": box, "dpi": spec["dpi"], "pad": spec["pad"]},
                                 "crop_sha": hashlib.sha256(png).hexdigest()[:16],
                                 "jkey": f"{book_dir.name}|{it['key']}|{v}"})
    out: dict[str, dict[str, Any]] = {}
    meta: dict[str, Any] = {"round": rnd}
    mj = [j for j in jobs if VARIANTS[j["variant"]]["engine"] == "mineru"]
    if mj:
        meta["mineru"] = []
        for b in range(0, len(mj), MINERU_BATCH):
            chunk = mj[b:b + MINERU_BATCH]
            res = mineru_batch(crops_pdf([(j["png"], j["size"]) for j in chunk]), f"structfix_r{rnd}_{b // MINERU_BATCH}",
                               mineru_key or "", run_dir)
            meta["mineru"].append({k: res.get(k) for k in ("ok", "batch_id", "seconds", "error")})
            progress(f"round {rnd} mineru batch {b // MINERU_BATCH}: ok={res['ok']} {res['seconds']}s"
                     + (f" error={res.get('error')}" if not res["ok"] else ""))
            for n, j in enumerate(chunk):
                if not res["ok"]:
                    out[j["jkey"]] = {"kind": "error", "latex": "", "error": res.get("error")}
                    continue
                blocks = res["pages"].get(n, [])
                text, kind = pick(blocks, j["t"]["item"]["category"] == "table")
                out[j["jkey"]] = {"latex": text, "kind": kind, "raw": [list(x) for x in blocks][:20],
                                  "batch_id": res.get("batch_id"), "batch_seconds": res["seconds"]}
    oj = [j for j in jobs if VARIANTS[j["variant"]]["engine"] == "ovis"]
    if oj:
        spec_of = {j["jkey"]: VARIANTS[j["variant"]] for j in oj}
        res = ovis_modal([{"key": j["jkey"], "png": j["png"], "prompt": spec_of[j["jkey"]]["prompt"],
                           "max_tokens": spec_of[j["jkey"]]["max_tokens"],
                           "repetition_penalty": spec_of[j["jkey"]].get("repetition_penalty")} for j in oj],
                         prompts or {}, modal_python, run_dir / f"ovis_r{rnd}")
        meta["ovis"] = {"ok": res["ok"], "meta": res.get("meta"), "error": res.get("error")}
        progress(f"round {rnd} ovis: ok={res['ok']} {len(res['res'])} results")
        for j in oj:
            r = res["res"].get(j["jkey"])
            if not r:
                out[j["jkey"]] = {"kind": "error", "latex": "", "error": res.get("error") or "missing"}
                continue
            is_table = j["t"]["item"]["category"] == "table"
            if spec_of[j["jkey"]]["prompt"] == "structured":
                blocks = parse_structured(r.get("text", ""))
                text, kind = pick(blocks, is_table) if blocks is not None else ("", "badjson")
            else:
                text = strip_dollars(r.get("text", ""))
                kind = "table" if "<table" in text.lower() else ("formula" if text else "none")
            out[j["jkey"]] = {"latex": text, "kind": kind, "raw": (r.get("text") or "")[:4000],
                              "tokens": r.get("tokens"), "finish": r.get("finish"), "looped": looped(r)}
    tally: dict[str, int] = {}
    for book_dir, items in by_book.items():
        data = load_results(book_dir)
        for t in items:
            it = t["item"]
            rec = data["items"].get(it["key"])
            if not rec or rec.get("content_sha") != it["content_sha"]:
                rec = {k: it[k] for k in ("page", "element", "category", "bbox", "class", "content_sha")}
                rec["candidates"] = []
            ctx = contexts[(book_dir.name, it["page"])]
            for j in (j for j in jobs if j["t"] is t):
                v = j["variant"]
                spec = VARIANTS[v]
                cand = {"round": spec["round"], "variant": v, "family": spec["family"], "engine": spec["engine"],
                        **out.get(j["jkey"], {"kind": "error", "latex": "", "error": "no result"}),
                        "crop": j["crop"], "crop_sha": j["crop_sha"]}
                if j["merged"]:
                    cand["merged"] = j["merged"]
                if cand["kind"] != "error":
                    cand["latex"] = normalize_candidate(cand.get("latex", ""), cand["kind"])
                    cand["compile"] = compile_check(cand.get("latex", ""), cand["kind"], pdflatex)
                    cand["gate"] = ctx.verdict(it, cand)
                    key = f"r{spec['round']}:{v}:{'pass' if cand['gate']['pass'] else 'fail'}"
                    tally[key] = tally.get(key, 0) + 1
                rec["candidates"] = [c for c in rec["candidates"] if c.get("variant") != v] + [cand]
            rec["rounds"] = max(c["round"] for c in rec["candidates"])
            rec["passed"] = any((c.get("gate") or {}).get("pass") for c in rec["candidates"])
            data["items"][it["key"]] = rec
        save_results(book_dir, data)
    meta["tally"] = dict(sorted(tally.items()))
    return meta


def regate(entry: dict[str, Any], book_dir: Path, source_root: Path) -> int:
    """Re-evaluate the stored candidates with the current code: normalise each body (and recompile it when that
    changed it) and recompute its gate verdict, against the element's original OCR text. Items whose element is
    gone or whose text changed are skipped. Idempotent: an unchanged state rewrites nothing. Returns the number
    of candidates whose stored record changed."""
    data = load_results(book_dir)
    items = [it for it in data["items"].values() if it.get("candidates")]
    if not items:
        return 0
    pages = {p["page_index"]: p for p in json.loads((book_dir / "ocr_pages.json").read_text())["pages"]}
    pdflatex = shutil.which("pdflatex") is not None
    changed = 0
    remap = load_remap(entry, book_dir)
    with pymupdf.open(Path(source_root) / entry["source_path"]) as doc:
        contexts: dict[int, PageContext] = {}
        for it in items:
            page, n = it.get("page"), it.get("element")
            if page not in pages or not isinstance(page, int) or not 0 <= page < doc.page_count:
                continue
            elements = pages[page].get("elements") or []
            if not isinstance(n, int) or not 0 <= n < len(elements):
                continue
            ctx = contexts.get(page)
            if ctx is None:
                ctx = contexts[page] = PageContext(doc[page], pages[page], remap)
            if _content_sha(ctx.original(n)) != it.get("content_sha"):
                continue
            for cand in it["candidates"]:
                if cand.get("kind") == "error":
                    continue
                before = json.dumps(cand, sort_keys=True)
                body = normalize_candidate(cand.get("latex", ""), cand.get("kind", ""))
                if body != cand.get("latex"):
                    cand["latex"] = body
                    cand["compile"] = compile_check(body, cand.get("kind", ""), pdflatex)
                cand["gate"] = ctx.verdict(it, cand)
                changed += json.dumps(cand, sort_keys=True) != before
            it["passed"] = any((c.get("gate") or {}).get("pass") for c in it["candidates"])
    if changed:
        save_results(book_dir, data)
    return changed


def structfix(manifest_path: Path, work_dir: Path, source_root: Path, *, only: str | None = None,
              engines: tuple[str, ...] = ("mineru", "ovis"), rounds: int = MAX_ROUNDS, dry_run: bool = False,
              force: bool = False, limit: int | None = None, env_file: Path | None = None,
              modal_python: Path | None = None, ovis_prompts: Path | None = None, max_cost: float = 1.0,
              progress: Callable[[str], None] = print) -> dict[str, Any]:
    if not 1 <= rounds <= MAX_ROUNDS:
        raise RuntimeError(f"--rounds must be 1 or {MAX_ROUNDS}")
    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    prefixes = [p for p in (only or "").split(",") if p]
    books = []
    for entry in manifest["entries"]:
        s16 = sha16(entry["sha256"])
        if prefixes and not any(s16.startswith(p) for p in prefixes):
            continue
        book_dir = Path(work_dir) / s16
        if (book_dir / "ocr_pages.json").is_file():
            books.append((entry, book_dir, collect(book_dir)))
    items_total = sum(len(c) for _, _, c in books)
    if not dry_run:  # stored verdicts follow the current gate (idempotent when nothing changed)
        summary_regate = sum(regate(entry, book_dir, source_root) for entry, book_dir, _ in books)
    else:
        summary_regate = 0
    if limit is not None:
        kept, budget = [], limit
        for entry, book_dir, items in books:
            kept.append((entry, book_dir, items[:max(budget, 0)]))
            budget -= len(items)
        books = kept
    summary: dict[str, Any] = {"books": len(books), "severe_items": items_total, "regated": summary_regate,
                               "rounds": {}}
    key = read_key("MINERU_API_KEY", env_file) if "mineru" in engines else None
    prompts = None
    run_dir = Path(work_dir) / "_structfix" / time.strftime("%Y%m%d_%H%M%S")
    for rnd in range(1, rounds + 1):
        todo = []
        for entry, book_dir, items in books:
            stored = load_results(book_dir)["items"]
            for it in items:
                have = stored.get(it["key"])
                if have and have.get("content_sha") != it["content_sha"]:
                    have = None
                variants = plan_round(have, rnd, engines, force)
                if variants:
                    todo.append({"entry": entry, "book_dir": book_dir, "item": it, "stored": have,
                                 "variants": variants})
        n_ovis = sum(VARIANTS[v]["engine"] == "ovis" for t in todo for v in t["variants"])
        n_mineru = sum(VARIANTS[v]["engine"] == "mineru" for t in todo for v in t["variants"])
        info: dict[str, Any] = {"items": len(todo), "mineru_images": n_mineru, "ovis_images": n_ovis,
                                "modal_estimate_usd": modal_estimate(n_ovis) if n_ovis else 0.0}
        summary["rounds"][rnd] = info
        if dry_run or not todo:
            if dry_run and rnd == 1 and rounds == 2:
                summary["round2_upper_bound_ovis_images"] = 2 * len(todo)
            if dry_run:
                break
            continue
        if n_ovis and info["modal_estimate_usd"] > max_cost:
            raise RuntimeError(f"round {rnd}: Modal estimate ${info['modal_estimate_usd']} exceeds --max-cost {max_cost}")
        if n_mineru and not key:
            raise RuntimeError("MINERU_API_KEY is not set (environment or --env-file)")
        if n_ovis:
            if modal_python is None or ovis_prompts is None:
                raise RuntimeError("--modal-python and --ovis-prompts are required for the ovis engine")
            if prompts is None:
                prompts = {k: (Path(ovis_prompts) / f).read_text(encoding="utf-8") for k, f in PROMPT_FILES.items()}
        meta = run_round(rnd, todo, source_root, run_dir, mineru_key=key, modal_python=modal_python,
                         prompts=prompts, progress=progress)
        info.update(tally=meta["tally"], mineru=meta.get("mineru"), ovis=meta.get("ovis"))
        max_cost -= info["modal_estimate_usd"]
    if not dry_run:
        run_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / "run.json").write_text(json.dumps(summary, indent=1, default=str))
        summary["run_dir"] = str(run_dir)
    return summary
