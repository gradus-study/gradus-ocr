"""Runner tests (MIT-licensed; synthetic data only; FakeBackend)."""

from __future__ import annotations

import json
from pathlib import Path

import pymupdf
import pytest

from deeptutor.services.rag.tm_blocks.ocr_adapters import validate_ocr_pages
from ocr_serving.rescan import runner
from ocr_serving.rescan.backend import FakeBackend
from ocr_serving.rescan.manifest import build_manifest
from ocr_serving.rescan.runner import parse_structured, probe_score

from .conftest import draw_image, draw_lines, prose, row, write_inventory

BOX = json.dumps([{"category": "text", "content": "SYNTH body", "bbox": [100, 100, 300, 200]}])


def _setup(tmp_path, builders, name="b.pdf", tlf=()):
    src = tmp_path / "src"
    src.mkdir(exist_ok=True)
    with pymupdf.open() as doc:
        for build in builders:
            build(doc)
        doc.save(src / name)
    m = build_manifest(write_inventory(tmp_path, [row(name)], tlf_a=tlf), src, tmp_path / "m.json")
    return src, m["entries"][0]


def _go(tmp_path, src, backend, **kw):
    return runner.run(tmp_path / "m.json", tmp_path / "work", backend, source_root=src, **kw)


def _pages(tmp_path, entry):
    return {p["page_index"]: p for p in json.loads(
        (tmp_path / "work" / entry["sha256"][:16] / "ocr_pages.json").read_text())["pages"]}


def _scan(doc, w=595, h=842):
    draw_image(doc.new_page(width=w, height=h))


def test_parse_structured_rules():
    assert parse_structured(BOX)[0]["category"] == "text"
    assert parse_structured("```json\n" + BOX + "\n```") is not None
    assert parse_structured("[]") == []
    for bad in ("", "nope", "{}", '[1]', '[{"content": "x"}]', '[{"category": "text", "bbox": [1, 2]}]',
                '[{"category": "text", "content": 3}]', '[{"category": "text", "bbox": ["a", 1, 2, 3]}]'):
        assert parse_structured(bad) is None


def test_probe_score_prefers_clean_text():
    assert probe_score("Hello world 123") > probe_score("░▒▓░▒▓░ ab")
    assert probe_score("  ") == 0.0


def test_rotation_probe_selects_book_rotation_and_unrotates_boxes(tmp_path):
    src, entry = _setup(tmp_path, [_scan, _scan, _scan, _scan])

    def respond(prompt, name):
        if prompt == "markdown":
            return "Readable probe text 123" if name.endswith("_r180.png") else "░▒▓ ░▒"
        return BOX

    fake = FakeBackend(respond=respond)
    report = _go(tmp_path, src, fake, probe_rotation=True)
    assert report["files"][0]["book_rotation"] == 180
    probe = json.loads((tmp_path / "work" / entry["sha256"][:16] / "book_rotation.json").read_text())
    assert probe["rotation"] == 180 and len(probe["pages"]) == 3
    page = _pages(tmp_path, entry)[0]
    assert page["elements"][0]["bbox"] == [700.0, 800.0, 900.0, 900.0]  # 180 degrees unrotated
    markdown_calls = [c for c in fake.calls if c[0] == "markdown"]
    assert len(markdown_calls) == 1 and len(markdown_calls[0][1]) == 12
    # second run reuses the probe and the raw results
    before = len(fake.calls)
    _go(tmp_path, src, fake, probe_rotation=True)
    assert len(fake.calls) == before


def test_rotation_probe_ignores_small_score_differences(tmp_path):
    src, entry = _setup(tmp_path, [_scan, _scan])

    def respond(prompt, name):
        if prompt == "markdown":
            return "Readable probe text 1234" if name.endswith("_r90.png") else "Readable probe text 123"
        return BOX

    report = _go(tmp_path, src, FakeBackend(respond=respond), probe_rotation=True)
    assert report["files"][0]["book_rotation"] == 0  # 90 wins by under 10 percent


def test_split_page_merges_halves_in_reading_order(tmp_path):
    src, entry = _setup(tmp_path, [lambda d: _scan(d, 842, 595)])

    def respond(prompt, name):
        if prompt == "markdown":
            return "probe"
        side = "LEFT" if name.endswith("_L.png") else "RIGHT"
        return json.dumps([{"category": "text", "content": side, "bbox": [0, 0, 1000, 1000]}])

    report = _go(tmp_path, src, FakeBackend(respond=respond))
    page = _pages(tmp_path, entry)[0]
    assert report["files"][0]["split_pages"] == 1
    assert [(e["content"], e["bbox"]) for e in page["elements"]] == [
        ("LEFT", [0.0, 0.0, 500.0, 1000.0]), ("RIGHT", [500.0, 0.0, 1000.0, 1000.0])]


def test_failed_scan_page_leaves_empty_record_and_is_reported(tmp_path):
    src, entry = _setup(tmp_path, [_scan, _scan])

    def respond(prompt, name):
        if prompt == "markdown":
            return "probe"
        return "garbage" if name == "p0001.png" else BOX

    report = _go(tmp_path, src, FakeBackend(respond=respond))
    failed = report["files"][0]["failed_pages"]
    assert [(f["page_index"], f["fallback"]) for f in failed] == [(1, "empty")]
    pages = _pages(tmp_path, entry)
    assert pages[1]["elements"] == [] and pages[0]["elements"][0]["content"] == "SYNTH body"
    raw = json.loads((tmp_path / "work" / entry["sha256"][:16] / "raw" / "p0001.json").read_text())
    assert raw["status"] == "failed" and raw["halves"]["full"]["attempts"] == 2
    # a failed page is not retried on resume unless asked to
    fake = FakeBackend(respond=lambda p, n: BOX)
    _go(tmp_path, src, fake)
    assert fake.calls == []
    _go(tmp_path, src, fake, retry_failed=True)
    assert [c[1] for c in fake.calls] == [["p0001.png"]]
    assert _pages(tmp_path, entry)[1]["elements"][0]["content"] == "SYNTH body"


def test_backend_error_counts_as_failure(tmp_path):
    from ocr_serving.rescan.backend import RawResult

    class Broken(FakeBackend):
        def run(self, images, prompt):
            return [RawResult("", None, "boom") for _ in images]

    src, entry = _setup(tmp_path, [_scan])
    report = _go(tmp_path, src, Broken())
    assert report["files"][0]["failed_pages"][0]["reason"] == "full: boom"


def test_dry_run_plans_without_backend_or_outputs(tmp_path):
    src, entry = _setup(tmp_path, [_scan, lambda d: draw_lines(d.new_page(), prose())], name="g.pdf", tlf=["g.pdf"])
    fake = FakeBackend()
    report = _go(tmp_path, src, fake, dry_run=True)
    f = report["files"][0]
    assert fake.calls == [] and (f["pages"], f["ocr_pages"], f["text_layer_pages"], f["ocr_images"]) == (2, 1, 1, 1)
    assert not (tmp_path / "work" / entry["sha256"][:16] / "ocr_pages.json").exists()
    assert (tmp_path / "work" / "report.json").is_file() and (tmp_path / "work" / "report.md").is_file()


def test_batches_respect_batch_size_and_pages_dir_is_removed(tmp_path):
    src, entry = _setup(tmp_path, [_scan] * 5)
    fake = FakeBackend()
    _go(tmp_path, src, fake, batch_size=2)
    sizes = [len(c[1]) for c in fake.calls if c[0] == "document_structured"]
    assert sizes == [2, 2, 1]
    assert not (tmp_path / "work" / entry["sha256"][:16] / "pages").exists()


def test_only_and_limit_and_listing_of_non_pdf(tmp_path):
    src = tmp_path / "src"
    src.mkdir()
    for name in ("a.pdf", "b.pdf"):
        with pymupdf.open() as doc:
            _scan(doc)
            page = doc.new_page()
            page.insert_text((50, 60), name)
            doc.save(src / name)
    (src / "n.md").write_text("SYNTH note", encoding="utf-8")
    m = build_manifest(write_inventory(tmp_path, [row("a.pdf"), row("b.pdf"), row("n.md", ext=".md")]), src, tmp_path / "m.json")
    fake = FakeBackend()
    one = _go(tmp_path, src, fake, limit=1)
    assert len(one["files"]) == 1 and [e["kind"] for e in one["listed"]] == ["markdown"]
    pdf_entries = [e for e in m["entries"] if e["kind"] == "pdf_full_ocr"]
    only = _go(tmp_path, src, fake, only=pdf_entries[1]["sha256"][:8])
    assert [f["sha256"] for f in only["files"]] == [pdf_entries[1]["sha256"]]


def test_output_imports_and_pipeline_builds_blocks(tmp_path):
    TmFtsPipeline = pytest.importorskip("deeptutor.services.rag.pipelines.tm_fts.pipeline").TmFtsPipeline
    src, entry = _setup(tmp_path, [_scan, lambda d: draw_lines(d.new_page(), prose())], name="g.pdf", tlf=["g.pdf"])
    cache_root = tmp_path / "cache"
    report = _go(tmp_path, src, FakeBackend(respond=lambda p, n: BOX if p != "markdown" else "probe"), cache_root=cache_root)
    f = report["files"][0]
    assert f["imported"] and f["import_status"] == "imported"
    payload = json.loads((tmp_path / "work" / f["sha16"] / "ocr_pages.json").read_text())
    validate_ocr_pages(payload, engine="ovisocr", page_count=2)
    assert [p["source"] for p in payload["pages"]] == ["ocr", "text_layer"]
    # a finished book is skipped (done.json), reusing its stored import result
    again = _go(tmp_path, src, FakeBackend(), cache_root=cache_root)
    assert again["files"][0]["skipped_done"] is True and again["files"][0]["import_status"] == "imported"
    (tmp_path / "work" / f["sha16"] / "done.json").unlink()
    third = _go(tmp_path, src, FakeBackend(), cache_root=cache_root)
    assert third["files"][0]["import_status"] == "already_exists" and not third["files"][0]["skipped_done"]

    kb = tmp_path / "kb"
    (kb / "raw").mkdir(parents=True)
    pdf = kb / "raw" / "g.pdf"
    pdf.write_bytes((src / "g.pdf").read_bytes())

    class Stub:
        def active_engine(self):
            return ""

    pipeline = TmFtsPipeline(str(kb), cache_root=cache_root, parse_service=Stub())
    pages = pipeline._load_mineru_pages(pdf, kb, "ovisocr")
    text = " ".join(p.text for p in pages)
    assert "SYNTH body" in text and "SYNTH line 05" in text


def test_cli_manifest_and_dry_run(tmp_path, capsys):
    from ocr_serving.rescan.cli import main

    src, entry = _setup(tmp_path, [_scan], name="c.pdf")
    inv = tmp_path / "inventory.json"
    assert main(["manifest", "--inventory", str(inv), "--source-root", str(src), "--out", str(tmp_path / "m2.json")]) == 0
    assert '"pdf_full_ocr": 1' in capsys.readouterr().out
    assert main(["run", "--manifest", str(tmp_path / "m2.json"), "--work", str(tmp_path / "w2"),
                 "--source-root", str(src), "--dry-run"]) == 0
    assert (tmp_path / "w2" / "report.json").is_file()
