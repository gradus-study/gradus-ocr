"""Manifest tests (MIT-licensed; synthetic data only)."""

from __future__ import annotations

import pymupdf

from ocr_serving.rescan.manifest import build_manifest

from .conftest import row, write_inventory


def _pdf(path, pages=2):
    path.parent.mkdir(parents=True, exist_ok=True)
    with pymupdf.open() as doc:
        for i in range(pages):
            doc.new_page().insert_text((50, 60), f"SYNTH {path.name} {i}")
        doc.save(path)


def test_file_id_prefix_lookup_page_count_and_ordering(tmp_path):
    src = tmp_path / "src"
    _pdf(src / "owui_uploads" / "id1_a.pdf", 3)
    _pdf(src / "b.pdf", 1)
    inv = write_inventory(tmp_path, [row("b.pdf", "x"), row("a.pdf", "id1")])
    m = build_manifest(inv, src, tmp_path / "m.json")
    assert [e["source_path"] for e in m["entries"]] == sorted(
        [e["source_path"] for e in m["entries"]], key=lambda p: next(e["sha256"] for e in m["entries"] if e["source_path"] == p)
    )
    by = {e["source_path"]: e for e in m["entries"]}
    assert by["owui_uploads/id1_a.pdf"]["page_count"] == 3
    assert by["b.pdf"]["kind"] == "pdf_full_ocr"
    assert (tmp_path / "m.json").is_file()


def test_unresolved_and_excluded(tmp_path):
    src = tmp_path / "src"
    src.mkdir()
    (src / "gh.md").write_text("SYNTH", encoding="utf-8")
    (src / "t.txt").write_text("SYNTH t", encoding="utf-8")
    (src / "noext").write_text("SYNTH n", encoding="utf-8")
    inv = write_inventory(tmp_path, [
        row("gh.md", status="EXCLUDE"), row("t.txt", ext=".txt"), row("noext", ext=""),
        row("missing.pdf"),
    ])
    m = build_manifest(inv, src)
    kinds = {e["source_path"]: e["kind"] for e in m["entries"]}
    assert kinds == {"gh.md": "skip", "t.txt": "text", "noext": "skip"}
    assert [u["filename"] for u in m["unresolved"]] == ["missing.pdf"]


def test_tlf_match_by_basename_and_pdf_field_and_unmatched(tmp_path):
    src = tmp_path / "src"
    _pdf(src / "m1.pdf")
    _pdf(src / "m2.pdf")
    inv = write_inventory(
        tmp_path,
        [row("m1.pdf"), row("m2.pdf", pdf="/other/dir/m2.pdf")],
        tlf_a=["m1.pdf", "never.pdf"], tlf_b=["m2.pdf"],
    )
    m = build_manifest(inv, src)
    assert {e["source_path"]: e["kind"] for e in m["entries"]} == {
        "m1.pdf": "pdf_text_layer_first", "m2.pdf": "pdf_text_layer_first"}
    assert m["unmatched_tlf"] == ["never.pdf"]


def test_duplicate_pdf_keeps_all_refs_and_lowest_rank_kind(tmp_path):
    src = tmp_path / "src"
    _pdf(src / "one.pdf")
    (src / "two.pdf").write_bytes((src / "one.pdf").read_bytes())
    inv = write_inventory(tmp_path, [row("one.pdf", kb="A"), row("two.pdf", kb="B")], tlf_a=["two.pdf"])
    m = build_manifest(inv, src)
    assert len(m["entries"]) == 1
    entry = m["entries"][0]
    assert entry["kind"] == "pdf_full_ocr"
    assert {r["kb"] for r in entry["upload_refs"]} == {"A", "B"}


def test_unreadable_pdf_is_skipped(tmp_path):
    src = tmp_path / "src"
    src.mkdir()
    (src / "bad.pdf").write_bytes(b"not a pdf")
    m = build_manifest(write_inventory(tmp_path, [row("bad.pdf")]), src)
    assert m["entries"][0]["kind"] == "skip" and m["entries"][0]["page_count"] is None


def test_markdown_row_resolves_through_its_pdf_basename(tmp_path):
    src = tmp_path / "src"
    _pdf(src / "books" / "manual.pdf")
    inv = write_inventory(
        tmp_path,
        [row("manual.md", status="MINERU_ORIGIN_PDF", ext=".md", pdf="/prod/x/manual.pdf")],
        tlf_a=["manual.pdf"],
    )
    m = build_manifest(inv, src)
    assert m["unresolved"] == []
    assert (m["entries"][0]["source_path"], m["entries"][0]["kind"]) == ("books/manual.pdf", "pdf_text_layer_first")
