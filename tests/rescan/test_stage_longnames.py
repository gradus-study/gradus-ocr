"""Stage tests for over-long filenames and idempotent re-runs (MIT-licensed; synthetic data only)."""

from __future__ import annotations

import json
import os

import pymupdf

from ocr_serving.rescan import stage
from ocr_serving.rescan.manifest import build_manifest

from .conftest import row, write_inventory


def _pdf(path, tag):
    path.parent.mkdir(parents=True, exist_ok=True)
    with pymupdf.open() as doc:
        doc.new_page().insert_text((50, 60), f"SYNTH {tag}")
        doc.save(path)
    return path


LONG = "测试教材_ 第三卷, 示例内容 sample content -- Иванов, Пример Примерович; " + "很长的书名" * 9 + " -- 01234.pdf"


def _setup(tmp_path):
    (tmp_path / "prod").mkdir()
    long_pdf = tmp_path / "prod" / LONG
    long_pdf.write_bytes(_pdf(tmp_path / "base.pdf", "long").read_bytes())
    short_pdf = _pdf(tmp_path / "prod" / "short.pdf", "short")
    inv = write_inventory(tmp_path, [
        row("l.md", "id-l", ext=".md", pdf=str(long_pdf)),
        row("s.md", "id-s", ext=".md", pdf=str(short_pdf)),
    ])
    return inv, tmp_path / "src"


def test_long_non_ascii_name_stages_and_map_points_at_it(tmp_path):
    assert 240 < len(LONG.encode()) <= 255 < len(f".{LONG}.tmp".encode())  # a temp name built from it would overflow
    inv, src = _setup(tmp_path)
    result = stage.stage(inv, src, roots=[])
    rel = result["files"]["id-l"]["staged_path"]
    name = rel.rsplit("/", 1)[1]
    assert len(name.encode()) <= 255 and name.endswith(".pdf")
    assert name == LONG  # a valid name is kept as is
    assert (src / rel).is_file()
    assert result["files"]["id-s"]["staged_path"] == "staged/local_pdf/short.pdf"
    assert not [p for p in (src / "staged" / "local_pdf").iterdir() if p.name.endswith(".tmp")]
    saved = json.loads((src / "staged" / "staging_map.json").read_text(encoding="utf-8"))
    assert saved["files"]["id-l"]["staged_path"] == rel
    manifest = build_manifest(inv, src, tmp_path / "m.json")
    assert rel in {e["source_path"] for e in manifest["entries"]}


def test_rerun_skips_done_copies_and_ignores_leftover_tmp(tmp_path, monkeypatch):
    inv, src = _setup(tmp_path)
    first = stage.stage(inv, src, roots=[])
    leftover = src / "staged" / "local_pdf" / ".stage-deadbeef.tmp"
    leftover.write_bytes(b"partial")
    calls = []
    real = stage.shutil.copyfile
    monkeypatch.setattr(stage.shutil, "copyfile", lambda a, b: (calls.append(b), real(a, b))[1])
    second = stage.stage(inv, src, roots=[])
    assert calls == []
    assert second["files"] == first["files"]
    assert leftover.read_bytes() == b"partial"
    assert second["summary"]["unique_files"] == 2


def test_rerun_overwrites_stale_tmp_of_same_file_and_dry_run_names_match(tmp_path):
    inv, src = _setup(tmp_path)
    dry = stage.stage(inv, src, roots=[], dry_run=True)
    assert not (src / "staged").exists()
    stale = src / "staged" / "local_pdf"
    stale.mkdir(parents=True)
    sha = dry["files"]["id-l"]["sha256"]
    (stale / f".stage-{sha[:16]}.tmp").write_bytes(b"junk")
    real = stage.stage(inv, src, roots=[])
    assert {k: v["staged_path"] for k, v in dry["files"].items()} == {k: v["staged_path"] for k, v in real["files"].items()}
    assert not (stale / f".stage-{sha[:16]}.tmp").exists()
    assert (src / real["files"]["id-l"]["staged_path"]).read_bytes() == (tmp_path / "prod" / LONG).read_bytes()


def test_fit_name_char_boundary_and_collision():
    sha = "ab" * 32
    name = "é" * 200 + ".pdf"
    out = stage.fit_name(name, sha)
    assert len(out.encode()) <= 255 and out.endswith(f"_{sha[:8]}.pdf")
    out.encode("utf-8").decode("utf-8")
    assert stage.fit_name("a.pdf", sha) == "a.pdf"
    assert stage.fit_name("a.pdf", sha, force_hash=True) == f"a_{sha[:8]}.pdf"


def test_same_long_name_collision_gets_hash_and_fits(tmp_path):
    a = tmp_path / "a" / LONG
    b = tmp_path / "b" / LONG
    a.parent.mkdir()
    b.parent.mkdir()
    a.write_bytes(_pdf(tmp_path / "x.pdf", "A").read_bytes())
    b.write_bytes(_pdf(tmp_path / "y.pdf", "B").read_bytes())
    inv = write_inventory(tmp_path, [row("a.md", "id-a", ext=".md", pdf=str(a)), row("b.md", "id-b", ext=".md", pdf=str(b))])
    src = tmp_path / "src"
    result = stage.stage(inv, src, roots=[])
    paths = {v["staged_path"] for v in result["files"].values()}
    assert len(paths) == 2
    for rel in paths:
        assert len(rel.rsplit("/", 1)[1].encode()) <= 255 and (src / rel).is_file()
