"""Manifest split and work-dir merge tests (MIT-licensed; synthetic data only)."""

from __future__ import annotations

import json
import shutil

import pymupdf
import pytest

from ocr_serving.rescan import cli, runner
from ocr_serving.rescan.backend import FakeBackend
from ocr_serving.rescan.manifest import build_manifest
from ocr_serving.rescan.split import merge_work, parse_parts, split_manifest

from .conftest import draw_image, row, write_inventory

BOX = json.dumps([{"category": "text", "content": "SYNTH body", "bbox": [100, 100, 300, 200]}])


def _books(tmp_path, page_counts):
    src = tmp_path / "src"
    src.mkdir(exist_ok=True)
    rows = []
    for i, count in enumerate(page_counts):
        name = f"book{i}.pdf"
        with pymupdf.open() as doc:
            for _ in range(count):
                draw_image(doc.new_page(width=595, height=842))
            doc.save(src / name)
        rows.append(row(name, file_id=f"f{i}"))
    m = build_manifest(write_inventory(tmp_path, rows), src, tmp_path / "m.json")
    return src, m


def _dir(m, i, work):
    return work / m["entries"][i]["sha256"][:16]


def test_parse_parts():
    assert parse_parts("a:1,b:1.5") == [("a", 1.0), ("b", 1.5)]
    for bad in ("a", "a:0", "a:1,a:2", ":1", "a:x"):
        with pytest.raises(ValueError):
            parse_parts(bad)


def test_split_is_deterministic_weighted_and_keeps_manifest_order(tmp_path):
    src, m = _books(tmp_path, [5, 1, 4, 2, 3, 6, 1, 2])
    work = tmp_path / "work"
    parts = [("local", 1.0), ("nb", 2.0)]
    s1 = split_manifest(tmp_path / "m.json", work, parts, tmp_path / "o1", source_root=src)
    s2 = split_manifest(tmp_path / "m.json", work, parts, tmp_path / "o2", source_root=src)
    strip = lambda s: [{k: v for k, v in p.items() if k not in ("manifest", "work_dir")} for p in s["parts"]]
    assert strip(s1) == strip(s2)
    assert (tmp_path / "o1" / "nb.manifest.json").read_text() == (tmp_path / "o2" / "nb.manifest.json").read_text()
    local, nb = s1["parts"]
    assert local["ocr_pages"] + nb["ocr_pages"] == 24 == s1["remaining_ocr_pages"]
    assert local["books"] + nb["books"] == 8
    assert abs(nb["ocr_pages"] - 2 * local["ocr_pages"]) <= 6  # proportional to the weights
    order = [e["sha256"] for e in m["entries"]]
    for name in ("local", "nb"):
        sub = json.loads((tmp_path / "o1" / f"{name}.manifest.json").read_text())
        idx = [order.index(e["sha256"]) for e in sub["entries"]]
        assert idx == sorted(idx) and sub["schema"] == "rescan_manifest"
    a = {e["sha256"] for e in json.loads((tmp_path / "o1" / "local.manifest.json").read_text())["entries"]}
    b = {e["sha256"] for e in json.loads((tmp_path / "o1" / "nb.manifest.json").read_text())["entries"]}
    assert not a & b and len(a | b) == 8
    assert (tmp_path / "o1" / "split_summary.json").is_file()


def test_split_skips_done_and_in_progress_and_uses_plan_json(tmp_path):
    src, m = _books(tmp_path, [2, 2, 2, 2])
    work = tmp_path / "work"
    _dir(m, 0, work).mkdir(parents=True)
    (_dir(m, 0, work) / "done.json").write_text("{}")
    (_dir(m, 1, work) / "raw").mkdir(parents=True)
    (_dir(m, 1, work) / "raw" / "p0000.json").write_text("{}")
    _dir(m, 2, work).mkdir(parents=True)
    (_dir(m, 2, work) / "plan.json").write_text(json.dumps([{"action": "ocr"}] * 7 + [{"action": "text_layer"}]))
    before = sorted(p.name for p in work.rglob("*"))
    with pytest.raises(ValueError, match="source-root"):
        split_manifest(tmp_path / "m.json", work, [("a", 1.0)], tmp_path / "o")
    s = split_manifest(tmp_path / "m.json", work, [("a", 1.0), ("b", 1.0)], tmp_path / "o", source_root=src)
    assert s["skipped_done"] == 1 and s["skipped_in_progress"] == 1
    assert s["in_progress_sha256"] == [m["entries"][1]["sha256"]]
    assert sorted(p.name for p in work.rglob("*")) == before  # work dir untouched
    assert s["remaining_books"] == 3 and s["remaining_ocr_pages"] == 7 + 2 + 2  # plan.json wins over the PDF
    first = [e["sha256"] for e in json.loads((tmp_path / "o" / "a.manifest.json").read_text())["entries"]]
    assert m["entries"][1]["sha256"] in first  # in progress -> keep-local (first part)
    assert s["parts"][0]["in_progress_books"] == [m["entries"][1]["sha256"]] and s["parts"][1]["in_progress_books"] == []
    listed = [e["sha256"] for n in ("a", "b") for e in json.loads((tmp_path / "o" / f"{n}.manifest.json").read_text())["entries"]]
    assert sorted(listed) == sorted(e["sha256"] for e in m["entries"][1:])
    assert "unresolved" in s and "unmatched_tlf" in s


def test_split_cli_prints_summary(tmp_path, capsys):
    src, m = _books(tmp_path, [1, 1])
    assert cli.main(["split", "--manifest", str(tmp_path / "m.json"), "--work", str(tmp_path / "w"),
                     "--parts", "x:1,y:1", "--out-dir", str(tmp_path / "o"), "--source-root", str(src)]) == 0
    out = json.loads(capsys.readouterr().out)
    assert [p["books"] for p in out["parts"]] == [1, 1]


def _finish(tmp_path, src, manifest, work):
    return runner.run(manifest, work, FakeBackend(respond=lambda p, n: BOX), source_root=src)


def _made(tmp_path):
    src, m = _books(tmp_path, [2, 1])
    # the FAKE marker is only written in a work dir by the fake backend: real runs here stay on it
    work2 = tmp_path / "w2"
    _finish(tmp_path, src, tmp_path / "m.json", work2)
    return src, m, work2


def test_merge_copies_verifies_and_refuses(tmp_path):
    src, m, w2 = _made(tmp_path)
    work = tmp_path / "work"
    work.mkdir()
    (w2 / ".junk").mkdir()
    rep = merge_work(w2, work)
    assert len(rep["copied"]) == 2 and not rep["refused"] and not rep["invalid"]
    assert (work / rep["copied"][0] / "done.json").is_file() and (work / rep["copied"][0] / "raw").is_dir()
    assert not (work / rep["copied"][0] / "pages").exists()
    assert not list(work.glob(".merge_*"))
    marker = work / rep["copied"][0] / "ocr_pages.json"
    marker.write_text(marker.read_text() + " ")  # local edit that merge must not overwrite
    again = merge_work(w2, work)
    assert sorted(again["refused"]) == sorted(rep["copied"]) and not again["copied"]
    assert marker.read_text().endswith(" ")
    forced = merge_work(w2, work, force=True)
    assert sorted(forced["copied"]) == sorted(rep["copied"]) and not marker.read_text().endswith(" ")


def test_merge_rejects_incomplete_and_corrupt_books(tmp_path):
    src, m, w2 = _made(tmp_path)
    keys = [e["sha256"][:16] for e in m["entries"]]
    (w2 / keys[0] / "done.json").unlink()                     # incomplete: no done.json
    raw = next((w2 / keys[1] / "raw").glob("p*.json"))
    raw.write_text("{not json")                               # corrupt raw
    work = tmp_path / "work"
    rep = merge_work(w2, work if work.mkdir() is None else work)
    assert rep["copied"] == [] and rep["incomplete"] == [keys[0]]
    assert rep["invalid"][0]["book"] == keys[1] and "raw" in rep["invalid"][0]["reason"]
    # page count mismatch with the plan
    shutil.rmtree(w2)
    _finish(tmp_path, src, tmp_path / "m.json", w2)
    path = w2 / keys[0] / "ocr_pages.json"
    data = json.loads(path.read_text())
    data["pages"] = data["pages"][:-1]
    path.write_text(json.dumps(data))
    rep = merge_work(w2, tmp_path / "work2")
    assert [i["book"] for i in rep["invalid"]] == [keys[0]] and "page count" in rep["invalid"][0]["reason"]
    assert rep["copied"] == [keys[1]]


def test_merge_cli_exit_codes(tmp_path):
    src, m, w2 = _made(tmp_path)
    work = tmp_path / "work"
    assert cli.main(["merge", "--from", str(w2), "--into", str(work)]) == 0
    assert cli.main(["merge", "--from", str(w2), "--into", str(work)]) == 1
    assert cli.main(["merge", "--from", str(w2), "--into", str(work), "--force"]) == 0


def test_run_after_merge_treats_books_as_done(tmp_path):
    pytest.importorskip("scripts.import_ocr_cache")
    src, m, w2 = _made(tmp_path)
    work = tmp_path / "work"
    merge_work(w2, work)
    (work / runner.FAKE_MARKER).write_text("x")  # fake-made results: keep the fake backend allowed
    fake = FakeBackend(respond=lambda p, n: BOX)
    report = runner.run(tmp_path / "m.json", work, fake, source_root=src)
    assert fake.calls == []
    assert all(f["skipped_done"] for f in report["files"]) and len(report["files"]) == 2
    # with an import target the books are re-assembled/imported from the merged raw results, still without OCR
    cache = tmp_path / "cache"
    report = runner.run(tmp_path / "m.json", work, fake, source_root=src, cache_root=cache)
    assert fake.calls == []
    assert all(f["imported"] for f in report["files"]) is True


def test_split_keep_local_pages_dir_and_live_guard(tmp_path):
    src, m = _books(tmp_path, [2, 2, 2])
    work = tmp_path / "work"
    (_dir(m, 0, work) / "pages").mkdir(parents=True)  # rendered ahead, no raw yet
    (_dir(m, 0, work) / "plan.json").write_text(json.dumps([{"action": "ocr"}] * 2))
    s = split_manifest(tmp_path / "m.json", work, [("a", 1.0), ("b", 1.0)], tmp_path / "o",
                       source_root=src, keep_local="b", allow_live=True)
    assert s["keep_local"] == "b" and s["parts"][1]["in_progress_books"] == [m["entries"][0]["sha256"]]
    assert s["skipped_in_progress"] == 1
    with pytest.raises(ValueError):
        split_manifest(tmp_path / "m.json", work, [("a", 1.0)], tmp_path / "o", source_root=src, keep_local="z")
    # a fresh log marks the work dir live
    (work / "rescan_20260101_000000.log").write_text("x")
    with pytest.raises(RuntimeError, match="looks live"):
        split_manifest(tmp_path / "m.json", work, [("a", 1.0)], tmp_path / "o", source_root=src)
    assert cli.main(["split", "--manifest", str(tmp_path / "m.json"), "--work", str(work), "--parts", "a:1",
                     "--out-dir", str(tmp_path / "o"), "--source-root", str(src)]) == 2
    old = (work / "rescan_20260101_000000.log")
    import os
    os.utime(old, (1, 1))
    split_manifest(tmp_path / "m.json", work, [("a", 1.0)], tmp_path / "o", source_root=src)


def test_merge_text_layer_only_book_without_raw(tmp_path):
    from .conftest import draw_lines, prose

    src = tmp_path / "src"
    src.mkdir()
    with pymupdf.open() as doc:
        for _ in range(2):
            draw_lines(doc.new_page(), prose())
        doc.save(src / "t.pdf")
    m = build_manifest(write_inventory(tmp_path, [row("t.pdf")], tlf_a=("t.pdf",)), src, tmp_path / "m.json")
    w2 = tmp_path / "w2"
    runner.run(tmp_path / "m.json", w2, FakeBackend(), source_root=src)
    key = m["entries"][0]["sha256"][:16]
    assert not (w2 / key / "raw").exists() and (w2 / key / "done.json").is_file()
    rep = merge_work(w2, tmp_path / "work")
    assert rep["copied"] == [key] and not rep["invalid"]
    assert (tmp_path / "work" / key / "done.json").is_file()
    assert not list((tmp_path / "work").glob(".*"))


def test_merge_target_states(tmp_path):
    src, m, w2 = _made(tmp_path)
    keys = [e["sha256"][:16] for e in m["entries"]]
    work = tmp_path / "work"
    (work / keys[0]).mkdir(parents=True)
    (work / keys[0] / "plan.json").write_text("[]")           # plan-only target: replaced
    (work / keys[1] / "raw").mkdir(parents=True)
    (work / keys[1] / "raw" / "p0000.json").write_text("{}")  # in progress: never replaced
    rep = merge_work(w2, work, force=True)
    assert rep["copied"] == [keys[0]] and rep["refused_in_progress"] == [keys[1]]
    assert (work / keys[0] / "done.json").is_file() and not (work / keys[1] / "done.json").exists()
    assert not list(work.glob(".*"))
    rep = merge_work(w2, work)  # keys[0] is done now: refuse without force
    assert rep["refused"] == [keys[0]] and rep["refused_in_progress"] == [keys[1]] and not rep["copied"]
    assert cli.main(["merge", "--from", str(w2), "--into", str(work), "--force"]) == 1
    (work / keys[1] / "pages").mkdir()  # pages/ alone also counts as in progress
    shutil.rmtree(work / keys[1] / "raw")
    assert merge_work(w2, work, force=True)["refused_in_progress"] == [keys[1]]


def test_merge_verify_extra_checks(tmp_path):
    src, m, w2 = _made(tmp_path)
    keys = [e["sha256"][:16] for e in m["entries"]]
    raw = next((w2 / keys[0] / "raw").glob("p*.json"))
    data = json.loads(raw.read_text())
    data["retryable"] = True
    raw.write_text(json.dumps(data))
    done_path = w2 / keys[1] / "done.json"
    done = json.loads(done_path.read_text())
    done["report"]["source_sha256"] = "f" * 64
    done_path.write_text(json.dumps(done))
    rep = merge_work(w2, tmp_path / "work")
    assert rep["incomplete"] == [keys[0]] and rep["copied"] == []
    assert rep["invalid"][0]["book"] == keys[1] and "source_sha256" in rep["invalid"][0]["reason"]
