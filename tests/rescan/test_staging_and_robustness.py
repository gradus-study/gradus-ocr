"""Staging, manifest rules, robustness, throughput (MIT-licensed; synthetic data only)."""

from __future__ import annotations

import json
from pathlib import Path

import pymupdf
import pytest

from ocr_serving.rescan import backend as backend_mod
from ocr_serving.rescan import runner, stage
from ocr_serving.rescan.backend import FakeBackend, RawResult, VllmOvisBackend
from ocr_serving.rescan.manifest import build_manifest
from ocr_serving.rescan.runner import BackendFailure, parse_structured

from .conftest import draw_image, draw_lines, prose, row, write_inventory

BOX = json.dumps([{"category": "text", "content": "SYNTH body", "bbox": [100, 100, 300, 200]}])


def _pdf(path: Path, pages: int = 2, text: str = "SYNTH", content: str | None = None) -> Path:
    """Text PDF; ``content`` fixes the page text independent of the file name."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with pymupdf.open() as doc:
        for i in range(pages):
            body = f"{content} page {i} " + "lorem ipsum dolor sit amet " * 6 if content else f"{text} {path.name} {i}"
            doc.new_page().insert_text((50, 60), body, fontsize=9)
        doc.save(path)
    return path


def _scan_pdf(path: Path, pages: int = 2) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with pymupdf.open() as doc:
        for _ in range(pages):
            draw_image(doc.new_page())
        doc.save(path)
    return path


def _manifest(tmp_path, src, names, **kw):
    inv = write_inventory(tmp_path, [row(n) for n in names], **kw)
    return build_manifest(inv, src, tmp_path / "m.json")


def _run(tmp_path, src, backend, **kw):
    return runner.run(tmp_path / "m.json", tmp_path / "work", backend, source_root=src, **kw)


# ----------------------------------------------------------------- stage / manifest


def test_normalize_stem_strips_origin_tags_punctuation_and_width():
    n = stage.normalize_stem
    assert n("Book Title (files.example.org, example.net)_origin.pdf") == n("Book Title.pdf") == "booktitle"
    assert n("Ｂｏｏｋ－Title -- Example Library.pdf") == "booktitle"
    assert n("示例教材 （第四版）.pdf") == n("示例教材(第四版)_origin.pdf") != n("示例教材.pdf")


def test_stage_copies_dedupes_prefers_original_and_writes_map(tmp_path):
    prod = tmp_path / "prod"
    origin = _pdf(prod / "books" / "Algebra Notes" / "Algebra Notes_origin.pdf", 3, content="vector spaces")
    original = _pdf(tmp_path / "dl" / "Algebra Notes (files.example.org).pdf", 3, content="vector spaces")
    wrong_pages = _pdf(tmp_path / "dl" / "Calculus.pdf", 5, content="limits")
    calc_origin = _pdf(prod / "books" / "Calculus" / "Calculus_origin.pdf", 2, content="limits")
    local = _pdf(prod / "local" / "Same.pdf", 1)
    twin = prod / "dl2" / "Same.pdf"
    twin.parent.mkdir(parents=True)
    twin.write_bytes(local.read_bytes())
    rows = [
        row("a.md", "id-a", status="MINERU_ORIGIN_PDF", ext=".md", pdf=str(origin)),
        row("c.md", "id-c", status="MINERU_ORIGIN_PDF", ext=".md", pdf=str(calc_origin)),
        row("s1.md", "id-s1", status="LOCAL_PDF", ext=".md", pdf=str(local)),
        row("s2.md", "id-s2", status="DOWNLOADS", ext=".md", pdf=str(twin)),
        row("gone.md", "id-g", status="LOCAL_PDF", ext=".md", pdf=str(prod / "nope.pdf")),
        row("owui.pdf", "id-o", status="UPLOAD_ORIGINAL_PROD_ONLY"),
    ]
    inv = tmp_path / "inv.json"
    inv.write_text(json.dumps({"rows": rows, "tlf_A": {}, "tlf_B": {}}))
    src = tmp_path / "src"
    dry = stage.stage(inv, src, roots=[tmp_path / "dl"], dry_run=True)
    assert not src.exists() and dry["summary"]["unique_files"] == 3 and dry["summary"]["bytes"] > 0
    result = stage.stage(inv, src, roots=[tmp_path / "dl"])
    files = result["files"]
    assert files["id-a"]["source_choice"] == "original" and files["id-a"]["origin"] == "mineru_origin"
    assert files["id-a"]["staged_path"] == "staged/mineru_origin/Algebra Notes (files.example.org).pdf"
    assert files["id-c"]["source_choice"] == "mineru_origin"  # same stem but 5 pages: not the original
    assert files["id-s1"]["staged_path"] == files["id-s2"]["staged_path"]  # one copy, deduped by sha256
    assert "id-o" not in files and [m["file_id"] for m in result["missing"]] == ["id-g"]
    assert (src / files["id-a"]["staged_path"]).read_bytes() == original.read_bytes()
    assert (src / "staged" / "staging_map.json").is_file()
    assert wrong_pages.is_file() and origin.is_file()  # sources untouched
    assert result["summary"]["originals_found"] == 1 and result["summary"]["origin_kept"] == 1
    assert files["id-a"]["candidates"] == 1 and files["id-a"]["match_status"] == "original"
    assert files["id-c"]["candidates"] == 0 and files["id-c"]["match_status"] == "no_candidate"


def test_stage_basename_collision_with_different_content_gets_suffix(tmp_path):
    one = _pdf(tmp_path / "p1" / "Same.pdf", 1, "ONE")
    two = _pdf(tmp_path / "p2" / "Same.pdf", 2, "TWO")
    inv = tmp_path / "inv.json"
    inv.write_text(json.dumps({"rows": [row("a.md", "a", status="LOCAL_PDF", pdf=str(one)),
                                        row("b.md", "b", status="LOCAL_PDF", pdf=str(two))]}))
    files = stage.stage(inv, tmp_path / "src", roots=[])["files"]
    assert files["a"]["staged_path"] != files["b"]["staged_path"]


def test_manifest_prefers_staged_pdf_over_md_and_never_accepts_md_for_pdf_rows(tmp_path):
    prod = _pdf(tmp_path / "prod" / "Book_origin.pdf", 4)
    src = tmp_path / "src"
    (src).mkdir()
    (src / "Book.md").write_text("MinerU output", encoding="utf-8")
    rows = [row("Book.md", "id1", status="MINERU_ORIGIN_PDF", ext=".md", pdf=str(prod))]
    inv = write_inventory(tmp_path, rows, tlf_a=["Book_origin.pdf"])
    # not staged yet: the .md next to it must NOT be taken
    m = build_manifest(inv, src)
    assert m["entries"] == [] and m["unresolved"][0]["reason"] == "pdf not staged"
    stage.stage(inv, src, roots=[])
    m = build_manifest(inv, src)
    entry = m["entries"][0]
    assert entry["kind"] == "pdf_text_layer_first" and entry["tlf"] == "A"
    assert entry["source_path"] == "staged/mineru_origin/Book_origin.pdf"
    assert (entry["origin"], entry["source_choice"]) == ("mineru_origin", "mineru_origin")
    ref = entry["upload_refs"][0]
    assert (ref["status"], ref["origin"], ref["source_choice"]) == ("MINERU_ORIGIN_PDF", "mineru_origin", "mineru_origin")


def test_manifest_skips_only_rows_marked_exclude(tmp_path):
    src = tmp_path / "src"
    src.mkdir()
    for name in ("skipped.md", "kept.md"):
        (src / name).write_text("SYNTH " + name, encoding="utf-8")
    inv = write_inventory(tmp_path, [
        row("skipped.md", "1", status="EXCLUDE"),
        row("kept.md", "2", status="MINERU_ORIGIN_PDF"),
    ])
    kinds = {e["source_path"]: e["kind"] for e in build_manifest(inv, src)["entries"]}
    assert kinds == {"skipped.md": "skip", "kept.md": "markdown"}


def test_manifest_tlf_tag_b_and_none(tmp_path):
    src = tmp_path / "src"
    _pdf(src / "b.pdf")
    _pdf(src / "n.pdf", 3)
    m = _manifest(tmp_path, src, ["b.pdf", "n.pdf"], tlf_b=["b.pdf"])
    assert {e["source_path"]: e["tlf"] for e in m["entries"]} == {"b.pdf": "B", "n.pdf": None}


# ----------------------------------------------------------------- planner defaults


def test_parse_structured_rejects_non_finite_bbox():
    assert parse_structured('[{"category": "text", "bbox": [0, 0, NaN, 5]}]') is None
    assert parse_structured('[{"category": "text", "bbox": [0, 0, Infinity, 5]}]') is None


# ----------------------------------------------------------------- runner robustness


def test_a_failing_file_records_error_and_the_run_continues(tmp_path):
    src = tmp_path / "src"
    _scan_pdf(src / "good.pdf")
    _scan_pdf(src / "bad.pdf")
    _manifest(tmp_path, src, ["good.pdf", "bad.pdf"])
    (src / "bad.pdf").write_bytes(b"corrupted after the manifest was built")
    report = _run(tmp_path, src, FakeBackend())
    by = {f["source_path"]: f for f in report["files"]}
    assert by["bad.pdf"]["error"] and not by["good.pdf"]["error"]
    assert (tmp_path / "work" / by["good.pdf"]["sha16"] / "ocr_pages.json").is_file()
    assert report["totals"]["errors"] == 1
    assert list((tmp_path / "work").glob("rescan_*.log"))


def test_report_is_written_after_every_file(tmp_path):
    src = tmp_path / "src"
    for name in ("a.pdf", "b.pdf"):
        _scan_pdf(src / name, 1 if name == "a.pdf" else 2)
    _manifest(tmp_path, src, ["a.pdf", "b.pdf"])
    seen: list[int] = []

    class Spy(FakeBackend):
        def run(self, images, prompt):
            report = tmp_path / "work" / "report.json"
            seen.append(len(json.loads(report.read_text())["files"]) if report.exists() else 0)
            return super().run(images, prompt)

    _run(tmp_path, src, Spy(), batch_size=1)
    assert max(seen) >= 1  # the first file's report existed while the second was still being OCR'd


class _Flaky(FakeBackend):
    """Fails every image until restarted ``recover_after`` times."""

    def __init__(self, recover_after):
        super().__init__()
        self.restarts = 0
        self.recover_after = recover_after

    def restart(self):
        self.restarts += 1

    def run(self, images, prompt):
        if self.restarts < self.recover_after:
            return [RawResult("", None, "worker died") for _ in images]
        return super().run(images, prompt)


def test_circuit_breaker_restarts_once_and_recovers(tmp_path):
    src = tmp_path / "src"
    _scan_pdf(src / "a.pdf", 10)
    _manifest(tmp_path, src, ["a.pdf"])
    backend = _Flaky(recover_after=1)
    report = _run(tmp_path, src, backend)
    assert backend.restarts == 1 and report["files"][0]["failed_pages"] == [] and not report["stopped"]


def test_circuit_breaker_stops_the_run_and_writes_no_raw(tmp_path):
    src = tmp_path / "src"
    _scan_pdf(src / "a.pdf", 5)
    _scan_pdf(src / "b.pdf", 5)
    _manifest(tmp_path, src, ["a.pdf", "b.pdf"])
    backend = _Flaky(recover_after=99)
    report = _run(tmp_path, src, backend)
    assert backend.restarts == 1 and "still failing" in report["stopped"]
    assert not list((tmp_path / "work").glob("*/raw/*.json"))
    assert all(f["error"] for f in report["files"])


def test_worker_errors_are_retried_on_resume_but_invalid_json_is_not(tmp_path):
    src = tmp_path / "src"
    _scan_pdf(src / "a.pdf", 2)
    entry = _manifest(tmp_path, src, ["a.pdf"])["entries"][0]

    class Mixed(FakeBackend):
        def run(self, images, prompt):
            self.calls.append((prompt, [Path(p).name for p in images]))
            out = []
            for p in images:
                name = Path(p).name
                if prompt == "markdown":
                    out.append(RawResult("probe", 1, None))
                elif name == "p0000.png":
                    out.append(RawResult("", None, "boom"))
                else:
                    out.append(RawResult("not json", 3, None))
            return out

    _run(tmp_path, src, Mixed())
    raw = tmp_path / "work" / entry["sha256"][:16] / "raw"
    assert json.loads((raw / "p0000.json").read_text())["retryable"] is True
    assert json.loads((raw / "p0001.json").read_text())["retryable"] is False
    fake = FakeBackend()
    _run(tmp_path, src, fake)
    assert [c[1] for c in fake.calls if c[0] == "document_structured"] == [["p0000.png"]]


def test_done_json_skips_finished_books_and_invalidates_on_changes(tmp_path):
    src = tmp_path / "src"
    _scan_pdf(src / "a.pdf", 2)
    entry = _manifest(tmp_path, src, ["a.pdf"])["entries"][0]
    book = tmp_path / "work" / entry["sha256"][:16]
    _run(tmp_path, src, FakeBackend())
    assert (book / "done.json").is_file()
    again = _run(tmp_path, src, FakeBackend())
    f = again["files"][0]
    assert f["skipped_done"] and f["ocr_pages_run"] == 0 and f["source_sha256"] == entry["sha256"]
    assert f["ocr_pages_sha256"] and again["totals"]["skipped_done"] == 1
    done = json.loads((book / "done.json").read_text())
    done["rules_version"] = "old"
    (book / "done.json").write_text(json.dumps(done))
    assert not _run(tmp_path, src, FakeBackend())["files"][0]["skipped_done"]
    (book / "ocr_pages.json").write_text("{}")  # tampered output
    assert not _run(tmp_path, src, FakeBackend())["files"][0]["skipped_done"]


def test_raw_made_for_another_rotation_or_split_is_redone(tmp_path):
    src = tmp_path / "src"
    _scan_pdf(src / "a.pdf", 1)
    entry = _manifest(tmp_path, src, ["a.pdf"])["entries"][0]
    book = tmp_path / "work" / entry["sha256"][:16]
    fake = FakeBackend()
    _run(tmp_path, src, fake)
    raw_path = book / "raw" / "p0000.json"
    raw = json.loads(raw_path.read_text())
    raw["rotation"] = 90
    raw_path.write_text(json.dumps(raw))
    (book / "done.json").unlink()
    before = len(fake.calls)
    _run(tmp_path, src, fake)
    assert len(fake.calls) == before + 1
    assert json.loads(raw_path.read_text())["rotation"] == 0


def test_force_import_replaces_the_cache_entry(tmp_path):
    pytest.importorskip("scripts.import_ocr_cache")
    src = tmp_path / "src"
    _scan_pdf(src / "a.pdf", 1)
    _manifest(tmp_path, src, ["a.pdf"])
    cache = tmp_path / "cache"
    first = _run(tmp_path, src, FakeBackend(), cache_root=cache)["files"][0]
    assert first["import_status"] == "imported" and first["signature"] and first["cache_dir"]
    assert first["ocr_pages_sha256"]
    forced = _run(tmp_path, src, FakeBackend(), cache_root=cache, force_import=True)["files"][0]
    assert not forced["skipped_done"] and forced["import_status"] in ("imported", "already_exists")
    assert "| import |" in (tmp_path / "work" / "report.md").read_text()


def test_fake_run_marks_the_work_dir_and_a_real_backend_refuses_it(tmp_path):
    src = tmp_path / "src"
    _scan_pdf(src / "a.pdf", 1)
    _manifest(tmp_path, src, ["a.pdf"])
    _run(tmp_path, src, FakeBackend())
    assert (tmp_path / "work" / runner.FAKE_MARKER).is_file()

    class Real(FakeBackend):  # not a FakeBackend instance check target: subclass counts as fake
        pass

    class NotFake:
        def run(self, images, prompt):
            raise AssertionError("must not be called")

    with pytest.raises(RuntimeError, match="fake-backend"):
        _run(tmp_path, src, NotFake())


def test_cross_book_batches_fill_across_files_and_assembly_runs_in_a_worker_process(tmp_path):
    pytest.importorskip("scripts.import_ocr_cache")
    src = tmp_path / "src"
    _scan_pdf(src / "a.pdf", 2)
    _scan_pdf(src / "b.pdf", 3)
    _scan_pdf(src / "c.pdf", 1)
    _manifest(tmp_path, src, ["a.pdf", "b.pdf", "c.pdf"])
    fake = FakeBackend()
    report = _run(tmp_path, src, fake, batch_size=4, assemble_workers=1, cache_root=tmp_path / "cache")
    sizes = [len(c[1]) for c in fake.calls if c[0] == "document_structured"]
    assert sizes == [4, 2]  # 6 pages over three files: one full batch spanning files, then the rest
    assert len(report["files"]) == 3 and all(f["imported"] for f in report["files"])
    assert report["totals"]["ocr_pages_run"] == 6


# ----------------------------------------------------------------- backend / cli


def test_backend_rejects_colon_in_mount_paths_and_uses_fixed_name_and_label(tmp_path):
    with pytest.raises(ValueError, match="':'"):
        VllmOvisBackend(tmp_path / "a:b", tmp_path / "model")
    backend = VllmOvisBackend(tmp_path / "work", tmp_path / "model", idle_minutes=5)
    cmd = backend.build_command()
    assert cmd[cmd.index("--name") + 1] == backend_mod.CONTAINER_NAME
    assert cmd[cmd.index("--label") + 1] == backend_mod.CONTAINER_LABEL
    assert cmd[cmd.index("--idle-minutes") + 1] == "5"


def test_backend_close_removes_the_job_dir_and_stale_containers_are_removed(tmp_path, monkeypatch):
    calls: list[list[str]] = []

    class Done:
        returncode = 0
        stdout = "abc123\ndef456\n"
        stderr = ""

    monkeypatch.setattr(backend_mod.subprocess, "run", lambda cmd, **kw: (calls.append(cmd), Done())[1])
    backend = VllmOvisBackend(tmp_path / "work", tmp_path / "model")
    backend._remove_stale()
    assert calls[0][:3] == ["podman", "ps", "-a"] and calls[1] == ["podman", "rm", "-f", "abc123", "def456"]
    backend.job_dir.mkdir(parents=True)
    backend.started = True
    backend.close()
    assert not backend.job_dir.exists()
    assert any(c[:2] == ["podman", "stop"] for c in calls)


def test_cli_refuses_fake_with_cache_root_and_warns_without_it(tmp_path, capsys):
    from ocr_serving.rescan.cli import main

    src = tmp_path / "src"
    _scan_pdf(src / "a.pdf", 1)
    _manifest(tmp_path, src, ["a.pdf"])
    base = ["run", "--manifest", str(tmp_path / "m.json"), "--work", str(tmp_path / "w"), "--source-root", str(src)]
    assert main([*base, "--fake", "--cache-root", str(tmp_path / "c")]) == 2
    assert "refused" in capsys.readouterr().err
    assert main([*base, "--fake", "--assemble-workers", "0"]) == 0
    assert "NOT imported" in capsys.readouterr().err


def test_cli_stage_dry_run_prints_a_summary(tmp_path, capsys):
    from ocr_serving.rescan.cli import main

    prod = _pdf(tmp_path / "prod" / "X.pdf", 1)
    inv = tmp_path / "inv.json"
    inv.write_text(json.dumps({"rows": [row("x.md", "x", status="LOCAL_PDF", pdf=str(prod))]}))
    assert main(["stage", "--inventory", str(inv), "--source-root", str(tmp_path / "s"), "--root", str(tmp_path), "--dry-run"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["dry_run"] and out["unique_files"] == 1 and not (tmp_path / "s").exists()


# ----------------------------------------------------------------- concurrent assembly and edge cases


class _Poison(FakeBackend):
    """Errors only on the named page images (a poison page); everything else answers."""

    def __init__(self, poison):
        super().__init__()
        self.poison = poison
        self.restarts = 0

    def restart(self):
        self.restarts += 1

    def run(self, images, prompt):
        self.calls.append((prompt, [Path(p).name for p in images]))
        return [RawResult("", None, "poison") if Path(p).name == self.poison else
                RawResult("probe" if prompt == "markdown" else BOX, 5, None) for p in images]


def test_a_poison_page_does_not_stop_the_run(tmp_path):
    src = tmp_path / "src"
    _scan_pdf(src / "a.pdf", 5)
    _scan_pdf(src / "b.pdf", 5)
    _manifest(tmp_path, src, ["a.pdf", "b.pdf"])
    backend = _Poison("p0002.png")
    report = _run(tmp_path, src, backend)
    assert backend.restarts == 0 and not report["stopped"]
    assert [len(f["failed_pages"]) for f in report["files"]] == [1, 1]
    assert all(f["failed_pages"][0]["page_index"] == 2 for f in report["files"])
    assert all(f["imported"] is False and not f["error"] for f in report["files"])
    raws = list((tmp_path / "work").glob("*/raw/p0002.json"))
    assert len(raws) == 2 and all(json.loads(r.read_text())["retryable"] for r in raws)


def test_breaker_judges_the_original_batch_and_ignores_small_result_sets():
    err = [RawResult("", None, "x")] * 3
    assert not runner._mostly_errors(err)  # under BREAKER_MIN_IMAGES
    assert runner._mostly_errors([RawResult("", None, "x")] * 9 + [RawResult("ok", 1, None)])
    assert not runner._mostly_errors([RawResult("", None, "x")] * 3, total=20)
    fake = _Flaky(recover_after=99)
    out = runner.call_backend(fake, [Path(f"p{i}.png") for i in range(3)], "document_structured", judge_errors=False)
    assert fake.restarts == 0 and all(r.error for r in out)


def test_backend_calls_are_serialised_between_threads():
    import threading
    import time

    active = []
    overlap = []

    class Slow(FakeBackend):
        def run(self, images, prompt):
            active.append(1)
            if len(active) > 1:
                overlap.append(True)
            time.sleep(0.05)
            active.pop()
            return super().run(images, prompt)

        def restart(self):
            if active:
                overlap.append("restart-during-run")

    slow = Slow()
    threads = [threading.Thread(target=runner.call_backend, args=(slow, [Path("a.png")], "markdown")) for _ in range(4)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert overlap == []


def test_code_fingerprint_invalidates_done_json(tmp_path, monkeypatch):
    src = tmp_path / "src"
    _scan_pdf(src / "a.pdf", 2)
    _manifest(tmp_path, src, ["a.pdf"])
    _run(tmp_path, src, FakeBackend())
    assert _run(tmp_path, src, FakeBackend())["files"][0]["skipped_done"]
    assert len(runner.code_fingerprint()) == 64
    monkeypatch.setattr(runner, "code_fingerprint", lambda: "0" * 64)
    assert not _run(tmp_path, src, FakeBackend())["files"][0]["skipped_done"]


def test_fake_run_refuses_a_work_dir_with_real_raw_results(tmp_path):
    src = tmp_path / "src"
    _scan_pdf(src / "a.pdf", 1)
    _manifest(tmp_path, src, ["a.pdf"])
    raw = tmp_path / "work" / "abcd" / "raw"
    raw.mkdir(parents=True)
    (raw / "p0000.json").write_text("{}")
    with pytest.raises(RuntimeError, match="real OCR results"):
        _run(tmp_path, src, FakeBackend())


def test_render_error_removes_the_book_pngs_and_the_run_continues(tmp_path, monkeypatch):
    src = tmp_path / "src"
    _scan_pdf(src / "a.pdf", 4)
    _scan_pdf(src / "b.pdf", 2)
    m = _manifest(tmp_path, src, ["a.pdf", "b.pdf"])
    bad = next(e for e in m["entries"] if e["source_path"] == "a.pdf")
    real = runner.render_item

    def flaky(doc, item, out_dir, dpi=170):
        if out_dir.parent.name == bad["sha256"][:16] and item["page_index"] == 2:
            raise RuntimeError("render boom")
        return real(doc, item, out_dir, dpi=dpi)

    monkeypatch.setattr(runner, "render_item", flaky)
    fake = FakeBackend()
    report = _run(tmp_path, src, fake, batch_size=64)
    by = {f["source_path"]: f for f in report["files"]}
    assert "render boom" in by["a.pdf"]["error"] and not by["b.pdf"]["error"]
    assert not (tmp_path / "work" / bad["sha256"][:16] / "pages").exists()
    sent = [n for c in fake.calls if c[0] == "document_structured" for n in c[1]]
    assert len(sent) == 2  # only b.pdf's pages reached the backend


def test_atexit_hook_is_registered_once(tmp_path, monkeypatch):
    registered = []
    monkeypatch.setattr(backend_mod.atexit, "register", lambda fn: registered.append(fn))

    class Proc:
        returncode, stdout, stderr = 0, "", ""

    monkeypatch.setattr(backend_mod.subprocess, "run", lambda cmd, **kw: Proc())
    backend = VllmOvisBackend(tmp_path / "work", tmp_path / "model", startup_timeout_s=5)
    for _ in range(3):
        monkeypatch.setattr(backend, "started", False)
        (backend.job_dir).mkdir(parents=True, exist_ok=True)
        (backend.job_dir / "ready").touch()
        monkeypatch.setattr(backend, "_remove_stale", lambda: None)
        monkeypatch.setattr(backend_mod.shutil, "rmtree", lambda *a, **k: None)
        backend.start()
        backend._beat_stop.set()
    assert len(registered) == 1


def test_verify_same_content_text_image_and_mismatch(tmp_path):
    a = _pdf(tmp_path / "a.pdf", 6, content="alpha beta")
    same = _pdf(tmp_path / "same.pdf", 6, content="alpha beta")
    other = _pdf(tmp_path / "other.pdf", 6, content="completely different words here")
    fewer = _pdf(tmp_path / "fewer.pdf", 5, content="alpha beta")
    assert stage.verify_same_content(a, same)
    assert not stage.verify_same_content(a, other)
    assert not stage.verify_same_content(a, fewer)
    scan1, scan2 = _scan_pdf(tmp_path / "s1.pdf", 4), _scan_pdf(tmp_path / "s2.pdf", 4)
    assert stage.verify_same_content(scan1, scan2)  # no text anywhere: first-page image decides
    with pymupdf.open() as doc:
        for _ in range(4):
            page = doc.new_page()
            pix = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 60, 60), False)
            pix.clear_with(0)
            page.insert_image(page.rect, pixmap=pix)
        doc.save(tmp_path / "dark.pdf")
    assert not stage.verify_same_content(scan1, tmp_path / "dark.pdf")
    assert not stage.verify_same_content(a, scan1)  # text on one side only


def test_find_original_flags_unverified_and_ambiguous(tmp_path):
    origin = _pdf(tmp_path / "p" / "Book_origin.pdf", 4, content="real text")
    liar = _pdf(tmp_path / "r1" / "Book.pdf", 4, content="something else entirely")
    index = stage._index_roots([tmp_path / "r1"])
    path, info = stage.find_original(origin, index, {})
    assert path is None and info == {"candidates": 1, "verified": 0, "status": "unverified"}
    good1 = _pdf(tmp_path / "r2" / "Book.pdf", 4, content="real text")
    good2 = _pdf(tmp_path / "r3" / "Book.pdf", 4, content="real text")
    two = pymupdf.open(good2)
    two.set_metadata({"title": "different bytes"})
    two.save(tmp_path / "r3" / "Book.pdf", incremental=True, encryption=pymupdf.PDF_ENCRYPT_KEEP)
    two.close()
    index = stage._index_roots([tmp_path / "r2", tmp_path / "r3"])
    path, info = stage.find_original(origin, index, {})
    assert path is None and info["status"] == "ambiguous" and info["verified"] == 2
    index = stage._index_roots([tmp_path / "r2"])
    path, info = stage.find_original(origin, index, {})
    assert path == good1 and info["status"] == "original" and liar.is_file()
