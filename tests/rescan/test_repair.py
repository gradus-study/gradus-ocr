"""Salvage / repair / assemble-only tests (MIT-licensed; synthetic data only; FakeBackend)."""

from __future__ import annotations

import json

import pymupdf

from ocr_serving.rescan import cli, reassemble, repair, runner
from ocr_serving.rescan.backend import FakeBackend
from ocr_serving.rescan.runner import parse_structured

from .test_runner import _go, _scan, _setup


def _el(content, bbox=(10, 10, 200, 40), category="text"):
    return {"bbox": list(bbox), "category": category, "content": content}


def _dump(items):
    return json.dumps(items, indent=4, ensure_ascii=False)


def test_invalid_backslash_escapes_are_repaired():
    text = _dump([_el("x"), _el("PLACEHOLDER")]).replace("PLACEHOLDER", r"$$\alpha + \frac{1}{2} \theta \\ \beta$$")
    assert parse_structured(text) is None
    res = repair.salvage_text(text)
    assert res and not res.truncated and res.dropped == 0 and not res.lossy
    items = parse_structured(res.text)
    # valid escapes (\f \t \b) are not reinterpreted here; the assembly-path mathfix restores them
    from ocr_serving.rescan.mathfix import restore_math_escapes

    restored, n = restore_math_escapes(items[1]["content"])
    assert restored == "$$\\alpha + \\frac{1}{2} \\theta \\ \\beta$$" and n == 3
    assert repair.classify(text) == "invalid_escape"
    assert "Invalid \\escape" in res.original_error


def test_control_characters_and_missing_comma_and_ascii_behaviour_unchanged():
    text = _dump([_el("a"), _el("b")]).replace('"b"', '"b\nline2"')
    assert repair.classify(text) == "control_char"
    assert parse_structured(repair.salvage_text(text).text)[1]["content"] == "b\nline2"
    nocomma = _dump([_el("a"), _el("b")]).replace("},", "}")
    assert parse_structured(nocomma) is None
    assert [e["content"] for e in parse_structured(repair.salvage_text(nocomma).text)] == ["a", "b"]
    assert repair.fix_escapes(r"a\nb \\ \" é \/") == r"a\nb \\ \" é \/"  # valid escapes untouched


def test_unescaped_quote_and_unquoted_content_are_rebuilt():
    good = _dump([_el("first"), _el("MID"), _el("last")])
    quoted = good.replace('"MID"', '"path: `/a/b"`"')
    assert parse_structured(quoted) is None
    res = repair.salvage_text(quoted)
    assert [e["content"] for e in parse_structured(res.text)] == ["first", 'path: `/a/b"`', "last"]
    assert res.dropped == 0
    unquoted = good.replace('"MID"', "***bold text*** it's")
    res = repair.salvage_text(unquoted)
    assert [e["content"] for e in parse_structured(res.text)] == ["first", "***bold text*** it's", "last"]


def test_unparseable_and_invalid_elements_are_dropped():
    good = _dump([_el("a"), _el("b"), _el("c")])
    bad = good.replace('"bbox": [\n            10,\n            10,\n            200,\n            40\n        ],\n        "category": "text",\n        "content": "b"',
                       '"figure_title"')
    assert bad != good and parse_structured(bad) is None
    res = repair.salvage_text(bad)
    assert [e["content"] for e in parse_structured(res.text)] == ["a", "c"] and res.dropped == 1 and res.lossy


def test_truncated_cut_and_repetition_collapse():
    items = [_el("keep one"), _el("keep two")] + [_el("loop loop")] * 40
    full = _dump(items)
    cut = full[: len(full) - 25]  # inside the last element
    assert parse_structured(cut) is None and repair.classify(cut) == "truncated"
    res = repair.salvage_text(cut)
    assert res.truncated and res.lossy and res.dropped == 1 and res.collapsed == 38
    assert [e["content"] for e in parse_structured(res.text)] == ["keep one", "keep two", "loop loop"]
    assert "truncate" in res.method and "collapse_repeats" in res.method
    short_run = _dump([_el("x")] * 3 + [_el("y")])
    assert [e["content"] for e in parse_structured(repair.salvage_text(short_run[:-20]).text)] == ["x", "x", "x"]


def test_nothing_recoverable_returns_none():
    assert repair.salvage_text("[\n    {\n" + "!" * 500) is None
    assert repair.salvage_text("plain prose, no array") is None
    assert repair.salvage_text("") is None


def _failed_raw(text, *, tokens=100, split="none", halves=("full",)):
    return {"page_index": 0, "rotation": 0, "split": split, "status": "failed", "reason": "full: invalid_json",
            "retryable": False,
            "halves": {h: {"text": text, "tokens": tokens, "error": None, "valid": False, "attempts": 2}
                       for h in halves}}


def test_repair_raw_salvaged_keeps_original_and_records():
    text = _dump([_el("a")]).replace('"a"', r'"\alpha"')
    raw = _failed_raw(text)
    new, info = repair.repair_raw(raw)
    assert raw["status"] == "failed"  # input untouched
    assert new["status"] == "ok" and new["retryable"] is False and new["reason"] == ""
    half = new["halves"]["full"]
    assert half["text_original"] == text and half["valid"] is True and parse_structured(half["text"])
    rec = new["repair"]
    assert rec["method"] and rec["elements_dropped"] == 0 and rec["truncated"] is False and "original_error" in rec
    assert info["salvaged"] and info["classes"] == ["invalid_escape"]


def test_repair_raw_unsalvageable_becomes_retryable_and_api_errors_untouched():
    new, info = repair.repair_raw(_failed_raw("[\n    {\n" + "!" * 300, tokens=16384))
    assert new["status"] == "failed" and new["retryable"] is True and new["repair"]["truncated"] is True
    assert not info["salvaged"]
    err = _failed_raw("")
    err["halves"]["full"]["error"] = "boom"
    assert repair.repair_raw(err)[0] is None
    ok = dict(_failed_raw("[]"), status="ok")
    assert repair.repair_raw(ok)[0] is None


def test_repair_raw_split_page_needs_both_halves():
    raw = _failed_raw(_dump([_el("a")]).replace('"a"', r'"\x"'), split="vertical", halves=("left", "right"))
    raw["halves"]["right"]["text"] = "[\n    {\n" + "!" * 50
    new, _ = repair.repair_raw(raw)
    assert new["status"] == "failed" and new["retryable"] is True
    raw["halves"]["right"]["text"] = _dump([_el("r")])
    raw["halves"]["right"]["valid"] = True
    new, _ = repair.repair_raw(raw)
    assert new["status"] == "ok" and new["halves"]["right"]["text"] == raw["halves"]["right"]["text"]


def _book(tmp_path, texts):
    """A 3-page scanned book whose raw pages are written by a FakeBackend run."""
    src, entry = _setup(tmp_path, [_scan] * 3)
    answers = iter(texts)
    _go(tmp_path, src, FakeBackend(respond=lambda prompt, name: next(answers)))
    return src, entry


def test_repair_work_dry_run_then_real_then_assemble(tmp_path):
    good = _dump([_el("ok")])
    bad_escape = good.replace('"ok"', r'"\gamma"')
    trunc = _dump([_el("t1")] + [_el("rep")] * 20)[:-15]
    # each bad page is tried twice by the runner (retry once), so feed the same text twice
    src, entry = _book(tmp_path, [good, bad_escape, trunc, bad_escape, trunc])
    work = tmp_path / "work"
    book = work / entry["sha256"][:16]
    states = {i: json.loads((book / "raw" / f"p{i:04d}.json").read_text())["status"] for i in range(3)}
    assert sorted(states.values()) == ["failed", "failed", "ok"]
    before = {p.name: p.read_text() for p in (book / "raw").glob("p*.json")}
    dry = repair.repair_work(work, dry_run=True)
    assert dry["totals"]["salvaged"] == 2 and dry["by_class"] == {"invalid_escape": 1, "truncated": 1}
    assert dry["totals"]["salvaged_truncated"] == 1
    assert before == {p.name: p.read_text() for p in (book / "raw").glob("p*.json")}  # nothing written
    real = repair.repair_work(work)
    assert real["totals"]["salvaged"] == 2
    raws = [json.loads(p.read_text()) for p in sorted((book / "raw").glob("p*.json"))]
    assert [r["status"] for r in raws] == ["ok"] * 3
    assert sum(1 for r in raws if r.get("repair", {}).get("truncated")) == 1
    assert repair.repair_work(work)["totals"].get("salvaged", 0) == 0  # idempotent


def test_run_retry_repaired_and_failed_reocr_keeps_salvage(tmp_path):
    good = _dump([_el("ok")])
    trunc = _dump([_el("t1")] + [_el("rep")] * 20)[:-15]
    src, entry = _book(tmp_path, [good, trunc, good, trunc, good])
    work = tmp_path / "work"
    repair.repair_work(work)
    book = work / entry["sha256"][:16]
    flagged = [p for p in (book / "raw").glob("p*.json") if json.loads(p.read_text()).get("repair", {}).get("lossy")]
    assert len(flagged) == 1
    # without the flag a re-run does not touch the salvaged page
    fake = FakeBackend(respond=lambda prompt, name: good)
    _go(tmp_path, src, fake)
    assert fake.calls == []
    # re-OCR fails again: the salvaged page is kept
    still_bad = FakeBackend(respond=lambda prompt, name: trunc)
    _go(tmp_path, src, still_bad, retry_repaired=True)
    assert len(still_bad.calls) == 2 and json.loads(flagged[0].read_text())["status"] == "ok"
    assert "repair" in json.loads(flagged[0].read_text())
    # re-OCR succeeds: fresh result replaces it, no repair flag
    _go(tmp_path, src, fake, retry_repaired=True)
    assert "repair" not in json.loads(flagged[0].read_text())
    assert fake.calls


def test_assemble_only_never_ocrs_and_reports_missing(tmp_path):
    good = _dump([_el("ok")])
    src, entry = _book(tmp_path, [good, good, good])
    work = tmp_path / "work"
    book = work / entry["sha256"][:16]
    manifest = tmp_path / "m.json"
    kw = dict(source_root=src)
    first = reassemble.assemble_only(manifest, work, **kw)
    assert first["up_to_date"] == [entry["sha256"][:16]] and not first["assembled"]
    (book / "done.json").unlink()
    again = reassemble.assemble_only(manifest, work, **kw)
    assert again["assembled"] == [entry["sha256"][:16]] and (book / "done.json").is_file()
    # stale: a raw page changes status
    raw_path = book / "raw" / "p0001.json"
    raw = json.loads(raw_path.read_text())
    raw.update(status="failed", reason="full: invalid_json")
    raw_path.write_text(json.dumps(raw))
    assert reassemble.assemble_only(manifest, work, **kw)["assembled"] == [entry["sha256"][:16]]
    # missing raw page: reported, not assembled, and no backend exists to call
    (book / "done.json").unlink()
    raw_path.unlink()
    res = reassemble.assemble_only(manifest, work, **kw)
    assert res["missing_raw"] == {entry["sha256"][:16]: [1]} and not res["assembled"]
    assert not (book / "done.json").exists()
    assert cli.main(["assemble-only", "--manifest", str(manifest), "--work", str(work),
                     "--source-root", str(src)]) == 2  # only missing raw pages: exit 2


def test_assemble_only_accepts_retryable_raw_pages(tmp_path):
    good = _dump([_el("ok")])
    src, entry = _book(tmp_path, [good, good, good])
    work = tmp_path / "work"
    book = work / entry["sha256"][:16]
    raw_path = book / "raw" / "p0000.json"
    raw = json.loads(raw_path.read_text())
    raw.update(status="failed", reason="full: invalid_json", retryable=True)
    raw_path.write_text(json.dumps(raw))
    (book / "done.json").unlink()
    res = reassemble.assemble_only(tmp_path / "m.json", work, source_root=src)
    assert res["assembled"] == [entry["sha256"][:16]]
    assert reassemble.assemble_only(tmp_path / "m.json", work, source_root=src)["up_to_date"]


def test_cli_repair_dry_run(tmp_path, capsys):
    (tmp_path / "w").mkdir()
    assert cli.main(["repair", "--work", str(tmp_path / "w"), "--dry-run"]) == 0
    assert json.loads(capsys.readouterr().out)["dry_run"] is True
    assert cli.build_parser().parse_args(
        ["run", "--manifest", "m", "--work", "w", "--source-root", "s", "--retry-repaired"]).retry_repaired


def test_review_truncated_tail_is_never_rebuilt():
    head = _dump([_el("keep")])[:-2]  # '[ {..keep..}' without the closing bracket
    cut = head + ',\n    {"category": "Formula", "content": "$\\frac{a}{b}'
    res = repair.salvage_text(cut)
    assert res.truncated and [e["content"] for e in parse_structured(res.text)] == ["keep"]
    assert res.dropped == 1


def test_review_fix_escapes_outside_math_only_invalid_escapes():
    assert repair.fix_escapes(r"a\tb\tName line1\nnot only") == r"a\tb\tName line1\nnot only"
    assert repair.fix_escapes(r"\alpha \( \u12 \\ \" ") == r"\\alpha \\( \\u12 \\ \" "
    bad = _dump([_el("a\tb"), _el("x")]).replace('"x"', r'"\alpha"')
    res = repair.salvage_text(bad)
    assert [e["content"] for e in parse_structured(res.text)] == ["a\tb", "\\alpha"]


def test_review_collapse_only_trailing_loop():
    mid = [_el("______")] * 6 + [_el("tail one"), _el("tail two")]
    full = _dump(mid + [_el("loop")] * 12)
    res = repair.salvage_text(full[:-20])
    contents = [e["content"] for e in parse_structured(res.text)]
    assert contents == ["______"] * 6 + ["tail one", "tail two", "loop"] and res.collapsed == 10
    only_mid = repair.salvage_text(_dump([_el("______")] * 6 + [_el("end"), _el("zz")])[:-15])
    assert [e["content"] for e in parse_structured(only_mid.text)] == ["______"] * 6 + ["end"]


def test_review_raw_fingerprint_hashes_text(tmp_path):
    good = _dump([_el("one")])
    src, entry = _book(tmp_path, [good, good, good])
    book = tmp_path / "work" / entry["sha256"][:16]
    before = runner._raw_fingerprint(book)
    path = book / "raw" / "p0000.json"
    raw = json.loads(path.read_text())
    raw["halves"]["full"]["text"] = _dump([_el("two")])  # ok -> ok with other text
    path.write_text(json.dumps(raw))
    assert runner._raw_fingerprint(book) != before
    res = reassemble.assemble_only(tmp_path / "m.json", tmp_path / "work", source_root=src)
    assert res["assembled"] == [entry["sha256"][:16]]  # done.json is stale now


def test_review_retry_cap_text_salvaged_and_sampling(tmp_path):
    good = _dump([_el("ok")])
    trunc = _dump([_el("t1")] + [_el("rep")] * 20)[:-15]
    src, entry = _book(tmp_path, [good, trunc, good, trunc, good])
    work = tmp_path / "work"
    repair.repair_work(work)
    flagged = [p for p in (work / entry["sha256"][:16] / "raw").glob("p*.json")
               if json.loads(p.read_text()).get("repair", {}).get("lossy")][0]
    salvaged_text = json.loads(flagged.read_text())["halves"]["full"]["text"]
    bad = FakeBackend(respond=lambda prompt, name: trunc)
    bad.repetition_penalty = 1.05
    for expected in (1, 2):
        _go(tmp_path, src, bad, retry_repaired=True)
        assert json.loads(flagged.read_text())["retries"] == expected
    calls = len(bad.calls)
    _go(tmp_path, src, bad, retry_repaired=True)  # cap reached: no more GPU on this page
    assert len(bad.calls) == calls
    _go(tmp_path, src, bad, retry_repaired=True, ignore_retry_cap=True)
    assert json.loads(flagged.read_text())["retries"] == 3
    fake = FakeBackend(respond=lambda prompt, name: good)
    fake.temperature, fake.seed = 0.1, 3
    _go(tmp_path, src, fake, retry_repaired=True, ignore_retry_cap=True)
    new = json.loads(flagged.read_text())
    assert "repair" not in new and new["halves"]["full"]["text_salvaged"] == salvaged_text
    assert new["sampling"] == {"temperature": 0.1, "seed": 3} and new["retries"] == 4
    report = json.loads((work / "report.json").read_text())
    assert report["sampling"] == {"temperature": 0.1, "seed": 3}
    # default sampling leaves no marker
    other = json.loads((flagged.parent / "p0000.json").read_text()) if flagged.name != "p0000.json" else None
    assert other is None or "sampling" not in other and "retries" not in other


def test_review_unique_tmp_and_repair_skips_changed_page(tmp_path, monkeypatch):
    seen = []
    real_replace = runner.os.replace
    monkeypatch.setattr(runner.os, "replace", lambda a, b: (seen.append(str(a)), real_replace(a, b))[1])
    runner._write_json(tmp_path / "x.json", {"a": 1})
    runner._write_json(tmp_path / "x.json", {"a": 2})
    assert len(set(seen)) == 2 and all(n.endswith(".tmp") for n in seen)
    work = tmp_path / "w"
    raw_dir = work / "abcd" / "raw"
    raw_dir.mkdir(parents=True)
    page = raw_dir / "p0000.json"
    page.write_text(json.dumps(_failed_raw(_dump([_el("a")]).replace('"a"', r'"\x"'))))
    real_read = type(page).read_bytes
    calls = {"n": 0}

    def racing_read(self):
        data = real_read(self)
        calls["n"] += 1
        if calls["n"] == 1 and self.name == "p0000.json":  # a writer replaces the page after our first read
            self.write_text(json.dumps(dict(_failed_raw("x"), status="ok", halves={})))
        return data

    monkeypatch.setattr(type(page), "read_bytes", racing_read)
    out = repair.repair_work(work)
    assert out["totals"]["skipped_changed"] == 1 and json.loads(page.read_text())["status"] == "ok"
    assert "repair" not in json.loads(page.read_text())


def test_review_assemble_only_keeps_probe_seconds(tmp_path):
    good = _dump([_el("ok")])
    src, entry = _book(tmp_path, [good, good, good])
    book = tmp_path / "work" / entry["sha256"][:16]
    done = json.loads((book / "done.json").read_text())
    done["report"]["probe_seconds"] = 7.5
    done["code_sha256"] = "stale"
    (book / "done.json").write_text(json.dumps(done))
    reassemble.assemble_only(tmp_path / "m.json", tmp_path / "work", source_root=src)
    assert json.loads((book / "done.json").read_text())["report"]["probe_seconds"] == 7.5
