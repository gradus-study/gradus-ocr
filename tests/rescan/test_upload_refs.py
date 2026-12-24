"""upload_refs helper: new key preferred, legacy key read-compatible, merge on both."""

from __future__ import annotations

import logging

from ocr_serving.rescan import upload_refs


def test_prefers_new_key_and_falls_back_to_legacy():
    a = {"kb": "A", "file_id": "1", "filename": "x.pdf"}
    assert upload_refs.read({"upload_refs": [a]}) == [a]
    assert upload_refs.read({"owui_refs": [a]}) == [a]
    assert upload_refs.read({}) == [] and upload_refs.read(None) == []
    assert upload_refs.read({"upload_refs": [], "owui_refs": []}) == []


def test_both_keys_merge_dedupe_and_warn_once(caplog):
    a = {"kb": "A", "file_id": "1", "filename": "x.pdf"}
    b = {"kb": "B", "file_id": "2", "filename": "y.pdf"}
    n1, n2 = {"kb": "A", "file_id": None, "filename": "z.pdf"}, {"kb": "A", "file_id": None, "filename": "z.pdf"}
    with caplog.at_level(logging.WARNING):
        out = upload_refs.read({"upload_refs": [a, n1], "owui_refs": [dict(a), b, n2]})
    assert out == [a, n1, b, n2]  # refs without file_id never collapsed
    assert len([r for r in caplog.records if r.levelno == logging.WARNING]) == 1


def test_read_returns_copies():
    rec = {"upload_refs": [{"file_id": "1"}]}
    upload_refs.read(rec)[0]["file_id"] = "changed"
    assert rec["upload_refs"][0]["file_id"] == "1"
