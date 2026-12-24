"""CLI run/plan behaviour, per-call timeouts, image manifest check and container page handling.

Offline: no Modal, no network, no GPU."""

from __future__ import annotations

import json
import math
from pathlib import Path
import sys
import types

import pytest

OCR_ROOT = Path(__file__).resolve().parents[1]

from ocr_serving import backend as backend_mod
from ocr_serving import cli, config, contract, modal_backend, plan


def _make_pdf(path: Path, pages: int, tag: str = "") -> Path:
    import pymupdf

    doc = pymupdf.open()
    for i in range(pages):
        doc.new_page().insert_text((72, 72), f"SYNTH {tag} page {i + 1}")
    doc.save(str(path))
    doc.close()
    return path


@pytest.fixture
def pdfs(tmp_path: Path) -> list[Path]:
    return [_make_pdf(tmp_path / f"{n}.pdf", p, n) for n, p in (("a", 3), ("b", 1), ("c", 7))]


class FakeModalBackend:
    """Stands in for ModalBackend; behaviour per call number is scripted."""

    script: dict[int, str] = {}
    created = 0

    def __init__(self, **kwargs):
        type(self).created += 1
        self.mock = backend_mod.MockBackend()
        self.n = -1

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return None

    def run_call(self, items, sources):
        self.n += 1
        mode = type(self).script.get(self.n, "ok")
        if mode == "raise":
            raise RuntimeError("remote call failed")
        result = self.mock.run_call(items, sources)
        if mode == "bad_book":  # first book violates the contract (status count), others stay valid
            result["books"][0]["status"]["ok_pages"] += 1
        if mode == "bad_fp":
            result["dt_code_fingerprint"] = "0" * 64
        return result


@pytest.fixture
def fake_modal(monkeypatch):
    FakeModalBackend.script = {}
    FakeModalBackend.created = 0
    monkeypatch.setattr(modal_backend, "ModalBackend", FakeModalBackend)
    monkeypatch.setattr(cli, "_preflight", lambda: None)
    return FakeModalBackend


def _run(pdfs, out, *extra):
    return cli.main(["run", *map(str, pdfs), "--go", "--max-usd", "5", "--max-usd-worst", "5",
                     "--max-pages-per-call", "8", "--out", str(out), *extra])


# preflight


def test_preflight_failure_aborts_with_exit_2_before_backend(pdfs, tmp_path, monkeypatch, fake_modal):
    monkeypatch.setattr(cli, "_preflight", lambda: "boom")
    assert _run(pdfs, tmp_path / "out") == 2
    assert fake_modal.created == 0


def test_preflight_runs_mock_through_validation(monkeypatch):
    monkeypatch.setattr(contract, "validate_batch_result", lambda *a, **k: ["bad"])
    assert "bad" in (cli._preflight() or "")


# never lose paid output


def test_all_ok_exit_0_with_quarantine(pdfs, tmp_path, fake_modal):
    out = tmp_path / "out"
    assert _run(pdfs, out) == 0
    (run_dir,) = list(out.iterdir())
    assert contract.check_destination(out) and plan.check_run_id(run_dir.name)
    assert sorted(p.name for p in (run_dir / "raw").iterdir()) == ["call000.json", "call001.json"]
    assert json.loads((run_dir / "failures.json").read_text()) == []
    sha16 = [d.name for d in run_dir.iterdir() if d.is_dir() and d.name != "raw"]
    assert len(sha16) == 3
    status = json.loads((run_dir / sha16[0] / "status.json").read_text())
    assert status["name"].endswith(".pdf") and "failed_page_indexes" in status


def test_partial_failure_exit_4_keeps_good_books(pdfs, tmp_path, fake_modal):
    fake_modal.script = {0: "bad_book"}
    out = tmp_path / "out"
    assert _run(pdfs, out) == 4
    (run_dir,) = list(out.iterdir())
    failures = json.loads((run_dir / "failures.json").read_text())
    assert [f["stage"] for f in failures] == ["contract"]
    assert (run_dir / "raw" / "call000.json").is_file()  # quarantined before validation
    assert json.loads((run_dir / "summary.json").read_text())["books"] == 2


def test_failed_call_does_not_hide_the_other(pdfs, tmp_path, fake_modal):
    fake_modal.script = {0: "raise"}
    out = tmp_path / "out"
    assert _run(pdfs, out) == 4
    (run_dir,) = list(out.iterdir())
    failures = json.loads((run_dir / "failures.json").read_text())
    assert failures and all(f["stage"] == "call" for f in failures)


def test_nothing_succeeded_exit_1_but_raw_kept(pdfs, tmp_path, fake_modal):
    fake_modal.script = {0: "bad_fp", 1: "bad_fp"}
    out = tmp_path / "out"
    assert _run(pdfs, out) == 1
    (run_dir,) = list(out.iterdir())
    assert len(list((run_dir / "raw").iterdir())) == 2


def test_out_inside_repo_checked_before_backend(pdfs, fake_modal):
    with pytest.raises(SystemExit) as exc:
        _run(pdfs, OCR_ROOT / "ocr_serving")
    assert exc.value.code == 2
    assert fake_modal.created == 0


def test_second_run_does_not_overwrite_failures(pdfs, tmp_path, fake_modal):
    out = tmp_path / "out"
    _run(pdfs, out)
    _run(pdfs, out)
    assert len(list(out.iterdir())) == 2


# duplicates


def test_duplicate_pdfs_rejected(tmp_path, fake_modal):
    a = _make_pdf(tmp_path / "a.pdf", 2)
    b = tmp_path / "b.pdf"
    b.write_bytes(a.read_bytes())
    with pytest.raises(SystemExit) as exc:
        cli.main(["plan", str(a), str(b)])
    assert exc.value.code == 2
    items = plan.items_from_paths([a, b])
    with pytest.raises(ValueError):
        backend_mod.MockBackend().run_call(items, {})
    with pytest.raises(ValueError):
        backend_mod.run_guarded(items, {}, backend_mod.MockBackend(), max_pages_per_call=10, max_usd=5)


# run id


@pytest.mark.parametrize("bad", ["", "../x", "ABCDEF0123456789", "0123456789abcde", "0123456789abcdef0", "a/b" * 6])
def test_run_id_validated(bad):
    with pytest.raises(ValueError):
        plan.check_run_id(bad)
    with pytest.raises(ValueError):
        modal_backend.ModalBackend(run_id=bad)
    with pytest.raises(ValueError):
        modal_backend.cleanup_run(bad)


def test_cleanup_is_dry_run_by_default(capsys):
    assert cli.main(["cleanup", "--run-id", "0123456789abcdef"]) == 0
    assert json.loads(capsys.readouterr().out)["dry_run"] is True
    with pytest.raises(SystemExit) as exc:
        cli.main(["cleanup", "--run-id", "nope"])
    assert exc.value.code == 2


# timeouts and worst case


def test_timeout_formula_and_override():
    item = plan.PdfItem("a.pdf", "1" * 64, 60)
    est_s = plan.call_seconds([item])
    expect = min(config.TIMEOUT_S_CAP, max(config.TIMEOUT_MIN_S, math.ceil(est_s * config.TIMEOUT_MULTIPLIER)))
    assert plan.timeout_for([item]) == expect
    small = plan.PdfItem("b.pdf", "2" * 64, 1)
    assert plan.timeout_for([small], cold_start=False) >= config.TIMEOUT_MIN_S
    assert plan.timeout_for([item], override=10**6) == config.TIMEOUT_S_CAP
    assert plan.timeout_for([item], override=77) == 77
    assert plan.worst_case_usd([[item]]) == pytest.approx(expect * config.PRICE_PER_GPU_S)


def test_plan_reports_worst_case_and_go_refuses(pdfs, capsys, fake_modal, tmp_path):
    assert cli.main(["plan", *map(str, pdfs), "--max-pages-per-call", "8"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert len(report["timeouts_s"]) == report["calls"] and report["worst_case_usd"] > 0
    assert cli.main(["run", *map(str, pdfs), "--go", "--max-usd", "5", "--max-usd-worst", "0.01",
                     "--out", str(tmp_path / "o")]) == 3
    assert fake_modal.created == 0


def test_backend_applies_per_call_timeout_and_sends_no_names(monkeypatch, tmp_path):
    seen: dict = {}

    class _Fn:
        def with_options(self, **kw):
            seen["options"] = kw
            return self

        def remote(self, payload, cfg):
            seen["payload"] = payload
            return {}

    class _Batch:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return None

        def put_file(self, src, dst):
            seen.setdefault("dst", []).append(dst)

    class _Vol:
        def batch_upload(self, force=False):
            return _Batch()

        def remove_file(self, path, recursive=False):
            seen["removed"] = path

    class _Run:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return None

    fake = types.SimpleNamespace(app=types.SimpleNamespace(run=lambda: _Run()), src_vol=_Vol(), ocr_batch=_Fn())
    monkeypatch.setitem(sys.modules, "ocr_serving.modal_app", fake)
    pdf = _make_pdf(tmp_path / "secret_title.pdf", 2)
    (item,) = plan.items_from_paths([pdf])
    with modal_backend.ModalBackend(run_id="0123456789abcdef") as backend:
        backend.run_call([item], {item.sha256: pdf})
    assert seen["options"]["timeout"] == plan.timeout_for([item])
    assert all("name" not in entry for entry in seen["payload"])
    assert "secret_title" not in json.dumps(seen)
    assert seen["removed"] == "0123456789abcdef"


# pins and image manifest verification


def test_image_pins_are_exact():
    assert config.IMAGE_PIP_PINS and all("==" in p for p in config.IMAGE_PIP_PINS)


def test_image_manifest_detects_tampering(tmp_path):
    import shutil

    from ocr_serving import image_manifest

    assert image_manifest.check() == []  # the committed manifest matches the package
    copy = tmp_path / "repo"
    shutil.copytree(OCR_ROOT / "ocr_serving", copy / "ocr_serving",
                    ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copy2(OCR_ROOT / image_manifest.MANIFEST_NAME, copy / image_manifest.MANIFEST_NAME)
    assert image_manifest.check(copy) == []
    victim = copy / "ocr_serving" / "config.py"
    victim.write_text(victim.read_text(encoding="utf-8") + "\n# tampered\n", encoding="utf-8")
    (copy / "ocr_serving" / "extra.py").write_text("", encoding="utf-8")
    (copy / "ocr_serving" / "plan.py").unlink()
    problems = image_manifest.check(copy)
    assert "sha256 differs: ocr_serving/config.py" in problems
    assert "not listed: ocr_serving/extra.py" in problems
    assert "listed but absent: ocr_serving/plan.py" in problems


# container behaviour with the pipeline's FakeBackend


@pytest.fixture
def container_env(tmp_path):
    from ocr_serving.rescan.backend import FakeBackend

    pdfs_ = [_make_pdf(tmp_path / f"{n}.pdf", p, n) for n, p in (("x", 3), ("y", 2))]
    items = plan.items_from_paths(pdfs_)
    payload = [{"sha256": i.sha256, "page_count": i.page_count, "source_path": i.name} for i in items]
    return FakeBackend, payload, tmp_path, items


def _good(_prompt, _name):
    return json.dumps([{"category": "text", "content": "SYNTH", "bbox": [100, 100, 900, 200]}])


def test_container_rerun_failure_and_no_names(container_env):
    from ocr_serving import container
    from ocr_serving.rescan import runner

    FakeBackend, payload, tmp_path, items = container_env
    hooks: list = []
    backend = FakeBackend(lambda p, n: "no json at all" if n.endswith("0001.png") and not hooks else _good(p, n))
    result = container.run_pipeline(payload, {}, backend, source_root=tmp_path, work_dir=tmp_path / "w",
                                    fingerprint=runner.code_fingerprint(),
                                    sampling_hook=lambda b, r, t: hooks.append((r, t)))
    assert hooks == [(config.RERUN_REPETITION_PENALTY, config.RERUN_TEMPERATURE), (None, None)]
    assert contract.validate_batch_result(result, expected=items) == []
    assert all("name" not in b for b in result["books"])
    assert all(b["status"]["rerun_pages"] == 1 and b["status"]["failed_page_indexes"] == [] for b in result["books"])


def test_container_page_failing_after_rerun_stays_empty_and_listed(container_env):
    from ocr_serving import container
    from ocr_serving.rescan import runner

    FakeBackend, payload, tmp_path, items = container_env
    backend = FakeBackend(lambda p, n: "no json at all" if n.endswith("0001.png") else _good(p, n))
    result = container.run_pipeline(payload, {}, backend, source_root=tmp_path, work_dir=tmp_path / "w",
                                    fingerprint=runner.code_fingerprint(), sampling_hook=lambda *a: None)
    assert contract.validate_batch_result(result, expected=items) == []
    for book in result["books"]:
        status = book["status"]
        assert status["failed_page_indexes"] == [1] and status["failed_pages"] == 1
        assert book["ocr_pages"]["pages"][1]["elements"] == []


def test_container_assembly_exception_keeps_book_with_warning(container_env, monkeypatch):
    from ocr_serving import container
    from ocr_serving.rescan import runner

    FakeBackend, payload, tmp_path, items = container_env

    def _boom(*args, **kwargs):
        raise RuntimeError("assembly exploded")

    monkeypatch.setattr(runner, "assemble_file", _boom)
    result = container.run_pipeline(payload, {}, FakeBackend(_good), source_root=tmp_path, work_dir=tmp_path / "w",
                                    fingerprint=runner.code_fingerprint(), sampling_hook=lambda *a: None)
    assert result["failures"] == []
    assert contract.validate_batch_result(result, expected=items) == []
    assert all(any("assembly" in w for w in b["status"]["warnings"]) for b in result["books"])
