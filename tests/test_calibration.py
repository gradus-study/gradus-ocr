"""Cold-start constants, calibration file, over-cap warning. Offline."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

OCR_ROOT = Path(__file__).resolve().parents[1]

from ocr_serving import backend as backend_mod
from ocr_serving import calibration, cli, config, modal_backend, plan


def _pdf(path: Path, pages: int, tag: str) -> Path:
    import pymupdf

    doc = pymupdf.open()
    for i in range(pages):
        doc.new_page().insert_text((72, 72), f"SYNTH {tag} {i}")
    doc.save(str(path))
    doc.close()
    return path


def test_cold_fixed_is_270_and_calibration_takes_the_max():
    call = [plan.PdfItem("a.pdf", "1" * 64, 10)]
    assert config.FIXED_S_PER_CALL + config.COLD_EXTRA_S == 270.0
    base = plan.estimate([call])
    assert base.gpu_seconds == pytest.approx(270 + 10 * config.SECONDS_PER_PAGE * 2)
    assert plan.estimate([call], cold_init_s=100).gpu_seconds == pytest.approx(base.gpu_seconds)
    assert plan.estimate([call], cold_init_s=400).gpu_seconds == pytest.approx(base.gpu_seconds + 130)
    assert plan.estimate([call], cold_start=False, cold_init_s=400).gpu_seconds == pytest.approx(
        config.FIXED_S_PER_CALL + 10 * config.SECONDS_PER_PAGE * 2)


def test_calibration_record_and_recent(tmp_path):
    path = tmp_path / "cal.json"
    assert calibration.recent_cold_init(path) is None
    calibration.record(path, {"cold_start": True, "init_s": 252.5, "container_s": 263.4}, 9, 9.3)
    calibration.record(path, {"cold_start": False, "init_s": 0.0, "container_s": 90.0}, 9, 8.0)
    assert calibration.recent_cold_init(path) == pytest.approx(263.4 - 9.3)
    for _ in range(config.CALIBRATION_KEEP + 3):
        calibration.record(path, {"cold_start": True, "container_s": 100.0}, 1, 1.0)
    assert len(json.loads(path.read_text())["runs"]) == config.CALIBRATION_KEEP


def test_calibration_inside_repo_refused(tmp_path):
    with pytest.raises(ValueError):
        calibration.record(OCR_ROOT / "ocr_serving" / "cal.json", {}, 1, 1.0)


def test_plan_uses_calibration_file(tmp_path, capsys):
    pdf = _pdf(tmp_path / "a.pdf", 3, "a")
    cal = tmp_path / "cal.json"
    cal.write_text(json.dumps({"runs": [{"cold_start": True, "container_s": 600.0, "ocr_s": 0.0}]}))
    assert cli.main(["plan", str(pdf), "--calibration", str(cal)]) == 0
    with_cal = json.loads(capsys.readouterr().out)["gpu_seconds"]
    assert cli.main(["plan", str(pdf)]) == 0
    assert with_cal > json.loads(capsys.readouterr().out)["gpu_seconds"]


def test_over_cap_flag_and_calibration_written(tmp_path, monkeypatch, capsys):
    pdfs = [_pdf(tmp_path / "a.pdf", 2, "a"), _pdf(tmp_path / "b.pdf", 3, "b")]

    class Fake:
        def __init__(self, **kw):
            self.mock = backend_mod.MockBackend()

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return None

        def run_call(self, items, sources):
            result = self.mock.run_call(items, sources)
            result["timing"] = {"container_s": 2000.0, "gpu_s": 2000.0, "init_s": 1900.0, "cold_start": True}
            return result

    monkeypatch.setattr(modal_backend, "ModalBackend", Fake)
    monkeypatch.setattr(cli, "_preflight", lambda: None)
    out, cal = tmp_path / "out", tmp_path / "cal.json"
    code = cli.main(["run", *map(str, pdfs), "--go", "--max-usd", "1.0", "--max-usd-worst", "5",
                     "--out", str(out), "--calibration", str(cal)])
    assert code == 0
    (run_dir,) = list(out.iterdir())
    summary = json.loads((run_dir / "summary.json").read_text())
    assert summary["over_cap"] is True and summary["actual_gpu_s"] == 2000.0
    assert summary["estimate_usd"] < summary["actual_usd"]
    assert calibration.recent_cold_init(cal) == pytest.approx(2000.0)
    assert "exceeded" in capsys.readouterr().err
