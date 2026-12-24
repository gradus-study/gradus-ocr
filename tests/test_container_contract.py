"""Container element rules, per-page failure handling and the isolated container pipeline (synthetic data only).

Offline: no Modal, no network, no GPU. The ``-I`` subprocess tests put only this repository on ``sys.path`` (no
DeepTutor) and block ``scripts``."""

from __future__ import annotations

import copy
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

OCR_ROOT = Path(__file__).resolve().parents[1]

from ocr_serving import config, contract

SHIM = OCR_ROOT / "ocr_serving" / "dtshim" / "deeptutor" / "services" / "rag" / "tm_blocks"


def _doc(elements, index=0):
    page = {"page_index": index, "source": "ocr", "engine": "ovisocr3", "bbox_space": "norm1000",
            "elements": elements, "vendor_raw": f"raw/vendor/p{index:04d}.ovisocr3.json"}
    return {"schema": "ocr_pages", "version": 2, "engine": "ovisocr", "engine_version": "x", "pages": [page]}


def _codes(problems):
    return sorted({p.split(" ", 1)[0] for p in problems})


# ---------------------------------------------------------------- container element rules = ConsistencyGate


@pytest.mark.parametrize("element,code", [
    ({"category": "text", "content": "   ", "bbox": [1, 1, 9, 9]}, "empty_content"),
    ({"category": "text", "bbox": [1, 1, 9, 9]}, "empty_content"),
    ({"category": "display_formula", "content": "$$ $$", "bbox": [1, 1, 9, 9]}, "formula_empty"),
    ({"category": 7, "content": "x"}, "category"),
    ({"category": "bogus", "content": "x"}, "category"),
    ({"category": "text", "content": "x", "block_label": "t"}, "vendor_leak"),
    ({"category": "text", "content": "x", "bbox": [0, 0, 1200, 10]}, "bbox_range"),
    ({"category": "text", "content": "x", "bbox": [0, 0, 10]}, "bbox_shape"),
])
def test_page_rules_reject_with_the_gate_codes(element, code):
    assert _codes(contract.ocr_pages_problems(_doc([element]), page_count=1)) == [code]


def test_visual_element_may_be_empty_and_good_formula_passes():
    doc = _doc([{"category": "image", "content": "", "bbox": [1, 1, 9, 9]},
                {"category": "display_formula", "content": "$$x^2 + 1$$", "bbox": [1, 10, 9, 19]}])
    assert contract.ocr_pages_problems(doc, page_count=1) == []


def test_latex_norm_unstable_is_reported(monkeypatch):
    class Unstable:
        def normalize(self, text, rules=None):
            return text + "x", {}

    monkeypatch.setattr(contract, "_NORMALIZER", Unstable())
    doc = _doc([{"category": "display_formula", "content": "$$a$$", "bbox": [1, 1, 9, 9]}])
    assert _codes(contract.ocr_pages_problems(doc, page_count=1)) == ["latex_norm_unstable"]


def test_codes_match_deeptutor_consistency_gate():
    """Oracle: DeepTutor's gate (test time only) reports the same error codes for the same elements."""
    gate_mod = pytest.importorskip("deeptutor.services.rag.tm_blocks.consistency")
    gate = gate_mod.ConsistencyGate(strict=True)
    cases = [
        {"category": "text", "content": " ", "bbox": [1, 1, 9, 9]},
        {"category": "display_formula", "content": "\\[ \\]", "bbox": [1, 1, 9, 9]},
        {"category": "bogus", "content": "x", "bbox": [1, 1, 9, 9]},
        {"category": "text", "content": "x", "type": "t", "bbox": [1, 1, 9, 9]},
        {"category": "text", "content": "x", "bbox": [5, 5, 1, 1]},
        {"category": "chart", "content": "", "bbox": [1, 1, 9, 9]},
        {"category": "display_formula", "content": "$$\\frac{a}{b}$$", "bbox": [1, 1, 9, 9]},
    ]
    for element in cases:
        doc = _doc([element])
        ours = _codes(contract.ocr_pages_problems(doc, page_count=1))
        theirs = sorted({i.code for i in gate.check(doc, page_count=1).issues if i.severity == "error"})
        assert ours == theirs, element


# ---------------------------------------------------------------- container: a failing page is emptied, not the book


def _make_pdf(path: Path, pages: int, tag: str) -> Path:
    import pymupdf

    doc = pymupdf.open()
    for i in range(pages):
        doc.new_page().insert_text((72, 72), f"SYNTH {tag} page {i + 1}")
    doc.save(str(path))
    return path


def test_container_empties_only_the_failing_page(tmp_path):
    from ocr_serving import container, plan
    from ocr_serving.rescan import runner
    from ocr_serving.rescan.backend import FakeBackend

    pdfs = [_make_pdf(tmp_path / "x.pdf", 3, "x")]
    items = plan.items_from_paths(pdfs)
    payload = [{"sha256": i.sha256, "page_count": i.page_count, "source_path": i.name} for i in items]
    good = json.dumps([{"category": "text", "content": "SYNTH", "bbox": [100, 100, 900, 200]}])
    blank = json.dumps([{"category": "text", "content": "  ", "bbox": [100, 100, 900, 200]}])
    backend = FakeBackend(lambda p, n: blank if n.endswith("0001.png") else good)
    result = container.run_pipeline(payload, {}, backend, source_root=tmp_path, work_dir=tmp_path / "w",
                                    fingerprint=runner.code_fingerprint(), sampling_hook=lambda *a: None)
    assert result["failures"] == []
    (book,) = result["books"]
    assert book["status"]["failed_page_indexes"] == [1]
    assert book["ocr_pages"]["pages"][1]["elements"] == []
    assert [len(p["elements"]) for p in book["ocr_pages"]["pages"]] == [1, 0, 1]
    assert any("empty_content" in w for w in book["status"]["warnings"])
    assert contract.validate_batch_result(result, expected=items) == []


def test_verify_pin_checks_the_engine_version_constant(monkeypatch):
    from ocr_serving import container
    from ocr_serving.rescan import runner

    assert runner._engine_version().endswith(f"{config.MODEL_ID}@{config.MODEL_REVISION}")
    assert container.verify_pin() == config.DT_CODE_FINGERPRINT == runner.code_fingerprint()
    monkeypatch.setattr(config, "MODEL_REVISION", "0" * 40)
    monkeypatch.setitem(config.OVIS_OCR_CONFIG, "model_revision", "0" * 40)
    with pytest.raises(RuntimeError):
        container.verify_pin()


# ---------------------------------------------------------------- the container pipeline without DeepTutor (-I)

ISOLATED = r'''
import json, sys
from pathlib import Path
image, work = sys.argv[1], Path(sys.argv[2])
sys.path.insert(0, image)
class Block:
    def find_spec(self, name, path=None, target=None):
        if name.split(".")[0] == "scripts":
            raise ImportError("blocked: " + name)
        return None
sys.meta_path.insert(0, Block())
import pymupdf
from ocr_serving import container, contract, plan
from ocr_serving.rescan.backend import FakeBackend
pdfs = []
for name, pages in (("x", 3), ("y", 2)):
    doc = pymupdf.open()
    for i in range(pages):
        doc.new_page().insert_text((72, 72), f"SYNTH {name} page {i + 1}")
    doc.save(str(work / f"{name}.pdf"))
    pdfs.append(work / f"{name}.pdf")
items = plan.items_from_paths(pdfs)
payload = [{"sha256": i.sha256, "page_count": i.page_count, "source_path": i.name} for i in items]
good = json.dumps([{"category": "text", "content": "SYNTH", "bbox": [100, 100, 900, 200]}])
fingerprint = container.verify_pin()
result = container.run_pipeline(payload, {}, FakeBackend(lambda p, n: good), source_root=work,
                                work_dir=work / "w", fingerprint=fingerprint, sampling_hook=lambda *a: None)
done = sorted((work / "w" / "books").rglob("done.json"))
print(json.dumps({
    "fingerprint": fingerprint, "failures": result["failures"], "books": len(result["books"]),
    "contract": contract.validate_batch_result(result, expected=items),
    "validate_from": sys.modules["deeptutor.services.rag.tm_blocks.ocr_adapters"].__file__,
    "done_code_sha": sorted({json.loads(d.read_text())["code_sha256"] for d in done}),
    "scripts_loaded": sorted(m for m in sys.modules if m.split(".")[0] == "scripts"),
}))
'''


def _isolated(code: str, *args: str, cwd: Path) -> subprocess.CompletedProcess:
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "PYTHONHOME")}
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    return subprocess.run([sys.executable, "-I", "-B", "-c", code, *args], cwd=cwd, env=env,
                          capture_output=True, text=True, timeout=600)


def test_container_pipeline_runs_with_only_ocr_serving_on_the_path(tmp_path):
    work = tmp_path / "work"
    work.mkdir()
    done = _isolated(ISOLATED, str(OCR_ROOT), str(work), cwd=tmp_path)
    assert done.returncode == 0, done.stderr[-1500:]
    out = json.loads(done.stdout.strip().splitlines()[-1])
    assert out["fingerprint"] == config.DT_CODE_FINGERPRINT
    assert out["failures"] == [] and out["books"] == 2 and out["contract"] == []
    assert Path(out["validate_from"]) == SHIM / "ocr_adapters.py"
    assert out["done_code_sha"] == [config.DT_CODE_FINGERPRINT]
    assert out["scripts_loaded"] == []


def test_rescan_local_installs_the_shim_and_delegates(tmp_path):
    code = (
        "import sys\n"
        f"sys.path.insert(0, {str(OCR_ROOT)!r})\n"
        "from ocr_serving import rescan_local\n"
        "try:\n"
        "    rescan_local.main(['--help'])\n"
        "except SystemExit as exc:\n"
        "    assert exc.code == 0\n"
        "from deeptutor.services.rag.tm_blocks.ocr_adapters import validate_ocr_pages\n"
        "print(validate_ocr_pages.__module__, sys.modules['deeptutor'].__file__)\n"
    )
    done = _isolated(code, cwd=tmp_path)
    assert done.returncode == 0, done.stderr[-1500:]
    assert "stage" in done.stdout and "run" in done.stdout
    assert str(OCR_ROOT / "ocr_serving" / "dtshim") in done.stdout


def test_copy_of_result_is_not_mutated_by_contract():
    doc = _doc([{"category": "text", "content": " ", "bbox": [1, 1, 9, 9]}])
    before = copy.deepcopy(doc)
    contract.ocr_pages_problems(doc, page_count=1)
    assert doc == before
