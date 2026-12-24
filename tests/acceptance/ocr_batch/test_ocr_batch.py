"""Acceptance tests for ocr_batch planning, the cost guard and the output contract. Offline: no Modal, GPU or network."""

from __future__ import annotations

import ast
import copy
import hashlib
import importlib
import json
import socket
import sys
from pathlib import Path

import pytest

OCR_ROOT = Path(__file__).resolve().parents[3]  # repository root
PKG = OCR_ROOT / "ocr_serving"


def _impl(name: str):
    try:
        return importlib.import_module(name)
    except ImportError as exc:
        pytest.fail(f"cannot import {name}: {exc}")


def _module_tree(filename: str) -> ast.Module:
    path = PKG / filename
    if not path.is_file():
        pytest.fail(f"missing module ocr_serving/{filename}")
    return ast.parse(path.read_text(encoding="utf-8"), filename=str(path))


def _package_trees():
    if not PKG.is_dir():
        pytest.fail("ocr_serving package directory is missing")
    for path in sorted(PKG.glob("*.py")):
        yield path, ast.parse(path.read_text(encoding="utf-8"), filename=str(path))


def _find_function(tree: ast.AST, name: str):
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == name:
            return node
    pytest.fail(f"function {name} not found")


def _make_pdf(path: Path, pages: int) -> Path:
    import pymupdf

    doc = pymupdf.open()
    for i in range(pages):
        page = doc.new_page()
        page.insert_text((72, 72), f"SYNTH page {i + 1}")
    doc.save(str(path))
    doc.close()
    return path


# (file name, page count): a=3, b=1, c=7, d=2, e=5 pages; 18 pages in total
SPECS = [("a.pdf", 3), ("b.pdf", 1), ("c.pdf", 7), ("d.pdf", 2), ("e.pdf", 5)]


@pytest.fixture
def pdfs(tmp_path: Path) -> list[Path]:
    return [_make_pdf(tmp_path / name, pages) for name, pages in SPECS]


def _items_and_sources(plan, paths):
    items = plan.items_from_paths(paths)
    sources = {item.sha256: path for item, path in zip(items, paths)}
    return items, sources


# --------------------------------------------------------------------------- cost guards and modal surface


def test_gpu_is_l40s_only():
    cfg = _impl("ocr_serving.config")
    assert cfg.GPU_TYPE == "L40S"
    forbidden = {"L4", "A10", "A10G", "A100", "H100", "T4"}
    gpu_literals = 0
    for path, tree in _package_trees():
        for node in ast.walk(tree):
            if isinstance(node, ast.keyword) and node.arg == "gpu":
                gpu_literals += 1
                assert isinstance(node.value, ast.Constant) and node.value.value == "L40S", (
                    f"{path.name}: gpu must be the literal 'L40S'")
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                assert node.value not in forbidden, f"{path.name}: forbidden GPU literal {node.value!r}"
    assert gpu_literals >= 1, "no gpu= keyword found in the package"


def test_explicit_timeout_on_batch_function():
    cfg = _impl("ocr_serving.config")
    assert 0 < cfg.TIMEOUT_S_DEFAULT <= cfg.TIMEOUT_S_CAP <= 3000
    fn = _find_function(_module_tree("modal_app.py"), "ocr_batch")
    keywords = {k.arg: k.value for d in fn.decorator_list if isinstance(d, ast.Call) for k in d.keywords}
    assert "timeout" in keywords, "ocr_batch decorator must set timeout="
    assert isinstance(keywords["timeout"], ast.Constant) and 0 < keywords["timeout"].value <= 3000
    assert "gpu" in keywords and isinstance(keywords["gpu"], ast.Constant) and keywords["gpu"].value == "L40S"


def test_batch_bounds_have_conservative_defaults():
    cfg = _impl("ocr_serving.config")
    assert 1 <= cfg.MAX_PAGES_PER_CALL_DEFAULT <= cfg.MAX_PAGES_PER_CALL_CAP <= 200
    assert 1 <= cfg.MAX_CONTAINERS_DEFAULT <= cfg.MAX_CONTAINERS_CAP <= 8
    assert cfg.MAX_PAGES_PER_CALL_DEFAULT <= 60
    assert cfg.MAX_CONTAINERS_DEFAULT <= 2
    assert cfg.MAX_USD_DEFAULT == 0.50


def test_plan_runs_without_modal_or_network(pdfs, capsys, monkeypatch):
    cli = _impl("ocr_serving.cli")

    class _NoSocket:
        def __init__(self, *args, **kwargs):
            raise AssertionError("network touched during plan")

    monkeypatch.setattr(socket, "socket", _NoSocket)
    sys.modules.pop("modal", None)
    code = cli.main(["plan", *map(str, pdfs), "--max-pages-per-call", "10"])
    report = json.loads(capsys.readouterr().out)
    assert code == 0
    for key in ("gpu", "calls", "pages", "gpu_seconds", "usd", "cold_start"):
        assert key in report, key
    assert report["gpu"] == "L40S"
    assert report["pages"] == 18
    assert report["calls"] == 3  # greedy, input order: [a,b] [c,d] [e] with a 10-page cap
    assert "modal" not in sys.modules


def test_estimate_formula_uses_pinned_constants(pdfs):
    cfg = _impl("ocr_serving.config")
    plan = _impl("ocr_serving.plan")
    items = plan.items_from_paths(pdfs)
    calls = plan.batch_pdfs(items, 10)
    warm = plan.estimate(calls, cold_start=False)
    expect_s = sum(cfg.FIXED_S_PER_CALL + sum(i.page_count for i in call) * cfg.SECONDS_PER_PAGE
                   * (1 + cfg.RERUN_MARGIN) for call in calls)
    assert warm.gpu_seconds == pytest.approx(expect_s, rel=1e-9)
    assert warm.usd == pytest.approx(expect_s * cfg.PRICE_PER_GPU_S, rel=1e-9)
    cold = plan.estimate(calls, cold_start=True)
    assert cold.usd == pytest.approx(warm.usd + len(calls) * cfg.COLD_EXTRA_S * cfg.PRICE_PER_GPU_S, rel=1e-9)


def test_refuses_when_estimate_exceeds_max_usd(pdfs):
    plan = _impl("ocr_serving.plan")
    backend = _impl("ocr_serving.backend")
    items, sources = _items_and_sources(plan, pdfs)
    mock = backend.MockBackend()
    with pytest.raises(plan.CostRefused):
        backend.run_guarded(items, sources, mock, max_pages_per_call=10, max_usd=0.0001)
    assert mock.calls == [], "no backend call may happen when the guard refuses"


def test_estimate_equal_to_cap_is_allowed(pdfs):
    plan = _impl("ocr_serving.plan")
    backend = _impl("ocr_serving.backend")
    items, sources = _items_and_sources(plan, pdfs)
    estimate = plan.estimate(plan.batch_pdfs(items, 10))
    mock = backend.MockBackend()
    backend.run_guarded(items, sources, mock, max_pages_per_call=10, max_usd=estimate.usd)
    assert len(mock.calls) == 3


def test_invalid_max_usd_rejected(pdfs):
    plan = _impl("ocr_serving.plan")
    items = plan.items_from_paths(pdfs)
    estimate = plan.estimate(plan.batch_pdfs(items, 10))
    for bad in (0, -1.0, float("nan")):
        with pytest.raises(ValueError):
            plan.guard(estimate, bad)


# --------------------------------------------------------------------------- batching on synthetic PDFs


def test_batching_is_deterministic_and_order_preserving(pdfs):
    plan = _impl("ocr_serving.plan")
    items = plan.items_from_paths(pdfs)
    assert [i.page_count for i in items] == [3, 1, 7, 2, 5]
    assert items[0].sha256 == hashlib.sha256(pdfs[0].read_bytes()).hexdigest()
    first = plan.batch_pdfs(items, 10)
    assert first == plan.batch_pdfs(items, 10)
    assert [i for call in first for i in call] == items
    assert all(sum(i.page_count for i in call) <= 10 for call in first)
    assert [[i.name for i in call] for call in first] == [["a.pdf", "b.pdf"], ["c.pdf", "d.pdf"], ["e.pdf"]]


def test_pdf_larger_than_call_limit_is_refused(tmp_path):
    plan = _impl("ocr_serving.plan")
    big = _make_pdf(tmp_path / "big.pdf", 3)
    items = plan.items_from_paths([big])
    with pytest.raises(ValueError):
        plan.batch_pdfs(items, 2)


# --------------------------------------------------------------------------- output contract


def test_mock_output_satisfies_contract(pdfs):
    plan = _impl("ocr_serving.plan")
    backend = _impl("ocr_serving.backend")
    contract = _impl("ocr_serving.contract")
    items, sources = _items_and_sources(plan, pdfs)
    result = backend.MockBackend().run_call(items, sources)
    assert contract.validate_batch_result(result, expected=items) == []


def _first_ocr_page(result):
    for book in result["books"]:
        for page in book["ocr_pages"]["pages"]:
            if "vendor_raw" in page:
                return page
    pytest.fail("mock output has no ocr page with vendor_raw")


def _mutate(name: str, result: dict) -> None:
    books = result["books"]
    if name == "schema_wrong":
        result["schema"] = "wrong"
    elif name == "fingerprint_missing":
        del result["dt_code_fingerprint"]
    elif name == "book_dropped":
        books.clear()
    elif name == "book_duplicated":
        books.append(copy.deepcopy(books[0]))
    elif name == "bbox_out_of_range":
        _first_ocr_page(result)["elements"][0]["bbox"] = [0, 0, 1200, 10]
    elif name == "pixel_bbox_space":
        _first_ocr_page(result)["bbox_space"] = "pixel"
    elif name == "unknown_category":
        _first_ocr_page(result)["elements"][0]["category"] = "bogus"
    elif name == "vendor_leak_key":
        _first_ocr_page(result)["elements"][0]["block_label"] = "text"
    elif name == "vendor_raw_missing":
        del _first_ocr_page(result)["vendor_raw"]
    elif name == "vendor_raw_wrong_page":
        page = _first_ocr_page(result)
        page["vendor_raw"] = f"raw/vendor/p{page['page_index'] + 1:04d}.ovisocr3.json"
    elif name == "status_count_mismatch":
        books[0]["status"]["ok_pages"] += 1
    else:
        raise AssertionError(f"unknown mutation {name}")


MUTATIONS = ["schema_wrong", "fingerprint_missing", "book_dropped", "book_duplicated", "bbox_out_of_range",
             "pixel_bbox_space", "unknown_category", "vendor_leak_key", "vendor_raw_missing",
             "vendor_raw_wrong_page", "status_count_mismatch"]


@pytest.mark.parametrize("name", MUTATIONS)
def test_contract_rejects_mutated_output(name, pdfs):
    plan = _impl("ocr_serving.plan")
    backend = _impl("ocr_serving.backend")
    contract = _impl("ocr_serving.contract")
    items, sources = _items_and_sources(plan, pdfs)
    result = backend.MockBackend().run_call(items, sources)
    mutated = copy.deepcopy(result)
    _mutate(name, mutated)
    assert contract.validate_batch_result(mutated, expected=items), f"{name} was not rejected"


def test_fingerprint_reported_and_checked(pdfs):
    cfg = _impl("ocr_serving.config")
    plan = _impl("ocr_serving.plan")
    backend = _impl("ocr_serving.backend")
    contract = _impl("ocr_serving.contract")
    items, sources = _items_and_sources(plan, pdfs)
    result = backend.MockBackend().run_call(items, sources)
    assert result["dt_commit"] == cfg.DT_COMMIT
    assert result["dt_code_fingerprint"] == cfg.DT_CODE_FINGERPRINT
    assert contract.check_fingerprint(result, cfg.DT_CODE_FINGERPRINT) == []
    tampered = copy.deepcopy(result)
    tampered["dt_code_fingerprint"] = "0" * 64
    assert contract.check_fingerprint(tampered, cfg.DT_CODE_FINGERPRINT)


def test_materialized_vendor_files_pass_consistency_gate(pdfs, tmp_path):
    plan = _impl("ocr_serving.plan")
    backend = _impl("ocr_serving.backend")
    contract = _impl("ocr_serving.contract")
    gate_mod = pytest.importorskip("deeptutor.services.rag.tm_blocks.consistency")
    items, sources = _items_and_sources(plan, pdfs)
    result = backend.MockBackend().run_call(items, sources)
    entry_dirs = contract.materialize(result, tmp_path / "out")
    gate = gate_mod.ConsistencyGate(strict=True)
    for book in result["books"]:
        report = gate.check(book["ocr_pages"], page_count=book["page_count"],
                            entry_dir=entry_dirs[book["sha256"]])
        assert report.ok, report.to_dict()


def test_batch_function_surface_declared():
    """Declares the batch surface only. ConsistencyGate runs in the main repository when a book is stored;
    the container keeps the repair and conversion validation."""
    fn = _find_function(_module_tree("modal_app.py"), "ocr_batch")
    params = [a.arg for a in fn.args.args]
    assert params[:2] == ["items", "config"], params


def test_mock_path_runs_without_network_or_modal(pdfs, monkeypatch):
    plan = _impl("ocr_serving.plan")
    backend = _impl("ocr_serving.backend")

    class _NoSocket:
        def __init__(self, *args, **kwargs):
            raise AssertionError("network touched in mock path")

    monkeypatch.setattr(socket, "socket", _NoSocket)
    sys.modules.pop("modal", None)
    items, sources = _items_and_sources(plan, pdfs)
    mock = backend.MockBackend()
    backend.run_guarded(items, sources, mock, max_pages_per_call=10, max_usd=10.0)
    assert len(mock.calls) == 3
    assert "modal" not in sys.modules


def test_cli_run_without_go_is_estimate_only(pdfs, monkeypatch):
    cli = _impl("ocr_serving.cli")
    modal_backend = _impl("ocr_serving.modal_backend")

    def _boom(*args, **kwargs):
        raise AssertionError("ModalBackend constructed without --go")

    monkeypatch.setattr(modal_backend, "ModalBackend", _boom)
    code = cli.main(["run", *map(str, pdfs), "--max-usd", "5"])
    assert code == 0


def test_cli_go_over_cap_refused_with_exit_3_before_backend(pdfs, monkeypatch):
    cli = _impl("ocr_serving.cli")
    modal_backend = _impl("ocr_serving.modal_backend")

    def _boom(*args, **kwargs):
        raise AssertionError("ModalBackend constructed before the cost guard")

    monkeypatch.setattr(modal_backend, "ModalBackend", _boom)
    code = cli.main(["run", *map(str, pdfs), "--go", "--max-usd", "0.0001"])
    assert code == 3
