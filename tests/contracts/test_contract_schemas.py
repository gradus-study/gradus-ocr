"""Contract schemas: examples, validators and the exported files agree (MIT-licensed; synthetic data only)."""

from __future__ import annotations

import copy
import json
from pathlib import Path
import subprocess
import sys

import pymupdf
import pytest

jsonschema = pytest.importorskip("jsonschema")

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

import contract_examples as ex  # noqa: E402
from ocr_serving import contract  # noqa: E402
from ocr_serving.contract_schemas import SCHEMA_NAMES, build_schema_documents  # noqa: E402
from ocr_serving.rescan.manifest import build_manifest  # noqa: E402

CONTRACTS = ROOT / "contracts"


def _schema(name: str) -> dict:
    return json.loads((CONTRACTS / f"{name}.json").read_text(encoding="utf-8"))


def _errors(name: str, instance) -> list:
    return list(jsonschema.Draft202012Validator(_schema(name)).iter_errors(instance))


def _load(rel: str):
    return json.loads((CONTRACTS / "examples" / rel).read_text(encoding="utf-8"))


def test_schemas_are_valid_draft_2020_12():
    for name, doc in build_schema_documents().items():
        jsonschema.Draft202012Validator.check_schema(doc)
        assert doc["$schema"] == "https://json-schema.org/draft/2020-12/schema", name
    assert {f"{n}.json" for n in SCHEMA_NAMES} == {p.name for p in CONTRACTS.glob("*.json")}


def test_export_check_reports_no_drift():
    run = subprocess.run([sys.executable, str(ROOT / "scripts" / "export_contracts.py"), "--check"],
                         capture_output=True, text=True, cwd=ROOT)
    assert run.returncode == 0, run.stderr


def test_every_example_file_is_generated_and_validates():
    shipped = {p.relative_to(CONTRACTS / "examples").as_posix() for p in (CONTRACTS / "examples").rglob("*.json")}
    assert shipped == set(ex.build_examples())
    for rel in shipped:
        schema_name = rel.split("/", 1)[0]
        assert _errors(schema_name, _load(rel)) == [], rel


def test_examples_are_marked_synthetic():
    for rel in ex.build_examples():
        text = (CONTRACTS / "examples" / rel).read_text(encoding="utf-8")
        assert "SYNTH" in text, rel


# ---- ocr_serving_batch.v1 -------------------------------------------------------------------------------

BATCH_CASES = {
    "result.ok.json": ex.EXPECTED_ITEMS,
    "result.partial_failure.json": ex.EXPECTED_FAILURE_ITEMS,
}


@pytest.mark.parametrize("name", sorted(BATCH_CASES))
def test_batch_examples_pass_validator_and_schema(name):
    result = _load(f"ocr_serving_batch.v1/{name}")
    assert contract.validate_batch_result(result, expected=BATCH_CASES[name]) == []
    assert _errors("ocr_serving_batch.v1", result) == []


def _drop(path):
    def mutate(result):
        node = result
        for key in path[:-1]:
            node = node[key]
        del node[path[-1]]
    return mutate


def _set(path, value):
    def mutate(result):
        node = result
        for key in path[:-1]:
            node = node[key]
        node[path[-1]] = value
    return mutate


BATCH_MUTATIONS = {
    "schema_name": _set(["schema"], "other"),
    "version": _set(["version"], 2),
    "fingerprint": _set(["dt_code_fingerprint"], "xyz"),
    "dt_commit_shape": _set(["dt_commit"], "abc"),
    "page_count_missing": _drop(["books", 0, "page_count"]),
    "ocr_pages_missing": _drop(["books", 0, "ocr_pages"]),
    "doc_version": _set(["books", 0, "ocr_pages", "version"], 1),
    "doc_engine": _set(["books", 0, "ocr_pages", "engine"], "other"),
    "unknown_category": _set(["books", 0, "ocr_pages", "pages", 0, "elements", 0, "category"], "bogus"),
    "vendor_key_leak": _set(["books", 0, "ocr_pages", "pages", 0, "elements", 0, "block_label"], "text"),
    "bbox_range": _set(["books", 0, "ocr_pages", "pages", 0, "elements", 0, "bbox"], [0, 0, 5000, 10]),
    "bbox_shape": _set(["books", 0, "ocr_pages", "pages", 0, "elements", 0, "bbox"], [1, 2, 3]),
    "bbox_space_pixel": _set(["books", 0, "ocr_pages", "pages", 0, "bbox_space"], "pixel"),
    "vendor_raw_relpath": _set(["books", 0, "vendor_raw", 0, "relpath"], "raw/p0.json"),
    "vendor_payload_engine": _set(["books", 0, "vendor_raw", 0, "payload", "engine"], "other"),
    "status_count_missing": _drop(["books", 0, "status", "ok_pages"]),
    "failed_indexes_missing": _drop(["books", 0, "status", "failed_page_indexes"]),
    "status_count_negative": _set(["books", 0, "status", "failed_pages"], -1),
    "failures_not_list": _set(["failures"], {}),
    "failure_stage_missing": _drop(["failures", 0, "stage"]),
}


@pytest.mark.parametrize("mutation", sorted(BATCH_MUTATIONS))
def test_mutated_batch_fails_schema_and_validator(mutation):
    result = copy.deepcopy(_load("ocr_serving_batch.v1/result.partial_failure.json"))
    BATCH_MUTATIONS[mutation](result)
    assert contract.validate_batch_result(result, expected=ex.EXPECTED_FAILURE_ITEMS) != [], mutation
    assert _errors("ocr_serving_batch.v1", result) != [], mutation


def test_pinned_values_are_validator_only():
    """gpu / dt_commit values are pinned by the validator, not the schema (documented in CONTRACTS.md)."""
    result = copy.deepcopy(_load("ocr_serving_batch.v1/result.ok.json"))
    result["gpu"] = "H100"
    assert _errors("ocr_serving_batch.v1", result) == []
    assert contract.validate_batch_result(result, expected=ex.EXPECTED_ITEMS) != []


# ---- ocr_pages.v2 ---------------------------------------------------------------------------------------

def test_ocr_pages_example_passes_validator_and_schema():
    doc = _load("ocr_pages.v2/document.ok.json")
    assert contract.ocr_pages_problems(doc, page_count=2) == []
    assert _errors("ocr_pages.v2", doc) == []


PAGES_MUTATIONS = {
    "schema_name": _set(["schema"], "x"),
    "engine_other": _set(["engine"], ""),
    "unknown_category": _set(["pages", 0, "elements", 0, "category"], "bogus"),
    "vendor_key_leak": _set(["pages", 0, "elements", 1, "block_content"], "x"),
    "bbox_range": _set(["pages", 0, "elements", 0, "bbox"], [-1, 0, 10, 10]),
    "bbox_space_pixel": _set(["pages", 1, "bbox_space"], "pixel"),
    "elements_missing": _drop(["pages", 1, "elements"]),
    "audit_wrong_type": _set(["pages", 0, "audit", "retries"], "many"),
    "page_source": _set(["pages", 0, "source"], "scan"),
}


@pytest.mark.parametrize("mutation", sorted(PAGES_MUTATIONS))
def test_mutated_ocr_pages_fails_schema_and_validator(mutation):
    doc = copy.deepcopy(_load("ocr_pages.v2/document.ok.json"))
    PAGES_MUTATIONS[mutation](doc)
    if mutation == "engine_other":
        # the standalone document accepts any engine string in the validator; an empty one is not an engine
        assert _errors("ocr_pages.v2", doc) != []
        return
    assert contract.ocr_pages_problems(doc, page_count=2) != [], mutation
    assert _errors("ocr_pages.v2", doc) != [], mutation


def test_version_1_document_is_rejected_by_schema_and_batch_check_but_not_by_ocr_pages_problems():
    """``validate_ocr_pages`` (verbatim DeepTutor) reads versions 1 and 2; ocr_pages.v2 and the batch check want 2."""
    result = copy.deepcopy(_load("ocr_serving_batch.v1/result.ok.json"))
    result["books"][0]["ocr_pages"]["version"] = 1
    assert contract.ocr_pages_problems(result["books"][0]["ocr_pages"], page_count=2) == []
    assert contract.validate_batch_result(result, expected=ex.EXPECTED_ITEMS) != []
    assert _errors("ocr_pages.v2", result["books"][0]["ocr_pages"]) != []


def test_empty_content_and_formula_rules_stay_in_the_validator():
    doc = copy.deepcopy(_load("ocr_pages.v2/document.ok.json"))
    doc["pages"][0]["elements"][1]["content"] = "  "
    assert _errors("ocr_pages.v2", doc) == []
    assert any(p.startswith("empty_content") for p in contract.ocr_pages_problems(doc, page_count=2))


def test_duplicate_page_index_is_validator_only():
    doc = copy.deepcopy(_load("ocr_pages.v2/document.ok.json"))
    doc["pages"][1]["page_index"] = 0
    assert _errors("ocr_pages.v2", doc) == []
    assert contract.ocr_pages_problems(doc, page_count=2) != []


def test_schema_enums_follow_the_code_constants():
    from ocr_serving.dtshim.deeptutor.services.rag.tm_blocks.page_elements import CATEGORIES, VENDOR_KEYS

    defs = _schema("ocr_pages.v2")["$defs"]
    assert set(defs["element"]["properties"]["category"]["enum"]) == set(CATEGORIES)
    assert set(defs["element"]["propertyNames"]["not"]["enum"]) == set(VENDOR_KEYS)
    batch = _schema("ocr_serving_batch.v1")
    assert set(batch["$defs"]["status"]["required"]) == {*contract.STATUS_COUNTS, "failed_page_indexes"}
    assert batch["properties"]["version"]["const"] == contract.SCHEMA_VERSION


def test_real_page_record_of_the_runner_validates():
    """A page record built by the runner's own converter (``_ocr_page_record``) satisfies the schema."""
    from ocr_serving import dtshim

    dtshim.install()
    from ocr_serving.rescan import runner

    text = json.dumps([{"category": "text", "content": "SYNTH line", "bbox": [10, 10, 500, 60]},
                       {"category": "image", "content": "", "bbox": [10, 80, 500, 400]}])
    item = {"page_index": 0, "rotation": 0, "split": "none"}
    record = runner._ocr_page_record(item, {"halves": {"full": {"text": text}}}, 1000, 1400)
    doc = {"schema": "ocr_pages", "version": 2, "engine": "ovisocr", "pages": [record]}
    assert _errors("ocr_pages.v2", doc) == []
    assert contract.ocr_pages_problems(doc, page_count=1) == []


# ---- rescan_manifest.v1 ---------------------------------------------------------------------------------

def test_manifest_examples_validate_and_legacy_key_is_accepted():
    new = _load("rescan_manifest.v1/manifest.ok.json")
    old = _load("rescan_manifest.v1/manifest.legacy_owui_refs.json")
    assert all("upload_refs" in e and "owui_refs" not in e for e in new["entries"])
    assert all("owui_refs" in e and "upload_refs" not in e for e in old["entries"])
    assert _errors("rescan_manifest.v1", new) == [] and _errors("rescan_manifest.v1", old) == []


MANIFEST_MUTATIONS = {
    "schema_name": _set(["schema"], "x"),
    "version": _set(["version"], 2),
    "entries_missing": _drop(["entries"]),
    "sha256_short": _set(["entries", 0, "sha256"], "abc"),
    "kind_unknown": _set(["entries", 0, "kind"], "ocr"),
    "source_path_missing": _drop(["entries", 0, "source_path"]),
    "no_refs_key": _drop(["entries", 0, "upload_refs"]),
    "refs_not_list": _set(["entries", 0, "upload_refs"], {}),
    "unresolved_reason_missing": _drop(["unresolved", 0, "reason"]),
}


@pytest.mark.parametrize("mutation", sorted(MANIFEST_MUTATIONS))
def test_mutated_manifest_fails_schema(mutation):
    manifest = copy.deepcopy(_load("rescan_manifest.v1/manifest.ok.json"))
    MANIFEST_MUTATIONS[mutation](manifest)
    assert _errors("rescan_manifest.v1", manifest) != [], mutation


def test_manifest_written_by_build_manifest_validates(tmp_path):
    src = tmp_path / "src"
    (src / "owui_uploads").mkdir(parents=True)
    with pymupdf.open() as doc:
        doc.new_page().insert_text((50, 60), "SYNTH")
        doc.save(src / "owui_uploads" / "id1_a.pdf")
    (src / "n.md").write_text("SYNTH", encoding="utf-8")
    inventory = tmp_path / "inventory.json"
    rows = [
        {"kb": "KB", "filename": "a.pdf", "file_id": "id1", "status": "LOCAL_PDF", "ext": ".pdf"},
        {"kb": "KB", "filename": "n.md", "file_id": "id2", "status": "LOCAL_MD", "ext": ".md"},
        {"kb": "KB", "filename": "gone.pdf", "file_id": "id3", "status": "LOCAL_PDF", "ext": ".pdf"},
    ]
    inventory.write_text(json.dumps({"rows": rows, "tlf_A": {}, "tlf_B": {}}), encoding="utf-8")
    manifest = build_manifest(inventory, src, tmp_path / "m.json")
    assert len(manifest["entries"]) == 2 and len(manifest["unresolved"]) == 1
    assert _errors("rescan_manifest.v1", manifest) == []


def test_manifest_written_by_the_container_validates():
    """The minimal shape container.py writes for its own passes (no tlf / origin / reason)."""
    entries = [{"sha256": ex.SHA_A, "source_path": "x/a.pdf", "kind": "pdf_full_ocr", "page_count": 2,
                "upload_refs": []}]
    doc = {"schema": "rescan_manifest", "version": 1, "entries": entries, "unresolved": [], "unmatched_tlf": []}
    assert _errors("rescan_manifest.v1", doc) == []


# ---- ocr_jobs.v1 ----------------------------------------------------------------------------------------

JOBS_STATUS_MUTATIONS = {
    "bad_state": _set(["state"], "unknown"),
    "bad_book_state": _set(["books", 0, "state"], "unknown"),
    "negative_gpu_s": _set(["gpu_s"], -1.0),
    "missing_updated_at": _drop(["updated_at"]),
}


@pytest.mark.parametrize("mutation", sorted(JOBS_STATUS_MUTATIONS))
def test_mutated_job_status_fails_schema(mutation):
    doc = copy.deepcopy(_load("ocr_jobs.v1/job.running.json"))
    JOBS_STATUS_MUTATIONS[mutation](doc)
    assert _errors("ocr_jobs.v1", doc) != [], mutation


def test_mutated_budget_and_error_fail_schema():
    budget = copy.deepcopy(_load("ocr_jobs.v1/budget.ok.json"))
    del budget["remaining_usd"]
    assert _errors("ocr_jobs.v1", budget) != []

    err = copy.deepcopy(_load("ocr_jobs.v1/error.cost_refused.json"))
    err["error"]["code"] = "bogus"
    assert _errors("ocr_jobs.v1", err) != []
