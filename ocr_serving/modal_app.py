"""Modal app: the only module that imports ``modal``. Import it only for deploy / ``run --go``.

Importing builds App, Image and function definitions locally (no Modal call is made until ``app.run()``).
The image holds the ``ocr_serving`` package only (the pipeline is ``ocr_serving.rescan``; no DeepTutor source);
its file list and sha256 values are recorded in ``IMAGE_MANIFEST.json``.
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
import shutil
import tempfile
import time

import modal

from ocr_serving import config as C

PROMPTS_IN_IMAGE = "/root/local_prompts"
MODEL_DIR = f"/weights/{C.MODEL_DIR_IN_WEIGHTS}"

app = modal.App("ocr-serving")
weights = modal.Volume.from_name(C.VOLUME_WEIGHTS, create_if_missing=False).read_only()
cache = modal.Volume.from_name(C.VOLUME_CACHE, create_if_missing=True)
src_vol = modal.Volume.from_name(C.VOLUME_SRC, create_if_missing=True)
results_vol = modal.Volume.from_name(C.VOLUME_RESULTS, create_if_missing=True)


def _local_prompts_dir() -> Path:
    default = Path(__file__).resolve().parent / "prompts"
    directory = Path(os.environ.get("OCR_SERVING_PROMPTS_DIR") or default)
    for name, digest in C.PROMPT_SHA256.items():
        path = directory / name
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise RuntimeError(f"local prompt file {name} is missing or differs from the recorded sha256")
    return directory


def _build_image() -> "modal.Image":
    from ocr_serving import image_manifest

    problems = image_manifest.check()
    if problems:
        raise RuntimeError("ocr_serving differs from IMAGE_MANIFEST.json: " + "; ".join(problems[:5]))
    prompts = _local_prompts_dir()
    return (
        modal.Image.from_registry(C.VLLM_IMAGE)
        .entrypoint([])
        .run_commands("which python3 && (which python || ln -s $(which python3) /usr/local/bin/python); "
                      "python --version")
        .pip_install(*C.IMAGE_PIP_PINS)
        .env({"VLLM_CACHE_ROOT": "/cache/vllm", "TRITON_CACHE_DIR": "/cache/triton",
              "TORCHINDUCTOR_CACHE_DIR": "/cache/inductor", "VLLM_NO_USAGE_STATS": "1",
              "HF_HUB_OFFLINE": "1", "PYTHONUNBUFFERED": "1"})
        .add_local_dir(str(prompts), PROMPTS_IN_IMAGE, copy=True)
        .add_local_python_source("ocr_serving")
    )


def _build_web_image() -> "modal.Image":
    return (
        modal.Image.debian_slim(python_version="3.12")
        .pip_install(*C.WEB_PIP_PINS)
        .env({"PYTHONUNBUFFERED": "1", C.WEB_ENABLE_ENV: "1"})
        .add_local_python_source("ocr_serving")
    )


image = _build_image() if modal.is_local() else modal.Image.debian_slim()

_STATE: dict = {"backend": None, "key": None, "calls": 0}


def _model_dir() -> Path:
    """Read-only weights plus the sha256-verified prompt files, as a symlink farm outside the volume."""
    root = Path("/tmp/ovis_model")
    if root.is_dir():
        return root
    root.mkdir(parents=True)
    for entry in Path(MODEL_DIR).iterdir():
        if entry.name != "prompts":
            (root / entry.name).symlink_to(entry)
    prompts = root / "prompts"
    prompts.mkdir()
    for name, digest in C.PROMPT_SHA256.items():
        data = (Path(PROMPTS_IN_IMAGE) / name).read_bytes()
        if hashlib.sha256(data).hexdigest() != digest:
            raise RuntimeError(f"prompt file {name} differs from the recorded sha256")
        (prompts / name).write_bytes(data)
    return root


def _backend(cfg: dict):
    """One engine per container; rebuilt when the engine-level sampling options change."""
    from ocr_serving.rescan.inproc_backend import InprocVllmBackend

    sampling = {k: cfg[k] for k in ("repetition_penalty", "frequency_penalty", "temperature", "seed",
                                    "max_new_tokens") if cfg.get(k) is not None}
    key = repr(sorted(sampling.items()))
    if _STATE["backend"] is not None and _STATE["key"] == key:
        return _STATE["backend"], 0.0, False
    if _STATE["backend"] is not None:
        _STATE["backend"].close()
    backend = InprocVllmBackend(_model_dir(), gpu_memory_utilization=cfg.get("gpu_memory_utilization", 0.85),
                                max_num_seqs=cfg.get("max_num_seqs", 64),
                                max_model_len=cfg.get("max_model_len", 32768), **sampling)
    began = time.monotonic()
    backend.start()
    init_s = time.monotonic() - began
    try:
        cache.commit()
    except Exception as exc:  # noqa: BLE001
        print("compile cache commit failed:", type(exc).__name__)
    _STATE["backend"], _STATE["key"] = backend, key
    return backend, init_s, True


def _make_job_callbacks(job_id: str | None):
    if not job_id:
        return None, None

    from ocr_serving.service.storage import ModalBlobStore

    blob_store = ModalBlobStore(results_mount=Path("/results"))

    # Job records are modified exclusively by the Web single-writer;
    # GPU callbacks only write their own blob/call_started/call_done keys.
    def on_book_done(book: dict) -> None:
        blob_store.put_book(job_id, book["sha256"], book)

    return on_book_done, None


def _write_call_done(job_id: str, batch_index: int, record: dict) -> None:
    from ocr_serving.service.storage import ModalJobStore

    ModalJobStore().put_call_done(job_id, batch_index, record)


def _write_call_started(job_id: str, batch_index: int, record: dict) -> None:
    from ocr_serving.service.storage import ModalJobStore

    ModalJobStore().put_call_started(job_id, batch_index, record)


@app.function(image=image, gpu="L40S",
              volumes={"/weights": weights, "/cache": cache, "/srcvol": src_vol, "/results": results_vol},
              timeout=1500, max_containers=C.MAX_CONTAINERS_CAP, scaledown_window=5, cpu=4, memory=16384,
              include_source=False)
def ocr_batch(
    items: list[dict],
    config: dict,
    job_id: str | None = None,
    batch_index: int | None = None,
) -> dict:
    """Run the container pipeline for the PDFs of ``items`` (``sha256``, ``page_count``, ``source_path`` relative to the source
    volume; no file names). The decorator timeout is the ceiling; the client sets the per-call value with
    ``with_options(timeout=...)``. Returns the batch result of ``ocr_serving.contract``."""
    from ocr_serving import container

    return container.execute_ocr_batch(
        items,
        config,
        job_id=job_id,
        batch_index=batch_index,
        verify_pin_fn=container.verify_pin,
        reload_src_fn=src_vol.reload,
        backend_factory=_backend,
        callbacks_factory=_make_job_callbacks,
        put_call_done_fn=_write_call_done,
        put_call_started_fn=_write_call_started,
    )


if os.environ.get(C.WEB_ENABLE_ENV) == "1":
    service_secret = modal.Secret.from_name(C.SECRET_SERVICE)
    web_image = _build_web_image() if modal.is_local() else modal.Image.debian_slim()

    @app.function(
        image=web_image,
        secrets=[service_secret],
        min_containers=C.WEB_MIN_CONTAINERS,
        max_containers=C.WEB_MAX_CONTAINERS,
        scaledown_window=C.WEB_SCALEDOWN_WINDOW,
        cpu=C.WEB_CPU,
        memory=C.WEB_MEMORY_MIB,
        include_source=False,
    )
    @modal.asgi_app()
    def web_api():
        """CPU ASGI entry point for the HTTP OCR job service."""
        from ocr_serving.service import create_app

        return create_app()
