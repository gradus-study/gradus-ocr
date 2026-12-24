"""OCR backends for the re-scan runner (MIT-licensed project file).

``OcrBackend.run(images, prompt)`` returns one ``RawResult`` per image, in order.
``prompt`` is a prompt name: ``"document_structured"`` (page OCR) or ``"markdown"``
(rotation probe). ``VllmOvisBackend`` drives a vLLM 0.22.1 container through a job
directory (the container keeps the model loaded between batches); ``FakeBackend`` is
the test double.
"""

from __future__ import annotations

import atexit
from collections.abc import Callable
from dataclasses import dataclass
import json
import os
from pathlib import Path
import shutil
import subprocess
import threading
import time
from typing import Protocol
import uuid

PROMPT_STRUCTURED = "document_structured"
PROMPT_MARKDOWN = "markdown"
PROMPTS = (PROMPT_STRUCTURED, PROMPT_MARKDOWN)

VLLM_IMAGE = "docker.io/vllm/vllm-openai:v0.22.1"
#: Fixed container name and label: a stale container of an earlier run is removed at start.
CONTAINER_NAME = "rescan-ovis"
CONTAINER_LABEL = "rescan-ovis=1"
HEARTBEAT_INTERVAL_S = 10.0
WORKER_PATH = Path(__file__).resolve().with_name("vllm_worker.py")


@dataclass
class RawResult:
    text: str
    tokens: int | None
    error: str | None


class OcrBackend(Protocol):
    def run(self, images: list[Path], prompt: str) -> list[RawResult]: ...


_DEFAULT_STRUCTURED = json.dumps(
    [{"category": "text", "content": "SYNTH", "bbox": [100, 100, 900, 200]}]
)


class FakeBackend:
    """Test double. ``respond(prompt, image_basename) -> text``; calls are recorded."""

    def __init__(self, respond: Callable[[str, str], str] | None = None) -> None:
        self.respond = respond
        self.calls: list[tuple[str, list[str]]] = []

    def run(self, images: list[Path], prompt: str) -> list[RawResult]:
        names = [Path(p).name for p in images]
        self.calls.append((prompt, names))
        results: list[RawResult] = []
        for name in names:
            if self.respond is not None:
                text = self.respond(prompt, name)
            elif prompt == PROMPT_MARKDOWN:
                text = "SYNTH probe text"
            else:
                text = _DEFAULT_STRUCTURED
            results.append(RawResult(text=text, tokens=len(text), error=None))
        return results


class VllmOvisBackend:
    """Offline batch inference in a podman vLLM container (development machine).

    ``mount_root`` is mounted at ``/work`` (read-write: the job directory lives there);
    every image passed to ``run`` must be inside it. The model directory is mounted
    read-only at ``/model``.
    """

    def __init__(
        self,
        mount_root: Path,
        model_dir: Path,
        *,
        cache_dir: Path | None = None,
        image: str = VLLM_IMAGE,
        gpu_memory_utilization: float = 0.5,
        max_num_seqs: int = 32,
        max_model_len: int = 32768,
        max_num_batched_tokens: int = 8192,
        max_new_tokens: int = 16384,
        probe_max_new_tokens: int = 2048,
        repetition_penalty: float | None = None,
        frequency_penalty: float | None = None,
        temperature: float | None = None,
        seed: int | None = None,
        idle_minutes: float = 60.0,
        startup_timeout_s: float = 1800.0,
        batch_timeout_s: float = 6 * 3600.0,
        podman: str = "podman",
    ) -> None:
        self.mount_root = Path(mount_root).resolve()
        self.model_dir = Path(model_dir).resolve()
        self.cache_dir = Path(cache_dir).resolve() if cache_dir else None
        for path in (self.mount_root, self.model_dir, self.cache_dir, WORKER_PATH):
            if path is not None and ":" in str(path):
                raise ValueError(f"':' in a mounted path breaks podman -v: {path}")
        self.idle_minutes = idle_minutes
        self.image = image
        self.gpu_memory_utilization = gpu_memory_utilization
        self.max_num_seqs = max_num_seqs
        self.max_model_len = max_model_len
        self.max_num_batched_tokens = max_num_batched_tokens
        self.max_new_tokens = max_new_tokens
        self.probe_max_new_tokens = probe_max_new_tokens
        self.repetition_penalty = repetition_penalty
        self.frequency_penalty = frequency_penalty
        self.temperature = temperature
        self.seed = seed
        self.startup_timeout_s = startup_timeout_s
        self.batch_timeout_s = batch_timeout_s
        self.podman = podman
        self.container = CONTAINER_NAME
        self.job_dir = self.mount_root / "_vllm_jobs" / self.container
        self._atexit = False
        self._beat: threading.Thread | None = None
        self._beat_stop = threading.Event()
        self.started = False
        self.stats: dict[str, float] = {"batches": 0, "images": 0, "generate_s": 0.0, "startup_s": 0.0}

    # ------------------------------------------------------------ pure helpers

    def container_path(self, path: Path) -> str:
        """Container-side path of a host file inside ``mount_root``."""
        resolved = Path(path).resolve()
        try:
            relative = resolved.relative_to(self.mount_root)
        except ValueError as exc:
            raise ValueError(f"image outside the mounted work root: {path}") from exc
        return "/work/" + relative.as_posix()

    def build_command(self) -> list[str]:
        """The ``podman run`` command (detached, removed on stop)."""
        cmd = [
            self.podman, "run", "-d", "--rm", "--name", self.container, "--label", CONTAINER_LABEL,
            "--device", "nvidia.com/gpu=all", "--security-opt", "label=disable",
            "--ipc=host", "--network", "none", "--pull", "never",
            "-v", f"{self.model_dir}:/model:ro",
            "-v", f"{self.mount_root}:/work",
            "-v", f"{WORKER_PATH}:/app/vllm_worker.py:ro",
            "-e", "HF_HUB_OFFLINE=1", "-e", "VLLM_NO_USAGE_STATS=1", "-e", "DO_NOT_TRACK=1",
        ]
        if self.cache_dir is not None:
            cmd += [
                "-v", f"{self.cache_dir}:/cache",
                "-e", "HOME=/cache/home", "-e", "TRITON_CACHE_DIR=/cache/triton",
                "-e", "TORCHINDUCTOR_CACHE_DIR=/cache/inductor", "-e", "VLLM_CACHE_ROOT=/cache/vllm",
            ]
        cmd += [
            "--entrypoint", "python3", self.image, "/app/vllm_worker.py",
            "--job-dir", "/work/" + self.job_dir.relative_to(self.mount_root).as_posix(),
            "--model", "/model",
            "--gpu-memory-utilization", str(self.gpu_memory_utilization),
            "--max-num-seqs", str(self.max_num_seqs),
            "--max-model-len", str(self.max_model_len),
            "--max-num-batched-tokens", str(self.max_num_batched_tokens),
            "--max-new-tokens", str(self.max_new_tokens),
            "--probe-max-new-tokens", str(self.probe_max_new_tokens),
            "--idle-minutes", str(self.idle_minutes),
        ]
        if self.repetition_penalty is not None:
            cmd += ["--repetition-penalty", str(self.repetition_penalty)]
        if self.frequency_penalty is not None:
            cmd += ["--frequency-penalty", str(self.frequency_penalty)]
        if self.temperature is not None:
            cmd += ["--temperature", str(self.temperature)]
        if self.seed is not None:
            cmd += ["--seed", str(self.seed)]
        return cmd

    # --------------------------------------------------------------- lifecycle

    def _alive(self) -> bool:
        proc = subprocess.run(
            [self.podman, "inspect", "-f", "{{.State.Running}}", self.container],
            capture_output=True, text=True, check=False,
        )
        return proc.returncode == 0 and proc.stdout.strip() == "true"

    def _remove_stale(self) -> None:
        # NOTE: removes EVERY container carrying the shared rescan label (pre-existing; one backend per host).
        """Remove any container left by an earlier run (same label)."""
        listing = subprocess.run(
            [self.podman, "ps", "-a", "-q", "--filter", f"label={CONTAINER_LABEL}"],
            capture_output=True, text=True, check=False,
        )
        ids = listing.stdout.split()
        if ids:
            subprocess.run([self.podman, "rm", "-f", *ids], capture_output=True, check=False)

    def _heartbeat(self) -> None:
        beat = self.job_dir / "heartbeat"
        while not self._beat_stop.is_set():
            try:
                beat.touch()
            except OSError:
                pass
            self._beat_stop.wait(HEARTBEAT_INTERVAL_S)

    def start(self) -> None:
        if self.started:
            return
        self._remove_stale()
        shutil.rmtree(self.job_dir, ignore_errors=True)
        self.job_dir.mkdir(parents=True, exist_ok=True)
        (self.job_dir / "heartbeat").touch()
        began = time.monotonic()
        proc = subprocess.run(self.build_command(), capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            raise RuntimeError(f"podman run failed: {proc.stderr.strip()}")
        self.started = True
        self._beat_stop.clear()
        self._beat = threading.Thread(target=self._heartbeat, daemon=True)
        self._beat.start()
        if not self._atexit:
            atexit.register(self.close)
            self._atexit = True
        ready = self.job_dir / "ready"
        while not ready.exists():
            if time.monotonic() - began > self.startup_timeout_s:
                self.close()
                raise TimeoutError("vLLM container did not become ready")
            if not self._alive():
                logs = subprocess.run([self.podman, "logs", "--tail", "40", self.container],
                                      capture_output=True, text=True, check=False)
                self.close()
                raise RuntimeError("vLLM container exited during startup: " + (logs.stdout + logs.stderr)[-2000:])
            time.sleep(2.0)
        self.stats["startup_s"] += time.monotonic() - began

    def close(self) -> None:
        if not self.started:
            return
        self.started = False
        self._beat_stop.set()
        try:
            (self.job_dir / "stop").touch()
        except OSError:
            pass
        subprocess.run([self.podman, "stop", "-t", "20", self.container], capture_output=True, check=False)
        subprocess.run([self.podman, "rm", "-f", self.container], capture_output=True, check=False)
        shutil.rmtree(self.job_dir, ignore_errors=True)

    def restart(self) -> None:
        """Stop and start the container once (circuit breaker of the runner)."""
        self.close()
        self.start()

    def __enter__(self) -> VllmOvisBackend:
        self.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    # --------------------------------------------------------------------- run

    def run(self, images: list[Path], prompt: str) -> list[RawResult]:
        if prompt not in PROMPTS:
            raise ValueError(f"unknown prompt: {prompt!r}")
        if not images:
            return []
        self.start()
        job = uuid.uuid4().hex[:12]
        request = {"id": job, "prompt": prompt, "images": [self.container_path(p) for p in images]}
        req_tmp = self.job_dir / f"{job}.req.tmp"
        req_tmp.write_text(json.dumps(request), encoding="utf-8")
        req_tmp.rename(self.job_dir / f"{job}.req.json")
        response = self.job_dir / f"{job}.res.json"
        began = time.monotonic()
        while not response.exists():
            if time.monotonic() - began > self.batch_timeout_s:
                raise TimeoutError(f"vLLM batch {job} timed out")
            if not self._alive() and not response.exists():
                raise RuntimeError("vLLM container died during a batch")
            time.sleep(1.0)
        payload = json.loads(response.read_text(encoding="utf-8"))
        response.unlink(missing_ok=True)
        self.stats["batches"] += 1
        self.stats["images"] += len(images)
        self.stats["generate_s"] += float(payload.get("generate_s") or 0.0)
        rows = payload["results"]
        if len(rows) != len(images):
            raise RuntimeError("vLLM worker returned a wrong number of results")
        return [RawResult(text=r.get("text", ""), tokens=r.get("tokens"), error=r.get("error")) for r in rows]
