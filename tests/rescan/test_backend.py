"""Backend tests (MIT-licensed; synthetic data only; no container is started)."""

from __future__ import annotations

import json
from pathlib import Path
import threading
import time

import pytest

from ocr_serving.rescan.backend import FakeBackend, VllmOvisBackend


def test_fake_backend_defaults_and_calls(tmp_path):
    fake = FakeBackend()
    out = fake.run([tmp_path / "a.png", tmp_path / "b.png"], "document_structured")
    assert [r.error for r in out] == [None, None]
    assert json.loads(out[0].text)[0]["content"] == "SYNTH"
    assert fake.run([tmp_path / "c.png"], "markdown")[0].text == "SYNTH probe text"
    assert fake.calls == [("document_structured", ["a.png", "b.png"]), ("markdown", ["c.png"])]


def test_fake_backend_respond_gets_prompt_and_basename(tmp_path):
    fake = FakeBackend(respond=lambda prompt, name: f"{prompt}:{name}")
    assert fake.run([tmp_path / "x" / "p1.png"], "markdown")[0].text == "markdown:p1.png"


def _backend(tmp_path, **kw):
    return VllmOvisBackend(tmp_path / "work", tmp_path / "model", **kw)


def test_podman_command_matches_m0_parameters(tmp_path):
    cmd = _backend(tmp_path, cache_dir=tmp_path / "cache").build_command()
    joined = " ".join(cmd)
    assert cmd[:3] == ["podman", "run", "-d"] and "--rm" in cmd
    assert "--device nvidia.com/gpu=all" in joined and "docker.io/vllm/vllm-openai:v0.22.1" in cmd
    assert f"{tmp_path / 'model'}:/model:ro" in cmd
    assert f"{tmp_path / 'work'}:/work" in cmd
    for flag, value in [("--gpu-memory-utilization", "0.5"), ("--max-num-batched-tokens", "8192"),
                        ("--max-num-seqs", "32"), ("--max-model-len", "32768"), ("--max-new-tokens", "16384")]:
        assert cmd[cmd.index(flag) + 1] == value
    assert "--network" in cmd and cmd[cmd.index("--network") + 1] == "none"
    assert any(part.endswith(":/app/vllm_worker.py:ro") for part in cmd)
    assert "VLLM_CACHE_ROOT=/cache/vllm" in cmd


def test_container_path_mapping_and_outside_rejected(tmp_path):
    backend = _backend(tmp_path)
    (tmp_path / "work").mkdir()
    assert backend.container_path(tmp_path / "work" / "ab" / "pages" / "p0001.png") == "/work/ab/pages/p0001.png"
    with pytest.raises(ValueError):
        backend.container_path(tmp_path / "elsewhere.png")


def test_job_protocol_with_a_simulated_worker(tmp_path, monkeypatch):
    backend = _backend(tmp_path)
    monkeypatch.setattr(backend, "_alive", lambda: True)
    monkeypatch.setattr(backend, "start", lambda: backend.job_dir.mkdir(parents=True, exist_ok=True))
    image = tmp_path / "work" / "a" / "p0001.png"
    image.parent.mkdir(parents=True)
    image.write_bytes(b"x")

    def worker():
        deadline = time.time() + 10
        while time.time() < deadline:
            for req in sorted(backend.job_dir.glob("*.req.json")):
                data = json.loads(req.read_text())
                assert data["prompt"] == "document_structured" and data["images"] == ["/work/a/p0001.png"]
                res = {"results": [{"text": "[]", "tokens": 2, "error": None}], "generate_s": 1.5}
                (backend.job_dir / f"{data['id']}.res.json").write_text(json.dumps(res))
                req.unlink()
                return
            time.sleep(0.05)

    thread = threading.Thread(target=worker)
    thread.start()
    result = backend.run([image], "document_structured")
    thread.join()
    assert (result[0].text, result[0].tokens, result[0].error) == ("[]", 2, None)
    assert backend.stats["images"] == 1 and backend.stats["generate_s"] == 1.5


def test_unknown_prompt_and_empty_batch(tmp_path):
    backend = _backend(tmp_path)
    assert backend.run([], "markdown") == []
    with pytest.raises(ValueError):
        backend.run([Path("x")], "plain")
