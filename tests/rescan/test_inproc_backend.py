"""In-process backend and CLI selection tests (MIT-licensed; fake vllm, no GPU)."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import sys
import types

from PIL import Image
import pytest

from ocr_serving.rescan import cli, runner
from ocr_serving.rescan.backend import FakeBackend, RawResult, VllmOvisBackend
from ocr_serving.rescan.inproc_backend import InprocVllmBackend

WORKER = Path(runner.__file__).with_name("vllm_worker.py")


class _Out:
    def __init__(self, text):
        self.outputs = [types.SimpleNamespace(text=text, token_ids=list(range(len(text))), finish_reason="stop")]


class FakeLLM:
    instances: list["FakeLLM"] = []

    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.requests: list[tuple[dict, object]] = []
        self.fail_batches = False
        self.fail_marker: tuple[int, int] | None = None  # image size that always fails
        FakeLLM.instances.append(self)

    def get_tokenizer(self):
        return types.SimpleNamespace(apply_chat_template=lambda msgs, **kw: f"TEMPLATE|{msgs[0]['content'][1]['text']}|{sorted(kw.items())}")

    def generate(self, prompts, sampling, use_tqdm=False):
        for p in prompts:
            size = p["multi_modal_data"]["image"][0].size
            if self.fail_marker == size or (self.fail_batches and len(prompts) > 1):
                raise RuntimeError("poison")
        self.requests += [(p, sampling) for p in prompts]
        return [_Out(f"out{p['multi_modal_data']['image'][0].size}") for p in prompts]


class FakeSampling:
    def __init__(self, **kwargs):
        self.kwargs = kwargs

    def __eq__(self, other):
        return isinstance(other, FakeSampling) and self.kwargs == other.kwargs


@pytest.fixture
def fake_vllm(monkeypatch):
    FakeLLM.instances = []
    module = types.ModuleType("vllm")
    module.LLM, module.SamplingParams = FakeLLM, FakeSampling
    monkeypatch.setitem(sys.modules, "vllm", module)
    return module


@pytest.fixture
def model_dir(tmp_path):
    (tmp_path / "model" / "prompts").mkdir(parents=True)
    (tmp_path / "model" / "prompts" / "document_structured.txt").write_text("STRUCT", encoding="utf-8")
    (tmp_path / "model" / "prompts" / "document_markdown.txt").write_text("MARK", encoding="utf-8")
    return tmp_path / "model"


def _images(tmp_path, sizes):
    paths = []
    for i, size in enumerate(sizes):
        path = tmp_path / f"i{i}.png"
        Image.new("RGB", size, "white").save(path)
        paths.append(path)
    return paths


def _worker_requests(fake_vllm, model_dir, images, prompt):
    """Drive the docker worker's ``serve`` against the fake vllm and return the engine requests."""
    spec = importlib.util.spec_from_file_location("vllm_worker_under_test", WORKER)
    worker = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(worker)
    captured = {}

    class Stop(Exception):
        pass

    real_sleep = worker.time.sleep
    jobs = model_dir.parent / f"jobs_{prompt}"
    jobs.mkdir()
    import json

    (jobs / "j.req.json").write_text(json.dumps({"id": "j", "prompt": prompt, "images": [str(p) for p in images]}))

    def stop_after_one(_):
        (jobs / "stop").touch()

    worker.time.sleep = stop_after_one
    import sys as _sys

    _sys.argv = ["w", "--job-dir", str(jobs), "--model", str(model_dir), "--max-num-seqs", "64",
                 "--gpu-memory-utilization", "0.85"]
    try:
        worker.main()
    finally:
        worker.time.sleep = real_sleep
    llm = FakeLLM.instances[-1]
    captured["llm"] = llm
    captured["res"] = json.loads((jobs / "j.res.json").read_text())
    return captured


def test_inproc_requests_equal_docker_worker(tmp_path, fake_vllm, model_dir):
    images = _images(tmp_path, [(100, 80), (50, 60)])
    for prompt in ("document_structured", "markdown"):
        FakeLLM.instances = []
        worker = _worker_requests(fake_vllm, model_dir, images, prompt)
        FakeLLM.instances = []
        backend = InprocVllmBackend(model_dir, gpu_memory_utilization=0.85, max_num_seqs=64)
        results = backend.run(images, prompt)
        mine = FakeLLM.instances[0]
        # ignore the warmup request (first) of each engine
        w_reqs, m_reqs = worker["llm"].requests[1:], mine.requests[1:]
        assert len(m_reqs) == len(images) == len(w_reqs)
        for (wp, ws), (mp, ms) in zip(w_reqs, m_reqs):
            assert wp["prompt"] == mp["prompt"]
            assert wp["mm_processor_kwargs"] == mp["mm_processor_kwargs"]
            assert [i.size for i in wp["multi_modal_data"]["image"]] == [i.size for i in mp["multi_modal_data"]["image"]]
            assert ws == ms
        assert worker["llm"].requests[0][1] == mine.requests[0][1]
        assert worker["llm"].kwargs == mine.kwargs
        assert [(r["text"], r["tokens"]) for r in worker["res"]["results"]] == [(r.text, r.tokens) for r in results]
    kwargs = mine.kwargs
    assert kwargs["gdn_prefill_backend"] == "triton" and kwargs["max_num_seqs"] == 64
    assert kwargs["limit_mm_per_prompt"] == {"image": 2} and kwargs["enforce_eager"] is False
    assert kwargs["gpu_memory_utilization"] == 0.85 and kwargs["tensor_parallel_size"] == 1


def test_inproc_sampling_and_poison_isolation(tmp_path, fake_vllm, model_dir):
    images = _images(tmp_path, [(10, 10), (11, 11), (12, 12)])
    backend = InprocVllmBackend(model_dir)
    with backend:
        llm = FakeLLM.instances[0]
        llm.fail_marker = (11, 11)
        res = backend.run(images, "document_structured")
        assert [r.error is None for r in res] == [True, False, True]
        assert "poison" in res[1].error
        sampling = llm.requests[-1][1]
        assert sampling.kwargs == {"max_tokens": 16384, "temperature": 0.0}
        backend.run(images[:1], "markdown")
        assert llm.requests[-1][1].kwargs == {"max_tokens": 2048, "temperature": 0.0}
        bad = backend.run([tmp_path / "missing.png", images[0]], "markdown")
        assert bad[0].error and bad[1].error is None
    assert backend.started is False


def test_inproc_restart_recreates_engine_and_breaker_uses_it(tmp_path, fake_vllm, model_dir):
    images = _images(tmp_path, [(10, 10)] * 10)
    backend = InprocVllmBackend(model_dir)
    backend.start()
    FakeLLM.instances[0].fail_marker = (10, 10)  # every image errors: > half of 10
    out = runner.call_backend(backend, images, "document_structured")
    assert len(FakeLLM.instances) == 2  # restarted once
    assert FakeLLM.instances[1].fail_marker is None
    assert all(r.error is None for r in out)
    backend.close()


def test_inproc_unknown_prompt_and_empty(model_dir, fake_vllm):
    backend = InprocVllmBackend(model_dir)
    with pytest.raises(ValueError):
        backend.run([Path("x")], "nope")
    assert backend.run([], "markdown") == [] and not FakeLLM.instances


def test_cli_selects_backend(tmp_path, monkeypatch, capsys):
    made = {}

    class StubInproc:
        def __init__(self, model_dir, **kw):
            made["inproc"] = (model_dir, kw)

        def close(self):
            made["closed"] = True

    class StubDocker:
        def __init__(self, work, model_dir, **kw):
            made["docker"] = (work, model_dir, kw)

        def close(self):
            pass

    monkeypatch.setattr("ocr_serving.rescan.inproc_backend.InprocVllmBackend", StubInproc)
    monkeypatch.setattr("ocr_serving.rescan.backend.VllmOvisBackend", StubDocker)
    monkeypatch.setattr(runner, "run", lambda *a, **k: made.update(backend=a[2]) or {"totals": {}, "stopped": None})
    base = ["run", "--manifest", "m.json", "--work", str(tmp_path / "w"), "--source-root", str(tmp_path)]
    assert cli.main(base + ["--backend", "inproc"]) == 2  # --model-dir required
    assert cli.main(base + ["--backend", "inproc", "--model-dir", "M", "--gpu-memory-utilization", "0.85",
                            "--max-num-seqs", "64", "--vllm-cache", "C", "--idle-minutes", "5"]) == 0
    err = capsys.readouterr().err
    assert "--vllm-cache is docker-only" in err and "--idle-minutes is docker-only" in err
    assert isinstance(made["backend"], StubInproc) and made["closed"]
    assert made["inproc"][0] == Path("M")
    assert made["inproc"][1] == {"gpu_memory_utilization": 0.85, "max_num_seqs": 64, "max_model_len": 32768}
    assert "docker" not in made
    made.clear()
    assert cli.main(base + ["--model-dir", "M"]) == 0  # default stays docker
    assert isinstance(made["backend"], StubDocker) and "inproc" not in made
    assert cli.build_parser().parse_args(base).backend == "docker"


def test_main_module_has_guard():
    text = Path(cli.__file__).with_name("__main__.py").read_text()
    assert 'if __name__ == "__main__"' in text


def test_sampling_options_default_unchanged_and_passed_through(tmp_path, fake_vllm, model_dir):
    images = _images(tmp_path, [(10, 10)])
    with InprocVllmBackend(model_dir, repetition_penalty=1.05, frequency_penalty=0.1, max_new_tokens=8000) as b:
        llm = FakeLLM.instances[0]
        b.run(images, "document_structured")
        assert llm.requests[-1][1].kwargs == {
            "max_tokens": 8000, "temperature": 0.0, "repetition_penalty": 1.05, "frequency_penalty": 0.1}
        b.run(images, "markdown")  # probe prompt never gets penalties
        assert llm.requests[-1][1].kwargs == {"max_tokens": 2048, "temperature": 0.0}


def test_docker_command_sampling_flags_only_when_set(tmp_path):
    plain = VllmOvisBackend(tmp_path / "work", tmp_path / "model").build_command()
    assert "--repetition-penalty" not in plain and "--frequency-penalty" not in plain
    cmd = VllmOvisBackend(tmp_path / "work", tmp_path / "model", repetition_penalty=1.05,
                          max_new_tokens=9000).build_command()
    assert cmd[cmd.index("--repetition-penalty") + 1] == "1.05"
    assert cmd[cmd.index("--max-new-tokens") + 1] == "9000" and "--frequency-penalty" not in cmd


def test_worker_sampling_params_from_flags(tmp_path, fake_vllm, model_dir):
    import json as _json

    images = _images(tmp_path, [(10, 10)])
    spec = importlib.util.spec_from_file_location("vllm_worker_sampling", WORKER)
    worker = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(worker)
    jobs = tmp_path / "jobs"
    jobs.mkdir()
    (jobs / "x.req.json").write_text(_json.dumps({"id": "x", "prompt": "document_structured",
                                                  "images": [str(p) for p in images]}))
    FakeLLM.instances = []
    real_sleep = worker.time.sleep
    worker.time.sleep = lambda _: (jobs / "stop").touch()
    import sys as _sys

    _sys.argv = ["w", "--job-dir", str(jobs), "--model", str(model_dir), "--repetition-penalty", "1.1",
                 "--max-new-tokens", "123"]
    try:
        worker.main()
    finally:
        worker.time.sleep = real_sleep
    kw = FakeLLM.instances[0].requests[-1][1].kwargs
    assert kw == {"max_tokens": 123, "temperature": 0.0, "repetition_penalty": 1.1}


def test_cli_sampling_flags_reach_backends(tmp_path, monkeypatch):
    made = {}

    class Stub:
        def __init__(self, *a, **kw):
            made.setdefault("kw", []).append(kw)

        def close(self):
            pass

    monkeypatch.setattr("ocr_serving.rescan.inproc_backend.InprocVllmBackend", Stub)
    monkeypatch.setattr("ocr_serving.rescan.backend.VllmOvisBackend", Stub)
    monkeypatch.setattr(runner, "run", lambda *a, **k: {"totals": {}, "stopped": None})
    base = ["run", "--manifest", "m.json", "--work", str(tmp_path / "w"), "--source-root", str(tmp_path),
            "--model-dir", "M", "--repetition-penalty", "1.05", "--max-tokens", "9000"]
    assert cli.main(base + ["--backend", "inproc"]) == 0
    assert cli.main(base) == 0
    for kw in made["kw"]:
        assert kw["repetition_penalty"] == 1.05 and kw["max_new_tokens"] == 9000 and "frequency_penalty" not in kw


def test_temperature_and_seed_only_when_set(tmp_path, fake_vllm, model_dir):
    images = _images(tmp_path, [(10, 10)])
    with InprocVllmBackend(model_dir, temperature=0.3, seed=7) as b:
        llm = FakeLLM.instances[0]
        b.run(images, "document_structured")
        assert llm.requests[-1][1].kwargs == {"max_tokens": 16384, "temperature": 0.3, "seed": 7}
        b.run(images, "markdown")
        assert llm.requests[-1][1].kwargs == {"max_tokens": 2048, "temperature": 0.0}
    with InprocVllmBackend(model_dir) as b:  # defaults identical to before
        b.run(images, "document_structured")
        assert FakeLLM.instances[-1].requests[-1][1].kwargs == {"max_tokens": 16384, "temperature": 0.0}
    plain = VllmOvisBackend(tmp_path / "work", tmp_path / "model").build_command()
    assert "--temperature" not in plain and "--seed" not in plain
    cmd = VllmOvisBackend(tmp_path / "work", tmp_path / "model", temperature=0.3, seed=7).build_command()
    assert cmd[cmd.index("--temperature") + 1] == "0.3" and cmd[cmd.index("--seed") + 1] == "7"


def test_worker_and_cli_temperature_seed(tmp_path, fake_vllm, model_dir):
    import json as _json
    import sys as _sys

    images = _images(tmp_path, [(10, 10)])
    spec = importlib.util.spec_from_file_location("vllm_worker_temp", WORKER)
    worker = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(worker)
    jobs = tmp_path / "jobs_t"
    jobs.mkdir()
    (jobs / "x.req.json").write_text(_json.dumps({"id": "x", "prompt": "document_structured",
                                                  "images": [str(p) for p in images]}))
    FakeLLM.instances = []
    real_sleep = worker.time.sleep
    worker.time.sleep = lambda _: (jobs / "stop").touch()
    _sys.argv = ["w", "--job-dir", str(jobs), "--model", str(model_dir), "--temperature", "0.2", "--seed", "5"]
    try:
        worker.main()
    finally:
        worker.time.sleep = real_sleep
    assert FakeLLM.instances[0].requests[-1][1].kwargs == {"max_tokens": 16384, "temperature": 0.2, "seed": 5}
    args = cli.build_parser().parse_args(["run", "--manifest", "m", "--work", "w", "--source-root", "s",
                                          "--temperature", "0.2", "--seed", "5"])
    assert cli._sampling_kwargs(args) == {"temperature": 0.2, "seed": 5}
    plain = cli.build_parser().parse_args(["run", "--manifest", "m", "--work", "w", "--source-root", "s"])
    assert cli._sampling_kwargs(plain) == {}
