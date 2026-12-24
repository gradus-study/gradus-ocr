"""In-process vLLM backend for machines without docker (MIT-licensed project file).

``InprocVllmBackend`` creates ``vllm.LLM`` in the current process and implements the same
``OcrBackend`` interface as ``VllmOvisBackend``. Engine arguments, prompts, sampling and the
request layout are a copy of ``vllm_worker.py``; that file runs alone inside a container
(mounted as a single file), so it cannot import this module. The test
``test_inproc_backend.py`` runs both against a fake ``vllm`` and checks the requests are equal.

One process drives one card: choose the device through the environment
(``HIP_VISIBLE_DEVICES`` on Hygon DCU, ``CUDA_VISIBLE_DEVICES`` on NVIDIA) before start.

Failure handling: ``restart()`` drops the engine and builds a new one (the runner's circuit
breaker calls it once per failing batch). If the restart itself raises, the runner stops with
``BackendFailure`` and the CLI exits non-zero; a job wrapper can then re-launch the same
command, which resumes from the work dir. Poison pages are isolated exactly as in the docker
worker: a failing batch is re-run one image at a time and only the failing image errors.
"""

from __future__ import annotations

import gc
import os
from pathlib import Path
import time
from typing import Any

from .backend import PROMPT_MARKDOWN, PROMPT_STRUCTURED, PROMPTS, RawResult

PROMPT_FILES = {PROMPT_STRUCTURED: "document_structured.txt", PROMPT_MARKDOWN: "document_markdown.txt"}
MIN_PIXELS = 448 * 448
MAX_PIXELS = 2880 * 2880


class InprocVllmBackend:
    def __init__(
        self,
        model_dir: Path,
        *,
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
    ) -> None:
        self.model_dir = Path(model_dir)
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
        self.started = False
        self.model: Any = None
        self.tok: Any = None
        self.prompts: dict[str, str] = {}
        self.sampling: dict[str, Any] = {}
        self.stats: dict[str, float] = {"batches": 0, "images": 0, "generate_s": 0.0, "startup_s": 0.0}

    # ------------------------------------------------------------- lifecycle

    def start(self) -> None:
        if self.started:
            return
        for key, value in (("HF_HUB_OFFLINE", "1"), ("VLLM_NO_USAGE_STATS", "1"), ("DO_NOT_TRACK", "1")):
            os.environ.setdefault(key, value)
        began = time.monotonic()
        from PIL import Image
        import vllm

        self.model = vllm.LLM(
            model=str(self.model_dir), tensor_parallel_size=1,
            gpu_memory_utilization=self.gpu_memory_utilization, gdn_prefill_backend="triton",
            limit_mm_per_prompt={"image": 2}, max_model_len=self.max_model_len,
            max_num_batched_tokens=self.max_num_batched_tokens, max_num_seqs=self.max_num_seqs,
            enforce_eager=False,
        )
        self.tok = self.model.get_tokenizer()
        self.prompts = {
            k: (self.model_dir / "prompts" / v).read_text(encoding="utf-8") for k, v in PROMPT_FILES.items()
        }
        structured: dict[str, Any] = {"max_tokens": self.max_new_tokens, "temperature": 0.0}
        if self.repetition_penalty is not None:
            structured["repetition_penalty"] = self.repetition_penalty
        if self.frequency_penalty is not None:
            structured["frequency_penalty"] = self.frequency_penalty
        if self.temperature is not None:
            structured["temperature"] = self.temperature
        if self.seed is not None:
            structured["seed"] = self.seed
        self.sampling = {
            PROMPT_STRUCTURED: vllm.SamplingParams(**structured),
            PROMPT_MARKDOWN: vllm.SamplingParams(max_tokens=self.probe_max_new_tokens, temperature=0.0),
        }
        warm = Image.new("RGB", (600, 600), "white")
        self.model.generate([self._build(warm, PROMPT_STRUCTURED)], self.sampling[PROMPT_STRUCTURED], use_tqdm=False)
        self.started = True
        self.stats["startup_s"] += time.monotonic() - began

    def close(self) -> None:
        model, self.model, self.tok, self.started = self.model, None, None, False
        if model is None:
            return
        try:  # stop the engine core process (best effort; interface differs between versions)
            engine = getattr(model, "llm_engine", None)
            core = getattr(engine, "engine_core", None)
            shutdown = getattr(core, "shutdown", None)
            if callable(shutdown):
                shutdown()
        except Exception:  # noqa: BLE001
            pass
        del model
        gc.collect()
        try:
            import torch

            torch.cuda.empty_cache()
        except Exception:  # noqa: BLE001
            pass

    def restart(self) -> None:
        """Drop the engine and build a new one (circuit breaker of the runner)."""
        self.close()
        self.start()

    def __enter__(self) -> InprocVllmBackend:
        self.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    # --------------------------------------------------------------- request

    def _build(self, img: Any, prompt_name: str) -> dict[str, Any]:
        content = [{"type": "image"}, {"type": "text", "text": self.prompts[prompt_name]}]
        text = self.tok.apply_chat_template(
            [{"role": "user", "content": content}], tokenize=False,
            add_generation_prompt=True, enable_thinking=False,
        )
        return {"prompt": text, "multi_modal_data": {"image": [img.convert("RGB")]},
                "mm_processor_kwargs": {"images_kwargs": {"min_pixels": MIN_PIXELS, "max_pixels": MAX_PIXELS}}}

    @staticmethod
    def _row(out: Any) -> RawResult:
        o = out.outputs[0]
        return RawResult(text=o.text, tokens=len(o.token_ids), error=None)

    def run(self, images: list[Path], prompt: str) -> list[RawResult]:
        if prompt not in PROMPTS:
            raise ValueError(f"unknown prompt: {prompt!r}")
        if not images:
            return []
        self.start()
        from PIL import Image

        results: list[RawResult | None] = [None] * len(images)
        loaded: list[tuple[int, Any]] = []
        for i, path in enumerate(images):
            try:
                loaded.append((i, Image.open(path).convert("RGB")))
            except Exception as ex:  # noqa: BLE001 - unreadable image
                results[i] = RawResult(text="", tokens=0, error=repr(ex))
        began = time.time()
        if loaded:
            sampling = self.sampling[prompt]
            try:
                outs = self.model.generate([self._build(im, prompt) for _, im in loaded], sampling, use_tqdm=False)
                for (i, _), out in zip(loaded, outs):
                    results[i] = self._row(out)
            except Exception:  # noqa: BLE001
                for i, im in loaded:  # isolate the failing image
                    try:
                        results[i] = self._row(self.model.generate([self._build(im, prompt)], sampling, use_tqdm=False)[0])
                    except Exception as ex:  # noqa: BLE001
                        results[i] = RawResult(text="", tokens=0, error=repr(ex))
        self.stats["batches"] += 1
        self.stats["images"] += len(images)
        self.stats["generate_s"] += time.time() - began
        return results  # type: ignore[return-value]
