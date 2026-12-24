"""OvisOCR3 on Modal for ``rescan structfix`` (MIT-licensed project file).

Run by ``structfix.ovis_modal`` in an interpreter that has ``modal`` installed (not the project venv):

  <modal python> structfix_modal.py JOBS.json OUT.json

``JOBS.json``: ``{"prompts": {name: text}, "chunk", "jobs": [{"key", "png" (base64), "prompt" (a name),
"max_tokens", "repetition_penalty" (or null)}]}``. Runs on L40S
with the image ``vllm/vllm-openai:v0.22.1`` and the volume ``ovis-weights``, greedy decoding. Credentials come from the local Modal configuration; nothing here reads or prints them.
"""

import base64
import json
import sys
import time

import modal

MODEL_DIR = "/weights/OvisOCR3"
app = modal.App("rescan-structfix-ovis")
weights = modal.Volume.from_name("ovis-weights", create_if_missing=False)
cache = modal.Volume.from_name("ovis-cache", create_if_missing=True)
image = (modal.Image.from_registry("vllm/vllm-openai:v0.22.1").entrypoint([])
         .run_commands("which python3 && (which python || ln -s $(which python3) /usr/local/bin/python); python --version")
         .pip_install("pillow", "huggingface_hub")  # unpinned; a change here rebuilds the cached image layers
         .env({"VLLM_CACHE_ROOT": "/cache/vllm", "TRITON_CACHE_DIR": "/cache/triton",
               "TORCHINDUCTOR_CACHE_DIR": "/cache/inductor", "VLLM_NO_USAGE_STATS": "1", "HF_HUB_OFFLINE": "1",
               "PYTHONUNBUFFERED": "1"}))
_S = {"llm": None, "tok": None}


def _init() -> float:
    if _S["llm"] is not None:
        return 0.0
    import vllm

    t = time.time()
    _S["llm"] = vllm.LLM(model=MODEL_DIR, tensor_parallel_size=1, gpu_memory_utilization=0.85,
                         gdn_prefill_backend="triton", limit_mm_per_prompt={"image": 2}, max_model_len=32768,
                         max_num_batched_tokens=8192, max_num_seqs=64, enforce_eager=False)
    _S["tok"] = _S["llm"].get_tokenizer()
    try:
        cache.commit()
    except Exception as exc:  # noqa: BLE001
        print("cache commit failed", exc)
    return time.time() - t


@app.function(image=image, gpu="L40S", volumes={"/weights": weights, "/cache": cache}, timeout=3000,
              scaledown_window=5, cpu=4, memory=16384, max_containers=1)
def run_batch(jobs: list, prompts: dict) -> dict:
    import io

    from PIL import Image
    import vllm

    init = _init()
    params, reqs = [], []
    for j in jobs:
        img = Image.open(io.BytesIO(base64.b64decode(j["png"]))).convert("RGB")
        content = [{"type": "image"}, {"type": "text", "text": prompts[j["prompt"]]}]
        extra = {"repetition_penalty": j["repetition_penalty"]} if j.get("repetition_penalty") else {}
        params.append(vllm.SamplingParams(max_tokens=int(j["max_tokens"]), temperature=0.0, **extra))
        text = _S["tok"].apply_chat_template([{"role": "user", "content": content}], tokenize=False,
                                             add_generation_prompt=True, enable_thinking=False)
        reqs.append({"prompt": text, "multi_modal_data": {"image": [img]},
                     "mm_processor_kwargs": {"images_kwargs": {"min_pixels": 448 * 448, "max_pixels": 2880 * 2880}}})
    t0 = time.time()
    outs = _S["llm"].generate(reqs, params, use_tqdm=False)
    res = {}
    for j, out in zip(jobs, outs):
        o = out.outputs[0]
        res[j["key"]] = {"text": o.text, "tokens": len(o.token_ids), "finish": o.finish_reason}
    return {"res": res, "init_s": init, "gen_s": time.time() - t0, "n": len(jobs)}


def main(inp: str, out: str) -> None:
    spec = json.loads(open(inp).read())
    jobs, chunk = spec["jobs"], int(spec.get("chunk", 80))
    chunks = [jobs[i:i + chunk] for i in range(0, len(jobs), chunk)]
    res, meta = {}, {"chunks": []}
    t0 = time.time()
    with modal.enable_output(), app.run():
        for r in run_batch.map(chunks, kwargs={"prompts": spec["prompts"]}, order_outputs=False):
            res.update(r["res"])
            meta["chunks"].append({k: r[k] for k in ("init_s", "gen_s", "n")})
    meta["wall_s"] = time.time() - t0
    with open(out, "w") as fh:
        json.dump({"res": res, "meta": meta}, fh)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
