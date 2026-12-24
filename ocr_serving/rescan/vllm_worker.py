"""Runs INSIDE the vLLM 0.22.1 container (MIT-licensed project file).

Loads OvisOCR3 once, then serves batches from a job directory:
``<id>.req.json`` ``{"id","prompt","images":[container paths]}`` in,
``<id>.res.json`` ``{"results":[{"text","tokens","finish_reason","error"}],"generate_s"}`` out.
Touches ``ready`` after warmup; exits when ``stop`` appears. Settings follow the M0
runs (greedy, gdn_prefill_backend=triton, document_structured prompt).
"""

import argparse
import json
import pathlib
import time

from PIL import Image
from vllm import LLM, SamplingParams

PROMPT_FILES = {"document_structured": "document_structured.txt", "markdown": "document_markdown.txt"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--job-dir", required=True)
    ap.add_argument("--model", default="/model")
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.5)
    ap.add_argument("--max-num-seqs", type=int, default=32)
    ap.add_argument("--max-model-len", type=int, default=32768)
    ap.add_argument("--max-num-batched-tokens", type=int, default=8192)
    ap.add_argument("--max-new-tokens", type=int, default=16384)
    ap.add_argument("--repetition-penalty", type=float, default=None,
                    help="structured prompt only; default: not set (M0 greedy)")
    ap.add_argument("--temperature", type=float, default=None, help="structured prompt only; default 0.0 (greedy)")
    ap.add_argument("--seed", type=int, default=None, help="structured prompt only; default: no seed")
    ap.add_argument("--frequency-penalty", type=float, default=None, help="structured prompt only; default: not set")
    ap.add_argument("--probe-max-new-tokens", type=int, default=2048)
    ap.add_argument("--idle-minutes", type=float, default=60.0)
    args = ap.parse_args()
    jobs = pathlib.Path(args.job_dir)
    model_dir = pathlib.Path(args.model)

    model = LLM(
        model=str(model_dir), tensor_parallel_size=1,
        gpu_memory_utilization=args.gpu_memory_utilization, gdn_prefill_backend="triton",
        limit_mm_per_prompt={"image": 2}, max_model_len=args.max_model_len,
        max_num_batched_tokens=args.max_num_batched_tokens, max_num_seqs=args.max_num_seqs,
        enforce_eager=False,
    )
    tok = model.get_tokenizer()
    prompts = {k: (model_dir / "prompts" / v).read_text(encoding="utf-8") for k, v in PROMPT_FILES.items()}
    structured = {"max_tokens": args.max_new_tokens, "temperature": 0.0}
    if args.repetition_penalty is not None:
        structured["repetition_penalty"] = args.repetition_penalty
    if args.frequency_penalty is not None:
        structured["frequency_penalty"] = args.frequency_penalty
    if args.temperature is not None:
        structured["temperature"] = args.temperature
    if args.seed is not None:
        structured["seed"] = args.seed
    sampling = {
        "document_structured": SamplingParams(**structured),
        "markdown": SamplingParams(max_tokens=args.probe_max_new_tokens, temperature=0.0),
    }

    def build(img, prompt_name):
        content = [{"type": "image"}, {"type": "text", "text": prompts[prompt_name]}]
        text = tok.apply_chat_template([{"role": "user", "content": content}], tokenize=False,
                                       add_generation_prompt=True, enable_thinking=False)
        return {"prompt": text, "multi_modal_data": {"image": [img.convert("RGB")]},
                "mm_processor_kwargs": {"images_kwargs": {"min_pixels": 448 * 448, "max_pixels": 2880 * 2880}}}

    def row(out):
        o = out.outputs[0]
        return {"text": o.text, "tokens": len(o.token_ids), "finish_reason": o.finish_reason, "error": None}

    def serve(req):
        name = req["prompt"]
        results = [None] * len(req["images"])
        loaded = []
        for i, path in enumerate(req["images"]):
            try:
                loaded.append((i, Image.open(path).convert("RGB")))
            except Exception as ex:  # unreadable image
                results[i] = {"text": "", "tokens": 0, "finish_reason": "error", "error": repr(ex)}
        began = time.time()
        if loaded:
            try:
                outs = model.generate([build(im, name) for _, im in loaded], sampling[name], use_tqdm=False)
                for (i, _), out in zip(loaded, outs):
                    results[i] = row(out)
            except Exception:
                for i, im in loaded:  # isolate the failing image
                    try:
                        results[i] = row(model.generate([build(im, name)], sampling[name], use_tqdm=False)[0])
                    except Exception as ex:
                        results[i] = {"text": "", "tokens": 0, "finish_reason": "error", "error": repr(ex)}
        return {"results": results, "generate_s": time.time() - began}

    warm = Image.new("RGB", (600, 600), "white")
    model.generate([build(warm, "document_structured")], sampling["document_structured"], use_tqdm=False)
    (jobs / "ready").touch()
    last_work = time.time()
    while not (jobs / "stop").exists():
        pending = sorted(jobs.glob("*.req.json"))
        if not pending:
            beat = jobs / "heartbeat"
            if time.time() - last_work > args.idle_minutes * 60:
                break  # idle too long
            if beat.exists() and time.time() - beat.stat().st_mtime > 300:
                break  # the host stopped beating: it is gone
            time.sleep(0.5)
            continue
        req_path = pending[0]
        req = json.loads(req_path.read_text(encoding="utf-8"))
        payload = serve(req)
        tmp = jobs / f"{req['id']}.res.tmp"
        tmp.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        tmp.rename(jobs / f"{req['id']}.res.json")
        req_path.unlink()
        last_work = time.time()


if __name__ == "__main__":
    main()
