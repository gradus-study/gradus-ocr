"""Command line for the re-scan runner (MIT-licensed project file).

  python -m ocr_serving.rescan_local stage --inventory INV.json --source-root DIR [--root DIR ...] [--dry-run]
  python -m ocr_serving.rescan_local manifest --inventory INV.json --source-root DIR --out MANIFEST.json
  python -m ocr_serving.rescan_local run --manifest M.json --work DIR --source-root DIR [--only SHA]
        [--limit N] [--dry-run] [--batch-size 256] [--cache-root DIR] [--force-import]
        [--retry-failed] [--probe-rotation] [--assemble-workers N]
        [--backend docker|inproc] [--model-dir DIR --vllm-cache DIR [--gpu-memory-utilization 0.5]
         [--max-num-seqs 32] [--max-model-len 32768] [--idle-minutes 60] | --fake]
        [--repetition-penalty X] [--frequency-penalty X] [--max-tokens N]
        [--temperature T] [--seed N]
        [--retry-repaired] [--ignore-retry-cap]
  python -m ocr_serving.rescan_local assemble-only --manifest M.json --work DIR --source-root DIR [--only SHA] [--workers N]
  python -m ocr_serving.rescan_local repair --work DIR [--only SHA16] [--dry-run]
  python -m ocr_serving.rescan_local structfix --manifest M.json --work DIR --source-root DIR [--only SHA16,...]
        [--engines mineru,ovis] [--rounds 1|2] [--dry-run] [--force] [--limit N] [--env-file .env]
        [--modal-python PY --ovis-prompts PROMPT_DIR] [--max-cost 1.0]
  python -m ocr_serving.rescan_local split --manifest M.json --work W --parts a:1,b:1.13 --out-dir D [--source-root DIR]
  python -m ocr_serving.rescan_local merge --from W2 --into W [--force]

``repair`` and ``assemble-only`` must not run concurrently with ``run`` on the same work dir. ``run`` does
not salvage by itself: after a failed re-OCR, run ``repair`` again. Each page is re-OCR'd at most twice
(``raw["retries"]``) unless ``--ignore-retry-cap``.

``structfix`` crop re-recognises the severe structure-check formulas of assembled born-digital books
and stores the candidates under ``<book>/raw/vendor/structfix/``; run ``assemble-only`` afterwards to apply them.

``--backend inproc`` runs vLLM inside this process (no docker; one process per card, chosen with
HIP_VISIBLE_DEVICES / CUDA_VISIBLE_DEVICES); ``--vllm-cache`` and ``--idle-minutes`` are docker-only.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import signal
import sys


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="rescan")
    sub = ap.add_subparsers(dest="command", required=True)
    st = sub.add_parser("stage", help="copy the PDFs of LOCAL_PDF/MINERU_ORIGIN_PDF/DOWNLOADS rows into source_root/staged")
    st.add_argument("--inventory", required=True, type=Path)
    st.add_argument("--source-root", required=True, type=Path)
    st.add_argument("--root", action="append", type=Path, dest="roots",
                    help="where to look for true originals of *_origin.pdf (repeatable; default: none, keep the _origin file)")
    st.add_argument("--dry-run", action="store_true", help="copy nothing; print the summary")
    st.add_argument("--summary-out", type=Path)
    m = sub.add_parser("manifest", help="build rescan_manifest.json")
    m.add_argument("--inventory", required=True, type=Path)
    m.add_argument("--source-root", required=True, type=Path)
    m.add_argument("--out", required=True, type=Path)
    r = sub.add_parser("run", help="plan, OCR and import")
    r.add_argument("--manifest", required=True, type=Path)
    r.add_argument("--work", required=True, type=Path)
    r.add_argument("--source-root", required=True, type=Path)
    r.add_argument("--only")
    r.add_argument("--limit", type=int)
    r.add_argument("--dry-run", action="store_true")
    r.add_argument("--batch-size", type=int, default=256)
    r.add_argument("--cache-root", type=Path, help="import into this parse cache (default: no import)")
    r.add_argument("--force-import", action="store_true", help="replace existing cache entries (clears tm_blocks)")
    r.add_argument("--retry-failed", action="store_true")
    r.add_argument("--probe-rotation", action="store_true", help="probe each scanned book's rotation (default off)")
    r.add_argument("--assemble-workers", type=int, default=1,
                   help="worker processes assembling finished books while the GPU runs (0 = inline)")
    r.add_argument("--backend", choices=("docker", "inproc"), default="docker",
                   help="docker: podman vLLM container (default); inproc: vLLM in this process")
    r.add_argument("--model-dir", type=Path, help="OvisOCR3 weights (mounted read-only)")
    r.add_argument("--vllm-cache", type=Path, help="persistent vLLM/triton compile cache")
    r.add_argument("--gpu-memory-utilization", type=float, default=0.5)
    r.add_argument("--max-num-seqs", type=int, default=32)
    r.add_argument("--max-model-len", type=int, default=32768)
    r.add_argument("--idle-minutes", type=float, default=60.0)
    r.add_argument("--repetition-penalty", type=float, default=None,
                   help="sampling repetition_penalty for the structured prompt (default: unset, greedy as before)")
    r.add_argument("--frequency-penalty", type=float, default=None,
                   help="sampling frequency_penalty for the structured prompt (default: unset)")
    r.add_argument("--temperature", type=float, default=None,
                   help="sampling temperature for the structured prompt (default: unset = 0.0 greedy)")
    r.add_argument("--seed", type=int, default=None, help="sampling seed for the structured prompt (default: none)")
    r.add_argument("--max-tokens", type=int, default=None,
                   help="max new tokens per page for the structured prompt (default 16384)")
    r.add_argument("--retry-repaired", action="store_true",
                   help="also re-OCR salvaged pages flagged lossy (truncated / dropped elements)")
    r.add_argument("--ignore-retry-cap", action="store_true",
                   help="re-OCR pages that already used their 2 recorded retries (raw[\"retries\"])")
    r.add_argument("--fake", action="store_true", help="use the fake backend (smoke wiring only)")
    ao = sub.add_parser("assemble-only", help="(re)assemble books from existing raw pages; never starts a backend")
    ao.add_argument("--manifest", required=True, type=Path)
    ao.add_argument("--work", required=True, type=Path)
    ao.add_argument("--source-root", required=True, type=Path)
    ao.add_argument("--only")
    ao.add_argument("--cache-root", type=Path)
    ao.add_argument("--force-import", action="store_true")
    ao.add_argument("--workers", type=int, default=0, help="worker processes (0 = inline)")
    rp = sub.add_parser("repair", help="salvage failed raw pages (lenient JSON parse, truncation cut)")
    rp.add_argument("--work", required=True, type=Path)
    rp.add_argument("--only", help="sha16 prefix")
    rp.add_argument("--dry-run", action="store_true", help="write nothing; print counts per error class")
    sf = sub.add_parser("structfix", help="crop re-recognition of severe structure-check formulas (offline step)")
    sf.add_argument("--manifest", required=True, type=Path)
    sf.add_argument("--work", required=True, type=Path)
    sf.add_argument("--source-root", required=True, type=Path)
    sf.add_argument("--only", help="comma-separated sha16 prefixes")
    sf.add_argument("--engines", default="mineru,ovis", help="comma-separated: mineru, ovis")
    sf.add_argument("--dry-run", action="store_true", help="count items and estimate the Modal cost; call nothing")
    sf.add_argument("--force", action="store_true", help="re-recognise items that already have stored results")
    sf.add_argument("--limit", type=int)
    sf.add_argument("--env-file", type=Path, help="file with MINERU_API_KEY=... (read at run time, never logged)")
    sf.add_argument("--modal-python", type=Path, help="interpreter with the modal package (ovis engine)")
    sf.add_argument("--ovis-prompts", type=Path,
                    help="OvisOCR3 prompt dir with formula_recognition.txt and document_structured.txt (ovis engine)")
    sf.add_argument("--rounds", type=int, choices=(1, 2), default=2, help="structfix rounds (at most 2)")
    sf.add_argument("--max-cost", type=float, default=1.0, help="refuse when the Modal estimate exceeds this (USD)")
    sp = sub.add_parser("split", help="split the remaining books into weighted sub-manifests")
    sp.add_argument("--manifest", required=True, type=Path)
    sp.add_argument("--work", required=True, type=Path, help="current work dir (read only)")
    sp.add_argument("--parts", required=True, help="name1:weight1,name2:weight2,...")
    sp.add_argument("--out-dir", required=True, type=Path)
    sp.add_argument("--source-root", type=Path,
                    help="needed to plan books without a plan.json in the work dir")
    sp.add_argument("--keep-local", help="part that takes the books already in progress (default: the first part)")
    sp.add_argument("--allow-live", action="store_true",
                    help="split although the work dir looks live (preview only; run the real split after the local run stops)")
    mg = sub.add_parser("merge", help="copy finished books of a part's work dir into the main work dir")
    mg.add_argument("--from", required=True, type=Path, dest="source")
    mg.add_argument("--into", required=True, type=Path, dest="dest")
    mg.add_argument("--force", action="store_true", help="overwrite books that already exist in the target")
    return ap


def _term(signum: int, frame: object) -> None:
    raise SystemExit(128 + signum)


def _sampling_kwargs(args: argparse.Namespace) -> dict:
    """Only the sampling options the user set, so defaults stay exactly as before."""
    out: dict = {}
    if args.repetition_penalty is not None:
        out["repetition_penalty"] = args.repetition_penalty
    if args.frequency_penalty is not None:
        out["frequency_penalty"] = args.frequency_penalty
    if args.temperature is not None:
        out["temperature"] = args.temperature
    if args.seed is not None:
        out["seed"] = args.seed
    if args.max_tokens is not None:
        out["max_new_tokens"] = args.max_tokens
    return out


def make_backend(args: argparse.Namespace):
    """The real OCR backend chosen by ``--backend``."""
    extra = _sampling_kwargs(args)
    if args.backend == "inproc":
        from .inproc_backend import InprocVllmBackend

        if args.vllm_cache is not None:
            print("warning: --vllm-cache is docker-only and ignored with --backend inproc", file=sys.stderr)
        if args.idle_minutes != 60.0:
            print("warning: --idle-minutes is docker-only and ignored with --backend inproc", file=sys.stderr)
        return InprocVllmBackend(
            args.model_dir, gpu_memory_utilization=args.gpu_memory_utilization,
            max_num_seqs=args.max_num_seqs, max_model_len=args.max_model_len,
            **extra,
        )
    from .backend import VllmOvisBackend

    return VllmOvisBackend(
        args.work, args.model_dir, cache_dir=args.vllm_cache,
        gpu_memory_utilization=args.gpu_memory_utilization, max_num_seqs=args.max_num_seqs,
        max_model_len=args.max_model_len, idle_minutes=args.idle_minutes, **extra,
    )


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "stage":
        from .stage import stage

        result = stage(args.inventory, args.source_root, roots=args.roots or [], dry_run=args.dry_run)
        text = json.dumps({"dry_run": result["dry_run"], **result["summary"]}, ensure_ascii=False, indent=1)
        if args.summary_out:
            args.summary_out.write_text(text, encoding="utf-8")
        print(text)
        return 0
    if args.command == "manifest":
        from .manifest import build_manifest

        manifest = build_manifest(args.inventory, args.source_root, args.out)
        kinds: dict[str, int] = {}
        for entry in manifest["entries"]:
            kinds[entry["kind"]] = kinds.get(entry["kind"], 0) + 1
        print(json.dumps({"entries": len(manifest["entries"]), "kinds": kinds,
                          "unresolved": len(manifest["unresolved"]),
                          "unmatched_tlf": len(manifest["unmatched_tlf"])}, ensure_ascii=False))
        return 0
    if args.command == "repair":
        from .repair import repair_work

        print(json.dumps(repair_work(args.work, dry_run=args.dry_run, only=args.only), ensure_ascii=False, indent=1))
        return 0
    if args.command == "assemble-only":
        from .reassemble import assemble_only

        result = assemble_only(args.manifest, args.work, source_root=args.source_root, only=args.only,
                               cache_root=args.cache_root, force_import=args.force_import, workers=args.workers,
                               progress=print)
        print(json.dumps(result["counts"], ensure_ascii=False))
        if result["errors"] or result["no_plan"]:
            return 1
        return 2 if result["missing_raw"] else 0  # 2: only unfinished books (raw pages missing), not an error
    if args.command == "structfix":
        from .structfix import structfix

        engines = tuple(e for e in args.engines.split(",") if e)
        if not set(engines) <= {"mineru", "ovis"}:
            print(f"unknown engine in {args.engines!r}", file=sys.stderr)
            return 2
        try:
            result = structfix(args.manifest, args.work, args.source_root, only=args.only, engines=engines,
                               dry_run=args.dry_run, force=args.force, limit=args.limit, env_file=args.env_file,
                               modal_python=args.modal_python, ovis_prompts=args.ovis_prompts, max_cost=args.max_cost,
                               rounds=args.rounds)
        except RuntimeError as exc:
            print(f"structfix refused: {exc}", file=sys.stderr)
            return 2
        print(json.dumps(result, ensure_ascii=False, indent=1))
        return 0
    if args.command == "split":
        from .split import parse_parts, split_manifest

        try:
            summary = split_manifest(args.manifest, args.work, parse_parts(args.parts), args.out_dir,
                                     source_root=args.source_root, keep_local=args.keep_local,
                                     allow_live=args.allow_live)
        except (RuntimeError, ValueError) as exc:
            print(f"split refused: {exc}", file=sys.stderr)
            return 2
        print(json.dumps(summary, ensure_ascii=False, indent=1))
        return 0
    if args.command == "merge":
        from .split import merge_work

        result = merge_work(args.source, args.dest, force=args.force)
        print(json.dumps(result, ensure_ascii=False, indent=1))
        return 1 if (result["refused"] or result["refused_in_progress"] or result["invalid"]) else 0
    from .backend import FakeBackend
    from .runner import run

    if args.fake and args.cache_root:
        print("--fake with --cache-root is refused: fake output must never reach a parse cache", file=sys.stderr)
        return 2
    if not args.cache_root and not args.dry_run:
        print("warning: no --cache-root, so results stay in the work dir and are NOT imported", file=sys.stderr)
    signal.signal(signal.SIGTERM, _term)
    common = dict(
        source_root=args.source_root, only=args.only, limit=args.limit, batch_size=args.batch_size,
        cache_root=args.cache_root, retry_failed=args.retry_failed, probe_rotation=args.probe_rotation,
        force_import=args.force_import, assemble_workers=args.assemble_workers, progress=print,
        retry_repaired=args.retry_repaired, ignore_retry_cap=args.ignore_retry_cap,
    )
    if args.fake or args.dry_run:
        report = run(args.manifest, args.work, FakeBackend(), dry_run=args.dry_run, **common)
    else:
        if args.model_dir is None:
            print("--model-dir is required for the vLLM backend", file=sys.stderr)
            return 2
        backend = make_backend(args)
        try:
            report = run(args.manifest, args.work, backend, dry_run=False, **common)
        finally:
            backend.close()
    print(json.dumps(report["totals"], ensure_ascii=False))
    return 1 if report.get("stopped") else 0


if __name__ == "__main__":
    raise SystemExit(main())
