"""Command line: ``plan`` (offline estimate), ``run`` (estimate-only unless ``--go``) and ``cleanup``.

Exit codes: 0 ok; 1 other error or nothing succeeded; 2 bad arguments, duplicate PDFs, bad ``--out`` or a failed
preflight; 3 cost refusal (estimate or worst case); 4 partial (some books or calls failed, the rest were written).
``modal`` is imported only after the cost guard, the ``--out`` check and the preflight have passed.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from . import calibration, config, contract, modal_backend
from .backend import MockBackend, run_calls
from .plan import (CostRefused, PdfItem, batch_pdfs, check_max_usd, check_run_id, check_unique, estimate, guard,
                   items_from_paths, timeout_for, worst_case_usd)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="ocr_serving", description="Batch OCR on Modal L40S (plan / run).")
    sub = parser.add_subparsers(dest="command", required=True)

    def common(p: argparse.ArgumentParser) -> None:
        p.add_argument("pdfs", nargs="+", type=Path, metavar="PDF")
        p.add_argument("--max-usd", type=float, default=config.MAX_USD_DEFAULT,
                       help=f"cost cap per invocation (default {config.MAX_USD_DEFAULT:.2f})")
        p.add_argument("--max-usd-worst", type=float, default=config.MAX_USD_WORST_DEFAULT,
                       help="cap on the worst case: every call running to its timeout")
        p.add_argument("--max-pages-per-call", type=int, default=config.MAX_PAGES_PER_CALL_DEFAULT)
        p.add_argument("--timeout-s", type=int, default=None,
                       help=f"override the per-call timeout (capped at {config.TIMEOUT_S_CAP})")
        p.add_argument("--calibration", type=Path, default=None,
                       help="optional JSON file of measured init/per-page seconds; plan uses the larger of the "
                            "recent measured cold init and the default (written after each run)")
        mode = p.add_mutually_exclusive_group()
        mode.add_argument("--cold-start", dest="cold_start", action="store_true", default=True,
                          help="estimate with a cold start (default)")
        mode.add_argument("--warm", dest="cold_start", action="store_false",
                          help="estimate with a warm compile cache")

    plan_p = sub.add_parser("plan", help="batch and estimate only; no modal, no network")
    common(plan_p)
    run_p = sub.add_parser("run", help="same as plan unless --go is given")
    common(run_p)
    run_p.add_argument("--go", action="store_true", help="really run on Modal")
    run_p.add_argument("--max-containers", type=int, default=config.MAX_CONTAINERS_DEFAULT)
    run_p.add_argument("--out", type=Path, default=contract.OUTPUTS_DIR,
                       help="output directory (default: git-ignored outputs/ in the repository)")
    clean_p = sub.add_parser("cleanup", help="remove <run_id>/ from the source volume (dry run unless --go)")
    clean_p.add_argument("--run-id", required=True)
    clean_p.add_argument("--go", action="store_true")
    return parser


def _report(calls, est, args, max_usd: float) -> dict:
    timeouts = [timeout_for(c, cold_start=args.cold_start, override=args.timeout_s) for c in calls]
    worst = worst_case_usd(calls, cold_start=args.cold_start, override=args.timeout_s)
    return {
        "gpu": config.GPU_TYPE, "dt_commit": config.DT_COMMIT, "calls": est.calls, "pages": est.pages,
        "gpu_seconds": round(est.gpu_seconds, 3), "usd": round(est.usd, 6), "cold_start": est.cold_start,
        "max_usd": max_usd, "within_cap": est.usd <= max_usd,
        "timeouts_s": timeouts, "worst_case_usd": round(worst, 6), "max_usd_worst": args.max_usd_worst,
        "within_worst_cap": worst <= args.max_usd_worst,
        "batches": [[{"name": i.name, "pages": i.page_count} for i in call] for call in calls],
    }


def _preflight() -> str | None:
    """Validate a MockBackend result through the full validate path and import modal, in this very
    interpreter, before any Modal object exists. Returns a problem text or ``None``."""
    try:
        item = PdfItem("preflight.pdf", "0" * 64, 2)
        result = MockBackend().run_call([item], {})
        problems = contract.validate_batch_result(result, expected=[item])
        problems += contract.check_fingerprint(result, config.DT_CODE_FINGERPRINT)
        if problems:
            return "; ".join(problems)[:300]
        import modal  # noqa: F401 - import check only
    except Exception as exc:  # noqa: BLE001
        return f"{type(exc).__name__}: {exc}"[:300]
    return None


def _write_book(entry_dir: Path, book: dict, name: str | None) -> None:
    contract._atomic_write_json(entry_dir / "ocr_pages.json", book["ocr_pages"])
    status = {"name": name, **book["status"]} if name else dict(book["status"])
    contract._atomic_write_json(entry_dir / "status.json", status)


def _collect(outcomes: list[dict], run_dir: Path, names: dict[str, str]) -> tuple[dict, list[dict]]:
    summary = {"books": 0, "pages": 0, "failed_pages": 0}
    failures: list[dict] = []
    for outcome in outcomes:
        failures.extend(outcome["failures"])
        if outcome["result"] is None:
            for item in outcome["items"]:
                failures.append({"sha256": item.sha256, "stage": "call", "error": outcome["error"] or "no result"})
            continue
        result = outcome["result"]
        failures.extend(result["failures"])
        try:
            dirs = contract.materialize(result, run_dir)
            for book in result["books"]:
                _write_book(dirs[book["sha256"]], book, names.get(book["sha256"]))
                summary["books"] += 1
                summary["pages"] += book["status"]["pages"]
                summary["failed_pages"] += book["status"]["failed_pages"]
        except Exception as exc:  # noqa: BLE001 - the quarantined raw result still holds everything
            for item in outcome["items"]:
                failures.append({"sha256": item.sha256, "stage": "write", "error": f"{type(exc).__name__}"[:300]})
    summary["failures"] = len(failures)
    return summary, failures


def main(argv: list[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    if args.command == "cleanup":
        try:
            check_run_id(args.run_id)
        except ValueError as exc:
            parser.error(str(exc))
        if not args.go:
            print(json.dumps({"dry_run": True, "volume": config.VOLUME_SRC, "would_remove": f"{args.run_id}/"}))
            return 0
        try:
            modal_backend.cleanup_run(args.run_id)
        except Exception as exc:  # noqa: BLE001
            print(f"error: {type(exc).__name__}", file=sys.stderr)
            return 1
        print(json.dumps({"removed": f"{args.run_id}/"}))
        return 0
    try:
        max_usd = check_max_usd(args.max_usd)
        check_max_usd(args.max_usd_worst)
    except ValueError as exc:
        parser.error(str(exc))
    if not 1 <= args.max_pages_per_call <= config.MAX_PAGES_PER_CALL_CAP:
        parser.error(f"--max-pages-per-call must be in [1, {config.MAX_PAGES_PER_CALL_CAP}]")
    if args.timeout_s is not None and args.timeout_s < 1:
        parser.error("--timeout-s must be a positive integer")
    if args.command == "run" and not 1 <= args.max_containers <= config.MAX_CONTAINERS_CAP:
        parser.error(f"--max-containers must be in [1, {config.MAX_CONTAINERS_CAP}]")
    try:
        items = items_from_paths(args.pdfs)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    try:
        check_unique(items)
    except ValueError as exc:
        parser.error(str(exc))
    try:
        calls = batch_pdfs(items, args.max_pages_per_call)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    est = estimate(calls, cold_start=args.cold_start, cold_init_s=calibration.recent_cold_init(args.calibration))
    report = _report(calls, est, args, max_usd)
    if args.command == "plan" or not args.go:
        print(json.dumps(report, indent=1))
        return 0
    try:
        guard(est, max_usd)
        if not report["within_worst_cap"]:
            raise CostRefused(f"worst case ${report['worst_case_usd']:.4f} exceeds --max-usd-worst")
    except CostRefused as exc:
        print(f"refused: {exc}", file=sys.stderr)
        return 3
    try:
        out = contract.check_destination(args.out)
    except ValueError as exc:
        parser.error(str(exc))
    problem = _preflight()
    if problem:
        print(f"preflight failed: {problem}", file=sys.stderr)
        return 2
    run_id = modal_backend.new_run_id()
    run_dir = out / run_id
    (run_dir / "raw").mkdir(parents=True, exist_ok=False)
    sources = {item.sha256: path for item, path in zip(items, args.pdfs)}
    names = {item.sha256: item.name for item in items}

    def quarantine(number: int, raw: object) -> None:
        contract._atomic_write_json(run_dir / "raw" / f"call{number:03d}.json", raw)

    try:
        with modal_backend.ModalBackend(run_id=run_id, cold_start=args.cold_start,
                                        timeout_s=args.timeout_s) as backend:
            outcomes = run_calls(calls, sources, backend, max_workers=args.max_containers, on_raw=quarantine)
    except Exception as exc:  # noqa: BLE001 - nothing was returned
        print(f"error: {type(exc).__name__}: {exc}"[:400], file=sys.stderr)
        return 1
    summary, failures = _collect(outcomes, run_dir, names)
    results = [o["result"] for o in outcomes if o["result"] is not None]
    actual_s = sum(float((r.get("timing") or {}).get("gpu_s") or 0.0) for r in results)
    summary.update({"estimate_usd": round(est.usd, 6), "actual_gpu_s": round(actual_s, 2),
                    "actual_usd": round(actual_s * config.PRICE_PER_GPU_S, 6),
                    "init_s": [(r.get("timing") or {}).get("init_s") for r in results],
                    "cold_start": [(r.get("timing") or {}).get("cold_start") for r in results],
                    "over_cap": actual_s * config.PRICE_PER_GPU_S > max_usd})
    if summary["over_cap"]:
        print(f"warning: actual cost ${summary['actual_usd']:.4f} exceeded --max-usd {max_usd}", file=sys.stderr)
    if args.calibration is not None:
        try:
            for r in results:
                pages = sum(b["status"]["pages"] for b in r["books"])
                ocr_s = sum(b["status"]["gpu_s"] for b in r["books"])
                calibration.record(args.calibration, r.get("timing") or {}, pages, ocr_s)
        except Exception as exc:  # noqa: BLE001 - calibration is optional
            print(f"calibration not written: {type(exc).__name__}", file=sys.stderr)
    contract._atomic_write_json(run_dir / "failures.json", failures)
    contract._atomic_write_json(run_dir / "summary.json", {"run_id": run_id, "calls": len(calls), **summary})
    print(json.dumps({"run_id": run_id, "calls": len(calls), "gpu": config.GPU_TYPE, **summary}))
    if summary["books"] == 0:
        return 1
    return 4 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
