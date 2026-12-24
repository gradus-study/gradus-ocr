#!/usr/bin/env python3
"""Write (or with --check, verify) the JSON Schema files and examples gradus-ocr owns under ``contracts/``.

Schemas come from ``ocr_serving.contract_schemas`` (built from the constants the validators use); examples
come from ``scripts/contract_examples.py``. Run this after changing either, then commit the result.
"""
# MIT-licensed project file.

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(Path(__file__).resolve().parent)]

from ocr_serving.contract_schemas import build_schema_documents, render_schema  # noqa: E402
from contract_examples import build_examples, render_example  # noqa: E402


def expected_files() -> dict[str, str]:
    files = {name: render_schema(doc) for name, doc in build_schema_documents().items()}
    files.update({f"examples/{name}": render_example(v) for name, v in build_examples().items()})
    return files


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="fail when a file differs from the code")
    args = parser.parse_args()
    target = ROOT / "contracts"
    files = expected_files()
    drift: list[str] = []
    for name, text in files.items():
        path = target / name
        if args.check:
            if not path.is_file() or path.read_text(encoding="utf-8") != text:
                drift.append(name)
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text, encoding="utf-8")
    stale = [p for p in (target / "examples").rglob("*.json") if p.relative_to(target).as_posix() not in files]
    stale += [p for p in target.glob("*.json") if p.name not in files]
    if args.check:
        drift.extend(p.relative_to(target).as_posix() for p in stale)
    else:
        for path in stale:
            path.unlink()
    if drift:
        print("contract drift: " + ", ".join(sorted(set(drift))), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
