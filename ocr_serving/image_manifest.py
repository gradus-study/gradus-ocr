"""``IMAGE_MANIFEST.json``: the Python files the Modal image carries, with sha256 (MIT-licensed project file).

The image holds the ``ocr_serving`` package only (``add_local_python_source("ocr_serving")``: its ``.py`` files);
no DeepTutor source. ``modal_app`` refuses to build when the package differs from the committed manifest.

  python -m ocr_serving.image_manifest           # check; exit 1 and list the differences when stale
  python -m ocr_serving.image_manifest --print   # print the manifest of the current tree (to commit it)
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
MANIFEST_NAME = "IMAGE_MANIFEST.json"
SCHEMA = "ocr_serving_image_manifest"
VERSION = 1


def package_files(root: Path = REPO_ROOT) -> dict[str, str]:
    """``{"ocr_serving/<path>.py": sha256}`` for every ``.py`` of the package (no ``__pycache__``)."""
    out: dict[str, str] = {}
    for path in sorted((root / "ocr_serving").rglob("*.py")):
        if "__pycache__" not in path.parts:
            out[path.relative_to(root).as_posix()] = hashlib.sha256(path.read_bytes()).hexdigest()
    return out


def build(root: Path = REPO_ROOT) -> dict:
    return {"schema": SCHEMA, "version": VERSION, "files": package_files(root)}


def check(root: Path = REPO_ROOT) -> list[str]:
    """Differences between the committed manifest and the package (empty when they agree)."""
    try:
        manifest = json.loads((root / MANIFEST_NAME).read_text(encoding="utf-8"))
        listed = manifest["files"]
    except (OSError, ValueError, KeyError, TypeError) as exc:
        return [f"{MANIFEST_NAME} missing or unreadable ({type(exc).__name__})"]
    problems: list[str] = []
    if manifest.get("schema") != SCHEMA or manifest.get("version") != VERSION:
        problems.append(f"{MANIFEST_NAME} schema/version must be {SCHEMA!r}/{VERSION}")
    actual = package_files(root)
    problems += [f"not listed: {k}" for k in sorted(set(actual) - set(listed))]
    problems += [f"listed but absent: {k}" for k in sorted(set(listed) - set(actual))]
    problems += [f"sha256 differs: {k}" for k in sorted(set(listed) & set(actual)) if listed[k] != actual[k]]
    problems += [f"DeepTutor path listed: {k}" for k in sorted(listed) if k.startswith(("deeptutor/", "scripts/"))]
    return problems


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m ocr_serving.image_manifest")
    parser.add_argument("--print", action="store_true", help="print the manifest of the current tree")
    args = parser.parse_args(argv)
    if args.print:
        print(json.dumps(build(), indent=1, sort_keys=True))
        return 0
    problems = check()
    for problem in problems:
        print(problem, file=sys.stderr)
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
