"""Image boundary: the Modal image carries ``ocr_serving`` only, no DeepTutor source.

Offline only: no Modal import, no network, no GPU, no book text.
"""

from __future__ import annotations

import ast
import os
from pathlib import Path
import subprocess
import sys

OCR = Path(__file__).resolve().parents[3]  # repository root
PKG = OCR / "ocr_serving"
RESCAN = PKG / "rescan"

#: the only DeepTutor imports ocr_serving.rescan.runner may keep (fingerprinted assemble_file; a shim serves them)
RUNNER_ALLOWED_DT_IMPORTS = {"deeptutor.services.rag.tm_blocks.ocr_adapters", "scripts.import_ocr_cache"}


def _package_files():
    for path in PKG.rglob("*.py"):
        if "__pycache__" not in path.parts:
            yield path


def _module_imports(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    out: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            out.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            out.add(node.module)
    return out


def test_only_the_runner_keeps_dt_imports_and_only_the_allowed_ones():
    offenders = []
    for path in _package_files():
        rel = path.relative_to(OCR).as_posix()
        dt_refs = {m for m in _module_imports(path) if m.split(".")[0] in ("deeptutor", "scripts")}
        allowed = RUNNER_ALLOWED_DT_IMPORTS if path == RESCAN / "runner.py" else set()
        if dt_refs - allowed:
            offenders.append(f"{rel}: {sorted(dt_refs - allowed)}")
    assert not offenders, "DeepTutor imports outside the allowlist: " + "; ".join(offenders)


def test_package_modules_import_with_deeptutor_and_scripts_blocked():
    code = (
        "import importlib, sys\n"
        "class Block:\n"
        "    def find_spec(self, name, path=None, target=None):\n"
        "        if name.split('.')[0] in ('deeptutor', 'scripts'):\n"
        "            raise ImportError('blocked: ' + name)\n"
        "        return None\n"
        "sys.meta_path.insert(0, Block())\n"
        f"sys.path.insert(0, {str(OCR)!r})\n"
        "failed = []\n"
        "for name in ('ocr_serving', 'ocr_serving.container', 'ocr_serving.contract', 'ocr_serving.cli',"
        " 'ocr_serving.plan', 'ocr_serving.rescan.runner', 'ocr_serving.rescan.cli',"
        " 'ocr_serving.rescan.vendors.ovis'):\n"
        "    try:\n"
        "        importlib.import_module(name)\n"
        "    except Exception as exc:\n"
        "        failed.append(f'{name}: {exc}')\n"
        "print(failed)\n"
        "raise SystemExit(1 if failed else 0)\n"
    )
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    done = subprocess.run([sys.executable, "-B", "-c", code], cwd=OCR, env=env, capture_output=True,
                          text=True, timeout=300)
    assert done.returncode == 0, done.stdout + done.stderr[-400:]
