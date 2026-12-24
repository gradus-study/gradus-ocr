"""Minimal DeepTutor module-path shim for the container (MIT-licensed project file).

``ocr_serving.rescan.runner.assemble_file`` is covered by ``code_fingerprint``, so its text keeps the
line ``from deeptutor.services.rag.tm_blocks.ocr_adapters import validate_ocr_pages``. The image carries no
DeepTutor; this directory provides exactly that module path:

- ``deeptutor/services/rag/tm_blocks/ocr_adapters.py``: ``validate_ocr_pages`` verbatim (plus its two constants);
- ``deeptutor/services/rag/tm_blocks/page_elements.py``: copy of DeepTutor's file.

The intermediate ``__init__.py`` files are empty package markers (DeepTutor's own eagerly import the read side).
``scripts.import_ocr_cache`` (the other DeepTutor import in ``assemble_file``) is not provided: it runs only with
a ``cache_root``, which the container never passes.

``install()`` appends this directory to ``sys.path`` so that ``import deeptutor...`` resolves here. It appends
(never prepends): where a real DeepTutor checkout is already importable, that one wins.
"""

from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent


def install() -> None:
    """Make ``deeptutor.services.rag.tm_blocks.ocr_adapters`` importable (idempotent)."""
    if str(ROOT) not in sys.path:
        sys.path.append(str(ROOT))
