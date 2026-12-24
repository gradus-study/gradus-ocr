"""Local entry point of the pipeline CLI (MIT-licensed project file).

  python -m ocr_serving.rescan_local <command> ...     # same commands and options as ocr_serving.rescan.cli

The assembly step imports ``validate_ocr_pages`` by the DeepTutor module
path, so this wrapper installs ``ocr_serving.dtshim`` first and then delegates; no DeepTutor checkout is needed.
Exception: ``--cache-root`` (import into a parse cache) runs DeepTutor's ``scripts.import_ocr_cache``, so it
needs a checkout of the Gradus main repository on ``PYTHONPATH``.

The ``__main__`` guard matters, as in ``rescan/__main__.py``: vLLM and the assembly pool spawn child processes that
re-import the main module (they inherit ``sys.path``, including the shim directory).
"""

from __future__ import annotations

from . import dtshim


def main(argv: list[str] | None = None) -> int:
    dtshim.install()
    from .rescan.cli import main as rescan_main

    return rescan_main(argv)


if __name__ == "__main__":
    raise SystemExit(main())
