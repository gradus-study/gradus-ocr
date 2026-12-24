"""Entry point of the pipeline CLI (MIT-licensed project file). Run it as ``python -m ocr_serving.rescan_local``,
which installs the import shim first.

The ``__main__`` guard matters: vLLM and the assembly pool start (spawn) child processes that
re-import the main module, which must not run the command line again.
"""

from .cli import main

if __name__ == "__main__":
    raise SystemExit(main())
