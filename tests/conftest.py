"""Import paths for the test run (MIT-licensed project file).

The repository root goes first, the ``deeptutor`` shim last. With a checkout of the Gradus main repository on
``PYTHONPATH`` its real modules win over the shim, and the tests that compare against them run instead of skipping.
"""

from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ocr_serving import dtshim  # noqa: E402

dtshim.install()
