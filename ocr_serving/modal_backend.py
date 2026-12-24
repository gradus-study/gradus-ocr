"""Modal backend. ``modal`` is imported lazily, only when a run actually starts (``run --go``).

Never prints or logs credentials: the Modal client reads its own configuration. PDFs travel through the
volume ``VOLUME_SRC`` under ``<run_id>/<sha256>.pdf``; only that run's directory is removed afterwards
(``run_id`` is validated first). File names stay client-side: the container only sees sha256 and page counts.
A killed process may leave ``<run_id>/`` behind; ``cleanup_run`` (CLI: ``cleanup --run-id``) removes it.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
import secrets
from typing import Any

from . import config
from .plan import PdfItem, check_run_id, timeout_for


def new_run_id() -> str:
    return secrets.token_hex(8)


def cleanup_run(run_id: str) -> None:
    """Remove ``<run_id>/`` from the source volume (only that directory)."""
    check_run_id(run_id)
    import modal

    modal.Volume.from_name(config.VOLUME_SRC).remove_file(run_id, recursive=True)


class ModalBackend:
    def __init__(self, *, run_id: str | None = None, worker_config: dict[str, Any] | None = None,
                 cleanup: bool = True, cold_start: bool = True, timeout_s: int | None = None) -> None:
        self.run_id = check_run_id(run_id if run_id is not None else new_run_id())
        self.worker_config = dict(worker_config or {})
        self.cleanup = cleanup
        self.cold_start = cold_start
        self.timeout_s = timeout_s
        self._ctx: Any = None
        self._app_module: Any = None

    def __enter__(self) -> "ModalBackend":
        from . import modal_app

        self._app_module = modal_app
        self._ctx = modal_app.app.run()
        self._ctx.__enter__()
        return self

    def __exit__(self, *exc: object) -> None:
        try:
            if self.cleanup and self._app_module is not None:
                self._remove_run_dir()
        finally:
            if self._ctx is not None:
                self._ctx.__exit__(*exc)
                self._ctx = None

    def _remove_run_dir(self) -> None:
        """Delete only ``<run_id>/`` (the paths this run created) from the source volume."""
        try:
            self._app_module.src_vol.remove_file(check_run_id(self.run_id), recursive=True)
        except Exception as exc:  # noqa: BLE001 - cleanup is best effort
            print("source volume cleanup failed:", type(exc).__name__)

    def run_call(self, items: Sequence[PdfItem], sources: Mapping[str, Path]) -> dict:
        if self._ctx is None:
            raise RuntimeError("ModalBackend must be used as a context manager")
        check_run_id(self.run_id)
        vol = self._app_module.src_vol
        with vol.batch_upload(force=True) as batch:
            for item in items:
                batch.put_file(str(sources[item.sha256]), f"/{self.run_id}/{item.sha256}.pdf")
        payload = [{"sha256": i.sha256, "page_count": i.page_count,
                    "source_path": f"{self.run_id}/{i.sha256}.pdf"} for i in items]
        timeout = timeout_for(items, cold_start=self.cold_start, override=self.timeout_s)
        function = self._app_module.ocr_batch.with_options(timeout=timeout)
        return function.remote(payload, self.worker_config)
