"""Archive of the vendors' original responses (MIT-licensed project file).

Layout: ``<entry>/raw/vendor/pNNNN.<engine>.json``. The subdirectory keeps the files out of the runner's
``raw/p*.json`` globs and its raw fingerprint. The page record points at it with ``vendor_raw``.
File content: ``{"engine", "meta": {...job identification...}, ...unmodified vendor objects...}``.
"""

from __future__ import annotations

import datetime
import json
import os
from pathlib import Path
from typing import Any
import uuid

# The Gradus main repository has its own scripts/rescan/vendors/archive.py; the two must write the same payloads.
from ...dtshim.deeptutor.services.rag.tm_blocks.page_elements import vendor_raw_relpath

PADDLE_ENGINE = "paddleocr-vl-1.6"
MINERU_ENGINE = "mineru-vlm"
OVIS_ENGINE = "ovisocr3"


def iso_mtime(path: Path | str) -> str:
    stamp = Path(path).stat().st_mtime
    return datetime.datetime.fromtimestamp(stamp, datetime.timezone.utc).isoformat(timespec="seconds")


class VendorArchive:
    """Path rules, atomic writes and the three payload shapes."""

    @staticmethod
    def rel_path(page_index: int, engine: str) -> str:
        return vendor_raw_relpath(page_index, engine)

    @staticmethod
    def write(book_dir: Path, page_index: int, engine: str, payload: dict[str, Any]) -> str:
        """Write the payload atomically (temp file, then ``os.replace``); return the relative path."""
        rel = VendorArchive.rel_path(page_index, engine)
        target = Path(book_dir) / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_name(f".{target.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp")
        try:
            temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
            os.replace(temporary, target)
        finally:
            temporary.unlink(missing_ok=True)
        return rel

    @staticmethod
    def paddle_payload(
        response: dict[str, Any],
        job_page: int,
        *,
        log_id: Any,
        page_px: dict[str, Any] | None,
        result_file: Path | str | None = None,
        engine: str = PADDLE_ENGINE,
    ) -> dict[str, Any]:
        """The page object of the Paddle job response as is, plus job identification."""
        name, stamp = None, None
        if result_file is not None:
            name = Path(result_file).name
            try:
                stamp = iso_mtime(result_file)
            except OSError:
                stamp = None
        return {
            "engine": engine,
            "meta": {
                "vendor": "PaddleOCR-VL cloud (AI Studio)",
                "model": "PaddleOCR-VL-1.6",
                "logId": log_id,
                "job_page_index": job_page,
                "page_px": page_px,
                "result_file": name,
                "result_file_time_utc": stamp,
                "options": {
                    "useDocOrientationClassify": False,
                    "useDocUnwarping": False,
                    "useChartRecognition": False,
                },
            },
            "response": response,
        }

    @staticmethod
    def mineru_payload(
        result_dir: Path | str,
        job_page: int,
        *,
        items: list[dict[str, Any]],
        content_list_v2: Any,
        model: Any,
        layout_page: Any,
        layout: dict[str, Any],
        task_prefix: str,
        extra_meta: dict[str, Any] | None = None,
        engine: str = MINERU_ENGINE,
    ) -> dict[str, Any]:
        """The page's content_list items and its v2, model.json and layout.json entries as is, plus job meta."""
        directory = Path(result_dir)
        meta: dict[str, Any] = {
            "vendor": "MinerU cloud",
            "model_version": "vlm",
            "backend": layout.get("_backend"),
            "effort": layout.get("_effort"),
            "ocr_enable": layout.get("_ocr_enable"),
            "version_name": layout.get("_version_name"),
            "job_page_index": job_page,
            "result_dir": directory.name,
            "result_file_time_utc": iso_mtime(directory / "layout.json"),
            "task_prefix": task_prefix,
        }
        batch = directory.parent / "bc_meta.json"
        if batch.is_file():
            try:
                meta["batch_id"] = (json.loads(batch.read_text(encoding="utf-8")).get("mineru") or {}).get("batch_id")
            except (OSError, ValueError, AttributeError):
                pass
        meta.update(extra_meta or {})
        return {
            "engine": engine,
            "meta": meta,
            "content_list": items,
            "content_list_v2": content_list_v2,
            "model": model,
            "layout": layout_page,
        }

    @staticmethod
    def ovis_payload(
        raw: dict[str, Any],
        plan_item: dict[str, Any],
        *,
        config: Any = None,
        engine: str = OVIS_ENGINE,
    ) -> dict[str, Any]:
        """The executor's raw page as is, plus the model identification (``OvisOcrConfig``)."""
        if config is None:
            from types import SimpleNamespace

            from ...config import OVIS_OCR_CONFIG

            config = SimpleNamespace(**OVIS_OCR_CONFIG)
        sampling = raw.get("sampling")
        return {
            "engine": engine,
            "meta": {
                "model_id": config.model_id,
                "model_revision": config.model_revision,
                "prompt": config.prompt,
                "dpi": config.dpi,
                "runtime": config.runtime,
                "rotation": plan_item.get("rotation"),
                "split": plan_item.get("split"),
                "sampling": sampling if isinstance(sampling, dict) else {},
            },
            "response": raw,
        }
