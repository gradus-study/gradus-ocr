"""OvisOCR3 executor raw page -> v2 page record (MIT-licensed project file).

Wraps ``runner._ocr_page_record`` (not copied, not changed): fence stripping, split-half mapping, rotation,
LaTeX escape restoration, structure_issue pass-through, clamping all stay there. This adds the engine id,
the audit block and the vendor payload. Text-layer assembly (layerfix, coderestore, structcheck, glyphremap)
is not part of the conversion.
"""

from __future__ import annotations

from typing import Any

from .. import runner
from .archive import OVIS_ENGINE, VendorArchive
from .base import ConvertedPage, VendorConverter


class OvisOcr3Converter(VendorConverter):
    engine = OVIS_ENGINE
    doc_engine = "ovisocr"
    repair_method = "ovisocr3"

    def convert_page(
        self,
        raw: dict[str, Any],
        plan_item: dict[str, Any],
        width: int,
        height: int,
    ) -> ConvertedPage:
        engine = raw.get("engine")
        if engine not in (None, "", self.engine):
            # a runner fallback page (e.g. paddleocr-vl-1.6) is not an Ovis page: never relabel it
            raise ValueError(
                f"page {raw.get('page_index')!r}: raw page engine {engine!r} is not {self.engine!r}"
            )
        record = runner._ocr_page_record(plan_item, raw, width, height)
        record["engine"] = self.engine
        sampling = raw.get("sampling")
        record["audit"] = {
            "retries": int(raw.get("retries") or 0),
            "repair_method": str((raw.get("repair") or {}).get("method") or "none"),
            "sampling": sampling if isinstance(sampling, dict) else {},
        }
        payload = VendorArchive.ovis_payload(raw, plan_item)
        return ConvertedPage(int(record["page_index"]), record, payload)
