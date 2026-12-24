"""The ``upload_refs`` entry field of the rescan manifest (MIT-licensed project file).

Same semantics as gradus's ``deeptutor/services/rag/upload_refs.py`` (implemented here
because this package imports nothing from gradus). Writes use ``upload_refs`` only.
Manifests written before the rename call the field ``owui_refs``; reads prefer the new
key and fall back to the old one. When both are present they are merged, deduplicated on
``(file_id, filename)`` (refs without a ``file_id`` are never collapsed), and one warning
is logged.
"""

from __future__ import annotations

import logging
from typing import Any, Mapping

logger = logging.getLogger(__name__)

KEY = "upload_refs"
#: Pre-rename spelling; read-only compatibility, never written.
LEGACY_KEY = "owui_refs"


def _items(value: Any) -> list[dict]:
    return [dict(r) for r in value if isinstance(r, dict)] if isinstance(value, list) else []


def merge(existing: list[dict], new: list[dict]) -> list[dict]:
    """``existing`` followed by the refs of ``new`` not already there (key: file_id, filename)."""
    out = [dict(r) for r in existing if isinstance(r, dict)]
    seen = {(r.get("file_id"), r.get("filename")) for r in out if r.get("file_id")}
    for ref in new:
        if not isinstance(ref, dict):
            continue
        if not ref.get("file_id"):
            out.append(dict(ref))
            continue
        key = (ref.get("file_id"), ref.get("filename"))
        if key not in seen:
            out.append(dict(ref))
            seen.add(key)
    return out


def read(record: Mapping[str, Any] | None, *, where: str = "") -> list[dict]:
    """The record's refs (copies): ``upload_refs``, else ``owui_refs``, else ``[]``."""
    if not isinstance(record, Mapping):
        return []
    has_new, has_old = KEY in record, LEGACY_KEY in record
    new, old = _items(record.get(KEY)), _items(record.get(LEGACY_KEY))
    if has_new and has_old:
        logger.warning("%s holds both %s and %s; merged by (file_id, filename)",
                       where or "record", KEY, LEGACY_KEY)
        return merge(new, old)
    return new if has_new else old
