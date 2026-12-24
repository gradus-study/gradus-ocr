"""Shim of ``deeptutor.services.rag.tm_blocks.ocr_adapters`` for the ocr_serving image (MIT-licensed project file).

``ocr_serving.rescan.runner.assemble_file`` is covered by
``code_fingerprint`` and imports ``validate_ocr_pages`` from this module path; its text must not change. The image
carries no DeepTutor, so this module provides only what the pipeline and ``contract`` need.

Source: Gradus main repository, ``deeptutor/services/rag/tm_blocks/ocr_adapters.py`` at commit
``acd4e09e7c99f96f28739d7a4df64344063da6b0`` (sha256 ``046f82bc0328438f20587d03ec61f0a3cc2e49ab9297af4799d7d1d74c930f94``):
``validate_ocr_pages`` and the two module constants it reads, ``OCR_SOURCES`` and ``BBOX_SPACES``, verbatim, and
``FormulaDelimiters``, verbatim, for ``contract.ocr_pages_problems`` (``formula_empty`` / ``latex_norm_unstable``,
mirroring ``ConsistencyGate``). ``page_elements.py`` and ``latex_norm.py`` next to this file are copies from the same
place.
"""

from __future__ import annotations

import re
from typing import Any

from .page_elements import PageElementsValidator

OCR_SOURCES = ("ocr", "text_layer")
BBOX_SPACES = ("norm1000", "pixel")


def validate_ocr_pages(
    payload: Any,
    *,
    engine: str | None = None,
    page_count: int | None = None,
) -> None:
    """Validate an ``ocr_pages`` document; raise ``ValueError`` on the first problem.

    Always checks schema, version, engine (when ``engine`` is given), the page
    list, each page's ``bbox_space`` and the optional page/element ``source``
    values. With ``page_count`` it also checks that every ``page_index`` is an
    int inside ``0..page_count-1`` and unique.

    Versions 1 and 2 are accepted. Version 1 rules are unchanged (``pixel``
    boxes still read); version 2 pages are ``norm1000`` only and are checked
    by ``PageElementsValidator``. Category, ``vendor_raw`` and geometry checks
    belong to ``ConsistencyGate``.
    """
    if not isinstance(payload, dict):
        raise ValueError("ocr_pages must be an object")
    version = payload.get("version")
    if payload.get("schema") != "ocr_pages" or type(version) is not int or version not in (1, 2):
        raise ValueError("ocr_pages must have schema 'ocr_pages' and version 1 or 2")
    v2_validator = PageElementsValidator() if version == 2 else None
    declared = payload.get("engine")
    if engine is not None and declared != engine:
        raise ValueError(f"ocr_pages engine {declared!r} does not match {engine!r}")
    pages = payload.get("pages")
    if not isinstance(pages, list):
        raise ValueError("ocr_pages.pages must be a list")
    seen: set[int] = set()
    for record in pages:
        if not isinstance(record, dict):
            raise ValueError("ocr_pages page record must be an object")
        if v2_validator is not None:
            v2_validator.validate_page(record)
        else:
            space = record.get("bbox_space")
            if space not in (None, "") and space not in BBOX_SPACES:
                raise ValueError(f"Unknown bbox_space: {space!r}")
            if record.get("source") not in (None, *OCR_SOURCES):
                raise ValueError(f"Unknown page source: {record.get('source')!r}")
            elements = record.get("elements")
            if elements is not None and not isinstance(elements, list):
                raise ValueError("ocr_pages page elements must be a list")
            for element in elements or []:
                if not isinstance(element, dict):
                    raise ValueError("ocr_pages element must be an object")
                if element.get("source") not in (None, *OCR_SOURCES):
                    raise ValueError(f"Unknown element source: {element.get('source')!r}")
        if page_count is not None:
            index = record.get("page_index")
            if type(index) is not int or not 0 <= index < page_count:
                raise ValueError(f"ocr_pages page_index out of range: {index!r}")
            if index in seen:
                raise ValueError(f"Duplicate ocr_pages page_index: {index}")
            seen.add(index)


class FormulaDelimiters:
    """Strip display/inline math delimiters from engine formula content."""

    _PATTERNS = (
        re.compile(r"^\$\$(.*)\$\$$", re.S),
        re.compile(r"^\\\[(.*)\\\]$", re.S),
        re.compile(r"^\\\((.*)\\\)$", re.S),
        re.compile(r"^\$(.*)\$$", re.S),
    )

    def strip(self, content: str) -> str:
        value = content.strip()
        for pattern in self._PATTERNS:
            match = pattern.match(value)
            if match:
                return match.group(1).strip()
        if value.startswith("$$") or value.endswith("$$"):
            return value.strip("$").strip()
        return value

    _TAG_SAFE = re.compile(r"^[\w.\-\u2013:, ']+$")

    @classmethod
    def tag_number(cls, content: str) -> str:
        """The number without outer parentheses, or "" when unsafe for ``\\tag``."""
        value = content.strip()
        value = re.sub(r"^[(（]\s*|\s*[)）]$", "", value).strip()
        return value if cls._TAG_SAFE.match(value) else ""


__all__ = ["BBOX_SPACES", "OCR_SOURCES", "FormulaDelimiters", "validate_ocr_pages"]
