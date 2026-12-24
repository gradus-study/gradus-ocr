"""Vendor converters used by the GPU container (MIT-licensed project file).

Only the OvisOCR3 converter lives here. The MinerU and PaddleOCR-VL converters are in the Gradus main
repository, ``scripts/rescan/vendors`` (read side), which keeps its own ``archive.py`` and ``base.py``.
"""

from .archive import VendorArchive
from .base import ConvertedPage, VendorConverter
from .ovis import OvisOcr3Converter

__all__ = [
    "ConvertedPage",
    "OvisOcr3Converter",
    "VendorArchive",
    "VendorConverter",
]
