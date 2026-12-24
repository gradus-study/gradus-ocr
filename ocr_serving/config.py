"""Constants of ocr_serving. No environment variables, no secrets."""

from __future__ import annotations

GPU_TYPE = "L40S"

#: source record: the commit of the Gradus main repository that the pipeline in ``ocr_serving.rescan`` comes from.
#: Not used to build the image; reported as ``dt_commit`` in batch results.
DT_COMMIT = "acd4e09e7c99f96f28739d7a4df64344063da6b0"
#: ocr_serving.rescan.runner.code_fingerprint(). It hashes source text, comments included, and is stored in every
#: ``done.json`` and glyph-remap cache key: a new value makes finished books assemble again (no OCR is repeated).
DT_CODE_FINGERPRINT = "2cf9980f0ae967e5de4347d69fabeefc11b9f01ae12ee7292fc1a5a7e50b5ae0"

MODEL_ID = "ATH-MaaS/OvisOCR3"
MODEL_REVISION = "17f255e2c8ae6d18d5d5edb0a474bd4ed39aef90"

#: the fields of DeepTutor's ``OvisOcrConfig()`` (deeptutor/services/parsing/engines/ocr_cache.py), used for the
#: model identification in the vendor payload (``rescan.vendors.archive.VendorArchive.ovis_payload``)
OVIS_OCR_CONFIG = {
    "model_id": MODEL_ID,
    "model_revision": MODEL_REVISION,
    "prompt": "document_structured",
    "dpi": 170,
    "runtime": "vllm-0.22.1",
    "max_new_tokens": 16384,
}
MODEL_DIR_IN_WEIGHTS = "OvisOCR3"
VLLM_IMAGE = "vllm/vllm-openai:v0.22.1"

VOLUME_WEIGHTS = "ovis-weights"
VOLUME_CACHE = "ovis-cache"
VOLUME_SRC = "ocr-serving-src"

#: sha256 of the two prompt files in prompts/ (verbatim from the Apache-2.0 model bundle)
PROMPT_SHA256 = {
    "document_structured.txt": "1b6139ec72888e087c8af75f2e2dfb78b425e15ae1c1529940b96137613d1db1",
    "document_markdown.txt": "dbf31d5899a86047ce0cd4d0d12cdc5616df1bea5d9a600b823098442c32997c",
}

# cost model (measured on L40S)
PRICE_PER_GPU_S = 0.000631
FIXED_S_PER_CALL = 85.0
#: cold call fixed seconds = FIXED_S_PER_CALL + COLD_EXTRA_S = 270 s: covers a new image's vLLM compile
#: (measured init_s: 252.5 s on the first run of a new image, 150 s on a later cold start)
COLD_EXTRA_S = 185.0
SECONDS_PER_PAGE = 0.420
RERUN_MARGIN = 1.0

# guards
MAX_USD_DEFAULT = 0.50
MAX_PAGES_PER_CALL_DEFAULT = 60
MAX_PAGES_PER_CALL_CAP = 200
MAX_CONTAINERS_DEFAULT = 2
MAX_CONTAINERS_CAP = 8
TIMEOUT_S_DEFAULT = 1500
TIMEOUT_S_CAP = 3000

#: second-round sampling for pages still failing after repair
RERUN_REPETITION_PENALTY = 1.1
RERUN_TEMPERATURE = 0.0

# per-call timeout: min(TIMEOUT_S_CAP, max(TIMEOUT_MIN_S, ceil(estimated call seconds * TIMEOUT_MULTIPLIER)))
TIMEOUT_MIN_S = 300
TIMEOUT_MULTIPLIER = 3
#: refuse when sum(calls x timeout x price) exceeds this (worst case: every call runs to its timeout)
MAX_USD_WORST_DEFAULT = 1.0

#: exact pins of the packages pip-installed into the image (the versions in use locally)
IMAGE_PIP_PINS = ("pymupdf==2.1", "pillow==13.0.0", "huggingface_hub==1.33.0", "defusedxml==0.7.1")

#: run ids name a directory on the source volume and in the output dir
RUN_ID_PATTERN = r"[0-9a-f]{16}"

#: recent calibration records considered by plan
CALIBRATION_KEEP = 10
CALIBRATION_RECENT = 5

# HTTP job service (CPU ASGI web endpoint + Modal Dict/Volume state)
WEB_ENABLE_ENV = "OCR_SERVING_WEB"
WEB_MIN_CONTAINERS = 0
# Single writer per container: job state machine uses a single global asyncio.Lock.
WEB_MAX_CONTAINERS = 1
WEB_SCALEDOWN_WINDOW = 60
WEB_CPU = 0.25
WEB_MEMORY_MIB = 512
WEB_PIP_PINS = ("pymupdf==2.1", "fastapi==0.165.0", "python-multipart==0.0.34")
MAX_UPLOAD_BYTES = 200 * 1024 * 1024
JOB_RETENTION_DAYS_DEFAULT = 7
CALL_DONE_GRACE_S = 120
UNSTARTED_CALL_MAX_AGE_S = 24 * 3600
MISSING_CALL_QUEUE_MARGIN_S = 600
RESULT_VISIBILITY_TIMEOUT_S = 600
VOLUME_RESULTS = "ocr-serving-results"
DICT_JOBS = "ocr-serving-jobs"
DICT_IDEMPOTENCY = "ocr-serving-idempotency"
DICT_BUDGET = "ocr-serving-budget"
SECRET_SERVICE = "gradus-ocr-service"
