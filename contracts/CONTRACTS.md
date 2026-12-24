# gradus-ocr contracts

Source of truth is this repository (the **provider**). gradus keeps a hash-checked copy (`scripts/sync_contracts.sh`, `SHA256SUMS`, `SOURCE_COMMIT`).

| File | What |
|---|---|
| `contracts/ocr_serving_batch.v1.json` | Result of one batch call (I5). |
| `contracts/ocr_pages.v2.json` | The page document of one book, also embedded in the batch result (I5). |
| `contracts/rescan_manifest.v1.json` | The rescan manifest (inventory turned into processing entries). |
| `contracts/ocr_jobs.v1.json` | HTTP job API payloads (POST 202, job status, budget, error). |
| `contracts/examples/<schema>/<role>.<case>.json` | Synthetic example payloads (all `SYNTH`, no book text). |

JSON Schema draft 2020-12. A vendoring consumer copies `contracts/*.json` and `contracts/examples/**/*.json` and nothing else.

## How the files are generated

`ocr_serving/contract_schemas.py` builds the schemas from the constants the validators use
(`contract.SCHEMA`, `SCHEMA_VERSION`, `STATUS_COUNTS`, `VENDOR_ENGINE`, `OCR_PAGES_*`, the DeepTutor-copied
`CATEGORIES`, `VENDOR_KEYS`, `VENDOR_RAW_RE`, and `rescan.manifest.SCHEMA` / `VERSION` / `KIND_*`).
`scripts/contract_examples.py` builds the examples. `python scripts/export_contracts.py` writes them,
`python scripts/export_contracts.py --check` exits 1 on any difference and also on stale files. CI runs the check, and
`tests/contracts/` checks that the examples validate against the schemas **and** pass `validate_batch_result` /
`ocr_pages_problems`, and that a mutated example fails both.

A schema is the structural part only. These rules live in the Python validators and are **not** in the schema:
pinned `gpu` and `dt_commit` values, `x0 <= x1` / `y0 <= y1` of boxes, empty `content` outside visual categories,
`display_formula` rules (`formula_empty`, `latex_norm_unstable`), unique `page_index`, `page_count` against the
input, `status` counters adding up, every OCR page having exactly one matching `vendor_raw` entry. Consumers must
not treat a schema pass as a full validation; gradus runs its server-side gate on import.

## ocr_serving_batch v1

`{"schema": "ocr_serving_batch", "version": 1, "gpu", "dt_commit", "dt_code_fingerprint", "timing", "books": [...], "failures": [...]}`.
Each requested book appears exactly once in `books` or `failures`. A book has `sha256`, `page_count`, `ocr_pages`
(an `ocr_pages` v2 document whose `engine` is `ovisocr`), `vendor_raw` (`{page_index, relpath, payload}`; `relpath` is
`raw/vendor/pNNNN.ovisocr3.json`, payload `engine` is `ovisocr3`) and `status` (seven non-negative counters and the
required list `failed_page_indexes`, plus optional `timings_s`, `gpu_s`, `repaired_page_indexes`, `rerun_page_indexes`,
`warnings`; a reader must not treat a missing `failed_page_indexes` as "no failed pages"). A failure has `sha256`, `stage`, `error`.

Consumers: gradus `deeptutor/services/ocr_incremental/*` (reads a materialized book directory: `ocr_pages.json`,
`status.json` = the book `status`, `raw/vendor/`; notably `failed_page_indexes` and `engine_version`).

## ocr_pages v2

`{"schema": "ocr_pages", "version": 2, "engine", "engine_version"?, "pages": [...]}`. A page: `page_index`,
`elements` (required), `image_width`, `image_height`, `bbox_space` (only `norm1000`), `source` (`ocr` / `text_layer`),
`engine`, `vendor_raw` (archive path), `audit`. An element: `category` (one of 27), `content`, `bbox` (4 numbers in
0..1000), optional `source`, `structure_issue`; the vendor block keys (`block_label`, `type`, ...) are forbidden.
Unknown extra fields are allowed and ignored by readers (audit fields such as `code_restored`).
The document `engine` is any non-empty string here (gradus also stores `paddlevl` etc.); inside a batch result it
must be `ovisocr`. Version 1 (pixel boxes) is not covered by this schema.

Consumers: gradus `deeptutor/services/parsing/engines/ocr_cache.py` (parse-cache import), `deeptutor/services/rag/book_meta.py`
(element `content` of the first pages), `deeptutor/services/ocr_incremental/*`.

## rescan_manifest v1

`{"schema": "rescan_manifest", "version": 1, "entries": [...], "unresolved": [...], "unmatched_tlf": [...]}`.
Entries are unique by `sha256`, sorted by `(sha256, source_path)`. An entry: `sha256`, `source_path` (relative to
the source root unless absolute), `page_count` (`null` for markdown, text and skip), `kind`
(`pdf_full_ocr`, `pdf_text_layer_first`, `markdown`, `text`, `skip`), `tlf`, `origin`, `source_choice`, `reason`,
and **`upload_refs`**: the upload records of the file (`kb`, `file_id`, `filename`, `status`, `origin`, `source_choice`).
The field used to be `owui_refs`: it is **read-only legacy**. Writers write `upload_refs`
only; the schema accepts an entry with either key (at least one required); readers prefer `upload_refs`, fall back to
`owui_refs`, and merge on `(file_id, filename)` when both are present (`ocr_serving/rescan/upload_refs.py`, gradus
`deeptutor/services/rag/upload_refs.py`). The `origin` value `owui_upload` is a recorded value and is kept.

Consumer: gradus `scripts/migrate/build_import_manifest.py` (reads `entries[].sha256`, `source_path`).

## ocr_jobs v1

HTTP job API under `/v1` (`Authorization: Bearer <token>` required on all endpoints except `GET /v1/healthz`):

- `POST /v1/jobs` (multipart `files`, `client_job_id`, optional `max_usd`, `max_usd_worst`, `max_pages_per_call`, `max_containers`, `timeout_s`): returns `202` `{job_id, estimate_usd, worst_case_usd, books:[{sha256, page_count}]}`.
- `GET /v1/jobs/{job_id}`: returns job status `{job_id, state, books:[{sha256, state, failed_page_indexes?}], failures, estimate_usd, actual_usd, gpu_s, cold_start, over_cap, cancel_requested_at?, created_at, updated_at}`.
- `GET /v1/jobs/{job_id}/books/{sha256}`: returns the `ocr_serving_batch` v1 book object (supports `Accept-Encoding: gzip`).
- `POST /v1/jobs/{job_id}/cancel`: cancels active GPU calls and settles incurred cost; returns `202` job status (if cancel RPC fails or a call is still stopping, returns `202` with `state="cancelling"` and `cancel_requested_at`, keeping reservation and source blobs until reconciliation confirms all calls have reached a terminal state). Already-done books remain fetchable.
- `DELETE /v1/jobs/{job_id}`: deletes job record and blobs; returns `204` (returns `409` `conflict` with `retryable=true` if `stop_unconfirmed` is true).
- `GET /v1/budget`: returns `{period, period_start, total_usd, spent_usd, reserved_usd, remaining_usd}` (`period` is `"monthly"` or `"total"`; `period_start` is an ISO date or `null` before the first `total`-mode ledger write).
- `GET /v1/healthz`: returns `{version, engine_version, contracts:{ocr_pages:2, ocr_serving_batch:1, ocr_jobs:1}}` (no auth).

State machine:

- Job `state`: `creating` -> `queued` -> `running` -> (`cancelling` ->) terminal (`succeeded` | `partial` | `failed` | `cancelled` | `timeout`).
- Book `state`: `pending` -> `done` | `failed` (updated incrementally as each book finishes).
- Queue advancement & polling: there is no background cron or worker loop. Queue advancement (`advance()`) is driven by authenticated client requests (`POST /v1/jobs`, `GET /v1/jobs/{job_id}`, `GET /v1/jobs/{job_id}/books/{sha256}`, `POST /v1/jobs/{job_id}/cancel`, `DELETE /v1/jobs/{job_id}`, `GET /v1/budget`). As long as any job is in a non-terminal state (`queued` or `running`), the client must continue polling (e.g., `GET /v1/jobs/{job_id}` or `GET /v1/budget`) so queued and running jobs keep advancing.
- **已知残留风险（运维说明）**：在拿到完成记录（`call_done`）之前，或到达 `spawn_started_at + timeout_s + MISSING_CALL_QUEUE_MARGIN_S` 之前，活动 job（包括已请求取消或已超时的 job）会一直保持 `running` 并阻塞队列。若旧调用在 Modal 侧持续排队并在超过该期限后才迟到开工，队列此时已放行后续任务，存在短时 GPU 重叠窗口。并发由函数级的 `max_containers=8` 封顶（所有调用共享）；花费要靠部署者在 Modal 账户里自己设消费上限。超过期限后若迟到的 `call_done` 或书结果 blob 仍按 `job_id` 可见，服务会照常回填对应书的状态；已按最坏情况结算的终态账本不会重复结算（软账本偏高可接受）。
- **部署命令（运维说明）**：部署 HTTP 服务时必须显式设置环境变量：`OCR_SERVING_WEB=1 modal deploy -m ocr_serving.modal_app`。**漏设 `OCR_SERVING_WEB=1` 会让部署版本丢掉 `web_api` Web 入口**（CLI 的 `run --go` 走 `app.run()` 时默认不设置该变量，以保持不依赖 `gradus-ocr-service` Secret）。

Error envelope `{"error": {"code", "message", "retryable"}}` and retry semantics:

- `unauthorized` (401, `retryable=false`), `bad_request` (400, `false`), `payload_too_large` (413, `false`), `not_found` (404, `false`), `idempotency_conflict` (409, `false`).
- `conflict` (409, `retryable=true`): job GPU stop is unconfirmed; retry `DELETE /v1/jobs/{job_id}` after stop is confirmed.
- `cost_refused` (422, `retryable=true`, body includes `estimate_usd`, `worst_case_usd`): split into smaller batches and retry with a new `client_job_id`.
- `budget_exhausted` (422, `retryable=false`): do not retry.
- `rate_limited` (429, `retryable=true`), `busy` (503, `retryable=true`), `internal` (500, `retryable=true`).
- Retry rules: `POST /v1/jobs` may be retried up to 3 times with exponential backoff using the **same** `client_job_id` on transient/network/`5xx`/`429` errors; `GET` endpoints may be retried at any time.

## Compatibility rules

- Compatible change (new optional field, wider enum value readers ignore): keep the version, regenerate, and re-vendor.
- Incompatible change (removed or renamed field, narrower type, new required field): add `v2` next to `v1`; the
  version constant in the code moves with it, so the schema file name changes too.
- Readers ignore unknown fields (`additionalProperties` is open on purpose); writers must not rely on that to
  smuggle fields: add them to the schema.
- A change under `contracts/` needs a paired PR in gradus that re-vendors it (`scripts/sync_contracts.sh --provider gradus-ocr <provider commit>`). The provider PR is merged first; the gradus PR follows at once at the provider's merge commit on `dev`, and the two descriptions link each other.

## Changing a contract

Paired PRs: this repository's PR is merged first, then the gradus PR re-vendors at its merge commit and updates the consumer tests.

1. Change the code (constant or validator) and `scripts/contract_examples.py` if needed.
2. `python scripts/export_contracts.py`, commit the result.
3. `pytest tests/contracts` and `python -m ocr_serving.image_manifest --print > IMAGE_MANIFEST.json` (the Modal image carries `ocr_serving/*.py`; `contract_schemas.py` is part of it).
