"""Storage abstractions and in-memory / local / Modal implementations for the HTTP OCR service."""

from __future__ import annotations

from collections.abc import Callable
import copy
import io
import json
from pathlib import Path
import shutil
import threading
from typing import Any, Protocol, TypeVar

from ocr_serving import config

T = TypeVar("T")


class JobStore(Protocol):
    def get_job(self, job_id: str) -> dict[str, Any] | None: ...

    def put_job(self, job: dict[str, Any]) -> None: ...

    def update_job(
        self, job_id: str, updater: Callable[[dict[str, Any]], dict[str, Any]]
    ) -> dict[str, Any] | None: ...

    def delete_job(self, job_id: str) -> None: ...

    def list_job_ids(self) -> list[str]: ...

    def get_call_done(self, job_id: str, batch_index: int) -> dict[str, Any] | None: ...

    def put_call_done(self, job_id: str, batch_index: int, record: dict[str, Any]) -> bool: ...

    def get_call_started(self, job_id: str, batch_index: int) -> dict[str, Any] | None: ...

    def put_call_started(self, job_id: str, batch_index: int, record: dict[str, Any]) -> bool: ...


class IdempotencyStore(Protocol):
    def get(self, client_job_id: str) -> dict[str, Any] | None: ...

    def put_if_absent(self, client_job_id: str, record: dict[str, Any]) -> bool: ...

    def put(self, client_job_id: str, record: dict[str, Any]) -> None: ...

    def delete(self, client_job_id: str) -> None: ...

    def list_keys(self) -> list[str]: ...


class BudgetStore(Protocol):
    def get_state(self, period_key: str = "total") -> dict[str, Any]: ...

    def transact(
        self,
        fn: Callable[[dict[str, Any]], tuple[dict[str, Any], T]],
        *,
        period_key: str = "total",
    ) -> T: ...


class BlobStore(Protocol):
    def put_pdf(self, run_id: str, sha256: str, data: bytes | Path) -> str: ...

    def delete_run(self, run_id: str) -> None: ...

    def put_book(self, job_id: str, sha256: str, book: dict[str, Any]) -> None: ...

    def get_book(self, job_id: str, sha256: str) -> dict[str, Any] | None: ...

    def delete_job_blobs(self, job_id: str) -> None: ...


def _default_budget_state() -> dict[str, Any]:
    return {"spent_usd": 0.0, "reserved_by_job": {}, "settled_jobs": [], "created_at": None}


# ---------------------------------------------------------------------------
# In-memory / local implementations (offline tests, no Modal)
# ---------------------------------------------------------------------------


class _InMemoryCasDict:
    """Thread-safe in-memory dict supporting atomic ``put(..., skip_if_exists=True)``."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._data: dict[str, Any] = {}

    def get(self, key: str, default: Any = None) -> Any:
        with self._lock:
            val = self._data.get(key, default)
            return copy.deepcopy(val)

    def put(self, key: str, value: Any, *, skip_if_exists: bool = False) -> bool:
        with self._lock:
            if skip_if_exists and key in self._data:
                return False
            self._data[key] = copy.deepcopy(value)
            return True

    def pop(self, key: str, default: Any = None) -> Any:
        with self._lock:
            return copy.deepcopy(self._data.pop(key, default))

    def keys(self) -> list[str]:
        with self._lock:
            return list(self._data.keys())


class InMemoryJobStore:
    def __init__(self, *, max_retries: int = 32) -> None:
        self._cas_dict = _InMemoryCasDict()
        self._delegate = ModalJobStore(dict_store=self._cas_dict, max_retries=max_retries)

    def get_job(self, job_id: str) -> dict[str, Any] | None:
        return self._delegate.get_job(job_id)

    def put_job(self, job: dict[str, Any]) -> None:
        self._delegate.put_job(job)

    def update_job(
        self, job_id: str, updater: Callable[[dict[str, Any]], dict[str, Any]]
    ) -> dict[str, Any] | None:
        return self._delegate.update_job(job_id, updater)

    def delete_job(self, job_id: str) -> None:
        self._delegate.delete_job(job_id)

    def list_job_ids(self) -> list[str]:
        return self._delegate.list_job_ids()

    def get_call_done(self, job_id: str, batch_index: int) -> dict[str, Any] | None:
        return self._delegate.get_call_done(job_id, batch_index)

    def put_call_done(self, job_id: str, batch_index: int, record: dict[str, Any]) -> bool:
        return self._delegate.put_call_done(job_id, batch_index, record)

    def get_call_started(self, job_id: str, batch_index: int) -> dict[str, Any] | None:
        return self._delegate.get_call_started(job_id, batch_index)

    def put_call_started(self, job_id: str, batch_index: int, record: dict[str, Any]) -> bool:
        return self._delegate.put_call_started(job_id, batch_index, record)


class InMemoryIdempotencyStore:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._records: dict[str, dict[str, Any]] = {}

    def get(self, client_job_id: str) -> dict[str, Any] | None:
        with self._lock:
            rec = self._records.get(client_job_id)
            return copy.deepcopy(rec) if rec is not None else None

    def put_if_absent(self, client_job_id: str, record: dict[str, Any]) -> bool:
        with self._lock:
            if client_job_id in self._records:
                return False
            self._records[client_job_id] = copy.deepcopy(record)
            return True

    def put(self, client_job_id: str, record: dict[str, Any]) -> None:
        with self._lock:
            self._records[client_job_id] = copy.deepcopy(record)

    def delete(self, client_job_id: str) -> None:
        with self._lock:
            self._records.pop(client_job_id, None)

    def list_keys(self) -> list[str]:
        with self._lock:
            return list(self._records.keys())


class InMemoryBudgetStore:
    def __init__(self, *, max_retries: int = 32) -> None:
        self._cas_dict = _InMemoryCasDict()
        self._delegate = ModalBudgetStore(dict_store=self._cas_dict, max_retries=max_retries)

    def get_state(self, period_key: str = "total") -> dict[str, Any]:
        return self._delegate.get_state(period_key)

    def transact(
        self,
        fn: Callable[[dict[str, Any]], tuple[dict[str, Any], T]],
        *,
        period_key: str = "total",
    ) -> T:
        return self._delegate.transact(fn, period_key=period_key)


class LocalBlobStore:
    """Local filesystem BlobStore (for tests and local debugging)."""

    def __init__(self, root: Path) -> None:
        self.root = Path(root)
        self.src_root = self.root / "src"
        self.results_root = self.root / "results"
        self.src_root.mkdir(parents=True, exist_ok=True)
        self.results_root.mkdir(parents=True, exist_ok=True)

    def put_pdf(self, run_id: str, sha256: str, data: bytes | Path) -> str:
        rel = f"{run_id}/{sha256}.pdf"
        path = self.src_root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(data, Path):
            with data.open("rb") as src, path.open("wb") as dst:
                shutil.copyfileobj(src, dst, length=64 * 1024)
        else:
            path.write_bytes(data)
        return rel

    def delete_run(self, run_id: str) -> None:
        shutil.rmtree(self.src_root / run_id, ignore_errors=True)

    def put_book(self, job_id: str, sha256: str, book: dict[str, Any]) -> None:
        path = self.results_root / job_id / "books" / f"{sha256}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(book, ensure_ascii=False), encoding="utf-8")
        tmp.replace(path)

    def get_book(self, job_id: str, sha256: str) -> dict[str, Any] | None:
        path = self.results_root / job_id / "books" / f"{sha256}.json"
        if not path.is_file():
            return None
        return json.loads(path.read_text(encoding="utf-8"))

    def delete_job_blobs(self, job_id: str) -> None:
        shutil.rmtree(self.results_root / job_id, ignore_errors=True)


# ---------------------------------------------------------------------------
# Modal Dict / Volume implementations (imported lazily)
# ---------------------------------------------------------------------------


class ModalJobStore:
    """JobStore backed by direct single-writer reads/writes on a Modal Dict."""

    def __init__(
        self,
        dict_name: str = config.DICT_JOBS,
        *,
        dict_store: Any = None,
        max_retries: int = 32,
    ) -> None:
        del max_retries  # kept for backwards-compatible signature
        if dict_store is not None:
            self._dict = dict_store
        else:
            import modal

            self._dict = modal.Dict.from_name(dict_name, create_if_missing=True)

    @staticmethod
    def _job_key(job_id: str) -> str:
        return f"job:{job_id}"

    def get_job(self, job_id: str) -> dict[str, Any] | None:
        job = self._dict.get(self._job_key(job_id))
        return copy.deepcopy(job) if isinstance(job, dict) else None

    def put_job(self, job: dict[str, Any]) -> None:
        self._dict.put(self._job_key(job["job_id"]), copy.deepcopy(job))

    def update_job(
        self, job_id: str, updater: Callable[[dict[str, Any]], dict[str, Any]]
    ) -> dict[str, Any] | None:
        key = self._job_key(job_id)
        current = self._dict.get(key)
        if not isinstance(current, dict):
            return None
        updated = updater(copy.deepcopy(current))
        if updated != current:
            self._dict.put(key, copy.deepcopy(updated))
        return copy.deepcopy(updated)

    def delete_job(self, job_id: str) -> None:
        self._dict.pop(self._job_key(job_id), None)
        prefixes = (f"call_done:{job_id}:", f"call_started:{job_id}:")
        for k in list(self._dict.keys()):
            if isinstance(k, str) and k.startswith(prefixes):
                self._dict.pop(k, None)

    def list_job_ids(self) -> list[str]:
        ids: list[str] = []
        for k in self._dict.keys():
            if isinstance(k, str) and k.startswith("job:") and ":" not in k[4:]:
                ids.append(k[4:])
        return sorted(ids)

    @staticmethod
    def _call_done_key(job_id: str, batch_index: int) -> str:
        return f"call_done:{job_id}:{batch_index}"

    @staticmethod
    def _call_started_key(job_id: str, batch_index: int) -> str:
        return f"call_started:{job_id}:{batch_index}"

    def get_call_done(self, job_id: str, batch_index: int) -> dict[str, Any] | None:
        rec = self._dict.get(self._call_done_key(job_id, batch_index))
        return copy.deepcopy(rec) if isinstance(rec, dict) else None

    def put_call_done(self, job_id: str, batch_index: int, record: dict[str, Any]) -> bool:
        key = self._call_done_key(job_id, batch_index)
        written = self._dict.put(key, copy.deepcopy(record), skip_if_exists=True)
        if isinstance(written, bool):
            return written
        return self._dict.get(key) is not None

    def get_call_started(self, job_id: str, batch_index: int) -> dict[str, Any] | None:
        rec = self._dict.get(self._call_started_key(job_id, batch_index))
        return copy.deepcopy(rec) if isinstance(rec, dict) else None

    def put_call_started(self, job_id: str, batch_index: int, record: dict[str, Any]) -> bool:
        key = self._call_started_key(job_id, batch_index)
        written = self._dict.put(key, copy.deepcopy(record), skip_if_exists=True)
        if isinstance(written, bool):
            return written
        return self._dict.get(key) is not None


class ModalIdempotencyStore:
    def __init__(self, dict_name: str = config.DICT_IDEMPOTENCY, *, dict_store: Any = None) -> None:
        if dict_store is not None:
            self._dict = dict_store
        else:
            import modal

            self._dict = modal.Dict.from_name(dict_name, create_if_missing=True)

    def get(self, client_job_id: str) -> dict[str, Any] | None:
        return self._dict.get(client_job_id)

    def put_if_absent(self, client_job_id: str, record: dict[str, Any]) -> bool:
        return bool(self._dict.put(client_job_id, record, skip_if_exists=True))

    def put(self, client_job_id: str, record: dict[str, Any]) -> None:
        self._dict.put(client_job_id, record)

    def delete(self, client_job_id: str) -> None:
        self._dict.pop(client_job_id, None)

    def list_keys(self) -> list[str]:
        return list(self._dict.keys())


class ModalBudgetStore:
    """BudgetStore backed by direct single-writer reads/writes on a Modal Dict."""

    def __init__(
        self,
        dict_name: str = config.DICT_BUDGET,
        *,
        dict_store: Any = None,
        max_retries: int = 32,
    ) -> None:
        del max_retries  # kept for backwards-compatible signature
        if dict_store is not None:
            self._dict = dict_store
        else:
            import modal

            self._dict = modal.Dict.from_name(dict_name, create_if_missing=True)

    @staticmethod
    def _budget_key(period_key: str) -> str:
        return f"budget:{period_key}"

    def get_state(self, period_key: str = "total") -> dict[str, Any]:
        state = self._dict.get(self._budget_key(period_key))
        return copy.deepcopy(state) if isinstance(state, dict) else _default_budget_state()

    def transact(
        self,
        fn: Callable[[dict[str, Any]], tuple[dict[str, Any], T]],
        *,
        period_key: str = "total",
    ) -> T:
        key = self._budget_key(period_key)
        raw = self._dict.get(key)
        cur_state = copy.deepcopy(raw) if isinstance(raw, dict) else _default_budget_state()
        new_state, result = fn(copy.deepcopy(cur_state))
        if new_state != cur_state:
            self._dict.put(key, copy.deepcopy(new_state))
        return result


class ModalBlobStore:
    def __init__(
        self,
        src_volume_name: str = config.VOLUME_SRC,
        results_volume_name: str = config.VOLUME_RESULTS,
        *,
        results_mount: Path | None = None,
    ) -> None:
        import modal

        self._src_vol = modal.Volume.from_name(src_volume_name, create_if_missing=True)
        self._results_vol = modal.Volume.from_name(results_volume_name, create_if_missing=True)
        self._results_mount = results_mount

    def put_pdf(self, run_id: str, sha256: str, data: bytes | Path) -> str:
        rel = f"{run_id}/{sha256}.pdf"
        if isinstance(data, Path):
            with data.open("rb") as f, self._src_vol.batch_upload(force=True) as batch:
                batch.put_file(f, f"/{rel}")
        else:
            with self._src_vol.batch_upload(force=True) as batch:
                batch.put_file(io.BytesIO(data), f"/{rel}")
        return rel

    @staticmethod
    def _is_not_found_error(exc: BaseException) -> bool:
        if isinstance(exc, FileNotFoundError):
            return True
        try:
            import modal.exception as modal_exc
        except ImportError:
            modal_exc = None
        if modal_exc is not None:
            not_found_cls = getattr(modal_exc, "NotFoundError", None)
            if isinstance(not_found_cls, type) and isinstance(exc, not_found_cls):
                return True
        return False

    @staticmethod
    def _remove_volume_dir(vol: Any, path: str) -> None:
        try:
            vol.remove_file(path, recursive=True)
        except Exception as exc:
            if ModalBlobStore._is_not_found_error(exc):
                return
            raise

    def delete_run(self, run_id: str) -> None:
        self._remove_volume_dir(self._src_vol, run_id)

    def put_book(self, job_id: str, sha256: str, book: dict[str, Any]) -> None:
        encoded = json.dumps(book, ensure_ascii=False).encode("utf-8")
        if self._results_mount is not None:
            path = self._results_mount / job_id / "books" / f"{sha256}.json"
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(".tmp")
            tmp.write_bytes(encoded)
            tmp.replace(path)
            self._results_vol.commit()
            return
        with self._results_vol.batch_upload(force=True) as batch:
            batch.put_file(io.BytesIO(encoded), f"/{job_id}/books/{sha256}.json")

    def get_book(self, job_id: str, sha256: str) -> dict[str, Any] | None:
        try:
            self._results_vol.reload()
        except Exception:  # noqa: BLE001
            pass
        if self._results_mount is not None:
            path = self._results_mount / job_id / "books" / f"{sha256}.json"
            if path.is_file():
                return json.loads(path.read_text(encoding="utf-8"))
        try:
            chunks = list(self._results_vol.read_file(f"/{job_id}/books/{sha256}.json"))
        except Exception:  # noqa: BLE001
            return None
        return json.loads(b"".join(chunks).decode("utf-8"))

    def delete_job_blobs(self, job_id: str) -> None:
        self._remove_volume_dir(self._results_vol, job_id)
