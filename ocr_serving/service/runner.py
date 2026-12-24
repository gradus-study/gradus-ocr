"""GPU runner abstraction for spawning, polling, and cancelling batch OCR calls."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timezone
import math
from typing import Any, Protocol

from ocr_serving import config
from .errors import BadRequestError

try:
    import modal.exception as _modal_exc
except ImportError:  # pragma: no cover - modal is installed in runtime and CI
    _modal_exc = None


def _modal_types(*names: str) -> tuple[type[BaseException], ...]:
    if _modal_exc is None:
        return ()
    types: list[type[BaseException]] = []
    for name in names:
        cls = getattr(_modal_exc, name, None)
        if isinstance(cls, type) and issubclass(cls, BaseException):
            types.append(cls)
    return tuple(types)


_FUNCTION_TIMEOUT_TYPES = _modal_types("FunctionTimeoutError")
_INPUT_CANCELLATION_TYPES = _modal_types("InputCancellation")
_POLL_RUNNING_EXCLUDED_TYPES = _modal_types("FunctionTimeoutError", "OutputExpiredError")
_POLL_RUNNING_TIMEOUT_TYPES = (TimeoutError, *_modal_types("TimeoutError"))


class ModalErrorClassifier:
    """Spawn-phase classification table for Modal ``ocr_batch.spawn`` errors."""

    # Spawn-phase exceptions that are guaranteed to fail on the client before any remote
    # execution starts. Everything else is treated as uncertain (cannot roll back).
    SPAWN_DEFINITE_UNSTARTED_TYPES: tuple[type[BaseException], ...] = (
        BadRequestError,
        ValueError,
        TypeError,
        *_modal_types(
            "InvalidError",
            "SerializationError",
            "RequestSizeError",
            "AuthError",
            "NotFoundError",
        ),
    )

    @classmethod
    def classify_spawn_error(cls, exc: BaseException) -> str:
        """Return ``'definite_unstarted'`` only for client-side pre-flight errors; else ``'uncertain'``."""
        if isinstance(exc, cls.SPAWN_DEFINITE_UNSTARTED_TYPES):
            return "definite_unstarted"
        return "uncertain"

    @classmethod
    def is_definite_unstarted_spawn_error(cls, exc: BaseException) -> bool:
        return cls.classify_spawn_error(exc) == "definite_unstarted"

    @classmethod
    def is_uncertain_spawn_error(cls, exc: BaseException) -> bool:
        return cls.classify_spawn_error(exc) == "uncertain"


@dataclass(frozen=True)
class CallStatus:
    """Normalized state of a single spawned ``ocr_batch`` call."""

    state: str  # "pending" | "running" | "succeeded" | "failed" | "timeout" | "cancelled" | "unknown"
    result: dict[str, Any] | None = None
    error: str | None = None


def _parse_iso_dt(value: Any) -> datetime | None:
    if not isinstance(value, str) or not value:
        return None
    try:
        dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


@dataclass(frozen=True)
class CallProbeResult:
    """Three-state classification of a single GPU call: RUNNING, TERMINAL, or UNKNOWN."""

    kind: str  # "RUNNING" | "TERMINAL" | "UNKNOWN"
    status: CallStatus | None = None
    error: str | None = None
    done_record: dict[str, Any] | None = None
    needs_manual_reconcile: bool = False

    @property
    def is_running(self) -> bool:
        return self.kind == "RUNNING"

    @property
    def is_terminal(self) -> bool:
        return self.kind == "TERMINAL"

    @property
    def is_unknown(self) -> bool:
        return self.kind == "UNKNOWN"


class CallStateProbe:
    """Probes completion records and ``GpuRunner`` to classify a call into RUNNING, TERMINAL, or UNKNOWN.

    Terminalization is driven by the GPU function's completion record (``call_done:{job_id}:{batch_index}``),
    Modal platform-only exceptions (``FunctionTimeoutError``, ``InputCancellation``), or exceeding
    ``timeout_s + grace_seconds`` without a completion record.
    """

    def __init__(
        self,
        runner: GpuRunner,
        *,
        call_done_store: Any = None,
        grace_seconds: float = config.CALL_DONE_GRACE_S,
        unstarted_max_age_seconds: float = config.UNSTARTED_CALL_MAX_AGE_S,
        missing_call_queue_margin_s: float = config.MISSING_CALL_QUEUE_MARGIN_S,
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        self._runner = runner
        self._call_done_store = call_done_store
        self._grace_seconds = float(grace_seconds)
        self._unstarted_max_age_seconds = float(unstarted_max_age_seconds)
        self._missing_call_queue_margin_s = float(missing_call_queue_margin_s)
        self._clock = clock or (lambda: datetime.now(timezone.utc))

    def _probe_from_done_record(self, call_id: str | None, done_rec: dict[str, Any]) -> CallProbeResult:
        raw_gpu = done_rec.get("gpu_s")
        gpu_s = float(raw_gpu) if isinstance(raw_gpu, (int, float)) and not isinstance(raw_gpu, bool) else 0.0
        if not math.isfinite(gpu_s) or gpu_s < 0:
            gpu_s = 0.0
        if bool(done_rec.get("cancelled", False)):
            err = done_rec.get("error") if isinstance(done_rec.get("error"), dict) else {}
            err_kind = err.get("type") or done_rec.get("error_kind") or "InputCancellation"
            err_msg = err.get("message") or "gpu batch cancelled"
            msg = f"{err_kind}: {err_msg}"[:300]
            return CallProbeResult(
                kind="TERMINAL",
                status=CallStatus(state="cancelled", error=msg),
                error=msg,
                done_record=done_rec,
            )
        if bool(done_rec.get("ok", False)):
            result_dict: dict[str, Any] | None = None
            if call_id:
                try:
                    st = self._runner.poll_call(call_id)
                    if st.state == "succeeded" and isinstance(st.result, dict):
                        result_dict = st.result
                except Exception:  # noqa: BLE001 - completion record already confirms terminal success
                    result_dict = None
            if result_dict is None:
                result_dict = {"timing": {"gpu_s": gpu_s}, "books": [], "failures": []}
            return CallProbeResult(
                kind="TERMINAL",
                status=CallStatus(state="succeeded", result=result_dict),
                done_record=done_rec,
            )
        err = done_rec.get("error") if isinstance(done_rec.get("error"), dict) else {}
        err_kind = err.get("type") or done_rec.get("error_kind") or "Error"
        err_msg = err.get("message") or "gpu batch failed"
        msg = f"{err_kind}: {err_msg}"[:300]
        return CallProbeResult(
            kind="TERMINAL",
            status=CallStatus(state="failed", error=msg),
            error=msg,
            done_record=done_rec,
        )

    def _best_effort_cancel_and_check_done(
        self,
        call_id: str | None,
        *,
        job_id: str | None,
        batch_index: int | None,
    ) -> CallProbeResult | None:
        """Issue one best-effort ``cancel_call`` and re-check ``call_done``."""
        if call_id:
            try:
                self._runner.cancel_call(call_id)
            except Exception:  # noqa: BLE001
                pass
        if self._call_done_store is not None and job_id is not None and batch_index is not None:
            try:
                done_rec = self._call_done_store.get_call_done(job_id, batch_index)
            except Exception:  # noqa: BLE001
                done_rec = None
            if done_rec is not None:
                return self._probe_from_done_record(call_id, done_rec)
        return None

    def probe(
        self,
        call_id: str | None,
        *,
        job_id: str | None = None,
        batch_index: int | None = None,
        timeout_s: int | None = None,
        spawn_at: datetime | None = None,
        now: datetime | None = None,
        cancel_requested: bool = False,
    ) -> CallProbeResult:
        if self._call_done_store is not None and job_id is not None and batch_index is not None:
            try:
                done_rec = self._call_done_store.get_call_done(job_id, batch_index)
            except Exception as exc:  # noqa: BLE001 - store query failure cannot prove call stopped
                msg = f"{type(exc).__name__}: {exc}"[:300]
                return CallProbeResult(kind="UNKNOWN", status=CallStatus(state="unknown", error=msg), error=msg)
            if done_rec is not None:
                return self._probe_from_done_record(call_id, done_rec)

        cur_now = now if now is not None else self._clock()
        eff_timeout = float(timeout_s) if timeout_s is not None else float(config.TIMEOUT_S_DEFAULT)
        has_deadline = (
            self._call_done_store is not None
            and job_id is not None
            and batch_index is not None
            and spawn_at is not None
        )
        age_s = (cur_now - spawn_at).total_seconds() if spawn_at is not None else None
        deadline_reached = bool(
            has_deadline and age_s is not None and age_s >= eff_timeout + self._missing_call_queue_margin_s
        )

        if call_id:
            try:
                st = self._runner.poll_call(call_id)
            except Exception as exc:  # noqa: BLE001 - transport/query failure cannot prove call stopped
                st = CallStatus(state="unknown", error=f"{type(exc).__name__}: {exc}"[:300])
            if st.state in ("timeout", "cancelled"):
                if not has_deadline or (deadline_reached and (st.state == "timeout" or cancel_requested)):
                    return CallProbeResult(kind="TERMINAL", status=st, error=st.error)
                st = CallStatus(state="running", error=st.error)
        else:
            st = CallStatus(state="running")

        if self._call_done_store is not None and job_id is not None and batch_index is not None:
            started_rec: dict[str, Any] | None = None
            if hasattr(self._call_done_store, "get_call_started"):
                try:
                    started_rec = self._call_done_store.get_call_started(job_id, batch_index)
                except Exception as exc:  # noqa: BLE001 - store query failure cannot prove timeout
                    msg = f"{type(exc).__name__}: {exc}"[:300]
                    return CallProbeResult(kind="UNKNOWN", status=CallStatus(state="unknown", error=msg), error=msg)
            batch_started_at = (
                _parse_iso_dt(started_rec.get("started_at")) if isinstance(started_rec, dict) else None
            )
            if batch_started_at is not None:
                if timeout_s is not None:
                    elapsed_s = (cur_now - batch_started_at).total_seconds()
                    if elapsed_s >= float(timeout_s) + self._grace_seconds:
                        done_res = self._best_effort_cancel_and_check_done(
                            call_id, job_id=job_id, batch_index=batch_index
                        )
                        if done_res is not None:
                            return done_res
                        msg = (
                            f"call exceeded timeout_s ({timeout_s}s) + grace ({int(self._grace_seconds)}s) "
                            "without completion record"
                        )
                        if not has_deadline or deadline_reached:
                            term_state = "cancelled" if cancel_requested else "timeout"
                            return CallProbeResult(
                                kind="TERMINAL",
                                status=CallStatus(state=term_state, error=msg),
                                error=msg,
                            )
                        return CallProbeResult(
                            kind="RUNNING",
                            status=CallStatus(state="running", error=msg),
                            error=msg,
                        )
            elif spawn_at is not None and age_s is not None:
                if not call_id:
                    if deadline_reached:
                        msg = (
                            f"missing call_id exceeded timeout_s ({int(eff_timeout)}s) + "
                            f"margin ({int(self._missing_call_queue_margin_s)}s) without start or completion record"
                        )
                        return CallProbeResult(
                            kind="TERMINAL",
                            status=CallStatus(state="timeout", error=msg),
                            error=msg,
                            needs_manual_reconcile=True,
                        )
                elif age_s >= self._unstarted_max_age_seconds:
                    done_res = self._best_effort_cancel_and_check_done(
                        call_id, job_id=job_id, batch_index=batch_index
                    )
                    if done_res is not None:
                        return done_res
                    msg = (
                        f"call exceeded unstarted max age ({int(self._unstarted_max_age_seconds)}s) "
                        "without start or completion record"
                    )
                    return CallProbeResult(
                        kind="TERMINAL",
                        status=CallStatus(state="timeout", error=msg),
                        error=msg,
                        needs_manual_reconcile=True,
                    )

            if cancel_requested and deadline_reached:
                done_res = self._best_effort_cancel_and_check_done(
                    call_id, job_id=job_id, batch_index=batch_index
                )
                if done_res is not None:
                    return done_res
                msg = (
                    f"cancelled call exceeded timeout_s ({int(eff_timeout)}s) + "
                    f"margin ({int(self._missing_call_queue_margin_s)}s) without completion record"
                )
                return CallProbeResult(
                    kind="TERMINAL",
                    status=CallStatus(state="cancelled", error=msg),
                    error=msg,
                )

        return self.classify(st)

    @staticmethod
    def classify(st: CallStatus) -> CallProbeResult:
        if st.state in ("pending", "running"):
            return CallProbeResult(kind="RUNNING", status=st)
        if st.state in ("timeout", "cancelled"):
            return CallProbeResult(kind="TERMINAL", status=st, error=st.error)
        msg = st.error or ("missing completion record" if st.state in ("succeeded", "failed") else None)
        return CallProbeResult(
            kind="UNKNOWN",
            status=CallStatus(state="unknown", error=msg),
            error=msg,
        )

    def cancel_and_probe(
        self,
        call_id: str | None,
        *,
        job_id: str | None = None,
        batch_index: int | None = None,
        timeout_s: int | None = None,
        spawn_at: datetime | None = None,
        now: datetime | None = None,
        cancel_requested: bool = True,
    ) -> CallProbeResult:
        """Issue ``cancel_call`` and re-probe; still probes for terminal state if cancel raises."""
        if call_id:
            try:
                self._runner.cancel_call(call_id)
            except Exception:  # noqa: BLE001 - still probe for terminal state even if cancel RPC fails
                pass
        return self.probe(
            call_id,
            job_id=job_id,
            batch_index=batch_index,
            timeout_s=timeout_s,
            spawn_at=spawn_at,
            now=now,
            cancel_requested=cancel_requested,
        )


class GpuRunner(Protocol):
    def spawn_batch(
        self,
        items: list[dict[str, Any]],
        worker_config: dict[str, Any],
        *,
        timeout_s: int,
        max_containers: int,
        job_id: str,
        batch_index: int = 0,
    ) -> str: ...

    def poll_call(self, call_id: str) -> CallStatus: ...

    def cancel_call(self, call_id: str) -> None: ...


class ModalGpuRunner:
    """Production ``GpuRunner`` backed by ``modal_app.ocr_batch.spawn`` and ``modal.FunctionCall``."""

    def spawn_batch(
        self,
        items: list[dict[str, Any]],
        worker_config: dict[str, Any],
        *,
        timeout_s: int,
        max_containers: int,
        job_id: str,
        batch_index: int = 0,
    ) -> str:
        from ocr_serving import modal_app

        fn = modal_app.ocr_batch.with_options(timeout=timeout_s, max_containers=max_containers)
        call = fn.spawn(items, worker_config, job_id=job_id, batch_index=batch_index)
        return str(call.object_id)

    def poll_call(self, call_id: str) -> CallStatus:
        import modal

        try:
            call = modal.FunctionCall.from_id(call_id)
            result = call.get(timeout=0)
            return CallStatus(state="succeeded", result=result)
        except BaseException as exc:  # noqa: BLE001
            if isinstance(exc, (KeyboardInterrupt, SystemExit)):
                raise
            msg = f"{type(exc).__name__}: {exc}"[:300]
            if _FUNCTION_TIMEOUT_TYPES and isinstance(exc, _FUNCTION_TIMEOUT_TYPES):
                return CallStatus(state="timeout", error=msg)
            if _INPUT_CANCELLATION_TYPES and isinstance(exc, _INPUT_CANCELLATION_TYPES):
                return CallStatus(state="cancelled", error=msg)
            if isinstance(exc, _POLL_RUNNING_TIMEOUT_TYPES) and not (
                _POLL_RUNNING_EXCLUDED_TYPES and isinstance(exc, _POLL_RUNNING_EXCLUDED_TYPES)
            ):
                return CallStatus(state="running")
            return CallStatus(state="unknown", error=msg)

    def cancel_call(self, call_id: str) -> None:
        import modal

        modal.FunctionCall.from_id(call_id).cancel()
