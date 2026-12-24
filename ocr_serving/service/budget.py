"""Budget ledger with atomic reservation and settlement."""

from __future__ import annotations

from collections.abc import Callable
from datetime import datetime, timezone
import math
import os
from typing import Any

from .errors import BudgetExhaustedError, BusyError
from .storage import BudgetStore

BUDGET_ENV_VAR = "OCR_TOTAL_BUDGET_USD"
BUDGET_PERIOD_ENV_VAR = "OCR_BUDGET_PERIOD"
VALID_BUDGET_PERIODS = ("monthly", "total")


class BudgetLedger:
    """Tracks per-period ``total_usd``, ``spent_usd``, ``reserved_usd``, and ``remaining_usd``."""

    def __init__(
        self,
        store: BudgetStore,
        budget_supplier: Callable[[], str | None] | None = None,
        period_supplier: Callable[[], str | None] | None = None,
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        self._store = store
        self._budget_supplier = budget_supplier or (lambda: os.environ.get(BUDGET_ENV_VAR))
        self._period_supplier = period_supplier or (lambda: os.environ.get(BUDGET_PERIOD_ENV_VAR))
        self._clock = clock or (lambda: datetime.now(timezone.utc))

    def now_utc(self, now: datetime | None = None) -> datetime:
        dt = now if now is not None else self._clock()
        return dt.astimezone(timezone.utc) if dt.tzinfo else dt.replace(tzinfo=timezone.utc)

    def budget_period(self) -> str:
        raw = self._period_supplier()
        if raw is None or not raw.strip():
            return "monthly"
        val = raw.strip().lower()
        if val not in VALID_BUDGET_PERIODS:
            raise BusyError(
                f"budget period {BUDGET_PERIOD_ENV_VAR} is invalid: {raw!r}; expected 'monthly' or 'total'"
            )
        return val

    def total_budget_usd(self) -> float:
        raw = self._budget_supplier()
        if raw is None or not raw.strip():
            raise BusyError("total budget is not configured (OCR_TOTAL_BUDGET_USD)")
        try:
            value = float(raw.strip())
        except ValueError as exc:
            raise BusyError("total budget OCR_TOTAL_BUDGET_USD is invalid") from exc
        if not math.isfinite(value) or value < 0:
            raise BusyError("total budget OCR_TOTAL_BUDGET_USD must be finite and >= 0")
        return round(value, 6)

    @staticmethod
    def _period_key(period: str, dt: datetime) -> str:
        return dt.strftime("%Y-%m") if period == "monthly" else "total"

    def period_key_for(self, dt: datetime | None = None) -> str:
        period = self.budget_period()
        return self._period_key(period, self.now_utc(dt))

    @staticmethod
    def _format_snapshot(
        *,
        period: str,
        period_start: str | None,
        total: float,
        state: dict[str, Any],
    ) -> dict[str, Any]:
        spent = round(float(state.get("spent_usd") or 0.0), 6)
        reserved_map = state.get("reserved_by_job") or {}
        reserved = round(sum(float(v) for v in reserved_map.values()), 6)
        remaining = round(max(0.0, total - spent - reserved), 6)
        return {
            "period": period,
            "period_start": period_start,
            "total_usd": round(total, 6),
            "spent_usd": spent,
            "reserved_usd": reserved,
            "remaining_usd": remaining,
        }

    def snapshot(self, *, now: datetime | None = None) -> dict[str, Any]:
        period = self.budget_period()
        total = self.total_budget_usd()
        current = self.now_utc(now)
        key = self._period_key(period, current)
        state = self._store.get_state(key)
        if period == "monthly":
            period_start: str | None = f"{key}-01"
        else:
            raw_created = state.get("created_at")
            period_start = str(raw_created) if raw_created else None
        return self._format_snapshot(
            period=period,
            period_start=period_start,
            total=total,
            state=state,
        )

    def reserve(
        self,
        job_id: str,
        worst_case_usd: float,
        *,
        period_key: str | None = None,
        now: datetime | None = None,
    ) -> dict[str, Any]:
        period = self.budget_period()
        total = self.total_budget_usd()
        current = self.now_utc(now)
        key = period_key or self._period_key(period, current)
        amount = round(float(worst_case_usd), 6)

        def _txn(state: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
            spent = float(state.get("spent_usd") or 0.0)
            settled = list(state.get("settled_jobs") or [])
            reserved_map = dict(state.get("reserved_by_job") or {})
            created_at = state.get("created_at") or current.date().isoformat()
            eff_start = f"{key}-01" if period == "monthly" else str(created_at)
            if job_id in settled or job_id in reserved_map:
                return state, self._format_snapshot(
                    period=period,
                    period_start=eff_start,
                    total=total,
                    state=state,
                )
            reserved = sum(float(v) for v in reserved_map.values())
            if spent + reserved + amount > total + 1e-9:
                raise BudgetExhaustedError(
                    f"budget exhausted: spent=${spent:.4f} + reserved=${reserved:.4f} "
                    f"+ worst_case=${amount:.4f} > total=${total:.4f}"
                )
            reserved_map[job_id] = amount
            reserved_at_map = dict(state.get("reserved_at_by_job") or {})
            reserved_at_map[job_id] = current.isoformat().replace("+00:00", "Z")
            new_state = {
                "spent_usd": round(spent, 6),
                "reserved_by_job": reserved_map,
                "reserved_at_by_job": reserved_at_map,
                "settled_jobs": settled,
                "created_at": created_at,
            }
            return new_state, self._format_snapshot(
                period=period,
                period_start=eff_start,
                total=total,
                state=new_state,
            )

        return self._store.transact(_txn, period_key=key)

    def settle(
        self,
        job_id: str,
        actual_usd: float,
        *,
        period_key: str | None = None,
        now: datetime | None = None,
    ) -> dict[str, Any]:
        current = self.now_utc(now)
        key = period_key or self._period_key(self.budget_period(), current)
        actual = round(max(0.0, float(actual_usd)), 6)

        def _txn(state: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
            settled = list(state.get("settled_jobs") or [])
            if job_id in settled:
                return state, state
            reserved_map = dict(state.get("reserved_by_job") or {})
            reserved_map.pop(job_id, None)
            reserved_at_map = dict(state.get("reserved_at_by_job") or {})
            reserved_at_map.pop(job_id, None)
            spent = round(float(state.get("spent_usd") or 0.0) + actual, 6)
            settled.append(job_id)
            created_at = state.get("created_at") or current.date().isoformat()
            new_state = {
                "spent_usd": spent,
                "reserved_by_job": reserved_map,
                "reserved_at_by_job": reserved_at_map,
                "settled_jobs": settled,
                "created_at": created_at,
            }
            return new_state, new_state

        return self._store.transact(_txn, period_key=key)

    def release(
        self,
        job_id: str,
        *,
        period_key: str | None = None,
        now: datetime | None = None,
    ) -> None:
        current = self.now_utc(now)
        key = period_key or self._period_key(self.budget_period(), current)

        def _txn(state: dict[str, Any]) -> tuple[dict[str, Any], None]:
            reserved_map = dict(state.get("reserved_by_job") or {})
            if job_id not in reserved_map:
                return state, None
            reserved_map.pop(job_id, None)
            reserved_at_map = dict(state.get("reserved_at_by_job") or {})
            reserved_at_map.pop(job_id, None)
            new_state = {
                "spent_usd": round(float(state.get("spent_usd") or 0.0), 6),
                "reserved_by_job": reserved_map,
                "reserved_at_by_job": reserved_at_map,
                "settled_jobs": list(state.get("settled_jobs") or []),
                "created_at": state.get("created_at"),
            }
            return new_state, None

        self._store.transact(_txn, period_key=key)

    def list_reservations(self, *, now: datetime | None = None) -> list[tuple[str, float, str | None, str]]:
        """Return ``[(job_id, amount_usd, reserved_at_iso, period_key), ...]`` for the active period."""
        period = self.budget_period()
        current = self.now_utc(now)
        key = self._period_key(period, current)
        state = self._store.get_state(key)
        reserved_map = state.get("reserved_by_job") or {}
        reserved_at_map = state.get("reserved_at_by_job") or {}
        return [
            (
                str(jid),
                float(amount),
                str(reserved_at_map[jid]) if jid in reserved_at_map and reserved_at_map[jid] else None,
                key,
            )
            for jid, amount in reserved_map.items()
        ]
