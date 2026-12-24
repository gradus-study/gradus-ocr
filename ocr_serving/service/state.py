"""Simplified job state machine for single-writer serialized execution."""

from __future__ import annotations

from typing import Any

from .errors import ConflictError

TRANSITIONS: dict[str, frozenset[str]] = {
    "queued": frozenset({"queued", "running", "cancelled", "failed"}),
    "running": frozenset(
        {
            "running",
            "succeeded",
            "partial",
            "failed",
            "cancelled",
            "timeout",
            "needs_manual_reconcile",
        }
    ),
    "succeeded": frozenset(),
    "partial": frozenset(),
    "failed": frozenset(),
    "cancelled": frozenset(),
    "timeout": frozenset(),
    "needs_manual_reconcile": frozenset(),
}

TERMINAL_SM_STATES = frozenset(
    {
        "succeeded",
        "partial",
        "failed",
        "cancelled",
        "timeout",
        "needs_manual_reconcile",
    }
)


class InvalidTransitionError(ConflictError):
    """Raised when a requested job state transition is illegal under ``TRANSITIONS``."""

    retryable = False


class JobStateMachine:
    """Explicit state machine for job lifecycle transitions and source deletion rules."""

    TRANSITIONS = TRANSITIONS
    TERMINAL_STATES = TERMINAL_SM_STATES

    @staticmethod
    def state_of(job: dict[str, Any]) -> str:
        raw_state = str(job.get("state") or "queued")
        if raw_state == "timeout" and job.get("needs_manual_reconcile", False):
            return "needs_manual_reconcile"
        return raw_state

    @staticmethod
    def apply_state_fields(job: dict[str, Any], target_state: str) -> dict[str, Any]:
        updated = dict(job)
        if target_state == "needs_manual_reconcile":
            updated["state"] = "timeout"
            updated["needs_manual_reconcile"] = True
            updated["preserve_source_files"] = True
            return updated
        if target_state == "timeout":
            updated["state"] = "timeout"
            updated["needs_manual_reconcile"] = False
            updated["preserve_source_files"] = True
            return updated
        updated["state"] = target_state
        if target_state in TERMINAL_SM_STATES:
            updated["needs_manual_reconcile"] = False
        return updated

    @classmethod
    def can_transition(cls, from_state: str, to_state: str) -> bool:
        return to_state in cls.TRANSITIONS.get(from_state, frozenset())

    @classmethod
    def validate_transition(cls, from_state: str, to_state: str, job_id: str = "") -> None:
        if not cls.can_transition(from_state, to_state):
            raise InvalidTransitionError(
                f"illegal job state transition {from_state!r} -> {to_state!r} for job {job_id}"
            )

    @classmethod
    def can_delete_sources(cls, job: dict[str, Any], *, explicit_delete: bool = False) -> bool:
        sm_state = cls.state_of(job)
        if sm_state == "needs_manual_reconcile" or job.get("needs_manual_reconcile", False):
            return False
        if sm_state not in ("succeeded", "partial", "failed", "cancelled", "timeout"):
            return False
        if explicit_delete:
            return True
        if job.get("preserve_source_files", False):
            return False
        return True
