"""Unit tests for the simplified JobStateMachine."""

from __future__ import annotations

import pytest

from ocr_serving.service.state import (
    TERMINAL_SM_STATES,
    TRANSITIONS,
    InvalidTransitionError,
    JobStateMachine,
)

ALL_STATES = tuple(TRANSITIONS.keys())


def _make_job_doc(job_id: str, state: str, *, run_id: str = "run1") -> dict:
    base = {
        "job_id": job_id,
        "client_job_id": f"cid-{job_id}",
        "run_id": run_id,
        "state": "queued",
        "books": [{"sha256": "a" * 64, "page_count": 1, "state": "pending"}],
        "failures": [],
        "estimate_usd": 0.1,
        "worst_case_usd": 0.5,
        "max_usd": 5.0,
        "actual_usd": 0.0,
        "gpu_s": 0.0,
        "cold_start": False,
        "over_cap": False,
        "needs_manual_reconcile": False,
        "preserve_source_files": False,
        "created_at": "2026-11-01T00:00:00Z",
        "updated_at": "2026-11-01T00:00:00Z",
    }
    return JobStateMachine.apply_state_fields(base, state)


def test_transition_table_exhaustive_legal_and_illegal():
    for from_state in ALL_STATES:
        allowed = TRANSITIONS[from_state]
        for to_state in ALL_STATES:
            doc = _make_job_doc(f"j-{from_state}-{to_state}", from_state)
            assert JobStateMachine.state_of(doc) == from_state

            if to_state in allowed:
                assert JobStateMachine.can_transition(from_state, to_state) is True
                JobStateMachine.validate_transition(from_state, to_state, doc["job_id"])
                updated = JobStateMachine.apply_state_fields(doc, to_state)
                assert JobStateMachine.state_of(updated) == to_state
            else:
                assert JobStateMachine.can_transition(from_state, to_state) is False
                with pytest.raises(InvalidTransitionError):
                    JobStateMachine.validate_transition(from_state, to_state, doc["job_id"])


def test_can_delete_sources_rules():
    for non_term in ("queued", "running"):
        assert JobStateMachine.can_delete_sources(_make_job_doc(f"j-{non_term}", non_term)) is False
        assert JobStateMachine.can_delete_sources(
            _make_job_doc(f"j-{non_term}-exp", non_term), explicit_delete=True
        ) is False

    for st in ("succeeded", "partial", "failed", "cancelled"):
        assert st in TERMINAL_SM_STATES
        doc = _make_job_doc(f"j-{st}", st)
        assert JobStateMachine.can_delete_sources(doc) is True
        assert JobStateMachine.can_delete_sources({**doc, "preserve_source_files": True}) is False
        assert JobStateMachine.can_delete_sources({**doc, "preserve_source_files": True}, explicit_delete=True) is True

    t_doc = _make_job_doc("j-timeout", "timeout")
    assert JobStateMachine.can_delete_sources(t_doc, explicit_delete=False) is False
    assert JobStateMachine.can_delete_sources(t_doc, explicit_delete=True) is True

    m_doc = _make_job_doc("j-manual", "needs_manual_reconcile")
    assert JobStateMachine.can_delete_sources(m_doc, explicit_delete=False) is False
    assert JobStateMachine.can_delete_sources(m_doc, explicit_delete=True) is False
