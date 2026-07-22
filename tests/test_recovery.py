import asyncio

from app.orchestrator.audit import AuditLogger
from app.orchestrator.recovery import book_with_recovery, compensate_cancel
from app.tools.base import PermanentToolError, TransientToolError


def test_retries_transient_failures_then_succeeds():
    calls = {"n": 0}

    async def flaky_book(candidate):
        calls["n"] += 1
        if calls["n"] < 3:
            raise TransientToolError("not yet")
        return {"confirmation_id": "CONF-1", "option_id": candidate}

    async def run():
        audit = AuditLogger("trip-x")
        chosen, result = await book_with_recovery(
            ["only-candidate"], flaky_book, audit=audit, phase="execute",
            max_retries=3, backoff_base=0.001,
        )
        return chosen, result, audit

    chosen, result, audit = asyncio.run(run())
    assert chosen == "only-candidate"
    assert result["confirmation_id"] == "CONF-1"
    assert calls["n"] == 3
    assert sum(1 for e in audit.events if e.type == "retry") == 2


def test_falls_back_to_next_candidate_on_permanent_failure():
    async def book(candidate):
        if candidate == "bad":
            raise PermanentToolError("nope")
        return {"confirmation_id": "CONF-2", "option_id": candidate}

    async def run():
        audit = AuditLogger("trip-x")
        return await book_with_recovery(
            ["bad", "good"], book, audit=audit, phase="execute", max_retries=2, backoff_base=0.001,
        )

    chosen, result = asyncio.run(run())
    assert chosen == "good"
    assert result["confirmation_id"] == "CONF-2"


def test_returns_none_when_every_candidate_fails():
    async def always_fails(candidate):
        raise PermanentToolError("nope")

    async def run():
        audit = AuditLogger("trip-x")
        return await book_with_recovery(
            ["a", "b"], always_fails, audit=audit, phase="execute", max_retries=1, backoff_base=0.001,
        )

    chosen, result = asyncio.run(run())
    assert chosen is None
    assert result is None


def test_compensate_cancel_logs_failure_without_raising():
    async def failing_cancel(confirmation_id):
        raise RuntimeError("provider is down")

    async def run():
        audit = AuditLogger("trip-x")
        await compensate_cancel(failing_cancel, "CONF-3", audit=audit, phase="compensation", reason="test")
        return audit

    audit = asyncio.run(run())
    assert any(e.type == "compensation_failed" for e in audit.events)
