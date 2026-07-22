"""Recovery mechanics for the booking phase: retry-with-backoff on transient
tool failures, automatic fallback to the next-ranked candidate on permanent
failures, and compensating cancellation when a dependent segment's
foundation (e.g. the hotel a car pickup depends on) turns out to be
unbookable. Every step is audit-logged so a human can reconstruct exactly
what was tried and why, not just what the final state ended up being.
"""
from __future__ import annotations

import asyncio
import time
from typing import Any, Awaitable, Callable, Optional, TypeVar

from app.orchestrator.audit import AuditLogger
from app.tools.base import PermanentToolError, TransientToolError

T = TypeVar("T")


async def book_with_recovery(
    candidates: list[T],
    book_fn: Callable[[T], Awaitable[dict]],
    *,
    audit: AuditLogger,
    phase: str,
    max_retries: int = 3,
    backoff_base: float = 0.05,
    candidate_label: Callable[[T], str] = lambda c: getattr(c, "option_id", str(c)),
) -> tuple[Optional[T], Optional[dict]]:
    """Attempts each candidate in ranked order. Transient failures are
    retried with exponential backoff up to `max_retries`; once a candidate's
    retries are exhausted, or it fails permanently, we move to the next
    candidate rather than giving up outright. Returns (None, None) only if
    every candidate is exhausted -- the caller is responsible for turning
    that into a "needs_manual_follow_up" segment rather than crashing.
    """
    for candidate in candidates:
        label = candidate_label(candidate)
        attempt = 0
        while True:
            try:
                start = time.perf_counter()
                result = await book_fn(candidate)
                latency_ms = (time.perf_counter() - start) * 1000.0
                audit.log(
                    phase, "tool_call", f"Booked {label}.",
                    data={"option_id": label, "attempt": attempt + 1, "result": result},
                    latency_ms=latency_ms,
                )
                return candidate, result
            except TransientToolError as e:
                attempt += 1
                audit.log(
                    phase, "retry", f"Transient failure booking {label} (attempt {attempt}/{max_retries}): {e}",
                    data={"option_id": label, "attempt": attempt},
                )
                if attempt > max_retries:
                    audit.log(
                        phase, "fallback",
                        f"Exhausted retries for {label}; trying next candidate if available.",
                        data={"option_id": label},
                    )
                    break
                await asyncio.sleep(backoff_base * (2**attempt))
            except PermanentToolError as e:
                audit.log(
                    phase, "fallback",
                    f"Permanent failure booking {label}: {e}. Trying next candidate if available.",
                    data={"option_id": label, "error": str(e)},
                )
                break
    return None, None


async def compensate_cancel(
    cancel_fn: Callable[[str], Awaitable[dict]],
    confirmation_id: str,
    *,
    audit: AuditLogger,
    phase: str,
    reason: str,
) -> None:
    """Cancels a segment that was already booked but is now pointless
    because something it depended on could not be resolved (e.g. a car
    rental whose pickup was at a hotel that permanently failed to rebook).
    Failure to cancel is logged, not raised -- a failed compensation still
    needs to surface in the audit trail for manual follow-up rather than
    crash the rest of the orchestration."""
    try:
        result = await cancel_fn(confirmation_id)
        audit.log(
            phase, "compensation", f"Cancelled {confirmation_id} ({reason}).",
            data={"confirmation_id": confirmation_id, "result": result},
        )
    except Exception as e:  # noqa: BLE001 - compensation must never raise
        audit.log(
            phase, "compensation_failed", f"Failed to cancel {confirmation_id} during compensation: {e}",
            data={"confirmation_id": confirmation_id},
        )
