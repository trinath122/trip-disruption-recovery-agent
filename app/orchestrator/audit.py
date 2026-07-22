from __future__ import annotations

import time
from contextlib import contextmanager
from typing import Any, Iterator, Optional

from app.models import AuditEvent, TokenEstimate


class AuditLogger:
    """Every phase of the orchestration loop logs through here. The result is
    the audit trail returned to the caller and exposed via
    GET /trips/{id}/audit -- retrieval hits, tool calls, validation
    pass/fail, retries and the final decision are all structured events, not
    free-text log lines, so the eval harness can assert on them directly."""

    def __init__(self, trip_id: str, continue_from: Optional[list[AuditEvent]] = None):
        """`continue_from` lets a later, separate action (e.g. a human
        approval decision made well after the original disruption was
        handled) append to the same trip's audit trail instead of starting
        a new one, so the full story stays in one place."""
        self.trip_id = trip_id
        self.events: list[AuditEvent] = list(continue_from) if continue_from else []
        self._seq = max((e.seq for e in self.events), default=0)

    def log(
        self,
        phase: str,
        type_: str,
        summary: str,
        data: Optional[dict[str, Any]] = None,
        latency_ms: Optional[float] = None,
        tokens: Optional[TokenEstimate] = None,
    ) -> AuditEvent:
        self._seq += 1
        event = AuditEvent(
            seq=self._seq,
            trip_id=self.trip_id,
            phase=phase,
            type=type_,
            summary=summary,
            data=data or {},
            latency_ms=latency_ms,
            tokens=tokens,
        )
        self.events.append(event)
        return event

    @contextmanager
    def timed(self, phase: str, type_: str, summary: str, data: Optional[dict[str, Any]] = None) -> Iterator[None]:
        start = time.perf_counter()
        yield
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        self.log(phase, type_, summary, data=data, latency_ms=elapsed_ms)
